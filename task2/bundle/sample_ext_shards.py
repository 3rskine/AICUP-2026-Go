#!/usr/bin/env python3
"""Streaming external shard sub-sampler for T2 (Colab & local).

Reads either:
  1) Split/single .tar.gz archive (--input-parts /path/to/train_external_merged.tar.gz.part*)
     in 2 streaming passes WITHOUT decompressing the full 135 GB archive to disk, OR
  2) An already-extracted shard directory (--input-dir /path/to/shards).

Expected input shard layout (members in any order):
  shard_XXXXXX_x.npy       uint8 (n, 500, 19, 19)
  shard_XXXXXX_y.npy       uint8/int 0..9 (D=0 .. 6D=9)
  shard_XXXXXX_meta.jsonl  JSONL with at least player_id, rank

Sampling policy (per allowed rank, default B,A,1D,2D,3D,6D):
  - Audits multi-rank players (player_id appearing under >1 rank).
  - Tier 1 (preferred): players with min_games <= games <= max_games (default 11..51).
  - Up to max_players_per_rank (default 1000) players per rank.
  - Unless --strict-games is set, if a rank has < max_players_per_rank in Tier 1,
    backfills from players with > max_games (subsampling max_games games per player),
    then from 5 <= games < min_games (players with < 5 games are never usable by
    T2QuestionSampler since min K = 5).

Writes packed output shards in exact ext_union.py format:
  <out_dir>/shard_000000_{x.npy, y.npy, meta.jsonl}
  <out_dir>/sample_report.json
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import re
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID = {r: i for i, r in enumerate(RANKS)}
DEFAULT_RANKS = "B,A,1D,2D,3D,6D"
_RANK_ALIASES = {f"D{i}": f"{i}D" for i in range(1, 7)}
SHARD_SHAPE = (500, 19, 19)
ROW_BYTES = 500 * 19 * 19
MIN_SAMPLER_K = 5

_META_RE = re.compile(r"(shard_\d{6})_meta\.jsonl$")
_X_RE = re.compile(r"(shard_\d{6})_x\.npy$")
_Y_RE = re.compile(r"(shard_\d{6})_y\.npy$")


def normalize_ranks(spec: str) -> tuple[str, ...]:
    tokens = [t.strip() for t in re.split(r"[,\s]+", spec) if t.strip()]
    if not tokens:
        raise ValueError("--ranks must not be empty")
    parsed = set()
    for tok in tokens:
        up = tok.upper()
        canon = _RANK_ALIASES.get(up, up)
        if canon not in RANK_TO_ID:
            raise ValueError(f"unknown rank {tok!r}; valid: {RANKS} (or D1..D6)")
        parsed.add(canon)
    return tuple(r for r in RANKS if r in parsed)


class ConcatReader(io.RawIOBase):
    """Sequential read-only stream concatenating multiple split archive part files."""

    def __init__(self, paths: list[Path]):
        if not paths:
            raise FileNotFoundError("no input archive parts found")
        self.paths = [Path(p) for p in paths]
        self._idx = 0
        self._cur = self.paths[0].open("rb")

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunks = []
            while True:
                b = self.read(1 << 20)
                if not b:
                    break
                chunks.append(b)
            return b"".join(chunks)
        out = bytearray()
        while len(out) < size and self._cur is not None:
            chunk = self._cur.read(size - len(out))
            if chunk:
                out.extend(chunk)
            else:
                self._cur.close()
                self._idx += 1
                if self._idx < len(self.paths):
                    self._cur = self.paths[self._idx].open("rb")
                else:
                    self._cur = None
        return bytes(out)

    def close(self) -> None:
        if self._cur is not None:
            self._cur.close()
            self._cur = None
        super().close()


class PackedShardWriter:
    def __init__(self, out_dir: Path, chunk_size: int = 256):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_size = int(chunk_size)
        self._xs: list[np.ndarray] = []
        self._ys: list[int] = []
        self._metas: list[dict] = []
        self.shard_idx = 0
        self.total_written = 0

    def add(self, x_row: np.ndarray, y_val: int, meta: dict) -> None:
        self._xs.append(x_row)
        self._ys.append(int(y_val))
        self._metas.append(meta)
        if len(self._xs) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self._xs:
            return
        stem = f"shard_{self.shard_idx:06d}"
        x = np.stack(self._xs).astype(np.uint8, copy=False)
        y = np.asarray(self._ys, dtype=np.uint8)
        np.save(self.out_dir / f"{stem}_x.npy", x, allow_pickle=False)
        np.save(self.out_dir / f"{stem}_y.npy", y, allow_pickle=False)
        with (self.out_dir / f"{stem}_meta.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for m in self._metas:
                f.write(json.dumps(m, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.total_written += len(self._xs)
        self.shard_idx += 1
        self._xs.clear()
        self._ys.clear()
        self._metas.clear()

    def finish(self) -> tuple[int, int]:
        self.flush()
        return self.shard_idx, self.total_written


def _resolve_parts(patterns: list[str]) -> list[Path]:
    found: list[Path] = []
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            found.extend(Path(m) for m in matches)
        else:
            p = Path(pat)
            if p.is_file():
                found.append(p)
    # Deduplicate while preserving sorted order
    return sorted(set(found))


def _scan_meta_from_dir(input_dir: Path):
    meta_files = sorted(p for p in input_dir.iterdir() if _META_RE.search(p.name))
    if not meta_files:
        raise FileNotFoundError(f"no shard_XXXXXX_meta.jsonl found in {input_dir}")
    meta_by_shard: dict[str, list[dict]] = {}
    y_by_shard: dict[str, np.ndarray] = {}
    for mp in meta_files:
        stem = _META_RE.search(mp.name).group(1)
        with mp.open("r", encoding="utf-8") as f:
            meta_by_shard[stem] = [json.loads(ln) for ln in f if ln.strip()]
        yp = input_dir / f"{stem}_y.npy"
        if yp.is_file():
            y_by_shard[stem] = np.asarray(np.load(yp, allow_pickle=False), dtype=np.int64)
    return meta_by_shard, y_by_shard


def _scan_meta_from_parts(parts: list[Path]):
    meta_by_shard: dict[str, list[dict]] = {}
    y_by_shard: dict[str, np.ndarray] = {}
    t0 = time.perf_counter()
    n_members = 0
    with ConcatReader(parts) as raw:
        with tarfile.open(fileobj=raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                n_members += 1
                m_meta = _META_RE.search(member.name)
                if m_meta:
                    stem = m_meta.group(1)
                    data = tf.extractfile(member).read().decode("utf-8")
                    meta_by_shard[stem] = [json.loads(ln) for ln in data.splitlines() if ln.strip()]
                    if len(meta_by_shard) % 500 == 0:
                        print(f"[Pass 1] scanned {len(meta_by_shard)} meta shards ({time.perf_counter()-t0:.1f}s)",
                              flush=True)
                    continue
                m_y = _Y_RE.search(member.name)
                if m_y:
                    stem = m_y.group(1)
                    raw_y = tf.extractfile(member).read()
                    y_by_shard[stem] = np.asarray(np.load(io.BytesIO(raw_y), allow_pickle=False), dtype=np.int64)
    print(f"[Pass 1] done: {len(meta_by_shard)} meta shards, {len(y_by_shard)} y shards "
          f"({n_members} tar members, {time.perf_counter()-t0:.1f}s)", flush=True)
    return meta_by_shard, y_by_shard


def select_players_and_rows(
    meta_by_shard: dict[str, list[dict]],
    y_by_shard: dict[str, np.ndarray],
    allowed_ranks: tuple[str, ...],
    max_players_per_rank: int,
    min_games: int,
    max_games: int,
    strict_games: bool,
    multi_rank_policy: str,
    seed: int,
):
    """Audit players across all shards and select rows per rank."""
    rng = np.random.default_rng(seed)
    allowed_set = set(allowed_ranks)

    # First verify y vs meta rank and group all rows by player_id
    player_ranks: dict[str, set[str]] = defaultdict(set)
    player_last_rank: dict[str, str] = {}
    player_rows: dict[str, list[tuple[str, int, str, dict]]] = defaultdict(list)
    total_input_rows = 0
    input_rank_rows = {r: 0 for r in RANKS}

    for stem in sorted(meta_by_shard):
        recs = meta_by_shard[stem]
        y_arr = y_by_shard.get(stem)
        if y_arr is not None and len(y_arr) != len(recs):
            raise AssertionError(f"{stem}: y len {len(y_arr)} != meta len {len(recs)}")
        for j, rec in enumerate(recs):
            rank = str(rec["rank"])
            if rank not in RANK_TO_ID:
                raise ValueError(f"{stem} row {j}: unknown rank {rank!r}")
            if y_arr is not None and int(y_arr[j]) != RANK_TO_ID[rank]:
                raise AssertionError(f"{stem} row {j}: y={int(y_arr[j])} != rank {rank}")
            pid = str(rec["player_id"])
            player_ranks[pid].add(rank)
            player_last_rank[pid] = rank
            player_rows[pid].append((stem, j, rank, rec))
            total_input_rows += 1
            input_rank_rows[rank] += 1

    multi_rank_pids = {pid for pid, rs in player_ranks.items() if len(rs) > 1}
    multi_rank_examples = [
        {"player_id": pid, "ranks": sorted(player_ranks[pid]), "rows": len(player_rows[pid])}
        for pid in sorted(multi_rank_pids)[:10]
    ]

    # Build clean per-rank player pools: rank -> {effective_pid: [(stem, local_idx, rec), ...]}
    pools: dict[str, dict[str, list[tuple[str, int, dict]]]] = {r: {} for r in RANKS}
    for pid, rows in player_rows.items():
        if pid in multi_rank_pids:
            if multi_rank_policy == "drop":
                continue
            elif multi_rank_policy == "last":
                keep_r = player_last_rank[pid]
                kept = [(s, j, rec) for s, j, r, rec in rows if r == keep_r]
                pools[keep_r][pid] = kept
            elif multi_rank_policy == "split":
                by_r: dict[str, list[tuple[str, int, dict]]] = defaultdict(list)
                for s, j, r, rec in rows:
                    rec_copy = dict(rec)
                    rec_copy["player_id"] = f"{pid}@{r}"
                    by_r[r].append((s, j, rec_copy))
                for r, r_rows in by_r.items():
                    pools[r][f"{pid}@{r}"] = r_rows
        else:
            r = next(iter(player_ranks[pid]))
            pools[r][pid] = [(s, j, rec) for s, j, _r, rec in rows]

    selected_by_shard: dict[str, list[tuple[int, int, dict]]] = defaultdict(list)
    per_rank_report: dict[str, dict] = {}
    total_selected_players = 0
    total_selected_rows = 0

    for rank in RANKS:
        pool = pools[rank]
        tier1 = sorted(p for p, rs in pool.items() if min_games <= len(rs) <= max_games)
        gt_max = sorted(p for p, rs in pool.items() if len(rs) > max_games)
        lt_min_usable = sorted(p for p, rs in pool.items() if MIN_SAMPLER_K <= len(rs) < min_games)
        lt_5 = sum(1 for rs in pool.values() if len(rs) < MIN_SAMPLER_K)

        info = {
            "allowed": rank in allowed_set,
            "input_rows": input_rank_rows[rank],
            "total_players": len(pool),
            "tier1_players_in_range": len(tier1),
            "players_gt_max": len(gt_max),
            "players_5_to_min_minus_1": len(lt_min_usable),
            "players_lt_5": lt_5,
            "selected_players": 0,
            "selected_tier1": 0,
            "selected_backfill_gt_max": 0,
            "selected_backfill_lt_min": 0,
            "selected_rows": 0,
        }
        if rank not in allowed_set:
            per_rank_report[rank] = info
            continue

        cap = max_players_per_rank
        chosen: list[tuple[str, bool]] = []  # (pid, subsample_to_max_games)

        # Tier 1: min_games <= games <= max_games
        if len(tier1) > cap:
            idx = rng.choice(len(tier1), size=cap, replace=False)
            pick1 = [tier1[int(i)] for i in sorted(idx)]
        else:
            pick1 = list(tier1)
        chosen.extend((p, False) for p in pick1)
        info["selected_tier1"] = len(pick1)

        # Optional backfill if < cap
        if not strict_games and len(chosen) < cap:
            need = cap - len(chosen)
            if gt_max:
                k = min(need, len(gt_max))
                idx = rng.choice(len(gt_max), size=k, replace=False)
                pick2 = [gt_max[int(i)] for i in sorted(idx)]
                chosen.extend((p, True) for p in pick2)
                info["selected_backfill_gt_max"] = len(pick2)
        if not strict_games and len(chosen) < cap:
            need = cap - len(chosen)
            if lt_min_usable:
                k = min(need, len(lt_min_usable))
                idx = rng.choice(len(lt_min_usable), size=k, replace=False)
                pick3 = [lt_min_usable[int(i)] for i in sorted(idx)]
                chosen.extend((p, False) for p in pick3)
                info["selected_backfill_lt_min"] = len(pick3)

        y_id = RANK_TO_ID[rank]
        rank_rows_sel = 0
        for pid, do_cap in chosen:
            rows = pool[pid]
            if do_cap and len(rows) > max_games:
                r_idx = rng.choice(len(rows), size=max_games, replace=False)
                rows = [rows[int(i)] for i in sorted(r_idx)]
            for stem, local_idx, rec in rows:
                selected_by_shard[stem].append((local_idx, y_id, rec))
            rank_rows_sel += len(rows)

        info["selected_players"] = len(chosen)
        info["selected_rows"] = rank_rows_sel
        per_rank_report[rank] = info
        total_selected_players += len(chosen)
        total_selected_rows += rank_rows_sel

    report = {
        "allowed_ranks": list(allowed_ranks),
        "max_players_per_rank": max_players_per_rank,
        "min_games": min_games,
        "max_games": max_games,
        "strict_games": strict_games,
        "multi_rank_policy": multi_rank_policy,
        "seed": seed,
        "total_input_rows": total_input_rows,
        "total_input_players": len(player_rows),
        "multi_rank_players": len(multi_rank_pids),
        "multi_rank_examples": multi_rank_examples,
        "total_selected_players": total_selected_players,
        "total_selected_rows": total_selected_rows,
        "estimated_output_gb": round(total_selected_rows * ROW_BYTES / 1e9, 3),
        "per_rank": per_rank_report,
    }
    return selected_by_shard, report


def _extract_from_dir(input_dir: Path, selected_by_shard: dict[str, list[tuple[int, int, dict]]],
                      out_dir: Path, chunk_size: int) -> tuple[int, int]:
    writer = PackedShardWriter(out_dir, chunk_size=chunk_size)
    t0 = time.perf_counter()
    done_shards = 0
    for stem in sorted(selected_by_shard):
        x = np.load(input_dir / f"{stem}_x.npy", mmap_mode="r", allow_pickle=False)
        if x.dtype != np.uint8 or tuple(x.shape[1:]) != SHARD_SHAPE:
            raise ValueError(f"{stem}_x.npy: unexpected {x.dtype} {x.shape}")
        for local_idx, y_id, rec in selected_by_shard[stem]:
            writer.add(np.array(x[local_idx], copy=True), y_id, rec)
        done_shards += 1
        if done_shards % 200 == 0:
            print(f"[Pass 2] extracted {done_shards}/{len(selected_by_shard)} shards "
                  f"({writer.total_written} rows, {time.perf_counter()-t0:.1f}s)", flush=True)
    return writer.finish()


def _extract_from_parts(parts: list[Path], selected_by_shard: dict[str, list[tuple[int, int, dict]]],
                        out_dir: Path, chunk_size: int) -> tuple[int, int]:
    writer = PackedShardWriter(out_dir, chunk_size=chunk_size)
    needed = set(selected_by_shard)
    seen = set()
    t0 = time.perf_counter()
    with ConcatReader(parts) as raw:
        with tarfile.open(fileobj=raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                m_x = _X_RE.search(member.name)
                if not m_x:
                    continue
                stem = m_x.group(1)
                if stem not in needed:
                    continue
                raw_x = tf.extractfile(member).read()
                x = np.load(io.BytesIO(raw_x), allow_pickle=False)
                if x.dtype != np.uint8 or tuple(x.shape[1:]) != SHARD_SHAPE:
                    raise ValueError(f"{member.name}: unexpected {x.dtype} {x.shape}")
                for local_idx, y_id, rec in selected_by_shard[stem]:
                    writer.add(np.array(x[local_idx], copy=True), y_id, rec)
                seen.add(stem)
                if len(seen) % 200 == 0 or len(seen) == len(needed):
                    print(f"[Pass 2] extracted {len(seen)}/{len(needed)} shards "
                          f"({writer.total_written} rows written, {time.perf_counter()-t0:.1f}s)", flush=True)
                if len(seen) == len(needed):
                    break
    missing = needed - seen
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} x.npy shards in archive (e.g. {sorted(missing)[:3]})")
    return writer.finish()


def print_summary(report: dict) -> None:
    print("\n=== External Data Sampling Report ===")
    print(f"Input rows: {report['total_input_rows']:,} | Input players: {report['total_input_players']:,} "
          f"| Multi-rank players: {report['multi_rank_players']:,} (policy={report['multi_rank_policy']})")
    print(f"Allowed ranks: {report['allowed_ranks']} | Cap/rank: {report['max_players_per_rank']} "
          f"| Games target: [{report['min_games']}, {report['max_games']}] (strict={report['strict_games']})")
    print(f"{'Rank':>4} | {'InRows':>8} | {'Players':>7} | {'In[11..51]':>10} | {'>51':>6} | "
          f"{'5..10':>6} | {'SelPlyr':>7} | {'SelRows':>8}")
    print("-" * 76)
    for r in RANKS:
        p = report["per_rank"][r]
        mark = "*" if p["allowed"] else " "
        print(f"{mark}{r:>3} | {p['input_rows']:>8,} | {p['total_players']:>7,} | "
              f"{p['tier1_players_in_range']:>10,} | {p['players_gt_max']:>6,} | "
              f"{p['players_5_to_min_minus_1']:>6,} | {p['selected_players']:>7,} | {p['selected_rows']:>8,}")
    print("-" * 76)
    print(f"TOTAL SELECTED: {report['total_selected_players']:,} players, "
          f"{report['total_selected_rows']:,} rows (~{report['estimated_output_gb']:.2f} GB)\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-parts", nargs="+",
                     help="glob or paths to train_external_merged.tar.gz.part* (streamed, no 135 GB unpack)")
    src.add_argument("--input-dir", type=Path,
                     help="directory of already-extracted shard_XXXXXX_{x.npy,y.npy,meta.jsonl}")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output directory for sampled shards (required unless --audit-only)")
    ap.add_argument("--ranks", type=str, default=DEFAULT_RANKS,
                    help=f"comma-separated allowed ranks (default: {DEFAULT_RANKS}; accepts D1..D6)")
    ap.add_argument("--max-players-per-rank", type=int, default=1000)
    ap.add_argument("--min-games", type=int, default=11, help="preferred minimum games per player (inclusive; >10 => 11)")
    ap.add_argument("--max-games", type=int, default=51, help="maximum games per player (inclusive)")
    ap.add_argument("--strict-games", action="store_true",
                    help="only pick players strictly in [min-games, max-games] (no backfill if < max-players-per-rank)")
    ap.add_argument("--multi-rank", choices=["drop", "split", "last"], default="drop",
                    help="how to handle players appearing under >1 rank (default: drop)")
    ap.add_argument("--chunk-size", type=int, default=256, help="rows per output shard")
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--audit-only", action="store_true", help="run Pass 1 only, print report, write no shards")
    args = ap.parse_args(argv)

    if not args.audit_only and args.out_dir is None:
        ap.error("--out-dir is required unless --audit-only is set")
    if args.min_games < MIN_SAMPLER_K:
        raise ValueError(f"--min-games must be >= {MIN_SAMPLER_K} (T2QuestionSampler min K)")
    if args.max_games < args.min_games:
        raise ValueError("--max-games must be >= --min-games")

    allowed_ranks = normalize_ranks(args.ranks)

    if args.input_dir is not None:
        meta_by_shard, y_by_shard = _scan_meta_from_dir(args.input_dir)
        parts = None
    else:
        parts = _resolve_parts(args.input_parts)
        if not parts:
            raise FileNotFoundError(f"no archive parts matched: {args.input_parts}")
        print(f"Streaming {len(parts)} archive part(s): {[p.name for p in parts]}", flush=True)
        meta_by_shard, y_by_shard = _scan_meta_from_parts(parts)

    selected_by_shard, report = select_players_and_rows(
        meta_by_shard, y_by_shard,
        allowed_ranks=allowed_ranks,
        max_players_per_rank=args.max_players_per_rank,
        min_games=args.min_games,
        max_games=args.max_games,
        strict_games=args.strict_games,
        multi_rank_policy=args.multi_rank,
        seed=args.seed,
    )
    print_summary(report)

    if args.audit_only:
        return 0

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output dir: {args.out_dir}")

    if args.input_dir is not None:
        n_shards, n_rows = _extract_from_dir(args.input_dir, selected_by_shard, args.out_dir, args.chunk_size)
    else:
        n_shards, n_rows = _extract_from_parts(parts, selected_by_shard, args.out_dir, args.chunk_size)

    report["output_shards"] = n_shards
    report["output_rows"] = n_rows
    (args.out_dir / "sample_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {n_rows:,} rows across {n_shards} shards to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
