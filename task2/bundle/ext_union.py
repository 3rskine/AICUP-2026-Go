"""External shard loader for train_t2.py question mode (--ext-shards-dir).

Folder layout (extracted external shards):
    shard_XXXXXX_x.npy     uint8 (n, 500, 19, 19)
    shard_XXXXXX_y.npy     int labels 0..9 (RANKS index), length n
    shard_XXXXXX_meta.jsonl one JSON object per row, in row order, with at least
                           player_id, game_id, rank, partition, filter_sd1p0, filter_sd0p25
                           (and optionally "label")

All ext rows are used (the external set is already filtered upstream; no filter flag is applied).
Rows are listed in shard order, then row order; the train_t2 union appends them after the official kept rows.
An optional filter_field may still be passed to load_ext_shards, but train_t2 passes None.

Checks (all shards, at load time):
- x shape/dtype, y length and meta line count equal the shard row count
- rank string from meta equals RANKS[y] (labels and rank field agree)
- "label" in meta, when present, equals y
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

# Must match data_adapters.RANKS (rank label order D=0 ... 6D=9).
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
DEFAULT_EXT_RANKS = ("B", "A", "1D", "2D", "3D", "5D", "6D")
_RANK_ALIASES = {f"D{i}": f"{i}D" for i in range(1, 7)}
SHARD_SHAPE = (500, 19, 19)
_X_RE = re.compile(r"^shard_\d{6}_x\.npy$")


def normalize_ranks(ranks) -> tuple[str, ...]:
    """Normalize rank names (accepts 'B,A,D1,D2,D3,D5,D6' or iterables) into canonical RANKS order."""
    if isinstance(ranks, str):
        tokens = [t.strip() for t in re.split(r"[,\s]+", ranks) if t.strip()]
    else:
        tokens = [str(t).strip() for t in ranks if str(t).strip()]
    if not tokens:
        raise ValueError("allowed_ranks must not be empty")
    parsed: set[str] = set()
    for tok in tokens:
        up = tok.upper()
        canon = _RANK_ALIASES.get(up, up)
        if canon not in RANKS:
            raise ValueError(f"unknown rank {tok!r}; valid ranks are {RANKS} (or D1..D6)")
        parsed.add(canon)
    return tuple(r for r in RANKS if r in parsed)


class ExtShards:
    def __init__(self, shards: list[dict], kept_shard: np.ndarray, kept_local: np.ndarray,
                 meta: list[dict], total_rows: int, filter_field: str | None, root: Path,
                 allowed_ranks: tuple[str, ...] | None = None):
        self.shards = shards            # [{"x": Path, "y": Path, "meta": Path, "count": int}]
        self.kept_shard = kept_shard    # int64, per kept row: shard index
        self.kept_local = kept_local    # int64, per kept row: row index inside its shard
        self.meta = meta                # per kept row: {"player_id", "rank", "label"}
        self.n_kept = int(kept_shard.size)
        self.total_rows = int(total_rows)
        self.filter_field = filter_field
        self.allowed_ranks = allowed_ranks
        self.root = root
        self.rank_counts = {r: 0 for r in RANKS}
        for m in meta:
            self.rank_counts[m["rank"]] += 1

    def summary(self) -> dict:
        out = {"dir": str(self.root), "filter_field": self.filter_field, "shards": len(self.shards),
               "rows_total": self.total_rows, "rows_kept": self.n_kept}
        if self.allowed_ranks is not None:
            out["allowed_ranks"] = list(self.allowed_ranks)
            out["rank_counts"] = {r: c for r, c in self.rank_counts.items() if c > 0}
        return out


def load_ext_shards(root: Path, filter_field: str | None = None,
                    allowed_ranks=None) -> ExtShards:
    root = Path(root)
    norm_ranks = normalize_ranks(allowed_ranks) if allowed_ranks is not None else None
    rank_set = set(norm_ranks) if norm_ranks is not None else None
    x_paths = sorted(p for p in root.iterdir() if _X_RE.match(p.name))
    if not x_paths:
        raise FileNotFoundError(f"no shard_XXXXXX_x.npy files in {root}")
    shards: list[dict] = []
    kept_shard: list[int] = []
    kept_local: list[int] = []
    meta: list[dict] = []
    total = 0
    for x_path in x_paths:
        stem = x_path.name[:-len("_x.npy")]
        y_path = root / f"{stem}_y.npy"
        m_path = root / f"{stem}_meta.jsonl"
        if not y_path.exists() or not m_path.exists():
            raise FileNotFoundError(f"{stem}: missing {y_path.name} or {m_path.name}")
        x = np.load(x_path, mmap_mode="r", allow_pickle=False)
        if x.dtype != np.uint8 or tuple(x.shape[1:]) != SHARD_SHAPE:
            raise ValueError(f"{x_path}: expected uint8 (n,{SHARD_SHAPE}), got {x.dtype} {x.shape}")
        count = int(x.shape[0])
        y = np.asarray(np.load(y_path, mmap_mode="r", allow_pickle=False), dtype=np.int64)
        with m_path.open("r", encoding="utf-8") as f:
            recs = [json.loads(ln) for ln in f if ln.strip()]
        if y.shape != (count,) or len(recs) != count:
            raise AssertionError(f"{stem}: x rows={count}, y={y.shape}, meta lines={len(recs)}")
        si = len(shards)
        shards.append({"x": x_path, "y": y_path, "meta": m_path, "count": count})
        total += count
        for j, rec in enumerate(recs):
            label = int(y[j])
            rank = str(rec.get("rank", ""))
            if rank != RANKS[label]:
                raise AssertionError(f"{stem} row {j}: meta rank {rank!r} != RANKS[y={label}]={RANKS[label]!r}")
            if "label" in rec and int(rec["label"]) != label:
                raise AssertionError(f"{stem} row {j}: meta label {rec['label']} != y {label}")
            if filter_field is not None and not bool(rec.get(filter_field, False)):
                continue  # only when a filter field is explicitly given; default is all rows
            if rank_set is not None and rank not in rank_set:
                continue
            kept_shard.append(si)
            kept_local.append(j)
            meta.append({"player_id": str(rec["player_id"]), "rank": rank, "label": label})
    return ExtShards(shards, np.asarray(kept_shard, dtype=np.int64), np.asarray(kept_local, dtype=np.int64),
                     meta, total, filter_field, root, allowed_ranks=norm_ranks)
