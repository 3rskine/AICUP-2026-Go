#!/usr/bin/env python3
"""OGS2021 + NNGS -> AICUP-shaped CSV with official rank bins. CPU only.

Official rank bins (PM ruling, no quantile alignment):
  12k-10k -> D, 9k-7k -> C, 6k-4k -> B, 3k-1k -> A, 1d-6d -> 1D..6D.
  13k and weaker, and 7d and stronger, are dropped.

Rank text parsing:
  * "5k", "3d", "4k " (NNGS, whitespace stripped) -> kind/number.
  * Strings containing '*' or '?' (provisional), blank, or unparsable -> invalid.
  * OGS numeric-only rank (no 'k'/'d' suffix): 30 = 1d, 29 = 1k, so
      kyu n = 30 - v for 0 <= v <= 29  (v=29 -> 1k, v=0 -> 30k)
      dan n = v - 29 for v >= 30       (v=30 -> 1d, v=35 -> 6d)

Game filters (applied to the game; both sides dropped together):
  SZ == 19; HA <= 1 (HA missing treated as 0); >= 40 main-line moves;
  OGS: if GC is present and does not contain "ranked", exclude (unranked).

Candidate = (game, side). A game can yield one candidate per side whose rank is
in range; each becomes its own CSV row with color B or W.

Sampling: per source and official bin, shuffle candidates with random.Random(0),
keep at most 20 per player, take up to --per-rank (+ margin for dedup drops).

Dedup: fox_convert_v2's exact move hash (SHA-1 over main-line colors/coords,
sgfmill point order); games whose hash is in the #55 official hash set are dropped.

Two passes over each archive:
  pass 1: header + move-count regex only (cheap) -> candidate index.
  pass 2: full sgfmill parse only for the selected games (dedup + sgf_content).

Output: <out-dir>/{source}_{BIN}_25k.csv  (BIN in D,C,B,A,1D..6D) and summary.json.
Columns: player_id,game_id,rank,color,sgf_content,source,fox_rank
  player_id = "<ogs|nngs>_<player name>", fox_rank = original rank text.
"""
from __future__ import annotations

import os
import argparse
import csv
import glob
import hashlib
import importlib.util
import json
import random
import re
import shutil
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("EXT_DATA_ROOT", "./ext_data"))
FOX_MOD = ROOT / "fox_code" / "fox_convert_v2.py"
OGS_TAR = ROOT / "ogs2021" / "sgfs-by-date.tar.gz"
NNGS_7Z = ROOT / "nngs" / "NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z"
HASH_GLOB = str(ROOT / "fox_code" / "hashes" / "move_hashes_*.txt.gz")

BINS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
CSV_COLUMNS = ["player_id", "game_id", "rank", "color", "sgf_content", "source", "fox_rank"]
RANK_RE = re.compile(r"^(\d{1,2})([kKdD])$")
SZ_RE = re.compile(rb"SZ\[(\d+)\]")
HA_RE = re.compile(rb"HA\[(\d+)\]")
GC_RE = re.compile(rb"GC\[([^\]]*)\]")
PROP_RE = {k: re.compile(rb"\b" + k + rb"\[([^\]]*)\]") for k in (b"BR", b"WR", b"PB", b"PW")}
MOVE_RE = re.compile(rb";[BW]\[")


def load_fox_module():
    spec = importlib.util.spec_from_file_location("foxconv_v2", FOX_MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_rank_text(raw: str, source: str):
    """Return (kind, number) or None. kind in {'k','d'}."""
    if raw is None:
        return None
    t = raw.strip()
    if not t or "*" in t or "?" in t:
        return None
    m = RANK_RE.match(t)
    if m:
        n = int(m.group(1))
        return ("k" if m.group(2).lower() == "k" else "d", n)
    if source == "ogs" and t.isdigit():
        v = int(t)
        if v >= 30:
            return ("d", v - 29)
        if 0 <= v <= 29:
            return ("k", 30 - v)
    return None


def official_bin(parsed):
    if parsed is None:
        return None
    kind, n = parsed
    if kind == "k":
        if 1 <= n <= 3:
            return "A"
        if 4 <= n <= 6:
            return "B"
        if 7 <= n <= 9:
            return "C"
        if 10 <= n <= 12:
            return "D"
        return None
    if 1 <= n <= 6:
        return f"{n}D"
    return None


def header_props(raw: bytes):
    head = raw[:4096]
    out = {}
    for k, rx in PROP_RE.items():
        m = rx.search(head)
        out[k.decode()] = m.group(1).decode("utf-8", "replace") if m else None
    return out


def game_filter(raw: bytes, source: str):
    """Return (reason or None, props). Reason is a game-level exclusion."""
    sz = SZ_RE.search(raw[:4096])
    if not sz or sz.group(1) != b"19":
        return "non_19x19_or_missing_sz", None
    ha = HA_RE.search(raw[:4096])
    if ha and int(ha.group(1)) > 1:
        return "handicap_gt_1", None
    if len(MOVE_RE.findall(raw)) < 40:
        return "shorter_than_40_moves", None
    if source == "ogs":
        gc = GC_RE.search(raw[:4096])
        if gc is not None and b"ranked" not in gc.group(1).lower():
            return "ogs_unranked", None
    return None, header_props(raw)


def member_candidates(name: str, raw: bytes, source: str, stats: dict):
    """Pass-1 result for one game: list of candidate dicts (may be empty)."""
    stats["games_read"] += 1
    reason, props = game_filter(raw, source)
    if reason:
        stats["game_excluded"][reason] += 1
        return []
    out = []
    for color, rk, pk in (("B", "BR", "PB"), ("W", "WR", "PW")):
        raw_rank = props.get(rk)
        if raw_rank is None:
            stats["side_excluded"]["rank_missing"] += 1
            continue
        if "*" in raw_rank or "?" in raw_rank or not raw_rank.strip():
            stats["side_excluded"]["rank_provisional_or_blank"] += 1
            continue
        b = official_bin(parse_rank_text(raw_rank, source))
        if b is None:
            stats["side_excluded"]["rank_invalid_or_outside_official"] += 1
            continue
        player = props.get(pk) or ""
        if not player.strip():
            stats["side_excluded"]["player_name_missing"] += 1
            continue
        out.append({"name": name, "color": color, "bin": b, "fox_rank": raw_rank.strip(),
                    "player": player.strip()})
    return out


def iter_ogs(max_members=None):
    with tarfile.open(OGS_TAR, "r|gz") as t:
        n = 0
        for m in t:
            if not (m.isfile() and m.name.endswith(".sgf")):
                continue
            yield m.name, t.extractfile(m).read()
            n += 1
            if max_members and n >= max_members:
                return


def iter_nngs(max_members=None):
    import py7zr
    with py7zr.SevenZipFile(NNGS_7Z, "r") as z:
        names = [i.filename for i in z.list() if not i.is_directory]
    if max_members:
        names = names[:max_members]
    for i in range(0, len(names), 2000):
        batch = names[i:i + 2000]
        tmp = ROOT / "t437c" / "_nngs_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with py7zr.SevenZipFile(NNGS_7Z, "r") as z:
            z.extract(path=str(tmp), targets=batch)
        for nm in batch:
            fp = tmp / nm
            if fp.is_file():
                yield nm, fp.read_bytes()
        shutil.rmtree(tmp, ignore_errors=True)


def iter_source(source, max_members=None):
    return iter_ogs(max_members) if source == "ogs" else iter_nngs(max_members)


def game_id_of(source: str, name: str) -> str:
    return f"{source}_{hashlib.sha1(name.encode('utf-8')).hexdigest()[:16]}"


def run(args):
    fox = load_fox_module()
    dedup_hashes, hash_paths, hash_rows = fox.load_dedup_hashes(HASH_GLOB)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    quota = args.per_rank
    margin = max(200, quota // 8)
    summary = {"quota_per_bin": quota, "dedup_hash_rows_read": hash_rows,
               "dedup_hash_unique": len(dedup_hashes), "dedup_hash_files": hash_paths,
               "per_player_cap": args.per_player, "seed": args.seed, "sources": {}}
    for source in args.sources:
        prefix = "ogs" if source == "ogs" else "nngs"
        stats = {"games_read": 0, "game_excluded": Counter(), "side_excluded": Counter()}
        cands = defaultdict(list)
        # ---- pass 1: candidate index
        for name, raw in iter_source(source, args.max_members):
            for c in member_candidates(name, raw, source, stats):
                cands[c["bin"]].append(c)
        print(source, "pass1 done", {b: len(v) for b, v in cands.items()}, flush=True)
        # ---- selection per bin (seeded shuffle, per-player cap)
        pools = {}
        for b in BINS:
            pool_src = list(cands.get(b, []))
            random.Random(args.seed).shuffle(pool_src)
            per_player = Counter()
            pool = []
            target = quota + margin
            for c in pool_src:
                key = c["player"]
                if per_player[key] >= args.per_player:
                    continue
                per_player[key] += 1
                pool.append(c)
                if len(pool) >= target:
                    break
            pools[b] = pool
        needed = {c["name"] for b in BINS for c in pools[b]}
        # ---- pass 2: parse selected games only
        parsed_by_name = {}
        if needed:
            for name, raw in iter_source(source, args.max_members):
                if name not in needed:
                    continue
                try:
                    p = fox.parse_sgf(raw)
                    parsed_by_name[name] = (p["move_hash"], raw.decode("utf-8-sig", "replace"))
                except Exception:
                    parsed_by_name[name] = (None, None)
                if len(parsed_by_name) == len(needed):
                    break
        # ---- accept in pool order, dedup, write CSV
        src_summary = {"games_read": stats["games_read"],
                       "game_excluded": dict(stats["game_excluded"]),
                       "side_excluded": dict(stats["side_excluded"]), "bins": {}}
        for b in BINS:
            rows = []
            dedup_drops = 0
            parse_fail = 0
            for c in pools[b]:
                if len(rows) >= quota:
                    break
                mh, sgf = parsed_by_name.get(c["name"], (None, None))
                if sgf is None:
                    parse_fail += 1
                    continue
                if mh in dedup_hashes:
                    dedup_drops += 1
                    continue
                rows.append({
                    "player_id": f"{prefix}_{c['player']}",
                    "game_id": game_id_of(source, c["name"]),
                    "rank": b,
                    "color": c["color"],
                    "sgf_content": sgf,
                    "source": source,
                    "fox_rank": c["fox_rank"],
                })
            path = out_dir / f"{prefix}_{b}_25k.csv"
            with open(path, "w", encoding="utf-8", newline="") as fo:
                w = csv.DictWriter(fo, fieldnames=CSV_COLUMNS)
                w.writeheader()
                w.writerows(rows)
            src_summary["bins"][b] = {
                "candidates_in_bin": len(cands.get(b, [])),
                "selected_pool": len(pools[b]),
                "dedup_drops": dedup_drops,
                "parse_failures": parse_fail,
                "rows_written": len(rows),
                "shortfall": max(0, quota - len(rows)),
                "file": str(path),
            }
            print(source, b, "rows", len(rows), "dedup", dedup_drops, flush=True)
        summary["sources"][source] = src_summary
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUMMARY_WRITTEN", out_dir / "summary.json", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["ogs", "nngs"], choices=["ogs", "nngs"])
    ap.add_argument("--out-dir", default=str(ROOT / "t437c"))
    ap.add_argument("--per-rank", type=int, default=25000)
    ap.add_argument("--per-player", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-members", type=int, default=None, help="smoke: read only the first N members")
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
