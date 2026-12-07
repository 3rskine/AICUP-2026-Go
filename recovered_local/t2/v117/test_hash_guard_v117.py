"""#437 v117: official test-hash guard for projected Fox rows (same method as v116b / test_hashes.py).

A Fox game is dropped when its move-sequence hash (test_hashes.sgf_hash on the raw Fox SGF) is among the
official TEST hashes (official_hashes.sqlite, source = 'test'). Train hashes are not used for dropping.

Two steps:
  hash-input   hash the raw sgf_content of every row of the source CSV (cached TSV: game_id, fox_rank, digest)
  apply        for each projected CSV, look up each row's game_id in the cache, drop test hits, log hits per source rank
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

FOX_DIR = Path(r"<DESKTOP>\NOPE_AICUP\research\fox")
sys.path.insert(0, str(FOX_DIR))
import test_hashes  # noqa: E402  (sgf_hash is the exact function used for the v116b guard)

DB = FOX_DIR / "official_hashes.sqlite"
csv.field_size_limit(10**9)


def load_test_hashes() -> set[str]:
    uri = f"file:{DB.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        out = {row[0] for row in db.execute("SELECT hash FROM hashes WHERE source = 'test'")}
    return out


def hash_input(src: Path, cache: Path) -> dict:
    stats = Counter()
    with src.open("r", encoding="utf-8-sig", newline="") as fh, cache.open("w", encoding="utf-8", newline="") as out:
        reader = csv.DictReader(fh)
        w = csv.writer(out, delimiter="\t", lineterminator="\n")
        w.writerow(["game_id", "fox_rank", "digest"])
        for row in reader:
            stats["rows"] += 1
            try:
                digest = test_hashes.sgf_hash(row.get("sgf_content") or "")
            except Exception:
                stats["parse_error"] += 1
                digest = ""
            w.writerow([row["game_id"], row["fox_rank"].strip().lower(), digest])
    return dict(stats)


def load_cache(cache: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    with cache.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            out[row["game_id"]] = (row["fox_rank"], row["digest"])
    return out


def apply(projected: Path, guarded_out: Path, cache: dict[str, tuple[str, str]], test_set: set[str]) -> dict:
    stats = Counter()
    hits_by_rank: Counter = Counter()
    kept_by_label: Counter = Counter()
    with projected.open("r", encoding="utf-8-sig", newline="") as fh, \
            guarded_out.open("w", encoding="utf-8", newline="") as out:
        reader = csv.DictReader(fh)
        w = csv.DictWriter(out, fieldnames=reader.fieldnames, lineterminator="\n")
        w.writeheader()
        for row in reader:
            stats["rows_in"] += 1
            info = cache.get(row["game_id"])
            if info is None:
                stats["missing_in_cache"] += 1
                w.writerow(row)
                kept_by_label[row["rank"]] += 1
                continue
            fox_rank, digest = info
            if digest and digest in test_set:
                stats["test_hit_dropped"] += 1
                hits_by_rank[fox_rank] += 1
                continue
            if not digest:
                stats["unparseable_kept"] += 1
            stats["rows_out"] += 1
            kept_by_label[row["rank"]] += 1
            w.writerow(row)
    return {"stats": dict(stats), "hits_by_source_rank": dict(sorted(hits_by_rank.items())),
            "rows_out_by_label": dict(kept_by_label)}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash-input")
    h.add_argument("--src", type=Path, required=True)
    h.add_argument("--cache", type=Path, required=True)
    a = sub.add_parser("apply")
    a.add_argument("--cache", type=Path, required=True)
    a.add_argument("--projected", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--log", type=Path, required=True)
    args = ap.parse_args()
    if args.cmd == "hash-input":
        print(json.dumps(hash_input(args.src, args.cache)))
        return 0
    test_set = load_test_hashes()
    cache = load_cache(args.cache)
    res = apply(args.projected, args.out, cache, test_set)
    res.update(test_hashes_loaded=len(test_set), projected=str(args.projected), guarded=str(args.out))
    args.log.parent.mkdir(parents=True, exist_ok=True)
    args.log.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
