"""#437 v118 (E4 fine-tune): render the v117D external Fox rows into uint8 shards.

Renderer: legacy precompute_t2_features.parse_sgf (scripts/r2_gpu, unmodified). Same features
(500x19x19 uint8) as the official Folds 0-6 cache t2_uint8_shards_v1.

Rules applied:
- No fold assignment is needed: every fox_ player_id must be absent from handoff_v2/fold_assignment_v1.json
  (checked; any hit aborts). Fold 7, Fold 8 and Fold 9 are never read.
- Test-hash guard (same method as test_hash_guard_v117.py): a row is dropped when its SGF move-hash is among
  the official TEST hashes in research/fox/official_hashes.sqlite (source='test').
- Train-hash overlap is counted and logged, not dropped (team rule, v117 guard).
- Rows whose SGF fails to parse are dropped and counted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LEGACY = Path(r"<WORKSPACE>\NOPE_AICUP\data\legacy\aicup-wt-gpu")
FOX_DIR = Path(r"<WORKSPACE>\NOPE_AICUP\research\fox")
ASSIGN = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\fold_assignment_v1.json")
SRC = Path(r"<WORKSPACE>\AICUP-2026-Go\members\3rskine\data\T-437-fox-official-map\v117D\fox_ogs_v117d.csv")
DB = FOX_DIR / "official_hashes.sqlite"
PART = "train_external_fox_v117d"
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
BATCH = 512

sys.path.insert(0, str(LEGACY / "scripts" / "r2_gpu"))
sys.path.insert(0, str(LEGACY))
sys.path.insert(0, str(FOX_DIR))
csv.field_size_limit(10 ** 9)


def _init_worker() -> None:
    import precompute_t2_features as P  # legacy renderer, unmodified
    P.init_parser()


def _work(sgf: str):
    import precompute_t2_features as P
    from test_hashes import sgf_hash
    try:
        digest = sgf_hash(sgf)
    except Exception:
        digest = ""
    try:
        feat = P.parse_sgf(sgf)
        return digest, feat, None
    except Exception as exc:  # noqa: BLE001 - counted and logged, row dropped
        return digest, None, f"{type(exc).__name__}: {exc}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    global SRC, PART
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=SRC, help="external CSV (player_id,game_id,rank,color,sgf_content)")
    ap.add_argument("--part", default=PART, help="partition name written into the manifest")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N rows")
    args = ap.parse_args()
    SRC, PART = args.src, args.part  # module globals; only main() reads them (workers do not)
    out = args.out_dir.resolve()
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")

    pf = json.loads(ASSIGN.read_text(encoding="utf-8"))["train_player_fold"]
    with sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True) as db:
        test_set = {r[0] for r in db.execute("SELECT hash FROM hashes WHERE source = 'test'")}
        train_set = {r[0] for r in db.execute("SELECT hash FROM hashes WHERE source = 'train'")}

    import precompute_t2_features as P
    out.mkdir(parents=True)
    writer = P.ShardWriter(out, PART, chunk_size=256)
    stats: Counter = Counter()
    label_counts: Counter = Counter()
    errors: Counter = Counter()
    started = time.perf_counter()

    def process(batch, pool):
        results = pool.map(_work, [r["sgf_content"] for r in batch], chunksize=4)
        for row, (digest, feat, err) in zip(batch, results):
            if digest and digest in test_set:
                stats["test_hash_dropped"] += 1
                continue
            if digest and digest in train_set:
                stats["train_hash_overlap_kept"] += 1
            if feat is None:
                stats["parse_error_dropped"] += 1
                errors[err.split(":")[0]] += 1
                continue
            writer.add(feat, RANKS.index(row["rank"]),
                       {"player_id": row["player_id"], "game_id": row["game_id"], "rank": row["rank"],
                        "fold": None, "partition": PART})
            stats["kept"] += 1
            label_counts[row["rank"]] += 1

    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        batch: list[dict] = []
        with SRC.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if args.limit and stats["rows_in"] >= args.limit:
                    break
                stats["rows_in"] += 1
                if row["player_id"] in pf:
                    raise ValueError(f"external player_id collides with fold assignment: {row['player_id']}")
                if row["rank"] not in RANKS:
                    raise ValueError(f"unknown rank label {row['rank']!r}")
                batch.append(row)
                if len(batch) >= BATCH:
                    process(batch, pool)
                    batch = []
                    if stats["rows_in"] % 5120 == 0:
                        print(f"progress rows_in={stats['rows_in']} kept={stats['kept']} "
                              f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        if batch:
            process(batch, pool)

    details = writer.finish()
    elapsed = time.perf_counter() - started
    manifest = {
        "format": "uint8-npy-mmap-shards-v1",
        "partition": PART,
        "ticket": "T-437 v118 (E4 fine-tune with external rows)",
        "source_csv": str(SRC),
        "source_csv_sha256": sha256(SRC),
        "renderer": "legacy scripts/r2_gpu/precompute_t2_features.py parse_sgf (unmodified)",
        "shape": [500, 19, 19],
        "stats": dict(stats),
        "parse_errors_by_type": dict(errors),
        "label_counts": dict(label_counts),
        "counts": {PART: details["count"]},
        "shards": {PART: details},
        "fold_assignment_collisions": 0,
        "test_hash_guard": "rows whose SGF hash is in official TEST hashes are dropped",
        "fold7_read": False,
        "fold8_read": False,
        "fold9_sgfs_read_or_featurized": 0,
        "elapsed_seconds": elapsed,
        "rows_per_second": stats["rows_in"] / max(elapsed, 1e-9),
    }
    (out / "cache_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("stats", "parse_errors_by_type", "label_counts", "counts",
                                                 "elapsed_seconds")}, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
