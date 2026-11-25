# T-438 (ADR-021) copy: --include-folds added; default 0-6 keeps the original behaviour. See CHANGES.md.
"""Precompute fold-safe Task 2 GoRankResNet features into uint8 NumPy shards.

Fold assignment is applied from player_id before SGF text is submitted to a
worker. Fold 9 IDs are not included in the assignment map and are never parsed.
All outputs are placed in the ignored runs/r2_gpu/cache tree.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parent  # T-438: explicit; parents[2] is wrong outside the legacy tree (same value)
NOPE_ROOT = BUNDLE
for _path in (ROOT, NOPE_ROOT):
    if str(_path) not in os.sys.path:
        os.sys.path.insert(0, str(_path))
HANDOFF = BUNDLE
ASSIGNMENT = HANDOFF / "fold_assignment_v1.json"
SAFE_CACHE = ROOT / "runs/r2_gpu/cache/training_fold0_7"
VAL_QUESTIONS = HANDOFF / "val_questions_task2.json"
OFFICIAL_TESTS = ROOT / "data" / "official_tests" / "task2"
OUT = Path(os.environ.get("T2_CACHE_OUT", str(ROOT / "cache_out")))
EXPECTED_ASSIGNMENT_SHA = "124b53803757"
DEFAULT_FOLDS = "0-6"
REFIT_FOLDS = "0-6,8,9"  # T-438 / ADR-021: Fold 8 and 9 games are training data; Fold 7 stays OOF
TRAIN_PART_DEFAULT = "train_folds_0_6"
TRAIN_PART_REFIT = "train_folds_0_6_8_9"
SPLIT_MANIFEST = HANDOFF / "split_manifest_v1.json"
F89_TRAIN_DIR = ROOT / "data" / "training"
RANK_ROW_BYTES = 500 * 19 * 19
# 702,111 (F0-6) + 206,670 (F8+F9 dropped rows in training_fold0_7/cache_manifest.json)
# + 91,219 (F7) + 5,000 (F8 questions) + 10,000 (official test)
REFIT_EXPECTED_ROWS = 1_015_000
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
CHUNK = 256
PARSER = None


def init_parser() -> None:
    global PARSER
    from tools.baseline_task2 import SGFParseRankPrediction
    PARSER = SGFParseRankPrediction()


def parse_sgf(sgf: str) -> np.ndarray:
    global PARSER
    if PARSER is None:
        init_parser()
    features, error = PARSER.features_from_sgf_content(sgf)
    if error is not None or features is None:
        raise ValueError(f"SGF feature parsing failed: {error}")
    result = np.asarray(features)
    if result.shape != (500, 19, 19):
        raise ValueError(f"unexpected feature shape {result.shape}")
    if result.dtype != np.uint8:
        result = result.astype(np.uint8)
    return result


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class ShardWriter:
    def __init__(self, root: Path, partition: str, chunk_size: int = CHUNK):
        self.root = root / partition
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunk_size = chunk_size
        self.features: list[np.ndarray] = []
        self.labels: list[int] = []
        self.meta: list[dict] = []
        self.shards: list[dict] = []
        self.index = 0

    def add(self, feature: np.ndarray, label: int | None, meta: dict) -> None:
        self.features.append(feature)
        if label is not None:
            self.labels.append(label)
        self.meta.append(meta)
        if len(self.features) >= self.chunk_size:
            self.flush()

    def flush(self) -> None:
        if not self.features:
            return
        prefix = f"shard_{self.index:06d}"
        x = np.stack(self.features).astype(np.uint8, copy=False)
        xp = self.root / f"{prefix}_x.npy"
        np.save(xp, x, allow_pickle=False)
        entry = {"features": xp.name, "count": len(x), "shape": list(x.shape), "dtype": "uint8"}
        if self.labels:
            yp = self.root / f"{prefix}_y.npy"
            np.save(yp, np.asarray(self.labels, dtype=np.uint8), allow_pickle=False)
            entry["labels"] = yp.name
        mp = self.root / f"{prefix}_meta.jsonl"
        with mp.open("w", encoding="utf-8", newline="\n") as f:
            for row in self.meta:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.shards.append(entry)
        self.index += 1
        self.features.clear(); self.labels.clear(); self.meta.clear()

    def finish(self) -> dict:
        self.flush()
        return {"count": sum(x["count"] for x in self.shards), "shards": self.shards}


def parse_records(writer: ShardWriter, records: list[dict], pool: ProcessPoolExecutor) -> int:
    if not records:
        return 0
    # bounded batches prevent SGF strings or feature arrays from accumulating.
    features = pool.map(parse_sgf, (r["sgf"] for r in records), chunksize=2)
    n = 0
    for record, feature in zip(records, features):
        writer.add(feature, record.get("label"), {k: v for k, v in record.items() if k != "sgf"})
        n += 1
    return n


def include_mode(spec: str) -> bool:
    if spec == DEFAULT_FOLDS:
        return False
    if spec == REFIT_FOLDS:
        return True
    raise ValueError(f"--include-folds must be {DEFAULT_FOLDS!r} or {REFIT_FOLDS!r}; Fold 7 is never training data")


def fold_lookup(refit: bool, player_fold: dict) -> dict:
    """Default: the unchanged 0-7 assignment. Refit: also Fold 8/9 players from split_manifest_v1.json."""
    if not refit:
        return player_fold
    split = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
    lookup = dict(player_fold)
    for pid in split["inner_val_players"]:
        lookup[str(pid)] = 8
    for pid in split["outer_holdout_players"]:
        lookup[str(pid)] = 9
    if len(lookup) != len(player_fold) + len(split["inner_val_players"]) + len(split["outer_holdout_players"]):
        raise ValueError("Fold 8/9 player lists overlap the 0-7 assignment")
    return lookup


def refit_disk_guard(out_dir: Path, expected_rows: int = REFIT_EXPECTED_ROWS) -> None:
    probe = out_dir
    while not probe.exists():
        probe = probe.parent
    need = expected_rows * RANK_ROW_BYTES * 1.05
    free = shutil.disk_usage(probe).free
    if free < need:
        raise OSError(f"refit cache needs ~{need / 1e9:.0f} GB free on {probe}; only {free / 1e9:.0f} GB")


def dry_run(args, refit: bool) -> int:
    assignment = json.loads(ASSIGNMENT.read_text(encoding="utf-8"))
    lookup = fold_lookup(refit, assignment["train_player_fold"])
    source_root = args.source_dir or (args.train_dir if refit else SAFE_CACHE)
    train_partition = TRAIN_PART_REFIT if refit else TRAIN_PART_DEFAULT
    seen = 0
    for rank in RANKS:
        with (source_root / f"train_{rank}.csv").open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if seen >= args.dry_run_rows:
                    break
                pid = row["player_id"]
                if pid not in lookup:
                    rec = {"row": seen, "rank": rank, "fold": None, "target": None, "error": "unassigned"}
                else:
                    fold = int(lookup[pid])
                    rec = {"row": seen, "rank": rank, "fold": fold,
                           "target": "tune_fold_7" if fold == 7 else train_partition}
                print(json.dumps(rec), flush=True)
                seen += 1
        if seen >= args.dry_run_rows:
            break
    print(json.dumps({"rows": seen, "include_folds": args.include_folds, "source": str(source_root)}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=CHUNK)
    ap.add_argument("--limit", type=int, default=0, help="safe parser benchmark limit; 0 means full cache")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--include-folds", default=DEFAULT_FOLDS,
                    help="0-6 (original) or 0-6,8,9 (ADR-021 refit; Fold 7 stays OOF)")
    ap.add_argument("--source-dir", type=Path, default=None,
                    help="dir with train_<rank>.csv; default: safe 0-7 cache (0-6) or --train-dir (refit)")
    ap.add_argument("--train-dir", type=Path, default=F89_TRAIN_DIR)
    ap.add_argument("--official-tests-dir", type=Path, default=OFFICIAL_TESTS)
    ap.add_argument("--skip-missing-test", action="store_true",
                    help="skip fold8_questions / official_test if their source files are absent")
    ap.add_argument("--dry-run-rows", type=int, default=0,
                    help="route the first N rows and exit: no SGF parse, no writes")
    args = ap.parse_args()
    refit = include_mode(args.include_folds)
    if args.dry_run_rows:
        return dry_run(args, refit)
    if args.workers < 1 or args.workers > 16:
        raise ValueError(f"--workers must be in [1, 16]; got {args.workers}")
    out_dir = args.out_dir.resolve()
    if refit and out_dir.name == "t2_uint8_shards_v1":
        raise ValueError("refit writes a NEW cache dir; the old t2_uint8_shards_v1 is never touched")
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite feature cache {out_dir}")
    has_val_q = VAL_QUESTIONS.is_file()
    has_official_test = all((args.official_tests_dir / f"rank_prediction_test_{s}.csv").is_file()
                            for s in ("public", "private"))
    if not args.limit and not args.skip_missing_test:
        if not has_val_q:
            raise FileNotFoundError(f"missing {VAL_QUESTIONS}; pass --skip-missing-test to skip")
        if not has_official_test:
            raise FileNotFoundError(f"missing official test CSVs in {args.official_tests_dir}; pass --skip-missing-test to skip")
    if refit and not args.limit:
        expected_rows = 1_000_000 + (5_000 if has_val_q else 0) + (10_000 if has_official_test else 0)
        refit_disk_guard(out_dir, expected_rows=expected_rows)
    assignment = json.loads(ASSIGNMENT.read_text(encoding="utf-8"))
    if not str(assignment.get("sha256_of_assignment", "")).startswith(EXPECTED_ASSIGNMENT_SHA):
        raise ValueError("Fold assignment digest does not match dispatch specification")
    player_fold = assignment["train_player_fold"]
    if len(player_fold) != 6407 or set(player_fold.values()) != set(range(8)):
        raise ValueError("Unexpected Fold 0-7 player assignment")
    safe_manifest_path = SAFE_CACHE / "cache_manifest.json"
    safe_manifest_sha = None
    if safe_manifest_path.is_file():
        cache_manifest = json.loads(safe_manifest_path.read_text(encoding="utf-8"))
        if cache_manifest.get("fold9_games_written_or_featurized") != 0:
            raise ValueError("Safe training cache manifest does not prove zero Fold 9 games")
        safe_manifest_sha = sha256(safe_manifest_path)
    elif not refit:
        raise FileNotFoundError(f"Safe training cache manifest not found: {safe_manifest_path}")
    lookup = fold_lookup(refit, player_fold)
    train_partition = TRAIN_PART_REFIT if refit else TRAIN_PART_DEFAULT
    source_root = args.source_dir or (args.train_dir if refit else SAFE_CACHE)
    official_dir = args.official_tests_dir
    f9_seen = 0
    out_dir.mkdir(parents=True)
    names = [train_partition, "tune_fold_7"]
    if has_val_q:
        names.append("fold8_questions")
    if has_official_test:
        names.append("official_test")
    writers = {name: ShardWriter(out_dir, name, args.chunk_size) for name in names}
    started = time.perf_counter()
    counts = {k: 0 for k in writers}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_parser) as pool:
        safe_seen = 0
        next_progress = 10000
        for rank in RANKS:
            path = source_root / f"train_{rank}.csv"
            pending: list[dict] = []
            def flush_pending() -> None:
                nonlocal pending
                groups = {train_partition: [], "tune_fold_7": []}
                for rec in pending:
                    groups["tune_fold_7" if rec["fold"] == 7 else train_partition].append(rec)
                for target, group in groups.items():
                    counts[target] += parse_records(writers[target], group, pool)
                pending = []
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    pid = row["player_id"]
                    # Filter on player ID before accessing the SGF payload.
                    if pid not in lookup:
                        raise ValueError(f"Unassigned player ID in safe fold-0..7 cache: {pid}")
                    fold = int(lookup[pid])
                    if fold == 9:
                        f9_seen += 1
                    target = "tune_fold_7" if fold == 7 else train_partition
                    pending.append({"sgf": row["sgf_content"], "label": RANKS.index(rank),
                                    "player_id": pid, "game_id": row["game_id"], "rank": rank, "fold": fold})
                    safe_seen += 1
                    if len(pending) >= 128:
                        flush_pending()
                    if safe_seen >= next_progress:
                        elapsed = time.perf_counter() - started
                        done = sum(counts.values())
                        print(f"progress safe_training_rows={safe_seen} features={done} games_per_sec={done/max(elapsed,1e-9):.1f}", flush=True)
                        next_progress += 10000
                    if args.limit and safe_seen >= args.limit:
                        break
            if pending:
                flush_pending()
            if args.limit and safe_seen >= args.limit:
                break

        if not args.limit and has_val_q:
            # Fold-8 input is questions only; no Fold-8 ground truth is opened here.
            questions = json.loads(VAL_QUESTIONS.read_text(encoding="utf-8"))
            batch = []
            for q in questions:
                qid = str(q["question_id"])
                for game_idx, game in enumerate(q["games"]):
                    batch.append({"sgf": str(game["sgf_content"]), "question_id": qid,
                                  "game_index": game_idx, "partition": "fold8_questions"})
                    if len(batch) >= 128:
                        counts["fold8_questions"] += parse_records(writers["fold8_questions"], batch, pool); batch = []
            if batch:
                counts["fold8_questions"] += parse_records(writers["fold8_questions"], batch, pool)

        if not args.limit and has_official_test:
            # Official public/private T2 test CSVs are read-only; only SGFs go to parser workers.
            batch = []
            for split in ("public", "private"):
                path = official_dir / f"rank_prediction_test_{split}.csv"
                with path.open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        qid = str(row["question_id"])
                        for i in range(1, int(row["num_games"]) + 1):
                            batch.append({"sgf": row[f"sgf_{i}"], "question_id": qid,
                                          "game_index": i - 1, "split": split, "partition": "official_test"})
                            if len(batch) >= 128:
                                counts["official_test"] += parse_records(writers["official_test"], batch, pool); batch = []
            if batch:
                counts["official_test"] += parse_records(writers["official_test"], batch, pool)
    details = {name: writer.finish() for name, writer in writers.items()}
    elapsed = time.perf_counter() - started
    total = sum(counts.values())
    manifest = {
        "format": "uint8-npy-mmap-shards-v1", "assignment_digest": assignment["sha256_of_assignment"],
        "workers": args.workers, "chunk_size": args.chunk_size, "counts": counts, "shards": details,
        "images_per_second": total / max(elapsed, 1e-9), "elapsed_seconds": elapsed,
        "disk_bytes": sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()),
        "train_folds": list(range(7)), "tune_fold": 7, "fold8_questions_only": has_val_q,
        "official_test_shards": has_official_test, "fold9_sgfs_read_or_featurized": 0,
        "source_cache_manifest_sha256": safe_manifest_sha,
    }
    if refit:
        manifest.update({"include_folds": args.include_folds, "adr": "ADR-021",
                         "train_partition": train_partition, "train_folds": [0, 1, 2, 3, 4, 5, 6, 8, 9],
                         "fold8_in_training": True, "fold9_sgfs_read_or_featurized": f9_seen,
                         "train_source_dir": str(source_root), "official_tests_dir": str(official_dir)})
    (out_dir / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
