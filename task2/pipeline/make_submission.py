"""Build the official T2 submission from the shared contract pool."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Keep numerical libraries within the single-CPU-worker budget.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "task2_rank_prediction" / "tools"))
sys.path.insert(0, str(ROOT.parent / "common"))
sys.path.insert(0, str(ROOT / "pipeline" / "postproc_and_trees"))

import score_t2  # Reuse the judge's method identifier.
import pm_nested_ensemble_judge_v2 as judge  # Reuse its Caruana and reward implementation.
from stable_groupkfold import StableGroupKFold

POOL = ROOT / "shared" / "t2_pool"
SPLITS = ROOT / "shared" / "splits"
OFFICIAL_TEST = SPLITS / "t2_test"
RANKS = judge.RANKS
BOOTSTRAP_ROUNDS = 1000
GEOM_FULL_SEED = 20269999
PUBLIC_SCORE = 0.6609


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return [row["question_id"] for row in csv.DictReader(handle)]


def read_official_test_ids() -> list[str]:
    ids = []
    for name in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        path = OFFICIAL_TEST / name
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            ids.extend(row["question_id"] for row in csv.DictReader(handle))
    return ids


def contract_dirs(extra_contracts: list[Path]) -> list[Path]:
    order_path = POOL / "POOL_ORDER.json"
    names = json.loads(order_path.read_text(encoding="utf-8"))
    dirs = [POOL / name for name in names]
    extras = sorted((p.resolve() for p in extra_contracts), key=lambda p: p.name.upper())
    if len({p.name.upper() for p in dirs + extras}) != len(dirs + extras):
        raise ValueError("Contract directory names must be unique across the pool and extras.")
    return dirs + extras


def load_contracts(dirs: list[Path]):
    names, p7, pt = [], [], []
    ref7 = read_ids(POOL / "RESNET-D4" / "fold7_ids.csv")
    ref_test = read_ids(POOL / "RESNET-D4" / "test_ids.csv")
    for directory in dirs:
        required = ("fold7_probs.npy", "test_probs.npy", "fold7_ids.csv", "test_ids.csv")
        missing = [name for name in required if not (directory / name).is_file()]
        if missing:
            raise ValueError(f"{directory}: missing {', '.join(missing)}")
        ids7 = read_ids(directory / "fold7_ids.csv")
        ids_test = read_ids(directory / "test_ids.csv")
        if ids7 != ref7 or ids_test != ref_test:
            raise ValueError(f"{directory.name}: Fold 7 or test IDs/order differ from the pool contract")
        a7 = np.load(directory / "fold7_probs.npy", allow_pickle=False).astype(np.float64)
        at = np.load(directory / "test_probs.npy", allow_pickle=False).astype(np.float64)
        for label, array, expected in (("fold7", a7, (len(ref7), 10)), ("test", at, (len(ref_test), 10))):
            if array.shape != expected or not np.isfinite(array).all() or (array < 0).any():
                raise ValueError(f"{directory.name}: invalid {label} probabilities shape/values {array.shape}")
            sums = array.sum(axis=1)
            if (sums <= 0).any():
                raise ValueError(f"{directory.name}: {label} has an empty probability row")
        np.clip(a7, 1e-7, 1.0, out=a7)
        np.clip(at, 1e-7, 1.0, out=at)
        a7 /= a7.sum(axis=1, keepdims=True)
        at /= at.sum(axis=1, keepdims=True)
        names.append(directory.name)
        p7.append(a7)
        pt.append(at)
    return names, np.stack(p7), np.stack(pt), ref7, ref_test


def load_fold7_targets(ids7: list[str]):
    truth_path = SPLITS / "t2_fold7_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8-sig"))
    missing = [question_id for question_id in ids7 if question_id not in truth]
    if missing:
        raise ValueError(f"Fold 7 truth is missing {len(missing)} IDs")
    labels = []
    groups = []
    for question_id in ids7:
        row = truth[question_id]
        if row["rank"] not in RANKS:
            raise ValueError(f"Unexpected Fold 7 rank for {question_id}")
        labels.append(RANKS.index(row["rank"]))
        groups.append(row["player_id"])
    return np.asarray(labels), np.asarray(groups)


def nested_cv_score(p7: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[list[float], float, float]:
    folds = StableGroupKFold(5).split(np.zeros(len(y)), y, groups)
    logp = np.log(np.clip(p7, 1e-7, 1.0))
    fold_scores = []
    for fold, (train, valid) in enumerate(folds):
        weights = judge.bootstrap_weights(
            p7[:, train], y[train], groups[train], BOOTSTRAP_ROUNDS,
            20269906 + fold, "geom", workers=1,
        )
        blended = softmax(np.einsum("m,mnr->nr", weights, logp[:, valid]), axis=1)
        fold_scores.append(float(judge.reward(blended, y[valid]).mean()))
        print(f"CV fold {fold + 1}/5: {fold_scores[-1]:.9f}", flush=True)
    return fold_scores, float(np.mean(fold_scores)), float(np.std(fold_scores, ddof=1))


def decode_and_validate(ids_test: list[str], probs: np.ndarray, output: Path) -> str:
    official = read_official_test_ids()
    if len(ids_test) != 800 or ids_test != official:
        raise ValueError(f"Test IDs must match the official 800-row order (got {len(ids_test)})")
    if probs.shape != (800, 10) or not np.isfinite(probs).all():
        raise ValueError(f"Invalid blended test probability shape/values: {probs.shape}")
    predictions = np.argmax(probs @ judge.PAYOFF.T, axis=1)
    rows = [[question_id, RANKS[int(rank)]] for question_id, rank in zip(ids_test, predictions)]
    if len({row[0] for row in rows}) != 800 or any(row[1] not in RANKS for row in rows):
        raise ValueError("Submission IDs are not unique or a rank label is invalid")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["question_id", "pred_rank"])
        writer.writerows(rows)
    raw = output.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf") or b"\r" in raw or raw.decode("utf-8").encode("utf-8") != raw:
        raise ValueError("Output must be UTF-8 without BOM and use LF line endings")
    with output.open("r", encoding="utf-8", newline="") as handle:
        written = list(csv.DictReader(handle))
    if len(written) != 800 or [r["question_id"] for r in written] != official:
        raise ValueError("Written submission failed the official ID/row-count check")
    if any(r["pred_rank"] not in RANKS for r in written):
        raise ValueError("Written submission contains an invalid label")
    return hashlib.sha256(raw).hexdigest()


def compare_submissions(output: Path, previous: Path) -> tuple[int, int, float]:
    def records(path: Path):
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if any("question_id" not in r or "pred_rank" not in r for r in rows):
            raise ValueError(f"{path}: expected question_id,pred_rank columns")
        return {r["question_id"]: r["pred_rank"] for r in rows}

    current, old = records(output), records(previous)
    if current.keys() != old.keys() or len(current) != 800:
        raise ValueError("Comparison files must contain the same 800 IDs")
    agreed = sum(current[key] == old[key] for key in current)
    return agreed, len(current), agreed / len(current)


def main() -> None:
    global POOL, SPLITS, OFFICIAL_TEST
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=POOL, help="Pool directory containing POOL_ORDER.json")
    parser.add_argument("--extra-contract", action="append", type=Path, default=[], help="Additional contract directory; may be repeated")
    parser.add_argument("--out", type=Path, required=True, help="Destination CSV path")
    parser.add_argument("--compare", type=Path, help="Compare generated predictions with a previous submission")
    parser.add_argument("--final-json", type=Path, default=ROOT / "task2_rank_prediction" / "FINAL.json")
    args = parser.parse_args()
    POOL = args.pool.resolve()
    SPLITS = POOL.parent / "splits"
    OFFICIAL_TEST = SPLITS / "t2_test"

    start = time.perf_counter()
    with threadpool_limits(limits=1):
        names, p7, ptest, ids7, ids_test = load_contracts(contract_dirs(args.extra_contract))
        y, groups = load_fold7_targets(ids7)
        cv_folds, cv_mean, cv_sd = nested_cv_score(p7, y, groups)
        weights = judge.bootstrap_weights(
            p7, y, groups, BOOTSTRAP_ROUNDS, GEOM_FULL_SEED, "geom", workers=1,
        )
        test_probs = softmax(np.einsum("m,mnr->nr", weights, np.log(np.clip(ptest, 1e-7, 1.0))), axis=1)
        sha256 = decode_and_validate(ids_test, test_probs, args.out)

    comparison = None
    if args.compare:
        agreed, total, rate = compare_submissions(args.out, args.compare)
        comparison = {"agreed": agreed, "total": total, "rate": rate}
        print(f"Agreement: {agreed}/{total} = {rate:.6%}")

    final = {
        "method": score_t2.METHOD,
        "contracts": names,
        "weights": {name: float(weight) for name, weight in zip(names, weights)},
        "weight_seed": GEOM_FULL_SEED,
        "bootstrap_rounds": BOOTSTRAP_ROUNDS,
        "cv": {"fold_scores": cv_folds, "mean": cv_mean, "sd": cv_sd},
        "public_score": PUBLIC_SCORE,
        "public_score_source": "Existing task2_rank_prediction/submission_task2.csv score supplied by dispatch task",
        "submission": str(args.out.resolve()),
        "submission_sha256": sha256,
        "comparison": comparison,
        "elapsed_seconds": time.perf_counter() - start,
    }
    args.final_json.parent.mkdir(parents=True, exist_ok=True)
    args.final_json.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(f"Contracts: {len(names)}")
    print(f"Nested Fold 7 CV: {cv_mean:.9f} +/- {cv_sd:.9f}")
    print(f"Weights: {len(weights)} (sum={weights.sum():.12f})")
    print(f"Rows: 800; output={args.out}")
    print(f"SHA-256: {sha256}")
    elapsed = time.perf_counter() - start
    print(f"Elapsed: {elapsed:.2f}s; throughput={len(names) * (len(ids7) + len(ids_test)) / elapsed:.2f} contract-rows/s; workers=1; GPU=unused")
    print(f"FINAL.json: {args.final_json}")


if __name__ == "__main__":
    main()
