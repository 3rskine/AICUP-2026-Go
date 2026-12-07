"""Validate a T2 contract folder before you score it or open a PR.

    python tools/check_contract.py members/<ID>/results/T-012-perk-temp/contract

Checks: the four files exist, the shapes are right, every row is a probability distribution,
and the question IDs and their order match the shared pool exactly. Exit code 0 = OK.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "shared" / "t2_pool" / "RESNET-D4"
FILES = ("fold7_probs.npy", "test_probs.npy", "fold7_ids.csv", "test_ids.csv")
FORBIDDEN = ("fold8_probs.npy", "fold8_ids.csv", "fold9_probs.npy")


def ids(p: Path) -> list[str]:
    with p.open(encoding="utf-8-sig", newline="") as f:
        return [r["question_id"] for r in csv.DictReader(f)]


def check(d: Path) -> list[str]:
    errs = []
    for f in FILES:
        if not (d / f).exists():
            errs.append(f"missing {f}")
    for f in FORBIDDEN:
        if (d / f).exists():
            errs.append(f"{f} must not be in a contract (Fold 8/9 are not for teammates)")
    if errs:
        return errs
    for name, n in (("fold7", 1148), ("test", 800)):
        a = np.load(d / f"{name}_probs.npy", allow_pickle=False)
        if a.shape != (n, 10):
            errs.append(f"{name}_probs.npy shape {a.shape}, expected ({n}, 10)")
            continue
        if not np.isfinite(a).all() or (a < 0).any():
            errs.append(f"{name}_probs.npy has NaN/inf/negative values")
        s = a.sum(axis=1)
        if np.abs(s - 1).max() > 1e-3:
            errs.append(f"{name}_probs.npy rows do not sum to 1 (max error {np.abs(s - 1).max():.4f})")
        if ids(d / f"{name}_ids.csv") != ids(REF / f"{name}_ids.csv"):
            errs.append(f"{name}_ids.csv differs from the shared pool (IDs or order)")
    meta = d / "contract.json"
    if not meta.exists():
        errs.append("missing contract.json (model_id, train_folds, seed, command)")
    else:
        m = json.loads(meta.read_text(encoding="utf-8"))
        bad = [f for f in m.get("train_folds", []) if int(f) not in range(8)]
        if bad:
            errs.append(f"train_folds contains {bad}: only folds 0-7 may be used")
        if 7 in [int(f) for f in m.get("train_folds", [])]:
            errs.append("train_folds contains 7: fold7_probs must be out-of-fold predictions")
    return errs


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    errs = check(Path(sys.argv[1]))
    for e in errs:
        print("FAIL", e)
    print("OK" if not errs else f"{len(errs)} problem(s)")
    sys.exit(1 if errs else 0)
