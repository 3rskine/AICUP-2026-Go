"""T-final-hmoe step 3: write the T2 contract for the method chosen in Phase A (no test-set or Fold 8/9 use).

    python build_contract.py <results_dir> <flat|hard|soft> <contract_out_dir>

Reads probs_fold7_all_methods.npz and probs_test_all_methods.npz written by train_hmoe.py, and the
question-ID order of the shared pool (shared/t2_pool/RESNET-D4). Output: fold7_probs.npy, test_probs.npy,
fold7_ids.csv, test_ids.csv, contract.json (train_folds 0-6 only). The probabilities are clipped to
[1e-7, 1] and renormalised, the same as tools/score_t2 contracts from the other members.
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
REF = REPO / "shared" / "t2_pool" / "RESNET-D4"


def norm(a):
    a = np.clip(a.astype(np.float64), 1e-7, 1.0)
    return (a / a.sum(axis=1, keepdims=True)).astype(np.float32)


def main():
    res_dir, method, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    assert method in ("flat", "hard", "soft")
    out.mkdir(parents=True, exist_ok=True)
    f7 = np.load(res_dir / "probs_fold7_all_methods.npz")[method]
    te = np.load(res_dir / "probs_test_all_methods.npz")[method]
    assert f7.shape == (1148, 10) and te.shape == (800, 10), (f7.shape, te.shape)
    np.save(out / "fold7_probs.npy", norm(f7))
    np.save(out / "test_probs.npy", norm(te))
    for name in ("fold7", "test"):
        shutil.copyfile(REF / f"{name}_ids.csv", out / f"{name}_ids.csv")
    meta = {
        "model_id": f"HMOE-{method.upper()}-LGBM",
        "method": method,
        "description": "Hierarchical MoE test (T-final-hmoe): stage-1 LightGBM band orchestrator (D-A, 1D-3D, 4D-6D), "
                       "stage-2 per-band LightGBM experts, 5 player-bootstrap bags, B28-KATAGO-FUSED feature set (1751 dims).",
        "train_folds": [0, 1, 2, 3, 4, 5, 6],
        "seeds": [20261106, 20261117, 20261143, 20261204, 20261212],
        "selection": "Phase A: method chosen on Fold 6 inner split (train folds 0-5); Fold 7 not used for the choice.",
        "command": "python members/3rskine/code/T-final-hmoe/train_hmoe.py --qfile <scratch>/questions_v1.npz "
                   "--out members/3rskine/results/T-final-hmoe --bags 5; "
                   f"python members/3rskine/code/T-final-hmoe/build_contract.py members/3rskine/results/T-final-hmoe {method} <contract_dir>",
        "fold8_or_fold9_read": False,
    }
    (out / "contract.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("contract written:", out, meta["model_id"])


if __name__ == "__main__":
    main()
