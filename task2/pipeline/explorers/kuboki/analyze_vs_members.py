"""T-final-kuboki: correlation and error complementarity of the simplified variant vs the strongest existing members.

Reads only Fold 7 out-of-fold probabilities from shared/t2_pool (Folds 0-6 trained) and the contract written by
run_simplified.py. Never reads Fold 8 or Fold 9. Prints one JSON document to stdout.

Usage: python -I members/3rskine/code/T-final-kuboki/analyze_vs_members.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

for _p in (r"<USER_HOME>\AppData\Roaming\Python\Python314\site-packages", r"C:\Python314\Lib\site-packages"):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
POOL = REPO / "shared" / "t2_pool"
SPLITS = REPO / "shared" / "splits"
CONTRACT = REPO / "members" / "3rskine" / "results" / "T-final-kuboki" / "contract"
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJ = math.exp(-1.0)
PAYOFF = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0, 1.0,
                  np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0))
N_BOOT = 2000


def read_ids(p: Path) -> list[str]:
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return [r["question_id"] for r in csv.DictReader(f)]


def decode(p: np.ndarray):
    return np.argmax(p @ PAYOFF.T, axis=1)


def reward(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


def main() -> int:
    f7_ids = read_ids(POOL / "RESNET-D4" / "fold7_ids.csv")
    truth = json.loads((SPLITS / "t2_fold7_truth.json").read_text(encoding="utf-8-sig"))
    y = np.array([RANKS.index(truth[q]["rank"]) for q in f7_ids], dtype=np.int64)
    order = json.loads((POOL / "POOL_ORDER.json").read_text(encoding="utf-8"))

    members = {}
    for name in order:
        p = np.load(POOL / name / "fold7_probs.npy").astype(np.float64)
        members[name] = p
    ours = np.load(CONTRACT / "fold7_probs.npy").astype(np.float64)
    ours_name = "KUBOKI-SIMPL-HSL-B28-LGBM"

    standalone = {}
    for name, p in members.items():
        r = reward(decode(p), y)
        standalone[name] = {"reward": float(r.mean()), "exact": float((decode(p) == y).mean())}
    r_ours = reward(decode(ours), y)
    standalone_ours = {"reward": float(r_ours.mean()), "exact": float((decode(ours) == y).mean())}

    family = [n for n in order if ("B28" in n or "HSL" in n)]
    top_family = sorted(family, key=lambda n: -standalone[n]["reward"])[:5]
    top_any = sorted(order, key=lambda n: -standalone[n]["reward"])[:5]
    compare = list(dict.fromkeys(top_family + top_any))

    rng = np.random.default_rng(11)
    boot_idx = rng.integers(0, len(y), size=(N_BOOT, len(y)))
    e_ours = ours @ np.arange(10)
    rows = []
    for name in compare:
        p = members[name]
        pred_m = decode(p)
        r_m = reward(pred_m, y)
        e_m = p @ np.arange(10)
        geo = np.sqrt(ours * p)
        geo = geo / geo.sum(axis=1, keepdims=True)
        r_geo = reward(decode(geo), y)
        diff_geo = r_geo - r_m
        m_all = diff_geo[boot_idx].mean(axis=1)
        exact_ours = (decode(ours) == y)
        exact_m = (pred_m == y)
        rows.append({
            "member": name,
            "member_standalone_reward": standalone[name]["reward"],
            "member_standalone_exact": standalone[name]["exact"],
            "pearson_reward_vector": float(np.corrcoef(r_ours, r_m)[0, 1]),
            "pearson_expected_rank": float(np.corrcoef(e_ours, e_m)[0, 1]),
            "decoded_agreement": float((decode(ours) == pred_m).mean()),
            "pearson_error_indicator": float(np.corrcoef(1 - r_ours, 1 - r_m)[0, 1]) if np.std(1 - r_ours) > 0 and np.std(1 - r_m) > 0 else None,
            "both_exact": int((exact_ours & exact_m).sum()),
            "ours_only_exact": int((exact_ours & ~exact_m).sum()),
            "member_only_exact": int((~exact_ours & exact_m).sum()),
            "both_wrong": int((~exact_ours & ~exact_m).sum()),
            "oracle_of_two_reward": float(np.maximum(r_ours, r_m).mean()),
            "geo_blend_reward": float(r_geo.mean()),
            "geo_blend_minus_member_reward": float(diff_geo.mean()),
            "geo_blend_minus_member_ci95": [float(np.percentile(m_all, 2.5)), float(np.percentile(m_all, 97.5))],
        })
    out = {
        "ours": ours_name,
        "ours_standalone": standalone_ours,
        "n_questions": int(len(y)),
        "top_family_by_standalone": [{"member": n, "reward": standalone[n]["reward"]} for n in top_family],
        "top_any_by_standalone": [{"member": n, "reward": standalone[n]["reward"]} for n in top_any],
        "pool_standalone_reward_range": [min(v["reward"] for v in standalone.values()), max(v["reward"] for v in standalone.values())],
        "comparisons": rows,
        "note": "standalone = full Fold 7 decoded reward of each contract's fold7_probs (not the nested judge); "
                "geo_blend = normalized sqrt(p_ours * p_member), decoded the same way",
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
