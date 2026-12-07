"""Score only the PM-provided shared Fold-7 question truth after probs exist."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRUTH = Path(r"<DESKTOP>\NOPE_AICUP\dispatch\_shared_t2_fold7_questions.json.truth.json")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJACENT = math.exp(-1)


def decode(p):
    reward = np.zeros((10, 10), dtype=np.float64)
    for t in range(10):
        for pred in range(10):
            d = abs(t - pred)
            reward[t, pred] = 1 if d == 0 else ADJACENT if d == 1 else 0
    return int(np.argmax(np.asarray(p, dtype=np.float64) @ reward))


def cluster_ci(scores, player_ids, seed=20261105, n_boot=5000):
    groups = {}
    for i, pid in enumerate(player_ids):
        groups.setdefault(pid, []).append(i)
    names = sorted(groups)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        picked = rng.choice(names, size=len(names), replace=True)
        ix = [i for pid in picked for i in groups[str(pid)]]
        vals[b] = scores[ix].mean()
    return [float(x) for x in np.quantile(vals, [0.025, 0.975])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probs-npz", type=Path, required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--metrics-json", type=Path, required=True)
    ap.add_argument("--truth-path", type=Path, default=TRUTH)
    args = ap.parse_args()
    if not args.probs_npz.is_file():
        raise FileNotFoundError("Refusing to read Fold-7 truth before probability predictions exist")
    pred = np.load(args.probs_npz, allow_pickle=False)
    ids = [str(x) for x in pred["question_ids"].tolist()]
    if len(ids) != 1148 or len(set(ids)) != len(ids):
        raise ValueError("Shared Fold-7 predictions must have 1,148 unique question IDs")
    mean = np.asarray(pred["mean_probs"], dtype=np.float64)
    sumlog = np.asarray(pred["sumlog_probs"], dtype=np.float64)
    # The only shared-question truth read occurs here, after both probability
    # variants have been saved and validated.
    truth = json.loads(args.truth_path.read_text(encoding="utf-8"))
    if set(ids) != set(truth):
        raise ValueError("Fold-7 prediction IDs do not match scorer truth IDs")
    labels = np.asarray([RANKS.index(str(truth[q]["rank"])) for q in ids], dtype=np.int64)
    players = [str(truth[q]["player_id"]) for q in ids]
    if any(not x for x in players):
        raise ValueError("Fold-7 scorer truth lacks player IDs")
    metrics = {}
    for name, probs in (("mean", mean), ("sumlog", sumlog)):
        if probs.shape != (len(ids), 10) or np.max(np.abs(probs.sum(axis=1) - 1)) > 1e-5:
            raise ValueError(f"Invalid {name} probability matrix")
        decoded = np.asarray([decode(p) for p in probs], dtype=np.int64)
        distance = np.abs(labels - decoded)
        scores = np.where(distance == 0, 1.0, np.where(distance == 1, ADJACENT, 0.0))
        metrics[name] = {"official_reward": float(scores.mean()),
                         "reward_ci95_player_cluster": cluster_ci(scores, players),
                         "exact": int((distance == 0).sum()), "adjacent": int((distance == 1).sum()),
                         "questions": len(ids)}
    prior = json.loads(args.metrics_json.read_text(encoding="utf-8")) if args.metrics_json.exists() else {}
    prior.update({"epoch": args.epoch, "fold7_official_reward_mean": metrics["mean"]["official_reward"],
                  "fold7_official_reward_sumlog": metrics["sumlog"]["official_reward"],
                  "fold7_mean_reward": metrics["mean"]["official_reward"],
                  "fold7_sumlog_reward": metrics["sumlog"]["official_reward"],
                  "fold7_mean_exact": metrics["mean"]["exact"],
                  "fold7_sumlog_exact": metrics["sumlog"]["exact"],
                  "fold7_mean_score": metrics["mean"], "fold7_sumlog_score": metrics["sumlog"],
                  "shared_question_truth_read_after_probabilities": True, "fold8_truth_read": False,
                  "fold9_read_or_featurized": 0})
    args.metrics_json.write_text(json.dumps(prior, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(prior, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
