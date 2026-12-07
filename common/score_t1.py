"""Score T1 predictions on the SIM2 simulator (a local copy of the new test2 format, built from Folds 0-7).

    python tools/score_t1.py preds_tuning.csv                     # tune on this as often as you like
    python tools/score_t1.py preds_confirm.csv --set confirm      # integrator only: confirm answers are not in the repo
    python tools/score_t1.py preds_tuning.csv --baseline parent_preds_tuning.csv   # paired comparison vs the parent

SE standard (all T1 tickets): SE is the paired-difference SE. On the same questions,
d_i = reward_new_i - reward_parent_i and SE = sd(d, ddof=1) / sqrt(n). It is NOT the SE of one model's score.
Gate printed with --baseline: tuning needs mean(d) >= max(0.005, 2.8 * SE); confirm needs mean(d) >= 0.01 (ADR-004).

preds CSV columns: question_id,top_1,top_2,top_3,top_4,top_5 (player IDs from the same SIM2 set).
Reward per question: e^-(r-1) if the true player is at rank r <= 5, else 0. Reported overall and by query size k.
"""
import argparse
import csv
import gzip
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETS = {"tuning": ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz",
        "confirm": ROOT / "shared" / "t1_sim2" / "sim2_confirm_notruth.json.gz"}


TUNING_MIN_GAIN = 0.005
TUNING_SE_MULT = 2.8
CONFIRM_MIN_GAIN = 0.01  # ADR-004


def read_preds(path: Path, cands: set) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = {r["question_id"]: [r[f"top_{i}"] for i in range(1, 6)] for r in csv.DictReader(f)}
    for q, top in rows.items():
        if len(set(top)) != 5 or not set(top) <= cands:
            sys.exit(f"{q}: top-5 must be 5 distinct candidate IDs from this set")
    return rows


def question_rewards(truth: dict, rows: dict) -> dict:
    miss = set(truth) - set(rows)
    if miss:
        sys.exit(f"{len(miss)} questions missing, e.g. {sorted(miss)[:3]}")
    out = {}
    for q, t in truth.items():
        top = rows[q]
        r = top.index(t) + 1 if t in top else 0
        out[q] = math.exp(-(r - 1)) if r else 0.0
    return out


def paired_stats(new: dict, base: dict, set_name: str = "tuning") -> dict:
    """Paired comparison on the same questions. SE is the SE of the mean per-question difference."""
    qs = sorted(set(new) & set(base))
    if len(qs) != len(new) or len(qs) != len(base) or len(qs) < 2:
        raise ValueError("new and baseline must cover the same questions (at least 2)")
    d = [new[q] - base[q] for q in qs]
    n = len(d)
    m = sum(d) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    if set_name == "confirm":
        gate, rule = CONFIRM_MIN_GAIN, "mean_diff >= 0.01 (ADR-004)"
    else:
        gate, rule = max(TUNING_MIN_GAIN, TUNING_SE_MULT * se), "mean_diff >= max(0.005, 2.8 * se_diff)"
    return {"n": n, "mean_diff": m, "sd_diff": sd, "se_diff": se, "gate": gate, "rule": rule, "pass": m >= gate}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", type=Path)
    ap.add_argument("--set", choices=SETS, default="tuning")
    ap.add_argument("--truth", type=Path, default=os.environ.get("GOTEAM_T1_CONFIRM_TRUTH"),
                    help="confirm answers (held by the integrator)")
    ap.add_argument("--baseline", type=Path, help="parent predictions on the same set: adds the paired comparison")
    a = ap.parse_args()

    d = json.load(gzip.open(SETS[a.set], "rt", encoding="utf-8"))
    truth = d.get("truth")
    if truth is None:
        if not a.truth:
            sys.exit("confirm answers are held by the integrator: put preds_confirm.csv in your PR, "
                     "the integrator scores it once")
        truth = json.load(gzip.open(a.truth, "rt", encoding="utf-8"))["truth"]
    cands, sizes = set(d["cids"]), d["sizes"]

    rows = read_preds(a.preds, cands)
    rew = question_rewards(truth, rows)

    per_k, top1 = defaultdict(list), 0
    for q, t in truth.items():
        per_k[sizes[q]].append(rew[q])
        top1 += rows[q][0] == t
    allr = [x for v in per_k.values() for x in v]
    out = {"set": a.set, "n": len(allr), "reward": sum(allr) / len(allr), "top1": top1 / len(allr),
           "by_k": {str(k): sum(v) / len(v) for k, v in sorted(per_k.items())}}
    if a.baseline:
        base = question_rewards(truth, read_preds(a.baseline, cands))
        out["baseline_reward"] = sum(base.values()) / len(base)
        out["paired"] = paired_stats(rew, base, a.set)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
