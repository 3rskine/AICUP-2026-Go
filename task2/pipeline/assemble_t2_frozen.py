"""T-final-refit F4: build the T2 submission from FROZEN FINAL.json weights (FINAL_CONFIG C0).

Why not make_submission.py: it refits the Caruana weights on fold7_probs and overwrites FINAL.json. Full-refit
members were trained on Fold 7, so their fold7_probs are in-sample; refitting on them is invalid. This script:
- reads the frozen weights from task2_rank_prediction/FINAL.json (never writes it),
- for each member uses --replace NAME=DIR test_probs.npy if given, otherwise shared/t2_pool/NAME,
- combines test probs with the same geometric log-pool (softmax of sum_m w_m log p_m),
- decodes and validates with make_submission.decode_and_validate (expected-reward decode, official ids).
fold7_probs are never read.

Usage (repo root, meteor_env):
  python members/3rskine/code/T-final-refit/assemble_t2_frozen.py --out <csv> \
      --replace RESNET-E4-MEAN=<DATA_ROOT>/contracts/RESNET-E4-MEAN-full [--replace ...] \
      [--compare task2_rank_prediction/submission_task2.csv]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "task2_rank_prediction"))
import make_submission as MS  # noqa: E402  (decode_and_validate, compare_submissions, read_ids)


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--final-json", type=Path, default=ROOT / "task2_rank_prediction" / "FINAL.json")
    ap.add_argument("--replace", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--compare", type=Path)
    args = ap.parse_args()

    final = json.loads(args.final_json.read_text(encoding="utf-8"))
    names, weights = final["contracts"], final["weights"]
    w = np.asarray([float(weights[n]) for n in names], dtype=np.float64)
    repl = dict(r.split("=", 1) for r in args.replace)
    unknown = set(repl) - set(names)
    if unknown:
        raise SystemExit(f"--replace names not in FINAL.json contracts: {sorted(unknown)}")

    pool = ROOT / "shared" / "t2_pool"
    ref_test = MS.read_ids(pool / "RESNET-D4" / "test_ids.csv")
    logp = np.zeros((len(ref_test), 10))
    used = {}
    for name, wi in zip(names, w):
        d = Path(repl[name]) if name in repl else pool / name
        ids = MS.read_ids(d / "test_ids.csv")
        p = np.load(d / "test_probs.npy").astype(np.float64)
        if p.shape != (len(ids), 10) or not np.all(np.isfinite(p)):
            raise SystemExit(f"{name}: bad test_probs shape/values {p.shape}")
        ix = {q: i for i, q in enumerate(ids)}
        if set(ix) != set(ref_test):
            raise SystemExit(f"{name}: test ids differ from the pool reference")
        p = p[[ix[q] for q in ref_test]]
        logp += wi * np.log(np.clip(p, 1e-7, 1.0))
        used[name] = {"dir": str(d), "replaced": name in repl, "weight": float(wi),
                      "test_probs_sha256": hashlib.sha256((d / "test_probs.npy").read_bytes()).hexdigest()}
    probs = softmax(logp)
    sha = MS.decode_and_validate(ref_test, probs, args.out)
    report = {"method": "frozen FINAL.json weights, geometric log-pool over test_probs (FINAL_CONFIG C0)",
              "final_json": str(args.final_json), "final_json_sha256": hashlib.sha256(args.final_json.read_bytes()).hexdigest(),
              "n_members": len(names), "n_replaced": len(repl), "weights_sum": float(w.sum()),
              "submission": str(args.out.resolve()), "submission_sha256": sha, "members": used,
              "fold7_probs_read": False, "offline_score": None}
    if args.compare:
        agreed, total, rate = MS.compare_submissions(args.out, args.compare)
        report["comparison"] = {"previous": str(args.compare), "agreed": agreed, "total": total, "rate": rate}
        print(f"Agreement with {args.compare}: {agreed}/{total} = {rate:.4%}")
    rp = args.out.with_suffix(".assemble.json")
    rp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"members={len(names)} replaced={len(repl)} sha256={sha}\nreport={rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
