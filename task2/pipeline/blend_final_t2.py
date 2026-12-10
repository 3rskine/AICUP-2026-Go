"""Clean CLI wrapper / standalone script for the final T2 0.6608562 log-prob blend
and Bayes expected-reward decoding.

Reproduces:
  0.55 * log_probs(FINAL_06609) + 0.45 * log_probs(E4refit_06593)
followed by Bayes expected-reward decoding:
  argmax_c sum_r p_r * exp(-|c - r|)  if |c - r| <= 1 else 0
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def bayes_reward_matrix(n_classes: int = 10) -> np.ndarray:
    idx = np.arange(n_classes)
    diff = np.abs(idx[:, None] - idx[None, :])
    r = np.where(diff <= 1, np.exp(-diff.astype(np.float64)), 0.0)
    return r


def decode_bayes_expected_reward(probs: np.ndarray) -> np.ndarray:
    r_mat = bayes_reward_matrix(probs.shape[1])
    expected = probs @ r_mat.T
    return np.argmax(expected, axis=1)


def blend_log_probs(p1: np.ndarray, p2: np.ndarray, w1: float = 0.55, w2: float = 0.45, eps: float = 1e-12) -> np.ndarray:
    log_p = w1 * np.log(np.clip(p1, eps, 1.0)) + w2 * np.log(np.clip(p2, eps, 1.0))
    log_p -= np.max(log_p, axis=1, keepdims=True)
    probs = np.exp(log_p)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def main():
    ap = argparse.ArgumentParser(description="Blend two T2 probability matrices in log-space and decode with Bayes expected reward.")
    ap.add_argument("--probs-a", type=Path, required=True, help="Path to primary .csv or .npy probability matrix (N, 10)")
    ap.add_argument("--probs-b", type=Path, required=True, help="Path to secondary .csv or .npy probability matrix (N, 10)")
    ap.add_argument("--weight-a", type=float, default=0.55, help="Log-pool weight for probs-a (default: 0.55)")
    ap.add_argument("--weight-b", type=float, default=0.45, help="Log-pool weight for probs-b (default: 0.45)")
    ap.add_argument("--out-probs", type=Path, default=None, help="Optional output .npy path for blended probabilities")
    ap.add_argument("--out-preds", type=Path, default=None, help="Optional output .npy path for decoded class indices (0..9)")
    ap.add_argument("--ids", type=Path, default=None, help="test_ids.csv (question_id column) in the same row order as the probability matrices")
    ap.add_argument("--out-csv", type=Path, default=None, help="Optional submission CSV (question_id,pred_rank), UTF-8 without BOM, LF line endings")
    args = ap.parse_args()

    load = lambda p: np.loadtxt(p, delimiter=",") if p.suffix == ".csv" else np.load(p)
    pa = load(args.probs_a)
    pb = load(args.probs_b)
    assert pa.shape == pb.shape and pa.ndim == 2 and pa.shape[1] == 10, f"Shape mismatch: {pa.shape} vs {pb.shape}"

    blended = blend_log_probs(pa, pb, w1=args.weight_a, w2=args.weight_b)
    preds = decode_bayes_expected_reward(blended)
    if args.out_probs:
        args.out_probs.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_probs, blended)
    if args.out_preds:
        args.out_preds.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out_preds, preds)
    if args.out_csv:
        ranks = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
        with open(args.ids, encoding="utf-8") as f:
            ids = [line.strip() for line in f if line.strip()][1:]
        assert len(ids) == len(preds), f"{len(ids)} ids vs {len(preds)} rows"
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", encoding="utf-8", newline="\n") as f:
            f.write("question_id,pred_rank\n")
            f.writelines(f"{q},{ranks[k]}\n" for q, k in zip(ids, preds))
    print(f"Blended {pa.shape[0]} rows; class distribution: {np.bincount(preds, minlength=10).tolist()}")


if __name__ == "__main__":
    main()
