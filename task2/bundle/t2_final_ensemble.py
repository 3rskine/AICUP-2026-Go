#!/usr/bin/env python3
"""Production One-Click T2 Ensemble, 5-Fold GroupKFold Validator, and Submission Generator.

Combines:
  - Frozen 81-contract master pool (shared/t2_pool)
  - Optional newly trained full-refit contracts (--extra-contracts DIR ...),
    each individually calibrated ONLY on inner train folds (1-param NLL temp T + optional 1-param prior alpha)
    without re-calibrating the already OOB-calibrated 81 models.
  - Bagged Caruana Geom/LogPool (compares discrete vs continuous expected-reward greedy objective)
  - B3 Ordinal Gaussian Smooth (compares row-normalized vs reflect-padded vs logit-space, plus 0/9 edge audit)
  - Bayes Expected-Reward Decoding (exact=1.0, +-1=e^-1, else=0.0)
  - Emits competition-ready submission CSV (800 rows: question_id,pred_rank) + JSON report.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

REPO_ROOT = Path(r"c:\Users\<USER>\Desktop\AICUP-2026-Go")
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))
from stable_groupkfold import StableGroupKFold

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID = {r: i for i, r in enumerate(RANKS)}
ADJ = math.exp(-1.0)
PAYOFF = np.where(
    np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0,
    1.0,
    np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0),
)
# Official T2 training loss rank weights (A, 1D, 2D, 3D = 3; 6D = 2; others = 1)
TRAIN_RANK_WEIGHTS = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 2.0], dtype=np.float64)


def reward_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.argmax(p @ PAYOFF.T, axis=1)
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


def edge_reward(p: np.ndarray, y: np.ndarray) -> float:
    mask = (y == 0) | (y == 9)
    return float(reward_vec(p[mask], y[mask]).mean()) if mask.any() else 0.0


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [r["question_id"].strip() for r in csv.DictReader(f)]


def load_contracts(extra_dirs: list[Path]):
    pool = REPO_ROOT / "shared" / "t2_pool"
    order = json.loads((pool / "POOL_ORDER.json").read_text(encoding="utf-8"))
    truth = json.loads((REPO_ROOT / "shared" / "splits" / "t2_fold7_truth.json").read_text(encoding="utf-8"))

    dirs = [pool / n for n in order]
    is_extra = [False] * len(dirs)
    for ed in extra_dirs:
        dirs.append(Path(ed))
        is_extra.append(True)

    names, P7, PT = [], [], []
    ref7 = reft = None
    for d in dirs:
        i7 = read_ids(d / "fold7_ids.csv")
        it = read_ids(d / "test_ids.csv")
        if ref7 is None:
            ref7, reft = i7, it
        else:
            if i7 != ref7:
                raise ValueError(f"fold7_ids mismatch in {d}")
            if it != reft:
                raise ValueError(f"test_ids mismatch in {d}")
        p7 = np.load(d / "fold7_probs.npy", allow_pickle=False).astype(np.float64)
        pt = np.load(d / "test_probs.npy", allow_pickle=False).astype(np.float64)
        p7 = np.clip(p7, 1e-7, 1.0); p7 /= p7.sum(axis=1, keepdims=True)
        pt = np.clip(pt, 1e-7, 1.0); pt /= pt.sum(axis=1, keepdims=True)
        names.append(d.name)
        P7.append(p7)
        PT.append(pt)

    P7 = np.stack(P7, axis=0)
    PT = np.stack(PT, axis=0)
    y = np.array([RANK_TO_ID[truth[qid]["rank"]] for qid in ref7], dtype=np.int64)
    groups = np.array([truth[qid]["player_id"] for qid in ref7])
    return names, is_extra, P7, PT, ref7, reft, y, groups


def fit_temp_nll(logits: np.ndarray, y: np.ndarray) -> float:
    rows = np.arange(len(y))
    def obj(s):
        T = math.exp(float(np.clip(s[0], -2.0, 2.0)))
        z = logits / T
        lp = z - logsumexp(z, axis=1, keepdims=True)
        return -float(np.mean(lp[rows, y]))
    res = minimize(obj, [0.0], method="BFGS")
    return float(math.exp(np.clip(res.x[0], -2.0, 2.0)))


def calibrate_extra_logp(L_tr: np.ndarray, L_va: np.ndarray, y_tr: np.ndarray,
                         prior_correct: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit 1-param NLL temp T + 1-param empirical prior correction alpha for a newly trained model.

    Automatically removes BOTH rank loss weights (3x/2x) AND external-data class imbalance without
    adding per-class free parameters (only 2 scalars total: T and alpha).
    """
    rows = np.arange(len(y_tr))
    p_raw_tr = softmax(L_tr, axis=1)
    emp_prior = np.clip(p_raw_tr.mean(axis=0), 1e-6, 1.0)
    target_prior = np.bincount(y_tr, minlength=10).astype(np.float64) + 1.0
    target_prior /= target_prior.sum()
    log_ratio = np.log(emp_prior / target_prior)
    if prior_correct:
        def obj(x):
            T = math.exp(float(np.clip(x[0], -1.5, 1.5)))
            alpha = float(np.clip(x[1], 0.0, 1.3))
            z = (L_tr - alpha * log_ratio) / T
            lp = z - logsumexp(z, axis=1, keepdims=True)
            return -float(np.mean(lp[rows, y_tr]))
        res = minimize(obj, [0.0, 1.0], method="Nelder-Mead")
        T = float(math.exp(np.clip(res.x[0], -1.5, 1.5)))
        alpha = float(np.clip(res.x[1], 0.0, 1.3))
    else:
        T = fit_temp_nll(L_tr, y_tr)
        alpha = 0.0
    z_tr = (L_tr - alpha * log_ratio) / T
    z_va = (L_va - alpha * log_ratio) / T
    z_tr -= logsumexp(z_tr, axis=1, keepdims=True)
    z_va -= logsumexp(z_va, axis=1, keepdims=True)
    return z_tr, z_va, {"T": round(T, 4), "alpha": round(alpha, 4)}


def bagged_caruana_geom(L_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
                        n_bags: int = 30, n_rounds: int = 60, seed: int = 42,
                        continuous_obj: bool = False) -> np.ndarray:
    """Vectorized bootstrap-bagged Caruana greedy forward selection in log-prob space."""
    M = L_tr.shape[0]
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(g_tr)
    g_to_rows = {g: np.where(g_tr == g)[0] for g in uniq_g}
    w_total = np.zeros(M, dtype=np.float64)

    for bag in range(n_bags):
        if bag == 0:
            idx = np.arange(len(y_tr))
        else:
            picked_g = rng.choice(uniq_g, size=len(uniq_g), replace=True)
            idx = np.concatenate([g_to_rows[g] for g in picked_g])
        L_sub = L_tr[:, idx]  # (M, N, 10)
        y_sub = y_tr[idx]
        R_y = PAYOFF[:, y_sub].T  # (N, 10)
        rows = np.arange(len(y_sub))[None, :]
        counts = np.zeros(M, dtype=np.float64)

        def score_batch(Z_all: np.ndarray) -> np.ndarray:
            Z = Z_all - Z_all.max(axis=2, keepdims=True)
            E = np.exp(Z)
            if continuous_obj:
                P = E / E.sum(axis=2, keepdims=True)
                return np.sum(P * R_y[None, :, :], axis=2).mean(axis=1)
            U = E @ PAYOFF.T
            pred = np.argmax(U, axis=2)
            return R_y[rows, pred].mean(axis=1)

        best_m = int(np.argmax(score_batch(L_sub)))
        counts[best_m] = 1.0
        cur = L_sub[best_m].copy()
        for step in range(2, n_rounds + 1):
            sc = score_batch((cur[None, :, :] + L_sub) / step)
            best_m = int(np.argmax(sc))
            counts[best_m] += 1.0
            cur += L_sub[best_m]
        w_total += counts / counts.sum()

    return w_total / w_total.sum()


def smooth_kernel(sig: float, mode: str = "row") -> np.ndarray:
    idx = np.arange(10, dtype=np.float64)
    if sig <= 0:
        return np.eye(10, dtype=np.float64)
    if mode == "row":
        K = np.exp(-0.5 * ((idx[:, None] - idx[None, :]) / sig) ** 2)
        K /= K.sum(axis=1, keepdims=True)
        return K
    elif mode == "reflect":
        # Reflect-padded discrete Gaussian kernel over 10 ordinal bins
        K = np.zeros((10, 10), dtype=np.float64)
        offs = np.arange(-5, 6)
        w = np.exp(-0.5 * (offs / sig) ** 2)
        w /= w.sum()
        for r in range(10):
            for o, wo in zip(offs, w):
                t = r + o
                if t < 0:
                    t = -t
                elif t > 9:
                    t = 18 - t
                K[r, t] += wo
        return K
    raise ValueError(mode)


def apply_b3(z: np.ndarray, sig: float, mode: str = "row", T: float = 1.0) -> np.ndarray:
    if mode == "logit":
        K = smooth_kernel(sig, mode="row")
        return softmax((z / T) @ K, axis=1)
    p = softmax(z / T, axis=1)
    return p @ smooth_kernel(sig, mode=mode)


def fit_b3_sig(z_tr: np.ndarray, y_tr: np.ndarray, mode: str = "row", T: float = 1.0) -> float:
    grid = (0.0, 0.15, 0.22, 0.30, 0.38, 0.46, 0.55, 0.65, 0.78)
    best_sig, best_s = 0.0, float(reward_vec(apply_b3(z_tr, 0.0, mode=mode, T=T), y_tr).mean())
    for sig in grid[1:]:
        s = float(reward_vec(apply_b3(z_tr, sig, mode=mode, T=T), y_tr).mean())
        if s > best_s:
            best_s, best_sig = s, float(sig)
    return best_sig


def fit_reward_temp(z_tr: np.ndarray, y_tr: np.ndarray) -> float:
    best_T, best_s = 1.0, float(reward_vec(softmax(z_tr, axis=1), y_tr).mean())
    for T in np.linspace(0.6, 2.4, 37):
        s = float(reward_vec(softmax(z_tr / T, axis=1), y_tr).mean())
        if s > best_s:
            best_s, best_T = s, float(T)
    return best_T


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--extra-contracts", nargs="*", type=Path, default=[])
    ap.add_argument("--out-csv", type=Path, required=True)
    ap.add_argument("--out-report", type=Path, default=None)
    ap.add_argument("--n-bags", type=int, default=30)
    ap.add_argument("--n-rounds", type=int, default=60)
    ap.add_argument("--prior-correct-extra", action="store_true", default=True)
    ap.add_argument("--fast", action="store_true", help="run only A0_discrete + B3_row (3x faster)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    names, is_extra, P7, PT, ref7, reft, y, groups = load_contracts(args.extra_contracts)
    L7_raw = np.log(np.clip(P7, 1e-7, 1.0))
    LT_raw = np.log(np.clip(PT, 1e-7, 1.0))
    M, N, _ = P7.shape
    n_extra = sum(is_extra)
    print(f"Loaded {M} contracts ({M - n_extra} pool + {n_extra} new), Fold-7 N={N}, Test N={len(reft)}", flush=True)

    gkf = StableGroupKFold(n_splits=5)
    splits = list(gkf.split(np.zeros(N), y, groups))

    method_keys = ["A0_discrete", "B3_row"] if args.fast else [
        "A0_discrete", "A0_continuous",
        "B3_row", "B3_reflect", "B3_logit",
        "B1_rewardT", "B1_plus_B3_row",
        "B3_row_on_cont",
    ]
    methods = {k: [] for k in method_keys}
    edges = {k: [] for k in (["A0_discrete", "B3_row"] if args.fast else ["A0_discrete", "B3_row", "B3_reflect", "B3_logit"])}
    sigs_row, sigs_ref, Ts_rew = [], [], []

    for fi, (tr, va) in enumerate(splits):
        L_tr = L7_raw[:, tr].copy()
        L_va = L7_raw[:, va].copy()
        # Calibrate ONLY newly added models inside inner train fold
        for m in range(M):
            if is_extra[m]:
                L_tr[m], L_va[m], _ = calibrate_extra_logp(
                    L_tr[m], L_va[m], y[tr], prior_correct=args.prior_correct_extra
                )

        w_d = bagged_caruana_geom(L_tr, y[tr], groups[tr], n_bags=args.n_bags, n_rounds=args.n_rounds,
                                  seed=args.seed + fi, continuous_obj=False)
        zd_tr = np.tensordot(w_d, L_tr, axes=(0, 0))
        zd_va = np.tensordot(w_d, L_va, axes=(0, 0))
        pd_va = softmax(zd_va, axis=1)
        methods["A0_discrete"].append(float(reward_vec(pd_va, y[va]).mean()))
        edges["A0_discrete"].append(edge_reward(pd_va, y[va]))

        s_row = fit_b3_sig(zd_tr, y[tr], mode="row")
        sigs_row.append(s_row)
        p_row = apply_b3(zd_va, s_row, mode="row")
        methods["B3_row"].append(float(reward_vec(p_row, y[va]).mean()))
        edges["B3_row"].append(edge_reward(p_row, y[va]))

        if not args.fast:
            w_c = bagged_caruana_geom(L_tr, y[tr], groups[tr], n_bags=args.n_bags, n_rounds=args.n_rounds,
                                      seed=args.seed + fi, continuous_obj=True)
            zc_tr = np.tensordot(w_c, L_tr, axes=(0, 0))
            zc_va = np.tensordot(w_c, L_va, axes=(0, 0))
            pc_va = softmax(zc_va, axis=1)
            methods["A0_continuous"].append(float(reward_vec(pc_va, y[va]).mean()))
            s_ref = fit_b3_sig(zd_tr, y[tr], mode="reflect")
            s_log = fit_b3_sig(zd_tr, y[tr], mode="logit")
            T_r = fit_reward_temp(zd_tr, y[tr])
            s_b13 = fit_b3_sig(zd_tr, y[tr], mode="row", T=T_r)
            s_cont = fit_b3_sig(zc_tr, y[tr], mode="row")
            sigs_ref.append(s_ref); Ts_rew.append(T_r)
            p_ref = apply_b3(zd_va, s_ref, mode="reflect")
            p_log = apply_b3(zd_va, s_log, mode="logit")
            p_b1 = softmax(zd_va / T_r, axis=1)
            p_b13 = apply_b3(zd_va, s_b13, mode="row", T=T_r)
            p_crow = apply_b3(zc_va, s_cont, mode="row")
            methods["B3_reflect"].append(float(reward_vec(p_ref, y[va]).mean()))
            methods["B3_logit"].append(float(reward_vec(p_log, y[va]).mean()))
            methods["B1_rewardT"].append(float(reward_vec(p_b1, y[va]).mean()))
            methods["B1_plus_B3_row"].append(float(reward_vec(p_b13, y[va]).mean()))
            methods["B3_row_on_cont"].append(float(reward_vec(p_crow, y[va]).mean()))
            edges["B3_reflect"].append(edge_reward(p_ref, y[va]))
            edges["B3_logit"].append(edge_reward(p_log, y[va]))

    print("\n=== STRICT 5-FOLD StableGroupKFold(player_id) SUMMARY ===", flush=True)
    summary = {}
    for k, fs in methods.items():
        m_val, sd_val = float(np.mean(fs)), float(np.std(fs))
        summary[k] = {"mean": m_val, "sd": sd_val, "folds": fs}
        print(f"  {k:20s} | mean={m_val:.5f} ± {sd_val:.5f} | folds={[round(x,4) for x in fs]}")
    print("\n=== EDGE (0=D & 9=6D) REWARD AUDIT ===")
    for k, es in edges.items():
        print(f"  {k:20s} | edge_0_9_mean={float(np.mean(es)):.5f}")
    print(f"Fitted sig_row per fold: {sigs_row} (median={float(np.median(sigs_row)):.3f})")
    if sigs_ref:
        print(f"Fitted sig_ref per fold: {sigs_ref} (median={float(np.median(sigs_ref)):.3f})")
    if Ts_rew:
        print(f"Fitted reward T per fold: {[round(x, 3) for x in Ts_rew]} (median={float(np.median(Ts_rew)):.3f})")

    # Pick best 1-param B3 variant (only adopt B1+B3 if it beats best 1-param B3 by >= 0.001 AND doesn't lose >1 fold)
    candidates = [k for k in ["B3_row", "B3_reflect", "B3_logit", "B3_row_on_cont", "A0_discrete", "A0_continuous"] if k in summary]
    winner = max(candidates, key=lambda k: summary[k]["mean"])
    use_cont = winner in ("A0_continuous", "B3_row_on_cont")
    mode = "row" if "row" in winner else ("reflect" if "reflect" in winner else ("logit" if "logit" in winner else "none"))
    print(f"\nSelected production method: {winner} (5-fold CV={summary[winner]['mean']:.5f})", flush=True)

    # Full Fold-7 refit for final test inference (50 bags + CV-median sigma to prevent overfitting!)
    L7_full = L7_raw.copy()
    LT_full = LT_raw.copy()
    extra_cal_info = {}
    for m in range(M):
        if is_extra[m]:
            L7_full[m], LT_full[m], info = calibrate_extra_logp(
                L7_full[m], LT_full[m], y, prior_correct=args.prior_correct_extra
            )
            extra_cal_info[names[m]] = info
            print(f"  Calibrated new contract {names[m]}: {info}")

    w_full = bagged_caruana_geom(L7_full, y, groups, n_bags=max(args.n_bags, 50),
                                 n_rounds=args.n_rounds, seed=args.seed + 999, continuous_obj=use_cont)
    z_test = np.tensordot(w_full, LT_full, axes=(0, 0))
    if mode == "none":
        p_test = softmax(z_test, axis=1)
        sig_used = 0.0
    else:
        sig_used = float(np.median(sigs_ref if mode == "reflect" else sigs_row))
        p_test = apply_b3(z_test, sig_used, mode=mode)

    pred_idx = np.argmax(p_test @ PAYOFF.T, axis=1)
    pred_ranks = [RANKS[int(i)] for i in pred_idx]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "pred_rank"])
        for qid, rk in zip(reft, pred_ranks):
            w.writerow([qid, rk])

    top_weights = [(names[i], round(float(w_full[i]), 4)) for i in np.argsort(-w_full) if w_full[i] >= 0.005]
    test_dist = {RANKS[c]: int((pred_idx == c).sum()) for c in range(10)}
    report = {
        "n_contracts": M,
        "n_extra": n_extra,
        "extra_names": [names[i] for i in range(M) if is_extra[i]],
        "extra_calibration": extra_cal_info,
        "winner": winner,
        "winner_cv_mean": summary[winner]["mean"],
        "winner_cv_sd": summary[winner]["sd"],
        "sig_used": sig_used,
        "cv_summary": summary,
        "edge_0_9_audit": {k: float(np.mean(v)) for k, v in edges.items()},
        "top_weights": top_weights,
        "test_pred_distribution": test_dist,
        "out_csv": str(args.out_csv),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    rep_path = args.out_report or args.out_csv.with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.save(args.out_csv.with_suffix(".test_probs.npy"), p_test.astype(np.float32))
    print(f"\nWrote {len(pred_ranks)} rows -> {args.out_csv}")
    print("Top ensemble weights:", top_weights[:12])
    print("Test pred rank distribution:", test_dist)
    print(f"Done in {report['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
