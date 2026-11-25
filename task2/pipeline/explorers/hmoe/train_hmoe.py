"""T-final-hmoe step 2: hierarchical mixture-of-experts (HMoE) vs flat 10-class, CPU trees only.

Question features come from build_questions.py (B28-KATAGO-FUSED feature set, 1751 dims).
Band partition (ticket spec): BAND 0 = {D,C,B,A}, BAND 1 = {1D,2D,3D}, BAND 2 = {4D,5D,6D}.
  stage-1 orchestrator : multiclass over 3 bands
  stage-2 experts      : one multiclass expert per band, trained only on questions of that band
  hard routing         : p(label) = 1[band = b_hat] * p(label | b_hat), b_hat = argmax orchestrator
  soft routing         : p(label) = sum_b p(b) * p(label | b)           (the ticket's definition)
  flat                 : one 10-class model on the same features
Bagging: player-level bootstrap (seeds from the pool), probabilities averaged across bags BEFORE routing.
Phase A (selection): train on Folds 0-5 players, score the Fold 6 questions (inner split, grouped by player).
Phase B (evaluation): train on Folds 0-6, score Fold 7 (1148 questions) and the 800 test questions.
Official reward: exact 1, adjacent exp(-1), decoded with the judge's expected-reward rule.
Fold 8 and Fold 9 are never read.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

EXP_NEG_1 = float(np.exp(-1.0))
BANDS = [[0, 1, 2, 3], [4, 5, 6], [7, 8, 9]]
BAND_OF = np.zeros(10, dtype=np.int64)
for _b, _labs in enumerate(BANDS):
    BAND_OF[_labs] = _b
SEEDS = [20261106, 20261117, 20261143, 20261204, 20261212]
METHODS = ("flat", "hard", "soft")


def decode_expected_reward(probs):
    u = probs.copy()
    u[:, :-1] += EXP_NEG_1 * probs[:, 1:]
    u[:, 1:] += EXP_NEG_1 * probs[:, :-1]
    return np.argmax(u, axis=1)


def reward(preds, y):
    diff = np.abs(preds - y)
    return np.where(diff == 0, 1.0, np.where(diff == 1, EXP_NEG_1, 0.0))


def tree_fit_predict(X, y, n_class, seed, Xs, args):
    """Fit one multiclass LightGBM (CPU) and return probabilities for each matrix in Xs.

    Hyper-parameters follow the pool's B28-KATAGO-FUSED-LGBM settings (num_leaves 23, min_child 25,
    colsample 0.45, subsample 0.8, reg_alpha 1, reg_lambda 4, 280 trees, lr 0.032) except max_bin=63,
    which is used for CPU speed (XGBoost hist on 1751 dims took about 1.7 s per boosting round here).
    """
    labels = np.unique(y)
    assert labels.tolist() == list(range(n_class)), f"missing classes {labels.tolist()} for n_class={n_class}"
    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=n_class, n_estimators=args.rounds, learning_rate=args.lr,
        num_leaves=23, min_child_samples=25, colsample_bytree=0.45, subsample=0.8, subsample_freq=1,
        reg_alpha=1.0, reg_lambda=4.0, max_bin=63, n_jobs=args.threads, random_state=seed, verbosity=-1,
    )
    clf.fit(X, y)
    return [clf.predict_proba(M) for M in Xs]


def fit_one_bag(X_tr, y_tr, p_tr, X_eval_list, args, label, bi):
    """Train one player-bootstrap bag. Returns unaveraged arrays for every eval matrix."""
    by_p = {}
    for i, p in enumerate(p_tr):
        by_p.setdefault(p, []).append(i)
    pls = sorted(by_p)
    by_p = {p: np.asarray(by_p[p], dtype=np.int64) for p in pls}
    band_tr = BAND_OF[y_tr]
    s = SEEDS[bi]
    t0 = time.perf_counter()
    rng = np.random.default_rng(s + 333)
    boot = rng.choice(pls, size=len(pls), replace=True)
    ix = np.concatenate([by_p[p] for p in boot])
    Xb, yb, bb = X_tr[ix], y_tr[ix], band_tr[ix]
    res = {"flat": tree_fit_predict(Xb, yb, 10, s, X_eval_list, args),
           "band": tree_fit_predict(Xb, bb, 3, s + 1, X_eval_list, args), "exp": []}
    for e, labs in enumerate(BANDS):
        m = bb == e
        loc = np.searchsorted(np.asarray(labs), yb[m])
        pe = tree_fit_predict(Xb[m], loc, len(labs), s + 2 + e, X_eval_list, args)
        ex = []
        for P in pe:
            full = np.zeros((P.shape[0], 10))
            full[:, labs] = P
            ex.append(full)
        res["exp"].append(ex)
    print(f"  [{label}] bag {bi} seed {s}: {time.perf_counter() - t0:.1f}s", flush=True)
    return res


def run_phase(X_tr, y_tr, p_tr, X_eval_list, args, label):
    """Bagged probabilities: flat (10), orchestrator (3), and per-band experts embedded in 10 labels.

    --bag k trains only bag k and saves it under out/bags (one process per bag, so the CPU
    can be shared); --from-bags averages the saved bags. Without either flag all bags run in-process.
    """
    bag_dir = args.out / "bags"
    bag_dir.mkdir(parents=True, exist_ok=True)
    n_eval = [len(M) for M in X_eval_list]
    if args.bag >= 0 and not args.from_bags:
        r = fit_one_bag(X_tr, y_tr, p_tr, X_eval_list, args, label, args.bag)
        arrs = {f"flat_{k}": r["flat"][k] for k in range(len(n_eval))}
        arrs.update({f"band_{k}": r["band"][k] for k in range(len(n_eval))})
        for e in range(3):
            for k in range(len(n_eval)):
                arrs[f"exp{e}_{k}"] = r["exp"][e][k]
        np.savez(bag_dir / f"{label}_bag{args.bag}.npz", **arrs)
        print(f"  saved {bag_dir / f'{label}_bag{args.bag}.npz'}", flush=True)
        raise SystemExit(0)
    out = {"flat": [np.zeros((n, 10)) for n in n_eval],
           "band": [np.zeros((n, 3)) for n in n_eval],
           "exp": [[np.zeros((n, 10)) for n in n_eval] for _ in range(3)]}
    for bi in range(args.bags):
        fn = bag_dir / f"{label}_bag{bi}.npz"
        if args.from_bags:
            z = np.load(fn, allow_pickle=False)
            r = {"flat": [z[f"flat_{k}"] for k in range(len(n_eval))],
                 "band": [z[f"band_{k}"] for k in range(len(n_eval))],
                 "exp": [[z[f"exp{e}_{k}"] for k in range(len(n_eval))] for e in range(3)]}
        else:
            r = fit_one_bag(X_tr, y_tr, p_tr, X_eval_list, args, label, bi)
        for k in range(len(n_eval)):
            out["flat"][k] += r["flat"][k] / args.bags
            out["band"][k] += r["band"][k] / args.bags
            for e in range(3):
                out["exp"][e][k] += r["exp"][e][k] / args.bags
    return out


def route(out, k):
    """The three 10-class probability matrices (flat, hard, soft) for eval matrix k."""
    flat = out["flat"][k]
    pb = out["band"][k]
    experts = np.stack([out["exp"][e][k] for e in range(3)], axis=1)  # [n, 3, 10]
    b_hat = np.argmax(pb, axis=1)
    mask = (BAND_OF[None, :] == b_hat[:, None]).astype(float)  # [n, 10]: 1 for labels inside the chosen band
    hard = experts[np.arange(len(b_hat)), b_hat] * mask
    hard = hard / hard.sum(axis=1, keepdims=True)
    soft = np.einsum("nb,nbk->nk", pb, experts)
    soft = soft / soft.sum(axis=1, keepdims=True)
    return {"flat": flat / flat.sum(axis=1, keepdims=True), "hard": hard, "soft": soft,
            "band_argmax": b_hat, "band_probs": pb}


def paired_boot(a, b, n=2000, seed=7):
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qfile", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bags", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=280)
    ap.add_argument("--lr", type=float, default=0.032)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--phase", choices=["A", "B", "AB"], default="AB")
    ap.add_argument("--bag", type=int, default=-1, help="train only this bag index and save it under out/bags")
    ap.add_argument("--from-bags", action="store_true", help="average the saved bags instead of training")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    z = np.load(args.qfile, allow_pickle=False)
    Xtr, ytr, ftr, ptr = z["Xtr"], z["ytr"], z["ftr"], z["ptr"]
    assert ftr.min() >= 0 and ftr.max() <= 6, "training folds must be 0-6"
    yf7, Xf7, Xte = z["yf7"], z["Xf7"], z["Xte"]
    res = {"args": {k: str(v) for k, v in vars(args).items()}}

    # ---------- Phase A: inner split (train folds 0-5, select on fold-6 questions) ----------
    # --phase A runs only this block; --phase B runs only Phase B (Phase B does not depend on the choice).
    chosen = None
    if args.phase in ("A", "AB"):
        trA, vaA = ftr <= 5, ftr == 6
        print(f"Phase A: train q={trA.sum()} players={len(set(ptr[trA]))} | inner-val q={vaA.sum()} players={len(set(ptr[vaA]))}", flush=True)
        outA = run_phase(Xtr[trA], ytr[trA], ptr[trA], [Xtr[vaA]], args, "A")
        rA = route(outA, 0)
        yA = ytr[vaA]
        innerA = {}
        r_flat_A = reward(decode_expected_reward(rA["flat"]), yA)
        for m in METHODS:
            pred = decode_expected_reward(rA[m])
            r_m = reward(pred, yA)
            innerA[m] = {"reward": float(r_m.mean()), "exact": float((pred == yA).mean())}
            if m != "flat":
                md, lo, hi = paired_boot(r_m, r_flat_A)
                innerA[m].update(delta_vs_flat=md, delta_vs_flat_ci95=[lo, hi])
        chosen = max(METHODS, key=lambda m: innerA[m]["reward"])
        band_acc_A = float((rA["band_argmax"] == BAND_OF[yA]).mean())
        print("Phase A inner-val:", json.dumps(innerA, indent=1), "orchestrator band acc", round(band_acc_A, 4), "chosen", chosen, flush=True)
        res["phaseA_inner_val"] = {"n_questions": int(vaA.sum()), "methods": innerA,
                                   "orchestrator_band_accuracy": band_acc_A, "chosen_method": chosen}
        if args.phase == "A":
            (args.out / "phaseA_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print("PHASE A DONE chosen", chosen, flush=True)
            return

    # ---------- Phase B: final fit on folds 0-6, evaluate on Fold 7 and test ----------
    outB = run_phase(Xtr, ytr, ptr, [Xf7, Xte], args, "B")
    rB7, rBt = route(outB, 0), route(outB, 1)
    f7 = {}
    r_flat7 = reward(decode_expected_reward(rB7["flat"]), yf7)
    for m in METHODS:
        pred = decode_expected_reward(rB7[m])
        r_m = reward(pred, yf7)
        f7[m] = {"reward": float(r_m.mean()), "exact": float((pred == yf7).mean())}
        if m != "flat":
            md, lo, hi = paired_boot(r_m, r_flat7)
            f7[m].update(delta_vs_flat=md, delta_vs_flat_ci95=[lo, hi])
    md, lo, hi = paired_boot(reward(decode_expected_reward(rB7["soft"]), yf7), reward(decode_expected_reward(rB7["hard"]), yf7))
    f7["soft_minus_hard"] = {"delta": md, "ci95": [lo, hi]}
    f7["orchestrator_band_accuracy"] = float((rB7["band_argmax"] == BAND_OF[yf7]).mean())
    res["phaseB_fold7"] = {"n_questions": int(len(yf7)), "methods": f7, "chosen_method": chosen}
    print("Phase B fold7:", json.dumps(f7, indent=1), flush=True)
    np.savez_compressed(args.out / "probs_fold7_all_methods.npz", flat=rB7["flat"], hard=rB7["hard"], soft=rB7["soft"],
                        band_probs=rB7["band_probs"], yf7=yf7)
    np.savez_compressed(args.out / "probs_test_all_methods.npz", flat=rBt["flat"], hard=rBt["hard"], soft=rBt["soft"],
                        band_probs=rBt["band_probs"])
    res["wall_s"] = round(time.perf_counter() - t_all, 1)
    (args.out / "phase_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("PHASE B DONE", {m: round(f7[m]["reward"], 6) for m in METHODS}, f"{res['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
