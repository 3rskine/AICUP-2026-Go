"""Train fused, within-game-centered HumanSL + M6 tree & ordinal models (LGBM, GPU-XGB, CORN-XGB).

Produces auditable probability contracts in t2_probs/:
- HSL-FUSE-CENT-LGBM-BAG
- HSL-FUSE-CENT-XGB-BAG
- HSL-FUSE-CENT-CORN-XGB

Strict Data Isolation Guard: Folds 0-6 train ONLY. Fold 7 evaluation. Fold 8 shape-only. Fold 9 sealed.
"""
from __future__ import annotations

import os
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_eval as ev

CACHE_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
TRUTH_PATH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
OUT_ROOT = WT_HSL / "reports" / "2026" / "11_10" / "125500_PM_t2_mil_fused" / "t2_probs"
RANKS = ev.RANKS
EXP_NEG_1 = math.exp(-1.0)
SEEDS = [20261106, 20261117, 20261143, 20261204, 20261212]


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def enrich_per_game(hsl: np.ndarray, m6: np.ndarray) -> np.ndarray:
    """Enrich per-game [N, 119] + [N, 40] -> [N, 240] with centered relative NLLs and game posteriors."""
    mean_nll = hsl[:, 0:10]
    q10_nll = hsl[:, 10:20]
    q50_nll = hsl[:, 20:30]
    q90_nll = hsl[:, 30:40]
    open_nll = hsl[:, 89:99]
    mid_nll = hsl[:, 99:109]
    end_nll = hsl[:, 109:119]

    rel_mean = mean_nll - mean_nll.min(axis=1, keepdims=True)
    rel_q50 = q50_nll - q50_nll.min(axis=1, keepdims=True)
    rel_open = open_nll - open_nll.min(axis=1, keepdims=True)
    rel_mid = mid_nll - mid_nll.min(axis=1, keepdims=True)
    rel_end = end_nll - end_nll.min(axis=1, keepdims=True)
    nll_iqr = q90_nll - q10_nll

    post_mean = softmax_np(-rel_mean * 5.0, axis=1)
    post_mid = softmax_np(-rel_mid * 5.0, axis=1)
    idx = np.arange(10, dtype=np.float32)[None, :]
    exp_prof = np.sum(post_mean * idx, axis=1, keepdims=True)

    return np.concatenate(
        [hsl, rel_mean, rel_q50, rel_open, rel_mid, rel_end, nll_iqr, post_mean, post_mid, exp_prof, m6],
        axis=1,
    ).astype(np.float32)


def aggregate_question_vec(game_feats: np.ndarray) -> np.ndarray:
    """Aggregate [K, 240] games into a [542] question feature vector."""
    k = float(game_feats.shape[0])
    mean_v = np.mean(game_feats, axis=0)
    std_v = np.std(game_feats, axis=0)
    # Key robust medians: rel_mean (119:129), post_mean (179:189), exp_prof (199:200), m6 (200:240)
    med_slices = np.concatenate(
        [
            np.median(game_feats[:, 119:129], axis=0),
            np.median(game_feats[:, 179:189], axis=0),
            np.median(game_feats[:, 199:200], axis=0),
            np.median(game_feats[:, 200:240], axis=0),
        ]
    )
    return np.concatenate([mean_v, std_v, med_slices, np.array([k], dtype=np.float32)]).astype(np.float32)


def decode_expected_reward(probs: np.ndarray) -> np.ndarray:
    u = probs.copy()
    u[:, :-1] += EXP_NEG_1 * probs[:, 1:]
    u[:, 1:] += EXP_NEG_1 * probs[:, :-1]
    return np.argmax(u, axis=1)


def score_reward(preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    diff = np.abs(preds - y_true)
    return np.where(diff == 0, 1.0, np.where(diff == 1, EXP_NEG_1, 0.0))


def paired_bootstrap(r_new: np.ndarray, r_ref: np.ndarray, n_boot: int = 2000, seed: int = 42):
    diff = r_new - r_ref
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(n_boot)]
    return float(np.mean(diff)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def emit_contract(name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, ids: dict, y7: np.ndarray, meta: dict):
    folder = OUT_ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    for arr, sp in [(p7, "fold7"), (p8, "fold8"), (pt, "test")]:
        arr = np.clip(arr, 1e-7, 1.0)
        arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
        np.save(folder / f"{sp}_probs.npy", arr)
        with open(folder / f"{sp}_ids.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question_id"])
            for qid in ids[sp]:
                w.writerow([qid])

    p7_clean = np.load(folder / "fold7_probs.npy")
    r = float(score_reward(decode_expected_reward(p7_clean), y7).mean())
    manifest = {
        "name": name,
        "shapes": {"fold7": list(p7.shape), "fold8": list(p8.shape), "test": list(pt.shape)},
        "column_order": list(RANKS),
        "probability_rows_sum_to_1_atol": 1e-5,
        "fit_folds": list(range(7)),
        "fold9_read_or_featurized": False,
        "fold8_scored": False,
        "fold7_reward_reloaded": r,
        **meta,
    }
    (folder / "contract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return r


def main():
    t0 = time.perf_counter()
    print("[1/4] Loading unified game cache...")
    d = np.load(CACHE_NPZ, allow_pickle=False)
    tr_feat = enrich_per_game(d["tr_hsl"], d["tr_m6"])
    inf_feat = enrich_per_game(d["inf_hsl"], d["inf_m6"])
    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]

    # Build canonical Fold 0-6 question vectors matching R7 order/coverage
    grouped = defaultdict(list)
    for i in range(len(tr_fold)):
        grouped[(int(tr_fold[i]), int(tr_rank[i]), str(tr_pid[i]))].append((str(tr_gid[i]), i))

    X_list, y_list, pid_list = [], [], []
    for (fold, rank_idx, pid), items in sorted(grouped.items()):
        items.sort(key=lambda x: x[0])
        seed = 20261105 + fold * 1009 + rank_idx * 97 + int(pid[:6], 16)
        order = np.random.default_rng(seed).permutation(len(items))
        ordered_idx = [items[int(ix)][1] for ix in order]
        for qsize in (5, 10, 15, 20):
            if len(ordered_idx) < qsize:
                continue
            sel = ordered_idx[:qsize]
            X_list.append(aggregate_question_vec(tr_feat[sel]))
            y_list.append(rank_idx)
            pid_list.append(pid)

    X_train = np.stack(X_list)
    y_train = np.asarray(y_list, dtype=np.int32)
    print(f"      Train matrix: {X_train.shape}, players: {len(set(pid_list))} [{time.perf_counter()-t0:.2f}s]")

    # Inference question matrices
    inf_grouped = defaultdict(list)
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)

    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}

    def build_inf(split_ids, split_name):
        rows = []
        for qid in split_ids:
            actual = split_name
            if split_name == "test":
                actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped)
            ix = inf_grouped[(actual, str(qid))]
            rows.append(aggregate_question_vec(inf_feat[ix]))
        return np.stack(rows)

    X7 = build_inf(ids["fold7"], "fold7_shared")
    X8 = build_inf(ids["fold8"], "fold8")
    Xt = build_inf(ids["test"], "test")
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ids["fold7"]], dtype=np.int32)

    ref_p7 = np.load(WT_HSL / "reports" / "2026" / "11_08" / "152700_G5_t2_hsl_r7" / "t2_probs" / "HSL-K1-64-XXL-BAG" / "fold7_probs.npy")
    r_ref = score_reward(decode_expected_reward(ref_p7), y7)

    by_player = defaultdict(list)
    for i, pid in enumerate(pid_list):
        by_player[pid].append(i)
    players = sorted(by_player)

    # 1. HSL-FUSE-CENT-LGBM-BAG
    print("\n[2/4] Training HSL-FUSE-CENT-LGBM-BAG (5 seeds)...")
    t1 = time.perf_counter()
    p7s, p8s, pts = [], [], []
    for s in SEEDS:
        rng = np.random.default_rng(s)
        sampled = rng.choice(players, size=len(players), replace=True)
        ix = np.asarray([i for p in sampled for i in by_player[p]], dtype=np.int64)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=10, n_estimators=220, learning_rate=0.04,
            num_leaves=23, min_child_samples=15, colsample_bytree=0.7, subsample=0.8,
            subsample_freq=1, reg_alpha=0.5, reg_lambda=1.0, n_jobs=10, random_state=s, verbosity=-1
        )
        clf.fit(X_train[ix], y_train[ix])
        p7s.append(clf.predict_proba(X7))
        p8s.append(clf.predict_proba(X8))
        pts.append(clf.predict_proba(Xt))
    p7, p8, pt = np.mean(p7s, axis=0), np.mean(p8s, axis=0), np.mean(pts, axis=0)
    r_lgb = emit_contract("HSL-FUSE-CENT-LGBM-BAG", p7, p8, pt, ids, y7, {"model": "LightGBM fused 542-dim", "seeds": SEEDS})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      HSL-FUSE-CENT-LGBM-BAG Fold7={r_lgb:.6f} | vs XXL-BAG: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t1:.1f}s)")

    # 2. HSL-FUSE-CENT-XGB-BAG
    print("\n[3/4] Training HSL-FUSE-CENT-XGB-BAG (5 seeds, CUDA)...")
    t2 = time.perf_counter()
    p7s, p8s, pts = [], [], []
    for s in SEEDS:
        rng = np.random.default_rng(s + 77)
        sampled = rng.choice(players, size=len(players), replace=True)
        ix = np.asarray([i for p in sampled for i in by_player[p]], dtype=np.int64)
        clf = xgb.XGBClassifier(
            objective="multi:softprob", num_class=10, n_estimators=240, learning_rate=0.04,
            max_depth=5, colsample_bytree=0.65, subsample=0.8, reg_alpha=0.5, reg_lambda=2.0,
            tree_method="hist", device="cuda", random_state=s, eval_metric="mlogloss"
        )
        clf.fit(X_train[ix], y_train[ix])
        p7s.append(clf.predict_proba(X7))
        p8s.append(clf.predict_proba(X8))
        pts.append(clf.predict_proba(Xt))
    p7, p8, pt = np.mean(p7s, axis=0), np.mean(p8s, axis=0), np.mean(pts, axis=0)
    r_xgb = emit_contract("HSL-FUSE-CENT-XGB-BAG", p7, p8, pt, ids, y7, {"model": "XGBoost GPU fused 542-dim", "seeds": SEEDS})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      HSL-FUSE-CENT-XGB-BAG  Fold7={r_xgb:.6f} | vs XXL-BAG: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t2:.1f}s)")

    # 3. HSL-FUSE-CENT-CORN-XGB (9 cumulative binary ordinal classifiers P(y >= k+1))
    print("\n[4/4] Training HSL-FUSE-CENT-CORN-XGB (9 ordinal thresholds x 3 seeds, CUDA)...")
    t3 = time.perf_counter()
    corn_seeds = SEEDS[:3]
    p7s, p8s, pts = [], [], []
    for s in corn_seeds:
        rng = np.random.default_rng(s + 999)
        sampled = rng.choice(players, size=len(players), replace=True)
        ix = np.asarray([i for p in sampled for i in by_player[p]], dtype=np.int64)
        Xb, yb = X_train[ix], y_train[ix]
        c7, c8, ct = [], [], []
        for k in range(9):
            y_bin = (yb > k).astype(np.int32)
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=220, learning_rate=0.04,
                max_depth=5, colsample_bytree=0.65, subsample=0.8, reg_alpha=0.5, reg_lambda=2.0,
                tree_method="hist", device="cuda", random_state=s + k
            )
            clf.fit(Xb, y_bin)
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])

        def cum_to_probs(c_list):
            cum = np.stack(c_list, axis=1)  # P(y > k) for k=0..8
            # Enforce monotonicity
            for j in range(1, 9):
                cum[:, j] = np.minimum(cum[:, j], cum[:, j - 1])
            probs = np.zeros((cum.shape[0], 10), dtype=np.float32)
            probs[:, 0] = 1.0 - cum[:, 0]
            for j in range(1, 9):
                probs[:, j] = cum[:, j - 1] - cum[:, j]
            probs[:, 9] = cum[:, 8]
            probs = np.clip(probs, 1e-6, 1.0)
            return probs / probs.sum(axis=1, keepdims=True)

        p7s.append(cum_to_probs(c7))
        p8s.append(cum_to_probs(c8))
        pts.append(cum_to_probs(ct))
    p7, p8, pt = np.mean(p7s, axis=0), np.mean(p8s, axis=0), np.mean(pts, axis=0)
    r_corn = emit_contract("HSL-FUSE-CENT-CORN-XGB", p7, p8, pt, ids, y7, {"model": "Cumulative Ordinal XGBoost GPU fused 542-dim", "seeds": corn_seeds})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      HSL-FUSE-CENT-CORN-XGB Fold7={r_corn:.6f} | vs XXL-BAG: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t3:.1f}s)")
    print(f"\nALL DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
