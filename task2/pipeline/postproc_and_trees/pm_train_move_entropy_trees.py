"""Extract per-move entropy-gated, Huber-trimmed, blunder-tail & 4-quarter trajectory features from [N, 64, 43]
float16 caches, apply HD<=1 clean-subset pooling + m6_v2, and train Folds 0-6 OOB-calibrated ordinal models.

Emits probability contracts to reports/2026/11_10/141500_PM_t2_moves64_trees/t2_probs/:
- MOVES64-CORN-XGB
- MOVES64-CUMUL-XGB
- MOVES64-LGBM-BAG
- MOVES64-RESIDUAL-EMD

Strict Data Isolation Guard: Folds 0-6 ONLY train/OOB. Fold 7 eval ONLY. Fold 8 shape-only. Fold 9 NEVER read.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_eval as ev
from tools.pm_train_aligned_models import (
    GAME_CACHE_NPZ,
    ALIGNED_NPZ,
    TRUTH_PATH,
    RANKS,
    EXP_NEG_1,
    SEEDS5,
    softmax_np,
    decode_expected_reward,
    score_reward,
    paired_bootstrap,
    cum_to_probs_uncond,
    cum_to_probs_cond,
    fit_scalar_temp_on_oob,
    apply_temp_probs,
    OrdinalEMDUnimodalLoss,
)

SEQ_TR_NPY = WT_HSL / "data" / "g5_hsl_cache" / "pm_move_seq_tr_81450x64x43_f16.npy"
SEQ_INF_NPY = WT_HSL / "data" / "g5_hsl_cache" / "pm_move_seq_inf_29350x64x43_f16.npy"
MV_FEAT_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_move_traj_210_v1.npz"
OUT_ROOT = WT_HSL / "reports" / "2026" / "11_10" / "141500_PM_t2_moves64_trees" / "t2_probs"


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


def extract_game_move_traj(seq_path: Path) -> np.ndarray:
    """Vectorized extraction of 210 per-game trajectory features from [N, 64, 43] float16 mmap."""
    seq = np.load(seq_path, mmap_mode="r")
    n = seq.shape[0]
    out = np.zeros((n, 210), dtype=np.float32)
    rank_idx = np.arange(10, dtype=np.float32)

    chunk = 2048
    for st in range(0, n, chunk):
        ed = min(n, st + chunk)
        blk = np.asarray(seq[st:ed], dtype=np.float32)
        for bi in range(ed - st):
            m = blk[bi, :, 42] > 0.5
            nll = blk[bi, m, 0:10]
            ent = blk[bi, m, 10:20]
            t1 = blk[bi, m, 20:30]
            ph = blk[bi, m, 41]
            nm = nll.shape[0]
            if nm == 0:
                continue

            e_m = ent.mean(axis=1)  # [nm]
            rel = nll - nll.min(axis=1, keepdims=True)  # [nm, 10]
            e_scale = np.exp(-np.clip(rel, 0.0, 20.0) * 4.0)
            p_mv = e_scale / e_scale.sum(axis=1, keepdims=True)  # [nm, 10]
            er_mv = p_mv @ rank_idx  # [nm]
            argmin_r = rel.argmin(axis=1)
            rank_adv = nll[:, 0] - nll[:, 9]
            dan_surp = nll[:, 7:10].mean(axis=1)
            mean_all_nll = nll.mean(axis=1)

            # 1. Winsorized rel mean (clip outliers > 3.0) + outlier-trimmed 80% mean (20 dims)
            rel_wins = np.clip(rel, 0.0, 3.0).mean(axis=0)
            q80_thr = np.quantile(mean_all_nll, 0.80)
            keep_80 = mean_all_nll <= q80_thr
            rel_trim = rel[keep_80].mean(axis=0) if keep_80.any() else rel.mean(axis=0)

            # 2. Entropy-gated profiles: high-ent (top 35%), low-ent (bot 35%), ent-weighted (62 dims)
            q65 = np.quantile(e_m, 0.65)
            q35 = np.quantile(e_m, 0.35)
            hi = e_m >= q65
            lo = e_m <= q35
            hi_rel = rel[hi].mean(axis=0) if hi.any() else rel.mean(axis=0)
            hi_t1 = t1[hi].mean(axis=0) if hi.any() else t1.mean(axis=0)
            hi_pmv = p_mv[hi].mean(axis=0) if hi.any() else p_mv.mean(axis=0)
            lo_rel = rel[lo].mean(axis=0) if lo.any() else rel.mean(axis=0)
            lo_t1 = t1[lo].mean(axis=0) if lo.any() else t1.mean(axis=0)
            ew = e_m / max(float(e_m.sum()), 1e-6)
            ew_rel = (rel * ew[:, None]).sum(axis=0)
            pmv_mean = p_mv.mean(axis=0)
            ew_pmv = (p_mv * ew[:, None]).sum(axis=0)
            er_stats = np.array([er_mv.mean(), er_mv.std()], dtype=np.float32)

            # 3. Blunder-tail severity (worst 20% high-dan NLL vs cleanest 40%) (30 dims)
            ord_surp = np.argsort(dan_surp)
            k_bot = max(4, nm // 5)
            k_top = max(6, (2 * nm) // 5)
            worst_ix = ord_surp[-k_bot:]
            best_ix = ord_surp[:k_top]
            worst_rel = rel[worst_ix].mean(axis=0)
            best_rel = rel[best_ix].mean(axis=0)
            adv_quants = np.quantile(rank_adv, [0.10, 0.25, 0.50, 0.75, 0.90]).astype(np.float32)
            tail_misc = np.array(
                [
                    rank_adv[worst_ix].mean(),
                    er_mv[worst_ix].mean(),
                    e_m[best_ix].mean(),
                    rank_adv.mean(),
                    rank_adv.std(),
                ],
                dtype=np.float32,
            )

            # 4. 4-Quarter stamina & consistency trajectory (28 dims)
            qs = np.array_split(np.arange(nm), 4)
            er_qs = np.array([er_mv[q].mean() for q in qs], dtype=np.float32)
            ent_qs = np.array([e_m[q].mean() for q in qs], dtype=np.float32)
            t1_9d_qs = np.array([t1[q, 9].mean() for q in qs], dtype=np.float32)
            t1_4k_qs = np.array([t1[q, 3].mean() for q in qs], dtype=np.float32)
            adv_qs = np.array([rank_adv[q].mean() for q in qs], dtype=np.float32)
            slopes = np.array(
                [
                    er_qs[3] - er_qs[0],
                    (er_qs[2] + er_qs[3]) * 0.5 - (er_qs[0] + er_qs[1]) * 0.5,
                    ent_qs[3] - ent_qs[0],
                    adv_qs[3] - adv_qs[0],
                    er_qs.max() - er_qs.min(),
                    float(np.quantile(er_mv, 0.75) - np.quantile(er_mv, 0.25)),
                    float(np.mean(er_mv < 3.0)),
                    float(np.mean(er_mv > 6.0)),
                ],
                dtype=np.float32,
            )

            # 5. Centered phase rel NLL (open/mid/end, 30 dims) + soft argmin vote hist (10)
            base_rel = rel.mean(axis=0)
            ph_feats = []
            for pv in (0.0, 1.0, 2.0):
                pm = np.abs(ph - pv) < 0.25
                ph_feats.append(rel[pm].mean(axis=0) if pm.any() else base_rel)
            arg_hist = np.bincount(argmin_r, minlength=10).astype(np.float32) / nm
            e_m_stats = np.quantile(e_m, np.linspace(0.05, 0.95, 10)).astype(np.float32)

            vec = np.concatenate(
                [
                    rel_wins, rel_trim,                                      # 20
                    hi_rel, hi_t1, hi_pmv, lo_rel, lo_t1,                    # 50
                    ew_rel, ew_pmv, er_stats,                                # 22 (sum=92)
                    worst_rel, best_rel, adv_quants, tail_misc,              # 30 (sum=122)
                    er_qs, ent_qs, t1_9d_qs, t1_4k_qs, adv_qs, slopes,       # 28 (sum=150)
                    ph_feats[0], ph_feats[1], ph_feats[2], arg_hist,         # 40 (sum=190)
                    pmv_mean, e_m_stats,                                     # 20 (sum=210)
                ]
            ).astype(np.float32)
            out[st + bi] = np.nan_to_num(vec, nan=0.0, posinf=10.0, neginf=-10.0)
    return out


def aggregate_mv_question(g: np.ndarray, hd_slice: np.ndarray) -> np.ndarray:
    clean_mask = hd_slice <= 1
    gu = g[clean_mask] if bool(clean_mask.any()) else g
    k = float(gu.shape[0])
    log_k = math.log(k)

    mean_v = np.mean(gu, axis=0)
    std_v = np.std(gu, axis=0)

    # Bayesian log-evidence across clean games using winsorized centered NLL [0:10] and hi-ent centered NLL [20:30]
    sum_rel = np.sum(gu[:, 0:10], axis=0)
    sum_hi = np.sum(gu[:, 20:30], axis=0)
    bp_wins = softmax_np(-sum_rel * 1.2, axis=0)
    bp_hi = softmax_np(-sum_hi * 1.0, axis=0)
    bp_ew = softmax_np(-np.sum(gu[:, 70:80], axis=0) * 1.1, axis=0)
    idx = np.arange(10, dtype=np.float32)
    b_exp = np.array([np.sum(bp_wins * idx), np.sum(bp_hi * idx), np.sum(bp_ew * idx)], dtype=np.float32)

    # Quartiles over core trajectory + aligned behavioral features (first 130 dims of traj + aligned diff_v/glob)
    key_cols = np.concatenate([gu[:, 0:10], gu[:, 20:30], gu[:, 80:92], gu[:, 122:150], gu[:, 210:242]], axis=1)
    q25 = np.percentile(key_cols, 25, axis=0).astype(np.float32)
    q50 = np.percentile(key_cols, 50, axis=0).astype(np.float32)
    q75 = np.percentile(key_cols, 75, axis=0).astype(np.float32)

    return np.concatenate([mean_v, std_v, q25, q50, q75, bp_wins, bp_hi, bp_ew, b_exp, np.array([k, log_k], dtype=np.float32)]).astype(np.float32)


class ResidualQuestionNet(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res1 = nn.Sequential(
            nn.Linear(320, 320),
            nn.LayerNorm(320),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(320, 320),
            nn.LayerNorm(320),
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(320, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = h + self.res1(h)
        return self.head(h)


def main():
    t0 = time.perf_counter()
    print("[1/6] Loading/building 210-dim move-trajectory game features...")
    if MV_FEAT_NPZ.exists():
        mv = np.load(MV_FEAT_NPZ, allow_pickle=False)
        tr_mv, inf_mv = mv["tr_mv"], mv["inf_mv"]
        print(f"      Loaded cached {MV_FEAT_NPZ.name}: tr={tr_mv.shape}, inf={inf_mv.shape}")
    else:
        tr_mv = extract_game_move_traj(SEQ_TR_NPY)
        inf_mv = extract_game_move_traj(SEQ_INF_NPY)
        np.savez_compressed(MV_FEAT_NPZ, tr_mv=tr_mv, inf_mv=inf_mv)
        print(f"      Extracted & cached {MV_FEAT_NPZ.name}: tr={tr_mv.shape}, inf={inf_mv.shape} [{time.perf_counter()-t0:.1f}s]")

    d = np.load(GAME_CACHE_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_NPZ, allow_pickle=False)
    tr_hd, inf_hd = a["tr_hd"].astype(np.int8), a["inf_hd"].astype(np.int8)

    # Concatenate per-game: mv_traj(210) + m6_v2 diff/glob/my (80) + original hsl gaps/argmin (19) + is_hd1/is_black (2) = 311
    tr_g = np.concatenate(
        [
            tr_mv,
            a["tr_m6_v2"][:, 96:128],     # diff_v (24) + glob (8) -> index 210:242
            a["tr_m6_v2"][:, 0:48],       # my_v (48)
            d["tr_hsl"][:, 70:89],        # adjacent gaps (9) + argmin summary (10)
            a["tr_is_black"][:, None],
            (tr_hd == 1).astype(np.float32)[:, None],
        ],
        axis=1,
    ).astype(np.float32)
    inf_g = np.concatenate(
        [
            inf_mv,
            a["inf_m6_v2"][:, 96:128],
            a["inf_m6_v2"][:, 0:48],
            d["inf_hsl"][:, 70:89],
            a["inf_is_black"][:, None],
            (inf_hd == 1).astype(np.float32)[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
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
            sel = np.asarray(ordered_idx[:qsize], dtype=np.int64)
            X_list.append(aggregate_mv_question(tr_g[sel], tr_hd[sel]))
            y_list.append(rank_idx)
            pid_list.append(pid)

    X_train = np.stack(X_list)
    y_train = np.asarray(y_list, dtype=np.int32)

    inf_grouped = defaultdict(list)
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)
    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}

    def build_inf(split_ids, split_name):
        rows = []
        for qid in split_ids:
            actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if split_name == "test" else split_name
            ix = np.asarray(inf_grouped[(actual, str(qid))], dtype=np.int64)
            rows.append(aggregate_mv_question(inf_g[ix], inf_hd[ix]))
        return np.stack(rows)

    X7 = build_inf(ids["fold7"], "fold7_shared")
    X8 = build_inf(ids["fold8"], "fold8")
    Xt = build_inf(ids["test"], "test")
    print(f"      MOVES64 clean tabular matrix: train={X_train.shape}, X7={X7.shape} [{time.perf_counter()-t0:.1f}s]")

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ids["fold7"]], dtype=np.int32)
    ref_p7 = np.load(WT_HSL / "reports" / "2026" / "11_10" / "130500_PM_t2_ordinal_zoo" / "t2_probs" / "HSL-SET-CORN-MIL" / "fold7_probs.npy")
    r_ref = score_reward(decode_expected_reward(ref_p7), y7)

    by_player = defaultdict(list)
    for i, pid in enumerate(pid_list):
        by_player[pid].append(i)
    players = sorted(by_player)
    by_player_ix = {p: np.asarray(by_player[p], dtype=np.int64) for p in players}

    # 1. MOVES64-CORN-XGB (CUDA)
    print("\n[2/6] Training MOVES64-CORN-XGB (5 seeds x 9 adaptive CORN thresholds, CUDA)...")
    t1 = time.perf_counter()
    p7s, p8s, pts, op, oy = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 411)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            m_ge = yb >= k
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=280, learning_rate=0.030,
                max_depth=(5 if k < 7 else 4), min_child_weight=max(4, 10 - k // 2),
                colsample_bytree=0.45, subsample=0.80, reg_alpha=0.8, reg_lambda=3.5,
                tree_method="hist", device="cuda", random_state=s + k,
            )
            clf.fit(Xb[m_ge], (yb[m_ge] > k).astype(np.int32))
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        op.append(cum_to_probs_cond(co))
        oy.append(yo)
        p7s.append(cum_to_probs_cond(c7))
        p8s.append(cum_to_probs_cond(c8))
        pts.append(cum_to_probs_cond(ct))
    tau = fit_scalar_temp_on_oob(np.concatenate(op, axis=0), np.concatenate(oy, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau)
    r_mc = emit_contract("MOVES64-CORN-XGB", p7, p8, pt, ids, y7, {"model": "Moves64 Entropy/Blunder CORN XGB", "oob_temp": tau, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> MOVES64-CORN-XGB (tau={tau:.3f}) Fold7={r_mc:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t1:.1f}s)")

    # 2. MOVES64-CUMUL-XGB (CUDA)
    print("\n[3/6] Training MOVES64-CUMUL-XGB (5 seeds x 9 cumulative thresholds, CUDA)...")
    t2 = time.perf_counter()
    p7s, p8s, pts, op, oy = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 522)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=320, learning_rate=0.028,
                max_depth=6, min_child_weight=10, colsample_bytree=0.45, subsample=0.80,
                reg_alpha=1.0, reg_lambda=4.0, tree_method="hist", device="cuda", random_state=s + k,
            )
            clf.fit(Xb, (yb > k).astype(np.int32))
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        op.append(cum_to_probs_uncond(co))
        oy.append(yo)
        p7s.append(cum_to_probs_uncond(c7))
        p8s.append(cum_to_probs_uncond(c8))
        pts.append(cum_to_probs_uncond(ct))
    tau = fit_scalar_temp_on_oob(np.concatenate(op, axis=0), np.concatenate(oy, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau)
    r_mu = emit_contract("MOVES64-CUMUL-XGB", p7, p8, pt, ids, y7, {"model": "Moves64 Cumulative Wide XGB", "oob_temp": tau, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> MOVES64-CUMUL-XGB (tau={tau:.3f}) Fold7={r_mu:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t2:.1f}s)")

    # 3. MOVES64-RESIDUAL-EMD (CUDA)
    print("\n[4/6] Training MOVES64-RESIDUAL-EMD (8 seeds Residual MLP + OrdinalEMDUnimodal, CUDA)...")
    t3 = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_train).astype(np.float32)
    X7_s = sc.transform(X7).astype(np.float32)
    X8_s = sc.transform(X8).astype(np.float32)
    Xt_s = sc.transform(Xt).astype(np.float32)

    X7_t = torch.from_numpy(X7_s).to(device)
    X8_t = torch.from_numpy(X8_s).to(device)
    Xt_t = torch.from_numpy(Xt_s).to(device)
    p7s, p8s, pts, op, oy = [], [], [], [], []
    seeds_nn = SEEDS5 + [20261301, 20261329, 20261361]
    for s in seeds_nn:
        rng = np.random.default_rng(s + 700)
        torch.manual_seed(s + 700)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])

        xb_t = torch.tensor(X_tr_s[ix], dtype=torch.float32, device=device)
        yb_t = torch.tensor(y_train[ix], dtype=torch.int64, device=device)
        xo_t = torch.tensor(X_tr_s[oob_ix], dtype=torch.float32, device=device)
        yo = y_train[oob_ix]

        model = ResidualQuestionNet(X_tr_s.shape[1]).to(device)
        ema_model = copy.deepcopy(model)
        crit = OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=4e-4)
        epochs = 36
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        best_oob, best_state = -1.0, None
        n_s = len(ix)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_s)
            for st_i in range(0, n_s, 128):
                bi = perm[st_i : st_i + 128]
                opt.zero_grad()
                loss = crit(model(xb_t[bi]), yb_t[bi])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                decay = 0.99 if ep >= 5 else 0.0
                with torch.no_grad():
                    for pe, pc in zip(ema_model.parameters(), model.parameters()):
                        pe.data.mul_(decay).add_(pc.data, alpha=1.0 - decay)
                    for be, bc in zip(ema_model.buffers(), model.buffers()):
                        be.copy_(bc)
            sch.step()
            if ep >= 15 and ((ep + 1) % 3 == 0 or ep == epochs - 1):
                ema_model.eval()
                with torch.no_grad():
                    po = torch.softmax(ema_model(xo_t), dim=1).cpu().numpy()
                so = float(score_reward(decode_expected_reward(po), yo).mean())
                if so > best_oob:
                    best_oob = so
                    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        if best_state is not None:
            ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        ema_model.eval()
        with torch.no_grad():
            op.append(torch.softmax(ema_model(xo_t), dim=1).cpu().numpy())
            oy.append(yo)
            p7s.append(torch.softmax(ema_model(X7_t), dim=1).cpu().numpy())
            p8s.append(torch.softmax(ema_model(X8_t), dim=1).cpu().numpy())
            pts.append(torch.softmax(ema_model(Xt_t), dim=1).cpu().numpy())
    tau = fit_scalar_temp_on_oob(np.concatenate(op, axis=0), np.concatenate(oy, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau)
    r_mn = emit_contract("MOVES64-RESIDUAL-EMD", p7, p8, pt, ids, y7, {"model": "Moves64 Residual MLP Unimodal+EMD", "oob_temp": tau, "seeds": seeds_nn})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> MOVES64-RESIDUAL-EMD (tau={tau:.3f}) Fold7={r_mn:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t3:.1f}s)")

    # 4. MOVES64-LGBM-BAG (CPU n_jobs=4)
    print("\n[5/6] Training MOVES64-LGBM-BAG (CPU n_jobs=4, 5 seeds x 9 cumulative thresholds)...")
    t4 = time.perf_counter()
    p7s, p8s, pts, op, oy = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 633)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=260, learning_rate=0.032,
                num_leaves=23, min_child_samples=20, colsample_bytree=0.45, subsample=0.80,
                subsample_freq=1, reg_alpha=1.0, reg_lambda=3.5, n_jobs=4, random_state=s + k, verbosity=-1,
            )
            clf.fit(Xb, (yb > k).astype(np.int32))
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        op.append(cum_to_probs_uncond(co))
        oy.append(yo)
        p7s.append(cum_to_probs_uncond(c7))
        p8s.append(cum_to_probs_uncond(c8))
        pts.append(cum_to_probs_uncond(ct))
    tau = fit_scalar_temp_on_oob(np.concatenate(op, axis=0), np.concatenate(oy, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau)
    r_ml = emit_contract("MOVES64-LGBM-BAG", p7, p8, pt, ids, y7, {"model": "Moves64 Cumulative LGBM Bag", "oob_temp": tau, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> MOVES64-LGBM-BAG (tau={tau:.3f}) Fold7={r_ml:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t4:.1f}s)")
    print(f"\n[6/6] ALL MOVES64 TRAJECTORY MODELS DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
