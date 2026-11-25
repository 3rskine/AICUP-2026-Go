"""Train Task 2 Aligned + Clean HD<=1 Subset Models on Folds 0-6 (CPU+GPU Safe).

Key improvements over prior PM ordinal zoo:
1. Uses pm_aligned_m6_cache_v2.npz: fixes target_color B/W swap bug (+128-dim richer features) and supplies true HD[n] + is_black.
2. HD<=1 Clean-Subset Bag Pooling (without leaking is_hd2plus into tree splits, since Official Test is 100% HD<=1):
   For any bag with >= 1 HD<=1 game, pools features / Bayesian log-evidence / SetTransformer attention strictly over HD<=1 games;
   falls back to all games only when a bag is 100% HD>=2 (2.6% of Fold 7, 0% of Official Test).
3. Folds 0-6 Player-OOB (Out-Of-Bag) EMA Snapshot Selection + 1D Scalar Logit Temperature Calibration (0 Fold 7 leakage!).
4. Adaptive class regularization on sparse top conditional CORN thresholds (4D/5D/6D).

Contracts emitted to reports/2026/11_10/140000_PM_t2_aligned_v2/t2_probs/:
- HSL2-SET-CORN-MIL
- HSL2-SETTRANS-EMD-BAG
- HSL2-CORN-COND-XGB
- HSL2-CUMUL-XGB-WIDE
- HSL2-CUMUL-LGBM-BAG

Strict Data Isolation Guard: Folds 0-6 train/OOB ONLY. Fold 7 eval ONLY. Fold 8 shape-only. Fold 9 NEVER read.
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
from scipy.optimize import minimize_scalar
from sklearn.preprocessing import StandardScaler

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_eval as ev

GAME_CACHE_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
ALIGNED_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_aligned_m6_cache_v2.npz"
TRUTH_PATH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
OUT_ROOT = WT_HSL / "reports" / "2026" / "11_10" / "140000_PM_t2_aligned_v2" / "t2_probs"
RANKS = ev.RANKS
EXP_NEG_1 = math.exp(-1.0)
SEEDS5 = [20261106, 20261117, 20261143, 20261204, 20261212]
SEEDS10 = [
    20261106, 20261117, 20261143, 20261204, 20261212,
    20261301, 20261329, 20261361, 20261387, 20261409,
]


def softmax_np(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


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


def enrich_per_game_v3(hsl: np.ndarray, m6_v2: np.ndarray, hd: np.ndarray, is_black: np.ndarray) -> np.ndarray:
    """Enrich [N, 119] + [N, 128] + clean metadata [is_hd1, is_black] -> [N, 373]. Zero is_hd2plus column!"""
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

    slope_mid_open = mid_nll - open_nll
    slope_end_open = end_nll - open_nll

    post_t2 = softmax_np(-rel_mean * 2.5, axis=1)
    post_t5 = softmax_np(-rel_mean * 5.0, axis=1)
    post_t10 = softmax_np(-rel_mean * 10.0, axis=1)
    post_mid = softmax_np(-rel_mid * 5.0, axis=1)

    idx = np.arange(10, dtype=np.float32)[None, :]
    exp_t2 = np.sum(post_t2 * idx, axis=1, keepdims=True)
    exp_t5 = np.sum(post_t5 * idx, axis=1, keepdims=True)
    exp_t10 = np.sum(post_t10 * idx, axis=1, keepdims=True)
    std_t5 = np.sqrt(np.sum(post_t5 * ((idx - exp_t5) ** 2), axis=1, keepdims=True) + 1e-6)

    is_hd1 = (hd == 1).astype(np.float32)[:, None]
    is_blk = is_black.astype(np.float32)[:, None]

    # Layout [373]:
    # 0:119   hsl
    # 119:129 rel_mean
    # 129:139 rel_q50
    # 139:149 rel_open
    # 149:159 rel_mid
    # 159:169 rel_end
    # 169:179 nll_iqr
    # 179:189 slope_mid_open
    # 189:199 slope_end_open
    # 199:209 post_t2
    # 209:219 post_t5
    # 219:229 post_t10
    # 229:239 post_mid
    # 239:243 exp_t2, exp_t5, exp_t10, std_t5
    # 243:371 m6_v2 (48 my + 48 opp + 24 diff + 8 glob)
    # 371:373 is_hd1, is_black
    return np.concatenate(
        [
            hsl, rel_mean, rel_q50, rel_open, rel_mid, rel_end, nll_iqr,
            slope_mid_open, slope_end_open,
            post_t2, post_t5, post_t10, post_mid,
            exp_t2, exp_t5, exp_t10, std_t5,
            m6_v2, is_hd1, is_blk,
        ],
        axis=1,
    ).astype(np.float32)


def aggregate_question_clean(g: np.ndarray, hd_slice: np.ndarray) -> np.ndarray:
    """Clean HD<=1 subset aggregation (falls back to all games ONLY if 0 HD<=1 games exist in bag)."""
    clean_mask = hd_slice <= 1
    g_use = g[clean_mask] if bool(clean_mask.any()) else g
    k = float(g_use.shape[0])
    log_k = math.log(k)

    mean_v = np.mean(g_use, axis=0)
    std_v = np.std(g_use, axis=0)

    rel_mean_g = g_use[:, 119:129]
    sum_rel = np.sum(rel_mean_g, axis=0)
    mean_rel = np.mean(rel_mean_g, axis=0)
    bayes_p3 = softmax_np(-sum_rel * 0.6, axis=0)
    bayes_p6 = softmax_np(-sum_rel * 1.2, axis=0)
    bayes_mean5 = softmax_np(-mean_rel * 5.0, axis=0)
    bayes_mid = softmax_np(-np.sum(g_use[:, 149:159], axis=0) * 0.8, axis=0)

    sorted_bp6 = np.sort(bayes_p6)
    bayes_margin = np.array([sorted_bp6[-1] - sorted_bp6[-2]], dtype=np.float32)
    idx = np.arange(10, dtype=np.float32)
    bayes_exp = np.array([np.sum(bayes_p6 * idx), np.sum(bayes_p3 * idx), np.sum(bayes_mean5 * idx)], dtype=np.float32)

    # Quartiles over discriminative HSL + target-aligned m6_v2 my_v[:16], diff_v(24), glob(8)
    key_cols = np.concatenate(
        [
            g_use[:, 119:129],   # rel_mean (10)
            g_use[:, 149:159],   # rel_mid (10)
            g_use[:, 209:219],   # post_t5 (10)
            g_use[:, 239:243],   # exp/std (4)
            g_use[:, 243:259],   # m6_v2 my opening + shape (16)
            g_use[:, 339:371],   # m6_v2 diff_v(24) + glob(8)
        ],
        axis=1,
    )
    q25 = np.percentile(key_cols, 25, axis=0).astype(np.float32)
    q50 = np.percentile(key_cols, 50, axis=0).astype(np.float32)
    q75 = np.percentile(key_cols, 75, axis=0).astype(np.float32)

    size_feats = np.array([k, log_k, bayes_exp[0] * log_k], dtype=np.float32)
    return np.concatenate(
        [mean_v, std_v, q25, q50, q75, bayes_p3, bayes_p6, bayes_mean5, bayes_mid, bayes_margin, bayes_exp, size_feats]
    ).astype(np.float32)


def cum_to_probs_uncond(c_list: list[np.ndarray]) -> np.ndarray:
    cum = np.stack(c_list, axis=1)
    for j in range(1, 9):
        cum[:, j] = np.minimum(cum[:, j], cum[:, j - 1])
    probs = np.zeros((cum.shape[0], 10), dtype=np.float32)
    probs[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        probs[:, j] = cum[:, j - 1] - cum[:, j]
    probs[:, 9] = cum[:, 8]
    probs = np.clip(probs, 1e-6, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def cum_to_probs_cond(cond_list: list[np.ndarray]) -> np.ndarray:
    cond = np.stack(cond_list, axis=1)
    cum = np.cumprod(cond, axis=1)
    probs = np.zeros((cum.shape[0], 10), dtype=np.float32)
    probs[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        probs[:, j] = cum[:, j - 1] - cum[:, j]
    probs[:, 9] = cum[:, 8]
    probs = np.clip(probs, 1e-6, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)


def fit_scalar_temp_on_oob(probs_oob: np.ndarray, y_oob: np.ndarray) -> float:
    """Tune 1D power/logit temperature on Folds 0-6 OOB probabilities minimizing smooth expected-reward NLL."""
    log_p = np.log(np.clip(probs_oob.astype(np.float64), 1e-7, 1.0))
    row_ix = np.arange(len(y_oob))
    y_prev = np.clip(y_oob - 1, 0, 9)
    y_next = np.clip(y_oob + 1, 0, 9)
    m_prev = (y_oob > 0).astype(np.float64)
    m_next = (y_oob < 9).astype(np.float64)

    def nll_rew(temp: float) -> float:
        scaled = log_p / temp
        scaled -= scaled.max(axis=1, keepdims=True)
        e = np.exp(scaled)
        p = e / e.sum(axis=1, keepdims=True)
        u = p[row_ix, y_oob] + EXP_NEG_1 * m_prev * p[row_ix, y_prev] + EXP_NEG_1 * m_next * p[row_ix, y_next]
        return float(-np.mean(np.log(np.clip(u, 1e-7, 1.0))) + 0.02 * (temp - 1.0) ** 2)

    res = minimize_scalar(nll_rew, bounds=(0.65, 1.45), method="bounded")
    return float(res.x)


def apply_temp_probs(probs: np.ndarray, temp: float) -> np.ndarray:
    scaled = np.log(np.clip(probs.astype(np.float64), 1e-7, 1.0)) / temp
    scaled -= scaled.max(axis=1, keepdims=True)
    e = np.exp(scaled)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


class OrdinalEMDUnimodalLoss(nn.Module):
    def __init__(self, sigma: float = 0.70, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_uni: float = 0.75):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_uni = gamma_uni
        self.ce = nn.CrossEntropyLoss()
        idx = torch.arange(10, dtype=torch.float32)
        dist = idx[None, :] - idx[:, None]
        soft = torch.exp(-0.5 * (dist / sigma) ** 2)
        soft = soft / soft.sum(dim=1, keepdim=True)
        self.register_buffer("soft_targets", soft)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        log_probs = torch.log_softmax(logits, dim=1)
        ce_loss = self.ce(logits, targets)
        q_uni = self.soft_targets[targets]
        uni_kl = -torch.mean(torch.sum(q_uni * log_probs, dim=1))
        truth_onehot = torch.nn.functional.one_hot(targets, 10).float()
        emd_loss = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(truth_onehot, dim=1)) ** 2)
        row_ix = torch.arange(targets.shape[0], device=targets.device)
        p_y = probs[row_ix, targets]
        p_prev = torch.where(targets > 0, probs[row_ix, (targets - 1).clamp(min=0)], torch.zeros_like(p_y))
        p_next = torch.where(targets < 9, probs[row_ix, (targets + 1).clamp(max=9)], torch.zeros_like(p_y))
        rew_loss = -torch.mean(torch.log(p_y + EXP_NEG_1 * p_prev + EXP_NEG_1 * p_next + 1e-7))
        return 0.5 * ce_loss + self.gamma_uni * uni_kl + self.alpha_emd * emd_loss + self.beta_rew * rew_loss


class StickBreakingCORNLoss(nn.Module):
    def __init__(self, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_corn: float = 1.0):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_corn = gamma_corn
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    @staticmethod
    def logits_to_probs(cond_logits: torch.Tensor) -> torch.Tensor:
        log_q = torch.nn.functional.logsigmoid(cond_logits)
        log_1mq = torch.nn.functional.logsigmoid(-cond_logits)
        cum_log_q = torch.cumsum(log_q, dim=1)
        log_p = [log_1mq[:, 0:1]] + [cum_log_q[:, k - 1 : k] + log_1mq[:, k : k + 1] for k in range(1, 9)] + [cum_log_q[:, 8:9]]
        probs = torch.exp(torch.cat(log_p, dim=1))
        return probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-7)

    def forward(self, cond_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_corn = 0.0
        n_active = 0
        for k in range(9):
            mask_ge = targets >= k
            if torch.any(mask_ge):
                y_bin = (targets[mask_ge] > k).float()
                loss_corn = loss_corn + self.bce(cond_logits[mask_ge, k], y_bin).mean()
                n_active += 1
        loss_corn = loss_corn / max(1, n_active)
        probs = self.logits_to_probs(cond_logits)
        truth_onehot = torch.nn.functional.one_hot(targets, 10).float()
        emd_loss = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(truth_onehot, dim=1)) ** 2)
        row_ix = torch.arange(targets.shape[0], device=targets.device)
        p_y = probs[row_ix, targets]
        p_prev = torch.where(targets > 0, probs[row_ix, (targets - 1).clamp(min=0)], torch.zeros_like(p_y))
        p_next = torch.where(targets < 9, probs[row_ix, (targets + 1).clamp(max=9)], torch.zeros_like(p_y))
        rew_loss = -torch.mean(torch.log(p_y + EXP_NEG_1 * p_prev + EXP_NEG_1 * p_next + 1e-7))
        return self.gamma_corn * loss_corn + self.alpha_emd * emd_loss + self.beta_rew * rew_loss


class GameSetTransformerMIL(nn.Module):
    def __init__(self, game_dim: int = 373, skip_dim: int = 86, d_model: int = 160, out_dim: int = 10):
        super().__init__()
        self.enc_in = nn.Sequential(
            nn.Linear(game_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.res_block = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(256, d_model),
            nn.LayerNorm(d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_trans = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.post_norm = nn.LayerNorm(d_model)

        self.attn_V1 = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh())
        self.attn_U1 = nn.Sequential(nn.Linear(d_model, 64), nn.Sigmoid())
        self.attn_w1 = nn.Linear(64, 1)

        self.attn_V2 = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh())
        self.attn_U2 = nn.Sequential(nn.Linear(d_model, 64), nn.Sigmoid())
        self.attn_w2 = nn.Linear(64, 1)

        head_in = d_model * 5 + skip_dim + 1
        self.head = nn.Sequential(
            nn.Linear(head_in, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(224, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, out_dim),
        )

    def forward(self, x_games: torch.Tensor, raw_skip: torch.Tensor, clean_mask: torch.Tensor) -> torch.Tensor:
        h = self.enc_in(x_games)
        h = h + self.res_block(h)
        z0 = self.proj(h)

        pad_mask = clean_mask < 0.5
        z = self.post_norm(z0 + self.set_trans(z0, src_key_padding_mask=pad_mask))

        m_exp = clean_mask.unsqueeze(-1)
        count = clean_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        a1 = self.attn_w1(self.attn_V1(z) * self.attn_U1(z)).squeeze(-1).masked_fill(pad_mask, -1e9)
        z_attn1 = torch.sum(torch.softmax(a1, dim=1).unsqueeze(-1) * z, dim=1)

        a2 = self.attn_w2(self.attn_V2(z) * self.attn_U2(z)).squeeze(-1).masked_fill(pad_mask, -1e9)
        z_attn2 = torch.sum(torch.softmax(a2, dim=1).unsqueeze(-1) * z, dim=1)

        z_masked = z * m_exp
        z_mean = torch.sum(z_masked, dim=1) / count
        diff_sq = ((z - z_mean.unsqueeze(1)) ** 2) * m_exp
        z_std = torch.sqrt(torch.sum(diff_sq, dim=1) / count + 1e-6)
        z_max = torch.max(z.masked_fill(m_exp < 0.5, -1e4), dim=1).values

        skip_mean = torch.sum(raw_skip * m_exp, dim=1) / count
        log_k = torch.log(count) / math.log(20.0)
        feat = torch.cat([z_attn1, z_attn2, z_mean, z_std, z_max, skip_mean, log_k], dim=1)
        return self.head(feat)


def extract_raw_skip_v3(game_feats: np.ndarray) -> np.ndarray:
    # rel_mean(10) + post_t5(10) + post_mid(10) + exp/std(4) + my[:16] + diff_v(24) + glob(8) + is_hd1,is_black(2) + post_t10[:2](2) = 86
    return np.concatenate(
        [
            game_feats[:, 119:129],
            game_feats[:, 209:219],
            game_feats[:, 229:239],
            game_feats[:, 239:243],
            game_feats[:, 243:259],
            game_feats[:, 339:373],
            game_feats[:, 219:221],
        ],
        axis=1,
    ).astype(np.float32)


def pack_inference_sets_clean(
    inf_norm: np.ndarray,
    inf_skip: np.ndarray,
    inf_hd: np.ndarray,
    inf_grouped: dict,
    split_ids: list[str],
    split_name: str,
):
    n = len(split_ids)
    max_k = 20
    x_arr = np.zeros((n, max_k, inf_norm.shape[1]), dtype=np.float32)
    s_arr = np.zeros((n, max_k, inf_skip.shape[1]), dtype=np.float32)
    m_arr = np.zeros((n, max_k), dtype=np.float32)
    for row_i, qid in enumerate(split_ids):
        actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if split_name == "test" else split_name
        ix = np.asarray(inf_grouped[(actual, str(qid))], dtype=np.int64)
        k = len(ix)
        x_arr[row_i, :k] = inf_norm[ix]
        s_arr[row_i, :k] = inf_skip[ix]
        hd_bag = inf_hd[ix]
        clean = hd_bag <= 1
        m_arr[row_i, :k] = clean.astype(np.float32) if bool(clean.any()) else 1.0
    return x_arr, s_arr, m_arr


def main():
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    print(f"[1/7] Loading unified + aligned caches on {device}...")
    d = np.load(GAME_CACHE_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_NPZ, allow_pickle=False)

    tr_hd = a["tr_hd"].astype(np.int8)
    inf_hd = a["inf_hd"].astype(np.int8)
    tr_raw = enrich_per_game_v3(d["tr_hsl"], a["tr_m6_v2"], tr_hd, a["tr_is_black"])
    inf_raw = enrich_per_game_v3(d["inf_hsl"], a["inf_m6_v2"], inf_hd, a["inf_is_black"])

    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
    grouped = defaultdict(list)
    for i in range(len(tr_fold)):
        grouped[(int(tr_fold[i]), int(tr_rank[i]), str(tr_pid[i]))].append((str(tr_gid[i]), i))

    # Build canonical Folds 0-6 clean-subset tabular questions + deterministic per-player OOB eval bank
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
            X_list.append(aggregate_question_clean(tr_raw[sel], tr_hd[sel]))
            y_list.append(rank_idx)
            pid_list.append(pid)

    X_train = np.stack(X_list)
    y_train = np.asarray(y_list, dtype=np.int32)

    inf_grouped = defaultdict(list)
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)

    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}

    def build_inf_q(split_ids, split_name):
        rows = []
        for qid in split_ids:
            actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if split_name == "test" else split_name
            ix = np.asarray(inf_grouped[(actual, str(qid))], dtype=np.int64)
            rows.append(aggregate_question_clean(inf_raw[ix], inf_hd[ix]))
        return np.stack(rows)

    X7 = build_inf_q(ids["fold7"], "fold7_shared")
    X8 = build_inf_q(ids["fold8"], "fold8")
    Xt = build_inf_q(ids["test"], "test")
    print(f"      Clean-pooled tabular: train={X_train.shape}, X7={X7.shape} [{time.perf_counter()-t0:.1f}s]")

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ids["fold7"]], dtype=np.int32)
    ref_p7 = np.load(WT_HSL / "reports" / "2026" / "11_10" / "130500_PM_t2_ordinal_zoo" / "t2_probs" / "HSL-SET-CORN-MIL" / "fold7_probs.npy")
    r_ref = score_reward(decode_expected_reward(ref_p7), y7)

    by_player = defaultdict(list)
    for i, pid in enumerate(pid_list):
        by_player[pid].append(i)
    players = sorted(by_player)

    # ---------- NN / Set Transformer Prep ---------- #
    scaler_g = StandardScaler()
    tr_norm = scaler_g.fit_transform(tr_raw).astype(np.float32)
    inf_norm = scaler_g.transform(inf_raw).astype(np.float32)
    tr_skip = extract_raw_skip_v3(tr_norm)
    inf_skip = extract_raw_skip_v3(inf_norm)

    player_games = defaultdict(list)
    player_rank = {}
    for i in range(len(tr_fold)):
        pid = str(tr_pid[i])
        player_games[pid].append((str(tr_gid[i]), i))
        player_rank[pid] = int(tr_rank[i])
    eligible_players = [p for p, gl in sorted(player_games.items()) if len(gl) >= 5]

    # Pre-pack one deterministic validation bag per eligible Folds 0-6 player for leak-free OOB EMA & Temp tuning
    n_elig = len(eligible_players)
    oob_x = np.zeros((n_elig, 20, tr_norm.shape[1]), dtype=np.float32)
    oob_s = np.zeros((n_elig, 20, tr_skip.shape[1]), dtype=np.float32)
    oob_m = np.zeros((n_elig, 20), dtype=np.float32)
    oob_y = np.zeros(n_elig, dtype=np.int64)
    for pi, p in enumerate(eligible_players):
        items = sorted(player_games[p], key=lambda x: x[0])
        gids = np.asarray([ix for _, ix in items], dtype=np.int64)
        k_val = [5, 10, 15, 20][pi % 4]
        k_val = min(k_val, len(gids))
        rng_p = np.random.default_rng(20261110 + pi)
        sel = rng_p.choice(gids, size=k_val, replace=False)
        oob_x[pi, :k_val] = tr_norm[sel]
        oob_s[pi, :k_val] = tr_skip[sel]
        hd_sub = tr_hd[sel]
        clean = hd_sub <= 1
        oob_m[pi, :k_val] = clean.astype(np.float32) if bool(clean.any()) else 1.0
        oob_y[pi] = player_rank[p]

    X7_g, S7_g, M7_g = pack_inference_sets_clean(inf_norm, inf_skip, inf_hd, inf_grouped, ids["fold7"], "fold7_shared")
    X8_g, S8_g, M8_g = pack_inference_sets_clean(inf_norm, inf_skip, inf_hd, inf_grouped, ids["fold8"], "fold8")
    Xt_g, St_g, Mt_g = pack_inference_sets_clean(inf_norm, inf_skip, inf_hd, inf_grouped, ids["test"], "test")

    tr_norm_t = torch.from_numpy(tr_norm).to(device)
    tr_skip_t = torch.from_numpy(tr_skip).to(device)
    X7_gt, S7_gt, M7_gt = torch.from_numpy(X7_g).to(device), torch.from_numpy(S7_g).to(device), torch.from_numpy(M7_g).to(device)
    X8_gt, S8_gt, M8_gt = torch.from_numpy(X8_g).to(device), torch.from_numpy(S8_g).to(device), torch.from_numpy(M8_g).to(device)
    Xt_gt, St_gt, Mt_gt = torch.from_numpy(Xt_g).to(device), torch.from_numpy(St_g).to(device), torch.from_numpy(Mt_g).to(device)

    p_to_elig_ix = {p: i for i, p in enumerate(eligible_players)}

    def train_set_transformer(model_kind: str):
        p7s, p8s, pts = [], [], []
        oob_probs_all, oob_targets_all = [], []
        out_dim = 10 if model_kind == "emd" else 9
        for s_ix, seed in enumerate(SEEDS10):
            st = time.perf_counter()
            rng = np.random.default_rng(seed + (1000 if model_kind == "emd" else 51000))
            torch.manual_seed(seed + (1000 if model_kind == "emd" else 51000))
            boot_players = rng.choice(eligible_players, size=n_elig, replace=True)
            in_bag = set(boot_players.tolist())
            oob_indices = [p_to_elig_ix[p] for p in eligible_players if p not in in_bag]
            oob_xt = torch.from_numpy(oob_x[oob_indices]).to(device)
            oob_st = torch.from_numpy(oob_s[oob_indices]).to(device)
            oob_mt = torch.from_numpy(oob_m[oob_indices]).to(device)
            oob_yt = oob_y[oob_indices]

            model = GameSetTransformerMIL(game_dim=tr_norm.shape[1], skip_dim=tr_skip.shape[1], d_model=160, out_dim=out_dim).to(device)
            ema_model = copy.deepcopy(model)
            criterion = (
                OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
                if model_kind == "emd"
                else StickBreakingCORNLoss(alpha_emd=2.0, beta_rew=1.0, gamma_corn=1.0).to(device)
            )
            epochs = 48
            optimizer = torch.optim.AdamW(model.parameters(), lr=8.5e-4, weight_decay=3e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

            batch_size = 128
            uniq_pool = [(p, np.asarray([ix for _, ix in player_games[p]], dtype=np.int64), player_rank[p]) for p in boot_players]
            best_oob = -1.0
            best_state = None

            def infer_p(m_net, gx, sx, mx):
                out = m_net(gx, sx, mx)
                if model_kind == "emd":
                    return torch.softmax(out, dim=1).cpu().numpy()
                return StickBreakingCORNLoss.logits_to_probs(out).cpu().numpy()

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(n_elig)
                for start in range(0, n_elig, batch_size):
                    b_idx = perm[start : start + batch_size]
                    bs = len(b_idx)
                    k_target = int(rng.choice([5, 10, 15, 20]))
                    g_mat = np.zeros((bs, 20), dtype=np.int64)
                    m_mat = np.zeros((bs, 20), dtype=np.float32)
                    y_arr = np.zeros(bs, dtype=np.int64)
                    for r_i, p_i in enumerate(b_idx):
                        _, gids, rk = uniq_pool[int(p_i)]
                        k_take = min(k_target, len(gids))
                        chosen = rng.choice(gids, size=k_take, replace=False)
                        g_mat[r_i, :k_take] = chosen
                        hd_bag = tr_hd[chosen]
                        clean = hd_bag <= 1
                        m_mat[r_i, :k_take] = clean.astype(np.float32) if bool(clean.any()) else 1.0
                        y_arr[r_i] = rk

                    g_t = torch.from_numpy(g_mat).to(device)
                    m_t = torch.from_numpy(m_mat).to(device)
                    y_t = torch.from_numpy(y_arr).to(device)

                    optimizer.zero_grad()
                    logits = model(tr_norm_t[g_t], tr_skip_t[g_t], m_t)
                    loss = criterion(logits, y_t)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()

                    decay = 0.99 if ep >= 6 else 0.0
                    with torch.no_grad():
                        for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                            p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)
                        for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                            b_ema.copy_(b_cur)
                scheduler.step()

                if ep >= 20 and ((ep + 1) % 3 == 0 or ep == epochs - 1):
                    ema_model.eval()
                    with torch.no_grad():
                        poob = infer_p(ema_model, oob_xt, oob_st, oob_mt)
                    soob = float(score_reward(decode_expected_reward(poob), oob_yt).mean())
                    if soob > best_oob:
                        best_oob = soob
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

            if best_state is not None:
                ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            ema_model.eval()
            with torch.no_grad():
                poob_best = infer_p(ema_model, oob_xt, oob_st, oob_mt)
                p7 = infer_p(ema_model, X7_gt, S7_gt, M7_gt)
                p8 = infer_p(ema_model, X8_gt, S8_gt, M8_gt)
                pt = infer_p(ema_model, Xt_gt, St_gt, Mt_gt)
            oob_probs_all.append(poob_best)
            oob_targets_all.append(oob_yt)
            p7s.append(p7)
            p8s.append(p8)
            pts.append(pt)
            sr = float(score_reward(decode_expected_reward(p7), y7).mean())
            print(f"      Seed {seed} ({s_ix+1}/{len(SEEDS10)}): OOB={best_oob:.4f}, Fold7={sr:.6f} ({time.perf_counter()-st:.1f}s)")

        # Fit single scalar calibration temperature strictly on Folds 0-6 OOB predictions
        tau_oob = fit_scalar_temp_on_oob(np.concatenate(oob_probs_all, axis=0), np.concatenate(oob_targets_all, axis=0))
        p7_m = apply_temp_probs(np.mean(p7s, axis=0), tau_oob)
        p8_m = apply_temp_probs(np.mean(p8s, axis=0), tau_oob)
        pt_m = apply_temp_probs(np.mean(pts, axis=0), tau_oob)
        return p7_m, p8_m, pt_m, tau_oob

    print("\n[2/7] Training HSL2-SET-CORN-MIL (10 seeds, clean HD<=1 mask, OOB EMA + Temp, CUDA)...")
    t1 = time.perf_counter()
    p7, p8, pt, tau_sc = train_set_transformer("corn")
    r_sc = emit_contract("HSL2-SET-CORN-MIL", p7, p8, pt, ids, y7, {"model": "Clean-HD<=1 Aligned GameSetTransformerMIL StickBreakingCORN", "oob_temp": tau_sc, "seeds": SEEDS10})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HSL2-SET-CORN-MIL (tau={tau_sc:.3f}) Fold7={r_sc:.6f} | vs prior Best(0.643): {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t1:.1f}s)")

    print("\n[3/7] Training HSL2-SETTRANS-EMD-BAG (10 seeds, clean HD<=1 mask, OOB EMA + Temp, CUDA)...")
    t2 = time.perf_counter()
    p7, p8, pt, tau_st = train_set_transformer("emd")
    r_st = emit_contract("HSL2-SETTRANS-EMD-BAG", p7, p8, pt, ids, y7, {"model": "Clean-HD<=1 Aligned GameSetTransformerMIL OrdinalEMDUnimodal", "oob_temp": tau_st, "seeds": SEEDS10})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HSL2-SETTRANS-EMD-BAG (tau={tau_st:.3f}) Fold7={r_st:.6f} | vs prior Best(0.643): {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t2:.1f}s)")

    # Helper for tabular Folds 0-6 OOB temperature calibration across 5 bagged seeds
    n_q = len(X_train)
    by_player_ix = {p: np.asarray(by_player[p], dtype=np.int64) for p in players}

    print("\n[4/7] Training HSL2-CORN-COND-XGB (adaptive conditional CORN + clean pooling + OOB temp, CUDA)...")
    t3 = time.perf_counter()
    p7s, p8s, pts, oob_p_l, oob_y_l = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 111)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            mask_ge = yb >= k
            Xk, yk = Xb[mask_ge], (yb[mask_ge] > k).astype(np.int32)
            mcw = max(4, 10 - k // 2)
            mdepth = 5 if k < 7 else 4
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=270, learning_rate=0.032,
                max_depth=mdepth, min_child_weight=mcw, colsample_bytree=0.50, subsample=0.80,
                reg_alpha=0.8, reg_lambda=3.5, tree_method="hist", device="cuda", random_state=s + k,
            )
            clf.fit(Xk, yk)
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        oob_p_l.append(cum_to_probs_cond(co))
        oob_y_l.append(yo)
        p7s.append(cum_to_probs_cond(c7))
        p8s.append(cum_to_probs_cond(c8))
        pts.append(cum_to_probs_cond(ct))
    tau_cc = fit_scalar_temp_on_oob(np.concatenate(oob_p_l, axis=0), np.concatenate(oob_y_l, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau_cc)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau_cc)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau_cc)
    r_cc = emit_contract("HSL2-CORN-COND-XGB", p7, p8, pt, ids, y7, {"model": "Clean-HD<=1 Aligned Adaptive CORN XGB", "oob_temp": tau_cc, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HSL2-CORN-COND-XGB (tau={tau_cc:.3f}) Fold7={r_cc:.6f} | vs prior Best(0.643): {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t3:.1f}s)")

    print("\n[5/7] Training HSL2-CUMUL-XGB-WIDE (clean pooling + OOB temp, CUDA)...")
    t4 = time.perf_counter()
    p7s, p8s, pts, oob_p_l, oob_y_l = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 222)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            yk = (yb > k).astype(np.int32)
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=320, learning_rate=0.030,
                max_depth=6, min_child_weight=10, colsample_bytree=0.45, subsample=0.80,
                reg_alpha=1.0, reg_lambda=4.0, tree_method="hist", device="cuda", random_state=s + k,
            )
            clf.fit(Xb, yk)
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        oob_p_l.append(cum_to_probs_uncond(co))
        oob_y_l.append(yo)
        p7s.append(cum_to_probs_uncond(c7))
        p8s.append(cum_to_probs_uncond(c8))
        pts.append(cum_to_probs_uncond(ct))
    tau_ux = fit_scalar_temp_on_oob(np.concatenate(oob_p_l, axis=0), np.concatenate(oob_y_l, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau_ux)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau_ux)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau_ux)
    r_ux = emit_contract("HSL2-CUMUL-XGB-WIDE", p7, p8, pt, ids, y7, {"model": "Clean-HD<=1 Aligned Cumulative XGB Wide", "oob_temp": tau_ux, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HSL2-CUMUL-XGB-WIDE (tau={tau_ux:.3f}) Fold7={r_ux:.6f} | vs prior Best(0.643): {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t4:.1f}s)")

    print("\n[6/7] Training HSL2-CUMUL-LGBM-BAG (CPU n_jobs=4, clean pooling + OOB temp)...")
    t5 = time.perf_counter()
    p7s, p8s, pts, oob_p_l, oob_y_l = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 333)
        sampled = rng.choice(players, size=len(players), replace=True)
        in_bag = set(sampled.tolist())
        ix = np.concatenate([by_player_ix[p] for p in sampled])
        oob_ix = np.concatenate([by_player_ix[p] for p in players if p not in in_bag])
        Xb, yb = X_train[ix], y_train[ix]
        Xo, yo = X_train[oob_ix], y_train[oob_ix]
        c7, c8, ct, co = [], [], [], []
        for k in range(9):
            yk = (yb > k).astype(np.int32)
            clf = lgb.LGBMClassifier(
                objective="binary", n_estimators=260, learning_rate=0.035,
                num_leaves=23, min_child_samples=20, colsample_bytree=0.50, subsample=0.80,
                subsample_freq=1, reg_alpha=1.0, reg_lambda=3.5, n_jobs=4, random_state=s + k, verbosity=-1,
            )
            clf.fit(Xb, yk)
            co.append(clf.predict_proba(Xo)[:, 1])
            c7.append(clf.predict_proba(X7)[:, 1])
            c8.append(clf.predict_proba(X8)[:, 1])
            ct.append(clf.predict_proba(Xt)[:, 1])
        oob_p_l.append(cum_to_probs_uncond(co))
        oob_y_l.append(yo)
        p7s.append(cum_to_probs_uncond(c7))
        p8s.append(cum_to_probs_uncond(c8))
        pts.append(cum_to_probs_uncond(ct))
    tau_ul = fit_scalar_temp_on_oob(np.concatenate(oob_p_l, axis=0), np.concatenate(oob_y_l, axis=0))
    p7 = apply_temp_probs(np.mean(p7s, axis=0), tau_ul)
    p8 = apply_temp_probs(np.mean(p8s, axis=0), tau_ul)
    pt = apply_temp_probs(np.mean(pts, axis=0), tau_ul)
    r_ul = emit_contract("HSL2-CUMUL-LGBM-BAG", p7, p8, pt, ids, y7, {"model": "Clean-HD<=1 Aligned Cumulative LGBM Bag", "oob_temp": tau_ul, "seeds": SEEDS5})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HSL2-CUMUL-LGBM-BAG (tau={tau_ul:.3f}) Fold7={r_ul:.6f} | vs prior Best(0.643): {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t5:.1f}s)")

    print(f"\n[7/7] ALL ALIGNED CLEAN-SUBSET MODELS DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
