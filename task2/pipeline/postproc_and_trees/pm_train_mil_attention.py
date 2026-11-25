"""Train Game-Set Attention MIL + Dynamic Combinatorial Subsampling + Residual Unimodal Ordinal Nets on GPU.

Emits auditable probability contracts in t2_probs/:
- HSL-MIL-ATTN-EMD: Game-level Gated Attention MIL with Dynamic Subsampling across 81,450 games
- HSL-FUSE-RESIDUAL-UNIMODAL: Deep Residual MLP on 542-dim fused vectors with Unimodal Gaussian KL + EMD

Strict Data Isolation Guard: Folds 0-6 train ONLY. Fold 7 evaluation. Fold 8 shape-only. Fold 9 sealed.
"""
from __future__ import annotations

import os
import copy
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_eval as ev
from tools.pm_train_fused_trees import (
    CACHE_NPZ,
    TRUTH_PATH,
    OUT_ROOT,
    RANKS,
    EXP_NEG_1,
    SEEDS,
    enrich_per_game,
    aggregate_question_vec,
    decode_expected_reward,
    score_reward,
    paired_bootstrap,
    emit_contract,
)


class OrdinalEMDUnimodalLoss(nn.Module):
    """Combined CrossEntropy + Unimodal Gaussian KL + Squared CDF EMD + NegLog Official Reward."""
    def __init__(self, sigma: float = 0.75, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_uni: float = 0.75):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_uni = gamma_uni
        self.ce = nn.CrossEntropyLoss()

        # Precompute [10, 10] normalized unimodal Gaussian soft target matrix
        idx = torch.arange(10, dtype=torch.float32)
        dist = idx[None, :] - idx[:, None]
        soft = torch.exp(-0.5 * (dist / sigma) ** 2)
        soft = soft / soft.sum(dim=1, keepdim=True)
        self.register_buffer("soft_targets", soft)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        log_probs = torch.log_softmax(logits, dim=1)

        ce_loss = self.ce(logits, targets)

        # Unimodal KL divergence
        q_uni = self.soft_targets[targets]
        uni_kl = -torch.mean(torch.sum(q_uni * log_probs, dim=1))

        # Squared CDF EMD
        truth_onehot = torch.nn.functional.one_hot(targets, 10).float()
        cdf_pred = torch.cumsum(probs, dim=1)
        cdf_true = torch.cumsum(truth_onehot, dim=1)
        emd_loss = torch.mean((cdf_pred - cdf_true) ** 2)

        # Expected Reward Log-Loss
        b = targets.shape[0]
        row_ix = torch.arange(b, device=targets.device)
        p_y = probs[row_ix, targets]
        p_prev = torch.where(targets > 0, probs[row_ix, (targets - 1).clamp(min=0)], torch.zeros_like(p_y))
        p_next = torch.where(targets < 9, probs[row_ix, (targets + 1).clamp(max=9)], torch.zeros_like(p_y))
        rew_loss = -torch.mean(torch.log(p_y + EXP_NEG_1 * p_prev + EXP_NEG_1 * p_next + 1e-7))

        return 0.5 * ce_loss + self.gamma_uni * uni_kl + self.alpha_emd * emd_loss + self.beta_rew * rew_loss


class GameSetAttentionMIL(nn.Module):
    def __init__(self, game_dim: int = 240, emb_dim: int = 128):
        super().__init__()
        self.enc_in = nn.Sequential(
            nn.Linear(game_dim, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.res_block = nn.Sequential(
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
        )
        self.enc_out = nn.Sequential(
            nn.SiLU(),
            nn.Linear(192, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
        )
        # Gated attention MIL head
        self.attn_V = nn.Sequential(nn.Linear(emb_dim, 64), nn.Tanh())
        self.attn_U = nn.Sequential(nn.Linear(emb_dim, 64), nn.Sigmoid())
        self.attn_w = nn.Linear(64, 1)

        # Head takes: z_attn (128) + z_mean (128) + z_std (128) + z_max (128) + direct raw skip (52) = 564
        head_in = emb_dim * 4 + 52
        self.head = nn.Sequential(
            nn.Linear(head_in, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 10),
        )

    def forward(self, x_games: torch.Tensor, raw_skip: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x_games: [B, K, D], mask: [B, K] float (1 for valid, 0 for pad)
        h = self.enc_in(x_games)
        h = h + self.res_block(h)
        phi = self.enc_out(h)  # [B, K, emb_dim]

        m_exp = mask.unsqueeze(-1)  # [B, K, 1]
        count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]

        # Gated attention pooling
        a_logits = self.attn_w(self.attn_V(phi) * self.attn_U(phi)).squeeze(-1)  # [B, K]
        a_logits = a_logits.masked_fill(mask < 0.5, -1e9)
        attn = torch.softmax(a_logits, dim=1).unsqueeze(-1)  # [B, K, 1]
        z_attn = torch.sum(attn * phi, dim=1)

        # Masked mean / std / max
        phi_masked = phi * m_exp
        z_mean = torch.sum(phi_masked, dim=1) / count
        diff_sq = ((phi - z_mean.unsqueeze(1)) ** 2) * m_exp
        z_std = torch.sqrt(torch.sum(diff_sq, dim=1) / count + 1e-6)
        phi_for_max = phi.masked_fill(m_exp < 0.5, -1e4)
        z_max = torch.max(phi_for_max, dim=1).values

        # Direct skip from standardized raw game features: post_mean (10) + exp_prof (1) + m6 (40) + logK (1)
        skip_mean = torch.sum(raw_skip * m_exp, dim=1) / count  # [B, 51]
        log_k = torch.log(count) / math.log(20.0)
        feat = torch.cat([z_attn, z_mean, z_std, z_max, skip_mean, log_k], dim=1)
        return self.head(feat)


class ResidualQuestionNet(nn.Module):
    def __init__(self, in_dim: int = 542):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res1 = nn.Sequential(
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(256, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = h + self.res1(h)
        return self.head(h)


def extract_raw_skip(game_feats: np.ndarray) -> np.ndarray:
    # post_mean: 179:189 (10), exp_prof: 199:200 (1), m6: 200:240 (40) -> 51 dims
    return np.concatenate([game_feats[:, 179:189], game_feats[:, 199:200], game_feats[:, 200:240]], axis=1).astype(np.float32)


def pack_inference_sets(inf_feat: np.ndarray, inf_skip: np.ndarray, inf_grouped: dict, split_ids: list[str], split_name: str):
    n = len(split_ids)
    max_k = max(
        len(
            inf_grouped[
                (
                    next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped)
                    if split_name == "test"
                    else split_name,
                    str(qid),
                )
            ]
        )
        for qid in split_ids
    )
    x_arr = np.zeros((n, max_k, inf_feat.shape[1]), dtype=np.float32)
    s_arr = np.zeros((n, max_k, inf_skip.shape[1]), dtype=np.float32)
    m_arr = np.zeros((n, max_k), dtype=np.float32)
    q_vecs = []
    for row_i, qid in enumerate(split_ids):
        actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if split_name == "test" else split_name
        ix = inf_grouped[(actual, str(qid))]
        k = len(ix)
        x_arr[row_i, :k] = inf_feat[ix]
        s_arr[row_i, :k] = inf_skip[ix]
        m_arr[row_i, :k] = 1.0
        q_vecs.append(aggregate_question_vec(inf_feat[ix]))
    return x_arr, s_arr, m_arr, np.stack(q_vecs)


def main():
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("pm_train_mil_attention 需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 反向傳播，不得靜默退回 CPU）")
    device = torch.device("cuda")
    print(f"[1/4] Loading unified cache on {device}...")
    d = np.load(CACHE_NPZ, allow_pickle=False)
    tr_raw = enrich_per_game(d["tr_hsl"], d["tr_m6"])
    inf_raw = enrich_per_game(d["inf_hsl"], d["inf_m6"])

    # Standardize per-game vectors on Folds 0-6 ONLY
    scaler_game = StandardScaler()
    tr_norm = scaler_game.fit_transform(tr_raw).astype(np.float32)
    inf_norm = scaler_game.transform(inf_raw).astype(np.float32)

    tr_skip = extract_raw_skip(tr_norm)
    inf_skip = extract_raw_skip(inf_norm)

    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
    player_games = defaultdict(list)
    player_rank = {}
    for i in range(len(tr_fold)):
        pid = str(tr_pid[i])
        player_games[pid].append((str(tr_gid[i]), i))
        player_rank[pid] = int(tr_rank[i])

    eligible_players = [p for p, gl in sorted(player_games.items()) if len(gl) >= 5]
    print(f"      Eligible players (>=5 games): {len(eligible_players)} / {len(player_games)}")

    # Prepare inference sets
    inf_grouped = defaultdict(list)
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)

    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}
    # Note: aggregate_question_vec takes raw unstandardized game_feats, then we apply StandardScaler at question level for ResidualQuestionNet
    X7_g, S7_g, M7_g, Q7_raw = pack_inference_sets(inf_norm, inf_skip, inf_grouped, ids["fold7"], "fold7_shared")
    X8_g, S8_g, M8_g, Q8_raw = pack_inference_sets(inf_norm, inf_skip, inf_grouped, ids["fold8"], "fold8")
    Xt_g, St_g, Mt_g, Qt_raw = pack_inference_sets(inf_norm, inf_skip, inf_grouped, ids["test"], "test")
    # Recompute Q_raw from unstandardized inf_raw for ResidualQuestionNet
    _, _, _, Q7_raw = pack_inference_sets(inf_raw, inf_skip, inf_grouped, ids["fold7"], "fold7_shared")
    _, _, _, Q8_raw = pack_inference_sets(inf_raw, inf_skip, inf_grouped, ids["fold8"], "fold8")
    _, _, _, Qt_raw = pack_inference_sets(inf_raw, inf_skip, inf_grouped, ids["test"], "test")

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ids["fold7"]], dtype=np.int32)
    ref_p7 = np.load(WT_HSL / "reports" / "2026" / "11_08" / "152700_G5_t2_hsl_r7" / "t2_probs" / "HSL-K1-64-XXL-BAG" / "fold7_probs.npy")
    r_ref = score_reward(decode_expected_reward(ref_p7), y7)

    # Pre-index player game arrays on CPU for ultra-fast batch slicing
    tr_norm_t = torch.from_numpy(tr_norm).to(device)
    tr_skip_t = torch.from_numpy(tr_skip).to(device)

    X7_gt = torch.from_numpy(X7_g).to(device)
    S7_gt = torch.from_numpy(S7_g).to(device)
    M7_gt = torch.from_numpy(M7_g).to(device)
    X8_gt = torch.from_numpy(X8_g).to(device)
    S8_gt = torch.from_numpy(S8_g).to(device)
    M8_gt = torch.from_numpy(M8_g).to(device)
    Xt_gt = torch.from_numpy(Xt_g).to(device)
    St_gt = torch.from_numpy(St_g).to(device)
    Mt_gt = torch.from_numpy(Mt_g).to(device)

    # 1. Train Game-Set Attention MIL (5 bagged seeds with dynamic combinatorial subsampling)
    print("\n[2/4] Training HSL-MIL-ATTN-EMD (5 bagged seeds, dynamic subsampling on CUDA)...")
    t1 = time.perf_counter()
    p7s, p8s, pts = [], [], []
    for s_ix, seed in enumerate(SEEDS):
        st = time.perf_counter()
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        boot_players = rng.choice(eligible_players, size=len(eligible_players), replace=True)
        model = GameSetAttentionMIL(game_dim=tr_norm.shape[1], emb_dim=128).to(device)
        ema_model = copy.deepcopy(model)
        criterion = OrdinalEMDUnimodalLoss(sigma=0.75, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3e-4)
        epochs = 40
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)

        batch_size = 128
        n_boot = len(boot_players)
        # Pre-extract game index lists per unique boot player
        uniq_pool = [(p, np.asarray([ix for _, ix in player_games[p]], dtype=np.int64), player_rank[p]) for p in boot_players]

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(n_boot)
            for start in range(0, n_boot, batch_size):
                b_idx = perm[start : start + batch_size]
                bs = len(b_idx)
                k_target = int(rng.choice([5, 10, 15, 20]))
                # Build padded GPU gather indices
                g_mat = np.zeros((bs, 20), dtype=np.int64)
                m_mat = np.zeros((bs, 20), dtype=np.float32)
                y_arr = np.zeros(bs, dtype=np.int64)
                for r_i, p_i in enumerate(b_idx):
                    _, gids, rk = uniq_pool[int(p_i)]
                    k_take = min(k_target, len(gids))
                    chosen = rng.choice(gids, size=k_take, replace=False)
                    g_mat[r_i, :k_take] = chosen
                    m_mat[r_i, :k_take] = 1.0
                    y_arr[r_i] = rk

                g_t = torch.from_numpy(g_mat).to(device)
                m_t = torch.from_numpy(m_mat).to(device)
                y_t = torch.from_numpy(y_arr).to(device)

                xb = tr_norm_t[g_t]
                sb = tr_skip_t[g_t]
                optimizer.zero_grad()
                logits = model(xb, sb, m_t)
                loss = criterion(logits, y_t)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                # EMA update (start tracking after warmup)
                decay = 0.99 if ep >= 5 else 0.0
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)
                    for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b_cur)
            scheduler.step()

        ema_model.eval()
        with torch.no_grad():
            p7 = torch.softmax(ema_model(X7_gt, S7_gt, M7_gt), dim=1).cpu().numpy()
            p8 = torch.softmax(ema_model(X8_gt, S8_gt, M8_gt), dim=1).cpu().numpy()
            pt = torch.softmax(ema_model(Xt_gt, St_gt, Mt_gt), dim=1).cpu().numpy()
            p7s.append(p7)
            p8s.append(p8)
            pts.append(pt)
        sr = float(score_reward(decode_expected_reward(p7), y7).mean())
        print(f"      Seed {seed} ({s_ix+1}/{len(SEEDS)}): Fold7={sr:.6f} ({time.perf_counter()-st:.1f}s)")

    p7_mil, p8_mil, pt_mil = np.mean(p7s, axis=0), np.mean(p8s, axis=0), np.mean(pts, axis=0)
    r_mil = emit_contract("HSL-MIL-ATTN-EMD", p7_mil, p8_mil, pt_mil, ids, y7, {"model": "GameSetAttentionMIL dynamic subsampling", "seeds": SEEDS})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7_mil), y7), r_ref)
    print(f"      ==> HSL-MIL-ATTN-EMD Fold7={r_mil:.6f} | vs XXL-BAG: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t1:.1f}s)")

    # 2. Train HSL-FUSE-RESIDUAL-UNIMODAL on canonical + 2nd permutation 542-dim vectors
    print("\n[3/4] Building 2x augmented canonical 542-dim training set for Residual Unimodal Net...")
    grouped = defaultdict(list)
    for i in range(len(tr_fold)):
        grouped[(int(tr_fold[i]), int(tr_rank[i]), str(tr_pid[i]))].append((str(tr_gid[i]), i))

    Q_list, y_list, pid_list = [], [], []
    for perm_pass in (0, 1):
        for (fold, rank_idx, pid), items in sorted(grouped.items()):
            items.sort(key=lambda x: x[0])
            seed = 20261105 + perm_pass * 7919 + fold * 1009 + rank_idx * 97 + int(pid[:6], 16)
            order = np.random.default_rng(seed).permutation(len(items))
            ordered_idx = [items[int(ix)][1] for ix in order]
            for qsize in (5, 10, 15, 20):
                if len(ordered_idx) < qsize:
                    continue
                sel = ordered_idx[:qsize]
                Q_list.append(aggregate_question_vec(inf_raw[:0] if False else tr_raw[sel]))
                y_list.append(rank_idx)
                pid_list.append(pid)

    Q_train_raw = np.stack(Q_list)
    y_train = np.asarray(y_list, dtype=np.int64)
    scaler_q = StandardScaler()
    Q_train = scaler_q.fit_transform(Q_train_raw).astype(np.float32)
    Q7 = scaler_q.transform(Q7_raw).astype(np.float32)
    Q8 = scaler_q.transform(Q8_raw).astype(np.float32)
    Qt = scaler_q.transform(Qt_raw).astype(np.float32)

    by_p = defaultdict(list)
    for i, p in enumerate(pid_list):
        by_p[p].append(i)
    players_q = sorted(by_p)

    print(f"[4/4] Training HSL-FUSE-RESIDUAL-UNIMODAL on {Q_train.shape} (5 seeds, CUDA)...")
    t2 = time.perf_counter()
    p7s, p8s, pts = [], [], []
    for s_ix, seed in enumerate(SEEDS):
        rng = np.random.default_rng(seed + 333)
        torch.manual_seed(seed + 333)
        sampled = rng.choice(players_q, size=len(players_q), replace=True)
        ix = np.asarray([i for p in sampled for i in by_p[p]], dtype=np.int64)

        xq_t = torch.tensor(Q_train[ix], dtype=torch.float32, device=device)
        yq_t = torch.tensor(y_train[ix], dtype=torch.int64, device=device)
        model = ResidualQuestionNet(in_dim=Q_train.shape[1]).to(device)
        ema_model = copy.deepcopy(model)
        criterion = OrdinalEMDUnimodalLoss(sigma=0.75, alpha_emd=2.0, beta_rew=1.0, gamma_uni=1.0).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=3e-4)
        epochs = 32
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=3e-5)

        n_s = len(ix)
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_s)
            for st_i in range(0, n_s, 128):
                bi = perm[st_i : st_i + 128]
                optimizer.zero_grad()
                loss = criterion(model(xq_t[bi]), yq_t[bi])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                decay = 0.99 if ep >= 5 else 0.0
                with torch.no_grad():
                    for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                        p_ema.data.mul_(decay).add_(p_cur.data, alpha=1.0 - decay)
                    for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                        b_ema.copy_(b_cur)
            scheduler.step()

        ema_model.eval()
        with torch.no_grad():
            p7 = torch.softmax(ema_model(torch.from_numpy(Q7).to(device)), dim=1).cpu().numpy()
            p8 = torch.softmax(ema_model(torch.from_numpy(Q8).to(device)), dim=1).cpu().numpy()
            pt = torch.softmax(ema_model(torch.from_numpy(Qt).to(device)), dim=1).cpu().numpy()
            p7s.append(p7)
            p8s.append(p8)
            pts.append(pt)
        sr = float(score_reward(decode_expected_reward(p7), y7).mean())
        print(f"      Seed {seed} ({s_ix+1}/{len(SEEDS)}): Fold7={sr:.6f}")

    p7_res, p8_res, pt_res = np.mean(p7s, axis=0), np.mean(p8s, axis=0), np.mean(pts, axis=0)
    r_res = emit_contract("HSL-FUSE-RESIDUAL-UNIMODAL", p7_res, p8_res, pt_res, ids, y7, {"model": "ResidualQuestionNet 542-dim Unimodal+EMD", "seeds": SEEDS})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7_res), y7), r_ref)
    print(f"      ==> HSL-FUSE-RESIDUAL-UNIMODAL Fold7={r_res:.6f} | vs XXL-BAG: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t2:.1f}s)")
    print(f"\nALL MIL/NN MODELS DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
