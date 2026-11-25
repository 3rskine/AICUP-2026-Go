"""End-to-End Hierarchical Move-to-Game Set Transformer (64 Moves x <=20 Games -> Rank) in bf16 CUDA.

Architecture:
1. Per-Move Intra-Game Encoder over [64, 53] enriched move tensors (rel_nll, softmax posterior, entropy, top1/3, ply, rank_adv):
   Linear -> Depthwise-Separable 1D Conv (captures local sequential patterns) -> TransformerEncoder -> Dual Gated Move Attention + Mean Pool
2. Game-Level Fusion with clean target_color-aligned M6 v2 + HSL summary + [is_hd1, is_black]
3. Cross-Game Permutation-Equivariant SetTransformerMIL with HD<=1 Clean-Subset Mask + OOB EMA & Scalar Temperature Calibration

Emits probability contracts to reports/2026/11_10/143000_PM_t2_hier64_set/t2_probs/:
- HIER64-SET-CORN
- HIER64-SET-EMD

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
from tools.pm_train_aligned_models import (
    GAME_CACHE_NPZ,
    ALIGNED_NPZ,
    TRUTH_PATH,
    RANKS,
    EXP_NEG_1,
    decode_expected_reward,
    score_reward,
    paired_bootstrap,
    fit_scalar_temp_on_oob,
    apply_temp_probs,
    OrdinalEMDUnimodalLoss,
    StickBreakingCORNLoss,
    enrich_per_game_v3,
    extract_raw_skip_v3,
)

SEQ_TR_NPY = WT_HSL / "data" / "g5_hsl_cache" / "pm_move_seq_tr_81450x64x43_f16.npy"
SEQ_INF_NPY = WT_HSL / "data" / "g5_hsl_cache" / "pm_move_seq_inf_29350x64x43_f16.npy"
OUT_ROOT = WT_HSL / "reports" / "2026" / "11_10" / "143000_PM_t2_hier64_set" / "t2_probs"
SEEDS8 = [20261106, 20261117, 20261143, 20261204, 20261212, 20261301, 20261329, 20261361]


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


class HierarchicalMoveToSetNet(nn.Module):
    def __init__(self, game_dim: int = 373, skip_dim: int = 86, d_move: int = 64, d_set: int = 160, out_dim: int = 10):
        super().__init__()
        self.mv_in = nn.Sequential(
            nn.Linear(53, d_move),
            nn.LayerNorm(d_move),
            nn.GELU(),
        )
        self.dw_conv = nn.Conv1d(d_move, d_move, kernel_size=3, padding=1, groups=d_move)
        self.pw_conv = nn.Sequential(nn.GELU(), nn.Conv1d(d_move, d_move, kernel_size=1), nn.GELU())
        mv_layer = nn.TransformerEncoderLayer(
            d_model=d_move, nhead=4, dim_feedforward=d_move * 2,
            dropout=0.10, activation="gelu", batch_first=True, norm_first=True,
        )
        self.mv_trans = nn.TransformerEncoder(mv_layer, num_layers=1)
        self.mv_norm = nn.LayerNorm(d_move)

        self.mv_V1 = nn.Sequential(nn.Linear(d_move, 32), nn.Tanh())
        self.mv_U1 = nn.Sequential(nn.Linear(d_move, 32), nn.Sigmoid())
        self.mv_w1 = nn.Linear(32, 1)

        self.mv_V2 = nn.Sequential(nn.Linear(d_move, 32), nn.Tanh())
        self.mv_U2 = nn.Sequential(nn.Linear(d_move, 32), nn.Sigmoid())
        self.mv_w2 = nn.Linear(32, 1)

        self.game_ctx = nn.Sequential(
            nn.Linear(game_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.fuse_game = nn.Sequential(
            nn.Linear(d_move * 3 + 160, d_set),
            nn.LayerNorm(d_set),
            nn.SiLU(),
            nn.Dropout(0.15),
        )

        set_layer = nn.TransformerEncoderLayer(
            d_model=d_set, nhead=4, dim_feedforward=d_set * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_trans = nn.TransformerEncoder(set_layer, num_layers=2)
        self.set_norm = nn.LayerNorm(d_set)

        self.g_V1 = nn.Sequential(nn.Linear(d_set, 64), nn.Tanh())
        self.g_U1 = nn.Sequential(nn.Linear(d_set, 64), nn.Sigmoid())
        self.g_w1 = nn.Linear(64, 1)

        self.g_V2 = nn.Sequential(nn.Linear(d_set, 64), nn.Tanh())
        self.g_U2 = nn.Sequential(nn.Linear(d_set, 64), nn.Sigmoid())
        self.g_w2 = nn.Linear(64, 1)

        head_in = d_set * 5 + skip_dim + 1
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

    @staticmethod
    def build_move_channels(seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # seq: [N, 64, 43]
        valid = seq[:, :, 42] > 0.5
        nll = seq[:, :, 0:10]
        rel = nll - nll.min(dim=-1, keepdim=True).values
        post = torch.softmax(-torch.clamp(rel, 0.0, 20.0) * 4.0, dim=-1)
        ent = seq[:, :, 10:20]
        t13 = seq[:, :, 20:40]
        ply_ph = seq[:, :, 40:42]
        adv = (nll[:, :, 0:1] - nll[:, :, 9:10])
        feats = torch.cat([rel, post, ent, t13, ply_ph, adv], dim=-1)  # 53 dims
        feats = feats * valid.unsqueeze(-1).to(feats.dtype)
        return feats, valid

    def forward(self, seq_set: torch.Tensor, x_games: torch.Tensor, raw_skip: torch.Tensor, clean_mask: torch.Tensor) -> torch.Tensor:
        # seq_set: [B, K, 64, 43], clean_mask: [B, K]
        b, k, m, _ = seq_set.shape
        active = clean_mask > 0.5  # [B, K]
        # Encode only active games to cut FLOPs & VRAM nearly in half on smaller K bags
        act_seq = seq_set[active]  # [N_act, 64, 43]
        mv_feats, mv_valid = self.build_move_channels(act_seq)  # [N_act, 64, 63]
        h = self.mv_in(mv_feats)
        hc = self.pw_conv(self.dw_conv(h.transpose(1, 2))).transpose(1, 2)
        h = h + hc
        mv_pad = ~mv_valid
        # Ensure at least move 0 isn't masked out to avoid NaN softmax on edge inputs
        mv_pad[:, 0] = False
        hm = self.mv_norm(h + self.mv_trans(h, src_key_padding_mask=mv_pad))

        a1 = self.mv_w1(self.mv_V1(hm) * self.mv_U1(hm)).squeeze(-1).masked_fill(mv_pad, -1e4)
        z_m1 = torch.sum(torch.softmax(a1, dim=1).unsqueeze(-1) * hm, dim=1)
        a2 = self.mv_w2(self.mv_V2(hm) * self.mv_U2(hm)).squeeze(-1).masked_fill(mv_pad, -1e4)
        z_m2 = torch.sum(torch.softmax(a2, dim=1).unsqueeze(-1) * hm, dim=1)
        mv_vf = mv_valid.unsqueeze(-1).to(hm.dtype)
        z_mm = torch.sum(hm * mv_vf, dim=1) / mv_vf.sum(dim=1).clamp(min=1.0)
        act_mv_emb = torch.cat([z_m1, z_m2, z_mm], dim=1)  # [N_act, 3*d_move]

        mv_grid = torch.zeros((b, k, act_mv_emb.shape[-1]), dtype=act_mv_emb.dtype, device=seq_set.device)
        mv_grid[active] = act_mv_emb

        g_ctx = self.game_ctx(x_games)
        z0 = self.fuse_game(torch.cat([mv_grid, g_ctx], dim=-1))

        pad_mask = ~active
        z = self.set_norm(z0 + self.set_trans(z0, src_key_padding_mask=pad_mask))

        m_exp = clean_mask.unsqueeze(-1)
        count = clean_mask.sum(dim=1, keepdim=True).clamp(min=1.0)

        ga1 = self.g_w1(self.g_V1(z) * self.g_U1(z)).squeeze(-1).masked_fill(pad_mask, -1e4)
        zg1 = torch.sum(torch.softmax(ga1, dim=1).unsqueeze(-1) * z, dim=1)
        ga2 = self.g_w2(self.g_V2(z) * self.g_U2(z)).squeeze(-1).masked_fill(pad_mask, -1e4)
        zg2 = torch.sum(torch.softmax(ga2, dim=1).unsqueeze(-1) * z, dim=1)

        z_masked = z * m_exp
        zg_mean = torch.sum(z_masked, dim=1) / count
        zg_std = torch.sqrt(torch.sum(((z - zg_mean.unsqueeze(1)) ** 2) * m_exp, dim=1) / count + 1e-6)
        zg_max = torch.max(z.masked_fill(m_exp < 0.5, -1e4), dim=1).values
        skip_mean = torch.sum(raw_skip * m_exp, dim=1) / count
        log_k = torch.log(count) / math.log(20.0)
        feat = torch.cat([zg1, zg2, zg_mean, zg_std, zg_max, skip_mean, log_k], dim=1)
        return self.head(feat)


def build_index_sets(inf_hd: np.ndarray, inf_grouped: dict, split_ids: list[str], split_name: str):
    n = len(split_ids)
    g_ix = np.zeros((n, 20), dtype=np.int64)
    m_arr = np.zeros((n, 20), dtype=np.float32)
    for row_i, qid in enumerate(split_ids):
        actual = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if split_name == "test" else split_name
        ix = np.asarray(inf_grouped[(actual, str(qid))], dtype=np.int64)
        k = len(ix)
        g_ix[row_i, :k] = ix
        clean = inf_hd[ix] <= 1
        m_arr[row_i, :k] = clean.astype(np.float32) if bool(clean.any()) else 1.0
    return g_ix, m_arr


@torch.no_grad()
def batched_predict(model, seq_cpu: np.ndarray, feat_t: torch.Tensor, skip_t: torch.Tensor, g_ix: np.ndarray, m_arr: np.ndarray, model_kind: str, device: torch.device, bs: int = 32):
    model.eval()
    outs = []
    n = len(g_ix)
    for st in range(0, n, bs):
        ed = min(n, st + bs)
        bi = torch.from_numpy(g_ix[st:ed]).to(device)
        bm = torch.from_numpy(m_arr[st:ed]).to(device)
        bseq = torch.from_numpy(seq_cpu[g_ix[st:ed]]).to(device=device, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(bseq, feat_t[bi], skip_t[bi], bm).float()
        if model_kind == "emd":
            outs.append(torch.softmax(logits, dim=1).cpu().numpy())
        else:
            outs.append(StickBreakingCORNLoss.logits_to_probs(logits).cpu().numpy())
    return np.concatenate(outs, axis=0)


def main():
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    print(f"[1/4] Loading caches & float16 move tensors (~580MB CPU) on {device}...")
    tr_seq = np.load(SEQ_TR_NPY, mmap_mode=None)   # ~427 MB float16 in RAM for fast random gather
    inf_seq = np.load(SEQ_INF_NPY, mmap_mode=None) # ~154 MB float16
    d = np.load(GAME_CACHE_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_NPZ, allow_pickle=False)

    tr_hd = a["tr_hd"].astype(np.int8)
    inf_hd = a["inf_hd"].astype(np.int8)
    tr_raw = enrich_per_game_v3(d["tr_hsl"], a["tr_m6_v2"], tr_hd, a["tr_is_black"])
    inf_raw = enrich_per_game_v3(d["inf_hsl"], a["inf_m6_v2"], inf_hd, a["inf_is_black"])

    sc = StandardScaler()
    tr_norm = sc.fit_transform(tr_raw).astype(np.float32)
    inf_norm = sc.transform(inf_raw).astype(np.float32)
    tr_skip = extract_raw_skip_v3(tr_norm)
    inf_skip = extract_raw_skip_v3(inf_norm)

    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
    player_games = defaultdict(list)
    player_rank = {}
    for i in range(len(tr_fold)):
        pid = str(tr_pid[i])
        player_games[pid].append((str(tr_gid[i]), i))
        player_rank[pid] = int(tr_rank[i])
    eligible = [p for p, gl in sorted(player_games.items()) if len(gl) >= 5]
    n_elig = len(eligible)
    p_to_ix = {p: i for i, p in enumerate(eligible)}

    # Deterministic Folds 0-6 OOB eval bags
    oob_gix = np.zeros((n_elig, 20), dtype=np.int64)
    oob_m = np.zeros((n_elig, 20), dtype=np.float32)
    oob_y = np.zeros(n_elig, dtype=np.int64)
    for pi, p in enumerate(eligible):
        items = sorted(player_games[p], key=lambda x: x[0])
        gids = np.asarray([ix for _, ix in items], dtype=np.int64)
        k_val = min([5, 10, 15, 20][pi % 4], len(gids))
        sel = np.random.default_rng(20261110 + pi).choice(gids, size=k_val, replace=False)
        oob_gix[pi, :k_val] = sel
        clean = tr_hd[sel] <= 1
        oob_m[pi, :k_val] = clean.astype(np.float32) if bool(clean.any()) else 1.0
        oob_y[pi] = player_rank[p]

    inf_grouped = defaultdict(list)
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)
    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}

    f7_ix, f7_m = build_index_sets(inf_hd, inf_grouped, ids["fold7"], "fold7_shared")
    f8_ix, f8_m = build_index_sets(inf_hd, inf_grouped, ids["fold8"], "fold8")
    ft_ix, ft_m = build_index_sets(inf_hd, inf_grouped, ids["test"], "test")

    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ids["fold7"]], dtype=np.int32)
    ref_p7 = np.load(WT_HSL / "reports" / "2026" / "11_10" / "130500_PM_t2_ordinal_zoo" / "t2_probs" / "HSL-SET-CORN-MIL" / "fold7_probs.npy")
    r_ref = score_reward(decode_expected_reward(ref_p7), y7)

    tr_norm_t = torch.from_numpy(tr_norm).to(device)
    tr_skip_t = torch.from_numpy(tr_skip).to(device)
    inf_norm_t = torch.from_numpy(inf_norm).to(device)
    inf_skip_t = torch.from_numpy(inf_skip).to(device)

    def run_kind(model_kind: str):
        out_dim = 9 if model_kind == "corn" else 10
        p7s, p8s, pts, oob_ps, oob_ys = [], [], [], [], []
        for s_ix, seed in enumerate(SEEDS8):
            st = time.perf_counter()
            off = 91000 if model_kind == "corn" else 11000
            rng = np.random.default_rng(seed + off)
            torch.manual_seed(seed + off)
            boot_p = rng.choice(eligible, size=n_elig, replace=True)
            in_bag = set(boot_p.tolist())
            oob_sel = np.asarray([p_to_ix[p] for p in eligible if p not in in_bag], dtype=np.int64)

            model = HierarchicalMoveToSetNet(tr_norm.shape[1], tr_skip.shape[1], d_move=64, d_set=160, out_dim=out_dim).to(device)
            ema_model = copy.deepcopy(model)
            crit = (
                StickBreakingCORNLoss(alpha_emd=2.0, beta_rew=1.0, gamma_corn=1.0).to(device)
                if model_kind == "corn"
                else OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
            )
            epochs = 32
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=3e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

            pool = [(p, np.asarray([ix for _, ix in player_games[p]], dtype=np.int64), player_rank[p]) for p in boot_p]
            batch_size = 32
            best_oob, best_state = -1.0, None

            for ep in range(epochs):
                model.train()
                perm = rng.permutation(n_elig)
                for st_i in range(0, n_elig, batch_size):
                    b_idx = perm[st_i : st_i + batch_size]
                    bs = len(b_idx)
                    k_t = int(rng.choice([5, 10, 15, 20]))
                    g_mat = np.zeros((bs, k_t), dtype=np.int64)
                    m_mat = np.zeros((bs, k_t), dtype=np.float32)
                    y_arr = np.zeros(bs, dtype=np.int64)
                    for r_i, p_i in enumerate(b_idx):
                        _, gids, rk = pool[int(p_i)]
                        kt = min(k_t, len(gids))
                        ch = rng.choice(gids, size=kt, replace=False)
                        g_mat[r_i, :kt] = ch
                        cl = tr_hd[ch] <= 1
                        m_mat[r_i, :kt] = cl.astype(np.float32) if bool(cl.any()) else 1.0
                        y_arr[r_i] = rk

                    gt = torch.from_numpy(g_mat).to(device)
                    mt = torch.from_numpy(m_mat).to(device)
                    yt = torch.from_numpy(y_arr).to(device)
                    bseq = torch.from_numpy(tr_seq[g_mat]).to(device=device, dtype=torch.float32)

                    opt.zero_grad()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(bseq, tr_norm_t[gt], tr_skip_t[gt], mt).float()
                        loss = crit(logits, yt)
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

                if ep >= 12 and ((ep + 1) % 4 == 0 or ep == epochs - 1):
                    poob = batched_predict(ema_model, tr_seq, tr_norm_t, tr_skip_t, oob_gix[oob_sel], oob_m[oob_sel], model_kind, device, bs=48)
                    soob = float(score_reward(decode_expected_reward(poob), oob_y[oob_sel]).mean())
                    if soob > best_oob:
                        best_oob = soob
                        best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

            if best_state is not None:
                ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            poob_b = batched_predict(ema_model, tr_seq, tr_norm_t, tr_skip_t, oob_gix[oob_sel], oob_m[oob_sel], model_kind, device, bs=48)
            p7 = batched_predict(ema_model, inf_seq, inf_norm_t, inf_skip_t, f7_ix, f7_m, model_kind, device, bs=48)
            p8 = batched_predict(ema_model, inf_seq, inf_norm_t, inf_skip_t, f8_ix, f8_m, model_kind, device, bs=48)
            pt = batched_predict(ema_model, inf_seq, inf_norm_t, inf_skip_t, ft_ix, ft_m, model_kind, device, bs=48)
            oob_ps.append(poob_b)
            oob_ys.append(oob_y[oob_sel])
            p7s.append(p7)
            p8s.append(p8)
            pts.append(pt)
            sr = float(score_reward(decode_expected_reward(p7), y7).mean())
            print(f"      Seed {seed} ({s_ix+1}/{len(SEEDS8)}): OOB={best_oob:.4f}, Fold7={sr:.6f} ({time.perf_counter()-st:.1f}s)")

        tau = fit_scalar_temp_on_oob(np.concatenate(oob_ps, axis=0), np.concatenate(oob_ys, axis=0))
        return apply_temp_probs(np.mean(p7s, axis=0), tau), apply_temp_probs(np.mean(p8s, axis=0), tau), apply_temp_probs(np.mean(pts, axis=0), tau), tau

    print("\n[2/4] Training HIER64-SET-CORN (8 seeds End-to-End Move->Game Set Transformer, bf16 CUDA)...")
    t1 = time.perf_counter()
    p7, p8, pt, tau_c = run_kind("corn")
    rc_s = emit_contract("HIER64-SET-CORN", p7, p8, pt, ids, y7, {"model": "Hierarchical Move-to-Game Set Transformer StickBreakingCORN", "oob_temp": tau_c, "seeds": SEEDS8})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HIER64-SET-CORN (tau={tau_c:.3f}) Fold7={rc_s:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t1:.1f}s)")

    print("\n[3/4] Training HIER64-SET-EMD (8 seeds End-to-End Move->Game Set Transformer, bf16 CUDA)...")
    t2 = time.perf_counter()
    p7, p8, pt, tau_e = run_kind("emd")
    re_s = emit_contract("HIER64-SET-EMD", p7, p8, pt, ids, y7, {"model": "Hierarchical Move-to-Game Set Transformer OrdinalEMDUnimodal", "oob_temp": tau_e, "seeds": SEEDS8})
    md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7), y7), r_ref)
    print(f"      ==> HIER64-SET-EMD (tau={tau_e:.3f}) Fold7={re_s:.6f} | vs prior Best: {md:+.6f} [{lo:+.6f}, {hi:+.6f}] ({time.perf_counter()-t2:.1f}s)")
    print(f"\n[4/4] ALL HIERARCHICAL MOVE-TO-SET MODELS DONE in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
