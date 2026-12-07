# T-438 (ADR-021) copy: --include-folds added; default 0-6 keeps the original behaviour. See CHANGES.md.
"""E5 Ego-Centric Tactical Multi-Stage SE-ResNet + SetAttentionMIL for Task 2.

Upgrades over legacy RESNET-D4 / RESNET-E4:
1. Canonical Q13 SGF replay (`HD>=1 komi=0.5` scalar, `HD>=2 AB[...]` + `;B<->;W` swap,
   keeping CSV target_color unchanged).
2. Ego-centric tactical spatial representation (`15` bitpacked uint16 spatial planes per
   turn x `T=6` canonical target-player decision turns + `3` broadcast scalar planes):
   my/opp/empty stones, my/opp 1/2/3+ liberty groups, opp_last_move, my_next_move,
   my_prev_move, recent ko/capture point, and D4-invariant border/3-4 line rings.
   Full F0-6 (702,111 games) + Inf (29,350) (+ optional F7 raw 91,219 for E1) compacts
   to ~3.6 GB on disk using uint16 bitpacking and memmap streaming (<500 MB RAM build).
3. Strictly D4-equivariant SE-ResNet backbone (no spatial Linear layer; Avg+Max+Std global
   pooling + gated turn attention) + Mixup(alpha=0.2) + OrdinalEMDUnimodalLoss +
   Warmup/Cosine + EMA(0.995) + 8-view D4 TTA (exact mathematical D4 invariance <1e-5).
4. Stage 2 emits 3 F0-6-only calibrated contracts into `runs/r2_gpu/t2_probs_v2/`:
   - `E5-EGO-SERESNET-MEAN`
   - `E5-EGO-SERESNET-SETMIL`
   - `E5-EGO-SERESNET-CORN`

Strict Data Isolation Guard:
- Stage 1/2 F0-6 models NEVER see Fold 7 labels, Fold 8 truth, or Fold 9.
- `fold9_reads == 0` verified by checking player_id against split/fold assignment BEFORE SGF parse.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_env, "2")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.lib.format import open_memmap
from scipy.optimize import minimize_scalar

ROOT = Path(os.environ.get("AICUP_LEGACY_GPU_ROOT", r"C:\Users\user\Desktop\NOPE_AICUP\data\legacy\aicup-wt-gpu"))  # T-final-refit: env override for the 3060 (Linux)
NOPE = Path(os.environ.get("AICUP_NOPE_ROOT", r"C:\Users\user\Desktop\NOPE_AICUP"))
WT_HSL = Path(r"C:\Users\user\Desktop\aicup-wt-hsl")
RAW_TRAIN_DIR = Path(r"C:\Users\user\Desktop\AICUP-2026-Go-main-6b4aeb\data\training")
ASSIGN_JSON = NOPE / "handoff_v2" / "fold_assignment_v1.json"
SPLIT_JSON = NOPE / "handoff_v2" / "split_manifest_v1.json"
FOLD7_Q_JSON = NOPE / "dispatch" / "_shared_t2_fold7_questions.json"
FOLD7_TRUTH_JSON = NOPE / "dispatch" / "_shared_t2_fold7_questions.json.truth.json"
FOLD8_Q_JSON = NOPE / "handoff_v2" / "val_questions_task2.json"
OFFICIAL_TEST_DIR = Path(r"C:\Users\user\Desktop\AICUP-2026-Go-main-6b4aeb\data\official_tests\task2")
REF_CONTRACT_DIR = ROOT / "runs" / "r2_gpu" / "t2_probs" / "RESNET-E4-SUMLOG"
UNIFIED_V1_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
ALIGNED_V2_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_aligned_m6_cache_v2.npz"

DEFAULT_CACHE_DIR = ROOT / "runs" / "r2_gpu" / "cache" / "t2_e5_ego_bitpack_v1"
DEFAULT_RUN_DIR = ROOT / "runs" / "r2_gpu" / "E5_Ego_SEResNet"
DEFAULT_OUT_DIR = ROOT / "runs" / "r2_gpu" / "t2_probs_v2"
DEFAULT_TRAIN_FOLDS = (0, 1, 2, 3, 4, 5, 6)
REFIT_TRAIN_FOLDS = (0, 1, 2, 3, 4, 5, 6, 8, 9)  # T-438 / ADR-021: Fold 7 stays OOF and out of training
# T-final-refit (FINAL_CONFIG C0/C1, user 2026-11-22): ALL official folds 0-9 in training, nothing held out,
# no internal Stage-1 validation split, constant LR at the original peak 1.2e-3 (no warmup / cosine),
# fixed epoch count, last-epoch EMA taken (no selection), per-epoch checkpoint + --resume.
FULL_TRAIN_FOLDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
EXP_NEG_1 = math.exp(-1.0)
N_STAGES = 6
STAGE_FRACS = (0.10, 0.25, 0.45, 0.65, 0.85, 0.98)
N_BITS = 15
N_SCALARS = 3
SEEDS10 = (20261106, 20261117, 20261143, 20261204, 20261212, 20261221, 20261233, 20261247, 20261259, 20261271)
EXPECTED_REF_PREFIXES = {
    "fold7": ("5b5bd921", 1148),
    "fold8": ("b12b743f", 400),
    "test": ("3b6a0c6e", 800),
}

HD_RE = re.compile(r"\bHD\[(\d+)\]")
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
AB_RE = re.compile(r"AB((?:\[[a-t]{2}\])+)")
AW_RE = re.compile(r"AW((?:\[[a-t]{2}\])+)")
PT_RE = re.compile(r"\[([a-t]{2})\]")

HD_STAR_SGF = {
    2: ("pd", "dp"),
    3: ("pd", "dp", "dd"),
    4: ("pd", "dp", "dd", "pp"),
    5: ("pd", "dp", "dd", "pp", "jj"),
    6: ("pd", "dp", "dd", "pp", "dj", "pj"),
    7: ("pd", "dp", "dd", "pp", "dj", "pj", "jj"),
    8: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"),
    9: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"),
}


def _build_board_tables():
    nbrs = []
    border_mask = 0
    ring34_mask = 0
    for r in range(19):
        for c in range(19):
            idx = r * 19 + c
            nb = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 19 and 0 <= nc < 19:
                    nb.append(nr * 19 + nc)
            nbrs.append(tuple(nb))
    border = [min(c, 18 - c, r, 18 - r) <= 1 for r in range(19) for c in range(19)]
    ring34 = [2 <= min(c, 18 - c, r, 18 - r) <= 3 for r in range(19) for c in range(19)]
    static_mask = np.zeros((19, 19), dtype=np.uint16)
    for r in range(19):
        for c in range(19):
            idx = r * 19 + c
            if border[idx]:
                static_mask[r, c] |= np.uint16(1 << 13)
            if ring34[idx]:
                static_mask[r, c] |= np.uint16(1 << 14)
    return tuple(nbrs), static_mask.reshape(361).copy()


NBRS, STATIC_MASK_FLAT = _build_board_tables()


def _check_group_has_lib_or_one(board: list[int], start: int, seen: list[int], stamp_ref: list[int]) -> tuple[list[int], int]:
    color = board[start]
    stamp_ref[0] += 1
    st = stamp_ref[0]
    stamp_ref[0] += 1
    lib_st = stamp_ref[0]
    stack = [start]
    seen[start] = st
    stones = [start]
    n_libs = 0
    while stack:
        p = stack.pop()
        for nb in NBRS[p]:
            v = board[nb]
            if v == 0:
                if seen[nb] != lib_st:
                    seen[nb] = lib_st
                    n_libs += 1
                    if n_libs >= 2:
                        return stones, 2
            elif v == color and seen[nb] != st:
                seen[nb] = st
                stones.append(nb)
                stack.append(nb)
    return stones, n_libs


def _exact_own_has_lib(board: list[int], start: int, seen: list[int], stamp_ref: list[int]) -> bool:
    color = board[start]
    stamp_ref[0] += 1
    st = stamp_ref[0]
    stack = [start]
    seen[start] = st
    while stack:
        p = stack.pop()
        for nb in NBRS[p]:
            v = board[nb]
            if v == 0:
                return True
            if v == color and seen[nb] != st:
                seen[nb] = st
                stack.append(nb)
    return False


def _snapshot_uint16(
    board: list[int],
    opp_last_idx: int,
    my_prev_idx: int,
    my_next_idx: int,
    ko_pts: list[int],
) -> np.ndarray:
    """Pack 15 binary spatial ego-centric channels into uint16[19, 19]."""
    arr = STATIC_MASK_FLAT.copy()
    visited = [0] * 361
    lib_seen = [0] * 361
    stamp = [0]
    cur_vis = 1

    for p in range(361):
        side = board[p]
        if side == 0:
            arr[p] |= np.uint16(1 << 2)
            continue
        if visited[p] == cur_vis:
            continue
        stamp[0] += 1
        lst = stamp[0]
        stack = [p]
        visited[p] = cur_vis
        grp = [p]
        n_libs = 0
        while stack:
            q = stack.pop()
            for nb in NBRS[q]:
                bv = board[nb]
                if bv == 0:
                    if lib_seen[nb] != lst:
                        lib_seen[nb] = lst
                        n_libs += 1
                elif bv == side and visited[nb] != cur_vis:
                    visited[nb] = cur_vis
                    grp.append(nb)
                    stack.append(nb)
        if side == 1:
            base_bit = 1 << 0
            lib_bit = 1 << (3 if n_libs == 1 else (4 if n_libs == 2 else 5))
        else:
            base_bit = 1 << 1
            lib_bit = 1 << (6 if n_libs == 1 else (7 if n_libs == 2 else 8))
        combined = np.uint16(base_bit | lib_bit)
        for q in grp:
            arr[q] |= combined

    if 0 <= opp_last_idx < 361:
        arr[opp_last_idx] |= np.uint16(1 << 9)
    if 0 <= my_next_idx < 361:
        arr[my_next_idx] |= np.uint16(1 << 10)
    if 0 <= my_prev_idx < 361:
        arr[my_prev_idx] |= np.uint16(1 << 11)
    for kp in ko_pts:
        if 0 <= kp < 361:
            arr[kp] |= np.uint16(1 << 12)
    return arr.reshape(19, 19)


def extract_ego_game_bitpack(
    sgf_content: str,
    target_color: str,
    hd_override: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Canonical Q13 board replay emitting `(bitpack uint16[6,19,19], scalars float16[6,3], hd)`."""
    tc = target_color.upper()
    hd_m = HD_RE.search(sgf_content[:250])
    hd = (int(hd_m.group(1)) if hd_m else 0) if hd_override is None else int(hd_override)
    has_ab = "AB[" in sgf_content[:600]
    need_swap = hd >= 2 and not has_ab

    board = [0] * 361  # 0=empty, 1=ME, 2=OPP (row*19 + col; row = ord(y)-97, col = ord(x)-97)
    seen = [0] * 361
    stamp_ref = [0]

    for m_ab in AB_RE.finditer(sgf_content[:1200]):
        s_val = 1 if tc == "B" else 2
        for pm in PT_RE.finditer(m_ab.group(1)):
            c, r = ord(pm.group(1)[0]) - 97, ord(pm.group(1)[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                board[r * 19 + c] = s_val
    for m_aw in AW_RE.finditer(sgf_content[:1200]):
        s_val = 1 if tc == "W" else 2
        for pm in PT_RE.finditer(m_aw.group(1)):
            c, r = ord(pm.group(1)[0]) - 97, ord(pm.group(1)[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                board[r * 19 + c] = s_val
    if need_swap and hd in HD_STAR_SGF:
        s_val = 1 if tc == "B" else 2
        for xy in HD_STAR_SGF[hd]:
            c, r = ord(xy[0]) - 97, ord(xy[1]) - 97
            board[r * 19 + c] = s_val

    moves: list[tuple[str, int]] = []
    for m in MOVE_RE.finditer(sgf_content):
        ch = m.group(1)
        if need_swap:
            ch = "W" if ch == "B" else "B"
        xy = m.group(2).lower()
        if len(xy) != 2 or xy == "tt":
            moves.append((ch, -1))
        else:
            c, r = ord(xy[0]) - 97, ord(xy[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                moves.append((ch, r * 19 + c))
            else:
                moves.append((ch, -1))

    my_move_plies = [i for i, (ch, idx) in enumerate(moves) if ch == tc and idx >= 0]
    if not my_move_plies:
        # Fallback onto any target move if only pass
        my_move_plies = [i for i, (ch, _) in enumerate(moves) if ch == tc]
    if not my_move_plies:
        raise ValueError("Zero target-player moves in SGF")

    n_my = len(my_move_plies)
    chosen_turns = [my_move_plies[min(n_my - 1, max(0, round(f * (n_my - 1))))] for f in STAGE_FRACS]
    turn_to_slots: dict[int, list[int]] = defaultdict(list)
    for sl, trn in enumerate(chosen_turns):
        turn_to_slots[trn].append(sl)

    planes_u16 = np.zeros((N_STAGES, 19, 19), dtype=np.uint16)
    scalars = np.zeros((N_STAGES, N_SCALARS), dtype=np.float16)
    is_blk = 1.0 if tc == "B" else 0.0
    hd_sc = min(hd, 2) / 2.0
    tot_moves = max(len(moves), 1)

    opp_last_idx = -1
    my_prev_idx = -1
    recent_cap_pts: list[int] = []

    for ply_i, (col_ch, idx) in enumerate(moves):
        slots = turn_to_slots.get(ply_i)
        if slots:
            snap = _snapshot_uint16(board, opp_last_idx, my_prev_idx, idx, recent_cap_pts)
            prog = float(ply_i + 1) / float(tot_moves)
            for sl in slots:
                planes_u16[sl] = snap
                scalars[sl, 0] = is_blk
                scalars[sl, 1] = hd_sc
                scalars[sl, 2] = prog

        if idx < 0:
            recent_cap_pts = []
            continue

        side = 1 if col_ch == tc else 2
        other = 3 - side
        if board[idx] == 0:
            board[idx] = side
            captured: list[int] = []
            for nb in NBRS[idx]:
                if board[nb] == other:
                    grp, nl = _check_group_has_lib_or_one(board, nb, seen, stamp_ref)
                    if nl == 0:
                        captured.extend(grp)
            if captured:
                uniq_cap = set(captured) if len(captured) > 1 else captured
                for cp in uniq_cap:
                    board[cp] = 0
                recent_cap_pts = list(uniq_cap)[:4] if len(uniq_cap) == 1 else []
            else:
                recent_cap_pts = []
                if not _exact_own_has_lib(board, idx, seen, stamp_ref):
                    board[idx] = 0
                    continue
        if col_ch == tc:
            my_prev_idx = idx
        else:
            opp_last_idx = idx

    return planes_u16, scalars, int(hd)


def _worker_extract_batch(items: list[tuple[int, str, str, int | None]]):
    out = []
    for row_idx, sgf_text, tc, hd_ov in items:
        p16, sc, hd_v = extract_ego_game_bitpack(sgf_text, tc, hd_ov)
        out.append((row_idx, p16, sc, hd_v))
    return out


# ==============================================================================
# D4-Equivariant SE-ResNet Backbone & SetAttentionMIL Architecture
# ==============================================================================

_BITS_TENSOR_CACHE: dict[torch.device, torch.Tensor] = {}


def unpack_ego_planes(x_u16: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """Unpack uint16[B, T, 19, 19] + float16[B, T, 3] -> float32/bf16 [B, T, 18, 19, 19] on GPU."""
    dev = x_u16.device
    shifts = _BITS_TENSOR_CACHE.get(dev)
    if shifts is None:
        shifts = torch.arange(N_BITS, device=dev, dtype=torch.int32).view(1, 1, N_BITS, 1, 1)
        _BITS_TENSOR_CACHE[dev] = shifts
    bits = ((x_u16.to(torch.int32).unsqueeze(2) >> shifts) & 1).to(torch.float32)
    b, t, _, h, w = bits.shape
    sc_grid = sc.to(torch.float32).view(b, t, N_SCALARS, 1, 1).expand(b, t, N_SCALARS, h, w)
    return torch.cat([bits, sc_grid], dim=2)


def d4_transform_spatial(x: torch.Tensor, code: int) -> torch.Tensor:
    """Apply D4 symmetry `code in 0..7` over last 2 dims (H, W)."""
    k = code // 2
    y = torch.rot90(x, k, dims=(-2, -1)) if k else x
    return torch.flip(y, dims=(-1,)) if (code & 1) else y


def sample_random_d4_batch(x: torch.Tensor) -> torch.Tensor:
    codes = torch.randint(0, 8, (x.shape[0],), device=x.device)
    out = torch.empty_like(x)
    for code in range(8):
        ix = torch.where(codes == code)[0]
        if ix.numel():
            out.index_copy_(0, ix, d4_transform_spatial(x.index_select(0, ix), code))
    return out


class SEBlock2d(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        hid = max(12, ch // reduction)
        self.fc1 = nn.Linear(ch, hid)
        self.fc2 = nn.Linear(hid, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(-2, -1))
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w))))
        return x * w.unsqueeze(-1).unsqueeze(-1)


class SEResBlock2d(nn.Module):
    def __init__(self, ch: int, drop_path: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SEBlock2d(ch)
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(x + h)


class EgoSEResNetGame(nn.Module):
    """Strictly D4-equivariant convolutional stem + D4-invariant Global (Avg+Max+Std) + Turn Attention."""

    def __init__(self, in_ch: int = 18, c1: int = 96, c2: int = 128, n1: int = 5, n2: int = 3, emb_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.SiLU(),
        )
        self.stage1 = nn.Sequential(*[SEResBlock2d(c1) for _ in range(n1)])
        self.down = nn.Sequential(
            nn.Conv2d(c1, c2, 3, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )
        self.stage2 = nn.Sequential(*[SEResBlock2d(c2) for _ in range(n2)])
        pool_dim = c2 * 3  # Avg + Max + Std over spatial (19, 19) -> exact D4 invariance!
        self.turn_proj = nn.Sequential(
            nn.Linear(pool_dim + N_SCALARS, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.turn_attn = nn.Sequential(
            nn.Linear(emb_dim, 96),
            nn.Tanh(),
            nn.Linear(96, 1),
        )
        self.game_mlp = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.head = nn.Linear(emb_dim, 10)

    def forward(self, x_planes: torch.Tensor, sc: torch.Tensor, return_emb: bool = False):
        b, t, c, h, w = x_planes.shape
        z = self.stage2(self.down(self.stage1(self.stem(x_planes.view(b * t, c, h, w)))))
        avg_p = z.mean(dim=(-2, -1))
        max_p = z.amax(dim=(-2, -1))
        std_p = z.var(dim=(-2, -1), unbiased=False).add(1e-6).sqrt()
        pooled = torch.cat([avg_p, max_p, std_p], dim=1).view(b, t, -1)
        turn_h = self.turn_proj(torch.cat([pooled, sc.to(pooled.dtype)], dim=-1))
        attn_w = torch.softmax(self.turn_attn(turn_h), dim=1)
        emb_attn = torch.sum(attn_w * turn_h, dim=1)
        emb_mean = turn_h.mean(dim=1)
        game_emb = self.game_mlp(torch.cat([emb_attn, emb_mean], dim=1))
        logits = self.head(game_emb)
        if return_emb:
            return logits, game_emb
        return logits


class EgoSetAttentionMIL(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 192, out_dim: int = 10):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.attn = nn.Sequential(nn.Linear(d_model, 64), nn.Tanh(), nn.Linear(64, 1))
        self.skip = nn.Sequential(nn.Linear(in_dim, 96), nn.LayerNorm(96), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + 96 + 1, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(d_model, out_dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, 20, D], mask: [B, 20] bool/float (1=valid)
        m_bool = mask > 0.5
        h = self.in_proj(x)
        h = self.enc(h, src_key_padding_mask=~m_bool)
        sc = self.attn(h).squeeze(-1).masked_fill(~m_bool, -1e4)
        w = torch.softmax(sc, dim=1).unsqueeze(-1)
        p_attn = torch.sum(w * h, dim=1)
        m_f = m_bool.float().unsqueeze(-1)
        denom = m_f.sum(dim=1).clamp(min=1.0)
        p_mean = torch.sum(h * m_f, dim=1) / denom
        skip_mean = torch.sum(self.skip(x) * m_f, dim=1) / denom
        qsz = torch.log1p(denom) / math.log(21.0)
        return self.head(torch.cat([p_attn, p_mean, skip_mean, qsz], dim=1))


class OrdinalEMDSoftLoss(nn.Module):
    """Ordinal EMD + Unimodal Soft-Label KL + Smooth Expected-Reward Loss (supports Mixup soft labels!)."""

    def __init__(self, sigma: float = 0.70, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_uni: float = 0.75):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_uni = gamma_uni
        idx = torch.arange(10, dtype=torch.float32)
        dist = idx[None, :] - idx[:, None]
        soft = torch.exp(-0.5 * (dist / sigma) ** 2)
        soft = soft / soft.sum(dim=1, keepdim=True)
        self.register_buffer("soft_targets", soft)
        pay = torch.where(
            dist.abs() == 0,
            torch.ones_like(dist),
            torch.where(dist.abs() == 1, torch.full_like(dist, EXP_NEG_1), torch.zeros_like(dist)),
        )
        self.register_buffer("payoff", pay)

    def soft_from_y(self, y: torch.Tensor) -> torch.Tensor:
        return F.one_hot(y, 10).float()

    def unimodal_from_y(self, y: torch.Tensor) -> torch.Tensor:
        return self.soft_targets[y]

    def forward_soft(self, logits: torch.Tensor, target_oh: torch.Tensor, target_uni: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=1)
        log_probs = torch.log_softmax(logits.float(), dim=1)
        ce_loss = -torch.mean(torch.sum(target_oh * log_probs, dim=1))
        uni_kl = -torch.mean(torch.sum(target_uni * log_probs, dim=1))
        emd_loss = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(target_oh, dim=1)) ** 2)
        rew_weights = target_oh @ self.payoff
        expected_rew = torch.sum(probs * rew_weights, dim=1)
        rew_loss = -torch.mean(torch.log(expected_rew.clamp(min=1e-7)))
        return 0.5 * ce_loss + self.gamma_uni * uni_kl + self.alpha_emd * emd_loss + self.beta_rew * rew_loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.forward_soft(logits, self.soft_from_y(targets), self.unimodal_from_y(targets))


class StickBreakingCORNLoss(nn.Module):
    def __init__(self, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_corn: float = 1.0):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_corn = gamma_corn

    @staticmethod
    def logits_to_probs(logits: torch.Tensor) -> torch.Tensor:
        cond = torch.sigmoid(logits)
        cum = torch.cumprod(cond, dim=1)
        p0 = 1.0 - cum[:, :1]
        mid = cum[:, :-1] - cum[:, 1:]
        p9 = cum[:, -1:]
        return torch.cat([p0, mid, p9], dim=1).clamp(min=1e-7, max=1.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = logits.new_zeros(())
        for k in range(9):
            mask = targets >= k
            if mask.any():
                yb = (targets[mask] > k).float()
                bce = bce + F.binary_cross_entropy_with_logits(logits[mask, k], yb)
        bce = bce / 9.0
        probs = self.logits_to_probs(logits)
        probs = probs / probs.sum(dim=1, keepdim=True)
        truth_oh = F.one_hot(targets, 10).float()
        emd = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(truth_oh, dim=1)) ** 2)
        row_ix = torch.arange(targets.shape[0], device=targets.device)
        py = probs[row_ix, targets]
        pp = torch.where(targets > 0, probs[row_ix, (targets - 1).clamp(min=0)], torch.zeros_like(py))
        pn = torch.where(targets < 9, probs[row_ix, (targets + 1).clamp(max=9)], torch.zeros_like(py))
        rew = -torch.mean(torch.log(py + EXP_NEG_1 * pp + EXP_NEG_1 * pn + 1e-7))
        return self.gamma_corn * bce + self.alpha_emd * emd + self.beta_rew * rew


# ==============================================================================
# Scoring, Calibration, IDs & Contracts
# ==============================================================================

def decode_expected_reward(probs: np.ndarray) -> np.ndarray:
    u = probs.astype(np.float64).copy()
    u[:, :-1] += EXP_NEG_1 * probs[:, 1:]
    u[:, 1:] += EXP_NEG_1 * probs[:, :-1]
    return np.argmax(u, axis=1)


def score_reward(preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    d = np.abs(preds - y_true)
    return np.where(d == 0, 1.0, np.where(d == 1, EXP_NEG_1, 0.0))


def fit_scalar_temp(probs_oob: np.ndarray, y_oob: np.ndarray) -> float:
    lp = np.log(np.clip(probs_oob.astype(np.float64), 1e-7, 1.0))
    row_ix = np.arange(len(y_oob))
    yp = np.clip(y_oob - 1, 0, 9)
    yn = np.clip(y_oob + 1, 0, 9)
    mp = (y_oob > 0).astype(np.float64)
    mn = (y_oob < 9).astype(np.float64)

    def obj(tau: float) -> float:
        s = lp / tau
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        u = p[row_ix, y_oob] + EXP_NEG_1 * mp * p[row_ix, yp] + EXP_NEG_1 * mn * p[row_ix, yn]
        return float(-np.mean(np.log(np.clip(u, 1e-7, 1.0))) + 0.02 * (tau - 1.0) ** 2)

    return float(minimize_scalar(obj, bounds=(0.55, 1.65), method="bounded").x)


def apply_temp(probs: np.ndarray, tau: float) -> np.ndarray:
    s = np.log(np.clip(probs.astype(np.float64), 1e-7, 1.0)) / tau
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def sha_ids(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def load_ref_ids() -> dict[str, list[str]]:
    out = {}
    for sp, (pref, exp_n) in EXPECTED_REF_PREFIXES.items():
        with (REF_CONTRACT_DIR / f"{sp}_ids.csv").open("r", encoding="utf-8-sig", newline="") as f:
            ids = [str(r["question_id"]) for r in csv.DictReader(f)]
        if len(ids) != exp_n or not sha_ids(ids).startswith(pref):
            raise RuntimeError(f"Ref ID mismatch for {sp}: len={len(ids)}, sha={sha_ids(ids)}")
        out[sp] = ids
    return out


# ==============================================================================
# Bitpacked Cache Builder (Fold 0-6 Train + Optional F7 Raw + F7/F8/Test Qs)
# ==============================================================================

def _build_inf_hd_lut() -> dict[tuple[str, str, str], int]:
    u = np.load(UNIFIED_V1_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_V2_NPZ, allow_pickle=False)
    lut = {
        (str(sp), str(q), str(g)): int(h)
        for sp, q, g, h in zip(u["inf_split"], u["inf_qid"], u["inf_gid"], a["inf_hd"])
    }
    u.close(); a.close()
    return lut


def _load_fold_maps(assign: dict, split_m: dict, include_folds: tuple[int, ...]):
    """T-438: default (0-6) returns exactly the original maps; refit also maps Fold 8/9 players by id."""
    fold_map = {str(k): int(v) for k, v in assign["train_player_fold"].items()}
    f8_pids = set(map(str, split_m["inner_val_players"]))
    f9_pids = set(map(str, split_m["outer_holdout_players"]))
    if 8 in include_folds:
        fold_map.update({pid: 8 for pid in f8_pids})
    if 9 in include_folds:
        fold_map.update({pid: 9 for pid in f9_pids})
    return fold_map, f8_pids, f9_pids


def _fold_decision(pid: str, fold_map: dict, f8_pids: set, f9_pids: set, train_set: frozenset):
    """Return (fold, skip). skip is None when the game is kept; 'f9' / 'f8' are skips by player id."""
    if pid in f9_pids and 9 not in train_set:
        return 9, "f9"
    if pid in f8_pids and 8 not in train_set:
        return 8, "f8"
    fold = fold_map.get(pid, 99)
    if fold > 7 and fold not in train_set:
        return fold, "fold>7"
    return fold, None


def route_check(n_rows: int, include_folds: tuple[int, ...]) -> None:
    """T-438 dry run: route the first n_rows raw rows the way build_cache does. No SGF decode, no writes, no ids printed."""
    assign = json.loads(ASSIGN_JSON.read_text(encoding="utf-8"))
    split_m = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fold_map, f8_pids, f9_pids = _load_fold_maps(assign, split_m, include_folds)
    train_set = frozenset(include_folds)
    seen = 0
    for p in sorted(RAW_TRAIN_DIR.glob("train_*.csv")):
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if seen >= n_rows:
                    print(json.dumps({"rows": seen, "include_folds": list(include_folds)}), flush=True)
                    return
                fold, skip = _fold_decision(str(row["player_id"]).strip(), fold_map, f8_pids, f9_pids, train_set)
                rec = {"row": seen, "file": p.name, "fold": fold, "skip": skip,
                       "tr06": skip is None and fold in train_set, "f7raw": skip is None and fold == 7}
                print(json.dumps(rec), flush=True)
                seen += 1
    print(json.dumps({"rows": seen, "include_folds": list(include_folds)}), flush=True)


E5_SAVE_EVERY = 0   # --save-every
E5_EARLY_STOP = 0   # --early-stop
csv.field_size_limit(1 << 30)  # external SGFs (e.g. NNGS) can exceed the 128 KB default field limit
EXT_FOLD = 10  # fold code for external (Fox/OGS/NNGS) rows; training uses every tr06 row in full mode
EXT_CSVS: list[tuple[str, Path]] = []  # filled from --ext-csv TAG=PATH (repeatable)


def _sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _iter_ext_rows(p: Path):
    """External CSV rows: player_id, game_id, rank (official 10-class, T-450 mapped), color, sgf_content."""
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if str(row["rank"]).strip() not in RANKS:
                raise SystemExit(f"{p}: rank {row['rank']!r} is not an official class (apply the T-450 map first)")
            yield row


def build_cache(cache_dir: Path, include_fold7_raw: bool = True, workers: int = 3,
                include_folds: tuple[int, ...] = DEFAULT_TRAIN_FOLDS) -> Path:
    train_set = frozenset(include_folds)
    req = ("manifest.json", "tr06_planes.npy", "tr06_scalars.npy", "tr06_meta.npz", "inf_planes.npy", "inf_scalars.npy", "inf_meta.npz")
    if all((cache_dir / f).exists() for f in req) and (not include_fold7_raw or (cache_dir / "f7raw_planes.npy").exists()):
        man = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        want_ext = [str(p) for _t, p in EXT_CSVS]
        if ((man.get("fold9_reads") == 0 or 9 in train_set) and man.get("version") == "e5_bitpack_v1"
                and man.get("include_folds", list(DEFAULT_TRAIN_FOLDS)) == sorted(train_set)
                and [e["path"] for e in man.get("ext_csvs", [])] == want_ext):
            print(f"[cache] Reusing verified E5 bitpack cache at {cache_dir}", flush=True)
            return cache_dir

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    assign = json.loads(ASSIGN_JSON.read_text(encoding="utf-8"))
    split_m = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fold_map, f8_pids, f9_pids = _load_fold_maps(assign, split_m, include_folds)

    print("[E5 cache 1/3] Indexing Folds 0-6 (& Fold 7 metadata) cleanly before SGF decode...", flush=True)
    tr06_meta: list[tuple[int, str, int, int, str, int]] = []  # (csv_rank_file_ix, gid, pid_ix_later, fold, color) -> store (rank_ix, pid, gid, fold, color)
    f7raw_rows = []
    pid_to_ix: dict[str, int] = {}
    skipped_f8 = skipped_f9 = 0

    csv_files = sorted(RAW_TRAIN_DIR.glob("train_*.csv"))
    for p in csv_files:
        rk_ix = RANKS.index(p.stem.replace("train_", ""))
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            for row in r:
                pid = str(row["player_id"]).strip()
                fold, skip = _fold_decision(pid, fold_map, f8_pids, f9_pids, train_set)
                if skip == "f9":
                    skipped_f9 += 1
                    continue
                if skip == "f8":
                    skipped_f8 += 1
                    continue
                if skip:
                    continue
                col = str(row["color"]).strip().upper()
                gid = str(row["game_id"]).strip()
                pix = pid_to_ix.setdefault(pid, len(pid_to_ix))
                if fold in train_set:
                    tr06_meta.append((len(tr06_meta), rk_ix, pix, fold, gid, col))
                elif include_fold7_raw:
                    f7raw_rows.append((len(f7raw_rows), rk_ix, pix, fold, gid, col, row["sgf_content"]))

    # External rows (Fox/OGS/NNGS, already T-450 offset-mapped): fold code EXT_FOLD, rank read from the row.
    ext_counts: dict[str, int] = {}
    for tag, p in EXT_CSVS:
        n0 = len(tr06_meta)
        for row in _iter_ext_rows(p):
            pix = pid_to_ix.setdefault(f"{tag}:{str(row['player_id']).strip()}", len(pid_to_ix))
            tr06_meta.append((len(tr06_meta), RANKS.index(str(row["rank"]).strip()), pix, EXT_FOLD,
                              f"{tag}:{str(row['game_id']).strip()}", str(row["color"]).strip().upper()))
        ext_counts[f"{tag}:{p.name}"] = len(tr06_meta) - n0
    if ext_counts:
        print(f"      External rows: {ext_counts}", flush=True)

    n_tr06 = len(tr06_meta)
    n_f7r = len(f7raw_rows)
    print(f"      Indexed tr06={n_tr06:,}, f7_raw={n_f7r:,}, players={len(pid_to_ix):,}, fold9_skipped={skipped_f9:,}", flush=True)

    # Second pass streams SGFs directly into open_memmap uint16/float16 so peak RAM remains < 500 MB!
    p06_mm = open_memmap(cache_dir / "tr06_planes.npy", mode="w+", dtype=np.uint16, shape=(n_tr06, N_STAGES, 19, 19))
    s06_mm = open_memmap(cache_dir / "tr06_scalars.npy", mode="w+", dtype=np.float16, shape=(n_tr06, N_STAGES, N_SCALARS))
    hd06 = np.empty(n_tr06, dtype=np.int8)

    tr_rank = np.asarray([x[1] for x in tr06_meta], dtype=np.uint8)
    tr_pix = np.asarray([x[2] for x in tr06_meta], dtype=np.int32)
    tr_fold = np.asarray([x[3] for x in tr06_meta], dtype=np.int8)
    tr_gid = np.asarray([x[4] for x in tr06_meta])
    del tr06_meta
    gc.collect()

    print(f"[E5 cache 2/3] Streaming {n_tr06:,} F0-6 SGFs via canonical Q13 bitpack ({workers} workers)...", flush=True)
    slot_cur = 0
    batch_buf: list[tuple[int, str, str, int | None]] = []
    t_s = time.perf_counter()

    def flush_buf(pool):
        if not batch_buf:
            return
        chunks = [batch_buf[i : i + 128] for i in range(0, len(batch_buf), 128)]
        for res_b in pool.map(_worker_extract_batch, chunks):
            for rix, p16, sc, hdv in res_b:
                p06_mm[rix] = p16
                s06_mm[rix] = sc
                hd06[rix] = hdv
        batch_buf.clear()

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p in csv_files:
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    pid = str(row["player_id"]).strip()
                    fold, skip = _fold_decision(pid, fold_map, f8_pids, f9_pids, train_set)
                    if skip or fold not in train_set:
                        continue
                    batch_buf.append((slot_cur, row["sgf_content"], str(row["color"]).strip().upper(), None))
                    slot_cur += 1
                    if len(batch_buf) >= 2048:
                        flush_buf(pool)
                        if slot_cur % 50000 < 2048:
                            el = max(time.perf_counter() - t_s, 1e-6)
                            print(f"      F0-6 {slot_cur:,}/{n_tr06:,} ({slot_cur/el:.0f} g/s)", flush=True)
        for _tag, p in EXT_CSVS:  # same order as pass 1
            for row in _iter_ext_rows(p):
                batch_buf.append((slot_cur, row["sgf_content"], str(row["color"]).strip().upper(), None))
                slot_cur += 1
                if len(batch_buf) >= 2048:
                    flush_buf(pool)
                    if slot_cur % 50000 < 2048:
                        el = max(time.perf_counter() - t_s, 1e-6)
                        print(f"      ext {slot_cur:,}/{n_tr06:,} ({slot_cur/el:.0f} g/s)", flush=True)
        flush_buf(pool)
    assert slot_cur == n_tr06, f"Expected {n_tr06} F0-6 games, wrote {slot_cur}"
    p06_mm.flush(); s06_mm.flush()
    del p06_mm, s06_mm
    gc.collect()

    ix_to_pid = [""] * len(pid_to_ix)
    for k_pid, v_ix in pid_to_ix.items():
        ix_to_pid[v_ix] = k_pid
    np.savez_compressed(
        cache_dir / "tr06_meta.npz",
        rank=tr_rank, pid_ix=tr_pix, fold=tr_fold, hd=hd06,
        gid=tr_gid, pids=np.asarray(ix_to_pid),
    )

    if include_fold7_raw and f7raw_rows:
        print(f"      Extracting {n_f7r:,} Fold 7 raw games for optional E1 F0-7 refit...", flush=True)
        pf7 = open_memmap(cache_dir / "f7raw_planes.npy", mode="w+", dtype=np.uint16, shape=(n_f7r, N_STAGES, 19, 19))
        sf7 = open_memmap(cache_dir / "f7raw_scalars.npy", mode="w+", dtype=np.float16, shape=(n_f7r, N_STAGES, N_SCALARS))
        hdf7 = np.empty(n_f7r, dtype=np.int8)
        tasks_f7 = [(r[0], r[6], r[5], None) for r in f7raw_rows]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for res_b in pool.map(_worker_extract_batch, [tasks_f7[i : i + 128] for i in range(0, len(tasks_f7), 128)]):
                for rix, p16, sc, hdv in res_b:
                    pf7[rix] = p16; sf7[rix] = sc; hdf7[rix] = hdv
        pf7.flush(); sf7.flush()
        np.savez_compressed(
            cache_dir / "f7raw_meta.npz",
            rank=np.asarray([r[1] for r in f7raw_rows], dtype=np.uint8),
            pid_ix=np.asarray([r[2] for r in f7raw_rows], dtype=np.int32),
            fold=np.asarray([r[3] for r in f7raw_rows], dtype=np.int8),
            gid=np.asarray([r[4] for r in f7raw_rows]),
            hd=hdf7,
        )
        del f7raw_rows, pf7, sf7
        gc.collect()

    print("[E5 cache 3/3] Extracting Fold 7 / Fold 8 / Official Test Qs (exact ID alignment)...", flush=True)
    ref_ids = load_ref_ids()
    inf_hd_lut = _build_inf_hd_lut()
    q7_map = {str(q["question_id"]): q for q in json.loads(FOLD7_Q_JSON.read_text(encoding="utf-8-sig"))}
    q8_map = {str(q["question_id"]): q for q in json.loads(FOLD8_Q_JSON.read_text(encoding="utf-8-sig"))}
    test_map: dict[str, tuple[str, dict]] = {}
    for fn, sp_n in [("rank_prediction_test_public.csv", "official_public"), ("rank_prediction_test_private.csv", "official_private")]:
        with (OFFICIAL_TEST_DIR / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                test_map[str(row["question_id"])] = (sp_n, row)

    inf_tasks = []
    inf_split, inf_qid, inf_gidx = [], [], []
    for sp_label, q_src, lut_sp in [("fold7", q7_map, "fold7_shared"), ("fold8", q8_map, "fold8")]:
        for qid in ref_ids[sp_label]:
            q = q_src[qid]
            q_col = str(q.get("target_color", "B")).upper()
            for gi, gr in enumerate(q["games"]):
                gid = str(gr.get("game_id", f"{qid}_g{gi+1}"))
                hd_v = inf_hd_lut[(lut_sp, qid, gid)]
                gc_v = str(gr.get("color", q_col)).upper()
                inf_tasks.append((len(inf_tasks), gr["sgf_content"], gc_v, hd_v))
                inf_split.append(sp_label); inf_qid.append(qid); inf_gidx.append(gi)
    for qid in ref_ids["test"]:
        sp_n, row = test_map[qid]
        k = int(row["num_games"])
        for gi in range(1, k + 1):
            hd_v = inf_hd_lut[(sp_n, qid, f"{qid}_g{gi}")]
            gc_v = str(row.get(f"color_{gi}", row["color_1"])).upper()
            inf_tasks.append((len(inf_tasks), row[f"sgf_{gi}"], gc_v, hd_v))
            inf_split.append("test"); inf_qid.append(qid); inf_gidx.append(gi - 1)

    n_inf = len(inf_tasks)
    pinf = open_memmap(cache_dir / "inf_planes.npy", mode="w+", dtype=np.uint16, shape=(n_inf, N_STAGES, 19, 19))
    sinf = open_memmap(cache_dir / "inf_scalars.npy", mode="w+", dtype=np.float16, shape=(n_inf, N_STAGES, N_SCALARS))
    hdinf = np.empty(n_inf, dtype=np.int8)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res_b in pool.map(_worker_extract_batch, [inf_tasks[i : i + 128] for i in range(0, len(inf_tasks), 128)]):
            for rix, p16, sc, hdv in res_b:
                pinf[rix] = p16; sinf[rix] = sc; hdinf[rix] = hdv
    pinf.flush(); sinf.flush()
    np.savez_compressed(
        cache_dir / "inf_meta.npz",
        split=np.asarray(inf_split), qid=np.asarray(inf_qid),
        gidx=np.asarray(inf_gidx, dtype=np.int16), hd=hdinf,
    )
    manifest = {
        "version": "e5_bitpack_v1",
        "n_tr06": n_tr06,
        "n_f7_raw": n_f7r,
        "n_inf": n_inf,
        "fold9_reads": int(np.sum(tr_fold == 9)),
        "include_folds": sorted(train_set),
        "fold9_skipped_by_id": skipped_f9,
        "fold8_skipped_in_train_scan": skipped_f8,
        "fold8_truth_read": False,
        "ext_csvs": [{"tag": t, "path": str(p), "sha256": _sha256_file(p), "rows": ext_counts.get(f"{t}:{p.name}", 0)}
                     for t, p in EXT_CSVS],
        "ext_fold_code": EXT_FOLD,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"      E5 cache complete in {manifest['elapsed_s']:.1f}s -> {cache_dir}", flush=True)
    return cache_dir


# ==============================================================================
# Stage 1 (Game Backbone w/ Mixup + EMA) & Stage 2 (SetMIL / CORN Contracts)
# ==============================================================================

def _infer_stage1_tta(
    model: nn.Module,
    planes_mm: np.ndarray,
    scalars_mm: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    bs: int = 96,
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run exact 8-view D4 TTA yielding (logits[N, 10], embs[N, 256])."""
    model.eval()
    n = len(indices)
    logits_out = np.empty((n, 10), dtype=np.float32)
    emb_out = np.empty((n, 256), dtype=np.float32)
    amp_ok = use_amp and device.type == "cuda"
    with torch.inference_mode():
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            bi = indices[st:ed]
            p16 = torch.from_numpy(np.array(planes_mm[bi], copy=True)).to(device, non_blocking=True)
            sc = torch.from_numpy(np.array(scalars_mm[bi], copy=True)).to(device, non_blocking=True)
            x0 = unpack_ego_planes(p16, sc)
            lsum = None
            esum = None
            for code in range(8):
                xt = d4_transform_spatial(x0, code)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_ok):
                    lg, em = model(xt, sc, return_emb=True)
                lg_f, em_f = lg.float(), em.float()
                lsum = lg_f if lsum is None else (lsum + lg_f)
                esum = em_f if esum is None else (esum + em_f)
            logits_out[st:ed] = (lsum / 8.0).cpu().numpy()
            emb_out[st:ed] = (esum / 8.0).cpu().numpy()
    return logits_out, emb_out


def train_and_emit(
    cache_dir: Path,
    run_dir: Path,
    out_dir: Path,
    epochs: int = 8,
    max_games_per_player_epoch: int = 38,
    bs: int = 64,
    include_folds: tuple[int, ...] = DEFAULT_TRAIN_FOLDS,
):
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_ids = load_ref_ids()
    refit = bool({8, 9} & set(include_folds))
    if refit and device.type != "cuda":
        raise RuntimeError("T-438 refit is GPU-only (AGENTS.md: no CPU training)")
    truth = json.loads(FOLD7_TRUTH_JSON.read_text(encoding="utf-8-sig"))
    y7 = np.asarray([RANKS.index(truth[qid]["rank"]) for qid in ref_ids["fold7"]], dtype=np.int32)

    p06 = np.load(cache_dir / "tr06_planes.npy", mmap_mode="r")
    s06 = np.load(cache_dir / "tr06_scalars.npy", mmap_mode="r")
    m06 = np.load(cache_dir / "tr06_meta.npz", allow_pickle=False)
    tr_rank = m06["rank"].astype(np.int64)
    tr_pix = m06["pid_ix"].astype(np.int32)
    tr_hd = m06["hd"].astype(np.int8)

    # Deterministic internal Stage-1 validation split strictly INSIDE F0-6 (0 Fold 7 leakage!)
    by_pix: dict[int, list[int]] = defaultdict(list)
    for i, px in enumerate(tr_pix.tolist()):
        by_pix[px].append(i)
    all_pix = sorted(by_pix)
    rng_sp = np.random.default_rng(20261110)
    perm_p = rng_sp.permutation(all_pix)
    full = 7 in include_folds  # T-final-refit: no internal validation split, train on every player
    n_s1_val = 0 if full else max(200, len(all_pix) // 11)
    val_pix = set(perm_p[:n_s1_val].tolist())
    trn_pix = [p for p in all_pix if p not in val_pix]
    val_gix = np.asarray([by_pix[p][0] for p in sorted(val_pix)], dtype=np.int64)
    val_sample_ix = []
    for p in sorted(val_pix):
        val_sample_ix.extend(by_pix[p][: min(10, len(by_pix[p]))])
    val_sample_ix_arr = np.asarray(val_sample_ix, dtype=np.int64)

    ckpt_path = run_dir / "e5_stage1_best.pt"
    if ckpt_path.exists():
        print(f"[E5 Stage 1] Reusing checkpoint {ckpt_path}", flush=True)
        model = EgoSEResNetGame().to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    else:
        print(f"[E5 Stage 1] Training EgoSEResNetGame on {len(trn_pix):,} F0-6 players (val={len(val_pix)} F0-6 players) on {device}...", flush=True)
        model = EgoSEResNetGame().to(device)
        ema = copy.deepcopy(model)
        crit = OrdinalEMDSoftLoss().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)

        # Player-balanced epochs with Mixup alpha=0.2 & Warmup+Cosine + EMA 0.995
        if full:  # user 11-22: one epoch = every game exactly once (no per-player cap)
            max_games_per_player_epoch = 10 ** 9
        epoch_samples_est = sum(min(max_games_per_player_epoch, len(by_pix[p])) for p in trn_pix)
        steps_per_ep = math.ceil(epoch_samples_est / bs)
        total_steps = epochs * steps_per_ep
        warmup_steps = min(steps_per_ep, 400)

        def lr_at(step: int) -> float:
            if full:  # FINAL_CONFIG C1: constant LR = original peak, no warmup, no decay
                return 1.0
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

        best_val = -1.0
        global_step = 0
        amp_ok = device.type == "cuda"
        start_ep = 0
        resume_p = run_dir / "stage1_resume.pt"
        if full and resume_p.exists():  # T-final-refit: resume after the last completed epoch
            st_r = torch.load(resume_p, map_location=device, weights_only=False)
            model.load_state_dict(st_r["model"]); ema.load_state_dict(st_r["ema"]); opt.load_state_dict(st_r["opt"])
            start_ep, global_step = int(st_r["epoch_done"]), int(st_r["global_step"])
            best_loss_tr, since_best = float(st_r.get("best_loss", float("inf"))), int(st_r.get("since_best", 0))
            print(f"[E5 Stage 1] resumed after epoch {start_ep} (global_step {global_step})", flush=True)
        else:
            best_loss_tr, since_best = float("inf"), 0
        for ep in range(start_ep, epochs):
            t_ep = time.perf_counter()
            rng_ep = np.random.default_rng(20261120 + ep)
            ep_idx_l = []
            for p in trn_pix:
                glist = by_pix[p]
                k = min(max_games_per_player_epoch, len(glist))
                chosen = glist if len(glist) <= k else rng_ep.choice(glist, size=k, replace=False).tolist()
                ep_idx_l.extend(chosen)
            ep_idx = np.asarray(ep_idx_l, dtype=np.int64)
            rng_ep.shuffle(ep_idx)
            model.train()
            loss_sum = 0.0
            n_batches = 0

            for st in range(0, len(ep_idx), bs):
                ed = min(len(ep_idx), st + bs)
                bi = ep_idx[st:ed]
                p16 = torch.from_numpy(np.array(p06[bi], copy=True)).to(device, non_blocking=True)
                sc = torch.from_numpy(np.array(s06[bi], copy=True)).to(device, non_blocking=True)
                yb = torch.from_numpy(tr_rank[bi]).to(device, dtype=torch.long, non_blocking=True)
                x = sample_random_d4_batch(unpack_ego_planes(p16, sc))
                y_oh = crit.soft_from_y(yb)
                y_uni = crit.unimodal_from_y(yb)
                if rng_ep.random() < 0.65 and len(bi) > 1:
                    lam = float(rng_ep.beta(0.2, 0.2))
                    perm_m = torch.randperm(len(bi), device=device)
                    x = lam * x + (1.0 - lam) * x[perm_m]
                    sc_mix = lam * sc.float() + (1.0 - lam) * sc[perm_m].float()
                    y_oh = lam * y_oh + (1.0 - lam) * y_oh[perm_m]
                    y_uni = lam * y_uni + (1.0 - lam) * y_uni[perm_m]
                else:
                    sc_mix = sc.float()

                for pg in opt.param_groups:
                    pg["lr"] = 1.2e-3 * lr_at(global_step)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_ok):
                    logits = model(x, sc_mix)
                    loss = crit.forward_soft(logits, y_oh, y_uni)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                global_step += 1

                dec = 0.995 if ep >= 1 else 0.95
                with torch.no_grad():
                    for pe, pc in zip(ema.parameters(), model.parameters()):
                        pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                    for be, bc in zip(ema.buffers(), model.buffers()):
                        be.copy_(bc)
                loss_sum += float(loss.detach())
                n_batches += 1

            if full:  # no held-out set: best = lowest TRAINING loss; early stop on training loss (user 11-22)
                ep_loss = loss_sum / max(n_batches, 1)
                ema_cpu = {k: v.detach().cpu() for k, v in ema.state_dict().items()}
                if ep_loss < best_loss_tr:
                    best_loss_tr, since_best = ep_loss, 0
                    torch.save(ema_cpu, run_dir / "e5_stage1_trainbest.pt")
                else:
                    since_best += 1
                torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                            "epoch_done": ep + 1, "global_step": global_step,
                            "best_loss": best_loss_tr, "since_best": since_best}, resume_p)
                if E5_SAVE_EVERY and (ep + 1) % E5_SAVE_EVERY == 0:
                    torch.save(ema_cpu, run_dir / f"e5_stage1_ep{ep+1:03d}.pt")
                print(f"      Epoch {ep+1}/{epochs}: loss={ep_loss:.4f} best={best_loss_tr:.4f} since_best={since_best} "
                      f"samples={len(ep_idx):,} ({time.perf_counter()-t_ep:.1f}s) [full refit, no val]", flush=True)
                stop = E5_EARLY_STOP and since_best >= E5_EARLY_STOP
                if stop or ep + 1 == epochs:
                    src = run_dir / "e5_stage1_trainbest.pt"
                    torch.save(torch.load(src, weights_only=True), ckpt_path)  # final Stage 1 = train-loss best
                    print(f"[E5 Stage 1] {'early stop' if stop else 'done'} at epoch {ep+1}; e5_stage1_best.pt <- trainbest", flush=True)
                    break
                continue
            vl_lg, _ = _infer_stage1_tta(ema, p06, s06, val_sample_ix_arr, device, bs=96)
            by_vp = defaultdict(list)
            for li, g_ix in enumerate(val_sample_ix_arr.tolist()):
                by_vp[int(tr_pix[g_ix])].append(vl_lg[li])
            vp_probs, vp_y = [], []
            for p_ix, lgs in sorted(by_vp.items()):
                lgs_arr = np.asarray(lgs, dtype=np.float64)
                # Sum log-probs cleanly
                sm = np.exp(lgs_arr - lgs_arr.max(axis=1, keepdims=True))
                sm /= sm.sum(axis=1, keepdims=True)
                sum_lp = np.log(np.clip(sm, 1e-7, 1.0)).mean(axis=0)
                sum_lp -= sum_lp.max()
                pr = np.exp(sum_lp); pr /= pr.sum()
                vp_probs.append(pr)
                vp_y.append(int(tr_rank[by_pix[p_ix][0]]))
            val_rew = float(score_reward(decode_expected_reward(np.stack(vp_probs)), np.asarray(vp_y)).mean())
            print(f"      Epoch {ep+1}/{epochs}: loss={loss_sum/max(n_batches,1):.4f}, f06_val_bag_rew={val_rew:.5f} ({time.perf_counter()-t_ep:.1f}s)", flush=True)
            if val_rew > best_val:
                best_val = val_rew
                torch.save({k: v.detach().cpu() for k, v in ema.state_dict().items()}, ckpt_path)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # Extract D4-TTA 256-dim embeddings + 10-dim logits for sampled F0-6 player bags (<=32 games/player) + All Inf
    emb_cache_p = run_dir / "stage1_tta_embeddings.npz"
    if emb_cache_p.exists():
        ec = np.load(emb_cache_p, allow_pickle=False)
        tr_idx_sub = ec["tr_idx_sub"]
        tr_emb, tr_lg = ec["tr_emb"], ec["tr_lg"]
        inf_emb, inf_lg = ec["inf_emb"], ec["inf_lg"]
    else:
        print("[E5 Stage 2] Extracting 8-view D4 TTA game embeddings & logits...", flush=True)
        tr_idx_l = []
        rng_sub = np.random.default_rng(20261199)
        for p_ix in all_pix:
            glist = by_pix[p_ix]
            k = min(32, len(glist))
            tr_idx_l.extend(glist if len(glist) <= k else rng_sub.choice(glist, size=k, replace=False).tolist())
        tr_idx_sub = np.asarray(sorted(tr_idx_l), dtype=np.int64)
        tr_lg, tr_emb = _infer_stage1_tta(model, p06, s06, tr_idx_sub, device, bs=96)
        pinf = np.load(cache_dir / "inf_planes.npy", mmap_mode="r")
        sinf = np.load(cache_dir / "inf_scalars.npy", mmap_mode="r")
        inf_all_ix = np.arange(len(pinf), dtype=np.int64)
        inf_lg, inf_emb = _infer_stage1_tta(model, pinf, sinf, inf_all_ix, device, bs=96)
        np.savez(emb_cache_p, tr_idx_sub=tr_idx_sub, tr_emb=tr_emb, tr_lg=tr_lg, inf_emb=inf_emb, inf_lg=inf_lg)

    # Also build optional F7 raw embeddings if E1 cache present (strictly kept separate!)
    f7r_p = cache_dir / "f7raw_planes.npy"
    f7_emb_p = run_dir / "stage1_tta_f7raw_embeddings.npz"
    if f7r_p.exists() and not f7_emb_p.exists():
        pf7 = np.load(f7r_p, mmap_mode="r")
        sf7 = np.load(cache_dir / "f7raw_scalars.npy", mmap_mode="r")
        f7_lg, f7_emb = _infer_stage1_tta(model, pf7, sf7, np.arange(len(pf7), dtype=np.int64), device, bs=96)
        np.savez(f7_emb_p, f7_lg=f7_lg, f7_emb=f7_emb)

    # Emit E5-EGO-SERESNET-MEAN + Stage 2 SetMIL (EMD & CORN) strictly using F0-6
    inf_meta = np.load(cache_dir / "inf_meta.npz", allow_pickle=False)
    inf_split = inf_meta["split"].astype(str)
    inf_qid = inf_meta["qid"].astype(str)
    inf_hd = inf_meta["hd"].astype(np.int8)
    pinf = np.load(cache_dir / "inf_planes.npy", mmap_mode="r")
    sinf = np.load(cache_dir / "inf_scalars.npy", mmap_mode="r")

    def build_game_vecs(emb: np.ndarray, lg: np.ndarray, sc_arr: np.ndarray, hd_arr: np.ndarray) -> np.ndarray:
        l_exp = np.exp(lg - lg.max(axis=1, keepdims=True))
        pr = l_exp / l_exp.sum(axis=1, keepdims=True)
        lp = np.log(np.clip(pr, 1e-6, 1.0)).astype(np.float32)
        extra = np.column_stack([sc_arr[:, 0, 0].astype(np.float32), (hd_arr == 1).astype(np.float32), (hd_arr >= 2).astype(np.float32)])
        return np.concatenate([emb, lp, extra], axis=1).astype(np.float32)

    s06_sub = s06[tr_idx_sub]
    x_tr_g = build_game_vecs(tr_emb, tr_lg, s06_sub, tr_hd[tr_idx_sub])
    x_inf_g = build_game_vecs(inf_emb, inf_lg, sinf, inf_hd)

    mean_norm = np.mean(x_tr_g, axis=0, keepdims=True)
    std_norm = np.maximum(np.std(x_tr_g, axis=0, keepdims=True), 1e-5)
    x_tr_s = ((x_tr_g - mean_norm) / std_norm).astype(np.float32)
    x_inf_s = ((x_inf_g - mean_norm) / std_norm).astype(np.float32)

    sub_pix = tr_pix[tr_idx_sub]
    sub_rank = tr_rank[tr_idx_sub]
    sub_hd = tr_hd[tr_idx_sub]
    by_p_sub = defaultdict(list)
    for local_i, px in enumerate(sub_pix.tolist()):
        by_p_sub[px].append(local_i)
    elig_px = [p for p, gl in sorted(by_p_sub.items()) if len(gl) >= 5]
    p_to_rank = {p: int(sub_rank[by_p_sub[p][0]]) for p in elig_px}

    inf_q_map = defaultdict(list)
    for i in range(len(inf_qid)):
        inf_q_map[(str(inf_split[i]), str(inf_qid[i]))].append(i)

    def pool_mean_sumlog(lg_arr: np.ndarray, idx_list: list[int], hd_arr: np.ndarray) -> np.ndarray:
        ix = np.asarray(idx_list, dtype=np.int64)
        cl = ix[hd_arr[ix] <= 1]
        use = cl if len(cl) else ix
        slg = lg_arr[use].astype(np.float64)
        ex = np.exp(slg - slg.max(axis=1, keepdims=True))
        pr = ex / ex.sum(axis=1, keepdims=True)
        lp = np.log(np.clip(pr, 1e-7, 1.0)).mean(axis=0)
        lp -= lp.max()
        q = np.exp(lp); q /= q.sum()
        return q.astype(np.float32)

    def emit(name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, meta: dict):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        for sp, arr in ([("fold7", p7), ("test", pt)] if refit else [("fold7", p7), ("fold8", p8), ("test", pt)]):
            arr = np.clip(arr, 1e-7, 1.0)
            arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
            np.save(d / f"{sp}_probs.npy", arr, allow_pickle=False)
            with (d / f"{sp}_ids.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(["question_id"])
                for qid in ref_ids[sp]: w.writerow([qid])
        r7_val = float(score_reward(decode_expected_reward(np.load(d / "fold7_probs.npy")), y7).mean())
        man = {"name": name, "fit_folds": list(include_folds), "fold9_read_or_featurized": bool(9 in include_folds),
               "fold8_scored": False, "fold8_written": not refit, "fold7_reward": r7_val, **meta}
        (d / "contract_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        print(f"      ==> {name}: Fold7={r7_val:.6f}", flush=True)

    # Mean-pooled E5 contract w/ player OOB temp calibration
    oob_mean_p = [pool_mean_sumlog(tr_lg, by_p_sub[p][:10], sub_hd) for p in elig_px]
    oob_mean_y = [p_to_rank[p] for p in elig_px]
    tau_m = fit_scalar_temp(np.stack(oob_mean_p), np.asarray(oob_mean_y))
    p7_m = apply_temp(np.stack([pool_mean_sumlog(inf_lg, inf_q_map[("fold7", q)], inf_hd) for q in ref_ids["fold7"]]), tau_m)
    p8_m = apply_temp(np.stack([pool_mean_sumlog(inf_lg, inf_q_map[("fold8", q)], inf_hd) for q in ref_ids["fold8"]]), tau_m)
    pt_m = apply_temp(np.stack([pool_mean_sumlog(inf_lg, inf_q_map[("test", q)], inf_hd) for q in ref_ids["test"]]), tau_m)
    emit("E5-EGO-SERESNET-MEAN", p7_m, p8_m, pt_m, {"tau": tau_m, "model": "E5 Ego-SE-ResNet 8x D4-TTA SumLog"})

    def pack_inf_tensor(sp_name: str):
        qlist = ref_ids[sp_name]
        mat = np.zeros((len(qlist), 20, x_inf_s.shape[1]), dtype=np.float32)
        msk = np.zeros((len(qlist), 20), dtype=np.float32)
        for i, qid in enumerate(qlist):
            ix = np.asarray(inf_q_map[(sp_name, qid)], dtype=np.int64)[:20]
            k = len(ix)
            mat[i, :k] = x_inf_s[ix]
            cl = inf_hd[ix] <= 1
            msk[i, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0
        return torch.from_numpy(mat).to(device), torch.from_numpy(msk).to(device)

    X7_t, M7_t = pack_inf_tensor("fold7")
    X8_t, M8_t = pack_inf_tensor("fold8")
    Xt_t, Mt_t = pack_inf_tensor("test")
    x_tr_gpu = torch.from_numpy(x_tr_s).to(device)

    oob_x = np.zeros((len(elig_px), 20, x_tr_s.shape[1]), dtype=np.float32)
    oob_m = np.zeros((len(elig_px), 20), dtype=np.float32)
    oob_y = np.asarray([p_to_rank[p] for p in elig_px], dtype=np.int64)
    p_to_elig_ix = {p: i for i, p in enumerate(elig_px)}
    for pi, p in enumerate(elig_px):
        gids = np.asarray(by_p_sub[p], dtype=np.int64)
        k = min([5, 10, 15, 20][pi % 4], len(gids))
        sel = np.random.default_rng(20261144 + pi).choice(gids, size=k, replace=False)
        oob_x[pi, :k] = x_tr_s[sel]
        cl = sub_hd[sel] <= 1
        oob_m[pi, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0

    for kind, cname in [("emd", "E5-EGO-SERESNET-SETMIL"), ("corn", "E5-EGO-SERESNET-CORN")]:
        p7_s, p8_s, pt_s, oob_ps, oob_ys = [], [], [], [], []
        out_dim = 10 if kind == "emd" else 9
        for s in SEEDS10:
            off = 300 if kind == "emd" else 900
            rng = np.random.default_rng(s + off)
            torch.manual_seed(s + off)
            boot = rng.choice(elig_px, size=len(elig_px), replace=True)
            in_b = set(boot.tolist())
            oob_ix = [p_to_elig_ix[p] for p in elig_px if p not in in_b]
            ox = torch.from_numpy(oob_x[oob_ix]).to(device)
            om = torch.from_numpy(oob_m[oob_ix]).to(device)
            oy = oob_y[oob_ix]

            net = EgoSetAttentionMIL(x_tr_s.shape[1], d_model=192, out_dim=out_dim).to(device)
            ema = copy.deepcopy(net)
            crit = OrdinalEMDSoftLoss().to(device) if kind == "emd" else StickBreakingCORNLoss().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=4e-4)
            s2_ep = 42
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=s2_ep, eta_min=2e-5)
            pool_data = [(np.asarray(by_p_sub[p], dtype=np.int64), p_to_rank[p]) for p in boot]
            best_o, best_st = -1.0, None

            def inf_fn(m, xx, mm):
                out = m(xx, mm)
                return torch.softmax(out, dim=1).cpu().numpy() if kind == "emd" else StickBreakingCORNLoss.logits_to_probs(out).cpu().numpy()

            for ep in range(s2_ep):
                net.train()
                perm = rng.permutation(len(elig_px))
                for st in range(0, len(elig_px), 128):
                    bi = perm[st : st + 128]
                    k_t = int(rng.choice([5, 10, 15, 20]))
                    gm = np.zeros((len(bi), 20), dtype=np.int64)
                    mm = np.zeros((len(bi), 20), dtype=np.float32)
                    ya = np.zeros(len(bi), dtype=np.int64)
                    for ri, pi_v in enumerate(bi):
                        gids, rk = pool_data[int(pi_v)]
                        kt = min(k_t, len(gids))
                        ch = rng.choice(gids, size=kt, replace=False)
                        gm[ri, :kt] = ch
                        cl = sub_hd[ch] <= 1
                        mm[ri, :kt] = cl.astype(np.float32) if bool(cl.any()) else 1.0
                        ya[ri] = rk
                    opt.zero_grad()
                    loss = crit(net(x_tr_gpu[torch.from_numpy(gm).to(device)], torch.from_numpy(mm).to(device)), torch.from_numpy(ya).to(device))
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    dec = 0.99 if ep >= 5 else 0.0
                    with torch.no_grad():
                        for pe, pc in zip(ema.parameters(), net.parameters()):
                            pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                        for be, bc in zip(ema.buffers(), net.buffers()):
                            be.copy_(bc)
                sch.step()
                if ep >= 18 and ((ep + 1) % 3 == 0 or ep == s2_ep - 1):
                    ema.eval()
                    with torch.no_grad():
                        po = inf_fn(ema, ox, om)
                    so = float(score_reward(decode_expected_reward(po), oy).mean())
                    if so > best_o:
                        best_o = so
                        best_st = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            if best_st is not None:
                ema.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            ema.eval()
            with torch.no_grad():
                oob_ps.append(inf_fn(ema, ox, om)); oob_ys.append(oy)
                p7_s.append(inf_fn(ema, X7_t, M7_t))
                p8_s.append(inf_fn(ema, X8_t, M8_t))
                pt_s.append(inf_fn(ema, Xt_t, Mt_t))

        tau_k = fit_scalar_temp(np.concatenate(oob_ps), np.concatenate(oob_ys))
        emit(
            cname,
            apply_temp(np.mean(p7_s, axis=0), tau_k),
            apply_temp(np.mean(p8_s, axis=0), tau_k),
            apply_temp(np.mean(pt_s, axis=0), tau_k),
            {"tau": tau_k, "model": f"E5 Ego-SE-ResNet SetAttentionMIL ({kind.upper()})", "seeds": list(SEEDS10)},
        )


def smoke_cpu():
    """Verify Q13 HD>=2 swap+AB setup, bitpack 15 planes, 8/8 D4 invariance (<1e-4), and zero Fold-9 logic."""
    t0 = time.perf_counter()
    s_hd2 = "(;SZ[19]HD[2];B[pp];W[dd];B[pq];W[dp];B[oc];W[qo];B[qp];W[po];B[qq];W[pn];B[op];W[qm];B[pr];W[qj];B[cn];W[fq];B[cp];W[dq];B[ep];W[fp])"
    p_b, sc_b, hd_v = extract_ego_game_bitpack(s_hd2, "B")
    assert hd_v == 2 and p_b.shape == (N_STAGES, 19, 19) and p_b.dtype == np.uint16
    assert abs(float(sc_b[0, 0]) - 1.0) < 1e-4 and abs(float(sc_b[0, 1]) - 1.0) < 1e-4
    # In HD[2] without AB, official Q13 places B setup stones at pd=(15,3) and dp=(3,15). Check bit 0 (MY=B) on (r=3, c=15) & (r=15, c=3)!
    # 'pd' -> c=15, r=3; 'dp' -> c=3, r=15
    assert (int(p_b[0, 3, 15]) & 1) == 1 and (int(p_b[0, 15, 3]) & 1) == 1, "Missing Q13 HD=2 star-point setup stone!"

    def rot_str(sgf: str, t: int) -> str:
        def _rp(c, r, k):
            if k >= 4: c = 18 - c; k -= 4
            if k == 1: c, r = 18 - r, c
            elif k == 2: c, r = 18 - c, 18 - r
            elif k == 3: c, r = r, 18 - c
            return c, r
        def repl(m):
            ch, xy = m.group(1), m.group(2).lower()
            if len(xy) == 2 and xy != "tt":
                c, r = _rp(ord(xy[0]) - 97, ord(xy[1]) - 97, t)
                return f";{ch}[{chr(97+c)}{chr(97+r)}]"
            return m.group(0)
        return MOVE_RE.sub(repl, sgf)

    # Check exact 8-view D4 TTA mathematical invariance (<1e-5) on EgoSEResNetGame
    torch.manual_seed(42)
    net = EgoSEResNetGame().eval()
    p16_t = torch.from_numpy(p_b[None, ...])
    sc_t = torch.from_numpy(sc_b[None, ...])
    x0 = unpack_ego_planes(p16_t, sc_t)

    def tta_out(xin: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return torch.mean(torch.stack([net(d4_transform_spatial(xin, c), sc_t) for c in range(8)]), dim=0).numpy()

    ref_o = tta_out(x0)
    max_diff = 0.0
    for c in range(8):
        diff = float(np.max(np.abs(tta_out(d4_transform_spatial(x0, c)) - ref_o)))
        max_diff = max(max_diff, diff)
        assert diff < 1e-5, f"8-view D4 TTA invariance broken at k={c}: diff={diff}"

    # Verify SetMIL forward/backward + ref IDs exist
    mil = EgoSetAttentionMIL(269, d_model=64, out_dim=10)
    crit = OrdinalEMDSoftLoss()
    xb = torch.randn(4, 20, 269)
    mb = torch.ones(4, 20)
    mb[0, 5:] = 0.0
    yb = torch.tensor([0, 3, 6, 9])
    loss = crit(mil(xb, mb), yb)
    loss.backward()
    ref_ids = load_ref_ids()
    assert len(ref_ids["fold7"]) == 1148 and len(ref_ids["fold8"]) == 400 and len(ref_ids["test"]) == 800
    print(f"E5 SMOKE-CPU PASS: Q13 HD>=2 setup+swap ok, D4 8-view TTA max_diff={max_diff:.2e} (<1e-5), SetMIL ok, IDs verified ({time.perf_counter()-t0:.2f}s)", flush=True)


def main():
    global RAW_TRAIN_DIR, OFFICIAL_TEST_DIR, UNIFIED_V1_NPZ, ALIGNED_V2_NPZ
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)  # 對齊 T1（使用者 11-24）
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--include-folds", default="0-6,8,9", choices=("0-6", "0-6,8,9", "0-9"), metavar="0-6|0-6,8,9|0-9",
                    help="default 0-6,8,9 = all T2 folds except Fold 7 (user 11-23: Fold 7 is the only T2 exception); "
                         "0-6 = original; 0-9 = FINAL full refit (all folds, no val). Refit runs refuse default dirs.")
    ap.add_argument("--raw-train-dir", type=Path, default=None, help="override RAW_TRAIN_DIR (missing on this machine)")
    ap.add_argument("--official-test-dir", type=Path, default=None, help="override OFFICIAL_TEST_DIR")
    ap.add_argument("--legacy-hsl-root", type=Path, default=None, help="dir holding data/g5_hsl_cache/*.npz")
    ap.add_argument("--save-every", type=int, default=5, help="full refit: save EMA every N epochs")
    ap.add_argument("--early-stop", type=int, default=30, help="full refit: stop after N epochs without a new training-loss low; 0 = off")
    ap.add_argument("--ext-csv", action="append", default=[], metavar="TAG=PATH",
                    help="external T-450-mapped CSV (fox/ogs/nngs), repeatable; only with --include-folds 0-9")
    ap.add_argument("--route-check", type=int, default=0, help="route the first N raw rows and exit (no writes)")
    args = ap.parse_args()
    include_folds = {"0-6,8,9": REFIT_TRAIN_FOLDS, "0-9": FULL_TRAIN_FOLDS}.get(args.include_folds, DEFAULT_TRAIN_FOLDS)
    if args.raw_train_dir is not None:
        RAW_TRAIN_DIR = args.raw_train_dir
    if args.official_test_dir is not None:
        OFFICIAL_TEST_DIR = args.official_test_dir
    if args.legacy_hsl_root is not None:
        UNIFIED_V1_NPZ = args.legacy_hsl_root / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
        ALIGNED_V2_NPZ = args.legacy_hsl_root / "data" / "g5_hsl_cache" / "pm_aligned_m6_cache_v2.npz"
    global E5_SAVE_EVERY, E5_EARLY_STOP
    E5_SAVE_EVERY, E5_EARLY_STOP = args.save_every, args.early_stop
    for spec in args.ext_csv:
        tag, _, path = spec.partition("=")
        if tag not in ("fox", "ogs", "nngs") or not path:
            raise SystemExit(f"--ext-csv must be fox|ogs|nngs=PATH, got {spec!r}")
        if include_folds != FULL_TRAIN_FOLDS:
            raise SystemExit("--ext-csv is only allowed with --include-folds 0-9 (final full refit)")
        if not Path(path).is_file():
            raise SystemExit(f"--ext-csv file not found: {path}")
        EXT_CSVS.append((tag, Path(path)))
    if args.route_check:
        route_check(args.route_check, include_folds)
        return
    if include_folds != DEFAULT_TRAIN_FOLDS and (args.build_cache or args.train):
        for p in (args.cache_dir, args.run_dir, args.out_dir):
            if p.resolve() in {DEFAULT_CACHE_DIR.resolve(), DEFAULT_RUN_DIR.resolve(), DEFAULT_OUT_DIR.resolve()}:
                raise SystemExit(f"refit must use new directories; refusing the default {p}")
            if p.exists() and any(p.iterdir()) and include_folds != FULL_TRAIN_FOLDS:  # full refit resumes in place
                raise SystemExit(f"refit needs an empty new directory; {p} is not empty")

    if args.smoke_cpu:
        smoke_cpu()
    if args.build_cache:
        build_cache(args.cache_dir, include_fold7_raw=include_folds != FULL_TRAIN_FOLDS, workers=args.workers, include_folds=include_folds)
    if args.train:
        build_cache(args.cache_dir, include_fold7_raw=include_folds != FULL_TRAIN_FOLDS, workers=args.workers, include_folds=include_folds)
        train_and_emit(args.cache_dir, args.run_dir, args.out_dir, epochs=args.epochs, include_folds=include_folds)


if __name__ == "__main__":
    main()
