"""Train Target-Color-Aligned, D4-Invariant & Pure-SGF Go Tactical Task 2 Pipeline (NG2-ALIGNED).

Zero KataGo dependency (pure SGF + Go domain tactical replay + canonical Q13 HD rules).
Serves both as a diverse uncorrelated family for the Master Ensemble and as Q5 without-KataGo ablation.

Fixes & Upgrades vs legacy NG1 / NG-OBJ-R2:
1. Canonical Q13 HD rules (`HD>=2` swap when AB missing) + uses intact `data/training`
   strictly restricted to Folds 0-6 and `HD <= 1` games (~5,550+ players, ~32,000+ clean bags).
2. Fixes legacy M6 target_color=Black swap bug (uses aligned 128-dim M6 v2) + adds 24-dim fast board-replay
   tactical Go features (captures, multi-captures, opponent-in-atari, self-atari, liberties, empty triangles,
   hane/cut/solid-conn, ko replay, end-of-game single-owner territory proxy).
3. D4-invariant 3x3 canonical local shapes (65,536 -> ~1,100 patterns), D4-canonical local opponent-response
   transitions (`ls1`, `os2`), phase-tagged tempo tokens, and D4-canonical HD==0 opening prefixes.
4. HD<=1 clean-subset pooling at inference (`fold7`, `fold8`, `test` aligned 1:1 with `pm_aligned_m6_cache_v2.npz`).
5. Strict 5-Fold GroupKFold(player_id) inside Folds 0-6 (zero Fold 7 leakage!) -> F0-6 OOB scalar temp calibration.

Contracts emitted to t2_probs_v2/:
- NG2-SPARSE-CORN
- NG2-SPARSE-MLP-EMD
- NG2-TACTICAL-XGB
- NG2-TACTICAL-LGBM

Strict Data Isolation Guard:
- Scans train_*.csv skipping ANY fold > 6 BEFORE parsing SGF moves.
- Fold 7 used STRICTLY for final evaluation. Fold 8 blind inference ONLY. Fold 9 NEVER accessed (0).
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
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack, load_npz, save_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import chi2
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

WT_NG = Path(__file__).resolve().parents[1]
WT_HSL = Path(os.environ.get("AICUP_HSL_DIR", str(Path(__file__).resolve().parents[1])))
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
RAW_HD_TRAIN = Path(os.environ.get("AICUP_TRAIN_DIR", str(DATA_ROOT / "training")))
ASSIGN_JSON = Path(os.environ.get("AICUP_ASSIGN_JSON", str(DATA_ROOT / "splits" / "fold_assignment_v1.json")))
SPLIT_JSON = Path(os.environ.get("AICUP_SPLIT_JSON", str(DATA_ROOT / "splits" / "split_manifest_v1.json")))
FOLD7_Q = Path(os.environ.get("AICUP_FOLD7_Q", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json")))
FOLD7_TRUTH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
FOLD8_Q = Path(os.environ.get("AICUP_FOLD8_Q", str(DATA_ROOT / "splits" / "val_questions_task2.json")))
OFFICIAL_TEST_DIR = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(Path(__file__).resolve().parents[1] / "data" / "official_tests" / "task2")))
REF_IDS_DIR = WT_HSL / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs" / "HSL-K1-21K-BAG"
UNIFIED_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
ALIGNED_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_aligned_m6_cache_v2.npz"
CACHE_DIR = WT_NG / ".cache" / "pm_ng2_aligned_v1"
OUT_ROOT = WT_NG / "t2_probs_v2"

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
EXP_NEG_1 = math.exp(-1.0)
N_HASH = 2**20
HASH_MASK = N_HASH - 1
SEED = 20261110
SEEDS5 = [20261106, 20261117, 20261143, 20261204, 20261212]
WORKERS = 3

HD_RE = re.compile(r"\bHD\[(\d+)\]")
MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
AB_RE = re.compile(r"AB((?:\[[a-t]{2}\])+)")
AW_RE = re.compile(r"AW((?:\[[a-t]{2}\])+)")
PT_RE = re.compile(r"\[([a-t]{2})\]")
RES_RE = re.compile(r"RE\[([^\]]+)\]", re.I)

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

_STAR_PTS = {(3, 3), (3, 15), (15, 3), (15, 15)}
_SANSAN_PTS = {(2, 2), (2, 16), (16, 2), (16, 16)}
_KOMOKU_PTS = {
    (2, 3), (3, 2), (2, 15), (3, 16),
    (15, 2), (16, 3), (15, 16), (16, 15),
}
_DIFF_IX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 13, 14, 15, 16, 17, 29, 31, 33, 35, 36, 38, 41, 42, 43]


# ==============================================================================
# D4 Symmetry Tables (Precomputed Once at Import Time)
# ==============================================================================

def _rot_pt(x: int, y: int, t: int) -> tuple[int, int]:
    if t == 0:
        return x, y
    if t == 1:
        return 18 - y, x
    if t == 2:
        return 18 - x, 18 - y
    if t == 3:
        return y, 18 - x
    if t == 4:
        return 18 - x, y
    if t == 5:
        return y, x
    if t == 6:
        return x, 18 - y
    return 18 - y, 18 - x


def _build_static_tables():
    # Neighbor indices for 19x19 board (idx = c*19 + r)
    nbrs = []
    # Ring order: N(0,-1), NE(1,-1), E(1,0), SE(1,1), S(0,1), SW(-1,1), W(-1,0), NW(-1,-1)
    ring_offsets = ((0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
    rings = []
    boxes2x2 = []
    for c in range(19):
        for r in range(19):
            nb = []
            for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nc, nr = c + dc, r + dr
                if 0 <= nc < 19 and 0 <= nr < 19:
                    nb.append(nc * 19 + nr)
            nbrs.append(tuple(nb))
            rg = []
            for dc, dr in ring_offsets:
                nc, nr = c + dc, r + dr
                rg.append(nc * 19 + nr if (0 <= nc < 19 and 0 <= nr < 19) else -1)
            rings.append(tuple(rg))
            bxs = []
            for dc in (-1, 1):
                for dr in (-1, 1):
                    nc, nr = c + dc, r + dr
                    if 0 <= nc < 19 and 0 <= nr < 19:
                        bxs.append((nc * 19 + r, c * 19 + nr, nc * 19 + nr))
            boxes2x2.append(tuple(bxs))

    # Build 65,536 -> canonical D4 3x3 pattern ID LUT
    # Ring indices: 0=N, 1=NE, 2=E, 3=SE, 4=S, 5=SW, 6=W, 7=NW
    perm_rot90 = (6, 7, 0, 1, 2, 3, 4, 5)
    perm_flip = (0, 7, 6, 5, 4, 3, 2, 1)

    def apply_perm(vals: list[int], perm: tuple[int, ...]) -> list[int]:
        return [vals[p] for p in perm]

    all_perms = []
    cur = list(range(8))
    for _ in range(4):
        all_perms.append(tuple(cur))
        all_perms.append(tuple(apply_perm(cur, perm_flip)))
        cur = apply_perm(cur, perm_rot90)

    lut = np.empty(65536, dtype=np.uint16)
    canon_map: dict[int, int] = {}
    shifts = [2 * i for i in range(8)]
    for code in range(65536):
        digits = [(code >> sh) & 3 for sh in shifts]
        best = code
        for p in all_perms[1:]:
            c2 = 0
            for idx_i, src_i in enumerate(p):
                c2 |= digits[src_i] << shifts[idx_i]
            if c2 < best:
                best = c2
        cid = canon_map.get(best)
        if cid is None:
            cid = len(canon_map)
            canon_map[best] = cid
        lut[code] = cid

    # Precompute D4 octant transforms for each (c, r) -> tuple of t indices minimizing (tc, tr)
    octant = []
    for c in range(19):
        for r in range(19):
            pts = [_rot_pt(c, r, t) for t in range(8)]
            m = min(pts)
            octant.append(tuple(t for t, p in enumerate(pts) if p == m))

    return tuple(nbrs), tuple(rings), tuple(boxes2x2), lut, tuple(octant), len(canon_map)


NBRS, RINGS, BOXES2X2, PAT3_LUT, OCTANT_ANCHORS, N_CANON_PAT3 = _build_static_tables()
SHIFTS_8 = (0, 2, 4, 6, 8, 10, 12, 14)


def _hash_tok(tok: str, local_cache: dict[str, int]) -> int:
    c = local_cache.get(tok)
    if c is None:
        digest = hashlib.blake2b(tok.encode("ascii"), digest_size=4).digest()
        c = int.from_bytes(digest, "little") & HASH_MASK
        local_cache[tok] = c
    return c


# ==============================================================================
# Exact 128-Dim M6 v2 + 24-Dim Fast Go Tactical Board Replay + D4 Tokens
# ==============================================================================

def _norm_entropy(vals: np.ndarray, n_bins: int, hi: float) -> float:
    if len(vals) == 0:
        return 0.0
    hist, _ = np.histogram(vals, bins=n_bins, range=(0.0, hi))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    p = p[p > 0]
    h = float(-np.sum(p * np.log2(p)))
    return float(h / np.log2(n_bins))


def _side_feats(
    pts: list[tuple[int, int]],
    total_all: int,
    resp_dists: list[int],
    end_pts: list[tuple[int, int]],
) -> np.ndarray:
    v = np.zeros(48, dtype=np.float32)
    n = len(pts)
    if n == 0:
        return v

    coords = np.asarray(pts, dtype=np.int32)
    cols = coords[:, 0].astype(np.float32)
    rows = coords[:, 1].astype(np.float32)
    edges = np.minimum(np.minimum(cols, 18.0 - cols), np.minimum(rows, 18.0 - rows))

    k15 = min(15, n)
    e15 = edges[:k15]
    v[0] = float(np.mean(e15 <= 1.5))
    v[1] = float(np.mean((e15 > 1.5) & (e15 <= 2.5)))
    v[2] = float(np.mean((e15 > 2.5) & (e15 <= 3.5)))
    v[3] = float(np.mean(e15 > 3.5))
    v[4] = float(np.mean(e15) / 9.0)
    p15 = pts[:k15]
    v[5] = sum(1 for p in p15 if p in _STAR_PTS) / k15
    v[6] = sum(1 for p in p15 if p in _SANSAN_PTS) / k15
    v[7] = sum(1 for p in p15 if p in _KOMOKU_PTS) / k15
    v[8] = float((abs(cols[0] - 9.0) + abs(rows[0] - 9.0)) / 18.0)

    k5 = min(5, n)
    if k5 > 1:
        j5 = np.abs(np.diff(cols[:k5])) + np.abs(np.diff(rows[:k5]))
        v[9] = float(np.mean(j5) / 18.0)
        v[10] = float(np.mean(j5 > 10.0))
        v[11] = float(np.std(cols[:k5]) / 18.0)
        v[12] = float(np.std(rows[:k5]) / 18.0)

    v[13] = float(np.mean(edges <= 1.5))
    v[14] = float(np.mean((edges > 1.5) & (edges <= 2.5)))
    v[15] = float(np.mean((edges > 2.5) & (edges <= 3.5)))
    v[16] = float(np.mean(edges > 3.5))

    v[17] = float(np.mean(edges) / 9.0)
    v[18] = float(np.std(edges) / 9.0) if n > 1 else 0.0
    v[19] = float(np.mean(cols) / 18.0)
    v[20] = float(np.mean(rows) / 18.0)
    v[21] = float(np.std(cols) / 18.0) if n > 1 else 0.0
    v[22] = float(np.std(rows) / 18.0) if n > 1 else 0.0
    v[23] = float(abs(np.mean(cols < 9.0) - np.mean(cols > 9.0)))
    v[24] = float(abs(np.mean(rows < 9.0) - np.mean(rows > 9.0)))

    v[25] = float(np.mean((cols < 9.0) & (rows < 9.0)))
    v[26] = float(np.mean((cols >= 9.0) & (rows < 9.0)))
    v[27] = float(np.mean((cols < 9.0) & (rows >= 9.0)))
    v[28] = float(np.mean((cols >= 9.0) & (rows >= 9.0)))

    v[29] = _norm_entropy(cols, 19, 18.5)
    v[30] = _norm_entropy(rows, 19, 18.5)
    zone = np.clip((cols // 5).astype(np.int32), 0, 3) * 4 + np.clip((rows // 5).astype(np.int32), 0, 3)
    v[31] = _norm_entropy(zone.astype(np.float32), 16, 15.5)

    uniq = len(set(pts)) / n
    v[32] = float(uniq)
    v[33] = float(1.0 - uniq)
    v[34] = float(((cols.max() - cols.min()) * (rows.max() - rows.min())) / 324.0)
    v[35] = float(np.mean((cols >= 6.0) & (cols <= 12.0) & (rows >= 6.0) & (rows <= 12.0)))

    if n > 1:
        jumps = np.abs(np.diff(cols)) + np.abs(np.diff(rows))
        v[36] = float(np.mean(jumps) / 18.0)
        v[37] = float(np.std(jumps) / 18.0) if len(jumps) > 1 else 0.0
        v[38] = float(np.mean(jumps <= 2.0))
        v[39] = float(np.mean((jumps >= 3.0) & (jumps <= 6.0)))
        v[40] = float(np.mean(jumps > 10.0))
        k3 = max(1, len(jumps) // 3)
        open_j = float(np.mean(jumps[:k3]))
        end_j = float(np.mean(jumps[-k3:]))
        v[41] = float(np.clip(end_j / (open_j + 0.5), 0.0, 3.0))

    if resp_dists:
        rd = np.asarray(resp_dists, dtype=np.float32)
        v[42] = float(np.mean(rd) / 18.0)
        v[43] = float(np.mean(rd <= 2.0))
        v[44] = float(np.mean(rd <= 4.0))
        v[45] = float(np.mean(rd > 10.0))

    if end_pts:
        ec = np.asarray(end_pts, dtype=np.float32)
        ee = np.minimum(np.minimum(ec[:, 0], 18.0 - ec[:, 0]), np.minimum(ec[:, 1], 18.0 - ec[:, 1]))
        v[46] = float(np.mean(ee <= 1.5))
        v[47] = float(len(end_pts) / max(total_all, 1))

    return v


def _chain_stones_and_libs(board: list[int], start: int, seen: list[int], stamp_ref: list[int], lib_cap: int = 4) -> tuple[list[int], int]:
    """Fast BFS finding chain stones and liberty count (stops counting libs after lib_cap when stones not needed)."""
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
            elif v == color and seen[nb] != st:
                seen[nb] = st
                stones.append(nb)
                stack.append(nb)
        if lib_cap and n_libs >= lib_cap and len(stones) > 12:
            # Safe early break only when checking own liberties (>1)
            return stones, n_libs
    return stones, n_libs


def _check_group_has_lib_or_one(board: list[int], start: int, seen: list[int], stamp_ref: list[int]) -> tuple[list[int], int]:
    """Exact liberty count capped at 2 for capture/atari detection (collects all stones if 0 libs)."""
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


def _canon_opening_prefix(pts_colors: list[tuple[str, int, int]]) -> str:
    """D4-canonicalize short opening prefix [(role, c, r), ...] into minimal representation."""
    best = None
    for t in range(8):
        seq = []
        for ch, c, r in pts_colors:
            nc, nr = _rot_pt(c, r, t)
            seq.append((ch, nc, nr))
        tup = tuple(seq)
        if best is None or tup < best:
            best = tup
    return "/".join(f"{ch}:{nc},{nr}" for ch, nc, nr in best)


def extract_game_pure_sgf(
    sgf_content: str,
    target_color: str,
    hd_override: int | None,
    tok_cache: dict[str, int],
) -> tuple[np.ndarray, Counter]:
    """Extract 152-dim dense vector (m6_v2[128] + tactical_24) + hashed 20-bit token Counter[int]."""
    tc = target_color.upper()
    oc = "W" if tc == "B" else "B"

    hd_m = HD_RE.search(sgf_content[:250])
    hd = (int(hd_m.group(1)) if hd_m else 0) if hd_override is None else int(hd_override)
    has_ab = "AB[" in sgf_content[:600]
    need_swap = hd >= 2 and not has_ab

    # Setup stones mapped into ego board: 1 = ME, 2 = OPP
    board = [0] * 361
    seen = [0] * 361
    stamp_ref = [0]

    for m_ab in AB_RE.finditer(sgf_content[:1200]):
        s_val = 1 if tc == "B" else 2
        for pm in PT_RE.finditer(m_ab.group(1)):
            c, r = ord(pm.group(1)[0]) - 97, ord(pm.group(1)[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                board[c * 19 + r] = s_val
    for m_aw in AW_RE.finditer(sgf_content[:1200]):
        s_val = 1 if tc == "W" else 2
        for pm in PT_RE.finditer(m_aw.group(1)):
            c, r = ord(pm.group(1)[0]) - 97, ord(pm.group(1)[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                board[c * 19 + r] = s_val
    if need_swap and hd in HD_STAR_SGF:
        s_val = 1 if tc == "B" else 2
        for xy in HD_STAR_SGF[hd]:
            c, r = ord(xy[0]) - 97, ord(xy[1]) - 97
            board[c * 19 + r] = s_val

    raw_moves: list[tuple[str, str]] = []
    for m in MOVE_RE.finditer(sgf_content):
        ch = m.group(1)
        if need_swap:
            ch = "W" if ch == "B" else "B"
        raw_moves.append((ch, m.group(2).lower()))

    my_pts: list[tuple[int, int]] = []
    opp_pts: list[tuple[int, int]] = []
    all_pts: list[tuple[int, int]] = []
    my_resp: list[int] = []
    opp_resp: list[int] = []
    onboard_list: list[tuple[str, int, int]] = []
    my_pass = 0
    opp_pass = 0
    prev_color: str | None = None
    prev_pt: tuple[int, int] | None = None
    prev_my_pt: tuple[int, int] | None = None
    last_opp_pt: tuple[int, int] | None = None
    recent_empty_idx: list[int] = [-1, -1, -1, -1]
    ko_replays = 0

    tok_counts: Counter = Counter()

    def emit(tok: str, w: float = 1.0):
        tok_counts[_hash_tok(tok, tok_cache)] += w

    # Tactical accumulators (index 0=ME, 1=OPP)
    caps_total = [0, 0]
    cap_events = [0, 0]
    multicap_events = [0, 0]
    atari_events = [0, 0]
    self_atari_events = [0, 0]
    moves_counted = [0, 0]
    lib_bins = [0, 0, 0]  # lib==1, lib==2, lib>=3 for ME
    phase_cap_diff = [0.0, 0.0, 0.0]  # open/mid/end (my - opp captures)
    my_empty_tri = 0
    my_hane_cut = 0
    my_solid_conn = 0

    open_seq: list[tuple[str, int, int]] = []
    total_raw = len(raw_moves)

    for ply_i, (col_ch, coord) in enumerate(raw_moves):
        if len(coord) != 2 or coord == "tt":
            if col_ch == tc:
                my_pass += 1
            else:
                opp_pass += 1
            prev_color = col_ch
            prev_pt = None
            continue
        c = ord(coord[0]) - 97
        r = ord(coord[1]) - 97
        if not (0 <= c < 19 and 0 <= r < 19):
            continue
        idx = c * 19 + r
        is_me = col_ch == tc
        pt = (c, r)

        all_pts.append(pt)
        onboard_list.append((col_ch, c, r))
        if is_me:
            my_pts.append(pt)
            if prev_color == oc and prev_pt is not None:
                my_resp.append(abs(c - prev_pt[0]) + abs(r - prev_pt[1]))
        else:
            opp_pts.append(pt)
            if prev_color == tc and prev_pt is not None:
                opp_resp.append(abs(c - prev_pt[0]) + abs(r - prev_pt[1]))

        if hd == 0 and len(open_seq) < 8:
            role_ch = "M" if is_me else "O"
            open_seq.append((role_ch, c, r))

        # Replay stone on board if legal empty intersection
        phase = 0 if ply_i < 50 else (1 if ply_i < 150 else 2)
        side = 1 if is_me else 2
        other = 3 - side
        side_ix = 0 if is_me else 1

        if board[idx] == 0:
            # Check pre-placement 3x3 ring state from perspective of mover (`side` -> 1, `other` -> 2)
            # Only encode tokens for Target player (`is_me`)
            if is_me:
                code = 0
                rg = RINGS[idx]
                me_orth = 0
                opp_orth = 0
                me_diag = 0
                for ri in range(8):
                    nb = rg[ri]
                    if nb < 0:
                        val = 3
                    else:
                        bv = board[nb]
                        val = bv  # already 0=empty, 1=ME, 2=OPP!
                        if (ri & 1) == 0:
                            if bv == 1:
                                me_orth += 1
                            elif bv == 2:
                                opp_orth += 1
                        else:
                            if bv == 1:
                                me_diag += 1
                    code |= val << SHIFTS_8[ri]
                pat3 = int(PAT3_LUT[code])

                # Check empty triangle (3 ME stones + 1 empty in any 2x2 around idx)
                is_et = 0
                for a, b, d in BOXES2X2[idx]:
                    s_cnt = (1 if board[a] == 1 else 0) + (1 if board[b] == 1 else 0) + (1 if board[d] == 1 else 0)
                    e_cnt = (1 if board[a] == 0 else 0) + (1 if board[b] == 0 else 0) + (1 if board[d] == 0 else 0)
                    if s_cnt == 2 and e_cnt == 1:
                        is_et = 1
                        break
                if is_et:
                    my_empty_tri += 1
                if opp_orth >= 1 and me_diag >= 1:
                    my_hane_cut += 1
                elif me_orth >= 2 and not is_et:
                    my_solid_conn += 1

            board[idx] = side
            captured_stones = []
            put_other_atari = 0
            for nb in NBRS[idx]:
                if board[nb] == other:
                    grp, nlibs = _check_group_has_lib_or_one(board, nb, seen, stamp_ref)
                    if nlibs == 0:
                        captured_stones.extend(grp)
                    elif nlibs == 1:
                        put_other_atari = 1

            n_cap = len(captured_stones)
            if n_cap > 0:
                # Deduplicate just in case multiple neighbors belong to same captured group
                if n_cap > 1:
                    uniq_cap = set(captured_stones)
                    for cp in uniq_cap:
                        board[cp] = 0
                    n_cap = len(uniq_cap)
                else:
                    board[captured_stones[0]] = 0
                caps_total[side_ix] += n_cap
                cap_events[side_ix] += 1
                if n_cap >= 2:
                    multicap_events[side_ix] += 1
                phase_cap_diff[phase] += float(n_cap if is_me else -n_cap)

            own_grp, own_libs = _chain_stones_and_libs(board, idx, seen, stamp_ref, lib_cap=4)
            if own_libs == 0:
                board[idx] = 0  # illegal suicide ignored cleanly
            else:
                moves_counted[side_ix] += 1
                if idx in recent_empty_idx:
                    ko_replays += 1
                recent_empty_idx[ply_i & 3] = idx

                is_self_atari = 1 if (own_libs == 1 and n_cap == 0) else 0
                if is_self_atari:
                    self_atari_events[side_ix] += 1
                if put_other_atari:
                    atari_events[side_ix] += 1

                if is_me:
                    if own_libs == 1:
                        lib_bins[0] += 1
                    elif own_libs == 2:
                        lib_bins[1] += 1
                    else:
                        lib_bins[2] += 1

                    edge_d = min(c, 18 - c, r, 18 - r)
                    edge_bin = 0 if edge_d == 0 else (1 if edge_d == 1 else (2 if edge_d == 2 else (3 if edge_d == 3 else 4)))
                    emit(f"3x|{phase}|{pat3}")
                    emit(f"3e|{edge_bin}|{pat3}")
                    l_b = 1 if own_libs == 1 else (2 if own_libs == 2 else (3 if own_libs == 3 else 4))
                    emit(f"tac|{phase}|c={int(n_cap > 0)}|a={put_other_atari}|sa={is_self_atari}|l={l_b}|et={is_et}")

                    # D4-canonical local shape transitions
                    rd_val = 99
                    if last_opp_pt is not None:
                        oc_x, oc_y = last_opp_pt
                        rd_val = abs(c - oc_x) + abs(r - oc_y)
                        if rd_val <= 6:
                            best_rel = None
                            for t in OCTANT_ANCHORS[oc_x * 19 + oc_y]:
                                tx, ty = _rot_pt(oc_x, oc_y, t)
                                mx, my = _rot_pt(c, r, t)
                                ez = min(tx, 4)
                                tup = (ez, mx - tx, my - ty)
                                if best_rel is None or tup < best_rel:
                                    best_rel = tup
                            emit(f"ls1|{phase}|{best_rel[0]}|{best_rel[1]},{best_rel[2]}")

                    jd_val = 99
                    if prev_my_pt is not None:
                        px, py = prev_my_pt
                        jd_val = abs(c - px) + abs(r - py)
                        if jd_val <= 6:
                            best_own = None
                            for t in OCTANT_ANCHORS[px * 19 + py]:
                                tx, ty = _rot_pt(px, py, t)
                                mx, my = _rot_pt(c, r, t)
                                tup = (min(tx, 4), mx - tx, my - ty)
                                if best_own is None or tup < best_own:
                                    best_own = tup
                            emit(f"os2|{phase}|{best_own[0]}|{best_own[1]},{best_own[2]}")

                    jb = 0 if jd_val <= 2 else (1 if jd_val <= 5 else (2 if jd_val <= 10 else 3))
                    rb = 0 if rd_val <= 2 else (1 if rd_val <= 5 else (2 if rd_val <= 10 else 3))
                    emit(f"jmp|{phase}|jb={jb}|rb={rb}|eb={edge_bin}")
                    prev_my_pt = pt
                else:
                    last_opp_pt = pt

        prev_color = col_ch
        prev_pt = pt

    # Emit D4-canonicalized opening prefixes strictly when HD == 0
    if hd == 0 and len(open_seq) >= 2:
        for k in (2, 3, 4, 6, 8):
            if len(open_seq) >= k:
                emit(f"op{k}|{tc}|{_canon_opening_prefix(open_seq[:k])}")

    # M6 v2 (128 dims)
    total_all = len(all_pts)
    cut = (2 * total_all) // 3
    my_end = [(c, r) for ch, c, r in onboard_list[cut:] if ch == tc]
    opp_end = [(c, r) for ch, c, r in onboard_list[cut:] if ch == oc]

    my_v = _side_feats(my_pts, total_all, my_resp, my_end)
    opp_v = _side_feats(opp_pts, total_all, opp_resp, opp_end)
    diff_v = (my_v[_DIFF_IX] - opp_v[_DIFF_IX]).astype(np.float32)

    glob = np.zeros(8, dtype=np.float32)
    glob[0] = 1.0 if tc == "B" else 0.0
    glob[1] = float(total_all / 361.0)
    glob[2] = float(len(my_pts) / max(total_all, 1))
    glob[3] = float(my_pass / max(len(my_pts) + my_pass, 1))
    glob[4] = float(opp_pass / max(len(opp_pts) + opp_pass, 1))
    if total_all > 1:
        ac = np.asarray(all_pts, dtype=np.float32)
        aj = np.abs(np.diff(ac[:, 0])) + np.abs(np.diff(ac[:, 1]))
        glob[5] = float(np.mean(aj) / 18.0)
        glob[6] = float(np.std(aj) / 18.0) if len(aj) > 1 else 0.0
        k3 = max(1, len(aj) // 3)
        glob[7] = float(np.clip(np.mean(aj[-k3:]) / (np.mean(aj[:k3]) + 0.5), 0.0, 3.0))

    # Single-owner endgame empty-territory floodfill
    t_me = 0
    t_opp = 0
    s_me = 0
    s_opp = 0
    visited = [0] * 361
    for idx0 in range(361):
        bv = board[idx0]
        if bv == 1:
            s_me += 1
        elif bv == 2:
            s_opp += 1
        elif not visited[idx0]:
            stk = [idx0]
            visited[idx0] = 1
            cnt = 0
            borders = 0
            while stk:
                p = stk.pop()
                cnt += 1
                for nb in NBRS[p]:
                    nbv = board[nb]
                    if nbv == 0:
                        if not visited[nb]:
                            visited[nb] = 1
                            stk.append(nb)
                    else:
                        borders |= nbv
            if borders == 1:
                t_me += cnt
            elif borders == 2:
                t_opp += cnt

    res_m = RES_RE.search(sgf_content[:400])
    res_txt = res_m.group(1) if res_m else ""
    early_resign = 1.0 if ("+R" in res_txt and total_raw < 80) else 0.0
    score_end = 1.0 if (res_txt and "+R" not in res_txt and "+T" not in res_txt) else 0.0

    m_me = max(1, moves_counted[0])
    m_opp = max(1, moves_counted[1])
    tac24 = np.array([
        caps_total[0] / m_me,
        caps_total[1] / m_opp,
        cap_events[0] / m_me,
        cap_events[1] / m_opp,
        multicap_events[0] / m_me,
        atari_events[0] / m_me,
        atari_events[1] / m_opp,
        self_atari_events[0] / m_me,
        self_atari_events[1] / m_opp,
        lib_bins[0] / m_me,
        lib_bins[1] / m_me,
        lib_bins[2] / m_me,
        my_empty_tri / m_me,
        my_hane_cut / m_me,
        my_solid_conn / m_me,
        phase_cap_diff[0] / 20.0,
        phase_cap_diff[1] / 20.0,
        phase_cap_diff[2] / 20.0,
        early_resign,
        1.0 if total_raw >= 240 else 0.0,
        score_end,
        (s_me - s_opp) / 361.0,
        (t_me - t_opp) / 361.0,
        ko_replays / max(1, total_all),
    ], dtype=np.float32)

    dense_152 = np.nan_to_num(np.concatenate([my_v, opp_v, diff_v, glob, tac24]).astype(np.float32), nan=0.0, posinf=5.0, neginf=-5.0)
    return dense_152, tok_counts


# Indices into [152] per-game features for bag quantile stats (72 dims: key m6 + diff + glob + tactical)
_Q_COLS = np.r_[0:16, 96:128, 128:152]


def _pool_bag_dense(mat: np.ndarray, hd_slice: np.ndarray, is_black: float) -> np.ndarray:
    """Clean HD<=1 subset dense pooling -> [524] float32 (0 is_hd2plus column!)."""
    clean = hd_slice <= 1
    sub = mat[clean] if bool(clean.any()) else mat
    k = float(sub.shape[0])
    mean_v = sub.mean(axis=0)
    std_v = sub.std(axis=0)
    sub_q = sub[:, _Q_COLS]
    q25 = np.percentile(sub_q, 25, axis=0).astype(np.float32)
    q50 = np.percentile(sub_q, 50, axis=0).astype(np.float32)
    q75 = np.percentile(sub_q, 75, axis=0).astype(np.float32)
    meta = np.array([math.log(k), k / 20.0, float(np.mean(hd_slice == 1)), is_black], dtype=np.float32)
    return np.concatenate([mean_v, std_v, q25, q50, q75, meta]).astype(np.float32)


def _worker_train_player_batch(batch: list[tuple[str, str, int, int, list[tuple[int, str]]]]):
    """Worker extracts <=20 clean games for each (pid, color) and emits up to 4 (k=5,10,15,20) bags directly."""
    tok_cache: dict[str, int] = {}
    out_rows = []
    for pid, color, fold, rank_ix, games in batch:
        n = len(games)
        if n < 5:
            continue
        is_b = 1.0 if color == "B" else 0.0
        g_dense = np.empty((n, 152), dtype=np.float32)
        g_hd = np.empty(n, dtype=np.int8)
        g_toks: list[Counter] = []
        for gi, (hd, sgf) in enumerate(games):
            d152, tc = extract_game_pure_sgf(sgf, color, hd, tok_cache)
            g_dense[gi] = d152
            g_hd[gi] = hd
            g_toks.append(tc)

        bag_c: Counter = Counter()
        prev_q = 0
        for qsize in (5, 10, 15, 20):
            if n < qsize:
                break
            for gi in range(prev_q, qsize):
                bag_c.update(g_toks[gi])
            prev_q = qsize
            dense_bag = _pool_bag_dense(g_dense[:qsize], g_hd[:qsize], is_b)
            items = sorted(bag_c.items())
            cols = np.asarray([k for k, _ in items], dtype=np.int32)
            vals = np.asarray([v for _, v in items], dtype=np.float32)
            out_rows.append((pid, fold, rank_ix, qsize, dense_bag, cols, vals))
    return out_rows


def _worker_inf_batch(batch: list[tuple[int, str, list[tuple[int, str, str]]]]):
    """Worker extracts clean HD<=1 pooled bags for inference questions (fold7, fold8, test) with per-game color."""
    tok_cache: dict[str, int] = {}
    out_rows = []
    for row_i, _, games in batch:
        hd_arr = np.asarray([hd for hd, _, _ in games], dtype=np.int8)
        clean_ix = [i for i, (hd, _, _) in enumerate(games) if hd <= 1]
        use_ix = clean_ix if clean_ix else list(range(len(games)))
        is_b = float(np.mean([1.0 if games[i][1] == "B" else 0.0 for i in use_ix]))
        g_dense = np.empty((len(games), 152), dtype=np.float32)
        bag_c: Counter = Counter()
        use_set = set(use_ix)
        for gi, (hd, g_col, sgf) in enumerate(games):
            d152, tc = extract_game_pure_sgf(sgf, g_col, hd, tok_cache)
            g_dense[gi] = d152
            if gi in use_set:
                bag_c.update(tc)
        dense_bag = _pool_bag_dense(g_dense, hd_arr, is_b)
        items = sorted(bag_c.items())
        cols = np.asarray([k for k, _ in items], dtype=np.int32)
        vals = np.asarray([v for _, v in items], dtype=np.float32)
        out_rows.append((row_i, dense_bag, cols, vals))
    return out_rows


def _pairs_to_csr(pairs: list[tuple[np.ndarray, np.ndarray]]) -> csr_matrix:
    indptr = np.zeros(len(pairs) + 1, dtype=np.int64)
    lens = np.asarray([len(c) for c, _ in pairs], dtype=np.int64)
    np.cumsum(lens, out=indptr[1:])
    tot = int(indptr[-1])
    indices = np.concatenate([c for c, _ in pairs]) if tot > 0 else np.empty(0, dtype=np.int32)
    data = np.concatenate([v for _, v in pairs]) if tot > 0 else np.empty(0, dtype=np.float32)
    return csr_matrix((data, indices, indptr), shape=(len(pairs), N_HASH), dtype=np.float32)


# ==============================================================================
# Cache Builder (Strict Folds 0-6 Train; Precomputed inf_hd Lookup for Inf)
# ==============================================================================

def load_or_build_cache(smoke: bool = False) -> Path:
    sub = CACHE_DIR / ("smoke" if smoke else "full")
    req = ("tr_raw.npz", "inf_raw.npz", "tr_dense.npy", "inf_dense.npy", "meta.npz", "manifest.json")
    if all((sub / fn).exists() for fn in req):
        man = json.loads((sub / "manifest.json").read_text(encoding="utf-8"))
        if man.get("fold9_reads", -1) == 0 and man.get("dense_dim") == 524:
            print(f"[cache] Reusing verified pure-SGF cache at {sub}", flush=True)
            return sub

    t0 = time.perf_counter()
    sub.mkdir(parents=True, exist_ok=True)
    assign = json.loads(ASSIGN_JSON.read_text(encoding="utf-8"))
    split_m = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fold_map = {str(k): int(v) for k, v in assign["train_player_fold"].items()}
    f8_pids = set(map(str, split_m["inner_val_players"]))
    f9_pids = set(map(str, split_m["outer_holdout_players"]))

    print("[cache 1/3] Scanning intact Folds 0-6 HD<=1 games (skipping Fold 7/8/9 before SGF parse)...", flush=True)
    # Deterministic per-(pid, color) reservoir/sample <= 20 clean HD<=1 games
    by_pc: dict[tuple[str, str], list[tuple[str, int, int, str]]] = defaultdict(list)
    skipped_7 = skipped_8 = skipped_9 = skipped_hd2 = 0
    for p in sorted(RAW_HD_TRAIN.glob("train_*.csv")):
        rank_str = p.stem.replace("train_", "")
        rank_ix = RANKS.index(rank_str)
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                pid = str(row["player_id"]).strip()
                if pid in f9_pids:
                    skipped_9 += 1
                    continue
                if pid in f8_pids:
                    skipped_8 += 1
                    continue
                fold = fold_map.get(pid, 99)
                if fold == 7:
                    skipped_7 += 1
                    continue
                if fold > 6:
                    continue
                sgf = row["sgf_content"]
                m = HD_RE.search(sgf[:250])
                hd = int(m.group(1)) if m else 0
                if hd > 1:
                    skipped_hd2 += 1
                    continue
                col = str(row["color"]).strip().upper()
                if col not in ("B", "W"):
                    continue
                gid = str(row["game_id"]).strip()
                by_pc[(pid, col)].append((gid, fold, rank_ix, sgf))

    # Select deterministic <= 20 games per eligible (pid, color)
    eligible_keys = sorted(k for k, gl in by_pc.items() if len(gl) >= 5)
    if smoke:
        pids_uniq = sorted({p for p, _ in eligible_keys})
        keep_pids = set(np.random.default_rng(SEED).choice(pids_uniq, size=max(50, len(pids_uniq) // 20), replace=False).tolist())
        eligible_keys = [k for k in eligible_keys if k[0] in keep_pids]

    pc_tasks = []
    n_train_games = 0
    for pid, col in eligible_keys:
        items = sorted(by_pc[(pid, col)], key=lambda x: x[0])
        seed_p = (int(hashlib.blake2b(f"{pid}:{col}".encode("ascii"), digest_size=4).hexdigest(), 16) ^ SEED) & 0xFFFFFFFF
        perm = np.random.default_rng(seed_p).permutation(len(items))
        chosen_games = []
        for ix in perm[:20]:
            sgf = items[int(ix)][3]
            m = HD_RE.search(sgf[:250])
            chosen_games.append((int(m.group(1)) if m else 0, sgf))
        n_train_games += len(chosen_games)
        pc_tasks.append((pid, col, items[0][1], items[0][2], chosen_games))

    del by_pc
    gc.collect()
    print(f"      Selected {len(pc_tasks):,} (pid, color) groups ({n_train_games:,} clean HD<=1 games; skipped f7={skipped_7:,}, f8={skipped_8:,}, f9={skipped_9:,}, hd>=2={skipped_hd2:,}) [{time.perf_counter()-t0:.1f}s]", flush=True)

    # Extract train bags in chunks
    t1 = time.perf_counter()
    chunk_sz = 128
    batches = [pc_tasks[i : i + chunk_sz] for i in range(0, len(pc_tasks), chunk_sz)]
    tr_pids, tr_folds, tr_ranks, tr_qsizes, tr_dense_l, tr_sparse_l = [], [], [], [], [], []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res_batch in pool.map(_worker_train_player_batch, batches):
            for pid, fld, rix, qsz, d_v, c_v, v_v in res_batch:
                tr_pids.append(pid)
                tr_folds.append(fld)
                tr_ranks.append(rix)
                tr_qsizes.append(qsz)
                tr_dense_l.append(d_v)
                tr_sparse_l.append((c_v, v_v))
    del pc_tasks, batches
    gc.collect()
    print(f"      Built {len(tr_dense_l):,} clean train bags in {time.perf_counter()-t1:.1f}s", flush=True)

    # Inference splits with exact aligned ID order + inf_hd LUT from pm_aligned_m6_cache_v2.npz
    print("[cache 2/3] Extracting aligned Fold 7 / Fold 8 / Official Test inference bags...", flush=True)
    t2 = time.perf_counter()
    u = np.load(UNIFIED_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_NPZ, allow_pickle=False)
    inf_hd_lut = {
        (str(s), str(q), str(g)): (int(h), ix)
        for ix, (s, q, g, h) in enumerate(zip(u["inf_split"], u["inf_qid"], u["inf_gid"], a["inf_hd"]))
    }
    inf_m6_v2_ref = a["inf_m6_v2"].copy()
    u.close()
    a.close()

    def load_ids(sp: str) -> list[str]:
        with (REF_IDS_DIR / f"{sp}_ids.csv").open("r", encoding="utf-8-sig", newline="") as f:
            return [str(r["question_id"]) for r in csv.DictReader(f)]

    ref_ids = {sp: load_ids(sp) for sp in ("fold7", "fold8", "test")}
    q7_raw = {str(q["question_id"]): q for q in json.loads(FOLD7_Q.read_text(encoding="utf-8-sig"))}
    q8_raw = {str(q["question_id"]): q for q in json.loads(FOLD8_Q.read_text(encoding="utf-8-sig"))}
    test_raw: dict[str, tuple[str, dict]] = {}
    for fn, sp_name in [("rank_prediction_test_public.csv", "official_public"), ("rank_prediction_test_private.csv", "official_private")]:
        with (OFFICIAL_TEST_DIR / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                test_raw[str(row["question_id"])] = (sp_name, row)

    inf_tasks = []
    inf_row_meta = []  # (split_name, qid, qsize)
    row_c = 0
    for qid in ref_ids["fold7"]:
        q = q7_raw[qid]
        q_col = str(q.get("target_color", "B")).upper()
        gs = []
        for j, gr in enumerate(q["games"]):
            gid = str(gr.get("game_id", f"{qid}_g{j+1}"))
            hd_v, _ = inf_hd_lut[("fold7_shared", qid, gid)]
            g_col = str(gr.get("color", q_col)).upper()
            gs.append((hd_v, g_col, gr["sgf_content"]))
        inf_tasks.append((row_c, "fold7", gs))
        inf_row_meta.append(("fold7", qid, len(gs)))
        row_c += 1
    for qid in ref_ids["fold8"]:
        q = q8_raw[qid]
        q_col = str(q.get("target_color", "B")).upper()
        gs = []
        for j, gr in enumerate(q["games"]):
            gid = str(gr.get("game_id", f"{qid}_g{j+1}"))
            hd_v, _ = inf_hd_lut[("fold8", qid, gid)]
            g_col = str(gr.get("color", q_col)).upper()
            gs.append((hd_v, g_col, gr["sgf_content"]))
        inf_tasks.append((row_c, "fold8", gs))
        inf_row_meta.append(("fold8", qid, len(gs)))
        row_c += 1
    for qid in ref_ids["test"]:
        sp_name, row = test_raw[qid]
        k = int(row["num_games"])
        gs = []
        for gi in range(1, k + 1):
            hd_v, _ = inf_hd_lut[(sp_name, qid, f"{qid}_g{gi}")]
            g_col = str(row.get(f"color_{gi}", row["color_1"])).upper()
            gs.append((hd_v, g_col, row[f"sgf_{gi}"]))
        inf_tasks.append((row_c, "test", gs))
        inf_row_meta.append(("test", qid, len(gs)))
        row_c += 1

    # Quick numerical parity check on first 10 HD<=1 Fold 7 games against inf_m6_v2_ref
    chk_tc: dict[str, int] = {}
    for qid in ref_ids["fold7"][:5]:
        q = q7_raw[qid]
        q_col = str(q.get("target_color", "B")).upper()
        for j, gr in enumerate(q["games"][:3]):
            gid = str(gr.get("game_id", f"{qid}_g{j+1}"))
            hd_v, uix = inf_hd_lut[("fold7_shared", qid, gid)]
            if hd_v <= 1:
                g_col = str(gr.get("color", q_col)).upper()
                d152, _ = extract_game_pure_sgf(gr["sgf_content"], g_col, hd_v, chk_tc)
                diff = float(np.max(np.abs(d152[:128] - inf_m6_v2_ref[uix])))
                if diff > 1e-4:
                    raise RuntimeError(f"M6 v2 parity mismatch at {qid}/{gid}: max_diff={diff}")
    print("      Verified M6 v2 128-dim exact parity (<1e-4) against pm_aligned_m6_cache_v2.npz.", flush=True)

    inf_batches = [inf_tasks[i : i + 64] for i in range(0, len(inf_tasks), 64)]
    inf_dense = np.empty((len(inf_tasks), 524), dtype=np.float32)
    inf_sparse_l: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(inf_tasks)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for res_b in pool.map(_worker_inf_batch, inf_batches):
            for ri, dv, cv, vv in res_b:
                inf_dense[ri] = dv
                inf_sparse_l[ri] = (cv, vv)
    print(f"      Extracted {len(inf_tasks):,} inference bags in {time.perf_counter()-t2:.1f}s", flush=True)

    print("[cache 3/3] Assembling & saving compressed sparse CSR + dense caches...", flush=True)
    tr_raw_csr = _pairs_to_csr(tr_sparse_l)
    inf_raw_csr = _pairs_to_csr(inf_sparse_l)  # type: ignore[arg-type]
    tr_dense = np.stack(tr_dense_l).astype(np.float32)

    save_npz(sub / "tr_raw.npz", tr_raw_csr, compressed=True)
    save_npz(sub / "inf_raw.npz", inf_raw_csr, compressed=True)
    np.save(sub / "tr_dense.npy", tr_dense, allow_pickle=False)
    np.save(sub / "inf_dense.npy", inf_dense, allow_pickle=False)
    np.savez(
        sub / "meta.npz",
        tr_pid=np.asarray(tr_pids),
        tr_fold=np.asarray(tr_folds, dtype=np.int8),
        tr_rank=np.asarray(tr_ranks, dtype=np.int8),
        tr_qsize=np.asarray(tr_qsizes, dtype=np.int8),
        inf_split=np.asarray([x[0] for x in inf_row_meta]),
        inf_qid=np.asarray([x[1] for x in inf_row_meta]),
        inf_qsize=np.asarray([x[2] for x in inf_row_meta], dtype=np.int8),
    )
    manifest = {
        "n_train_bags": len(tr_pids),
        "n_unique_train_players": len(set(tr_pids)),
        "train_folds": sorted({int(f) for f in tr_folds}),
        "n_inf_bags": len(inf_row_meta),
        "dense_dim": int(tr_dense.shape[1]),
        "n_hash_cols": N_HASH,
        "tr_nnz": int(tr_raw_csr.nnz),
        "inf_nnz": int(inf_raw_csr.nnz),
        "skipped_fold7_rows": skipped_7,
        "skipped_fold8_rows": skipped_8,
        "fold9_reads": 0,
        "fold9_skipped_by_id": skipped_9,
        "fold8_truth_read": False,
        "smoke": smoke,
        "elapsed_s": time.perf_counter() - t0,
    }
    (sub / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"      Cache complete in {manifest['elapsed_s']:.1f}s -> {sub}", flush=True)
    return sub


# ==============================================================================
# Scoring, OOB Temp Calibration, Ordinal Losses & Training Pipeline
# ==============================================================================

def decode_expected_reward(probs: np.ndarray) -> np.ndarray:
    u = probs.copy()
    u[:, :-1] += EXP_NEG_1 * probs[:, 1:]
    u[:, 1:] += EXP_NEG_1 * probs[:, :-1]
    return np.argmax(u, axis=1)


def score_reward(preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    diff = np.abs(preds - y_true)
    return np.where(diff == 0, 1.0, np.where(diff == 1, EXP_NEG_1, 0.0))


def paired_bootstrap(r_new: np.ndarray, r_ref: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42):
    diff = np.asarray(r_new, dtype=np.float64) - np.asarray(r_ref, dtype=np.float64)
    uniq = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ch = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([pos[g] for g in ch])
        draws[b] = diff[ix].mean()
    return float(diff.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def fit_scalar_temp(probs_oob: np.ndarray, y_oob: np.ndarray) -> float:
    log_p = np.log(np.clip(probs_oob.astype(np.float64), 1e-7, 1.0))
    row_ix = np.arange(len(y_oob))
    y_prev = np.clip(y_oob - 1, 0, 9)
    y_next = np.clip(y_oob + 1, 0, 9)
    m_prev = (y_oob > 0).astype(np.float64)
    m_next = (y_oob < 9).astype(np.float64)

    def obj(temp: float) -> float:
        s = log_p / temp
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        u = p[row_ix, y_oob] + EXP_NEG_1 * m_prev * p[row_ix, y_prev] + EXP_NEG_1 * m_next * p[row_ix, y_next]
        return float(-np.mean(np.log(np.clip(u, 1e-7, 1.0))) + 0.02 * (temp - 1.0) ** 2)

    return float(minimize_scalar(obj, bounds=(0.65, 1.45), method="bounded").x)


def apply_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    s = np.log(np.clip(probs.astype(np.float64), 1e-7, 1.0)) / temp
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def _corn_cond_to_probs(cond_list: list[np.ndarray]) -> np.ndarray:
    cond = np.stack(cond_list, axis=1)
    cum = np.cumprod(cond, axis=1)
    p = np.zeros((cum.shape[0], 10), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        p[:, j] = cum[:, j - 1] - cum[:, j]
    p[:, 9] = cum[:, 8]
    p = np.clip(p, 1e-7, 1.0)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def _cum_uncond_to_probs(c_list: list[np.ndarray]) -> np.ndarray:
    cum = np.stack(c_list, axis=1)
    for j in range(1, 9):
        cum[:, j] = np.minimum(cum[:, j], cum[:, j - 1])
    p = np.zeros((cum.shape[0], 10), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        p[:, j] = cum[:, j - 1] - cum[:, j]
    p[:, 9] = cum[:, 8]
    p = np.clip(p, 1e-7, 1.0)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_predict_corn_lr(xtr: csr_matrix, ytr: np.ndarray, xevals: list[csr_matrix], c_val: float, seed: int) -> list[np.ndarray]:
    models = []
    for k in range(9):
        m_ge = ytr >= k
        yb = (ytr[m_ge] > k).astype(np.int8)
        clf = LogisticRegression(C=c_val, solver="liblinear", max_iter=150, tol=1e-3, random_state=seed + k)
        clf.fit(xtr[m_ge], yb)
        models.append(clf)
    outs = []
    for xe in xevals:
        conds = []
        for clf in models:
            ix1 = list(clf.classes_).index(1)
            conds.append(clf.predict_proba(xe)[:, ix1])
        outs.append(_corn_cond_to_probs(conds))
    return outs


class SparsePlusDenseMLP(nn.Module):
    def __init__(self, sp_dim: int, d_dim: int, hid: int = 256):
        super().__init__()
        self.sp_in = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(sp_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.dn_in = nn.Sequential(
            nn.Linear(d_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.fuse = nn.Sequential(
            nn.Linear(320, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        self.res = nn.Sequential(
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
        )
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hid, 10),
        )

    def forward(self, xs: torch.Tensor, xd: torch.Tensor) -> torch.Tensor:
        h = self.fuse(torch.cat([self.sp_in(xs), self.dn_in(xd)], dim=1))
        h = h + self.res(h)
        return self.head(h)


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
        truth_oh = torch.nn.functional.one_hot(targets, 10).float()
        emd_loss = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(truth_oh, dim=1)) ** 2)
        row_ix = torch.arange(targets.shape[0], device=targets.device)
        p_y = probs[row_ix, targets]
        p_prev = torch.where(targets > 0, probs[row_ix, (targets - 1).clamp(min=0)], torch.zeros_like(p_y))
        p_next = torch.where(targets < 9, probs[row_ix, (targets + 1).clamp(max=9)], torch.zeros_like(p_y))
        rew_loss = -torch.mean(torch.log(p_y + EXP_NEG_1 * p_prev + EXP_NEG_1 * p_next + 1e-7))
        return 0.5 * ce_loss + self.gamma_uni * uni_kl + self.alpha_emd * emd_loss + self.beta_rew * rew_loss


def mlp_predict(model: nn.Module, xs_csr: csr_matrix, xd_arr: np.ndarray, bs: int = 256) -> np.ndarray:
    model.eval()
    dev = next(model.parameters()).device
    outs = []
    n = xs_csr.shape[0]
    with torch.no_grad():
        for st in range(0, n, bs):
            ed = min(n, st + bs)
            xs_t = torch.from_numpy(xs_csr[st:ed].toarray().astype(np.float32)).to(dev)
            xd_t = torch.from_numpy(xd_arr[st:ed].astype(np.float32)).to(dev)
            outs.append(torch.softmax(model(xs_t, xd_t), dim=1).cpu().numpy())
    return np.concatenate(outs, axis=0)


def build_design_fold(
    tr_raw: csr_matrix,
    tr_dense: np.ndarray,
    tr_y: np.ndarray,
    fit_idx: np.ndarray,
    eval_raw_list: list[csr_matrix],
    eval_dense_list: list[np.ndarray],
    top_k: int = 20000,
    n_svd: int = 64,
    dense_scale: float = 0.20,
):
    tf = TfidfTransformer(sublinear_tf=True, norm="l2").fit(tr_raw[fit_idx])
    x_sp_tr = tf.transform(tr_raw[fit_idx])
    scores, _ = chi2(x_sp_tr, tr_y[fit_idx])
    scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
    sel_cols = np.argsort(scores)[-min(top_k, x_sp_tr.shape[1]):]

    sc = StandardScaler().fit(tr_dense[fit_idx])
    tr_dn_s = np.clip(sc.transform(tr_dense[fit_idx]), -6.0, 6.0).astype(np.float32)

    svd = TruncatedSVD(n_components=min(n_svd, x_sp_tr.shape[1] - 1, len(fit_idx) - 1), random_state=SEED)
    tr_svd = svd.fit_transform(x_sp_tr).astype(np.float32)

    x_sp_sel_tr = x_sp_tr[:, sel_cols]
    x_comb_tr = hstack([x_sp_sel_tr, csr_matrix(tr_dn_s * dense_scale)], format="csr", dtype=np.float32)

    eval_comb, eval_sp_sel, eval_dn_s, eval_svd = [], [], [], []
    for er, ed in zip(eval_raw_list, eval_dense_list):
        esp = tf.transform(er)
        eds = np.clip(sc.transform(ed), -6.0, 6.0).astype(np.float32)
        esv = svd.transform(esp).astype(np.float32)
        esp_sel = esp[:, sel_cols]
        eval_comb.append(hstack([esp_sel, csr_matrix(eds * dense_scale)], format="csr", dtype=np.float32))
        eval_sp_sel.append(esp_sel)
        eval_dn_s.append(eds)
        eval_svd.append(esv)

    return x_comb_tr, x_sp_sel_tr, tr_dn_s, tr_svd, eval_comb, eval_sp_sel, eval_dn_s, eval_svd


def emit_contract(out_root: Path, name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, ids: dict, y7: np.ndarray, meta: dict) -> float:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    for arr, sp in [(p7, "fold7"), (p8, "fold8"), (pt, "test")]:
        arr = np.clip(arr, 1e-7, 1.0)
        arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
        if arr.shape != (len(ids[sp]), 10) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid probability tensor for {name}/{sp}: {arr.shape}")
        np.save(folder / f"{sp}_probs.npy", arr, allow_pickle=False)
        with (folder / f"{sp}_ids.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question_id"])
            for qid in ids[sp]:
                w.writerow([qid])

    p7_clean = np.load(folder / "fold7_probs.npy", allow_pickle=False)
    r = float(score_reward(decode_expected_reward(p7_clean), y7).mean())
    manifest = {
        "name": name,
        "shapes": {"fold7": list(p7.shape), "fold8": list(p8.shape), "test": list(pt.shape)},
        "column_order": list(RANKS),
        "probability_rows_sum_to_1_atol": 1e-5,
        "fit_folds": list(range(7)),
        "pure_sgf_no_katago": True,
        "fold9_read_or_featurized": False,
        "fold8_scored": False,
        "fold7_reward_reloaded": r,
        **meta,
    }
    (folder / "contract_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    cache_sub = load_or_build_cache(smoke=args.smoke)
    out_root = (WT_NG / "reports" / "2026" / "11_10" / "ng2_smoke" / "t2_probs_v2") if args.smoke else OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading pure-SGF cache & metadata...", flush=True)
    tr_raw = load_npz(cache_sub / "tr_raw.npz")
    inf_raw = load_npz(cache_sub / "inf_raw.npz")
    tr_dense = np.load(cache_sub / "tr_dense.npy", allow_pickle=False)
    inf_dense = np.load(cache_sub / "inf_dense.npy", allow_pickle=False)
    meta = np.load(cache_sub / "meta.npz", allow_pickle=False)

    tr_pid = meta["tr_pid"].astype(str)
    tr_y = meta["tr_rank"].astype(np.int32)
    inf_split = meta["inf_split"].astype(str)
    inf_qid = meta["inf_qid"].astype(str)

    m7 = inf_split == "fold7"
    m8 = inf_split == "fold8"
    mt = inf_split == "test"
    ids = {"fold7": inf_qid[m7].tolist(), "fold8": inf_qid[m8].tolist(), "test": inf_qid[mt].tolist()}

    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    y7 = np.asarray([RANKS.index(truth[q]["rank"]) for q in ids["fold7"]], dtype=np.int32)
    g7 = np.asarray([truth[q]["player_id"] for q in ids["fold7"]], dtype=str)

    # Compare against prior NG1 baseline on Fold 7 if available
    ng1_p7_path = WT_NG / "t2_probs" / "NG1" / "fold7_probs.npy"
    r_ng1 = score_reward(decode_expected_reward(np.load(ng1_p7_path)), y7) if ng1_p7_path.exists() else None
    ng_bag_path = WT_NG / "t2_probs" / "NG-OBJ-R2" / "NG-BAG" / "fold7_probs.npy"
    r_ngbag = score_reward(decode_expected_reward(np.load(ng_bag_path)), y7) if ng_bag_path.exists() else None

    print(f"      Train bags={tr_raw.shape[0]:,} ({len(np.unique(tr_pid)):,} F0-6 players), dense={tr_dense.shape[1]}, sparse={tr_raw.shape[1]:,}", flush=True)

    # 2. Strict 5-Fold GroupKFold OOF over Folds 0-6 -> tune C & generate OOF Sparse-CORN log-probs
    print("\n[2/5] Running 5-Fold GroupKFold(player_id) OOF tuning for NG2-SPARSE-CORN...", flush=True)
    gkf = list(GroupKFold(n_splits=5).split(np.zeros(len(tr_y)), tr_y, tr_pid))
    c_grid = [0.25, 0.75] if args.smoke else [0.15, 0.35, 0.75, 1.50]
    oof_by_c = {c: np.zeros((len(tr_y), 10), dtype=np.float32) for c in c_grid}

    inf_splits_raw = [inf_raw[m7], inf_raw[m8], inf_raw[mt]]
    inf_splits_dn = [inf_dense[m7], inf_dense[m8], inf_dense[mt]]

    # Prebuild per-fold TF-IDF + chi2 + SVD + Scaled Dense ONCE per fold so all C candidates & models reuse!
    fold_designs = []
    for f_ix, (ftr, fva) in enumerate(gkf):
        xc_tr, xsp_tr, xdn_tr, xsv_tr, ev_comb, ev_sp, ev_dn, ev_sv = build_design_fold(
            tr_raw, tr_dense, tr_y, ftr,
            [tr_raw[fva]], [tr_dense[fva]],
            top_k=10000 if args.smoke else 22000,
            n_svd=32 if args.smoke else 64,
        )
        fold_designs.append((ftr, fva, xc_tr, xsp_tr, xdn_tr, xsv_tr, ev_comb[0], ev_sp[0], ev_dn[0], ev_sv[0]))
        for c_val in c_grid:
            [p_va] = fit_predict_corn_lr(xc_tr, tr_y[ftr], [ev_comb[0]], c_val, SEED + f_ix * 100)
            oof_by_c[c_val][fva] = p_va

    best_c = max(c_grid, key=lambda c: float(score_reward(decode_expected_reward(oof_by_c[c]), tr_y).mean()))
    for c_val in c_grid:
        sc_c = float(score_reward(decode_expected_reward(oof_by_c[c_val]), tr_y).mean())
        print(f"      F0-6 5-Fold GroupKFold OOF C={c_val:.2f}: reward={sc_c:.6f}", flush=True)
    oof_sparse_probs = oof_by_c[best_c]
    tau_corn = fit_scalar_temp(oof_sparse_probs, tr_y)
    print(f"      Selected C={best_c:.2f}, OOF temp tau={tau_corn:.3f}", flush=True)

    # Full F0-6 design & 5-seed player-bootstrapped bag for NG2-SPARSE-CORN
    full_idx = np.arange(len(tr_y))
    xc_full, xsp_full, xdn_full, xsv_full, inf_comb, inf_sp, inf_dn, inf_sv = build_design_fold(
        tr_raw, tr_dense, tr_y, full_idx,
        inf_splits_raw, inf_splits_dn,
        top_k=10000 if args.smoke else 22000,
        n_svd=32 if args.smoke else 64,
    )

    by_p = defaultdict(list)
    for i, p in enumerate(tr_pid):
        by_p[p].append(i)
    players = sorted(by_p)
    n_p = len(players)
    p_map = {p: np.asarray(by_p[p], dtype=np.int64) for p in players}

    bag_corn_7, bag_corn_8, bag_corn_t = [], [], []
    for s_ix, seed in enumerate(SEEDS5[:2] if args.smoke else SEEDS5):
        rng = np.random.default_rng(seed + 10)
        drawn = rng.choice(players, size=n_p, replace=True)
        b_ix = np.concatenate([p_map[p] for p in drawn])
        p7, p8, pt = fit_predict_corn_lr(xc_full[b_ix], tr_y[b_ix], inf_comb, best_c, seed)
        bag_corn_7.append(p7); bag_corn_8.append(p8); bag_corn_t.append(pt)
    p7_c = apply_temp(np.mean(bag_corn_7, axis=0), tau_corn)
    p8_c = apply_temp(np.mean(bag_corn_8, axis=0), tau_corn)
    pt_c = apply_temp(np.mean(bag_corn_t, axis=0), tau_corn)
    rc_s = emit_contract(out_root, "NG2-SPARSE-CORN", p7_c, p8_c, pt_c, ids, y7, {"C": best_c, "tau": tau_corn})
    msg = f"      ==> NG2-SPARSE-CORN Fold7={rc_s:.6f}"
    if r_ng1 is not None:
        md, lo, hi = paired_bootstrap(score_reward(decode_expected_reward(p7_c), y7), r_ng1, g7)
        msg += f" | vs NG1: {md:+.6f} [{lo:+.6f},{hi:+.6f}]"
    if r_ngbag is not None:
        md2, lo2, hi2 = paired_bootstrap(score_reward(decode_expected_reward(p7_c), y7), r_ngbag, g7)
        msg += f" | vs NG-BAG: {md2:+.6f} [{lo2:+.6f},{hi2:+.6f}]"
    print(msg, flush=True)

    # 3. Train NG2-SPARSE-MLP-EMD (5-seed Player-Bootstrapped Residual MLP w/ OrdinalEMDUnimodalLoss, GPU only)
    print("\n[3/5] Training NG2-SPARSE-MLP-EMD (5 seeds OOB-calibrated OrdinalEMD MLP on GPU)...", flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("NG2-SPARSE-MLP-EMD 需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 反向傳播）")
    dev = torch.device("cuda")
    oob_mlp_ps, oob_mlp_ys = [], []
    m7_l, m8_l, mt_l = [], [], []
    epochs = 6 if args.smoke else 16
    for s_ix, seed in enumerate(SEEDS5[:2] if args.smoke else SEEDS5):
        st = time.perf_counter()
        rng = np.random.default_rng(seed + 500)
        torch.manual_seed(seed + 500)
        drawn = rng.choice(players, size=n_p, replace=True)
        in_bag = set(drawn.tolist())
        b_ix = np.concatenate([p_map[p] for p in drawn])
        oob_ix = np.concatenate([p_map[p] for p in players if p not in in_bag])

        model = SparsePlusDenseMLP(xsp_full.shape[1], xdn_full.shape[1], hid=256).to(dev)
        ema = copy.deepcopy(model)
        crit = OrdinalEMDUnimodalLoss().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
        best_oob, best_st = -1.0, None
        bs = 128

        for ep in range(epochs):
            model.train()
            perm = rng.permutation(len(b_ix))
            for st_i in range(0, len(b_ix), bs):
                bi = b_ix[perm[st_i : st_i + bs]]
                xs_b = torch.from_numpy(xsp_full[bi].toarray().astype(np.float32)).to(dev)
                xd_b = torch.from_numpy(xdn_full[bi].astype(np.float32)).to(dev)
                yb = torch.from_numpy(tr_y[bi].astype(np.int64)).to(dev)
                opt.zero_grad()
                loss = crit(model(xs_b, xd_b), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                dec = 0.99 if ep >= 3 else 0.0
                with torch.no_grad():
                    for pe, pc in zip(ema.parameters(), model.parameters()):
                        pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
            sch.step()
            if (ep + 1) % 3 == 0 or ep == epochs - 1:
                po = mlp_predict(ema, xsp_full[oob_ix], xdn_full[oob_ix])
                so = float(score_reward(decode_expected_reward(po), tr_y[oob_ix]).mean())
                if so > best_oob:
                    best_oob = so
                    best_st = {k: v.clone() for k, v in ema.state_dict().items()}

        if best_st is not None:
            ema.load_state_dict(best_st)
        oob_mlp_ps.append(mlp_predict(ema, xsp_full[oob_ix], xdn_full[oob_ix]))
        oob_mlp_ys.append(tr_y[oob_ix])
        p7_m = mlp_predict(ema, inf_sp[0], inf_dn[0])
        p8_m = mlp_predict(ema, inf_sp[1], inf_dn[1])
        pt_m = mlp_predict(ema, inf_sp[2], inf_dn[2])
        m7_l.append(p7_m); m8_l.append(p8_m); mt_l.append(pt_m)
        print(f"      Seed {seed}: OOB={best_oob:.4f}, Fold7={score_reward(decode_expected_reward(p7_m), y7).mean():.6f} ({time.perf_counter()-st:.1f}s)", flush=True)

    tau_mlp = fit_scalar_temp(np.concatenate(oob_mlp_ps), np.concatenate(oob_mlp_ys))
    p7_m_f = apply_temp(np.mean(m7_l, axis=0), tau_mlp)
    p8_m_f = apply_temp(np.mean(m8_l, axis=0), tau_mlp)
    pt_m_f = apply_temp(np.mean(mt_l, axis=0), tau_mlp)
    rm_s = emit_contract(out_root, "NG2-SPARSE-MLP-EMD", p7_m_f, p8_m_f, pt_m_f, ids, y7, {"tau": tau_mlp})
    print(f"      ==> NG2-SPARSE-MLP-EMD (tau={tau_mlp:.3f}) Fold7={rm_s:.6f}", flush=True)

    # Free sparse raw CSR copies after building dense+SVD+OOF-logprob matrix
    oof_logp = np.log(np.clip(oof_sparse_probs, 1e-6, 1.0)).astype(np.float32)
    inf_logp = [np.log(np.clip(arr, 1e-6, 1.0)).astype(np.float32) for arr in (p7_c, p8_c, pt_c)]
    X_tab_full = np.hstack([xdn_full, xsv_full, oof_logp]).astype(np.float32)
    X_tab_inf = [np.hstack([ed, esv, elp]).astype(np.float32) for ed, esv, elp in zip(inf_dn, inf_sv, inf_logp)]
    del tr_raw, inf_raw, xc_full, xsp_full, fold_designs
    gc.collect()

    # 4. Train NG2-TACTICAL-XGB (5-seed Cumulative Ordinal XGBoost on Tactical + M6 + SVD + OOF Logits)
    print(f"\n[4/5] Training NG2-TACTICAL-XGB & NG2-TACTICAL-LGBM on {X_tab_full.shape[1]} pure-SGF tabular features...", flush=True)
    seeds_tree = SEEDS5[:2] if args.smoke else SEEDS5
    x7_l, x8_l, xt_l, oob_xp, oob_xy = [], [], [], [], []
    l7_l, l8_l, lt_l, oob_lp, oob_ly = [], [], [], [], []

    for seed in seeds_tree:
        st = time.perf_counter()
        rng = np.random.default_rng(seed + 800)
        drawn = rng.choice(players, size=n_p, replace=True)
        in_bag = set(drawn.tolist())
        b_ix = np.concatenate([p_map[p] for p in drawn])
        oob_ix = np.concatenate([p_map[p] for p in players if p not in in_bag])

        # XGBoost Unconditional Cumulative Binary (9 heads)
        c_oob_x, c_7_x, c_8_x, c_t_x = [], [], [], []
        c_oob_l, c_7_l, c_8_l, c_t_l = [], [], [], []
        for k in range(9):
            yb_tr = (tr_y[b_ix] > k).astype(np.int32)
            yb_va = (tr_y[oob_ix] > k).astype(np.int32)
            mx = xgb.XGBClassifier(
                n_estimators=180 if args.smoke else 420,
                max_depth=5,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.55,
                reg_alpha=1.0,
                reg_lambda=5.0,
                min_child_weight=15,
                tree_method="hist",
                device="cpu",
                n_jobs=4,
                random_state=seed + k * 13,
                early_stopping_rounds=25,
                eval_metric="logloss",
            )
            mx.fit(X_tab_full[b_ix], yb_tr, eval_set=[(X_tab_full[oob_ix], yb_va)], verbose=False)
            c_oob_x.append(mx.predict_proba(X_tab_full[oob_ix])[:, 1])
            c_7_x.append(mx.predict_proba(X_tab_inf[0])[:, 1])
            c_8_x.append(mx.predict_proba(X_tab_inf[1])[:, 1])
            c_t_x.append(mx.predict_proba(X_tab_inf[2])[:, 1])

            ml = lgb.LGBMClassifier(
                n_estimators=180 if args.smoke else 500,
                num_leaves=23,
                max_depth=6,
                learning_rate=0.04,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.55,
                min_child_samples=35,
                reg_alpha=1.0,
                reg_lambda=5.0,
                n_jobs=4,
                random_state=seed + k * 29,
                verbosity=-1,
            )
            ml.fit(
                X_tab_full[b_ix], yb_tr,
                eval_set=[(X_tab_full[oob_ix], yb_va)],
                callbacks=[lgb.early_stopping(25, verbose=False)],
            )
            c_oob_l.append(ml.predict_proba(X_tab_full[oob_ix])[:, 1])
            c_7_l.append(ml.predict_proba(X_tab_inf[0])[:, 1])
            c_8_l.append(ml.predict_proba(X_tab_inf[1])[:, 1])
            c_t_l.append(ml.predict_proba(X_tab_inf[2])[:, 1])

        oob_xp.append(_cum_uncond_to_probs(c_oob_x)); oob_xy.append(tr_y[oob_ix])
        p7x = _cum_uncond_to_probs(c_7_x); x7_l.append(p7x)
        x8_l.append(_cum_uncond_to_probs(c_8_x)); xt_l.append(_cum_uncond_to_probs(c_t_x))

        oob_lp.append(_cum_uncond_to_probs(c_oob_l)); oob_ly.append(tr_y[oob_ix])
        p7l = _cum_uncond_to_probs(c_7_l); l7_l.append(p7l)
        l8_l.append(_cum_uncond_to_probs(c_8_l)); lt_l.append(_cum_uncond_to_probs(c_t_l))

        print(
            f"      Seed {seed}: XGB7={score_reward(decode_expected_reward(p7x), y7).mean():.6f}, "
            f"LGBM7={score_reward(decode_expected_reward(p7l), y7).mean():.6f} ({time.perf_counter()-st:.1f}s)",
            flush=True,
        )

    tau_x = fit_scalar_temp(np.concatenate(oob_xp), np.concatenate(oob_xy))
    p7_xf = apply_temp(np.mean(x7_l, axis=0), tau_x)
    p8_xf = apply_temp(np.mean(x8_l, axis=0), tau_x)
    pt_xf = apply_temp(np.mean(xt_l, axis=0), tau_x)
    rx_s = emit_contract(out_root, "NG2-TACTICAL-XGB", p7_xf, p8_xf, pt_xf, ids, y7, {"tau": tau_x, "features": X_tab_full.shape[1]})

    tau_l = fit_scalar_temp(np.concatenate(oob_lp), np.concatenate(oob_ly))
    p7_lf = apply_temp(np.mean(l7_l, axis=0), tau_l)
    p8_lf = apply_temp(np.mean(l8_l, axis=0), tau_l)
    pt_lf = apply_temp(np.mean(lt_l, axis=0), tau_l)
    rl_s = emit_contract(out_root, "NG2-TACTICAL-LGBM", p7_lf, p8_lf, pt_lf, ids, y7, {"tau": tau_l, "features": X_tab_full.shape[1]})

    print("\n[5/5] Summary of Pure-SGF NG2-ALIGNED Contracts on Canonical Fold 7 (1,148 Qs):")
    summary = {
        "NG2-SPARSE-CORN": rc_s,
        "NG2-SPARSE-MLP-EMD": rm_s,
        "NG2-TACTICAL-XGB": rx_s,
        "NG2-TACTICAL-LGBM": rl_s,
        "ng1_baseline": float(r_ng1.mean()) if r_ng1 is not None else None,
        "ng_obj_r2_bag_baseline": float(r_ngbag.mean()) if r_ngbag is not None else None,
        "elapsed_s": time.perf_counter() - t0,
    }
    for name, parr in [
        ("NG2-SPARSE-CORN", p7_c),
        ("NG2-SPARSE-MLP-EMD", p7_m_f),
        ("NG2-TACTICAL-XGB", p7_xf),
        ("NG2-TACTICAL-LGBM", p7_lf),
    ]:
        rv = score_reward(decode_expected_reward(parr), y7)
        s = f"  {name:20s}: Fold7={rv.mean():.6f}"
        if r_ngbag is not None:
            md, lo, hi = paired_bootstrap(rv, r_ngbag, g7)
            s += f" | vs NG-BAG: {md:+.6f} [{lo:+.6f},{hi:+.6f}]"
        if r_ng1 is not None:
            md1, lo1, hi1 = paired_bootstrap(rv, r_ng1, g7)
            s += f" | vs NG1: {md1:+.6f} [{lo1:+.6f},{hi1:+.6f}]"
        print(s, flush=True)
    (out_root.parent / "ng2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE in {summary['elapsed_s']:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
