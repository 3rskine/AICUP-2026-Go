#!/usr/bin/env python3
"""Next-gen Task 1 (Go Player Identification) G3 Pipeline:
- Canonical Q13 HD>=2 setup stones + ;B<->;W move swap safety (C2 compliant)
- Non-saturated F0-7 stress simulations (small/variable galleries + 100% size-5 queries + dense clusters)
  alongside standard non-regression official-distribution confirm sims (strictly zero Fold 8/9 leakage)
- Exact R4_frozen and G2_frozen baselines on all simulations
- NEW Orthogonal CPU Signals (Zero KataGo cost):
  1) d4_prefix: D4-canonicalized opening fuseki prefixes (k=2..16, TF-IDF + LLR)
  2) d4_joseki: D4-canonicalized medium-range approach/pincer/2-step joseki sequences (d<=10)
  3) tac24: 24-dim D4-invariant Go board-replay tactical fingerprint (captures, atari,
     saving-atari, crosscuts/multi-group cuts, empty triangles, liberties, ko frequency, 3x3 density)
  4) ZCA/CORAL regularized covariance whitening on style48/tac24/style72 fitted strictly on F0-7 background
  5) Expanded raw F0-7 background (bg595 vs bg200) for IDF, LLR, and ZCA covariance
  6) CSLS hubness normalization + Mutual K-Reciprocal Jaccard Affinity Smoothing + Sinkhorn

Strict CPU-only, WORKERS=3, memory-bounded batch-spill architecture.
"""
from __future__ import annotations

import argparse
import csv
import gc
import gzip
import hashlib
import json
import math
import mmap
import pickle
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
INTACT_TRAIN = Path(r"<WORKSPACE>\AICUP-2026-Go-main-6b4aeb\data\training")
ASSIGN = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\fold_assignment_v1.json")
SPLIT = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2\split_manifest_v1.json")
HANDOFF = Path(r"<WORKSPACE>\NOPE_AICUP\handoff_v2")
OFFICIAL = Path(r"<WORKSPACE>\AICUP-2026-Go-main-6b4aeb\runs\full_candidate_round\task2_official_inference_20261104_180306_TW\task1")
FINAL_R4 = Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\UPLOAD_ME\submission_player_FINAL_r4_20261106.csv")
G2_SUB = ROOT / "runs/full_candidate_round/task1_g2_shape_krecip_20261110/submission_player_G2_shape_krecip.csv"
OUT = ROOT / "runs/full_candidate_round/task1_g3_repertoire_20261111"

WORKERS = 3
SINKHORN_ITERATIONS = 150
REWARD = np.exp(-np.arange(5, dtype=np.float64))

MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
HD_RE_STR = re.compile(r"\bHD\[(\d+)\]")
HD_RE_BYTES = re.compile(rb"\bHD\[(\d+)\]")
SETUP_BLK_RE = re.compile(r"(AB|AW)((?:\[[a-s]{2}\])+)")
COORD_RE = re.compile(r"\[([a-s]{2})\]")

# Official Q13 star-point handicap coordinates (col, row) SGF format
HD_STAR_SGF: dict[int, tuple[str, ...]] = {
    2: ("pd", "dp"),
    3: ("pd", "dp", "dd"),
    4: ("pd", "dp", "dd", "pp"),
    5: ("pd", "dp", "dd", "pp", "jj"),
    6: ("pd", "dp", "dd", "pp", "dj", "pj"),
    7: ("pd", "dp", "dd", "pp", "dj", "pj", "jj"),
    8: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"),
    9: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"),
}

SIM_SPECS = [
    {"id": 1, "name": "sim_stress_vargal_s1", "split": "tuning", "mode": "hard", "gal_min": 20, "gal_max": 60, "sizes": {5: 200, 10: 200}, "seed": 101},
    {"id": 2, "name": "sim_stress_s5_s1", "split": "tuning", "mode": "hard", "gal_min": 35, "gal_max": 35, "sizes": {5: 400}, "seed": 109},
    {"id": 3, "name": "sim_stress_vargal_s2", "split": "confirm", "mode": "hard", "gal_min": 20, "gal_max": 60, "sizes": {5: 200, 10: 200}, "seed": 202},
    {"id": 4, "name": "sim_stress_s5_s2", "split": "confirm", "mode": "hard", "gal_min": 35, "gal_max": 35, "sizes": {5: 400}, "seed": 303},
    {"id": 5, "name": "sim_std_hd_s2", "split": "confirm", "mode": "std_b", "gal_min": 100, "gal_max": 100, "sizes": {5: 100, 10: 100, 15: 100, 20: 100}, "seed": 202},
    {"id": 6, "name": "sim_hard_all_s2", "split": "confirm", "mode": "hard", "gal_min": 100, "gal_max": 100, "sizes": {5: 100, 10: 100, 15: 100, 20: 100}, "seed": 404},
]

R4_FROZEN_WEIGHTS = {"n2": 0.0, "n3": 0.25, "prefix": 0.25, "pair": 0.25, "llr": 0.25}
R4_BETA_EVIDENCE = 0.25
R4_TAU = 0.30
G2_FROZEN_CFG = {"w_r4": 0.2, "w_r8": 0.35, "w_d4": 0.3, "w_style": 0.15, "r8_kind": "r8_tf", "tau": 0.30}

# ==============================================================================
# D4 Symmetry Precomputations, Board Neighborhoods & Style Constants
# ==============================================================================

def _rot_pt(c: int, r: int, t: int) -> tuple[int, int]:
    if t >= 4:
        c = 18 - c
        t -= 4
    if t == 1:
        c, r = 18 - r, c
    elif t == 2:
        c, r = 18 - c, 18 - r
    elif t == 3:
        c, r = r, 18 - c
    return c, r


D4_COORDS: list[list[tuple[int, int]]] = [[_rot_pt(c, r, t) for c in range(19) for r in range(19)] for t in range(8)]
D4_IDX: list[list[int]] = [[c2 * 19 + r2 for (c2, r2) in D4_COORDS[t]] for t in range(8)]

OCTANT_ANCHORS: list[tuple[int, ...]] = []
for _idx in range(361):
    _pts = [D4_COORDS[t][_idx] for t in range(8)]
    _m = min(_pts)
    OCTANT_ANCHORS.append(tuple(t for t, p in enumerate(_pts) if p == _m))

NEI4: list[tuple[int, ...]] = []
DIAG4: list[tuple[int, ...]] = []
NEI8: list[tuple[int, ...]] = []
SQUARES_2X2: list[tuple[tuple[int, int, int], ...]] = []
for _c in range(19):
    for _r in range(19):
        n4 = []
        d4 = []
        for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nc, nr = _c + dc, _r + dr
            if 0 <= nc < 19 and 0 <= nr < 19:
                n4.append(nc * 19 + nr)
        for dc, dr in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nc, nr = _c + dc, _r + dr
            if 0 <= nc < 19 and 0 <= nr < 19:
                d4.append(nc * 19 + nr)
        NEI4.append(tuple(n4))
        DIAG4.append(tuple(d4))
        NEI8.append(tuple(n4 + d4))
        sq = []
        for dc, dr in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            nc, nr = _c + dc, _r + dr
            if 0 <= nc < 19 and 0 <= nr < 19:
                sq.append((nc * 19 + _r, nc * 19 + nr, _c * 19 + nr))
        SQUARES_2X2.append(tuple(sq))

_STAR_PTS = {(3, 3), (3, 15), (15, 3), (15, 15)}
_SANSAN_PTS = {(2, 2), (2, 16), (16, 2), (16, 16)}
_KOMOKU_PTS = {(2, 3), (3, 2), (2, 15), (3, 16), (15, 2), (16, 3), (15, 16), (16, 15)}
_PAL_BIN = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], dtype=np.int32)

BAG_FAMILIES = (
    "r4_n3", "self_n3", "r4_pair", "d4_shape3",
    "r4_n2", "d4_shape2", "self_n2", "context_n1", "r4_prefix",
    "d4_prefix", "d4_joseki",
)
LLR_FAMS = {"r4_n2", "self_n2", "self_n3", "context_n1", "d4_shape2", "d4_shape3", "d4_prefix", "d4_joseki"}


def json_load(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def json_dump(path: Path, value, compressed: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=5) as f:
            json.dump(value, f, separators=(",", ":"))
    else:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def game_hd_str(sgf: str) -> int:
    m = HD_RE_STR.search(sgf[:250])
    return int(m.group(1)) if m else 0


def parse_canonical_sgf_moves(sgf: str, hd: int | None = None):
    """Canonical Q13 SGF parser: returns (hd, ab_idx361, aw_idx361, [(color, xy_lo, pt_or_None, idx361), ...])."""
    if hd is None:
        hd = game_hd_str(sgf)
    m_first = MOVE_RE.search(sgf)
    hdr = sgf[: m_first.start()] if m_first else sgf
    ab_idx: list[int] = []
    aw_idx: list[int] = []
    for prop, body in SETUP_BLK_RE.findall(hdr):
        pts = [((ord(xy[0]) - 97) * 19 + (ord(xy[1]) - 97)) for xy in COORD_RE.findall(body)]
        if prop == "AB":
            ab_idx.extend(pts)
        else:
            aw_idx.extend(pts)

    need_swap = hd >= 2 and len(ab_idx) == 0
    if need_swap and hd in HD_STAR_SGF:
        ab_idx = [((ord(xy[0]) - 97) * 19 + (ord(xy[1]) - 97)) for xy in HD_STAR_SGF[hd]]

    raw_moves = MOVE_RE.findall(sgf)
    moves = []
    for c_ch, xy in raw_moves:
        c_up = c_ch.upper()
        if need_swap:
            c_up = "W" if c_up == "B" else "B"
        xy_lo = xy.lower()
        if len(xy_lo) == 2 and "a" <= xy_lo[0] <= "s" and "a" <= xy_lo[1] <= "s":
            c = ord(xy_lo[0]) - 97
            r = ord(xy_lo[1]) - 97
            moves.append((c_up, xy_lo, (c, r), c * 19 + r))
        else:
            moves.append((c_up, xy_lo, None, -1))
    return hd, ab_idx, aw_idx, moves


# ==============================================================================
# Style-48 + Fast Board-Replay Tactical-24 = Style-72
# ==============================================================================

def _side_feats_d4(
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
    c_int, r_int = coords[:, 0], coords[:, 1]
    cols, rows = c_int.astype(np.float32), r_int.astype(np.float32)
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
        sc5, sr5 = float(np.std(cols[:k5]) / 18.0), float(np.std(rows[:k5]) / 18.0)
        v[11], v[12] = (sc5, sr5) if sc5 <= sr5 else (sr5, sc5)

    v[13] = float(np.mean(edges <= 1.5))
    v[14] = float(np.mean((edges > 1.5) & (edges <= 2.5)))
    v[15] = float(np.mean((edges > 2.5) & (edges <= 3.5)))
    v[16] = float(np.mean(edges > 3.5))
    v[17] = float(np.mean(edges) / 9.0)
    v[18] = float(np.std(edges) / 9.0) if n > 1 else 0.0
    dc = abs(float(np.mean(cols)) - 9.0) / 9.0
    dr = abs(float(np.mean(rows)) - 9.0) / 9.0
    v[19], v[20] = (dc, dr) if dc <= dr else (dr, dc)
    sc = float(np.std(cols) / 18.0) if n > 1 else 0.0
    sr = float(np.std(rows) / 18.0) if n > 1 else 0.0
    v[21], v[22] = (sc, sr) if sc <= sr else (sr, sc)
    ac = float(abs(np.mean(cols < 9.0) - np.mean(cols > 9.0)))
    ar = float(abs(np.mean(rows < 9.0) - np.mean(rows > 9.0)))
    v[23], v[24] = (ac, ar) if ac <= ar else (ar, ac)

    q_vals = sorted((
        float(np.mean((cols < 9.0) & (rows < 9.0))),
        float(np.mean((cols > 9.0) & (rows < 9.0))),
        float(np.mean((cols < 9.0) & (rows > 9.0))),
        float(np.mean((cols > 9.0) & (rows > 9.0))),
    ))
    v[25], v[26], v[27], v[28] = q_vals

    pc = np.bincount(c_int, minlength=19).astype(np.float64) / n
    pc = pc[pc > 0]
    hc = float(-np.sum(pc * np.log2(pc)) / np.log2(19))
    pr = np.bincount(r_int, minlength=19).astype(np.float64) / n
    pr = pr[pr > 0]
    hr = float(-np.sum(pr * np.log2(pr)) / np.log2(19))
    v[29], v[30] = (hc, hr) if hc <= hr else (hr, hc)
    zone = _PAL_BIN[c_int] * 5 + _PAL_BIN[r_int]
    pz = np.bincount(zone, minlength=25).astype(np.float64) / n
    pz = pz[pz > 0]
    v[31] = float(-np.sum(pz * np.log2(pz)) / np.log2(25))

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

    return np.nan_to_num(v, nan=0.0, posinf=3.0, neginf=-3.0)


def _board_replay_tac24(
    ab_idx: list[int],
    aw_idx: list[int],
    moves: list[tuple[str, str, tuple[int, int] | None, int]],
    target_color: str,
) -> np.ndarray:
    """24-dim strictly D4-invariant tactical fingerprint via exact flat-array Go board replay."""
    v = np.zeros(24, dtype=np.float32)
    board = [0] * 361  # 0=empty, 1=B, 2=W
    stone_group = [-1] * 361
    groups: dict[int, set[int]] = {}
    group_libs: dict[int, set[int]] = {}
    next_gid = 0
    tc_num = 1 if target_color.upper() == "B" else 2

    def _put_setup(pts_idx: list[int], col: int):
        nonlocal next_gid
        for p in pts_idx:
            if board[p] != 0:
                continue
            board[p] = col
            adj_f = set()
            empty_4 = set()
            for nb in NEI4[p]:
                bc = board[nb]
                if bc == 0:
                    empty_4.add(nb)
                else:
                    ng = stone_group[nb]
                    if ng >= 0:
                        group_libs[ng].discard(p)
                        if bc == col:
                            adj_f.add(ng)
            ms = {p}
            ml = empty_4
            for fg in adj_f:
                ms |= groups.pop(fg)
                ml |= group_libs.pop(fg)
            ml.discard(p)
            gid = next_gid
            next_gid += 1
            groups[gid] = ms
            group_libs[gid] = ml
            for s in ms:
                stone_group[s] = gid

    _put_setup(ab_idx, 1)
    _put_setup(aw_idx, 2)

    n_own = 0
    n_passes = 0
    cap_moves = 0
    cap_stones_tot = 0
    multi_cap = 0
    atari_give = 0
    save_atari = 0
    contact_attach = 0
    cut_cross = 0
    solid_fight = 0
    diag_fight = 0
    empty_tri = 0
    ko_plays = 0
    lib12 = 0
    lib3 = 0
    lib4p = 0
    lib_sum = 0
    grp_size_sum = 0
    nei8_sum = 0
    open_contact = open_n = 0
    mid_contact = mid_n = 0
    end_tactical = end_n = 0
    first_cap_ply = -1.0

    last_cap_pt = -1
    tot_board_moves = 0

    for ply, (c_up, _, _, p) in enumerate(moves):
        col = 1 if c_up == "B" else 2
        is_own = col == tc_num
        if p < 0:
            last_cap_pt = -1
            if is_own:
                n_passes += 1
            continue
        if board[p] != 0:
            last_cap_pt = -1
            continue

        tot_board_moves += 1
        adj_f = set()
        adj_e = set()
        empty_4 = set()
        n_own4 = n_opp4 = 0
        for nb in NEI4[p]:
            bc = board[nb]
            if bc == 0:
                empty_4.add(nb)
            elif bc == col:
                n_own4 += 1
                adj_f.add(stone_group[nb])
            else:
                n_opp4 += 1
                adj_e.add(stone_group[nb])

        # Suicide legality guard
        cap_will_happen = any(len(group_libs[eg]) == 1 for eg in adj_e)
        if not empty_4 and not cap_will_happen and all(len(group_libs[fg]) <= 1 for fg in adj_f):
            last_cap_pt = -1
            continue

        if is_own:
            n_own += 1
            pre_save = any(len(group_libs[fg]) == 1 for fg in adj_f)
            if pre_save:
                save_atari += 1
            if ko_plays >= 0 and last_cap_pt == p:
                ko_plays += 1
            n_own8 = n_own4
            n_opp8 = n_opp4
            for dg in DIAG4[p]:
                bc = board[dg]
                if bc == col:
                    n_own8 += 1
                elif bc != 0:
                    n_opp8 += 1
            nei8_sum += n_own8 + n_opp8
            if n_own4 == 0 and n_opp4 >= 1:
                contact_attach += 1
            if len(adj_e) >= 2:
                cut_cross += 1
            if n_own4 >= 2 and n_opp4 >= 1:
                solid_fight += 1
            if (n_own8 - n_own4) >= 1 and (n_opp8 - n_opp4) >= 1:
                diag_fight += 1
            for o1, d12, o2 in SQUARES_2X2[p]:
                c1, cd, c2 = board[o1], board[d12], board[o2]
                if (c1 == col and c2 == col and cd == 0) or (c1 == col and cd == col and c2 == 0) or (c2 == col and cd == col and c1 == 0):
                    empty_tri += 1
                    break
            if ply < 40:
                open_n += 1
                if n_opp4 >= 1:
                    open_contact += 1
            elif ply < 140:
                mid_n += 1
                if n_opp4 >= 1:
                    mid_contact += 1
            else:
                end_n += 1

        # Mutate board
        board[p] = col
        for g in adj_f:
            group_libs[g].discard(p)
        for g in adj_e:
            group_libs[g].discard(p)

        cap_stones: list[int] = []
        for eg in adj_e:
            if len(group_libs[eg]) == 0:
                sts = groups.pop(eg)
                del group_libs[eg]
                cap_stones.extend(sts)
        if cap_stones:
            if first_cap_ply < 0:
                first_cap_ply = float(ply)
            for s in cap_stones:
                board[s] = 0
                stone_group[s] = -1
            for s in cap_stones:
                for nb in NEI4[s]:
                    ng = stone_group[nb]
                    if ng >= 0:
                        group_libs[ng].add(s)

        ms = {p}
        ml = {nb for nb in NEI4[p] if board[nb] == 0}
        for fg in adj_f:
            ms |= groups.pop(fg)
            ml |= group_libs.pop(fg)
        ml.discard(p)
        gid = next_gid
        next_gid += 1
        groups[gid] = ms
        group_libs[gid] = ml
        for s in ms:
            stone_group[s] = gid

        n_caps = len(cap_stones)
        n_libs = len(ml)
        last_cap_pt = cap_stones[0] if (n_caps == 1 and len(ms) == 1 and n_libs == 1) else -1

        if is_own:
            did_at = False
            for eg in adj_e:
                if eg in group_libs and len(group_libs[eg]) == 1:
                    did_at = True
                    break
            if did_at:
                atari_give += 1
            if n_caps > 0:
                cap_moves += 1
                cap_stones_tot += n_caps
                if n_caps >= 2:
                    multi_cap += 1
            if ply >= 140 and (n_caps > 0 or did_at):
                end_tactical += 1
            if n_libs <= 2:
                lib12 += 1
            elif n_libs == 3:
                lib3 += 1
            else:
                lib4p += 1
            lib_sum += min(n_libs, 12)
            grp_size_sum += min(len(ms), 25)

    if n_own == 0:
        return v

    inv = 1.0 / float(n_own)
    v[0] = cap_moves * inv
    v[1] = min(cap_stones_tot * inv, 2.0)
    v[2] = multi_cap * inv
    v[3] = atari_give * inv
    v[4] = save_atari * inv
    v[5] = lib12 * inv
    v[6] = lib3 * inv
    v[7] = lib4p * inv
    v[8] = (lib_sum * inv) / 12.0
    v[9] = (grp_size_sum * inv) / 25.0
    v[10] = contact_attach * inv
    v[11] = cut_cross * inv
    v[12] = solid_fight * inv
    v[13] = diag_fight * inv
    v[14] = empty_tri * inv
    v[15] = ko_plays * inv
    v[16] = open_contact / max(open_n, 1)
    v[17] = mid_contact / max(mid_n, 1)
    v[18] = end_tactical / max(end_n, 1)
    v[19] = (nei8_sum * inv) / 8.0
    v[20] = (first_cap_ply / max(len(moves), 1)) if first_cap_ply >= 0 else 1.0
    v[21] = min(n_passes / max(n_own + n_passes, 1), 1.0)
    v[22] = min(len(moves) / 300.0, 1.5)
    v[23] = float(len(groups)) / 80.0
    return np.nan_to_num(v, nan=0.0, posinf=2.0, neginf=-2.0)


def _canon_indices(idxs: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    ts = OCTANT_ANCHORS[idxs[0]]
    if len(ts) == 1:
        tbl = D4_COORDS[ts[0]]
        return tuple(tbl[ix] for ix in idxs)
    best = None
    for t in ts:
        tbl = D4_COORDS[t]
        cand = tuple(tbl[ix] for ix in idxs)
        if best is None or cand < best:
            best = cand
    return best


def extract_game_features_g3(sgf: str, target_color: str = "B", hd: int | None = None):
    """Extract all G2 + G3 token bags and 72-dim D4-invariant style+tactical vector in 1 pass."""
    hd, ab_idx, aw_idx, moves = parse_canonical_sgf_moves(sgf, hd)
    tc = target_color.upper()

    onboard: list[tuple[str, int, int]] = []
    my_pts: list[tuple[int, int]] = []
    my_resp: list[int] = []
    own_indices: list[int] = []
    valid_prefix_seq: list[tuple[int, int]] = []  # (0=B, 1=W, idx361)

    prev_col = None
    prev_pt = None
    for i, (c_up, _, pt, idx361) in enumerate(moves):
        if pt is not None:
            onboard.append((c_up, pt[0], pt[1]))
            if len(valid_prefix_seq) < 16:
                valid_prefix_seq.append((0 if c_up == "B" else 1, idx361))
            if c_up == tc:
                my_pts.append(pt)
                if prev_col is not None and prev_col != tc and prev_pt is not None:
                    my_resp.append(abs(pt[0] - prev_pt[0]) + abs(pt[1] - prev_pt[1]))
            prev_col = c_up
            prev_pt = pt
        else:
            prev_col = c_up
            prev_pt = None
        if c_up == tc:
            own_indices.append(i)

    total_all = len(onboard)
    cut = (2 * total_all) // 3
    my_end = [(c, r) for ch, c, r in onboard[cut:] if ch == tc]
    s48 = _side_feats_d4(my_pts, total_all, my_resp, my_end)
    t24 = _board_replay_tac24(ab_idx, aw_idx, moves, tc)
    s72 = np.concatenate([s48, t24]).astype(np.float32)

    bags = {k: Counter() for k in BAG_FAMILIES}

    # 1. Raw opening prefix tokens (matches r4_prefix verbatim when hd<=1; canonical moves when hd>=2)
    n_moves = len(moves)
    for k in range(2, min(21, n_moves + 1)):
        bags["r4_prefix"][f"p{k}|" + "/".join(f"{moves[q][0]}:{moves[q][1]}" for q in range(k))] += 1

    # 2. NEW d4_prefix: exact incremental lexicographical D4 minimization over first k valid moves (k=2..16)
    if len(valid_prefix_seq) >= 2:
        active_ts = list(range(8))
        canon_parts = []
        for idx_step, (cb, idx361) in enumerate(valid_prefix_seq):
            best_pair = min((cb, D4_COORDS[t][idx361]) for t in active_ts)
            active_ts = [t for t in active_ts if (cb, D4_COORDS[t][idx361]) == best_pair]
            bc, (cc, rr) = best_pair
            canon_parts.append(f"{bc}{chr(97 + cc)}{chr(97 + rr)}")
            k = idx_step + 1
            if k >= 2:
                bags["d4_prefix"][f"dp{k}|" + "".join(canon_parts)] += 1

    # 3. self_n2, self_n3
    own_seqs = [moves[i][1] for i in own_indices]
    for j in range(len(own_indices)):
        if j >= 1:
            bags["self_n2"][f"self2|{own_seqs[j-1]}/{own_seqs[j]}"] += 1
        if j >= 2:
            bags["self_n3"][f"self3|{own_seqs[j-2]}/{own_seqs[j-1]}/{own_seqs[j]}"] += 1

    # 4. r4_n2, r4_n3, r4_pair, context_n1, d4_shape2, and d4_joseki (wide d<=9 local opponent->own)
    r4_replies = []
    sh_replies = []
    jos_replies = []
    for j, i in enumerate(own_indices):
        if i < 1:
            continue
        opp_xy = moves[i - 1][1]
        opp_pt = moves[i - 1][2]
        opp_idx = moves[i - 1][3]
        own_xy = moves[i][1]
        own_pt = moves[i][2]
        own_idx = moves[i][3]

        bags["context_n1"][f"ctx1|o={opp_xy}|s={own_seqs[j]}"] += 1
        if j >= 1:
            bags["r4_n2"][f"n2|o={opp_xy}|b={own_seqs[j-1]}/{own_seqs[j]}"] += 1
        if j >= 2:
            bags["r4_n3"][f"n3|o={opp_xy}|b={own_seqs[j-2]}/{own_seqs[j-1]}/{own_seqs[j]}"] += 1
        bags["r4_pair"][f"reply|o={opp_xy}|b={own_xy}"] += 1
        r4_replies.append((opp_pt, own_pt, opp_xy, own_xy))

        if opp_idx >= 0 and own_idx >= 0:
            ts = OCTANT_ANCHORS[opp_idx]
            if len(ts) == 1:
                t0 = ts[0]
                e1, e2 = D4_COORDS[t0][opp_idx]
                c1, r1 = D4_COORDS[t0][own_idx]
            else:
                e1, e2 = D4_COORDS[ts[0]][opp_idx]
                c1, r1 = min(D4_COORDS[t][own_idx] for t in ts)
            dc, dr = c1 - e1, r1 - e2
            d = abs(dc) + abs(dr)
            if d <= 5:
                bags["d4_shape2"][f"s1|{e1},{e2}:{dr},{dc}"] += 1
                sh_replies.append((opp_pt, own_pt, opp_idx, own_idx, True))
            else:
                sec = int(math.floor(((math.atan2(dr, dc) + math.pi) / (2.0 * math.pi)) * 8.0 + 0.5)) % 8
                db = 0 if d <= 9 else (1 if d <= 14 else 2)
                bags["d4_shape2"][f"s1|{e1},{e2}:JUMP_{sec}_{db}"] += 1
                sh_replies.append((opp_pt, own_pt, opp_idx, own_idx, False))

            # Wide joseki approach/pincer/extension exact relative vectors for d<=10 in outer belt (min<=6)
            if d <= 10 and min(e1, 18 - e1, e2, 18 - e2) <= 6:
                bags["d4_joseki"][f"j1|{e1},{e2}:{dr},{dc}"] += 1
                jos_replies.append((opp_pt, own_pt, opp_idx, own_idx, True))
            else:
                jos_replies.append((opp_pt, own_pt, opp_idx, own_idx, False))

    for prev, cur in zip(r4_replies, r4_replies[1:]):
        if prev[0] is not None and prev[1] is not None and cur[0] is not None and cur[1] is not None:
            if (
                abs(prev[0][0] - cur[0][0]) + abs(prev[0][1] - cur[0][1]) <= 5
                and abs(prev[1][0] - cur[1][0]) + abs(prev[1][1] - cur[1][1]) <= 5
            ):
                bags["r4_pair"][f"local_pair|o={prev[2]}|b={prev[3]}|o2={cur[2]}|b2={cur[3]}"] += 1

    # D4-canonicalized 2-step & 3-step local tactile shape sequences (d<=6 -> d4_shape2/3; d<=9 -> d4_joseki)
    for k in range(1, len(sh_replies)):
        op0, ow0, oi0, wi0, loc0 = sh_replies[k - 1]
        op1, ow1, oi1, wi1, loc1 = sh_replies[k]
        d_own = abs(ow1[0] - ow0[0]) + abs(ow1[1] - ow0[1])
        d_bridge = abs(op1[0] - ow0[0]) + abs(op1[1] - ow0[1])
        if loc0 and loc1 and d_own <= 6 and d_bridge <= 6:
            pts = _canon_indices((oi0, wi0, oi1, wi1))
            ax, ay = min(pts[0][0], 5), min(pts[0][1], 6)
            p0x, p0y = pts[0]
            bags["d4_shape2"][f"s2|{ax},{ay}|{pts[1][0]-p0x},{pts[1][1]-p0y}|{pts[2][0]-p0x},{pts[2][1]-p0y}|{pts[3][0]-p0x},{pts[3][1]-p0y}"] += 1
        elif d_own <= 6:
            pts = _canon_indices((wi0, wi1))
            ax, ay = min(pts[0][0], 5), min(pts[0][1], 6)
            p0x, p0y = pts[0]
            bags["d4_shape2"][f"o2|{ax},{ay}|{pts[1][0]-p0x},{pts[1][1]-p0y}"] += 1

        # Wide joseki 2-step (6 < max(d)<=9)
        _, _, _, _, jl0 = jos_replies[k - 1]
        _, _, _, _, jl1 = jos_replies[k]
        if jl0 and jl1 and d_own <= 9 and d_bridge <= 9:
            pts = _canon_indices((oi0, wi0, oi1, wi1))
            ax, ay = min(pts[0][0], 5), min(pts[0][1], 6)
            p0x, p0y = pts[0]
            bags["d4_joseki"][f"j2|{ax},{ay}|{pts[1][0]-p0x},{pts[1][1]-p0y}|{pts[2][0]-p0x},{pts[2][1]-p0y}|{pts[3][0]-p0x},{pts[3][1]-p0y}"] += 1

    for k in range(2, len(sh_replies)):
        op0, ow0, oi0, wi0, loc0 = sh_replies[k - 2]
        op1, ow1, oi1, wi1, loc1 = sh_replies[k - 1]
        op2, ow2, oi2, wi2, loc2 = sh_replies[k]
        if (
            abs(ow1[0] - ow0[0]) + abs(ow1[1] - ow0[1]) <= 6
            and abs(ow2[0] - ow1[0]) + abs(ow2[1] - ow1[1]) <= 6
        ):
            pts_o = _canon_indices((wi0, wi1, wi2))
            ax, ay = min(pts_o[0][0], 5), min(pts_o[0][1], 6)
            p0x, p0y = pts_o[0]
            bags["d4_shape3"][f"o3|{ax},{ay}|{pts_o[1][0]-p0x},{pts_o[1][1]-p0y}|{pts_o[2][0]-p0x},{pts_o[2][1]-p0y}"] += 1
            if (
                loc0 and loc1 and loc2
                and (abs(op1[0] - ow0[0]) + abs(op1[1] - ow0[1]) <= 6)
                and (abs(op2[0] - ow1[0]) + abs(op2[1] - ow1[1]) <= 6)
            ):
                pts = _canon_indices((oi0, wi0, oi1, wi1, oi2, wi2))
                ax, ay = min(pts[0][0], 5), min(pts[0][1], 6)
                p0x, p0y = pts[0]
                bags["d4_shape3"][
                    f"s3|{ax},{ay}|{pts[1][0]-p0x},{pts[1][1]-p0y}|{pts[2][0]-p0x},{pts[2][1]-p0y}"
                    f"|{pts[3][0]-p0x},{pts[3][1]-p0y}|{pts[4][0]-p0x},{pts[4][1]-p0y}|{pts[5][0]-p0x},{pts[5][1]-p0y}"
                ] += 1

    return bags, s72, hd


def _extract_worker(task):
    key, sgf, color, hd = task
    bags, s72, actual_hd = extract_game_features_g3(sgf, color, hd)
    return key, bags, s72, actual_hd


# ==============================================================================
# Strict Fold 0-7 Data Loader & Non-Saturated Stress Simulation Builder
# ==============================================================================

def _scan_meta_file(task):
    path, f07_set, f8_set, f9_set = task
    counts = Counter()
    hd_counts = Counter()
    ranks = {}
    f8_skipped = f9_skipped = total_rows = 0
    with open(path, "rb") as fh:
        size = fh.seek(0, 2)
        if not size:
            return {"counts": counts, "hd_counts": hd_counts, "ranks": ranks, "f8": 0, "f9": 0, "rows": 0}
        fh.seek(0)
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            header_end = mm.find(b"\n")
            header = next(csv.reader([mm[:header_end].decode("utf-8-sig").rstrip("\r")]))
            if header != ["player_id", "game_id", "rank", "color", "sgf_content"]:
                raise RuntimeError(f"Unexpected header in {path}: {header}")
            pos = header_end + 1
            while pos < size:
                end = mm.find(b"\n", pos)
                if end < 0:
                    end = size
                c1 = mm.find(b",", pos, end)
                c2 = mm.find(b",", c1 + 1, end)
                c3 = mm.find(b",", c2 + 1, end)
                c4 = mm.find(b",", c3 + 1, end)
                pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                total_rows += 1
                if pid in f9_set:
                    f9_skipped += 1
                elif pid in f8_set:
                    f8_skipped += 1
                elif pid in f07_set:
                    color = mm[c3 + 1:c4].decode("utf-8").strip().strip('"').upper()
                    ranks[pid] = mm[c2 + 1:c3].decode("utf-8").strip().strip('"')
                    if color == "B":
                        m = HD_RE_BYTES.search(mm[c4 + 1:min(end, c4 + 120)])
                        hd = int(m.group(1)) if m else 0
                        hd_counts[hd] += 1
                        if hd <= 1:
                            counts[pid] += 1
                pos = end + 1
    return {"path": path.name, "counts": counts, "hd_counts": hd_counts, "ranks": ranks, "f8": f8_skipped, "f9": f9_skipped, "rows": total_rows}


def _read_selected_f07_file(task):
    path, selected_set, f8_set, f9_set = task
    records = defaultdict(list)
    f8_skipped = f9_skipped = 0
    with open(path, "rb") as fh:
        size = fh.seek(0, 2)
        if not size:
            return records, 0, 0
        fh.seek(0)
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            header_end = mm.find(b"\n")
            pos = header_end + 1
            while pos < size:
                end = mm.find(b"\n", pos)
                if end < 0:
                    end = size
                c1 = mm.find(b",", pos, end)
                c2 = mm.find(b",", c1 + 1, end)
                c3 = mm.find(b",", c2 + 1, end)
                c4 = mm.find(b",", c3 + 1, end)
                pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                if pid in f9_set:
                    f9_skipped += 1
                elif pid in f8_set:
                    f8_skipped += 1
                elif pid in selected_set:
                    color = mm[c3 + 1:c4].decode("utf-8").strip().strip('"').upper()
                    if color == "B":
                        m = HD_RE_BYTES.search(mm[c4 + 1:min(end, c4 + 120)])
                        hd = int(m.group(1)) if m else 0
                        if hd <= 1:
                            row = next(csv.reader([mm[pos:end].decode("utf-8")]))
                            records[pid].append({"game_id": str(row[1]), "sgf_content": row[4], "color": "B", "hd": hd})
                pos = end + 1
    return dict(records), f8_skipped, f9_skipped


def _compute_pairwise_style_sim(player_ids: list[str], by_player: dict[str, list[dict]], seed: int) -> np.ndarray:
    docs = []
    for pid in player_ids:
        gs = by_player[pid]
        if len(gs) > 100:
            rng = random.Random(int(hashlib.sha256(f"prof:{seed}:{pid}".encode()).hexdigest()[:16], 16))
            gs = rng.sample(gs, 100)
        bag = Counter()
        for g in gs:
            moves = MOVE_RE.findall(g["sgf_content"])
            own = [i for i, (c, _) in enumerate(moves) if c.upper() == "B"]
            for j, i in enumerate(own):
                if i < 1 or j < 1:
                    continue
                bag[f"{moves[i-1][1].lower()}|{moves[own[j-1]][1].lower()}/{moves[i][1].lower()}"] += 1
        docs.append(dict(bag))
    vec = DictVectorizer(dtype=np.float32)
    X = TfidfTransformer(sublinear_tf=True, norm="l2").fit_transform(vec.fit_transform(docs))
    sim = (X @ X.T).toarray().astype(np.float64)
    np.fill_diagonal(sim, -np.inf)
    return sim


def build_simulations(args):
    t0 = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    assign = json.loads(args.assignment.read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    f07_map = {str(p): int(f) for p, f in assign["train_player_fold"].items()}
    f07_set = {p for p, f in f07_map.items() if 0 <= f <= 7}
    f8_set = set(map(str, split["inner_val_players"]))
    f9_set = set(map(str, split["outer_holdout_players"]))
    if f07_set & f8_set or f07_set & f9_set or f8_set & f9_set:
        raise RuntimeError("Data split integrity violation across Fold 0-7 / 8 / 9")

    files = sorted(args.training.glob("train_*.csv"))
    print(f"[build] Scanning intact metadata across {len(files)} CSVs (Folds 0-7 only)...", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        parts = list(pool.map(_scan_meta_file, [(p, f07_set, f8_set, f9_set) for p in files]))

    counts = Counter()
    hd_counts = Counter()
    ranks = {}
    f8_meta = f9_meta = total_rows = 0
    for part in parts:
        counts.update(part["counts"])
        hd_counts.update(part["hd_counts"])
        ranks.update(part["ranks"])
        f8_meta += part["f8"]
        f9_meta += part["f9"]
        total_rows += part["rows"]

    eligible = sorted(p for p, n in counts.items() if n >= 120)
    print(
        f"[build] Scanned {total_rows} rows in {time.perf_counter()-t0:.1f}s "
        f"(skipped f8={f8_meta}, f9={f9_meta}, f8/9_sgf_bytes_decoded=0). Eligible F0-7 B HD<=1 (>=120): {len(eligible)}",
        flush=True,
    )
    master_rng = random.Random(20261110)
    perm = eligible.copy()
    master_rng.shuffle(perm)
    half_a = sorted(perm[: len(perm) // 2])
    half_b = sorted(perm[len(perm) // 2 :])

    eligible_set = set(eligible)
    print(f"[build] Loading Black HD<=1 SGFs for {len(eligible_set)} F0-7 eligible players...", flush=True)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rec_parts = list(pool.map(_read_selected_f07_file, [(p, eligible_set, f8_set, f9_set) for p in files]))

    by_player: dict[str, list[dict]] = defaultdict(list)
    f8_sgf_skip = f9_sgf_skip = 0
    for rec_map, s8, s9 in rec_parts:
        f8_sgf_skip += s8
        f9_sgf_skip += s9
        for pid, gs in rec_map.items():
            by_player[pid].extend(gs)
    for pid in eligible:
        by_player[pid].sort(key=lambda g: (g["game_id"], hashlib.sha256(g["sgf_content"].encode("utf-8")).digest()))
    del rec_parts
    gc.collect()

    print("[build] Computing F0-7 style-density matrix for hard/stress pool construction...", flush=True)
    style_sim_all = _compute_pairwise_style_sim(eligible, by_player, seed=20261110)
    elig_ix = {p: i for i, p in enumerate(eligible)}

    sim_manifests = []
    for spec in SIM_SPECS:
        si = spec["id"]
        name = spec["name"]
        seed = spec["seed"]
        rng = random.Random(seed + si * 17)

        if spec["mode"] == "std_b":
            cand_players = sorted(rng.sample(half_b, 400))
            bg_players = sorted(rng.sample(half_a, 200))
            hardness_meta = {"selection": "random 400 from half_b"}
        elif spec["mode"] == "hard":
            sub_750 = sorted(rng.sample(eligible, 750))
            sub_idx = [elig_ix[p] for p in sub_750]
            sub_sim = style_sim_all[np.ix_(sub_idx, sub_idx)]
            dens = np.partition(sub_sim, -20, axis=1)[:, -20:].mean(axis=1)
            chosen_local = sorted(range(750), key=lambda k: (-float(dens[k]), sub_750[k]))[:400]
            cand_players = sorted(sub_750[k] for k in chosen_local)
            rem_pool = sorted(set(eligible) - set(cand_players))
            bg_players = sorted(rng.sample(rem_pool, 200))
            hardness_meta = {"selection": "top-400 dense style cluster from seeded 750-player F0-7 subpool"}
        else:
            raise ValueError(spec)

        size_list = []
        for sz, cnt in sorted(spec["sizes"].items()):
            size_list.extend([sz] * cnt)
        rng.shuffle(size_list)

        player_order = cand_players.copy()
        rng.shuffle(player_order)
        size_by_p = dict(zip(player_order, size_list))

        candidates = {}
        questions = []
        truth = {}
        cand_player_map = {}
        seen_hashes = set()
        cand_hd1 = q_hd1 = bg_hd1 = 0
        cand_tot = q_tot = bg_tot = 0

        for ix, pid in enumerate(player_order, 1):
            gs = by_player[pid].copy()
            g_rng = random.Random(int(hashlib.sha256(f"g3:{name}:{seed}:{pid}".encode()).hexdigest()[:16], 16))
            g_rng.shuffle(gs)
            gal_sz = g_rng.randint(spec["gal_min"], spec["gal_max"]) if spec["gal_min"] < spec["gal_max"] else spec["gal_max"]
            qsz = size_by_p[pid]
            gallery = gs[:gal_sz]
            qgames = gs[gal_sz : gal_sz + qsz]
            for g in gallery + qgames:
                h = hashlib.sha256(g["sgf_content"].encode("utf-8")).digest()
                if h in seen_hashes:
                    raise RuntimeError(f"Duplicate SGF in {name}")
                seen_hashes.add(h)
            cid = f"s{si}_c{ix:04d}"
            qid = f"s{si}_q{ix:04d}"
            candidates[cid] = [{"game_id": g["game_id"], "sgf_content": g["sgf_content"], "color": "B", "hd": g["hd"]} for g in gallery]
            questions.append({"question_id": qid, "query_size": qsz, "games": [{"game_id": g["game_id"], "sgf_content": g["sgf_content"], "color": "B", "hd": g["hd"]} for g in qgames]})
            truth[qid] = cid
            cand_player_map[cid] = pid
            cand_hd1 += sum(g["hd"] == 1 for g in gallery)
            cand_tot += len(gallery)
            q_hd1 += sum(g["hd"] == 1 for g in qgames)
            q_tot += len(qgames)

        questions.sort(key=lambda x: x["question_id"])
        truth = {q["question_id"]: truth[q["question_id"]] for q in questions}

        bg_dict, bg_player_map = {}, {}
        for i, pid in enumerate(bg_players, 1):
            gs = by_player[pid].copy()
            b_rng = random.Random(int(hashlib.sha256(f"bg:{name}:{seed}:{pid}".encode()).hexdigest()[:16], 16))
            b_rng.shuffle(gs)
            chosen_bg = gs[:100]
            bid = f"bg_{i:04d}"
            bg_dict[bid] = [{"game_id": g["game_id"], "sgf_content": g["sgf_content"], "color": "B", "hd": g["hd"]} for g in chosen_bg]
            bg_player_map[bid] = pid
            bg_hd1 += sum(g["hd"] == 1 for g in chosen_bg)
            bg_tot += len(chosen_bg)

        rem_all = sorted(set(eligible) - set(cand_players) - set(bg_players))
        bg_ext_players = sorted(rng.sample(rem_all, min(395, len(rem_all))))
        bg_ext_dict, bg_ext_player_map = {}, {}
        for i, pid in enumerate(bg_ext_players, 1):
            gs = by_player[pid].copy()
            b_rng = random.Random(int(hashlib.sha256(f"bgx:{name}:{seed}:{pid}".encode()).hexdigest()[:16], 16))
            b_rng.shuffle(gs)
            chosen_bg = gs[:100]
            bid = f"bgx_{i:04d}"
            bg_ext_dict[bid] = [{"game_id": g["game_id"], "sgf_content": g["sgf_content"], "color": "B", "hd": g["hd"]} for g in chosen_bg]
            bg_ext_player_map[bid] = pid

        sim_dir = out / name
        json_dump(sim_dir / "candidates.json.gz", candidates, compressed=True)
        json_dump(sim_dir / "questions.json.gz", questions, compressed=True)
        json_dump(sim_dir / "background.json.gz", bg_dict, compressed=True)
        json_dump(sim_dir / "background_ext.json.gz", bg_ext_dict, compressed=True)
        json_dump(sim_dir / "truth.json", truth)
        json_dump(sim_dir / "candidate_players.json", cand_player_map)
        json_dump(sim_dir / "background_player_ids.json", bg_player_map)
        json_dump(sim_dir / "background_ext_player_ids.json", bg_ext_player_map)

        manifest = {
            "id": si, "name": name, "split": spec["split"], "seed": seed,
            "folds_used": "0-7 only", "fold8_fold9_players_used": 0, "fold8_fold9_sgf_bytes_decoded": 0,
            "gal_min": spec["gal_min"], "gal_max": spec["gal_max"],
            "mean_gal_games": round(cand_tot / len(candidates), 2),
            "candidates": len(candidates), "questions": len(questions),
            "background": len(bg_dict), "background_ext": len(bg_ext_dict),
            "query_size_counts": {str(k): v for k, v in sorted(Counter(q["query_size"] for q in questions).items())},
            "candidate_hd1_rate": round(cand_hd1 / max(cand_tot, 1), 5),
            "query_hd1_rate": round(q_hd1 / max(q_tot, 1), 5),
            "hardness": hardness_meta,
        }
        json_dump(sim_dir / "manifest.json", manifest)
        sim_manifests.append(manifest)
        print(f"[build] {name} ({spec['split']}): gal_mean={manifest['mean_gal_games']}, hd1={manifest['query_hd1_rate']:.4f}", flush=True)

    del by_player, style_sim_all
    gc.collect()
    build_summary = {
        "training_source": str(args.training),
        "assignment_sha256": assign["sha256_of_assignment"],
        "eligible_f0_7_b_hd_le1_ge120": len(eligible),
        "f0_7_raw_black_hd_counts": {str(k): int(v) for k, v in sorted(hd_counts.items())},
        "fold8_rows_skipped_meta": f8_meta, "fold9_rows_skipped_meta": f9_meta,
        "fold8_rows_skipped_sgf": f8_sgf_skip, "fold9_rows_skipped_sgf": f9_sgf_skip,
        "fold8_fold9_sgf_bytes_decoded": 0, "simulations": sim_manifests,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    json_dump(out / "build_manifest.json", build_summary)
    print(f"[build] Completed all 6 simulations in {build_summary['runtime_seconds']}s.", flush=True)


# ==============================================================================
# Fast Memory-Bounded Scoring, Whitening, CSLS & Mutual K-Reciprocal Primitives
# ==============================================================================

def _apply_sublinear_idf_l2(X: csr_matrix, idf: np.ndarray) -> csr_matrix:
    X = X.tocsr(copy=True)
    if X.nnz == 0:
        return X
    d = X.data
    mask = d >= 1.0
    d[mask] = 1.0 + np.log(d[mask])
    d *= idf[X.indices]
    return normalize(X, norm="l2", copy=False)


def _fast_vocab_csr(fit_docs: list[dict], *doc_lists: list[dict]) -> tuple[int, list[csr_matrix]]:
    vocab: dict[str, int] = {}
    for d in fit_docs:
        for k in d:
            if k not in vocab:
                vocab[k] = len(vocab)
    V = len(vocab)
    mats: list[csr_matrix] = []
    for docs in doc_lists:
        indptr = np.empty(len(docs) + 1, dtype=np.int64)
        indptr[0] = 0
        idx_chunks, val_chunks = [], []
        cur = 0
        for i, d in enumerate(docs):
            if d:
                locs, vals = [], []
                for k, v in d.items():
                    c = vocab.get(k)
                    if c is not None:
                        locs.append(c); vals.append(v)
                if locs:
                    idx_chunks.append(np.asarray(locs, dtype=np.int32))
                    val_chunks.append(np.asarray(vals, dtype=np.float64))
                    cur += len(locs)
            indptr[i + 1] = cur
        if cur == 0:
            mats.append(csr_matrix((len(docs), V), dtype=np.float64))
        else:
            mats.append(csr_matrix((np.concatenate(val_chunks), np.concatenate(idx_chunks), indptr), shape=(len(docs), V), dtype=np.float64))
    del vocab
    return V, mats


def _tfidf_from_csr(n_bg: int, df: np.ndarray, C: csr_matrix, Q: csr_matrix):
    idf = np.log((float(n_bg) + 1.0) / (df.astype(np.float64) + 1.0)) + 1.0
    C_tf = _apply_sublinear_idf_l2(C, idf)
    Q_tf = _apply_sublinear_idf_l2(Q, idf)
    return (Q_tf @ C_tf.T).toarray(), (C_tf @ C_tf.T).toarray(), np.asarray(Q_tf.sum(axis=1)).ravel()


def _fast_llr_from_csr(bgc: np.ndarray, C: csr_matrix, Q: csr_matrix, alpha: float = 0.25, chunk: int = 32768):
    nc, V = C.shape
    nq = Q.shape[0]
    if V == 0:
        return np.zeros((nq, nc), dtype=np.float64), np.zeros((nc, nc), dtype=np.float64)
    bg_total = float(bgc.sum())
    csum = np.asarray(C.sum(axis=1)).ravel()
    log_c_den = np.log(csum + alpha * V + 1e-12)
    log_bg_den = np.log(bg_total + alpha * V + 1e-12)
    log_alpha = np.log(alpha)

    C_csc, Q_csc = C.tocsc(), Q.tocsc()
    c_df = np.diff(C_csc.indptr)
    qc = np.zeros((nq, nc), dtype=np.float64)
    q_cols = np.unique(Q.indices)
    q_df0 = q_cols[c_df[q_cols] == 0]
    if len(q_df0):
        w0 = Q_csc[:, q_df0]
        q_row_sum = np.asarray(w0.sum(axis=1)).ravel()
        log_bgp0 = np.log(bgc[q_df0] + alpha) - log_bg_den
        q_row_const = np.asarray(w0 @ (log_alpha - log_bgp0)).ravel()
        qc += q_row_const[:, None] - q_row_sum[:, None] * log_c_den[None, :]
    q_active = q_cols[c_df[q_cols] > 0]
    for s in range(0, len(q_active), chunk):
        cols = q_active[s : s + chunk]
        csub = C_csc[:, cols].toarray()
        log_bgp = np.log(bgc[cols] + alpha) - log_bg_den
        lr = np.log(csub + alpha) - log_c_den[:, None] - log_bgp[None, :]
        qc += Q_csc[:, cols] @ lr.T

    cc_raw = np.zeros((nc, nc), dtype=np.float64)
    c_cols1 = np.flatnonzero(c_df == 1)
    if len(c_cols1):
        sub1 = C_csc[:, c_cols1]
        rows1, vals1 = sub1.indices, sub1.data
        w1_cand = np.bincount(rows1, weights=vals1, minlength=nc)
        log_bgp1 = np.log(bgc[c_cols1] + alpha) - log_bg_den
        p1_cand = np.bincount(rows1, weights=vals1 * (log_alpha - log_bgp1), minlength=nc)
        cc_raw += p1_cand[:, None] - w1_cand[:, None] * log_c_den[None, :]
        diag_delta = np.bincount(rows1, weights=vals1 * (np.log(vals1 + alpha) - log_alpha), minlength=nc)
        np.fill_diagonal(cc_raw, np.diag(cc_raw) + diag_delta)
    c_cols2 = np.flatnonzero(c_df >= 2)
    for s in range(0, len(c_cols2), chunk):
        cols = c_cols2[s : s + chunk]
        csub = C_csc[:, cols].toarray()
        log_bgp = np.log(bgc[cols] + alpha) - log_bg_den
        lr = np.log(csub + alpha) - log_c_den[:, None] - log_bgp[None, :]
        cc_raw += C_csc[:, cols] @ lr.T
    del C_csc, Q_csc
    return qc, 0.5 * (cc_raw + cc_raw.T)


def _compute_whitened_cosines(B: np.ndarray, C: np.ndarray, Q: np.ndarray, lam: float | None):
    mu = B.mean(axis=0, keepdims=True)
    sd = np.maximum(B.std(axis=0, keepdims=True), 1e-6)
    Bz = (B - mu) / sd
    Cz = (C - mu) / sd
    Qz = (Q - mu) / sd
    if lam is not None:
        cov = (Bz.T @ Bz) / max(float(len(Bz)), 1.0)
        eigvals, eigvecs = np.linalg.eigh(cov)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + float(lam))
        W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        Cz = Cz @ W
        Qz = Qz @ W
    Cn = normalize(Cz, norm="l2")
    Qn = normalize(Qz, norm="l2")
    return Qn @ Cn.T, Cn @ Cn.T


def row_z(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    mu = a.mean(axis=1, keepdims=True)
    sd = a.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (a - mu) / sd


def sym_z_qc(a: np.ndarray) -> np.ndarray:
    return 0.5 * (row_z(a) + row_z(a.T).T)


def row_z_cc(M: np.ndarray) -> np.ndarray:
    x = np.asarray(M, dtype=np.float64).copy()
    n = x.shape[0]
    mask = ~np.eye(n, dtype=bool)
    vals = np.where(mask, x, np.nan)
    mu = np.nanmean(vals, axis=1, keepdims=True)
    sd = np.nanstd(vals, axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    out = (x - mu) / sd
    row_max = np.max(np.where(mask, out, -np.inf), axis=1)
    np.fill_diagonal(out, row_max + 2.0)
    return out


def sym_z_cc(M: np.ndarray) -> np.ndarray:
    out = 0.5 * (row_z_cc(M) + row_z_cc(M.T).T)
    mask = ~np.eye(out.shape[0], dtype=bool)
    row_max = np.max(np.where(mask, out, -np.inf), axis=1)
    np.fill_diagonal(out, row_max + 2.0)
    return out


def rowcol_normalize(a: np.ndarray, tie_break: bool = True) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64).copy()
    if tie_break:
        scale = max(1.0, float(np.max(np.abs(x))))
        x += (x.shape[1] - np.arange(x.shape[1], dtype=np.float64))[None, :] * np.finfo(np.float64).eps * scale * 8.0
    return 0.5 * (row_z(x) + row_z(x.T).T)


def csls_normalize(S_qc: np.ndarray, k: int = 10) -> np.ndarray:
    """Cross-domain similarity local scaling (Lample et al. ICLR 2018) to suppress gallery hubness."""
    base = rowcol_normalize(S_qc, tie_break=False)
    nq, nc = base.shape
    kq = min(k, nc)
    kc = min(k, nq)
    rq = np.partition(base, nc - kq, axis=1)[:, -kq:].mean(axis=1)
    cc = np.partition(base, nq - kc, axis=0)[-kc:, :].mean(axis=0)
    return 2.0 * base - rq[:, None] - cc[None, :]


def build_adaptive_r4_matrix(
    scores_qc: dict[str, np.ndarray],
    evidence_mass: np.ndarray,
    prefix_key: str,
    n2_key: str,
    n3_key: str,
    pair_key: str,
    llr_key: str,
    norm_fn=row_z,
) -> np.ndarray:
    mass = evidence_mass / max(float(np.median(evidence_mass)), 1e-12)
    sparse = np.clip(1.0 / np.sqrt(np.maximum(mass, 1e-9)), 0.25, 2.0) - 1.0
    base = np.asarray([R4_FROZEN_WEIGHTS[k] for k in ("n2", "n3", "prefix", "pair", "llr")], dtype=np.float64)
    norm_views = [norm_fn(scores_qc[k]) for k in (n2_key, n3_key, prefix_key, pair_key, llr_key)]
    out = np.zeros_like(norm_views[0])
    for i in range(out.shape[0]):
        w = base.copy()
        w[2] += R4_BETA_EVIDENCE * sparse[i]
        w = np.maximum(w, 0.0)
        w /= max(float(w.sum()), 1e-12)
        for j in range(5):
            out[i] += w[j] * norm_views[j][i]
    return out


# ==============================================================================
# Memory-Bounded Batch-Spill Streaming Extraction & Per-Family Vectorization
# ==============================================================================

def _stream_extract_to_spill(entity_games: dict[str, list[dict]], spill_dir: Path, batch_size: int = 100):
    spill_dir.mkdir(parents=True, exist_ok=True)
    for fam in BAG_FAMILIES:
        (spill_dir / f"{fam}.pkl").unlink(missing_ok=True)

    keys = sorted(entity_games)
    s72_sum = {k: np.zeros(72, dtype=np.float64) for k in keys}
    s72_cnt = Counter()
    hd1_counts = Counter()
    tot_counts = Counter()

    n_games = 0
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for s in range(0, len(keys), batch_size):
            bkeys = keys[s : s + batch_size]
            tasks = []
            for key in bkeys:
                for g in entity_games[key]:
                    hd = int(g.get("hd", -1)) if "hd" in g else None
                    tasks.append((key, g["sgf_content"], g.get("color", "B"), hd))
            n_games += len(tasks)
            raw_b = {fam: {k: Counter() for k in bkeys} for fam in BAG_FAMILIES}

            for key, bags, s72, actual_hd in pool.map(_extract_worker, tasks, chunksize=48):
                tot_counts[key] += 1
                if actual_hd == 1:
                    hd1_counts[key] += 1
                for fam in BAG_FAMILIES:
                    b = bags[fam]
                    if b:
                        raw_b[fam][key].update(b)
                s72_sum[key] += s72
                s72_cnt[key] += 1

            for fam in BAG_FAMILIES:
                payload = (bkeys, [dict(raw_b[fam][k]) for k in bkeys])
                with (spill_dir / f"{fam}.pkl").open("ab") as fh:
                    pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
            del raw_b, tasks
            gc.collect()

    style72_map = {k: (s72_sum[k] / max(s72_cnt[k], 1)).astype(np.float64) for k in keys}
    hd1_frac = {k: hd1_counts[k] / max(tot_counts[k], 1) for k in keys}
    return style72_map, hd1_frac, n_games


def _load_family_spill(spill_path: Path, key_order: list[str]) -> list[dict]:
    raw_map = {}
    with spill_path.open("rb") as fh:
        while True:
            try:
                bkeys, r_list = pickle.load(fh)
            except EOFError:
                break
            for k, r in zip(bkeys, r_list):
                raw_map[k] = r
    spill_path.unlink(missing_ok=True)
    out = [raw_map[k] for k in key_order]
    del raw_map
    return out


def extract_sim(sim_dir: Path, overwrite: bool = False) -> Path:
    cache_path = sim_dir / "view_scores_g3.npz"
    if cache_path.exists() and not overwrite:
        return cache_path

    t0 = time.perf_counter()
    cands = json_load(sim_dir / "candidates.json.gz")
    qs = json_load(sim_dir / "questions.json.gz")
    bg = json_load(sim_dir / "background.json.gz")
    bg_ext_path = sim_dir / "background_ext.json.gz"
    bg_ext = json_load(bg_ext_path) if bg_ext_path.exists() else {}
    truth = json_load(sim_dir / "truth.json")

    cids = sorted(cands)
    qids = sorted(q["question_id"] for q in qs)
    qmap = {q["question_id"]: q for q in qs}
    bids = sorted(bg)
    bxids = sorted(bg_ext)

    entities = {}
    for b in bids:
        entities[f"b:{b}"] = bg[b]
    for bx in bxids:
        entities[f"bx:{bx}"] = bg_ext[bx]
    for c in cids:
        entities[f"c:{c}"] = cands[c]
    for q in qids:
        entities[f"q:{q}"] = qmap[q]["games"]
    del cands, bg, bg_ext
    gc.collect()

    spill_dir = sim_dir / "_tmp_spill_g3"
    style72_map, hd1_frac, n_games = _stream_extract_to_spill(entities, spill_dir)
    del entities
    gc.collect()
    print(f"[extract] {sim_dir.name}: parsed+replayed {n_games} games in {time.perf_counter()-t0:.1f}s.", flush=True)

    b_keys = [f"b:{b}" for b in bids]
    bx_keys = [f"bx:{bx}" for bx in bxids]
    ball_keys = b_keys + bx_keys
    c_keys = [f"c:{c}" for c in cids]
    q_keys = [f"q:{q}" for q in qids]
    nb, nbx, nc, nq = len(b_keys), len(bx_keys), len(c_keys), len(q_keys)
    all_keys = b_keys + bx_keys + c_keys + q_keys

    npz_payload = {}
    ev200, ev595 = {}, {}

    try:
        for fam in BAG_FAMILIES:
            tf_start = time.perf_counter()
            r_all = _load_family_spill(spill_dir / f"{fam}.pkl", all_keys)
            b_r = r_all[:nb]
            bx_r = r_all[nb : nb + nbx]
            c_r = r_all[nb + nbx : nb + nbx + nc]
            q_r = r_all[nb + nbx + nc :]
            del r_all

            # 1a. TF-IDF raw bg=200
            V2, (B_r, C_r, Q_r) = _fast_vocab_csr(b_r, b_r, c_r, q_r)
            df2 = np.bincount(B_r.indices, minlength=V2) if V2 else np.zeros(0, dtype=np.int64)
            qc, cc, qm = _tfidf_from_csr(nb, df2, C_r, Q_r)
            npz_payload[f"bg200_{fam}_tfidf_qc"] = qc
            npz_payload[f"bg200_{fam}_tfidf_cc"] = cc
            ev200[fam] = qm
            del B_r, C_r, Q_r

            # 1b. TF-IDF raw bg=595 (bgext)
            if nbx:
                Vx, (Bx_r, C_r, Q_r) = _fast_vocab_csr(b_r + bx_r, b_r + bx_r, c_r, q_r)
                dfx = np.bincount(Bx_r.indices, minlength=Vx) if Vx else np.zeros(0, dtype=np.int64)
                qc, cc, qm = _tfidf_from_csr(nb + nbx, dfx, C_r, Q_r)
                npz_payload[f"bg595_{fam}_tfidf_qc"] = qc
                npz_payload[f"bg595_{fam}_tfidf_cc"] = cc
                ev595[fam] = qm
                del Bx_r, C_r, Q_r

            # 1c. LLR raw bg=200 + bg=595
            if fam in LLR_FAMS:
                Vl, (B_r, C_r, Q_r) = _fast_vocab_csr(b_r + c_r, b_r, c_r, q_r)
                bgc_r = np.asarray(B_r.sum(axis=0)).ravel()
                qc, cc = _fast_llr_from_csr(bgc_r, C_r, Q_r)
                npz_payload[f"bg200_{fam}_llr_qc"] = qc
                npz_payload[f"bg200_{fam}_llr_cc"] = cc
                del B_r, C_r, Q_r
                if nbx:
                    ball_r = b_r + bx_r
                    Vlx, (B_r, C_r, Q_r) = _fast_vocab_csr(ball_r + c_r, ball_r, c_r, q_r)
                    bgc_x = np.asarray(B_r.sum(axis=0)).ravel()
                    qc, cc = _fast_llr_from_csr(bgc_x, C_r, Q_r)
                    npz_payload[f"bg595_{fam}_llr_qc"] = qc
                    npz_payload[f"bg595_{fam}_llr_cc"] = cc
                    del B_r, C_r, Q_r

            del b_r, bx_r, c_r, q_r
            gc.collect()
            print(f"[extract] {sim_dir.name}: {fam:10s} done in {time.perf_counter()-tf_start:.1f}s (V200={V2})", flush=True)
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)

    # 2. Adaptive R4 matrices (raw bg200 + raw bg595)
    for tag, evm in (("bg200", ev200), ("bg595", ev595)) if nbx else (("bg200", ev200),):
        mass = evm["r4_n2"] + evm["r4_n3"] + evm["r4_prefix"] + evm["r4_pair"]
        npz_payload[f"{tag}_r4_evidence"] = mass
        npz_payload[f"{tag}_r4_score"] = build_adaptive_r4_matrix(
            npz_payload, mass,
            f"{tag}_r4_prefix_tfidf_qc", f"{tag}_r4_n2_tfidf_qc", f"{tag}_r4_n3_tfidf_qc", f"{tag}_r4_pair_tfidf_qc", f"{tag}_r4_n2_llr_qc",
            norm_fn=row_z,
        )
    npz_payload["r4_score"] = npz_payload["bg200_r4_score"]

    # 3. Style-48, Tac-24, Style-72 (diagonal z-score vs ZCA/CORAL whitening, bg200 vs bg595)
    bg_pools = [("bg200", b_keys), ("bg595", ball_keys)] if nbx else [("bg200", b_keys)]
    for btag, bg_list in bg_pools:
        B_all = np.vstack([style72_map[k] for k in bg_list])
        C_all = np.vstack([style72_map[k] for k in c_keys])
        Q_all = np.vstack([style72_map[k] for k in q_keys])

        for ft, sl in (("style48", slice(0, 48)), ("tac24", slice(48, 72)), ("style72", slice(0, 72))):
            for ltag, lam in (("diag", None), ("zca05", 0.05), ("zca15", 0.15), ("zca35", 0.35)):
                qc, cc = _compute_whitened_cosines(B_all[:, sl], C_all[:, sl], Q_all[:, sl], lam=lam)
                npz_payload[f"{ft}_{btag}_{ltag}_qc"] = qc
                npz_payload[f"{ft}_{btag}_{ltag}_cc"] = cc

    cix = {c: i for i, c in enumerate(cids)}
    npz_payload["cids"] = np.asarray(cids)
    npz_payload["qids"] = np.asarray(qids)
    npz_payload["truth_indices"] = np.asarray([cix[truth[qid]] for qid in qids], dtype=np.int64)
    npz_payload["query_sizes"] = np.asarray([int(qmap[qid]["query_size"]) for qid in qids], dtype=np.int64)
    npz_payload["q_hd1_frac"] = np.asarray([hd1_frac[k] for k in q_keys], dtype=np.float64)

    np.savez_compressed(cache_path, **npz_payload)
    el = time.perf_counter() - t0
    print(f"[extract] {sim_dir.name}: {n_games} games vectorized in {el:.1f}s -> {cache_path.name}", flush=True)
    return cache_path


# ==============================================================================
# Mutual K-Reciprocal Smoothing & Sinkhorn Ranking Evaluation
# ==============================================================================

def _reciprocal_set(knn_list: np.ndarray, k1: int) -> list[set[int]]:
    n = knn_list.shape[0]
    top_k = [set(map(int, knn_list[i, :k1])) for i in range(n)]
    return [{j for j in top_k[i] if i in top_k[j]} | {i} for i in range(n)]


def mutual_k_reciprocal_smooth(
    S_qc: np.ndarray, S_cc: np.ndarray, k1: int = 12, k2: int = 4, lam: float = 0.15, beta: float = 1.0, sym_input: bool = True
) -> np.ndarray:
    nq, nc = S_qc.shape
    base_qc = rowcol_normalize(S_qc, tie_break=False) if sym_input else row_z(S_qc)
    base_cc = sym_z_cc(S_cc) if sym_input else row_z_cc(S_cc)

    cc_order = np.argsort(-base_cc, axis=1, kind="stable")
    qc_order = np.argsort(-base_qc, axis=1, kind="stable")
    cq_order = np.argsort(-base_qc.T, axis=1, kind="stable")

    half_k = max(2, k1 // 2)
    rec_cc_k1 = _reciprocal_set(cc_order, k1)
    rec_cc_half = _reciprocal_set(cc_order, half_k)

    V_c = np.zeros((nc, nc), dtype=np.float64)
    for c in range(nc):
        r_exp = set(rec_cc_k1[c])
        for m in rec_cc_k1[c]:
            rm = rec_cc_half[m]
            if len(r_exp & rm) > (2.0 / 3.0) * len(rm):
                r_exp.update(rm)
        idx = np.fromiter(r_exp, dtype=int)
        vals = base_cc[c, idx] * beta
        vals -= np.max(vals)
        w = np.exp(np.clip(vals, -40.0, 0.0))
        V_c[c, idx] = w / max(float(w.sum()), 1e-12)

    V_c_qe = np.asarray([V_c[cc_order[c, :k2]].mean(axis=0) for c in range(nc)]) if k2 > 1 else V_c

    top_qc_k1 = [set(map(int, qc_order[q, :k1])) for q in range(nq)]
    top_cq_k1 = [set(map(int, cq_order[c, :k1])) for c in range(nc)]
    V_q = np.zeros((nq, nc), dtype=np.float64)
    for q in range(nq):
        r_qc = {c for c in top_qc_k1[q] if q in top_cq_k1[c]}
        if not r_qc:
            r_qc = {int(qc_order[q, 0])}
        r_exp = set(r_qc)
        for c in list(r_qc):
            rc = rec_cc_half[c]
            if len(r_qc & rc) > (2.0 / 3.0) * len(rc):
                r_exp.update(rc)
        idx = np.fromiter(r_exp, dtype=int)
        vals = base_qc[q, idx] * beta
        vals -= np.max(vals)
        w = np.exp(np.clip(vals, -40.0, 0.0))
        v_raw = np.zeros(nc, dtype=np.float64)
        v_raw[idx] = w / max(float(w.sum()), 1e-12)
        if k2 > 1:
            nbs = qc_order[q, : (k2 - 1)]
            V_q[q] = (v_raw + V_c_qe[nbs].sum(axis=0)) / float(k2)
        else:
            V_q[q] = v_raw

    jaccard = np.zeros((nq, nc), dtype=np.float64)
    for s in range(0, nq, 50):
        e = min(s + 50, nq)
        m_min = np.minimum(V_q[s:e, None, :], V_c_qe[None, :, :]).sum(axis=2)
        jaccard[s:e] = m_min / np.maximum(2.0 - m_min, 1e-12)

    j_norm = rowcol_normalize(jaccard, tie_break=False) if sym_input else row_z(jaccard)
    return (1.0 - lam) * base_qc + lam * j_norm


def sinkhorn(score: np.ndarray, tau: float, iterations: int = SINKHORN_ITERATIONS) -> np.ndarray:
    z = score / max(float(tau), 1e-8)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(np.clip(z, -60.0, 0.0))
    for _ in range(iterations):
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        P /= np.maximum(P.sum(axis=0, keepdims=True), 1e-300)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    return P


def rank_and_eval(score: np.ndarray, truth_indices: np.ndarray, tau: float = 0.3, mode: str = "sinkhorn"):
    norm = rowcol_normalize(score, tie_break=True)
    if mode == "sinkhorn":
        P = sinkhorn(norm, tau, iterations=SINKHORN_ITERATIONS)
        rr, cc = linear_sum_assignment(P, maximize=True)
        assigned = np.empty(len(rr), dtype=int)
        assigned[rr] = cc
        ranks = np.asarray(
            [[int(a)] + [int(j) for j in np.argsort(-P[i], kind="stable") if int(j) != int(a)][:4] for i, a in enumerate(assigned)],
            dtype=int,
        )
    else:
        ranks = np.asarray([np.argsort(-score[i], kind="stable")[:5] for i in range(score.shape[0])], dtype=int)

    vals = np.zeros(len(truth_indices), dtype=np.float64)
    top1 = np.zeros(len(truth_indices), dtype=np.float64)
    top5 = np.zeros(len(truth_indices), dtype=np.float64)
    for i, t_ix in enumerate(truth_indices):
        pos = np.flatnonzero(ranks[i] == t_ix)
        if len(pos):
            vals[i] = float(REWARD[int(pos[0])])
            top5[i] = 1.0
        top1[i] = float(ranks[i, 0] == t_ix)
    return vals, top1, top5, ranks


def bootstrap_cluster_ci(deltas_by_sim: list[np.ndarray], seed: int = 20261111, n_boot: int = 10000) -> list[float]:
    rng = np.random.default_rng(seed)
    all_concat = np.concatenate(deltas_by_sim)
    ix = rng.integers(0, len(all_concat), size=(n_boot, len(all_concat)))
    boots = all_concat[ix].mean(axis=1)
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def summarize_sims(sim_caches: list[dict], score_fn, tau: float = 0.3, base_r4: dict | None = None, base_g2: dict | None = None) -> dict:
    per_sim, all_v, all_t1, all_t5, all_sz = {}, [], [], [], []
    d_r4, d_g2, d_stress_g2, d_std_g2 = [], [], [], []
    for sim in sim_caches:
        sc = score_fn(sim)
        vals, t1, t5, _ = rank_and_eval(sc, sim["truth_indices"], tau=tau, mode="sinkhorn")
        per_sim[sim["name"]] = {"reward": float(vals.mean()), "top1": float(t1.mean()), "top5": float(t5.mean()), "misses": int((1.0 - t1).sum())}
        all_v.append(vals); all_t1.append(t1); all_t5.append(t5); all_sz.append(sim["query_sizes"])
        if base_r4 is not None:
            d_r4.append(vals - base_r4[sim["name"]])
        if base_g2 is not None:
            dg = vals - base_g2[sim["name"]]
            d_g2.append(dg)
            if "stress" in sim["name"]:
                d_stress_g2.append(dg)
            else:
                d_std_g2.append(dg)

    cat_v, cat_t1, cat_t5, cat_sz = np.concatenate(all_v), np.concatenate(all_t1), np.concatenate(all_t5), np.concatenate(all_sz)
    out = {
        "mean_reward": float(cat_v.mean()), "top1": float(cat_t1.mean()), "top5": float(cat_t5.mean()),
        "total_misses": int((1.0 - cat_t1).sum()),
        "s5_reward": float(cat_v[cat_sz == 5].mean()) if np.any(cat_sz == 5) else None,
        "per_sim": per_sim,
    }
    if d_r4:
        out["delta_vs_r4"] = float(np.concatenate(d_r4).mean())
        out["ci95_vs_r4"] = bootstrap_cluster_ci(d_r4)
    if d_g2:
        out["delta_vs_g2"] = float(np.concatenate(d_g2).mean())
        out["ci95_vs_g2"] = bootstrap_cluster_ci(d_g2)
    if d_stress_g2:
        out["stress_delta_vs_g2"] = float(np.concatenate(d_stress_g2).mean())
        out["stress_ci95_vs_g2"] = bootstrap_cluster_ci(d_stress_g2)
    if d_std_g2:
        out["std_delta_vs_g2"] = float(np.concatenate(d_std_g2).mean())
    return out


# ==============================================================================
# Ablation, Low-DOF Tuning on Tuning Sims, Held-Out Confirm Verification
# ==============================================================================

def load_sim_cache(sim_dir: Path, spec: dict) -> dict:
    z = np.load(sim_dir / "view_scores_g3.npz", allow_pickle=False)
    data = {k: z[k] for k in z.files}
    data["name"] = spec["name"]
    data["split"] = spec["split"]
    return data


def _build_g3_group_views(sim: dict, bg_tag: str = "bg200", style_key: str = "style72_zca15", jos_mode: str = "pref_jos"):
    pfx = bg_tag
    # 1. R4 Adaptive (always bg-tagged)
    r4_qc = build_adaptive_r4_matrix(
        sim, sim[f"{pfx}_r4_evidence"],
        f"{pfx}_r4_prefix_tfidf_qc", f"{pfx}_r4_n2_tfidf_qc", f"{pfx}_r4_n3_tfidf_qc", f"{pfx}_r4_pair_tfidf_qc", f"{pfx}_r4_n2_llr_qc",
        norm_fn=sym_z_qc,
    )
    r4_cc = 0.25 * (
        sym_z_cc(sim[f"{pfx}_r4_n3_tfidf_cc"]) + sym_z_cc(sim[f"{pfx}_r4_prefix_tfidf_cc"])
        + sym_z_cc(sim[f"{pfx}_r4_pair_tfidf_cc"]) + sym_z_cc(sim[f"{pfx}_r4_n2_llr_cc"])
    )

    # 2. R8 TF-IDF
    r8_views = (f"{pfx}_self_n2_tfidf", f"{pfx}_self_n3_tfidf", f"{pfx}_context_n1_tfidf", f"{pfx}_r4_n2_tfidf")
    r8_qc = 0.25 * sum(sym_z_qc(sim[f"{v}_qc"]) for v in r8_views)
    r8_cc = 0.25 * sum(sym_z_cc(sim[f"{v}_cc"]) for v in r8_views)

    # 3. D4 local tactile shape bags
    d4_views = (f"{pfx}_d4_shape2_tfidf", f"{pfx}_d4_shape2_llr", f"{pfx}_d4_shape3_tfidf", f"{pfx}_d4_shape3_llr")
    d4_qc = 0.25 * sum(sym_z_qc(sim[f"{v}_qc"]) for v in d4_views)
    d4_cc = 0.25 * sum(sym_z_cc(sim[f"{v}_cc"]) for v in d4_views)

    # 4. NEW G3 Canonical D4 Opening & Joseki bags (d4_prefix + d4_joseki)
    if jos_mode == "pref_only":
        nv = (f"{pfx}_d4_prefix_tfidf", f"{pfx}_d4_prefix_llr")
    elif jos_mode == "pref_jos":
        nv = (f"{pfx}_d4_prefix_tfidf", f"{pfx}_d4_prefix_llr", f"{pfx}_d4_joseki_tfidf", f"{pfx}_d4_joseki_llr")
    else:
        nv = (f"{pfx}_d4_prefix_tfidf", f"{pfx}_d4_joseki_tfidf")
    g3bag_qc = sum(sym_z_qc(sim[f"{v}_qc"]) for v in nv) / len(nv)
    g3bag_cc = sum(sym_z_cc(sim[f"{v}_cc"]) for v in nv) / len(nv)

    # 5. Style vector (48 vs 72, diag vs ZCA)
    st_fam, st_lam = style_key.split("_", 1)
    st_qc = sym_z_qc(sim[f"{st_fam}_{bg_tag}_{st_lam}_qc"])
    st_cc = sym_z_cc(sim[f"{st_fam}_{bg_tag}_{st_lam}_cc"])

    return {"r4": (r4_qc, r4_cc), "r8": (r8_qc, r8_cc), "d4": (d4_qc, d4_cc), "d4_ext": (g3bag_qc, g3bag_cc), "style": (st_qc, st_cc)}


def _g2_frozen_qc(sim: dict) -> np.ndarray:
    g = _build_g3_group_views(sim, bg_tag="bg200", style_key="style48_diag")
    return 0.20 * g["r4"][0] + 0.35 * g["r8"][0] + 0.30 * g["d4"][0] + 0.15 * g["style"][0]


def ablate(args):
    t0 = time.perf_counter()
    out = args.out
    tuning_sims = [load_sim_cache(out / s["name"], s) for s in SIM_SPECS if s["split"] == "tuning"]
    confirm_sims = [load_sim_cache(out / s["name"], s) for s in SIM_SPECS if s["split"] == "confirm"]

    base_r4_t = {s["name"]: rank_and_eval(s["r4_score"], s["truth_indices"], tau=R4_TAU)[0] for s in tuning_sims}
    base_r4_c = {s["name"]: rank_and_eval(s["r4_score"], s["truth_indices"], tau=R4_TAU)[0] for s in confirm_sims}
    base_g2_t = {s["name"]: rank_and_eval(_g2_frozen_qc(s), s["truth_indices"], tau=0.30)[0] for s in tuning_sims}
    base_g2_c = {s["name"]: rank_and_eval(_g2_frozen_qc(s), s["truth_indices"], tau=0.30)[0] for s in confirm_sims}

    # 1. Single-View Table (compare G2 views vs G3 new views)
    single_views = [
        "r4_score", "bg595_r4_score",
        "bg200_d4_prefix_tfidf_qc", "bg200_d4_prefix_llr_qc", "bg595_d4_prefix_tfidf_qc",
        "bg200_d4_joseki_tfidf_qc", "bg200_d4_joseki_llr_qc", "bg595_d4_joseki_tfidf_qc",
        "bg200_d4_shape2_llr_qc", "bg595_d4_shape2_llr_qc", "bg200_d4_shape3_tfidf_qc",
        "style48_bg200_diag_qc", "style48_bg200_zca15_qc", "style48_bg595_zca15_qc",
        "tac24_bg200_diag_qc", "tac24_bg200_zca15_qc", "tac24_bg595_zca15_qc",
        "style72_bg200_diag_qc", "style72_bg200_zca05_qc", "style72_bg200_zca15_qc", "style72_bg595_zca15_qc",
    ]
    single_table = []
    print("[ablate] Evaluating single-view signals...", flush=True)
    for vk in single_views:
        if not all(vk in s for s in tuning_sims + confirm_sims):
            continue
        t_res = summarize_sims(tuning_sims, lambda s, k=vk: s[k], tau=0.30, base_r4=base_r4_t, base_g2=base_g2_t)
        c_res = summarize_sims(confirm_sims, lambda s, k=vk: s[k], tau=0.30, base_r4=base_r4_c, base_g2=base_g2_c)
        single_table.append({"view": vk, "tuning": t_res, "confirm": c_res})

    # 2. Tune Style Whitening & Background Pool strictly on tuning_sims using G2 base weights first
    has_bg595 = all("bg595_r4_score" in s for s in tuning_sims + confirm_sims)
    bg_choices = ("bg200", "bg595") if has_bg595 else ("bg200",)
    style_choices = ("style48_diag", "style48_zca15", "style72_diag", "style72_zca05", "style72_zca15", "style72_zca35")
    bg_style_scan = []
    for bt in bg_choices:
        for sk in style_choices:
            def _sc(s, _bt=bt, _sk=sk):
                g = _build_g3_group_views(s, bg_tag=_bt, style_key=_sk)
                return 0.20 * g["r4"][0] + 0.35 * g["r8"][0] + 0.30 * g["d4"][0] + 0.15 * g["style"][0]
            r = summarize_sims(tuning_sims, _sc, tau=0.30, base_r4=base_r4_t, base_g2=base_g2_t)
            bg_style_scan.append({"bg_tag": bt, "style_key": sk, "tuning_reward": r["mean_reward"], "tuning_top1": r["top1"], "delta_vs_g2": r["delta_vs_g2"]})
    bg_style_scan.sort(key=lambda x: (-x["tuning_reward"], -x["tuning_top1"], x["bg_tag"]))
    best_bt = bg_style_scan[0]["bg_tag"]
    best_sk = bg_style_scan[0]["style_key"]
    print(f"[ablate] Tuning best bg/style on G2 base: {bg_style_scan[0]}", flush=True)

    # Prebuild views cleanly for tuning & confirm
    for sim in tuning_sims + confirm_sims:
        sim["_g3"] = _build_g3_group_views(sim, bg_tag=best_bt, style_key=best_sk, jos_mode="pref_jos")
        sim["_g3_pref"] = _build_g3_group_views(sim, bg_tag=best_bt, style_key=best_sk, jos_mode="pref_only")

    # 3. Low-DOF 5-Group Weights strictly on tuning_sims
    w_grid = []
    for jos_m, gk in (("pref_only", "_g3_pref"), ("pref_jos", "_g3")):
        for w_r4 in (0.15, 0.20, 0.25):
            for w_r8 in (0.20, 0.25, 0.35):
                for w_d4 in (0.25, 0.30, 0.35):
                    for w_ext in (0.00, 0.10, 0.15, 0.20):
                        w_st = round(1.0 - w_r4 - w_r8 - w_d4 - w_ext, 6)
                        if w_st < 0.049 or w_st > 0.251:
                            continue
                        r = summarize_sims(
                            tuning_sims,
                            lambda s, g=gk, a=w_r4, b=w_r8, c=w_d4, d=w_ext, e=w_st: (
                                a * s[g]["r4"][0] + b * s[g]["r8"][0] + c * s[g]["d4"][0] + d * s[g]["d4_ext"][0] + e * s[g]["style"][0]
                            ),
                            tau=0.30, base_r4=base_r4_t, base_g2=base_g2_t,
                        )
                        w_grid.append({
                            "jos_mode": jos_m, "gk": gk,
                            "w_r4": w_r4, "w_r8": w_r8, "w_d4": w_d4, "w_ext": w_ext, "w_style": w_st,
                            "tuning_reward": r["mean_reward"], "tuning_top1": r["top1"], "delta_vs_g2": r["delta_vs_g2"],
                        })
    w_grid.sort(key=lambda x: (-x["tuning_reward"], -x["tuning_top1"], x["w_ext"]))
    best_w = w_grid[0]
    print(f"[ablate] Tuning best 5-group weights: {best_w}", flush=True)

    def fuse_qc_cc(s, w_cfg=best_w):
        g = s[w_cfg["gk"]]
        qc = w_cfg["w_r4"] * g["r4"][0] + w_cfg["w_r8"] * g["r8"][0] + w_cfg["w_d4"] * g["d4"][0] + w_cfg["w_ext"] * g["d4_ext"][0] + w_cfg["w_style"] * g["style"][0]
        cc = w_cfg["w_r4"] * g["r4"][1] + w_cfg["w_r8"] * g["r8"][1] + w_cfg["w_d4"] * g["d4"][1] + w_cfg["w_ext"] * g["d4_ext"][1] + w_cfg["w_style"] * g["style"][1]
        return qc, cc

    # 4. Post-processing grid: none vs CSLS(k=10) vs mutual_k_reciprocal + tau strictly on tuning_sims
    post_grid = []
    tune_fused = [(s, *fuse_qc_cc(s)) for s in tuning_sims]
    for use_csls in (False, True):
        csls_list = [csls_normalize(qc, k=10) if use_csls else qc for _, qc, _ in tune_fused]
        for k1, k2, lam in [(0, 0, 0.0)] + [(k1v, k2v, lv) for k1v in (8, 12, 16) for k2v in (2, 4) for lv in (0.10, 0.15, 0.25)]:
            smoothed = [
                mutual_k_reciprocal_smooth(cmat, cc, k1=k1, k2=k2, lam=lam, sym_input=True) if lam > 0 else cmat
                for (_, _, cc), cmat in zip(tune_fused, csls_list)
            ]
            for tau in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
                vals_l, t1_l = [], []
                for (sim, _, _), mat in zip(tune_fused, smoothed):
                    v, t1, _, _ = rank_and_eval(mat, sim["truth_indices"], tau=tau, mode="sinkhorn")
                    vals_l.append(v); t1_l.append(t1)
                post_grid.append({
                    "use_csls": use_csls, "k1": k1, "k2": k2, "lam": lam, "tau": tau,
                    "tuning_reward": float(np.concatenate(vals_l).mean()), "tuning_top1": float(np.concatenate(t1_l).mean()),
                })
    post_grid.sort(key=lambda x: (-x["tuning_reward"], -x["tuning_top1"], x["use_csls"], x["lam"], abs(x["tau"] - 0.3)))
    best_post = post_grid[0]
    print(f"[ablate] Tuning best post-proc: {best_post}", flush=True)

    def run_g3(sim, bg_tag=best_bt, style_key=best_sk, w_cfg=best_w, post_cfg=best_post):
        g = _build_g3_group_views(sim, bg_tag=bg_tag, style_key=style_key, jos_mode=w_cfg["jos_mode"])
        qc = w_cfg["w_r4"] * g["r4"][0] + w_cfg["w_r8"] * g["r8"][0] + w_cfg["w_d4"] * g["d4"][0] + w_cfg["w_ext"] * g["d4_ext"][0] + w_cfg["w_style"] * g["style"][0]
        cc = w_cfg["w_r4"] * g["r4"][1] + w_cfg["w_r8"] * g["r8"][1] + w_cfg["w_d4"] * g["d4"][1] + w_cfg["w_ext"] * g["d4_ext"][1] + w_cfg["w_style"] * g["style"][1]
        if post_cfg["use_csls"]:
            qc = csls_normalize(qc, k=10)
        if post_cfg["lam"] > 0:
            qc = mutual_k_reciprocal_smooth(qc, cc, k1=int(post_cfg["k1"]), k2=int(post_cfg["k2"]), lam=float(post_cfg["lam"]), sym_input=True)
        return qc

    # 5. Cumulative Ladder on Held-Out Confirm Sims
    ladder_specs = [
        ("S0_R4_frozen", lambda s: s["r4_score"], R4_TAU),
        ("S1_G2_frozen", lambda s: _g2_frozen_qc(s), 0.30),
        ("S2_plus_tac24_zca15_bg200", lambda s: run_g3(s, bg_tag="bg200", style_key="style72_zca15", w_cfg={"jos_mode": "pref_only", "w_r4": 0.20, "w_r8": 0.35, "w_d4": 0.30, "w_ext": 0.0, "w_style": 0.15}, post_cfg={"use_csls": False, "lam": 0.0}), 0.30),
        (f"S3_plus_{best_bt}_{best_sk}", lambda s: run_g3(s, bg_tag=best_bt, style_key=best_sk, w_cfg={"jos_mode": "pref_only", "w_r4": 0.20, "w_r8": 0.35, "w_d4": 0.30, "w_ext": 0.0, "w_style": 0.15}, post_cfg={"use_csls": False, "lam": 0.0}), 0.30),
        ("S4_plus_d4_prefix_joseki", lambda s: run_g3(s, post_cfg={"use_csls": False, "lam": 0.0}), 0.30),
        ("S5_G3_selected", lambda s: run_g3(s), float(best_post["tau"])),
    ]
    ladder_results = []
    for sname, fn, tau in ladder_specs:
        tr = summarize_sims(tuning_sims, fn, tau=tau, base_r4=base_r4_t, base_g2=base_g2_t)
        cr = summarize_sims(confirm_sims, fn, tau=tau, base_r4=base_r4_c, base_g2=base_g2_c)
        ladder_results.append({"step": sname, "tau": tau, "tuning": tr, "confirm": cr})
        print(
            f"[ladder] {sname:26s} | TUNE={tr['mean_reward']:.6f} (dG2={tr['delta_vs_g2']:+.6f}) "
            f"| CONF={cr['mean_reward']:.6f} top1={cr['top1']:.4f} (dG2={cr['delta_vs_g2']:+.6f}, CI={cr['ci95_vs_g2']}, stress_dG2={cr['stress_delta_vs_g2']:+.6f})",
            flush=True,
        )

    final_conf = ladder_results[-1]["confirm"]
    promote_ready = bool(final_conf["delta_vs_g2"] > 0.0005 and final_conf["ci95_vs_g2"][0] > 0.0 and final_conf["std_delta_vs_g2"] >= -0.0005)
    frozen_cfg = {
        "pipeline": "G3_repertoire_tac24_zca_d4prefix",
        "selected_step": "S5_G3_selected",
        "promote_ready_for_fold8": promote_ready,
        "bg_tag": best_bt,
        "use_background_ext": (best_bt == "bg595"),
        "style_key": best_sk,
        "jos_mode": best_w["jos_mode"],
        "group_weights": {k: best_w[k] for k in ("w_r4", "w_r8", "w_d4", "w_ext", "w_style")},
        "post_proc": {k: best_post[k] for k in ("use_csls", "k1", "k2", "lam")},
        "sinkhorn_tau": float(best_post["tau"]),
        "sinkhorn_iterations": SINKHORN_ITERATIONS,
    }
    json_dump(out / "frozen_g3_candidate.json", frozen_cfg)
    rep = {
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "frozen_config": frozen_cfg,
        "ablation_ladder": ladder_results,
        "bg_style_scan": bg_style_scan,
        "single_views": single_table,
        "top10_weights_tuning": w_grid[:10],
        "top10_post_tuning": post_grid[:10],
    }
    json_dump(out / "ablation_report.json", rep)

    lines = [
        "# Task 1 G3 Repertoire Ablation Report (`d4_prefix + d4_joseki + tac24 + ZCA/CORAL + bg595`)",
        "",
        f"- **Selected Final Variant (tuned strictly on `tuning_sims`)**: `S5_G3_selected` (`promote_ready_for_fold8={promote_ready}`)",
        f"- **Background / Style Whitening**: `{best_bt}`, `{best_sk}`, `jos_mode={best_w['jos_mode']}`",
        f"- **Frozen Group Weights**: `{json.dumps(frozen_cfg['group_weights'])}`",
        f"- **Post-Proc / Sinkhorn**: `{json.dumps(frozen_cfg['post_proc'])}`, `tau={frozen_cfg['sinkhorn_tau']}`",
        "",
        "## Cumulative Ablation Ladder (`confirm_sims`: 1,600 Questions across Stress + Standard Confirm)",
        "",
        "| Step | Tau | Tune Rew | Conf Rew | Conf Top1 | Stress dG2 | Std dG2 | Overall dG2 | 95% CI vs G2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in ladder_results:
        t, c = row["tuning"], row["confirm"]
        ci = f"[{c['ci95_vs_g2'][0]:+.6f}, {c['ci95_vs_g2'][1]:+.6f}]"
        lines.append(
            f"| `{row['step']}` | {row['tau']:.2f} | {t['mean_reward']:.6f} | {c['mean_reward']:.6f} | {c['top1']:.4f} | "
            f"{c['stress_delta_vs_g2']:+.6f} | {c['std_delta_vs_g2']:+.6f} | {c['delta_vs_g2']:+.6f} | {ci} |"
        )
    (out / "ABLATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablate] Saved G3 reports to {out} (promote_ready_for_fold8={promote_ready})", flush=True)


# ==============================================================================
# External Pool Scoring, C2 Handicap Audit, Official Gen & Gated Fold 8
# ==============================================================================

def _load_background_for_cfg(sim0_dir: Path, frozen_cfg: dict) -> dict[str, list[dict]]:
    bg = json_load(sim0_dir / "background.json.gz")
    if frozen_cfg.get("use_background_ext") and (sim0_dir / "background_ext.json.gz").exists():
        bg.update(json_load(sim0_dir / "background_ext.json.gz"))
    return bg


def score_g3_external(questions: list[dict], candidates: dict[str, list[dict]], background: dict[str, list[dict]], frozen_cfg: dict, spill_dir: Path | None = None):
    cids = sorted(map(str, candidates))
    qmap = {str(q["question_id"]): q for q in questions}
    qids = sorted(qmap)
    bids = sorted(map(str, background))
    entities = {f"b:{b}": background[b] for b in bids}
    entities.update({f"c:{c}": candidates[c] for c in cids})
    entities.update({f"q:{q}": qmap[q]["games"] for q in qids})

    if spill_dir is None:
        spill_dir = OUT / f"_tmp_ext_spill_{int(time.time() * 1000)}"
    b_keys = [f"b:{b}" for b in bids]
    c_keys = [f"c:{c}" for c in cids]
    q_keys = [f"q:{q}" for q in qids]
    nb, nc = len(b_keys), len(c_keys)
    all_keys = b_keys + c_keys + q_keys

    bg_tag = str(frozen_cfg["bg_tag"])
    sc, ev = {}, {}
    try:
        style72_map, _, _ = _stream_extract_to_spill(entities, spill_dir)
        del entities; gc.collect()
        for fam in BAG_FAMILIES:
            r_all = _load_family_spill(spill_dir / f"{fam}.pkl", all_keys)
            b_r, c_r, q_r = r_all[:nb], r_all[nb : nb + nc], r_all[nb + nc :]
            del r_all
            V, (B_r, C_r, Q_r) = _fast_vocab_csr(b_r, b_r, c_r, q_r)
            if V:
                df = np.bincount(B_r.indices, minlength=V)
                qc, cc, qm = _tfidf_from_csr(nb, df, C_r, Q_r)
            else:
                qc, cc, qm = np.zeros((len(qids), len(cids))), np.zeros((len(cids), len(cids))), np.zeros(len(qids))
            sc[f"{bg_tag}_{fam}_tfidf_qc"] = qc
            sc[f"{bg_tag}_{fam}_tfidf_cc"] = cc
            ev[fam] = qm
            del B_r, C_r, Q_r

            if fam in LLR_FAMS:
                Vl, (B_r, C_r, Q_r) = _fast_vocab_csr(b_r + c_r, b_r, c_r, q_r)
                if Vl:
                    bgc_r = np.asarray(B_r.sum(axis=0)).ravel()
                    qc, cc = _fast_llr_from_csr(bgc_r, C_r, Q_r)
                else:
                    qc, cc = np.zeros((len(qids), len(cids))), np.zeros((len(cids), len(cids)))
                sc[f"{bg_tag}_{fam}_llr_qc"] = qc
                sc[f"{bg_tag}_{fam}_llr_cc"] = cc
                del B_r, C_r, Q_r
            del b_r, c_r, q_r; gc.collect()
    finally:
        shutil.rmtree(spill_dir, ignore_errors=True)

    sc[f"{bg_tag}_r4_evidence"] = ev["r4_n2"] + ev["r4_n3"] + ev["r4_prefix"] + ev["r4_pair"]
    st_fam, st_lam = str(frozen_cfg["style_key"]).split("_", 1)
    sl = slice(0, 48) if st_fam == "style48" else (slice(48, 72) if st_fam == "tac24" else slice(0, 72))
    lam_val = None if st_lam == "diag" else (float(st_lam[3:]) / 100.0)
    B_all = np.vstack([style72_map[k] for k in b_keys])
    C_all = np.vstack([style72_map[k] for k in c_keys])
    Q_all = np.vstack([style72_map[k] for k in q_keys])
    qc_st, cc_st = _compute_whitened_cosines(B_all[:, sl], C_all[:, sl], Q_all[:, sl], lam=lam_val)
    sc[f"{st_fam}_{bg_tag}_{st_lam}_qc"] = qc_st
    sc[f"{st_fam}_{bg_tag}_{st_lam}_cc"] = cc_st

    g = _build_g3_group_views(sc, bg_tag=bg_tag, style_key=str(frozen_cfg["style_key"]), jos_mode=str(frozen_cfg["jos_mode"]))
    w = frozen_cfg["group_weights"]
    qc = w["w_r4"] * g["r4"][0] + w["w_r8"] * g["r8"][0] + w["w_d4"] * g["d4"][0] + w["w_ext"] * g["d4_ext"][0] + w["w_style"] * g["style"][0]
    cc = w["w_r4"] * g["r4"][1] + w["w_r8"] * g["r8"][1] + w["w_d4"] * g["d4"][1] + w["w_ext"] * g["d4_ext"][1] + w["w_style"] * g["style"][1]

    pp = frozen_cfg["post_proc"]
    if pp["use_csls"]:
        qc = csls_normalize(qc, k=10)
    if float(pp["lam"]) > 0.0:
        qc = mutual_k_reciprocal_smooth(qc, cc, k1=int(pp["k1"]), k2=int(pp["k2"]), lam=float(pp["lam"]), sym_input=True)
    return qc, qids, cids


def _load_official_pool(pool: str, root: Path):
    candidates = defaultdict(list)
    with (root / f"player_identification_candidates_{pool}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            candidates[str(row["player_id"])].append({"game_id": str(row["game_id"]), "sgf_content": row["sgf_content"], "color": str(row["color"]).upper()})
    questions = []
    with (root / f"player_identification_test_{pool}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            n = int(row["num_games"])
            questions.append({"question_id": str(row["question_id"]), "query_size": n, "games": [{"sgf_content": row[f"sgf_{i}"], "color": str(row[f"color_{i}"]).upper()} for i in range(1, n + 1)]})
    return questions, dict(candidates)


def generate_official(args):
    out = args.out
    frozen_cfg = json.loads((out / "frozen_g3_candidate.json").read_text(encoding="utf-8"))
    bg = _load_background_for_cfg(out / SIM_SPECS[0]["name"], frozen_cfg)

    r4_map = {r["question_id"]: r for r in csv.DictReader(args.final_r4.open(encoding="utf-8-sig", newline=""))} if args.final_r4.exists() else {}
    g2_map = {r["question_id"]: r for r in csv.DictReader(G2_SUB.open(encoding="utf-8-sig", newline=""))} if G2_SUB.exists() else {}

    out_rows, diffs_r4, diffs_g2 = [], {}, {}
    for pool in ("public", "private"):
        qs, gs = _load_official_pool(pool, args.official)
        score, qids, cids = score_g3_external(qs, gs, bg, frozen_cfg)
        _, _, _, ranks = rank_and_eval(score, np.zeros(len(qids), dtype=int), tau=float(frozen_cfg["sinkhorn_tau"]), mode="sinkhorn")
        pool_rows = [{"question_id": qid, **{f"top_{k+1}": cids[int(ix)] for k, ix in enumerate(ranks[i])}} for i, qid in enumerate(qids)]
        out_rows.extend(pool_rows)
        if r4_map:
            diffs_r4[pool] = sum(r["top_1"] != r4_map[r["question_id"]]["top_1"] for r in pool_rows)
        if g2_map:
            diffs_g2[pool] = sum(r["top_1"] != g2_map[r["question_id"]]["top_1"] for r in pool_rows)

    sub_path = out / "submission_player_G3_repertoire.csv"
    with sub_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], lineterminator="\n")
        w.writeheader()
        w.writerows(out_rows)
    rep = {
        "rows": len(out_rows),
        "output_csv": str(sub_path),
        "output_sha256": hashlib.sha256(sub_path.read_bytes()).hexdigest(),
        "top1_changes_vs_final_r4": diffs_r4,
        "top1_changes_vs_g2": diffs_g2,
        "background_players_used": len(bg),
    }
    json_dump(out / "official_g3_generation.json", rep)
    print(json.dumps(rep, indent=2), flush=True)


def eval_fold8_once(args):
    out = args.out
    metrics_path = out / "fold8_g3_metrics.json"
    pred_path = out / "fold8_g3_predictions.csv"
    if metrics_path.exists() or pred_path.exists():
        raise RuntimeError(f"Fold 8 already evaluated at {metrics_path}; refusing a second Fold 8 pass.")
    frozen_cfg = json.loads((out / "frozen_g3_candidate.json").read_text(encoding="utf-8"))
    if not frozen_cfg.get("promote_ready_for_fold8") and not args.force_fold8:
        raise RuntimeError("G3 did not beat G2 with CI > 0 on held-out confirm_sims; refusing Fold 8 evaluation.")
    t0 = time.perf_counter()

    bg = _load_background_for_cfg(out / SIM_SPECS[0]["name"], frozen_cfg)
    split = json.loads(args.split.read_text(encoding="utf-8"))
    f8 = set(map(str, split["inner_val_players"]))
    f9 = set(map(str, split["outer_holdout_players"]))

    qs = json.loads((args.handoff / "val_questions_task1.json").read_text(encoding="utf-8"))
    raw_cands = json.loads((args.handoff / "val_candidates_task1.json").read_text(encoding="utf-8"))
    if set(map(str, raw_cands)) & f9:
        raise RuntimeError("Fold 9 leakage in Fold 8 candidates")

    meta_colors = {}
    for p in sorted(args.training.glob("train_*.csv")):
        with open(p, "rb") as fh:
            size = fh.seek(0, 2); fh.seek(0)
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = mm.find(b"\n") + 1
                while pos < size:
                    end = mm.find(b"\n", pos)
                    if end < 0: end = size
                    c1 = mm.find(b",", pos, end); c2 = mm.find(b",", c1 + 1, end); c3 = mm.find(b",", c2 + 1, end); c4 = mm.find(b",", c3 + 1, end)
                    pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                    if pid in f8:
                        gid = mm[c1 + 1:c2].decode("utf-8").strip().strip('"')
                        col = mm[c3 + 1:c4].decode("utf-8").strip().strip('"').upper()
                        meta_colors[(pid, gid)] = col
                    pos = end + 1

    candidates = {
        str(pid): [{"game_id": str(g["game_id"]), "sgf_content": g["sgf_content"], "color": meta_colors[(str(pid), str(g["game_id"]))]} for g in sorted(games, key=lambda x: str(x["game_id"]))]
        for pid, games in sorted(raw_cands.items(), key=lambda x: str(x[0]))
    }
    score, qids, cids = score_g3_external(qs, candidates, bg, frozen_cfg)
    _, _, _, ranks = rank_and_eval(score, np.zeros(len(qids), dtype=int), tau=float(frozen_cfg["sinkhorn_tau"]), mode="sinkhorn")
    pred_rows = [{"question_id": qid, **{f"top_{k+1}": cids[int(ix)] for k, ix in enumerate(ranks[i])}} for i, qid in enumerate(qids)]
    with pred_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], lineterminator="\n")
        w.writeheader(); w.writerows(pred_rows)

    truth_raw = json.loads((args.handoff / "val_ground_truth_task1.json").read_text(encoding="utf-8"))
    truth = {str(k): str(v["player_id"] if isinstance(v, dict) else v) for k, v in truth_raw.items()}
    vals = np.asarray([float(REWARD[tops.index(truth[r["question_id"]])]) if truth[r["question_id"]] in (tops := [r[f"top_{j}"] for j in range(1, 6)]) else 0.0 for r in pred_rows])
    top1 = np.asarray([float(r["top_1"] == truth[r["question_id"]]) for r in pred_rows])
    metrics = {"questions": len(pred_rows), "g3_reward": float(vals.mean()), "g3_top1": float(top1.mean()), "g3_top5": float((vals > 0).mean()), "runtime_seconds": round(time.perf_counter() - t0, 2), "fold9_sgf_bytes_decoded": 0}
    json_dump(metrics_path, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


# ==============================================================================
# Unit Invariance & Canonical Handicap Self-Test
# ==============================================================================

def selftest(args):
    t0 = time.perf_counter()
    sample_sgf = (
        "(;SZ[19]HD[0];B[pd];W[dp];B[pp];W[dd];B[fq];W[cn];B[jp];W[qf];B[nc];W[rd];"
        "B[qc];W[qi];B[qk];W[oi];B[qg];W[rg];B[rf];W[qh];B[of];W[re];B[rc];W[pe];B[qd];W[oe];B[ne];W[pf])"
    )

    def rot_sgf(sgf: str, t: int) -> str:
        def repl(m):
            c, xy = m.group(1), m.group(2).lower()
            if len(xy) == 2 and "a" <= xy[0] <= "s" and "a" <= xy[1] <= "s":
                nc, nr = _rot_pt(ord(xy[0]) - 97, ord(xy[1]) - 97, t)
                return f";{c}[{chr(97+nc)}{chr(97+nr)}]"
            return m.group(0)
        return MOVE_RE.sub(repl, sgf)

    # 1. Exact 8/8 D4 invariance on d4_shape2, d4_shape3, d4_prefix, d4_joseki, style48, and tac24 board replay
    b0, s0, hd0 = extract_game_features_g3(sample_sgf, "B")
    assert hd0 == 0 and s0.shape == (72,) and sum(b0["d4_prefix"].values()) > 0
    for t in range(8):
        bt, st, _ = extract_game_features_g3(rot_sgf(sample_sgf, t), "B")
        for fam in ("d4_shape2", "d4_shape3", "d4_prefix", "d4_joseki"):
            assert bt[fam] == b0[fam], f"{fam} not D4-invariant at t={t}"
        assert np.max(np.abs(st - s0)) < 1e-6, f"style72 (including tac24!) not D4-invariant at t={t}: max={np.max(np.abs(st - s0))}"

    # 2. Q13 HD>=2 canonical swap & setup parity (omitted AB + flipped W->B matches explicit AB + unflipped)
    sgf_q13_omitted = "(;SZ[19]HD[2];W[qf];B[pp];W[dd];B[fq])"
    sgf_q13_explicit = "(;SZ[19]HD[2]AB[pd][dp];B[qf];W[pp];B[dd];W[fq])"
    b_om, s_om, hd_om = extract_game_features_g3(sgf_q13_omitted, "B")
    b_ex, s_ex, hd_ex = extract_game_features_g3(sgf_q13_explicit, "B")
    assert hd_om == 2 and hd_ex == 2 and np.max(np.abs(s_om - s_ex)) < 1e-6
    for fam in BAG_FAMILIES:
        assert b_om[fam] == b_ex[fam], f"Q13 HD=2 parity mismatch on {fam}"

    # 3. Shrinkage ZCA whitening & CSLS sanity
    rng = np.random.default_rng(7)
    B = rng.normal(size=(200, 72))
    C = rng.normal(size=(40, 72))
    Q = C + 0.05 * rng.normal(size=(40, 72))
    qc, cc = _compute_whitened_cosines(B, C, Q, lam=0.15)
    assert qc.shape == (40, 40) and cc.shape == (40, 40) and np.mean(np.diag(qc)) > 0.90
    cs = csls_normalize(qc, k=10)
    assert np.all(np.isfinite(cs))

    # 4. Speed sanity (1,000 games replay benchmark equivalent)
    t_b = time.perf_counter()
    for _ in range(100):
        extract_game_features_g3(sample_sgf, "B")
    rate = 100.0 / max(time.perf_counter() - t_b, 1e-9)
    print(f"G3 SELFTEST PASS: 8/8 D4 invariance (d4_prefix/d4_joseki/style48/tac24), Q13 HD>=2 swap parity, ZCA/CSLS ok, ~{rate:.0f} g/s/worker ({time.perf_counter()-t0:.2f}s)", flush=True)


def run_all(args):
    selftest(args)
    build_simulations(args)
    for spec in SIM_SPECS:
        extract_sim(args.out / spec["name"], overwrite=args.overwrite)
    ablate(args)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--training", type=Path, default=INTACT_TRAIN)
        p.add_argument("--assignment", type=Path, default=ASSIGN)
        p.add_argument("--split", type=Path, default=SPLIT)
        p.add_argument("--handoff", type=Path, default=HANDOFF)
        p.add_argument("--official", type=Path, default=OFFICIAL)
        p.add_argument("--final-r4", type=Path, default=FINAL_R4)

    for name, fn in (("selftest", selftest), ("build", build_simulations), ("ablate", ablate)):
        p = sp.add_parser(name); add_common(p); p.set_defaults(func=fn)

    p_f8 = sp.add_parser("eval-fold8-once")
    add_common(p_f8)
    p_f8.add_argument("--force-fold8", action="store_true")
    p_f8.set_defaults(func=eval_fold8_once)

    p_ext = sp.add_parser("extract")
    add_common(p_ext)
    p_ext.add_argument("--overwrite", action="store_true")
    p_ext.set_defaults(func=lambda a: [extract_sim(a.out / s["name"], overwrite=a.overwrite) for s in SIM_SPECS])

    p_off = sp.add_parser("generate-official")
    add_common(p_off)
    p_off.set_defaults(func=generate_official)

    p_all = sp.add_parser("run-all")
    add_common(p_all)
    p_all.add_argument("--overwrite", action="store_true")
    p_all.set_defaults(func=run_all)

    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
