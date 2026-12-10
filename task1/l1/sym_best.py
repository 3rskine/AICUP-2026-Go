#!/usr/bin/env python3
"""SYM_BEST: Self-contained Multi-View Symbolic + Zhai-Lafferty LLR + G2G + Style-72 ZCA Pipeline for Task 1.

Consolidates:
- Canonical Q13 SGF parser (HD>=2 setup stone injection + B<->W move swap guard)
- Style-48 + Go board-replay Tactical-24 = Style-72 D4-invariant vector + ZCA whitening
- 15 multi-view token bag families (D4 shape/joseki/prefix/self, R4 n-grams/pair/prefix, self/opp/context/move-order)
- Exact Zhai-Lafferty Dirichlet LLR with full-query length normalization
- Game-to-game (G2G) sparse + Style-72 logsumexp set matching
- 8 named symbolic bundles -> `mix_all_eq` + `csls20` (FROZEN_DECISION)

Strict Folds 0-7 / zero-leakage design:
- Background statistics come from an optional disjoint `bg_pool.json.gz` or fall back cleanly
  to label-free statistics computed in-memory over the target candidate pool.
- Public and private pools are always scored strictly separately.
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
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from sklearn.preprocessing import normalize

csv.field_size_limit(max(csv.field_size_limit(), 10_000_000))

# ==============================================================================
# Environment-Configurable Paths & Frozen Decision
# ==============================================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(ROOT / "data")))
TRAIN_DIR = Path(os.environ.get("AICUP_TRAIN_DIR", str(DATA_ROOT / "training")))
HANDOFF_DIR = Path(os.environ.get("AICUP_HANDOFF_DIR", str(DATA_ROOT / "handoff")))
OFFICIAL_DIR = Path(os.environ.get("AICUP_T1_OFFICIAL_DIR", str(DATA_ROOT / "official_tests" / "task1")))
SIM2_DIR = Path(os.environ.get("AICUP_T1_SIM2_DIR", str(ROOT / "shared" / "t1_sim2")))
REF_V1_CSV = Path(os.environ.get("AICUP_T1_REF_CSV", str(ROOT / "task1_player_id" / "submission_task1.csv")))
OUT_DIR = Path(os.environ.get("AICUP_T1_OUT_DIR", str(ROOT / "runs" / "sym_best")))
WORKERS = max(1, int(os.environ.get("AICUP_WORKERS", "3")))

FROZEN_DECISION: dict[str, object] = {
    "combo": "mix_all_eq",
    "norm": "csls20",
    "gamma": 0.0,
}

REWARD = np.exp(-np.arange(5, dtype=np.float64))

FAMS = (
    "d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix",
    "r4_n2", "r4_n3", "r4_pair", "r4_prefix",
    "self_n1", "self_n2", "self_n3", "opp_n1", "context_n1",
    "move_order", "d4_self1",
)
BAG_FAMS = FAMS
BAG_FAMILIES = (
    "r4_n3", "self_n3", "r4_pair", "d4_shape3",
    "r4_n2", "d4_shape2", "self_n2", "context_n1", "r4_prefix",
    "d4_prefix", "d4_joseki",
)
G2G_FAMS = ("d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix", "r4_n2", "r4_pair", "self_n1", "self_n2", "context_n1", "d4_self1")
G2G_COLOR_FAMS = ("d4_prefix", "d4_joseki", "r4_pair", "self_n1", "context_n1")
LLR_FAMS = ("d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix", "r4_n2", "r4_pair", "r4_prefix", "self_n1", "self_n2", "context_n1", "d4_self1")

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


def json_load(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def json_dump(path: Path, value, compressed: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compressed:
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=4) as f:
            json.dump(value, f, separators=(",", ":"))
    else:
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def resolve_bg_pool_path(cli_path: str | Path | None = None, sim2_dir: Path | None = None) -> Path | None:
    if cli_path is not None:
        s = str(cli_path).strip()
        if s.lower() in ("", "none", "candidates"):
            return None
        p = Path(s)
        if not p.exists():
            raise FileNotFoundError(f"Requested --bg-pool not found: {p}")
        return p
    env_p = os.environ.get("AICUP_T1_BG_POOL", "").strip()
    if env_p:
        if env_p.lower() in ("none", "candidates"):
            return None
        p = Path(env_p)
        if not p.exists():
            raise FileNotFoundError(f"AICUP_T1_BG_POOL not found: {p}")
        return p
    s2 = sim2_dir if sim2_dir is not None else SIM2_DIR
    for cand in (DATA_ROOT / "bg_pool.json.gz", s2 / "bg_pool.json.gz"):
        if cand.exists():
            return cand
    return None


# ==============================================================================
# Canonical SGF Parsing & Style-72 + Symbolic Feature Extraction
# ==============================================================================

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


def _side_feats_d4(
    pts: list[tuple[int, int]],
    total_all: int,
    resp_dists: list[int],
    end_pts: list[tuple[int, int]],
) -> np.ndarray:
    """48-dim strictly D4-invariant behavioral Go style vector."""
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

    # 2. d4_prefix: exact incremental lexicographical D4 minimization over first k valid moves (k=2..16)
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

    # 4. r4_n2, r4_n3, r4_pair, context_n1, d4_shape2, and d4_joseki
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

    # D4-canonicalized 2-step & 3-step local tactile shape sequences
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


def extract_game_extended(task):
    """Single-pass extraction per game -> (tag, color, hd, bags_dict, s72_vec)."""
    tag, color, sgf, hd = task
    tc = color.upper()
    bags_g3, s72, actual_hd = extract_game_features_g3(sgf, tc, hd)
    _, _, _, moves = parse_canonical_sgf_moves(sgf, actual_hd)

    bags = {f: bags_g3[f] for f in bags_g3 if f in FAMS}
    self_n1 = Counter()
    opp_n1 = Counter()
    move_order = Counter()
    d4_self1 = Counter()

    total = max(1, len(moves))
    for i, (c_up, xy_lo, _pt, idx361) in enumerate(moves):
        bucket = min(9, int(10 * i / total))
        phase3 = 0 if i < 40 else (1 if i < 120 else 2)
        if c_up == tc:
            self_n1[f"s1|{xy_lo}"] += 1
            move_order[f"mo|s|{bucket}|{xy_lo}"] += 1
            if idx361 >= 0:
                ax_t = OCTANT_ANCHORS[idx361][0]
                cx, cy = D4_COORDS[ax_t][idx361]
                d4_self1[f"d4s|{phase3}|{cx},{cy}"] += 1
        else:
            opp_n1[f"o1|{xy_lo}"] += 1
            move_order[f"mo|o|{bucket}|{xy_lo}"] += 1

    bags["self_n1"] = self_n1
    bags["opp_n1"] = opp_n1
    bags["move_order"] = move_order
    bags["d4_self1"] = d4_self1
    return tag, tc, actual_hd, bags, s72


def _g2g_counter(col: str, bgs: dict) -> Counter:
    tgt = Counter()
    for f in G2G_FAMS:
        b = bgs[f]
        if b:
            tgt.update(b)
            if f in G2G_COLOR_FAMS:
                for tk, val in b.items():
                    tgt[f"{col}|{tk}"] += val
    return tgt


def _run_extract_tasks(tasks: list, workers: int):
    if workers <= 1 or len(tasks) < 32:
        for t in tasks:
            yield extract_game_extended(t)
    else:
        chunksize = min(64, max(1, len(tasks) // (workers * 2)))
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for item in pool.map(extract_game_extended, tasks, chunksize=chunksize):
                yield item


# ==============================================================================
# Sparse Vectorization, Zhai-Lafferty LLR, ZCA, & Normalization
# ==============================================================================

def _docs_to_vocab_csr(docs: list[Counter], vocab: dict[str, int]) -> csr_matrix:
    V = len(vocab)
    indptr = np.empty(len(docs) + 1, dtype=np.int64)
    indptr[0] = 0
    ix_chunks, val_chunks = [], []
    cur = 0
    for i, d in enumerate(docs):
        if d:
            locs, vals = [], []
            for k, v in d.items():
                c = vocab.get(k)
                if c is not None:
                    locs.append(c)
                    vals.append(v)
            if locs:
                ix_chunks.append(np.asarray(locs, dtype=np.int32))
                val_chunks.append(np.asarray(vals, dtype=np.float64))
                cur += len(locs)
        indptr[i + 1] = cur
    if cur == 0:
        return csr_matrix((len(docs), V), dtype=np.float64)
    return csr_matrix((np.concatenate(val_chunks), np.concatenate(ix_chunks), indptr), shape=(len(docs), V), dtype=np.float64)


def _sublinear_idf_l2(X: csr_matrix, idf: np.ndarray) -> csr_matrix:
    X = X.tocsr(copy=True)
    if X.nnz == 0:
        return X
    d = X.data
    m = d >= 1.0
    d[m] = 1.0 + np.log(d[m])
    d *= idf[X.indices]
    return normalize(X, norm="l2", copy=False)


def zhai_lafferty_fast_llr(
    pi_bg: np.ndarray,
    C_csr: csr_matrix,
    Qg_csr: csr_matrix,
    q_full_len: np.ndarray,
    mu: float = 180.0,
    burst_log: bool = True,
) -> np.ndarray:
    """Exact Zhai-Lafferty Dirichlet LLR over vocab(C) with exact full-query length normalization."""
    nc, V = C_csr.shape
    ng = Qg_csr.shape[0]
    if V == 0 or nc == 0 or ng == 0:
        return np.zeros((ng, nc), dtype=np.float64)
    C = C_csr.tocsr(copy=True)
    C.data = np.log1p(C.data / (mu * pi_bg[C.indices]))
    c_len = np.asarray(C_csr.sum(axis=1)).ravel()
    len_pen = np.log1p(c_len / mu)

    Qg = Qg_csr.tocsr(copy=True)
    if burst_log and Qg.nnz > 0:
        Qg.data = 1.0 + np.log(np.maximum(Qg.data, 1.0))

    return (Qg @ C.T).toarray() - q_full_len[:, None] * len_pen[None, :]


def aggregate_per_game_to_query(
    game_scores: np.ndarray,
    q_game_slices: list[tuple[int, int]],
    length_norm: bool = False,
) -> np.ndarray:
    nq = len(q_game_slices)
    nc = game_scores.shape[1]
    out = np.zeros((nq, nc), dtype=np.float64)
    for i, (s, e) in enumerate(q_game_slices):
        if e > s:
            v = game_scores[s:e].sum(axis=0)
            if length_norm:
                v /= float(e - s)
            out[i] = v
    return out


def zca_game_vectors(B_s72: np.ndarray, X_s72: np.ndarray, lam: float = 0.15) -> np.ndarray:
    mu = B_s72.mean(axis=0, keepdims=True)
    sd = np.maximum(B_s72.std(axis=0, keepdims=True), 1e-6)
    Bz = (B_s72 - mu) / sd
    Xz = (X_s72 - mu) / sd
    cov = (Bz.T @ Bz) / max(float(len(Bz)), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + float(lam))
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    Xw = Xz @ W
    return normalize(Xw, norm="l2")


def row_z(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (x - mu) / sd


def col_z(a: np.ndarray) -> np.ndarray:
    return row_z(a.T).T


def sym_z(a: np.ndarray) -> np.ndarray:
    return 0.5 * (row_z(a) + col_z(a))


def csls(a: np.ndarray, k: int = 10) -> np.ndarray:
    b = sym_z(a)
    nq, nc = b.shape
    kq = min(k, nc)
    kc = min(k, nq)
    rq = np.partition(b, nc - kq, axis=1)[:, -kq:].mean(axis=1)
    cc = np.partition(b, nq - kc, axis=0)[-kc:, :].mean(axis=0)
    return 2.0 * b - rq[:, None] - cc[None, :]


def unbalanced_sinkhorn(score: np.ndarray, tau: float = 0.3, gamma: float = 0.5, iters: int = 120) -> np.ndarray:
    if gamma <= 0.0:
        return score
    x = row_z(score)
    z = x / max(tau, 1e-6)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(np.clip(z, -60.0, 0.0))
    nq, nc = P.shape
    target_col = float(nq) / float(nc)
    for _ in range(iters):
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        cs = np.maximum(P.sum(axis=0, keepdims=True), 1e-300)
        P *= np.power(target_col / cs, gamma)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    return P


# ==============================================================================
# Background State Preparation & Pool Scoring
# ==============================================================================

def prepare_bg_state(bg_pool: dict[str, list[dict]], workers: int | None = None) -> dict:
    """Extract background statistics in one streaming pass over `bg_pool`."""
    w = WORKERS if workers is None else max(1, int(workers))
    t0 = time.perf_counter()
    bids = sorted(bg_pool.keys())
    tasks = []
    b_slices = []
    g_idx = 0
    for bi, bid in enumerate(bids):
        s = g_idx
        for g in bg_pool[bid]:
            tasks.append((("bg", g_idx, bi), g["color"], g["sgf_content"], int(g["hd"]) if "hd" in g and g["hd"] is not None else None))
            g_idx += 1
        b_slices.append((s, g_idx))

    nbg_g = g_idx
    b_s72 = np.zeros((nbg_g, 72), dtype=np.float32)

    bg_df = {f: Counter() for f in FAMS}
    bg_sum = {f: Counter() for f in FAMS}
    bg_tot = {f: 0.0 for f in FAMS}
    col_df = {f: Counter() for f in FAMS}
    col_sum = {f: Counter() for f in FAMS}
    g2g_game_df = Counter()

    cur_bi = -1
    cur_all = {f: Counter() for f in FAMS}
    cur_b = {f: Counter() for f in FAMS}
    cur_w = {f: Counter() for f in FAMS}

    def flush_player():
        for f in FAMS:
            da = cur_all[f]
            if da:
                df_f = bg_df[f]
                sm_f = bg_sum[f]
                tot_add = 0.0
                for k, v in da.items():
                    df_f[k] += 1
                    sm_f[k] += v
                    tot_add += v
                bg_tot[f] += tot_add
                da.clear()
            for pref, dcol in (("B|", cur_b[f]), ("W|", cur_w[f])):
                if dcol:
                    cdf = col_df[f]
                    csm = col_sum[f]
                    for k, v in dcol.items():
                        pk = pref + k
                        cdf[pk] += 1
                        csm[pk] += v
                    dcol.clear()

    for (_, gi, bi), col, _hd, bgs, v72 in _run_extract_tasks(tasks, w):
        if bi != cur_bi:
            if cur_bi >= 0:
                flush_player()
            cur_bi = bi
        b_s72[gi] = v72
        tgt_col = cur_b if col == "B" else cur_w
        for f in FAMS:
            bgk = bgs[f]
            if bgk:
                cur_all[f].update(bgk)
                tgt_col[f].update(bgk)
        gc_tok = _g2g_counter(col, bgs)
        for k in gc_tok:
            g2g_game_df[k] += 1

    if cur_bi >= 0:
        flush_player()

    del tasks, cur_all, cur_b, cur_w
    gc.collect()
    print(f"[bg_pool] Prepared stats over {len(bids)} players / {nbg_g} games in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "nb": len(bids),
        "nbg_g": nbg_g,
        "b_slices": b_slices,
        "b_s72": b_s72,
        "bg_df": bg_df,
        "bg_sum": bg_sum,
        "bg_tot": bg_tot,
        "col_df": col_df,
        "col_sum": col_sum,
        "g2g_game_df": g2g_game_df,
    }


def _build_bg_state_from_candidates(
    nc: int,
    nc_g: int,
    c_slices: list[tuple[int, int]],
    s72_c: np.ndarray,
    c_all: list[dict],
    c_b: list[dict],
    c_w: list[dict],
    cg_sparse_docs: list[Counter],
) -> dict:
    """Build label-free background stats directly from already-extracted candidate games (zero double extraction)."""
    bg_df = {f: Counter() for f in FAMS}
    bg_sum = {f: Counter() for f in FAMS}
    bg_tot = {f: 0.0 for f in FAMS}
    col_df = {f: Counter() for f in FAMS}
    col_sum = {f: Counter() for f in FAMS}
    g2g_game_df = Counter()

    for f in FAMS:
        df_f = bg_df[f]
        sm_f = bg_sum[f]
        cdf = col_df[f]
        csm = col_sum[f]
        tot = 0.0
        for ci in range(nc):
            da = c_all[ci][f]
            if da:
                for k, v in da.items():
                    df_f[k] += 1
                    sm_f[k] += v
                    tot += v
            db = c_b[ci][f]
            if db:
                for k, v in db.items():
                    pk = "B|" + k
                    cdf[pk] += 1
                    csm[pk] += v
            dw = c_w[ci][f]
            if dw:
                for k, v in dw.items():
                    pk = "W|" + k
                    cdf[pk] += 1
                    csm[pk] += v
        bg_tot[f] = tot

    for doc in cg_sparse_docs:
        for k in doc:
            g2g_game_df[k] += 1

    return {
        "nb": nc,
        "nbg_g": nc_g,
        "b_slices": c_slices,
        "b_s72": s72_c,
        "bg_df": bg_df,
        "bg_sum": bg_sum,
        "bg_tot": bg_tot,
        "col_df": col_df,
        "col_sum": col_sum,
        "g2g_game_df": g2g_game_df,
    }


def g2g_pool_matrix(z: dict, beta_col: float = 0.15, tau_g: float = 0.15, w_s72: float = 0.25) -> np.ndarray:
    g_sp = z["g2g_sparse_sim"].astype(np.float64)
    g_st = z["g2g_s72_sim"].astype(np.float64)
    same_c = (z["q_colors"][:, None] == z["c_colors"][None, :]).astype(np.float64)
    G = (1.0 - w_s72) * g_sp + w_s72 * g_st + beta_col * same_c
    c_slices = z["c_slices"]
    q_slices = z["q_slices"]
    nc, nq = len(c_slices), len(q_slices)
    qg_to_c = np.empty((G.shape[0], nc), dtype=np.float64)
    inv_t = 1.0 / max(tau_g, 1e-4)
    for c_i, (cs, ce) in enumerate(c_slices):
        if ce > cs:
            block = G[:, cs:ce] * inv_t
            qg_to_c[:, c_i] = tau_g * (logsumexp(block, axis=1) - math.log(ce - cs))
        else:
            qg_to_c[:, c_i] = 0.0
    out = np.empty((nq, nc), dtype=np.float64)
    for q_i, (qs, qe) in enumerate(q_slices):
        if qe > qs:
            out[q_i] = qg_to_c[qs:qe].sum(axis=0)
        else:
            out[q_i] = 0.0
    return out


def compute_named_bundles(z: dict) -> dict[str, np.ndarray]:
    g_ngram = np.mean([row_z(z[f"tf_{f}_qc"]) for f in ("self_n1", "self_n2", "r4_n2", "r4_n3")], axis=0)
    g_pref = row_z(z["tf_r4_prefix_qc"])
    g_ctx = np.mean([row_z(z[f"tf_{f}_qc"]) for f in ("context_n1", "opp_n1")], axis=0)
    g_mo = row_z(z["tf_move_order_qc"])
    safe_fixed = 0.25 * (g_ngram + g_pref + g_ctx + g_mo)

    g3_fams = (
        ("d4_shape2", 1.5), ("d4_shape3", 1.3), ("d4_joseki", 1.3), ("d4_prefix", 1.1),
        ("r4_prefix", 0.9), ("r4_n2", 1.0), ("r4_n3", 0.7), ("r4_pair", 1.1),
        ("self_n1", 1.0), ("self_n2", 1.1), ("context_n1", 1.3), ("d4_self1", 1.1),
        ("move_order", 0.7),
    )
    symb_unp = np.zeros_like(safe_fixed)
    wsum = 0.0
    for f, w in g3_fams:
        k = f"tf_{f}_qc"
        if k in z:
            symb_unp += w * row_z(z[k])
            wsum += w
    symb_unp += 1.4 * row_z(z["ent_style72_qc"])
    symb_unp /= (wsum + 1.4)

    symb_colsplit = np.zeros_like(safe_fixed)
    symb_tag = np.zeros_like(safe_fixed)
    ws = wt = 0.0
    for f, w in g3_fams:
        if f"tfcol_{f}_qc" in z:
            symb_colsplit += w * row_z(z[f"tfcol_{f}_qc"])
            ws += w
        if f"tftag_{f}_qc" in z:
            symb_tag += w * row_z(z[f"tftag_{f}_qc"])
            wt += w
    symb_colsplit = (symb_colsplit / max(ws, 1e-9)) * 0.85 + 0.15 * row_z(z["ent_style72_qc"])
    symb_tag = (symb_tag / max(wt, 1e-9)) * 0.85 + 0.15 * row_z(z["ent_style72_qc"])

    llr_fams = (
        ("d4_shape2", 1.5), ("d4_shape3", 1.2), ("d4_joseki", 1.3), ("d4_prefix", 1.2),
        ("r4_prefix", 1.0), ("r4_n2", 1.0), ("r4_pair", 1.1),
        ("self_n1", 0.8), ("self_n2", 1.0), ("context_n1", 1.3), ("d4_self1", 1.0),
    )
    llr_unp = np.zeros_like(safe_fixed)
    llr_tag = np.zeros_like(safe_fixed)
    wu = wlt = 0.0
    for f, w in llr_fams:
        if f"pgllr_{f}_qc" in z:
            llr_unp += w * row_z(z[f"pgllr_{f}_qc"])
            wu += w
        if f"pgllrt_{f}_qc" in z:
            llr_tag += w * row_z(z[f"pgllrt_{f}_qc"])
            wlt += w
    llr_unp /= max(wu, 1e-9)
    llr_tag /= max(wlt, 1e-9)

    g2g_010 = g2g_pool_matrix(z, beta_col=0.10, tau_g=0.10, w_s72=0.25)
    g2g_020 = g2g_pool_matrix(z, beta_col=0.15, tau_g=0.20, w_s72=0.25)

    return {
        "safe_r8_fixed": safe_fixed,
        "symb_unp": symb_unp,
        "symb_colsplit": symb_colsplit,
        "symb_tag": symb_tag,
        "pg_llr_unp": llr_unp,
        "pg_llr_tag": llr_tag,
        "g2g_lse_t10": row_z(g2g_010),
        "g2g_lse_t20": row_z(g2g_020),
    }


def build_combo(bdict: dict[str, np.ndarray], cname: str) -> np.ndarray:
    if cname == "safe_r8_fixed":
        return bdict["safe_r8_fixed"]
    if cname == "symb_unp":
        return bdict["symb_unp"]
    if cname == "symb_col":
        return 0.5 * bdict["symb_colsplit"] + 0.5 * bdict["symb_tag"]
    if cname == "llr_tag":
        return bdict["pg_llr_tag"]
    if cname == "g2g_lse":
        return 0.5 * bdict["g2g_lse_t10"] + 0.5 * bdict["g2g_lse_t20"]
    if cname == "mix_symb_llr":
        return 0.35 * bdict["symb_unp"] + 0.30 * bdict["symb_tag"] + 0.35 * bdict["pg_llr_tag"]
    if cname == "mix_all_eq":
        return 0.20 * bdict["symb_unp"] + 0.20 * bdict["symb_colsplit"] + 0.20 * bdict["symb_tag"] + 0.25 * bdict["pg_llr_tag"] + 0.15 * bdict["g2g_lse_t10"]
    if cname == "mix_llr_heavy":
        return 0.15 * bdict["symb_unp"] + 0.15 * bdict["symb_tag"] + 0.20 * bdict["pg_llr_unp"] + 0.30 * bdict["pg_llr_tag"] + 0.20 * bdict["g2g_lse_t10"]
    raise ValueError(f"Unknown combo: {cname}")


def apply_norm(mat: np.ndarray, norm_name: str) -> np.ndarray:
    if norm_name == "none":
        return np.asarray(mat, dtype=np.float64)
    if norm_name == "row_z":
        return row_z(mat)
    if norm_name == "col_z":
        return col_z(mat)
    if norm_name == "sym_z":
        return sym_z(mat)
    if norm_name.startswith("csls"):
        k = int(norm_name[4:]) if len(norm_name) > 4 else 10
        return csls(mat, k=k)
    raise ValueError(f"Unknown norm: {norm_name}")


def apply_decision(bdict: dict[str, np.ndarray], cfg: dict | None = None) -> np.ndarray:
    if cfg is None:
        cfg = FROZEN_DECISION
    m = build_combo(bdict, str(cfg["combo"]))
    m = apply_norm(m, str(cfg["norm"]))
    gamma = float(cfg.get("gamma", 0.0))
    if gamma > 0.0:
        tau = float(cfg.get("tau", 0.30))
        m = unbalanced_sinkhorn(m, tau=tau, gamma=gamma)
    return m


def score_pool(
    candidates: dict[str, list[dict]],
    questions: dict[str, list[dict]],
    bg_state: dict | None = None,
    truth: dict[str, str] | None = None,
    sizes: dict[str, int] | None = None,
    workers: int | None = None,
    pool_name: str = "pool",
    decision: dict | None = None,
    save_bundles: Path | None = None,
) -> dict:
    """Extract features and compute all symbolic bundles + final score matrix in memory.

    If `bg_state` is None, label-free background statistics are derived directly from the
    already-extracted candidate pool without re-extracting candidate SGFs.
    """
    w = WORKERS if workers is None else max(1, int(workers))
    t0 = time.perf_counter()

    cids = sorted(candidates.keys())
    qids = sorted(questions.keys())
    nc, nq = len(cids), len(qids)

    tasks = []
    c_slices = []
    c_colors = []
    gi = 0
    for ci, cid in enumerate(cids):
        s = gi
        for g in candidates[cid]:
            tasks.append((("c", gi, ci), g["color"], g["sgf_content"], int(g["hd"]) if "hd" in g and g["hd"] is not None else None))
            c_colors.append(0 if g["color"].upper() == "B" else 1)
            gi += 1
        c_slices.append((s, gi))
    nc_g = gi

    q_slices = []
    q_colors = []
    qi_g = 0
    for qi, qid in enumerate(qids):
        s = qi_g
        for g in questions[qid]:
            tasks.append((("q", qi_g, qi), g["color"], g["sgf_content"], int(g["hd"]) if "hd" in g and g["hd"] is not None else None))
            q_colors.append(0 if g["color"].upper() == "B" else 1)
            qi_g += 1
        q_slices.append((s, qi_g))
    nq_g = qi_g

    c_all = [{f: Counter() for f in FAMS} for _ in cids]
    c_b = [{f: Counter() for f in FAMS} for _ in cids]
    c_w = [{f: Counter() for f in FAMS} for _ in cids]
    q_all = [{f: Counter() for f in FAMS} for _ in qids]
    q_b = [{f: Counter() for f in FAMS} for _ in qids]
    q_w = [{f: Counter() for f in FAMS} for _ in qids]

    c_nb = np.zeros(nc, dtype=np.int32)
    c_nw = np.zeros(nc, dtype=np.int32)
    q_nb = np.zeros(nq, dtype=np.int32)
    q_nw = np.zeros(nq, dtype=np.int32)

    s72_c = np.zeros((nc_g, 72), dtype=np.float32)
    s72_q = np.zeros((nq_g, 72), dtype=np.float32)

    cg_sparse_docs: list[Counter] = [None] * nc_g  # type: ignore[list-item]
    qg_sparse_docs: list[Counter] = [None] * nq_g  # type: ignore[list-item]
    q_game_llr: list[tuple[str, dict]] = [None] * nq_g  # type: ignore[list-item]

    for (kind, gi_x, ei), col, _hd, bgs, v72 in _run_extract_tasks(tasks, w):
        g_cnt = _g2g_counter(col, bgs)
        if kind == "c":
            s72_c[gi_x] = v72
            cg_sparse_docs[gi_x] = g_cnt
            tgt_all = c_all[ei]
            tgt_col = c_b[ei] if col == "B" else c_w[ei]
            if col == "B":
                c_nb[ei] += 1
            else:
                c_nw[ei] += 1
            for f in FAMS:
                bf = bgs[f]
                if bf:
                    tgt_all[f].update(bf)
                    tgt_col[f].update(bf)
        else:
            s72_q[gi_x] = v72
            qg_sparse_docs[gi_x] = g_cnt
            q_game_llr[gi_x] = (col, {f: bgs[f] for f in LLR_FAMS})
            tgt_all = q_all[ei]
            tgt_col = q_b[ei] if col == "B" else q_w[ei]
            if col == "B":
                q_nb[ei] += 1
            else:
                q_nw[ei] += 1
            for f in FAMS:
                bf = bgs[f]
                if bf:
                    tgt_all[f].update(bf)
                    tgt_col[f].update(bf)

    del tasks
    t_ext = time.perf_counter() - t0
    print(f"[{pool_name}] Extracted {nc_g + nq_g} games ({nc} cands, {nq} queries) in {t_ext:.1f}s (workers={w})", flush=True)

    if bg_state is None:
        bg_state = _build_bg_state_from_candidates(nc, nc_g, c_slices, s72_c, c_all, c_b, c_w, cg_sparse_docs)
        print(f"[{pool_name}] Built label-free background stats directly from {nc} candidates ({nc_g} games)", flush=True)

    nb = bg_state["nb"]
    nbg_g = bg_state["nbg_g"]

    payload: dict[str, np.ndarray] = {
        "cids": np.asarray(cids),
        "qids": np.asarray(qids),
        "c_nb": c_nb,
        "c_nw": c_nw,
        "q_nb": q_nb,
        "q_nw": q_nw,
        "c_colors": np.asarray(c_colors, dtype=np.int8),
        "q_colors": np.asarray(q_colors, dtype=np.int8),
        "c_slices": np.asarray(c_slices, dtype=np.int32),
        "q_slices": np.asarray(q_slices, dtype=np.int32),
    }
    if truth is not None:
        clut = {c: i for i, c in enumerate(cids)}
        payload["truth_indices"] = np.asarray([clut[truth[q]] for q in qids], dtype=np.int64)
    if sizes is not None:
        payload["query_sizes"] = np.asarray([int(sizes[q]) for q in qids], dtype=np.int64)

    # 1. G2G sparse cosine similarity (vocab from C + bg_game_df IDF)
    g2g_keys = sorted({k for d in cg_sparse_docs for k in d})
    g2g_vocab = {k: i for i, k in enumerate(g2g_keys)}
    g2g_df_bg = bg_state["g2g_game_df"]
    g2g_idf = np.asarray([math.log((nbg_g + 1.0) / (g2g_df_bg.get(k, 0) + 1.0)) + 1.0 for k in g2g_keys], dtype=np.float64)
    Cg_sp = _docs_to_vocab_csr(cg_sparse_docs, g2g_vocab)
    Qg_sp = _docs_to_vocab_csr(qg_sparse_docs, g2g_vocab)
    del cg_sparse_docs, qg_sparse_docs, g2g_keys
    payload["g2g_sparse_sim"] = (_sublinear_idf_l2(Qg_sp, g2g_idf) @ _sublinear_idf_l2(Cg_sp, g2g_idf).T).toarray().astype(np.float32)
    del Cg_sp, Qg_sp, g2g_vocab, g2g_idf

    # 2. Style72 ZCA (per-game & per-entity)
    b_s72 = bg_state["b_s72"]
    b_slices = bg_state["b_slices"]
    C_z72 = zca_game_vectors(b_s72, s72_c, lam=0.15)
    Q_z72 = zca_game_vectors(b_s72, s72_q, lam=0.15)
    payload["g2g_s72_sim"] = (Q_z72 @ C_z72.T).astype(np.float32)
    for ftag, sl in (("style48", slice(0, 48)), ("tac24", slice(48, 72)), ("style72", slice(0, 72))):
        dim = sl.stop - sl.start
        b_ent = np.vstack([b_s72[s:e, sl].mean(axis=0) if e > s else np.zeros(dim, dtype=np.float32) for s, e in b_slices])
        c_ent = np.vstack([s72_c[s:e, sl].mean(axis=0) if e > s else np.zeros(dim, dtype=np.float32) for s, e in c_slices])
        q_ent = np.vstack([s72_q[s:e, sl].mean(axis=0) if e > s else np.zeros(dim, dtype=np.float32) for s, e in q_slices])
        payload[f"ent_{ftag}_qc"] = (zca_game_vectors(b_ent, q_ent, lam=0.15) @ zca_game_vectors(b_ent, c_ent, lam=0.15).T).astype(np.float32)

    cand_has_b = c_nb > 0
    cand_has_w = c_nw > 0
    tot_q = np.maximum(q_nb + q_nw, 1).astype(np.float64)
    wb = (q_nb / tot_q)[:, None]
    ww = (q_nw / tot_q)[:, None]

    def merge_color_docs(d_b, d_w, fam):
        out = []
        for db, dw in zip(d_b, d_w):
            c = Counter(db[fam])
            c.update(dw[fam])
            for k, v in db[fam].items():
                c[f"B|{k}"] += v
            for k, v in dw[fam].items():
                c[f"W|{k}"] += v
            out.append(c)
        return out

    alpha_floor = 0.25
    # 3. Per-family TF-IDF + color-aware + Zhai-Lafferty per-game LLR
    for fam in FAMS:
        c_docs = [x[fam] for x in c_all]
        q_docs = [x[fam] for x in q_all]
        keys_u = sorted({k for d in c_docs for k in d})
        vocab_u = {k: i for i, k in enumerate(keys_u)}
        V = len(vocab_u)
        bg_df_f = bg_state["bg_df"][fam]
        bg_sm_f = bg_state["bg_sum"][fam]

        if V > 0:
            idf = np.asarray([math.log((nb + 1.0) / (bg_df_f.get(k, 0) + 1.0)) + 1.0 for k in keys_u], dtype=np.float64)
            C_csr = _docs_to_vocab_csr(c_docs, vocab_u)
            Q_csr = _docs_to_vocab_csr(q_docs, vocab_u)
            payload[f"tf_{fam}_qc"] = (_sublinear_idf_l2(Q_csr, idf) @ _sublinear_idf_l2(C_csr, idf).T).toarray().astype(np.float32)

            Cb_tf = _docs_to_vocab_csr([x[fam] for x in c_b], vocab_u)
            Qb_tf = _docs_to_vocab_csr([x[fam] for x in q_b], vocab_u)
            Cw_tf = _docs_to_vocab_csr([x[fam] for x in c_w], vocab_u)
            Qw_tf = _docs_to_vocab_csr([x[fam] for x in q_w], vocab_u)
            Sb = (_sublinear_idf_l2(Qb_tf, idf) @ _sublinear_idf_l2(Cb_tf, idf).T).toarray()
            Sw = (_sublinear_idf_l2(Qw_tf, idf) @ _sublinear_idf_l2(Cw_tf, idf).T).toarray()
            for S_col, chas in ((Sb, cand_has_b), (Sw, cand_has_w)):
                if not chas.all():
                    if chas.any():
                        valid_mean = np.where(chas[None, :], S_col, np.nan)
                        rm = np.nan_to_num(np.nanmean(valid_mean, axis=1, keepdims=True), nan=0.0)
                        S_col[:, ~chas] = rm
                    else:
                        S_col.fill(0.0)
            payload[f"tfcol_{fam}_qc"] = (wb * Sb + ww * Sw).astype(np.float32)
            del Cb_tf, Qb_tf, Cw_tf, Qw_tf, Sb, Sw, Q_csr
        else:
            payload[f"tf_{fam}_qc"] = np.zeros((nq, nc), dtype=np.float32)
            payload[f"tfcol_{fam}_qc"] = np.zeros((nq, nc), dtype=np.float32)

        ct = merge_color_docs(c_b, c_w, fam)
        qt = merge_color_docs(q_b, q_w, fam)
        keys_t = sorted({k for d in ct for k in d})
        vocab_t = {k: i for i, k in enumerate(keys_t)}
        Vt = len(vocab_t)
        col_df_f = bg_state["col_df"][fam]
        col_sm_f = bg_state["col_sum"][fam]

        if Vt > 0:
            idft = np.asarray(
                [math.log((nb + 1.0) / ((col_df_f.get(k, 0) if (k.startswith("B|") or k.startswith("W|")) else bg_df_f.get(k, 0)) + 1.0)) + 1.0 for k in keys_t],
                dtype=np.float64,
            )
            Ct_csr = _docs_to_vocab_csr(ct, vocab_t)
            Qt_csr = _docs_to_vocab_csr(qt, vocab_t)
            payload[f"tftag_{fam}_qc"] = (_sublinear_idf_l2(Qt_csr, idft) @ _sublinear_idf_l2(Ct_csr, idft).T).toarray().astype(np.float32)
            del Qt_csr
        else:
            payload[f"tftag_{fam}_qc"] = np.zeros((nq, nc), dtype=np.float32)

        if fam in LLR_FAMS:
            if V > 0:
                qg_unp = [q_game_llr[i][1][fam] for i in range(nq_g)]
                q_full_len = np.asarray([sum(1.0 + math.log(max(float(v), 1.0)) for v in d.values()) for d in qg_unp], dtype=np.float64)
                Qgl_csr = _docs_to_vocab_csr(qg_unp, vocab_u)
                denom_u = float(bg_state["bg_tot"][fam]) + alpha_floor * float(max(len(bg_sm_f), V))
                pi_u = np.asarray([(bg_sm_f.get(k, 0.0) + alpha_floor) / denom_u for k in keys_u], dtype=np.float64)
                g_llr = zhai_lafferty_fast_llr(pi_u, C_csr, Qgl_csr, q_full_len, mu=180.0, burst_log=True)
                payload[f"pgllr_{fam}_qc"] = aggregate_per_game_to_query(g_llr, q_slices, length_norm=False).astype(np.float32)
                del Qgl_csr, g_llr
            else:
                payload[f"pgllr_{fam}_qc"] = np.zeros((nq, nc), dtype=np.float32)

            if Vt > 0:
                qg_tag = []
                for i in range(nq_g):
                    col_i, d_map = q_game_llr[i]
                    dc = Counter(d_map[fam])
                    for tk, val in d_map[fam].items():
                        dc[f"{col_i}|{tk}"] += val
                    qg_tag.append(dc)
                qt_full_len = np.asarray([sum(1.0 + math.log(max(float(v), 1.0)) for v in d.values()) for d in qg_tag], dtype=np.float64)
                Qglt_csr = _docs_to_vocab_csr(qg_tag, vocab_t)
                denom_t = 2.0 * float(bg_state["bg_tot"][fam]) + alpha_floor * float(max(len(bg_sm_f) + len(col_sm_f), Vt))
                pi_t = np.asarray(
                    [((col_sm_f.get(k, 0.0) if (k.startswith("B|") or k.startswith("W|")) else bg_sm_f.get(k, 0.0)) + alpha_floor) / denom_t for k in keys_t],
                    dtype=np.float64,
                )
                g_llrt = zhai_lafferty_fast_llr(pi_t, Ct_csr, Qglt_csr, qt_full_len, mu=180.0, burst_log=True)
                payload[f"pgllrt_{fam}_qc"] = aggregate_per_game_to_query(g_llrt, q_slices, length_norm=False).astype(np.float32)
                del qg_tag, Qglt_csr, g_llrt
            else:
                payload[f"pgllrt_{fam}_qc"] = np.zeros((nq, nc), dtype=np.float32)

        if V > 0:
            del C_csr
        if Vt > 0:
            del Ct_csr
        del ct, qt

    if save_bundles is not None:
        save_bundles.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_bundles, **payload)
        print(f"[{pool_name}] Saved view bundles -> {save_bundles}", flush=True)

    del c_all, c_b, c_w, q_all, q_b, q_w, q_game_llr
    gc.collect()

    bundles = compute_named_bundles(payload)
    final_score = apply_decision(bundles, decision)

    k_top = min(5, nc)
    order = np.argsort(-final_score, axis=1, kind="stable")[:, :k_top]
    top5 = {qid: [cids[int(ix[k])] for k in range(k_top)] for qid, ix in zip(qids, order)}

    print(f"[{pool_name}] Scored {nq} queries x {nc} candidates in {time.perf_counter()-t0:.1f}s total", flush=True)
    return {
        "cids": cids,
        "qids": qids,
        "score": final_score,
        "bundles": bundles,
        "views": payload,
        "top5": top5,
    }


def eval_score_matrix(mat: np.ndarray, truth_idx: np.ndarray, sizes: np.ndarray) -> dict:
    ranks = np.argsort(-mat, axis=1, kind="stable")[:, :5]
    hits = ranks == truth_idx[:, None]
    rew = np.zeros(len(truth_idx), dtype=np.float64)
    for k in range(5):
        rew[hits[:, k]] = REWARD[k]
    t1 = hits[:, 0].mean()
    t5 = hits.any(axis=1).mean()
    by_q = {int(sz): float(rew[sizes == sz].mean()) for sz in sorted(set(int(x) for x in sizes))}
    return {"reward": float(rew.mean()), "top1": float(t1), "top5": float(t5), "by_k": by_q}


def write_predictions_csv(
    out_csv: Path,
    qids: list[str],
    cids: list[str],
    score: np.ndarray,
    extra_rows: list[dict] | None = None,
) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if len(cids) < 5:
        raise ValueError(f"Need at least 5 candidates for top-5 CSV, got {len(cids)}")
    rows: list[dict[str, str]] = list(extra_rows) if extra_rows else []
    order = np.argsort(-score, axis=1, kind="stable")[:, :5]
    for qid, ix in zip(qids, order):
        rows.append({"question_id": qid, **{f"top_{k+1}": cids[int(ix[k])] for k in range(5)}})
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return out_csv


# ==============================================================================
# Official Test2 & Strict F0-7 Background Pool Helpers
# ==============================================================================

def read_official_pool(official_dir: Path, prefix: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    suff = "public" if prefix == "pub2_" else "private"
    cand_csv = official_dir / f"player_identification_candidates2_{suff}.csv"
    test_csv = official_dir / f"player_identification_test2_{suff}.csv"
    if not cand_csv.exists():
        raise FileNotFoundError(f"Missing official candidate CSV: {cand_csv}")
    if not test_csv.exists():
        raise FileNotFoundError(f"Missing official test CSV: {test_csv}")
    with cand_csv.open("r", encoding="utf-8-sig", newline="") as f:
        cr = list(csv.DictReader(f))
    with test_csv.open("r", encoding="utf-8-sig", newline="") as f:
        qr = list(csv.DictReader(f))
    c: dict[str, list[dict]] = defaultdict(list)
    for r in cr:
        c[r["player_id"]].append({"game_id": r["game_id"], "sgf_content": r["sgf_content"], "color": r["color"].upper()})
    q: dict[str, list[dict]] = {}
    for r in qr:
        n = int(r["num_games"])
        qid = r["question_id"]
        q[qid] = [{"game_id": f"{qid}_{i}", "sgf_content": r[f"sgf_{i}"], "color": r[f"color_{i}"].upper()} for i in range(1, n + 1)]
    return dict(c), q


def build_bg_pool_from_training(
    train_dir: Path,
    assign_json: Path,
    out_path: Path,
    sim2_dir: Path | None = None,
    max_players: int = 600,
    games_per_color: int = 15,
    seed: int = 2026111299,
) -> Path:
    """Build a Folds 0-7 only HD<=1 B+W background pool (`bg_pool.json.gz`)."""
    t0 = time.perf_counter()
    assign = json.loads(assign_json.read_text(encoding="utf-8"))
    f07_map = {str(p): int(f) for p, f in assign["train_player_fold"].items()}
    f07_set = {p for p, f in f07_map.items() if 0 <= f <= 7}

    excluded_cids: set[str] = set()
    if sim2_dir is not None and sim2_dir.exists():
        for fname in ("sim2_tuning.json.gz", "sim2_confirm_notruth.json.gz"):
            sp = sim2_dir / fname
            if sp.exists():
                d = json_load(sp)
                excluded_cids.update(str(c) for c in d.get("cids", []))

    files = sorted(train_dir.glob("train_*.csv"))
    if not files:
        raise FileNotFoundError(f"No train_*.csv files found in {train_dir}")

    bw_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for path in files:
        with open(path, "rb") as fh:
            sz = fh.seek(0, 2)
            if not sz:
                continue
            fh.seek(0)
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = mm.find(b"\n") + 1
                while pos < sz:
                    end = mm.find(b"\n", pos)
                    if end < 0:
                        end = sz
                    c1 = mm.find(b",", pos, end)
                    c2 = mm.find(b",", c1 + 1, end)
                    c3 = mm.find(b",", c2 + 1, end)
                    c4 = mm.find(b",", c3 + 1, end)
                    pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                    if pid in f07_set and pid not in excluded_cids:
                        col = mm[c3 + 1 : c4].decode("utf-8").strip().strip('"').upper()
                        if col in ("B", "W"):
                            m = HD_RE_BYTES.search(mm[c4 + 1 : min(end, c4 + 140)])
                            hd = int(m.group(1)) if m else 0
                            if hd <= 1:
                                bw_counts[pid][0 if col == "B" else 1] += 1
                    pos = end + 1

    eligible = sorted(p for p, (b, w) in bw_counts.items() if b >= games_per_color and w >= games_per_color)
    if not eligible:
        raise RuntimeError(f"No Folds 0-7 players with >= {games_per_color} B and W HD<=1 games in {train_dir}")
    rng = random.Random(seed)
    perm = eligible.copy()
    rng.shuffle(perm)
    selected = sorted(perm[:max_players])
    selected_set = set(selected)

    records: dict[str, dict[str, list[dict]]] = defaultdict(lambda: {"B": [], "W": []})
    for path in files:
        with open(path, "rb") as fh:
            sz = fh.seek(0, 2)
            if not sz:
                continue
            fh.seek(0)
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = mm.find(b"\n") + 1
                while pos < sz:
                    end = mm.find(b"\n", pos)
                    if end < 0:
                        end = sz
                    c1 = mm.find(b",", pos, end)
                    pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                    if pid in selected_set:
                        c2 = mm.find(b",", c1 + 1, end)
                        c3 = mm.find(b",", c2 + 1, end)
                        c4 = mm.find(b",", c3 + 1, end)
                        col = mm[c3 + 1 : c4].decode("utf-8").strip().strip('"').upper()
                        if col in ("B", "W"):
                            m = HD_RE_BYTES.search(mm[c4 + 1 : min(end, c4 + 140)])
                            hd = int(m.group(1)) if m else 0
                            if hd <= 1:
                                row = next(csv.reader([mm[pos:end].decode("utf-8")]))
                                records[pid][col].append({
                                    "game_id": str(row[1]),
                                    "color": col,
                                    "hd": hd,
                                    "sgf_content": row[4],
                                })
                    pos = end + 1

    bg_pool: dict[str, list[dict]] = {}
    for pid in selected:
        for col in ("B", "W"):
            records[pid][col].sort(key=lambda g: (g["game_id"], hashlib.sha256(g["sgf_content"].encode("utf-8")).digest()))
        bs = rng.sample(records[pid]["B"], games_per_color)
        ws = rng.sample(records[pid]["W"], games_per_color)
        gs = bs + ws
        rng.shuffle(gs)
        bg_pool[pid] = [{"game_id": g["game_id"], "sgf_content": g["sgf_content"], "color": g["color"], "hd": g["hd"]} for g in gs]

    json_dump(out_path, bg_pool, compressed=True)
    print(f"[build-bg-pool] Saved {len(bg_pool)} F0-7 players ({sum(len(v) for v in bg_pool.values())} games) -> {out_path} in {time.perf_counter()-t0:.1f}s", flush=True)
    return out_path


# ==============================================================================
# Self-Test Suite
# ==============================================================================

def _transform_sgf_d4(moves_list: list[tuple[str, int, int]], t: int) -> str:
    parts = ["(;FF[4]GM[1]SZ[19]HD[0]"]
    for col, c, r in moves_list:
        c2, r2 = _rot_pt(c, r, t)
        parts.append(f";{col}[{chr(97 + c2)}{chr(97 + r2)}]")
    parts.append(")")
    return "".join(parts)


def run_selftest(tmp_dir: Path | None = None) -> None:
    print("[selftest] 1/4 Checking D4 invariance (style72 + d4_* token bags)...", flush=True)
    # Asymmetric game with captures, ko-like shape, corner approaches, and cross-cuts
    base_moves = [
        ("B", 3, 15), ("W", 15, 3), ("B", 16, 15), ("W", 2, 3),
        ("B", 5, 16), ("W", 2, 5), ("B", 3, 5), ("W", 4, 5),
        ("B", 3, 4), ("W", 3, 6), ("B", 4, 6), ("W", 2, 4),
        ("B", 2, 6), ("W", 3, 3), ("B", 1, 5), ("W", 5, 5),
        ("B", 4, 4), ("W", 6, 4), ("B", 14, 15), ("W", 15, 13),
        ("B", 13, 16), ("W", 16, 13), ("B", 15, 14), ("W", 14, 14),
    ]
    sgf0 = _transform_sgf_d4(base_moves, 0)
    _, _, _, b0, s0 = extract_game_extended(("t0", "B", sgf0, 0))
    d4_keys = ("d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix", "d4_self1")
    for t in range(1, 8):
        sgft = _transform_sgf_d4(base_moves, t)
        _, _, _, bt, st = extract_game_extended((f"t{t}", "B", sgft, 0))
        if not np.allclose(s0, st, atol=1e-5):
            diff = float(np.max(np.abs(s0 - st)))
            raise AssertionError(f"D4 style72 mismatch for transform {t}: max_diff={diff}")
        for fk in d4_keys:
            if b0[fk] != bt[fk]:
                raise AssertionError(f"D4 bag mismatch for {fk} transform {t}: {b0[fk]} vs {bt[fk]}")
    print("  PASS: All 8 D4 dihedral transforms match exactly on style72 and all d4_* bags.", flush=True)

    print("[selftest] 2/4 Checking Canonical Q13 HD>=2 setup + B<->W swap...", flush=True)
    sgf_hd3_nosetup = "(;FF[4]GM[1]SZ[19]HD[3];B[qf];W[nc];B[dj];W[pp])"
    hd_a, ab_a, aw_a, mv_a = parse_canonical_sgf_moves(sgf_hd3_nosetup)
    assert hd_a == 3 and len(ab_a) == 3 and len(aw_a) == 0
    assert [m[0] for m in mv_a] == ["W", "B", "W", "B"], f"Expected swap, got {mv_a}"

    sgf_hd2_withsetup = "(;FF[4]GM[1]SZ[19]HD[2]AB[pd][dp];W[qf];B[nc])"
    hd_b, ab_b, aw_b, mv_b = parse_canonical_sgf_moves(sgf_hd2_withsetup)
    assert hd_b == 2 and len(ab_b) == 2
    assert [m[0] for m in mv_b] == ["W", "B"], f"Unexpected double-swap: {mv_b}"

    sgf_hd1 = "(;FF[4]GM[1]SZ[19]HD[1];B[pd];W[dp])"
    hd_c, ab_c, _, mv_c = parse_canonical_sgf_moves(sgf_hd1)
    assert hd_c == 1 and len(ab_c) == 0 and [m[0] for m in mv_c] == ["B", "W"]
    print("  PASS: Q13 HD>=2 swap and AB setup preservation verified.", flush=True)

    print("[selftest] 3/4 Checking Zhai-Lafferty LLR, TF-IDF, CSLS & Sinkhorn math...", flush=True)
    vocab = {"a": 0, "b": 1, "c": 2}
    c_docs = [Counter({"a": 4, "b": 1}), Counter({"b": 3, "c": 2})]
    q_docs = [Counter({"a": 2, "c": 1}), Counter({"b": 5})]
    C_csr = _docs_to_vocab_csr(c_docs, vocab)
    Q_csr = _docs_to_vocab_csr(q_docs, vocab)
    idf = np.array([1.2, 0.8, 1.5], dtype=np.float64)
    X_tf = _sublinear_idf_l2(C_csr, idf).toarray()
    assert np.allclose(np.linalg.norm(X_tf, axis=1), 1.0, atol=1e-12)

    pi_bg = np.array([0.4, 0.35, 0.25], dtype=np.float64)
    mu = 180.0
    q_full_len = np.asarray([sum(1.0 + math.log(max(float(v), 1.0)) for v in d.values()) for d in q_docs], dtype=np.float64)
    fast_llr = zhai_lafferty_fast_llr(pi_bg, C_csr, Q_csr, q_full_len, mu=mu, burst_log=True)
    # Brute-force reference
    ref_llr = np.zeros((2, 2), dtype=np.float64)
    for qi, qd in enumerate(q_docs):
        ql = sum(1.0 + math.log(float(v)) for v in qd.values())
        for ci, cd in enumerate(c_docs):
            cl = sum(cd.values())
            s = 0.0
            for k, v in qd.items():
                qw = 1.0 + math.log(float(v))
                s += qw * math.log(1.0 + cd.get(k, 0) / (mu * pi_bg[vocab[k]]))
            ref_llr[qi, ci] = s - ql * math.log(1.0 + cl / mu)
    assert np.allclose(fast_llr, ref_llr, atol=1e-10), f"LLR mismatch: {fast_llr} vs {ref_llr}"

    rng = np.random.default_rng(42)
    M = rng.normal(size=(8, 12))
    rz = row_z(M)
    cz = col_z(M)
    assert np.allclose(rz.mean(axis=1), 0.0, atol=1e-12)
    assert np.allclose(rz.std(axis=1), 1.0, atol=1e-12)
    assert np.allclose(cz.mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(sym_z(M), 0.5 * (rz + cz), atol=1e-12)
    b = sym_z(M)
    rq = np.sort(b, axis=1)[:, -4:].mean(axis=1)
    cc = np.sort(b, axis=0)[-4:, :].mean(axis=0)
    assert np.allclose(csls(M, k=4), 2.0 * b - rq[:, None] - cc[None, :], atol=1e-12)
    P = unbalanced_sinkhorn(M, tau=0.3, gamma=0.5, iters=50)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-10) and np.all(P >= 0.0)
    assert np.allclose(unbalanced_sinkhorn(M, gamma=0.0), M)
    print("  PASS: TF-IDF L2, Zhai-Lafferty LLR, row_z/col_z/sym_z/CSLS, and Sinkhorn verified.", flush=True)

    print("[selftest] 4/4 Checking end-to-end tiny pool scoring + CSV output...", flush=True)
    rng_py = random.Random(12345)
    players = [f"p_{i}" for i in range(6)]
    player_sigs = []
    for i in range(6):
        c0 = 2 + (i % 3)
        r0 = 2 + (i // 3) * 2
        sig = [
            (c0, r0), (16 - c0, 16 - r0), (c0 + 2, r0 + 1), (15 - c0, 3 + r0),
            (4 + (i % 2), 14 - (i % 3)), (10 + i % 4, 10 - i % 4), (6 + i, 5), (12 - i, 13),
        ]
        player_sigs.append(sig)

    def make_sgf(sig, color: str, jitter: int, hd: int = 0) -> str:
        opp = "W" if color == "B" else "B"
        pts_all = []
        for idx_m, (cc, rr) in enumerate(sig):
            oc = max(0, min(18, 18 - cc + ((jitter + idx_m) % 3 - 1)))
            orr = max(0, min(18, 18 - rr + ((jitter * 2 + idx_m) % 3 - 1)))
            if color == "B":
                pts_all.append(("B", cc, rr))
                pts_all.append(("W", oc, orr))
            else:
                pts_all.append(("W", cc, rr))
                pts_all.append(("B", oc, orr))
        body = "".join(f";{c}[{chr(97 + x)}{chr(97 + y)}]" for c, x, y in pts_all)
        return f"(;FF[4]GM[1]SZ[19]HD[{hd}]{body})"

    cands = {}
    for idx_p, pid in enumerate(players):
        gs = []
        for g_i in range(4):
            col = "B" if g_i % 2 == 0 else "W"
            hd_val = 2 if (idx_p == 0 and g_i == 3) else 0
            gs.append({"game_id": f"{pid}_g{g_i}", "color": col, "hd": hd_val, "sgf_content": make_sgf(player_sigs[idx_p], col, g_i, hd=hd_val)})
        cands[pid] = gs

    qs = {
        "q_0": [{"game_id": "q0_0", "color": "B", "hd": 0, "sgf_content": make_sgf(player_sigs[0], "B", 9)}],
        "q_1": [
            {"game_id": "q1_0", "color": "W", "hd": 0, "sgf_content": make_sgf(player_sigs[2], "W", 7)},
            {"game_id": "q1_1", "color": "B", "hd": 0, "sgf_content": make_sgf(player_sigs[2], "B", 8)},
        ],
        "q_2": [
            {"game_id": "q2_0", "color": "B", "hd": 0, "sgf_content": make_sgf(player_sigs[4], "B", 5)},
            {"game_id": "q2_1", "color": "W", "hd": 0, "sgf_content": make_sgf(player_sigs[4], "W", 6)},
            {"game_id": "q2_2", "color": "B", "hd": 0, "sgf_content": make_sgf(player_sigs[4], "B", 4)},
        ],
    }

    res = score_pool(cands, qs, bg_state=None, workers=1, pool_name="selftest_candbg")
    assert res["score"].shape == (3, 6)
    assert np.all(np.isfinite(res["score"]))
    assert res["top5"]["q_0"][0] == "p_0", f"Expected p_0 top1 for q_0, got {res['top5']['q_0']}"
    assert res["top5"]["q_1"][0] == "p_2", f"Expected p_2 top1 for q_1, got {res['top5']['q_1']}"
    assert res["top5"]["q_2"][0] == "p_4", f"Expected p_4 top1 for q_2, got {res['top5']['q_2']}"

    # Also test explicit bg_pool + prepare_bg_state + CSV output
    bg_pool = {f"bg_{i}": cands[players[i]] for i in range(4)}
    bg_st = prepare_bg_state(bg_pool, workers=1)
    res_bg = score_pool(cands, qs, bg_state=bg_st, workers=1, pool_name="selftest_withbg")
    assert np.all(np.isfinite(res_bg["score"]))
    for qid, top in res_bg["top5"].items():
        assert len(top) == 5 and len(set(top)) == 5 and set(top) <= set(cands.keys())

    if tmp_dir is not None:
        tmp_csv = tmp_dir / "selftest_preds.csv"
        write_predictions_csv(tmp_csv, res["qids"], res["cids"], res["score"])
        raw = tmp_csv.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), "CSV must not contain UTF-8 BOM"
        assert b"\r\n" not in raw, "CSV must use LF line endings"
        tmp_csv.unlink(missing_ok=True)
    print("  PASS: End-to-end tiny pool scoring and CSV formatting verified.", flush=True)
    print("[selftest] ALL CHECKS PASSED.", flush=True)


# ==============================================================================
# CLI Subcommands
# ==============================================================================

def cmd_sim2(args) -> None:
    sim2_dir = Path(args.sim2_dir)
    sim_file = sim2_dir / ("sim2_tuning.json.gz" if args.set == "tuning" else "sim2_confirm_notruth.json.gz")
    if not sim_file.exists():
        raise FileNotFoundError(f"SIM2 file not found: {sim_file}")

    bg_path = resolve_bg_pool_path(args.bg_pool, sim2_dir=sim2_dir)
    bg_state = None
    if bg_path is not None:
        print(f"[sim2] Loading background pool: {bg_path}", flush=True)
        bg_pool = json_load(bg_path)
        bg_state = prepare_bg_state(bg_pool, workers=args.workers)
        del bg_pool
        gc.collect()
    else:
        print("[sim2] No bg_pool.json.gz found; falling back cleanly to label-free candidate background stats.", flush=True)

    print(f"[sim2] Loading {sim_file}...", flush=True)
    sim = json_load(sim_file)
    save_b = Path(args.save_bundles) if args.save_bundles else None
    res = score_pool(
        candidates=sim["candidates"],
        questions=sim["questions"],
        bg_state=bg_state,
        truth=sim.get("truth"),
        sizes=sim.get("sizes"),
        workers=args.workers,
        pool_name=f"sim2_{args.set}",
        decision=FROZEN_DECISION,
        save_bundles=save_b,
    )

    out_csv = Path(args.out) if args.out else (OUT_DIR / f"preds_{args.set}.csv")
    write_predictions_csv(out_csv, res["qids"], res["cids"], res["score"])
    print(f"[sim2] Wrote {len(res['qids'])} predictions -> {out_csv}", flush=True)

    if "truth" in sim and sim["truth"] is not None:
        clut = {c: i for i, c in enumerate(res["cids"])}
        truth_idx = np.asarray([clut[sim["truth"][q]] for q in res["qids"]], dtype=np.int64)
        sz_arr = np.asarray([int(sim["sizes"][q]) for q in res["qids"]], dtype=np.int64)
        ev = eval_score_matrix(res["score"], truth_idx, sz_arr)
        print(f"[sim2] Local {args.set} reward={ev['reward']:.6f} top1={ev['top1']:.4f} top5={ev['top5']:.4f} by_k={ev['by_k']}", flush=True)


def cmd_official(args) -> None:
    official_dir = Path(args.official_dir)
    bg_path = resolve_bg_pool_path(args.bg_pool)
    bg_state = None
    if bg_path is not None:
        print(f"[official] Loading background pool: {bg_path}", flush=True)
        bg_pool = json_load(bg_path)
        bg_state = prepare_bg_state(bg_pool, workers=args.workers)
        del bg_pool
        gc.collect()
    else:
        print("[official] No bg_pool.json.gz found; falling back cleanly to label-free candidate background stats per pool.", flush=True)

    save_pub = save_priv = None
    if args.save_bundles:
        sb = Path(args.save_bundles)
        if sb.suffix == ".npz":
            save_pub = sb.with_name(f"{sb.stem}_pub2.npz")
            save_priv = sb.with_name(f"{sb.stem}_priv2.npz")
        else:
            save_pub = sb / "official_pub2_bundles.npz"
            save_priv = sb / "official_priv2_bundles.npz"

    pub_c, pub_q = read_official_pool(official_dir, "pub2_")
    res_pub = score_pool(
        candidates=pub_c,
        questions=pub_q,
        bg_state=bg_state,
        workers=args.workers,
        pool_name="official_pub2",
        decision=FROZEN_DECISION,
        save_bundles=save_pub,
    )
    del pub_c, pub_q
    gc.collect()

    priv_c, priv_q = read_official_pool(official_dir, "priv2_")
    res_priv = score_pool(
        candidates=priv_c,
        questions=priv_q,
        bg_state=bg_state,
        workers=args.workers,
        pool_name="official_priv2",
        decision=FROZEN_DECISION,
        save_bundles=save_priv,
    )
    del priv_c, priv_q
    gc.collect()

    rows: list[dict[str, str]] = []
    if args.combine_v1:
        ref_csv = Path(args.ref_v1)
        if not ref_csv.exists():
            raise FileNotFoundError(f"--combine-v1 requested, but --ref-v1 CSV not found: {ref_csv}")
        with ref_csv.open("r", encoding="utf-8-sig", newline="") as f:
            v1_rows = list(csv.DictReader(f))
        if len(v1_rows) != 800:
            raise ValueError(f"Expected 800 v1 rows in {ref_csv}, found {len(v1_rows)}")
        rows.extend(v1_rows)

    for res in (res_pub, res_priv):
        order = np.argsort(-res["score"], axis=1, kind="stable")[:, :5]
        cids = res["cids"]
        for qid, ix in zip(res["qids"], order):
            rows.append({"question_id": qid, **{f"top_{k+1}": cids[int(ix[k])] for k in range(5)}})

    out_csv = Path(args.out) if args.out else (OUT_DIR / "preds_official_test2.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"[official] Wrote {len(rows)} rows -> {out_csv}", flush=True)


def cmd_build_bg_pool(args) -> None:
    assign_path = Path(args.assign)
    if not assign_path.exists():
        raise FileNotFoundError(f"Assignment JSON not found: {assign_path}")
    build_bg_pool_from_training(
        train_dir=Path(args.train_dir),
        assign_json=assign_path,
        out_path=Path(args.out),
        sim2_dir=Path(args.sim2_dir) if args.sim2_dir else None,
        max_players=args.max_players,
        games_per_color=args.games_per_color,
        seed=args.seed,
    )


def _default_assign_path() -> Path:
    env_a = os.environ.get("AICUP_ASSIGN_JSON", "").strip()
    if env_a:
        return Path(env_a)
    repo_a = ROOT / "shared" / "splits" / "fold_assignment_v1.json"
    if repo_a.exists():
        return repo_a
    return HANDOFF_DIR / "fold_assignment_v1.json"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="SYM_BEST Task 1 Symbolic + LLR + G2G + Style-72 Pipeline")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sim = sub.add_parser("sim2", help="Run SYM_BEST on SIM2 tuning or confirm pool")
    p_sim.add_argument("--set", choices=["tuning", "confirm"], default="tuning")
    p_sim.add_argument("--out", type=Path, default=None, help="Output predictions CSV path")
    p_sim.add_argument("--sim2-dir", type=Path, default=SIM2_DIR, help="Directory with sim2_*.json.gz")
    p_sim.add_argument("--bg-pool", type=str, default=None, help="Optional bg_pool.json.gz path (or 'none' to use candidates)")
    p_sim.add_argument("--workers", type=int, default=WORKERS, help="Parallel extraction worker count")
    p_sim.add_argument("--save-bundles", type=Path, default=None, help="Optional .npz path to save raw view bundles")

    p_off = sub.add_parser("official", help="Run SYM_BEST on official test2 public & private pools")
    p_off.add_argument("--official-dir", type=Path, default=OFFICIAL_DIR, help="Directory containing official test2 CSVs")
    p_off.add_argument("--ref-v1", type=Path, default=REF_V1_CSV, help="Reference v1 800-row CSV for --combine-v1")
    p_off.add_argument("--combine-v1", action="store_true", help="Prepend 800 v1 rows from --ref-v1 to produce 1600-row submission")
    p_off.add_argument("--bg-pool", type=str, default=None, help="Optional bg_pool.json.gz path (or 'none' to use candidates)")
    p_off.add_argument("--out", type=Path, default=None, help="Output predictions CSV path")
    p_off.add_argument("--workers", type=int, default=WORKERS, help="Parallel extraction worker count")
    p_off.add_argument("--save-bundles", type=Path, default=None, help="Optional .npz path or directory to save view bundles")

    p_bg = sub.add_parser("build-bg-pool", help="Build a Folds 0-7 only bg_pool.json.gz from training CSVs")
    p_bg.add_argument("--train-dir", type=Path, default=TRAIN_DIR, help="Directory containing train_*.csv")
    p_bg.add_argument("--assign", type=Path, default=_default_assign_path(), help="fold_assignment_v1.json path")
    p_bg.add_argument("--sim2-dir", type=Path, default=SIM2_DIR, help="SIM2 directory whose candidate IDs are excluded")
    p_bg.add_argument("--out", type=Path, default=DATA_ROOT / "bg_pool.json.gz", help="Output bg_pool.json.gz path")
    p_bg.add_argument("--max-players", type=int, default=600)
    p_bg.add_argument("--games-per-color", type=int, default=15)
    p_bg.add_argument("--seed", type=int, default=2026111299)

    sub.add_parser("selftest", help="Verify D4 invariance, Q13 swap, LLR/CSLS math, and tiny pool scoring")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "sim2":
        cmd_sim2(args)
    elif args.cmd == "official":
        cmd_official(args)
    elif args.cmd == "build-bg-pool":
        cmd_build_bg_pool(args)
    elif args.cmd == "selftest":
        run_selftest(tmp_dir=OUT_DIR)
    else:
        ap.error(f"Unknown subcommand: {args.cmd}")


if __name__ == "__main__":
    main()
