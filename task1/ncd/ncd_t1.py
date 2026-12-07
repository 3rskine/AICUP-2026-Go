#!/usr/bin/env python3
"""T-016 (T1-13): Normalized Compression Distance (NCD) on D4-canonicalized Go move+shape strings.

Implements training-free compression distance scoring on SIM2 (Folds 0-7 only):
  - Reuses `task1_player_id/sym_best.py` without modifying it:
    * `parse_canonical_sgf_moves` (Q13 handicap setup stones + B<->W swap)
    * exact Go board replay (group liberties, captures, suicide legality guard)
    * `score_pool`, `row_z`, `csls`, `eval_score_matrix`, `write_predictions_csv`
  - Encodes first K moves per game as D4-canonicalized move + 3x3 local neighborhood tokens:
    * `global_d4`: whole-game incremental D4 canonicalization (`t0`)
    * `local_d4` : per-move octant + local D4-canonicalized 3x3 shape + local reply delta
  - Evaluates `zlib` (exact via `compressobj.copy()`) and `zstd` across K in {60, 80, 120},
    distance formulations (`concat_ncd`, `concat_gain`, `qgame_gain`), and normalization (`none`, `csls20`),
    both standalone and fused with `SYM_BEST`.

Usage:
    python ncd_t1.py selftest
    python ncd_t1.py grid --workers 2 --log ../../results/T-016-t1-ncd/logs
    python ncd_t1.py predict --set tuning --workers 2 --out ../../results/T-016-t1-ncd/preds_tuning.csv
    python ncd_t1.py predict --set confirm --workers 2 --out ../../results/T-016-t1-ncd/preds_confirm.csv
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

try:
    import zstandard as zstd
except ImportError:  # pragma: no cover
    zstd = None

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # repo root
sys.path.insert(0, str(ROOT / "task1_player_id"))
import sym_best as sb  # noqa: E402

SIM2 = {
    "tuning": ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz",
    "confirm": ROOT / "shared" / "t1_sim2" / "sim2_confirm_notruth.json.gz",
}
DEFAULT_CACHE = ROOT / "cache" / "t1_ncd"
DEFAULT_RESULTS = ROOT / "outputs" / "t1_ncd"
FROZEN_CFG_PATH = HERE / "frozen_config.json"

MAX_WORKERS = 3  # Respect concurrent GPU/CPU workloads on host

# Canonical 8 neighbor offsets for 3x3 patch around a stone
NEI8_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _rot_delta(dc: int, dr: int, t: int) -> tuple[int, int]:
    if t >= 4:
        dc = -dc
        t -= 4
    if t == 1:
        dc, dr = -dr, dc
    elif t == 2:
        dc, dr = -dc, -dr
    elif t == 3:
        dc, dr = dr, -dc
    return dc, dr


# For each D4 transform t in 0..7, find raw (dc, dr) such that _rot_delta(raw_dc, raw_dr, t) == (odc, odr)
_LOCAL_RAW_OFFSETS: list[tuple[tuple[int, int], ...]] = []
for _t in range(8):
    _inv_map = {_rot_delta(rdc, rdr, _t): (rdc, rdr) for rdc, rdr in NEI8_OFFSETS}
    _LOCAL_RAW_OFFSETS.append(tuple(_inv_map[(odc, odr)] for odc, odr in NEI8_OFFSETS))


# ==============================================================================
# D4-Canonicalized Go Board Replay & Token Encoding
# ==============================================================================

def _choose_game_d4_transform(
    ab_idx: list[int],
    aw_idx: list[int],
    moves: list[tuple[str, str, tuple[int, int] | None, int]],
) -> int:
    """Pick a deterministic global D4 transform t0 in 0..7 invariant to input D4 orientation."""
    active_ts = list(range(8))
    if ab_idx:
        best_ab = min(tuple(sorted(sb.D4_COORDS[t][p] for p in ab_idx)) for t in active_ts)
        active_ts = [t for t in active_ts if tuple(sorted(sb.D4_COORDS[t][p] for p in ab_idx)) == best_ab]
    if aw_idx and len(active_ts) > 1:
        best_aw = min(tuple(sorted(sb.D4_COORDS[t][p] for p in aw_idx)) for t in active_ts)
        active_ts = [t for t in active_ts if tuple(sorted(sb.D4_COORDS[t][p] for p in aw_idx)) == best_aw]
    n_chk = 0
    for c_up, _, _, idx361 in moves:
        if len(active_ts) == 1:
            break
        if idx361 < 0:
            continue
        cb = 0 if c_up == "B" else 1
        best_pair = min((cb, sb.D4_COORDS[t][idx361]) for t in active_ts)
        active_ts = [t for t in active_ts if (cb, sb.D4_COORDS[t][idx361]) == best_pair]
        n_chk += 1
        if n_chk >= 20:
            break
    return active_ts[0]


def _pat8_chars(board: list[int], c: int, r: int, tc_num: int, offsets: tuple[tuple[int, int], ...]) -> str:
    chars = []
    for dc, dr in offsets:
        nc, nr = c + dc, r + dr
        if 0 <= nc < 19 and 0 <= nr < 19:
            v = board[nc * 19 + nr]
            if v == 0:
                chars.append(".")
            elif v == tc_num:
                chars.append("O")
            else:
                chars.append("X")
        else:
            chars.append("#")
    return "".join(chars)


def encode_game_tokens(
    sgf: str,
    target_color: str,
    hd: int | None = None,
    k_moves: int = 80,
    mode: str = "global_d4",
) -> bytes:
    """Replay Go board (Q13 canonical) for first `k_moves` and emit D4-canonicalized move+3x3 tokens."""
    if mode not in ("global_d4", "local_d4"):
        raise ValueError(f"Unknown encoding mode: {mode}")

    hd_val, ab_idx, aw_idx, moves = sb.parse_canonical_sgf_moves(sgf, hd)
    tc_num = 1 if target_color.upper() == "B" else 2

    if mode == "global_d4":
        t0 = _choose_game_d4_transform(ab_idx, aw_idx, moves)
        idx_map = sb.D4_IDX[t0]
        coord_map = sb.D4_COORDS[t0]
        ab_use = [idx_map[p] for p in ab_idx]
        aw_use = [idx_map[p] for p in aw_idx]
        moves_use = []
        for c_up, xy_lo, pt, idx361 in moves[:k_moves]:
            if idx361 >= 0:
                npt = coord_map[idx361]
                moves_use.append((c_up, npt, idx_map[idx361]))
            else:
                moves_use.append((c_up, None, -1))
    else:
        ab_use = ab_idx
        aw_use = aw_idx
        moves_use = [(c_up, pt, idx361) for c_up, _, pt, idx361 in moves[:k_moves]]

    board = [0] * 361
    stone_group = [-1] * 361
    groups: dict[int, set[int]] = {}
    group_libs: dict[int, set[int]] = {}
    next_gid = 0

    def _put_setup(pts_idx: list[int], col: int) -> None:
        nonlocal next_gid
        for p in pts_idx:
            if board[p] != 0:
                continue
            board[p] = col
            adj_f = set()
            empty_4 = set()
            for nb in sb.NEI4[p]:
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

    _put_setup(ab_use, 1)
    _put_setup(aw_use, 2)

    tokens: list[str] = []
    prev_pt: tuple[int, int] | None = None

    for c_up, pt, p in moves_use:
        col = 1 if c_up == "B" else 2
        side = "O" if col == tc_num else "X"
        if p < 0 or pt is None:
            tokens.append(f"{side}PASS")
            prev_pt = None
            continue
        if board[p] != 0:
            continue

        adj_f = set()
        adj_e = set()
        empty_4 = set()
        for nb in sb.NEI4[p]:
            bc = board[nb]
            if bc == 0:
                empty_4.add(nb)
            elif bc == col:
                adj_f.add(stone_group[nb])
            else:
                adj_e.add(stone_group[nb])

        # Suicide legality guard
        cap_will_happen = any(len(group_libs[eg]) == 1 for eg in adj_e)
        if not empty_4 and not cap_will_happen and all(len(group_libs[fg]) <= 1 for fg in adj_f):
            continue

        cc, rr = pt
        if mode == "global_d4":
            pat8 = _pat8_chars(board, cc, rr, tc_num, NEI8_OFFSETS)
            tokens.append(f"{side}{chr(97 + cc)}{chr(97 + rr)}{pat8}")
        else:
            ts = sb.OCTANT_ANCHORS[p]
            oc, orr = sb.D4_COORDS[ts[0]][p]
            if prev_pt is None:
                best_tok = min(
                    f"{side}{chr(97 + oc)}{chr(97 + orr)}J0{_pat8_chars(board, cc, rr, tc_num, _LOCAL_RAW_OFFSETS[t])}"
                    for t in ts
                )
            else:
                dc_raw = cc - prev_pt[0]
                dr_raw = rr - prev_pt[1]
                md = abs(dc_raw) + abs(dr_raw)
                if md <= 6:
                    best_tok = min(
                        (
                            lambda rdc, rdr, pat: f"{side}{chr(97 + oc)}{chr(97 + orr)}D{rdc:+d}{rdr:+d}{pat}"
                        )(*_rot_delta(dc_raw, dr_raw, t), _pat8_chars(board, cc, rr, tc_num, _LOCAL_RAW_OFFSETS[t]))
                        for t in ts
                    )
                else:
                    jbin = min(md // 3, 9)
                    best_tok = min(
                        f"{side}{chr(97 + oc)}{chr(97 + orr)}J{jbin}{_pat8_chars(board, cc, rr, tc_num, _LOCAL_RAW_OFFSETS[t])}"
                        for t in ts
                    )
            tokens.append(best_tok)

        prev_pt = pt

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
            for s in cap_stones:
                board[s] = 0
                stone_group[s] = -1
            for s in cap_stones:
                for nb in sb.NEI4[s]:
                    ng = stone_group[nb]
                    if ng >= 0:
                        group_libs[ng].add(s)

        ms = {p}
        ml = {nb for nb in sb.NEI4[p] if board[nb] == 0}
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

    return " ".join(tokens).encode("ascii")


def _encode_task(task: tuple) -> tuple[str, int, int, bytes]:
    kind, gi, ei, sgf, col, hd, k_moves, mode = task
    return kind, gi, ei, encode_game_tokens(sgf, col, hd, k_moves=k_moves, mode=mode)


def encode_pool_strings(sim: dict, k_moves: int, mode: str, workers: int) -> dict:
    cids = sorted(sim["candidates"])
    qids = sorted(sim["questions"])

    tasks = []
    c_slices = []
    gi = 0
    for ci, cid in enumerate(cids):
        s = gi
        for g in sim["candidates"][cid]:
            tasks.append(("c", gi, ci, g["sgf_content"], g["color"], g.get("hd"), k_moves, mode))
            gi += 1
        c_slices.append((s, gi))
    nc_g = gi

    q_slices = []
    qi_g = 0
    for qi, qid in enumerate(qids):
        s = qi_g
        for g in sim["questions"][qid]:
            tasks.append(("q", qi_g, qi, g["sgf_content"], g["color"], g.get("hd"), k_moves, mode))
            qi_g += 1
        q_slices.append((s, qi_g))
    nq_g = qi_g

    c_games: list[bytes] = [b""] * nc_g
    q_games: list[bytes] = [b""] * nq_g

    w = max(1, min(MAX_WORKERS, int(workers)))
    if w <= 1 or len(tasks) < 64:
        for t in tasks:
            kind, idx, _, seq = _encode_task(t)
            if kind == "c":
                c_games[idx] = seq
            else:
                q_games[idx] = seq
    else:
        chunk = min(64, max(1, len(tasks) // (w * 2)))
        with ProcessPoolExecutor(max_workers=w) as pool:
            for kind, idx, _, seq in pool.map(_encode_task, tasks, chunksize=chunk):
                if kind == "c":
                    c_games[idx] = seq
                else:
                    q_games[idx] = seq

    cand_docs = [b"\n".join(c_games[s:e]) for s, e in c_slices]
    q_concat = [b"\n".join(q_games[s:e]) for s, e in q_slices]
    q_owner = np.empty(nq_g, dtype=np.int32)
    for qi, (s, e) in enumerate(q_slices):
        q_owner[s:e] = qi

    return {
        "cids": cids,
        "qids": qids,
        "cand_docs": cand_docs,
        "q_concat": q_concat,
        "q_games": q_games,
        "q_slices": q_slices,
        "q_owner": q_owner,
    }


# ==============================================================================
# Fast Compression Matrix Computation
# ==============================================================================

def _compress_len(comp: str, data: bytes) -> int:
    if comp == "zlib":
        return len(zlib.compress(data, 6))
    if comp == "zstd":
        if zstd is None:
            raise RuntimeError("zstandard package is not installed; use --comp zlib or install zstandard")
        return len(zstd.ZstdCompressor(level=3).compress(data))
    raise ValueError(f"Unknown compressor: {comp}")


def _worker_compress_chunk(args: tuple) -> tuple[int, int, np.ndarray, np.ndarray]:
    c_start, c_end, cand_chunk, q_concat, q_games, comp = args
    n_chunk = c_end - c_start
    nq = len(q_concat)
    nq_g = len(q_games)

    out_q = np.empty((nq, n_chunk), dtype=np.int32)
    out_qg = np.empty((nq_g, n_chunk), dtype=np.int32)

    if comp == "zlib":
        for loc_i, dc in enumerate(cand_chunk):
            zb = zlib.compressobj(6)
            pref_len = len(zb.compress(dc + b"\n"))
            for qi, xq in enumerate(q_concat):
                zc = zb.copy()
                out_q[qi, loc_i] = pref_len + len(zc.compress(xq) + zc.flush())
            for gi, gq in enumerate(q_games):
                zc = zb.copy()
                out_qg[gi, loc_i] = pref_len + len(zc.compress(gq) + zc.flush())
    elif comp == "zstd":
        if zstd is None:
            raise RuntimeError("zstandard package is not installed")
        cctx = zstd.ZstdCompressor(level=3)
        for loc_i, dc in enumerate(cand_chunk):
            base = dc + b"\n"
            for qi, xq in enumerate(q_concat):
                out_q[qi, loc_i] = len(cctx.compress(base + xq))
            for gi, gq in enumerate(q_games):
                out_qg[gi, loc_i] = len(cctx.compress(base + gq))
    else:
        raise ValueError(f"Unknown compressor: {comp}")

    return c_start, c_end, out_q, out_qg


def compute_compression_lengths(encoded: dict, comp: str, workers: int) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    cand_docs = encoded["cand_docs"]
    q_concat = encoded["q_concat"]
    q_games = encoded["q_games"]
    nc = len(cand_docs)
    nq = len(q_concat)
    nq_g = len(q_games)

    if comp == "zlib":
        c_dc = np.asarray([len(zlib.compress(dc, 6)) for dc in cand_docs], dtype=np.int32)
        c_xq = np.asarray([len(zlib.compress(xq, 6)) for xq in q_concat], dtype=np.int32)
        c_gq = np.asarray([len(zlib.compress(gq, 6)) for gq in q_games], dtype=np.int32)
    elif comp == "zstd":
        if zstd is None:
            raise RuntimeError("zstandard package is not installed")
        cctx = zstd.ZstdCompressor(level=3)
        c_dc = np.asarray([len(cctx.compress(dc)) for dc in cand_docs], dtype=np.int32)
        c_xq = np.asarray([len(cctx.compress(xq)) for xq in q_concat], dtype=np.int32)
        c_gq = np.asarray([len(cctx.compress(gq)) for gq in q_games], dtype=np.int32)
    else:
        raise ValueError(f"Unknown compressor: {comp}")

    c_dc_xq = np.empty((nq, nc), dtype=np.int32)
    c_dc_gq = np.empty((nq_g, nc), dtype=np.int32)

    w = max(1, min(MAX_WORKERS, int(workers)))
    if w <= 1 or nc < 16:
        _, _, out_q, out_qg = _worker_compress_chunk((0, nc, cand_docs, q_concat, q_games, comp))
        c_dc_xq[:, :] = out_q
        c_dc_gq[:, :] = out_qg
    else:
        n_chunks = w * 2
        step = max(1, math.ceil(nc / n_chunks))
        jobs = []
        for s in range(0, nc, step):
            e = min(nc, s + step)
            jobs.append((s, e, cand_docs[s:e], q_concat, q_games, comp))
        with ProcessPoolExecutor(max_workers=w) as pool:
            for cs, ce, out_q, out_qg in pool.map(_worker_compress_chunk, jobs):
                c_dc_xq[:, cs:ce] = out_q
                c_dc_gq[:, cs:ce] = out_qg

    dt = time.perf_counter() - t0
    print(f"[compress:{comp}] {nq}x{nc} + {nq_g}x{nc} pairs finished in {dt:.2f}s (workers={w})", flush=True)
    return {
        "c_dc": c_dc,
        "c_xq": c_xq,
        "c_gq": c_gq,
        "c_dc_xq": c_dc_xq,
        "c_dc_gq": c_dc_gq,
        "q_owner": encoded["q_owner"],
    }


def score_from_lengths(lengths: dict[str, np.ndarray], dist_type: str, norm: str) -> np.ndarray:
    c_dc = lengths["c_dc"].astype(np.float64)[None, :]
    if dist_type == "concat_ncd":
        c_xq = lengths["c_xq"].astype(np.float64)[:, None]
        c_both = lengths["c_dc_xq"].astype(np.float64)
        mn = np.minimum(c_dc, c_xq)
        mx = np.maximum(np.maximum(c_dc, c_xq), 1.0)
        raw = -(c_both - mn) / mx
    elif dist_type == "concat_gain":
        c_xq = np.maximum(lengths["c_xq"].astype(np.float64)[:, None], 1.0)
        c_both = lengths["c_dc_xq"].astype(np.float64)
        raw = -(c_both - c_dc) / c_xq
    elif dist_type == "qgame_gain":
        c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1.0)
        c_both_g = lengths["c_dc_gq"].astype(np.float64)
        g_gain = -(c_both_g - c_dc) / c_gq
        q_owner = lengths["q_owner"]
        nq = len(lengths["c_xq"])
        nc = c_dc.shape[1]
        raw = np.zeros((nq, nc), dtype=np.float64)
        np.add.at(raw, q_owner, g_gain)
        counts = np.maximum(np.bincount(q_owner, minlength=nq), 1)[:, None]
        raw /= counts
    else:
        raise ValueError(f"Unknown dist_type: {dist_type}")

    return sb.apply_norm(raw, norm)


# ==============================================================================
# Evaluation & Bootstrap Helpers
# ==============================================================================

def _paired_bootstrap(rew_base: np.ndarray, rew_new: np.ndarray, seed: int = 20261112, n_boot: int = 2000) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(rew_base), (n_boot, len(rew_base)))
    diff = (rew_new[idx] - rew_base[idx]).mean(axis=1)
    return {
        "diff": float(rew_new.mean() - rew_base.mean()),
        "diff_sd": float(diff.std()),
        "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        "p_le_0": float((diff <= 0.0).mean()),
    }


def _per_question_rewards(score_mat: np.ndarray, truth_idx: np.ndarray) -> np.ndarray:
    ranks = np.argsort(-score_mat, axis=1, kind="stable")[:, :5]
    hits = ranks == truth_idx[:, None]
    rew = np.zeros(len(truth_idx), dtype=np.float64)
    for k in range(5):
        rew[hits[:, k]] = sb.REWARD[k]
    return rew


def _get_symbest_tuning_matrix(sim: dict, cache_dir: Path, workers: int) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    npz_path = cache_dir / "sim2_tuning_symbest_bundles.npz"
    if not npz_path.exists():
        res = sb.score_pool(
            candidates=sim["candidates"],
            questions=sim["questions"],
            bg_state=None,
            truth=sim.get("truth"),
            sizes=sim.get("sizes"),
            workers=workers,
            pool_name="sim2_tuning",
            decision=sb.FROZEN_DECISION,
            save_bundles=npz_path,
        )
        return res["cids"], res["qids"], res["score"], sb.build_combo(res["bundles"], str(sb.FROZEN_DECISION["combo"]))

    z = dict(np.load(npz_path, allow_pickle=False))
    cids = [str(x) for x in z["cids"]]
    qids = [str(x) for x in z["qids"]]
    bundles = sb.compute_named_bundles(z)
    raw_combo = sb.build_combo(bundles, str(sb.FROZEN_DECISION["combo"]))
    final_score = sb.apply_decision(bundles, sb.FROZEN_DECISION)
    return cids, qids, final_score, raw_combo


# ==============================================================================
# Subcommands
# ==============================================================================

def cmd_selftest(_args) -> None:
    print("[selftest] 1/4 Checking D4 invariance for global_d4 and local_d4...", flush=True)
    base_moves = [
        ("B", 3, 15), ("W", 15, 3), ("B", 16, 15), ("W", 2, 3),
        ("B", 5, 16), ("W", 2, 5), ("B", 3, 5), ("W", 4, 5),
        ("B", 3, 4), ("W", 3, 6), ("B", 4, 6), ("W", 2, 4),
        ("B", 2, 6), ("W", 3, 3), ("B", 1, 5), ("W", 5, 5),
        ("B", 4, 4), ("W", 6, 4), ("B", 14, 15), ("W", 15, 13),
        ("B", 13, 16), ("W", 16, 13), ("B", 15, 14), ("W", 14, 14),
        ("B", 0, 0), ("W", 0, 1), ("B", 1, 0), ("W", 1, 1),
    ]
    for mode in ("global_d4", "local_d4"):
        sgf0 = sb._transform_sgf_d4(base_moves, 0)
        tok0 = encode_game_tokens(sgf0, "B", hd=0, k_moves=80, mode=mode)
        assert len(tok0) > 50, f"Token string unexpectedly short: {tok0}"
        for t in range(1, 8):
            sgft = sb._transform_sgf_d4(base_moves, t)
            tokt = encode_game_tokens(sgft, "B", hd=0, k_moves=80, mode=mode)
            assert tok0 == tokt, f"D4 mismatch ({mode}) for t={t}:\n  0: {tok0}\n  {t}: {tokt}"
    print("  PASS: Both global_d4 and local_d4 produce identical bytes across all 8 D4 transforms.", flush=True)

    print("[selftest] 2/4 Checking Q13 handicap swap + setup stone board replay...", flush=True)
    sgf_hd = "(;FF[4]GM[1]SZ[19]HD[2];B[qf];W[nc];B[pd];W[dp])"
    # HD=2 injects AB[pd][dp] and swaps B<->W moves, so move 3 (B[pd] -> W[pd]) lands on occupied star point -> skipped!
    tok_hd_b = encode_game_tokens(sgf_hd, "B", hd=2, k_moves=80, mode="global_d4")
    tok_hd_w = encode_game_tokens(sgf_hd, "W", hd=2, k_moves=80, mode="global_d4")
    parts_b = tok_hd_b.decode("ascii").split()
    parts_w = tok_hd_w.decode("ascii").split()
    assert len(parts_b) == 2 and parts_b[0][0] == "X" and parts_b[1][0] == "O", f"Unexpected HD swap tokens: {parts_b}"
    assert parts_w[0][0] == "O" and parts_w[1][0] == "X", f"Unexpected W perspective tokens: {parts_w}"
    print("  PASS: Q13 HD>=2 setup injection, B<->W swap, and occupied-point guard verified.", flush=True)

    print("[selftest] 3/4 Checking zlib compressobj.copy() exact byte equivalence...", flush=True)
    dc = b"Oqd........ Xdp........ Odc........ Xpp........\nOcd........ Xpq........"
    xq = b"Oqd........ Xdp........ Odc........"
    fresh = zlib.compress(dc + b"\n" + xq, 6)
    zb = zlib.compressobj(6)
    p1 = zb.compress(dc + b"\n")
    zc = zb.copy()
    p2 = zc.compress(xq) + zc.flush()
    assert fresh == (p1 + p2), f"zlib copy mismatch: {len(fresh)} vs {len(p1) + len(p2)}"
    print("  PASS: zlib compressobj.copy() is byte-for-byte identical to zlib.compress(D_c || x_q).", flush=True)

    print("[selftest] 4/4 Checking end-to-end tiny pool compression scoring...", flush=True)
    def make_sgf(pts, color):
        opp = "W" if color == "B" else "B"
        seq = []
        for idx_m, (cc, rr) in enumerate(pts):
            if color == "B":
                seq.append(f";B[{chr(97+cc)}{chr(97+rr)}];W[{chr(97+(18-cc))}{chr(97+(18-rr))}]")
            else:
                seq.append(f";W[{chr(97+cc)}{chr(97+rr)}];B[{chr(97+(18-cc))}{chr(97+(18-rr))}]")
        return f"(;FF[4]GM[1]SZ[19]HD[0]{''.join(seq)})"

    sigs = [
        [(3, 3), (3, 15), (5, 3), (3, 5), (4, 4), (6, 3), (3, 6), (5, 5)],
        [(2, 3), (15, 2), (4, 2), (2, 5), (3, 3), (5, 2), (2, 6), (4, 4)],
        [(2, 2), (16, 2), (4, 3), (3, 4), (5, 2), (2, 5), (6, 3), (3, 6)],
        [(3, 4), (14, 3), (5, 4), (4, 6), (6, 4), (4, 7), (7, 4), (4, 8)],
        [(4, 4), (14, 14), (6, 4), (4, 6), (6, 6), (8, 4), (4, 8), (8, 8)],
    ]
    cands = {f"p{i}": [{"game_id": f"c{i}_{g}", "color": "B" if g % 2 == 0 else "W", "hd": 0, "sgf_content": make_sgf(sigs[i], "B" if g % 2 == 0 else "W")} for g in range(4)] for i in range(5)}
    qs = {f"q{i}": [{"game_id": f"q{i}_0", "color": "B", "hd": 0, "sgf_content": make_sgf(sigs[i], "B")}] for i in range(5)}
    enc = encode_pool_strings(cands, qs) if False else encode_pool_strings({"candidates": cands, "questions": qs}, k_moves=80, mode="global_d4", workers=1)
    lens = compute_compression_lengths(enc, comp="zlib", workers=1)
    sc = score_from_lengths(lens, dist_type="concat_gain", norm="row_z")
    assert sc.shape == (5, 5) and np.all(np.isfinite(sc))
    for i in range(5):
        assert int(np.argmax(sc[i])) == i, f"Expected p{i} top1 for q{i}, got {sc[i]}"
    print("  PASS: End-to-end tiny pool NCD scoring verified.", flush=True)
    print("[selftest] ALL CHECKS PASSED.", flush=True)


def cmd_grid(args) -> None:
    t_all = time.perf_counter()
    cache_dir = Path(args.cache_dir)
    log_dir = Path(args.log)
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    sim = sb.json_load(SIM2["tuning"])
    cids, qids, sym_score, sym_raw = _get_symbest_tuning_matrix(sim, cache_dir, workers=args.workers)
    clut = {c: i for i, c in enumerate(cids)}
    truth_idx = np.asarray([clut[sim["truth"][q]] for q in qids], dtype=np.int64)
    sizes = np.asarray([int(sim["sizes"][q]) for q in qids], dtype=np.int64)

    sym_eval = sb.eval_score_matrix(sym_score, truth_idx, sizes)
    sym_rew = _per_question_rewards(sym_score, truth_idx)
    print(f"[baseline] SYM_BEST tuning reward={sym_eval['reward']:.6f} top1={sym_eval['top1']:.4f} by_k={sym_eval['by_k']}", flush=True)

    even_mask = np.arange(len(qids)) % 2 == 0
    odd_mask = ~even_mask

    modes = args.modes.split(",")
    comps = args.comps.split(",")
    ks = [int(x) for x in args.ks.split(",")]
    dist_types = ("concat_ncd", "concat_gain", "qgame_gain")
    norms = ("row_z", "csls20")
    weights = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)

    standalone_rows = []
    fusion_rows = []
    jsonl_path = log_dir / "grid_tuning.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for mode in modes:
            for k_moves in ks:
                enc = encode_pool_strings(sim, k_moves=k_moves, mode=mode, workers=args.workers)
                assert enc["cids"] == cids and enc["qids"] == qids
                for comp in comps:
                    cache_npz = cache_dir / f"tuning_len_{mode}_K{k_moves}_{comp}.npz"
                    if cache_npz.exists():
                        lengths = dict(np.load(cache_npz, allow_pickle=False))
                    else:
                        lengths = compute_compression_lengths(enc, comp=comp, workers=args.workers)
                        np.savez_compressed(cache_npz, **lengths)

                    for dist_type in dist_types:
                        for norm in norms:
                            s_ncd = score_from_lengths(lengths, dist_type=dist_type, norm=norm)
                            ev = sb.eval_score_matrix(s_ncd, truth_idx, sizes)
                            rew_vec = _per_question_rewards(s_ncd, truth_idx)
                            boot = _paired_bootstrap(sym_rew, rew_vec)
                            rec = {
                                "kind": "standalone",
                                "mode": mode,
                                "k_moves": k_moves,
                                "comp": comp,
                                "dist_type": dist_type,
                                "norm": norm,
                                "w_ncd": 1.0,
                                "reward": ev["reward"],
                                "top1": ev["top1"],
                                "top5": ev["top5"],
                                "by_k": ev["by_k"],
                                "k12_mean": 0.5 * (ev["by_k"][1] + ev["by_k"][2]),
                                "even_reward": float(rew_vec[even_mask].mean()),
                                "odd_reward": float(rew_vec[odd_mask].mean()),
                                "diff_vs_symbest": boot["diff"],
                                "ci95": boot["ci95"],
                                "p_le_0": boot["p_le_0"],
                            }
                            jf.write(json.dumps(rec) + "\n")
                            standalone_rows.append(rec)
                            print(
                                f"  [alone] {mode} K={k_moves} {comp} {dist_type} {norm}: "
                                f"rew={ev['reward']:.6f} top1={ev['top1']:.4f} k1={ev['by_k'][1]:.4f} k2={ev['by_k'][2]:.4f}",
                                flush=True,
                            )

                            # Fusion with SYM_BEST (z-score fusion before csls20, plus post-csls20)
                            s_ncd_rz = sb.row_z(s_ncd)
                            s_sym_rz = sb.row_z(sym_raw)
                            for w in weights:
                                if w == 1.0:
                                    continue
                                s_mix = sb.apply_norm((1.0 - w) * s_sym_rz + w * s_ncd_rz, "csls20")
                                ev_f = sb.eval_score_matrix(s_mix, truth_idx, sizes)
                                rew_f = _per_question_rewards(s_mix, truth_idx)
                                boot_f = _paired_bootstrap(sym_rew, rew_f)
                                rec_f = {
                                    "kind": "fusion_pre_csls",
                                    "mode": mode,
                                    "k_moves": k_moves,
                                    "comp": comp,
                                    "dist_type": dist_type,
                                    "norm": norm,
                                    "w_ncd": w,
                                    "reward": ev_f["reward"],
                                    "top1": ev_f["top1"],
                                    "top5": ev_f["top5"],
                                    "by_k": ev_f["by_k"],
                                    "k12_mean": 0.5 * (ev_f["by_k"][1] + ev_f["by_k"][2]),
                                    "even_reward": float(rew_f[even_mask].mean()),
                                    "odd_reward": float(rew_f[odd_mask].mean()),
                                    "diff_vs_symbest": boot_f["diff"],
                                    "ci95": boot_f["ci95"],
                                    "p_le_0": boot_f["p_le_0"],
                                }
                                jf.write(json.dumps(rec_f) + "\n")
                                fusion_rows.append(rec_f)

    standalone_rows.sort(key=lambda r: r["reward"], reverse=True)
    fusion_rows.sort(key=lambda r: r["reward"], reverse=True)

    summary = {
        "baseline": {
            "reward": sym_eval["reward"],
            "top1": sym_eval["top1"],
            "top5": sym_eval["top5"],
            "by_k": sym_eval["by_k"],
            "k12_mean": 0.5 * (sym_eval["by_k"][1] + sym_eval["by_k"][2]),
            "even_reward": float(sym_rew[even_mask].mean()),
            "odd_reward": float(sym_rew[odd_mask].mean()),
        },
        "n_standalone": len(standalone_rows),
        "n_fusion": len(fusion_rows),
        "top_standalone": standalone_rows[:10],
        "top_fusion": fusion_rows[:15],
        "elapsed_sec": time.perf_counter() - t_all,
    }
    (log_dir / "grid_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== TOP 5 STANDALONE NCD ===", flush=True)
    for r in standalone_rows[:5]:
        print(
            f"  {r['mode']} K={r['k_moves']} {r['comp']} {r['dist_type']} {r['norm']}: "
            f"rew={r['reward']:.6f} top1={r['top1']:.4f} k12={r['k12_mean']:.4f} "
            f"(even={r['even_reward']:.4f}, odd={r['odd_reward']:.4f})",
            flush=True,
        )
    print("\n=== TOP 5 FUSED WITH SYM_BEST ===", flush=True)
    for r in fusion_rows[:5]:
        print(
            f"  w={r['w_ncd']} {r['mode']} K={r['k_moves']} {r['comp']} {r['dist_type']} {r['norm']}: "
            f"rew={r['reward']:.6f} diff={r['diff_vs_symbest']:+.6f} CI95={r['ci95']} "
            f"k12={r['k12_mean']:.4f} (even={r['even_reward']:.4f}, odd={r['odd_reward']:.4f})",
            flush=True,
        )
    print(f"[grid] Done in {time.perf_counter() - t_all:.1f}s -> {jsonl_path}", flush=True)


def cmd_predict(args) -> None:
    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    set_name = args.set
    sim = sb.json_load(SIM2[set_name])
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    enc = encode_pool_strings(sim, k_moves=int(cfg["k_moves"]), mode=str(cfg["mode"]), workers=args.workers)
    cids, qids = enc["cids"], enc["qids"]

    cache_npz = cache_dir / f"{set_name}_len_{cfg['mode']}_K{cfg['k_moves']}_{cfg['comp']}.npz"
    if cache_npz.exists():
        lengths = dict(np.load(cache_npz, allow_pickle=False))
    else:
        lengths = compute_compression_lengths(enc, comp=str(cfg["comp"]), workers=args.workers)
        np.savez_compressed(cache_npz, **lengths)

    s_ncd = score_from_lengths(lengths, dist_type=str(cfg["dist_type"]), norm=str(cfg["norm"]))
    w_ncd = float(cfg["w_ncd"])
    if w_ncd >= 1.0:
        final_mat = s_ncd
    else:
        sym_npz = cache_dir / f"sim2_{set_name}_symbest_bundles.npz"
        if sym_npz.exists():
            z = dict(np.load(sym_npz, allow_pickle=False))
            assert [str(x) for x in z["cids"]] == cids and [str(x) for x in z["qids"]] == qids
            bundles = sb.compute_named_bundles(z)
        else:
            res = sb.score_pool(
                candidates=sim["candidates"],
                questions=sim["questions"],
                bg_state=None,
                truth=sim.get("truth"),
                sizes=sim.get("sizes"),
                workers=args.workers,
                pool_name=f"sim2_{set_name}",
                decision=sb.FROZEN_DECISION,
                save_bundles=sym_npz,
            )
            assert res["cids"] == cids and res["qids"] == qids
            bundles = res["bundles"]
        sym_raw = sb.build_combo(bundles, str(sb.FROZEN_DECISION["combo"]))
        final_mat = sb.apply_norm((1.0 - w_ncd) * sb.row_z(sym_raw) + w_ncd * sb.row_z(s_ncd), "csls20")

    out_csv = Path(args.out) if args.out else (DEFAULT_RESULTS / f"preds_{set_name}.csv")
    sb.write_predictions_csv(out_csv, qids, cids, final_mat)
    print(f"[predict] Wrote {len(qids)} rows -> {out_csv}", flush=True)

    if set_name == "tuning" and sim.get("truth") is not None:
        clut = {c: i for i, c in enumerate(cids)}
        truth_idx = np.asarray([clut[sim["truth"][q]] for q in qids], dtype=np.int64)
        sizes = np.asarray([int(sim["sizes"][q]) for q in qids], dtype=np.int64)
        ev = sb.eval_score_matrix(final_mat, truth_idx, sizes)
        print(f"[predict] Local tuning reward={ev['reward']:.6f} top1={ev['top1']:.4f} top5={ev['top5']:.4f} by_k={ev['by_k']}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-016 (T1-13) NCD Compression Distance on Go Move+Shape Tokens")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Verify D4 invariance, Q13 swap, zlib copy exactness, and tiny pool scoring")

    p_g = sub.add_parser("grid", help="Run disciplined NCD parameter grid on sim2_tuning")
    p_g.add_argument("--workers", type=int, default=2)
    p_g.add_argument("--modes", type=str, default="global_d4,local_d4")
    p_g.add_argument("--comps", type=str, default="zlib,zstd")
    p_g.add_argument("--ks", type=str, default="60,80,120")
    p_g.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p_g.add_argument("--log", type=Path, default=DEFAULT_RESULTS / "logs")

    p_p = sub.add_parser("predict", help="Generate predictions using frozen_config.json")
    p_p.add_argument("--set", choices=["tuning", "confirm"], required=True)
    p_p.add_argument("--config", type=Path, default=FROZEN_CFG_PATH)
    p_p.add_argument("--workers", type=int, default=2)
    p_p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    p_p.add_argument("--out", type=Path, default=None)

    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        cmd_selftest(args)
    elif args.cmd == "grid":
        cmd_grid(args)
    elif args.cmd == "predict":
        cmd_predict(args)
    else:
        ap.error(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    main()
