"""Build target-color-aligned 128-dim Go behavioral & interaction features (v2) + exact HD & Color labels.

Fixes the critical legacy target_color swap bug where legacy task2_features.py
always treated Black as the target player (~50% of Fold 0-8 and Test games are White!),
recovers true SGF Handicap (HD[n]) from intact data/training CSVs,
and enriches with 3rd/4th line opening, opponent-response fighting vs tenuki, ko/capture
replay ratio, 4x4 grid spatial entropy, endgame yose shrinkage, and symmetric (target - opp)
differential features.

Output aligned 1:1 with pm_unified_game_cache_v1.npz:
  pm_aligned_m6_cache_v2.npz ->
    tr_m6_v2 [81450, 128] float32, inf_m6_v2 [29350, 128] float32,
    tr_hd [81450] int8, inf_hd [29350] int8,
    tr_is_black [81450] float32, inf_is_black [29350] float32

Strict Data Isolation Guard:
  Reads ONLY Folds 0-6, Fold 7, Fold 8 (HD tag only via gid+color+move_sig), Official Test.
  Fold 9 players are skipped BEFORE any SGF parsing (`fold9_sgfs_read == 0`).
"""
from __future__ import annotations

import os
import csv
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
RAW_HD_TRAIN_DIR = Path(os.environ.get("AICUP_TRAIN_DIR", str(DATA_ROOT / "training")))
ASSIGN_JSON = Path(os.environ.get("AICUP_ASSIGN_JSON", str(DATA_ROOT / "splits" / "fold_assignment_v1.json")))
SPLIT_JSON = Path(os.environ.get("AICUP_SPLIT_JSON", str(DATA_ROOT / "splits" / "split_manifest_v1.json")))

sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_r7_contracts as r7
from tools import g5_hsl_scale as scale

CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
GAME_CACHE_NPZ = CACHE_DIR / "pm_unified_game_cache_v1.npz"
OUT_NPZ = CACHE_DIR / "pm_aligned_m6_cache_v2.npz"

_MOVE_RE = re.compile(r";([BW])\[([a-t]{0,2})\]")
_HD_RE = re.compile(r"\bHD\[(\d+)\]")
_STAR_PTS = {(3, 3), (3, 15), (15, 3), (15, 15)}
_SANSAN_PTS = {(2, 2), (2, 16), (16, 2), (16, 16)}
_KOMOKU_PTS = {
    (2, 3), (3, 2), (2, 15), (3, 16),
    (15, 2), (16, 3), (15, 16), (16, 15),
}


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

    # [0..8] Opening first 15 moves
    k15 = min(15, n)
    e15 = edges[:k15]
    v[0] = float(np.mean(e15 <= 1.5))
    v[1] = float(np.mean((e15 > 1.5) & (e15 <= 2.5)))  # 3rd line territory
    v[2] = float(np.mean((e15 > 2.5) & (e15 <= 3.5)))  # 4th line influence
    v[3] = float(np.mean(e15 > 3.5))
    v[4] = float(np.mean(e15) / 9.0)
    p15 = pts[:k15]
    v[5] = sum(1 for p in p15 if p in _STAR_PTS) / k15
    v[6] = sum(1 for p in p15 if p in _SANSAN_PTS) / k15
    v[7] = sum(1 for p in p15 if p in _KOMOKU_PTS) / k15
    v[8] = float((abs(cols[0] - 9.0) + abs(rows[0] - 9.0)) / 18.0)

    # [9..12] First 5 moves early tenuki & spread
    k5 = min(5, n)
    if k5 > 1:
        j5 = np.abs(np.diff(cols[:k5])) + np.abs(np.diff(rows[:k5]))
        v[9] = float(np.mean(j5) / 18.0)
        v[10] = float(np.mean(j5 > 10.0))
        v[11] = float(np.std(cols[:k5]) / 18.0)
        v[12] = float(np.std(rows[:k5]) / 18.0)

    # [13..16] Full-game line distribution
    v[13] = float(np.mean(edges <= 1.5))
    v[14] = float(np.mean((edges > 1.5) & (edges <= 2.5)))
    v[15] = float(np.mean((edges > 2.5) & (edges <= 3.5)))
    v[16] = float(np.mean(edges > 3.5))

    # [17..24] Global coordinate & asymmetry stats
    v[17] = float(np.mean(edges) / 9.0)
    v[18] = float(np.std(edges) / 9.0) if n > 1 else 0.0
    v[19] = float(np.mean(cols) / 18.0)
    v[20] = float(np.mean(rows) / 18.0)
    v[21] = float(np.std(cols) / 18.0) if n > 1 else 0.0
    v[22] = float(np.std(rows) / 18.0) if n > 1 else 0.0
    v[23] = float(abs(np.mean(cols < 9.0) - np.mean(cols > 9.0)))
    v[24] = float(abs(np.mean(rows < 9.0) - np.mean(rows > 9.0)))

    # [25..28] Quadrant occupancy
    v[25] = float(np.mean((cols < 9.0) & (rows < 9.0)))
    v[26] = float(np.mean((cols >= 9.0) & (rows < 9.0)))
    v[27] = float(np.mean((cols < 9.0) & (rows >= 9.0)))
    v[28] = float(np.mean((cols >= 9.0) & (rows >= 9.0)))

    # [29..31] Spatial entropy (col, row, 4x4 zone grid)
    v[29] = _norm_entropy(cols, 19, 18.5)
    v[30] = _norm_entropy(rows, 19, 18.5)
    zone = np.clip((cols // 5).astype(np.int32), 0, 3) * 4 + np.clip((rows // 5).astype(np.int32), 0, 3)
    v[31] = _norm_entropy(zone.astype(np.float32), 16, 15.5)

    # [32..35] Unique point / replay / ko / bounding box / center rate
    uniq = len(set(pts)) / n
    v[32] = float(uniq)
    v[33] = float(1.0 - uniq)
    v[34] = float(((cols.max() - cols.min()) * (rows.max() - rows.min())) / 324.0)
    v[35] = float(np.mean((cols >= 6.0) & (cols <= 12.0) & (rows >= 6.0) & (rows <= 12.0)))

    # [36..41] Own consecutive jumps + endgame shrinkage ratio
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

    # [42..45] Immediate response distance to opponent
    if resp_dists:
        rd = np.asarray(resp_dists, dtype=np.float32)
        v[42] = float(np.mean(rd) / 18.0)
        v[43] = float(np.mean(rd <= 2.0))
        v[44] = float(np.mean(rd <= 4.0))
        v[45] = float(np.mean(rd > 10.0))

    # [46..47] Endgame last-third edge accuracy proxy
    if end_pts:
        ec = np.asarray(end_pts, dtype=np.float32)
        ee = np.minimum(np.minimum(ec[:, 0], 18.0 - ec[:, 0]), np.minimum(ec[:, 1], 18.0 - ec[:, 1]))
        v[46] = float(np.mean(ee <= 1.5))
        v[47] = float(len(end_pts) / max(total_all, 1))

    return v


_DIFF_IX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 13, 14, 15, 16, 17, 29, 31, 33, 35, 36, 38, 41, 42, 43]


def extract_game_128(arg: tuple[int, str, str]) -> tuple[int, np.ndarray]:
    idx, sgf_content, target_color = arg
    tc = target_color.upper()
    oc = "W" if tc == "B" else "B"

    my_pts: list[tuple[int, int]] = []
    opp_pts: list[tuple[int, int]] = []
    all_pts: list[tuple[int, int]] = []
    my_resp: list[int] = []
    opp_resp: list[int] = []
    my_pass = 0
    opp_pass = 0

    prev_color: str | None = None
    prev_pt: tuple[int, int] | None = None

    onboard_list: list[tuple[str, int, int]] = []
    for m in _MOVE_RE.finditer(sgf_content):
        col_ch = m.group(1)
        coord = m.group(2)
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
        pt = (c, r)
        all_pts.append(pt)
        onboard_list.append((col_ch, c, r))
        if col_ch == tc:
            my_pts.append(pt)
            if prev_color == oc and prev_pt is not None:
                my_resp.append(abs(c - prev_pt[0]) + abs(r - prev_pt[1]))
        else:
            opp_pts.append(pt)
            if prev_color == tc and prev_pt is not None:
                opp_resp.append(abs(c - prev_pt[0]) + abs(r - prev_pt[1]))
        prev_color = col_ch
        prev_pt = pt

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

    vec = np.concatenate([my_v, opp_v, diff_v, glob]).astype(np.float32)
    vec = np.nan_to_num(vec, nan=0.0, posinf=3.0, neginf=-3.0)
    return idx, vec


def _hd_from_sgf(sgf: str) -> int:
    m = _HD_RE.search(sgf)
    return int(m.group(1)) if m else -1


def _sig12(sgf: str) -> str:
    pts = []
    for m in _MOVE_RE.finditer(sgf):
        pts.append(f"{m.group(1)}{m.group(2)}")
        if len(pts) >= 12:
            break
    return ",".join(pts)


def _scan_raw_hd_file(arg: tuple[str, set[str], dict[str, int], set[str], set[str], set[str], set[str]]):
    fpath, fit_pids, fold_map, fold7_gids, fold8_pids, fold8_gids, fold9_pids = arg
    tr_lut: dict[tuple[str, str, str], int] = {}
    f7_lut: dict[tuple[str, str, str], int] = {}
    f8_lut: dict[tuple[str, str, str], int] = {}
    fold9_skipped = 0
    collisions = 0

    with open(fpath, "r", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            pid = str(row["player_id"]).strip()
            if pid in fold9_pids:
                fold9_skipped += 1
                continue
            gid = str(row["game_id"]).strip().split(":")[-1]
            color = str(row["color"]).strip().upper()
            sgf = row["sgf_content"]
            if pid in fit_pids:
                hd = _hd_from_sgf(sgf)
                k = (pid, gid, color)
                if k in tr_lut and tr_lut[k] != hd:
                    collisions += 1
                tr_lut[k] = hd
            elif fold_map.get(pid) == 7 and gid in fold7_gids:
                hd = _hd_from_sgf(sgf)
                k7 = (gid, color, _sig12(sgf))
                if k7 in f7_lut and f7_lut[k7] != hd:
                    collisions += 1
                f7_lut[k7] = hd
            elif pid in fold8_pids and gid in fold8_gids:
                hd = _hd_from_sgf(sgf)
                k8 = (gid, color, _sig12(sgf))
                if k8 in f8_lut and f8_lut[k8] != hd:
                    collisions += 1
                f8_lut[k8] = hd
    return tr_lut, f7_lut, f8_lut, fold9_skipped, collisions


def recover_exact_hd_arrays(fit_all: list[dict], raw_fold7: list[dict], raw_fold8: list[dict], raw_test: list[dict]):
    """Recover exact int8 HD[n] tags for train(0-6), fold7, fold8, and official test with 0 Fold 9 SGF reads."""
    assign = json.loads(ASSIGN_JSON.read_text(encoding="utf-8"))
    split_m = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    fold_map = {str(k): int(v) for k, v in assign["train_player_fold"].items()}
    fold8_pids = set(map(str, split_m["inner_val_players"]))
    fold9_pids = set(map(str, split_m["outer_holdout_players"]))

    fit_pids = {str(r["player_id"]) for r in fit_all}
    if fit_pids & fold9_pids or fit_pids & fold8_pids:
        raise RuntimeError("Training player overlap with Fold 8/9!")
    fold7_gids = {str(r["game_id"]).split(":")[-1] for r in raw_fold7}
    fold8_gids = {str(r["game_id"]).split(":")[-1] for r in raw_fold8}

    csv_files = sorted(RAW_HD_TRAIN_DIR.glob("train_*.csv"))
    if len(csv_files) != 10:
        raise RuntimeError(f"Expected 10 train_*.csv files in {RAW_HD_TRAIN_DIR}, found {len(csv_files)}")

    tr_lut: dict[tuple[str, str, str], int] = {}
    f7_lut: dict[tuple[str, str, str], int] = {}
    f8_lut: dict[tuple[str, str, str], int] = {}
    total_f9_skipped = 0
    total_collisions = 0
    tasks = [(str(p), fit_pids, fold_map, fold7_gids, fold8_pids, fold8_gids, fold9_pids) for p in csv_files]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for t_l, s7_l, s8_l, f9_s, col in pool.map(_scan_raw_hd_file, tasks):
            for k, v in t_l.items():
                if k in tr_lut and tr_lut[k] != v:
                    total_collisions += 1
                tr_lut[k] = v
            for k, v in s7_l.items():
                if k in f7_lut and f7_lut[k] != v:
                    total_collisions += 1
                f7_lut[k] = v
            for k, v in s8_l.items():
                if k in f8_lut and f8_lut[k] != v:
                    total_collisions += 1
                f8_lut[k] = v
            total_f9_skipped += f9_s
            total_collisions += col

    if total_collisions != 0:
        raise RuntimeError(f"Detected {total_collisions} HD tag collisions during lookup!")

    tr_hd = np.empty(len(fit_all), dtype=np.int8)
    for i, r in enumerate(fit_all):
        k = (str(r["player_id"]), str(r["game_id"]).split(":")[-1], str(r["target_color"]).upper())
        hd = tr_lut.get(k, -1)
        if hd < 0:
            raise RuntimeError(f"Missing raw HD match for train row {i}: {k}")
        tr_hd[i] = hd

    inf_rows = raw_fold7 + raw_fold8 + raw_test
    inf_hd = np.empty(len(inf_rows), dtype=np.int8)
    n7 = len(raw_fold7)
    n8 = len(raw_fold8)
    for i, r in enumerate(inf_rows):
        if i < n7:
            gid = str(r["game_id"]).split(":")[-1]
            col = str(r["target_color"]).upper()
            hd = f7_lut.get((gid, col, _sig12(r["sgf_content"])), -1)
            if hd < 0:
                raise RuntimeError(f"Missing Fold 7 HD match at {i}: {(gid, col)}")
        elif i < n7 + n8:
            gid = str(r["game_id"]).split(":")[-1]
            col = str(r["target_color"]).upper()
            hd = f8_lut.get((gid, col, _sig12(r["sgf_content"])), -1)
            if hd < 0:
                raise RuntimeError(f"Missing Fold 8 HD match at {i}: {(gid, col)}")
        else:
            hd = _hd_from_sgf(r["sgf_content"])
            if hd < 0:
                raise RuntimeError(f"Official Test row {i} missing inline HD[n] tag")
        inf_hd[i] = hd

    return tr_hd, inf_hd, total_f9_skipped


def main():
    t0 = time.perf_counter()
    print("[1/5] Loading safe raw game manifests & unified cache alignment...")
    raw_old = r7.rows(r7.MOVE / "round4_additional_games.jsonl") + r7.rows(r7.R5 / "r5_additional_games.jsonl")
    raw6 = r7.rows(r7.RAW6)
    raw7 = r7.rows(r7.RAW7) if r7.RAW7.exists() else []

    f_old = rc.read_map(r7.R5 / "scaled_train_game_features_64_big.jsonl")
    f6 = rc.read_map(r7.FEATURE6)
    f7_map = rc.read_map(r7.FEATURE7) if r7.FEATURE7.exists() else {}

    old_fit = rc.complete_train_rows(raw_old, f_old, min_moves=40)
    fit6 = rc.complete_train_rows(raw6, f6, min_moves=40)
    fit7 = rc.complete_train_rows(raw7, f7_map, min_moves=40)
    fit_all = old_fit + fit6 + fit7

    if any(int(r.get("fold", 9)) not in range(7) for r in fit_all):
        raise RuntimeError("Fold isolation violation in training rows")

    _, raw_fold7 = scale.load_shared_fold7()
    raw_fold8 = scale.runner.fold8_rows()
    raw_test = scale.runner.official_rows(scale.runner.PUB, "official_public") + scale.runner.official_rows(
        scale.runner.PRIV, "official_private"
    )
    infer_raw = raw_fold7 + raw_fold8 + raw_test
    all_rows = fit_all + infer_raw

    d = np.load(GAME_CACHE_NPZ, allow_pickle=False)
    tr_split_arr = d["tr_split"].tolist()
    tr_qid_arr = d["tr_qid"].tolist()
    tr_gid_arr = d["tr_gid"].tolist()
    inf_split_arr = d["inf_split"].tolist()
    inf_qid_arr = d["inf_qid"].tolist()
    inf_gid_arr = d["inf_gid"].tolist()
    d.close()

    n_tr = len(tr_qid_arr)
    n_inf = len(inf_qid_arr)
    if len(fit_all) != n_tr or len(infer_raw) != n_inf:
        raise RuntimeError(f"Row count mismatch: {len(fit_all)}/{n_tr}, {len(infer_raw)}/{n_inf}")

    for i, r in enumerate(fit_all):
        if (str(r["split"]), str(r["question_id"]), str(r["game_id"])) != (
            str(tr_split_arr[i]), str(tr_qid_arr[i]), str(tr_gid_arr[i])
        ):
            raise RuntimeError(f"Train row misalignment at {i}")
    for i, r in enumerate(infer_raw):
        if (str(r["split"]), str(r["question_id"]), str(r["game_id"])) != (
            str(inf_split_arr[i]), str(inf_qid_arr[i]), str(inf_gid_arr[i])
        ):
            raise RuntimeError(f"Infer row misalignment at {i}")

    print(f"[2/5] Extracting 128-dim target_color-aligned features for {len(all_rows):,} games (4 workers)...")
    t1 = time.perf_counter()
    tasks = [(i, r["sgf_content"], str(r["target_color"])) for i, r in enumerate(all_rows)]
    out = np.zeros((len(all_rows), 128), dtype=np.float32)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, vec in pool.map(extract_game_128, tasks, chunksize=128):
            out[i] = vec
    print(f"      Extracted {len(all_rows):,} x 128 in {time.perf_counter()-t1:.1f}s ({len(all_rows)/(time.perf_counter()-t1):.1f} games/s)")

    print(f"[3/5] Recovering true SGF Handicap HD[n] tags from {RAW_HD_TRAIN_DIR} (0 Fold 9 reads)...")
    t2 = time.perf_counter()
    tr_hd, inf_hd, f9_skipped = recover_exact_hd_arrays(fit_all, raw_fold7, raw_fold8, raw_test)
    tr_is_black = out[:n_tr, 120].astype(np.float32)
    inf_is_black = out[n_tr:, 120].astype(np.float32)
    n7 = len(raw_fold7)
    n8 = len(raw_fold8)
    print(
        f"      HD recovery done in {time.perf_counter()-t2:.1f}s (Fold 9 rows skipped before SGF parse: {f9_skipped:,})\n"
        f"      Train (0-6): { {int(k): int(v) for k, v in zip(*np.unique(tr_hd, return_counts=True))} }\n"
        f"      Fold 7     : { {int(k): int(v) for k, v in zip(*np.unique(inf_hd[:n7], return_counts=True))} }\n"
        f"      Fold 8     : { {int(k): int(v) for k, v in zip(*np.unique(inf_hd[n7:n7+n8], return_counts=True))} }\n"
        f"      Test       : { {int(k): int(v) for k, v in zip(*np.unique(inf_hd[n7+n8:], return_counts=True))} }"
    )

    print("[4/5] Sanity checking Black vs White feature symmetry & zero NaNs...")
    tr_v2 = out[:n_tr]
    inf_v2 = out[n_tr:]
    if not (np.isfinite(tr_v2).all() and np.isfinite(inf_v2).all()):
        raise RuntimeError("Non-finite values detected in m6_v2")
    print(f"      Target is_black fraction: train={float(tr_is_black.mean()):.4f}, infer={float(inf_is_black.mean()):.4f}")

    print("[5/5] Saving compressed aligned M6 v2 + HD + color cache...")
    np.savez_compressed(
        OUT_NPZ,
        tr_m6_v2=tr_v2,
        inf_m6_v2=inf_v2,
        tr_hd=tr_hd,
        inf_hd=inf_hd,
        tr_is_black=tr_is_black,
        inf_is_black=inf_is_black,
    )
    print(f"DONE: {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
