"""Stream all cached 64-move KataGo HumanSL JSONLs into compact float16 move tensors.

Stores strictly Folds 0-6 train games (81,450) and Fold 7 / Fold 8 / Official Test inference games (29,350)
in exact row alignment with `pm_unified_game_cache_v1.npz`.

Tensor shapes:
- tr_seq : [81450, 64, 43] float16
- inf_seq: [29350, 64, 43] float16

43 Channels per sampled turn (sorted ascending by ply):
- [0:10]  : nll per profile (rank_10k..rank_9d)
- [10:20] : entropy per profile
- [20:30] : top1 hit (0/1)
- [30:40] : top3 hit (0/1)
- [40]    : ply / 300.0
- [41]    : phase code (0=opening, 1=middle, 2=end)
- [42]    : valid_move_mask (1.0 if observed, 0.0 if padded)

Strict Data Isolation Guard: Fold 9 is NEVER read or indexed.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_eval as ev

CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
GAME_CACHE_NPZ = CACHE_DIR / "pm_unified_game_cache_v1.npz"
OUT_TR_NPY = CACHE_DIR / "pm_move_seq_tr_81450x64x43_f16.npy"
OUT_INF_NPY = CACHE_DIR / "pm_move_seq_inf_29350x64x43_f16.npy"
OUT_META = CACHE_DIR / "pm_move_seq_meta.json"

PROFILE_IX = {p: i for i, p in enumerate(ev.PROFILES)}
PHASE_MAP = {"opening": 0.0, "middle": 1.0, "end": 2.0}


_WORKER_SLOTS: dict[tuple[str, str, str], int] = {}
MAX_PLY_BUF = 80


def _init_worker(key_to_slot: dict[tuple[str, str, str], int]) -> None:
    global _WORKER_SLOTS
    _WORKER_SLOTS = key_to_slot


def build_byte_tasks() -> list[tuple[str, int, int]]:
    """Collect (filepath, start_byte, end_byte) tasks splitting multi-GB files across workers cleanly."""
    move_files: list[Path] = [
        CACHE_DIR / "moves_scale" / "inference_moves_64.jsonl",
        CACHE_DIR / "moves_scale" / "train_moves_64.jsonl",
    ]
    move_files += sorted((CACHE_DIR / "moves_r5" / "train64").rglob("r5_additional_moves64_*.jsonl"))
    move_files += sorted((CACHE_DIR / "moves_r6" / "train64").glob("e*/r6_additional_moves64_e*.jsonl"))
    move_files += sorted((CACHE_DIR / "moves_r7" / "train64").glob("e*/r7_additional_moves64_e*.jsonl"))

    tasks: list[tuple[str, int, int]] = []
    chunk_bytes = 512 * 1024 * 1024  # ~512MB slices to keep worker IPC arrays < 40 MB
    for p in move_files:
        if not p.exists():
            continue
        size = p.stat().st_size
        if size == 0:
            continue
        if size <= chunk_bytes:
            tasks.append((str(p), 0, size))
        else:
            with p.open("rb") as f:
                pos = 0
                while pos < size:
                    target = min(size, pos + chunk_bytes)
                    if target < size:
                        f.seek(target)
                        f.readline()  # advance cleanly past current '\n'
                        end = f.tell()
                    else:
                        end = size
                    tasks.append((str(p), pos, end))
                    pos = end
    return tasks


def parse_byte_chunk(arg: tuple[str, int, int]):
    filepath, start_b, end_b = arg
    allowed_slots = _WORKER_SLOTS
    cap = 360_000
    c_slot = np.empty(cap, dtype=np.int32)
    c_ply = np.empty(cap, dtype=np.int16)
    c_ph = np.empty(cap, dtype=np.uint8)
    c_vals = np.full((cap, 40), np.nan, dtype=np.float16)
    loc_map: dict[tuple[int, int], int] = {}
    n_loc = 0
    rows_scanned = 0
    rows_matched = 0

    with open(filepath, "rb") as f:
        f.seek(start_b)
        while f.tell() < end_b:
            line = f.readline()
            if not line:
                break
            rows_scanned += 1
            r = json.loads(line)
            fold = r.get("fold")
            if fold is not None and int(fold) == 9:
                raise RuntimeError(f"Fold 9 detected in {filepath}!")
            split_s = str(r["split"])
            if "fold9" in split_s:
                raise RuntimeError(f"Fold 9 split detected in {filepath}: {split_s}")
            slot = allowed_slots.get((split_s, str(r["question_id"]), str(r["game_id"])))
            if slot is None:
                continue
            p_ix = PROFILE_IX.get(str(r["profile"]))
            if p_ix is None:
                continue
            nll = float(r["nll"])
            ent = float(r["entropy"])
            t1 = float(r["top1"])
            t3 = float(r["top3"])
            if not (np.isfinite(nll) and np.isfinite(ent) and np.isfinite(t1) and np.isfinite(t3)):
                continue
            ply = int(r["ply"])
            k = (slot, ply)
            idx = loc_map.get(k)
            if idx is None:
                if n_loc == cap:
                    new_cap = cap * 2
                    ns = np.empty(new_cap, dtype=np.int32)
                    np_ = np.empty(new_cap, dtype=np.int16)
                    nph = np.empty(new_cap, dtype=np.uint8)
                    nv = np.full((new_cap, 40), np.nan, dtype=np.float16)
                    ns[:cap], np_[:cap], nph[:cap], nv[:cap] = c_slot, c_ply, c_ph, c_vals
                    c_slot, c_ply, c_ph, c_vals, cap = ns, np_, nph, nv, new_cap
                idx = n_loc
                n_loc += 1
                loc_map[k] = idx
                c_slot[idx] = slot
                c_ply[idx] = ply
                c_ph[idx] = int(PHASE_MAP.get(str(r.get("phase", "middle")), 1.0))
            c_vals[idx, p_ix] = np.float16(max(-60.0, min(60.0, nll)))
            c_vals[idx, 10 + p_ix] = np.float16(max(-60.0, min(60.0, ent)))
            c_vals[idx, 20 + p_ix] = np.float16(t1)
            c_vals[idx, 30 + p_ix] = np.float16(t3)
            rows_matched += 1

    return c_slot[:n_loc], c_ply[:n_loc], c_ph[:n_loc], c_vals[:n_loc], rows_scanned, rows_matched


def main():
    import gc

    t0 = time.perf_counter()
    print("[1/4] Loading unified game cache index...")
    d = np.load(GAME_CACHE_NPZ, allow_pickle=False)
    tr_split = d["tr_split"].tolist()
    tr_qid = d["tr_qid"].tolist()
    tr_gid = d["tr_gid"].tolist()
    inf_split = d["inf_split"].tolist()
    inf_qid = d["inf_qid"].tolist()
    inf_gid = d["inf_gid"].tolist()
    d.close()

    n_tr = len(tr_split)
    n_inf = len(inf_qid)
    total_slots = n_tr + n_inf

    # Assign contiguous global slot IDs: [0..n_tr-1] -> train, [n_tr..n_tr+n_inf-1] -> infer
    key_to_slot: dict[tuple[str, str, str], int] = {}
    for i, k in enumerate(zip(tr_split, tr_qid, tr_gid)):
        key_to_slot[(str(k[0]), str(k[1]), str(k[2]))] = i
    for i, k in enumerate(zip(inf_split, inf_qid, inf_gid)):
        key_to_slot[(str(k[0]), str(k[1]), str(k[2]))] = n_tr + i

    tasks = build_byte_tasks()
    print(f"      Total keys={len(key_to_slot)} (tr={n_tr}, inf={n_inf}), chunk tasks={len(tasks)}")

    print("[2/4] Streaming move JSONLs across 6 low-RAM workers into preallocated float16 buffers...")
    t1 = time.perf_counter()
    all_vals = np.full((total_slots, MAX_PLY_BUF, 40), np.nan, dtype=np.float16)
    all_plies = np.full((total_slots, MAX_PLY_BUF), -1, dtype=np.int16)
    all_ph = np.zeros((total_slots, MAX_PLY_BUF), dtype=np.uint8)
    all_len = np.zeros(total_slots, dtype=np.uint8)
    # Track per-slot ply->index map ONLY for multi-chunk slots (tiny fast check via slice)
    total_scanned = 0
    total_matched = 0
    next_log = 15_000_000
    overflow_plies = 0

    with ProcessPoolExecutor(max_workers=6, initializer=_init_worker, initargs=(key_to_slot,)) as pool:
        for cs, cply, cph, cvals, scanned, matched in pool.map(parse_byte_chunk, tasks):
            total_scanned += scanned
            total_matched += matched
            cs_l = cs.tolist()
            cply_l = cply.tolist()
            cph_l = cph.tolist()
            for row_i, (slot, ply, ph) in enumerate(zip(cs_l, cply_l, cph_l)):
                n = int(all_len[slot])
                pos = -1
                if n > 0:
                    plies_row = all_plies[slot, :n]
                    # fast search for existing ply
                    matches = np.flatnonzero(plies_row == ply)
                    if len(matches):
                        pos = int(matches[0])
                if pos < 0:
                    if n < MAX_PLY_BUF:
                        all_plies[slot, n] = ply
                        all_ph[slot, n] = ph
                        all_vals[slot, n] = cvals[row_i]
                        all_len[slot] = n + 1
                    else:
                        overflow_plies += 1
                else:
                    dst = all_vals[slot, pos]
                    src = cvals[row_i]
                    nan_mask = np.isnan(dst) & ~np.isnan(src)
                    if nan_mask.any():
                        dst[nan_mask] = src[nan_mask]
            del cs, cply, cph, cvals
            if total_scanned >= next_log:
                filled = int(np.count_nonzero(all_len))
                print(
                    f"      progress: scanned={total_scanned:,}, matched={total_matched:,}, "
                    f"slots={filled:,}/{total_slots:,} [{time.perf_counter()-t1:.1f}s]"
                )
                next_log += 15_000_000

    del key_to_slot
    gc.collect()
    filled_total = int(np.count_nonzero(all_len))
    print(
        f"      Parsed {total_scanned:,} lines, matched {total_matched:,} rows -> "
        f"{filled_total:,}/{total_slots:,} games (overflow_plies={overflow_plies}) [{time.perf_counter()-t1:.1f}s]"
    )

    print("[3/4] Packing contiguous float16 sequence tensors [N, 64, 43]...")
    tr_seq = np.zeros((n_tr, 64, 43), dtype=np.float16)
    inf_seq = np.zeros((n_inf, 64, 43), dtype=np.float16)
    tr_covered = 0
    inf_covered = 0
    missing_profile_fill = 0

    for slot in range(total_slots):
        n = int(all_len[slot])
        if n == 0:
            continue
        order = np.argsort(all_plies[slot, :n], kind="stable")
        if len(order) > 64:
            ix = np.linspace(0, len(order) - 1, 64).round().astype(int)
            order = order[ix]
        k = len(order)
        vecs = all_vals[slot, order].astype(np.float32)  # [k, 40]
        if np.isnan(vecs).any():
            missing_profile_fill += int(np.isnan(vecs).sum())
            with np.errstate(all="ignore"):
                for blk in (0, 10, 20, 30):
                    sub = vecs[:, blk : blk + 10]
                    nan_m = np.isnan(sub)
                    if nan_m.any():
                        row_means = np.where(nan_m.all(axis=1), 0.0, np.nanmean(sub, axis=1))
                        r_ix, c_ix = np.where(nan_m)
                        sub[r_ix, c_ix] = row_means[r_ix]
        dst = tr_seq[slot] if slot < n_tr else inf_seq[slot - n_tr]
        dst[:k, 0:40] = np.clip(vecs, -60.0, 60.0).astype(np.float16)
        dst[:k, 40] = (all_plies[slot, order].astype(np.float32) / 300.0).astype(np.float16)
        dst[:k, 41] = all_ph[slot, order].astype(np.float16)
        dst[:k, 42] = np.float16(1.0)
        if slot < n_tr:
            tr_covered += 1
        else:
            inf_covered += 1

    del all_vals, all_plies, all_ph, all_len
    gc.collect()

    print("[4/4] Saving float16 sequence arrays & metadata...")
    np.save(OUT_TR_NPY, tr_seq)
    np.save(OUT_INF_NPY, inf_seq)
    meta = {
        "n_tr": n_tr,
        "n_inf": n_inf,
        "tr_games_covered": tr_covered,
        "inf_games_covered": inf_covered,
        "rows_scanned": total_scanned,
        "rows_matched": total_matched,
        "overflow_plies_dropped": overflow_plies,
        "missing_profile_cells_imputed": missing_profile_fill,
        "shape_tr": list(tr_seq.shape),
        "shape_inf": list(inf_seq.shape),
        "fold9_games_read": 0,
        "elapsed_s": time.perf_counter() - t0,
    }
    OUT_META.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(
        f"DONE: tr={OUT_TR_NPY} ({OUT_TR_NPY.stat().st_size/1e6:.1f} MB), "
        f"inf={OUT_INF_NPY} ({OUT_INF_NPY.stat().st_size/1e6:.1f} MB), "
        f"tr_covered={tr_covered}/{n_tr}, inf_covered={inf_covered}/{n_inf}, elapsed={meta['elapsed_s']:.1f}s"
    )


if __name__ == "__main__":
    main()
