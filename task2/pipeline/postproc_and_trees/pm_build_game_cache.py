"""Build a fast unified game-level cache combining 119-dim HumanSL features and 40-dim behavioral features.

Strict Data Isolation Guard:
- Reads ONLY Folds 0-6 train games, shared Fold 7, frozen Fold 8, and Official Test.
- Fold 9 is NEVER read, referenced, or featurized.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_r7_contracts as r7
from tools import g5_hsl_scale as scale
from tools import g5_hsl_eval as ev

RANKS = ev.RANKS
OUT_PATH = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"


def main():
    t0 = time.perf_counter()
    print("[1/4] Loading raw game manifests and 119-dim HumanSL caches...")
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
    fmap = {**f_old, **f6, **f7_map}

    # Verify Fold isolation: strictly 0..6 only in fit_all
    bad_folds = [r.get("fold") for r in fit_all if int(r.get("fold", 9)) not in range(7)]
    if bad_folds:
        raise RuntimeError(f"Unsafe training fold detected: {bad_folds[:5]}")

    questions7, raw_fold7 = scale.load_shared_fold7()
    raw_fold8 = scale.runner.fold8_rows()
    raw_test = scale.runner.official_rows(scale.runner.PUB, "official_public") + scale.runner.official_rows(
        scale.runner.PRIV, "official_private"
    )
    infer_raw = raw_fold7 + raw_fold8 + raw_test
    finfer = rc.read_map(rc.MOVE_CACHE / "scaled_inference_game_features_64.jsonl")

    all_rows = fit_all + infer_raw
    print(f"      Train games (Folds 0-6): {len(fit_all)}, Inference games (F7/F8/Test): {len(infer_raw)} [{time.perf_counter()-t0:.2f}s]")

    print("[2/4] Extracting 40-dim Go behavioral features across all games (10 workers)...")
    t1 = time.perf_counter()
    args = [((str(r["split"]), str(r["question_id"]), str(r["game_id"])), r["sgf_content"]) for r in all_rows]
    with ProcessPoolExecutor(max_workers=10) as pool:
        m6_pairs = list(pool.map(ev.feature40_worker, args, chunksize=64))
    m6_map = dict(m6_pairs)
    print(f"      Extracted {len(m6_map)} 40-dim feature vectors in {time.perf_counter()-t1:.2f}s ({len(m6_map)/(time.perf_counter()-t1):.1f} games/s)")

    print("[3/4] Packing contiguous arrays and metadata...")
    # Pack train arrays
    n_tr = len(fit_all)
    tr_hsl = np.zeros((n_tr, 119), dtype=np.float32)
    tr_m6 = np.zeros((n_tr, 40), dtype=np.float32)
    tr_fold = np.zeros(n_tr, dtype=np.int32)
    tr_rank = np.zeros(n_tr, dtype=np.int32)
    tr_pid = []
    tr_split = []
    tr_qid = []
    tr_gid = []

    for i, r in enumerate(fit_all):
        k = (str(r["split"]), str(r["question_id"]), str(r["game_id"]))
        tr_hsl[i] = np.asarray(fmap[k]["features"], dtype=np.float32)
        tr_m6[i] = np.asarray(m6_map[k], dtype=np.float32)
        tr_fold[i] = int(r["fold"])
        tr_rank[i] = RANKS.index(str(r["rank_label"]))
        tr_pid.append(str(r["player_id"]))
        tr_split.append(k[0])
        tr_qid.append(k[1])
        tr_gid.append(k[2])

    # Pack infer arrays
    n_inf = len(infer_raw)
    inf_hsl = np.zeros((n_inf, 119), dtype=np.float32)
    inf_m6 = np.zeros((n_inf, 40), dtype=np.float32)
    inf_split = []
    inf_qid = []
    inf_gid = []

    for i, r in enumerate(infer_raw):
        k = (str(r["split"]), str(r["question_id"]), str(r["game_id"]))
        inf_hsl[i] = np.asarray(finfer[k]["features"], dtype=np.float32)
        inf_m6[i] = np.asarray(m6_map[k], dtype=np.float32)
        inf_split.append(k[0])
        inf_qid.append(k[1])
        inf_gid.append(k[2])

    print("[4/4] Saving compressed cache...")
    np.savez_compressed(
        OUT_PATH,
        tr_hsl=tr_hsl,
        tr_m6=tr_m6,
        tr_fold=tr_fold,
        tr_rank=tr_rank,
        tr_pid=np.asarray(tr_pid),
        tr_split=np.asarray(tr_split),
        tr_qid=np.asarray(tr_qid),
        tr_gid=np.asarray(tr_gid),
        inf_hsl=inf_hsl,
        inf_m6=inf_m6,
        inf_split=np.asarray(inf_split),
        inf_qid=np.asarray(inf_qid),
        inf_gid=np.asarray(inf_gid),
    )
    print(f"DONE: saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB) in {time.perf_counter()-t0:.2f}s")


if __name__ == "__main__":
    main()
