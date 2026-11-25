"""T-final-refit T1: build the full official cache for ALL 8,007 official players (Folds 0-9).

Why: cache_all (T-435 build_all_cache.py) covers 7,523 players = neural 4,123 + Fold 8 800 + Fold 9 800
+ SIM2 tune/confirm/bg 1,800. The fold assignment (shared/splits/fold_assignment_v1.json) also lists
484 more Fold 0-7 players that neither list contains (10,047 official rows, median 8 games). They are
added here, so the T1 final refit uses every official player (FC C0-T1: 官方資料保留所有棋手).

Method: identical extraction to build_all_cache.py (same mmap parse, HD<=1, color B/W, l1_gpu_metric
features, s72 mean/std copied from the parent cache). Existing rows and pid indices are kept; the 484
new players are appended after the existing 7,523 (pid index 7523..8006). CPU feature extraction only,
no training.

Outputs (default OUT below):
  train_compact_full8007.npz, pid_players_full8007.json, build_info.json
Run:  python build_full8007_cache.py
"""
from __future__ import annotations

import csv
import gc
import json
import mmap
import os
import sys
import time
from pathlib import Path

import numpy as np

L1 = Path(r"<WORKSPACE>\NOPE_AICUP\__3090_bundle\l1")
os.environ.setdefault("L1_DIR", str(L1))
sys.path[:0] = [str(L1), str(L1 / "tools")]
import l1_gpu_metric as m  # noqa: E402

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
TRAIN_DIR = Path(r"<WORKSPACE>\NOPE_AICUP\data\training")
CACHE_ALL = REPO / "members" / "3rskine" / "data" / "T-435-t1-full-refit" / "cache_all"
OUT = REPO / "members" / "3rskine" / "data" / "T-435-t1-full-refit" / "cache_full8007"
FOLD_ASSIGN = REPO / "shared" / "splits" / "fold_assignment_v1.json"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fa = json.loads(FOLD_ASSIGN.read_text(encoding="utf-8"))
    fold_players = set(map(str, fa["train_player_fold"].keys()))
    fold_players |= set(map(str, fa["fold8_players"])) if isinstance(fa["fold8_players"], list) else set()
    old_players = json.loads((CACHE_ALL / "pid_players_all.json").read_text(encoding="utf-8"))
    old_set = set(old_players)

    with np.load(CACHE_ALL / "train_compact_all.npz", allow_pickle=False) as old:
        coords, side, s72, meta = old["coords"], old["side"], old["s72"], old["meta"]
        pid_old = old["pid_idx"]
        s72_mean, s72_std = old["s72_mean"], old["s72_std"]
        n_old = int(old["n_players"])
    assert n_old == len(old_players), (n_old, len(old_players))

    fold_only = sorted(p for p in fold_players if p not in old_set)
    print(f"cache_all players {len(old_players)}; fold-assignment players missing from it: {len(fold_only)}", flush=True)
    new_idx = {p: len(old_players) + i for i, p in enumerate(fold_only)}
    pset = set(fold_only)

    parts = {k: [] for k in ("coords", "side", "s72", "meta", "pid")}
    tot = 0
    for path in sorted(TRAIN_DIR.glob("train_*.csv")):
        t0 = time.perf_counter()
        tasks, pids = [], []
        with open(path, "rb") as fh:
            sz = fh.seek(0, 2)
            fh.seek(0)
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = mm.find(b"\n") + 1
                while pos < sz:
                    end = mm.find(b"\n", pos)
                    if end < 0:
                        end = sz
                    c1 = mm.find(b",", pos, end)
                    pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                    if pid in pset:
                        c2 = mm.find(b",", c1 + 1, end)
                        c3 = mm.find(b",", c2 + 1, end)
                        c4 = mm.find(b",", c3 + 1, end)
                        col = mm[c3 + 1:c4].decode("utf-8").strip().strip('"').upper()
                        hm = m.HD_RE_BYTES.search(mm[c4 + 1:min(end, c4 + 140)])
                        hd = int(hm.group(1)) if hm else 0
                        if hd <= 1 and col in ("B", "W"):
                            row = next(csv.reader([mm[pos:end].decode("utf-8")]))
                            tasks.append((len(tasks), col, row[4], hd))
                            pids.append(new_idx[pid])
                    pos = end + 1
        if tasks:
            c, s, v, mt = m._extract_compact_list(tasks)
            parts["coords"].append(c); parts["side"].append(s); parts["s72"].append(v); parts["meta"].append(mt)
            parts["pid"].append(np.asarray(pids, dtype=np.int32))
            tot += len(tasks)
        del tasks, pids
        gc.collect()
        print(f"  {path.name}: new games={tot:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    players = old_players + fold_only
    pid_new = np.concatenate(parts["pid"]) if parts["pid"] else np.zeros(0, dtype=np.int32)
    out_npz = OUT / "train_compact_full8007.npz"
    np.savez(out_npz,
             coords=np.concatenate([coords] + parts["coords"]),
             side=np.concatenate([side] + parts["side"]),
             s72=np.concatenate([s72] + parts["s72"]),
             meta=np.concatenate([meta] + parts["meta"]),
             pid_idx=np.concatenate([pid_old, pid_new]).astype(np.int32),
             n_players=np.int32(len(players)), s72_mean=s72_mean, s72_std=s72_std)
    (OUT / "pid_players_full8007.json").write_text(json.dumps(players), encoding="utf-8")
    counts = np.bincount(np.concatenate([pid_old, pid_new]), minlength=len(players))
    info = {"players": len(players), "fold_assignment_players": len(fold_players), "cache_all_players": len(old_players),
            "added_fold_players": len(fold_only), "added_games": int(tot), "games_total": int(counts.sum()),
            "players_with_0_games": int((counts == 0).sum()), "s72_stats": "copied from parent train_compact.npz",
            "source_fold_assignment": "shared/splits/fold_assignment_v1.json", "adr": "ADR-021",
            "note": "all official players of folds 0-9 (FC C0-T1); SIM2 tune/confirm/bg players included"}
    (OUT / "build_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
