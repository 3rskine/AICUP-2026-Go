"""T-435 (ADR-021): build the L1 compact training cache including Fold 8/9 players.

Same extraction as l1_gpu_metric.prepare_nn_cache (same features, HD<=1 filter, MAX_PLY),
but the player set is neural_train_players + Fold 8 (inner_val) + Fold 9 (outer_holdout).
SIM2 tune/confirm/bg players stay excluded, as in the parent cache.

- pid order: the original neural_train_players first (same indices as the parent cache, so the
  ArcFace rows of existing players keep their meaning), then the Fold 8 players, then the Fold 9 players, each sorted.
- s72_mean/s72_std are copied from the parent cache, not refit, because the cont32 weights were trained with them.
Writes train_compact_all.npz and pid_players_all.json. CPU only, no training.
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

L1 = Path(r"<DESKTOP>\NOPE_AICUP\__3090_bundle\l1")
os.environ.setdefault("L1_DIR", str(L1))
sys.path[:0] = [str(L1), str(L1 / "tools")]
import l1_gpu_metric as m  # noqa: E402

TRAIN_DIR = Path(r"<DESKTOP>\NOPE_AICUP\data\training")
OUT = Path(r"<DESKTOP>\AICUP-2026-Go\members\3rskine\data\T-435-t1-full-refit\cache_all")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    splits = json.loads((m.SIM2_CACHE / "player_splits.json").read_text(encoding="utf-8"))
    man = json.loads((m.HANDOFF / "split_manifest_v1.json").read_text(encoding="utf-8"))
    neural = [str(p) for p in sorted(splits["neural_train_players"])]
    f8 = sorted(set(map(str, man["inner_val_players"])))
    f9 = sorted(set(map(str, man["outer_holdout_players"])))
    held_list = sorted(set(map(str, splits["tune_players"])) | set(map(str, splits["confirm_players"])) | set(map(str, splits["bg_players"])))
    held = [p for p in held_list if p not in set(neural) | set(f8) | set(f9)]
    assert not set(neural) & (set(f8) | set(f9))
    players = neural + f8 + f9 + held
    pid_to_idx = {p: i for i, p in enumerate(players)}
    pset = set(players)
    print(f"players: neural {len(neural)} + f8 {len(f8)} + f9 {len(f9)} = {len(players)}", flush=True)

    with np.load(m.NN_CACHE / "train_compact.npz", allow_pickle=False) as par:
        s72_mean, s72_std = par["s72_mean"], par["s72_std"]
        par_n = int(par["n_players"])
    assert par_n == len(neural), (par_n, len(neural))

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
                            pids.append(pid_to_idx[pid])
                    pos = end + 1
        if tasks:
            c, s, v, mt = m._extract_compact_list(tasks)
            parts["coords"].append(c); parts["side"].append(s); parts["s72"].append(v); parts["meta"].append(mt)
            parts["pid"].append(np.asarray(pids, dtype=np.int32))
            tot += len(tasks)
        del tasks, pids
        gc.collect()
        print(f"  {path.name}: total={tot:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_npz = OUT / "train_compact_all.npz"
    pid_all = np.concatenate(parts["pid"])
    np.savez(out_npz, coords=np.concatenate(parts["coords"]), side=np.concatenate(parts["side"]),
             s72=np.concatenate(parts["s72"]), meta=np.concatenate(parts["meta"]), pid_idx=pid_all,
             n_players=np.int32(len(players)), s72_mean=s72_mean, s72_std=s72_std)
    (OUT / "pid_players_all.json").write_text(json.dumps(players), encoding="utf-8")
    counts = np.bincount(pid_all, minlength=len(players))
    info = {"players": len(players), "neural": len(neural), "f8": len(f8), "f9": len(f9), "sim2_held": len(held), "games": int(tot),
            "games_neural": int(counts[:len(neural)].sum()), "games_f8": int(counts[len(neural):len(neural) + len(f8)].sum()),
            "games_f9": int(counts[len(neural) + len(f8):len(neural) + len(f8) + len(f9)].sum()), "games_sim2_held": int(counts[len(neural) + len(f8) + len(f9):].sum()), "players_with_0_games": int((counts == 0).sum()),
            "s72_stats": "copied from parent train_compact.npz", "adr": "ADR-021", "note": "final refit on ALL labelled players incl. SIM2 tune/confirm/bg (user 2026-11-21: use all data)"}
    (OUT / "build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
