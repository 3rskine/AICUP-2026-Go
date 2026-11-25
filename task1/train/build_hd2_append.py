"""T-final-refit T1: append the handicap games (HD>=2) to the full official cache (11-23, user decision).

Why: the full cache (build_full8007_cache.py) kept only HD<=1. The user decided to keep handicap games
(讓子棋, HD 2-9): high-dan players giving stones to low-dan players carry style information.

How the handicap is handled (official Q&A Q13, already implemented in the T1 parser):
  - HD[2..9] games have no AB setup in the SGF, so g3.parse_canonical_sgf_moves() adds the standard
    star points for that handicap (HD_STAR_SGF, checked against the Q&A table).
  - The SGF B/W move labels are reversed for HD>=2, so the parser swaps them.
  - CSV `color` is the actual colour (Q13 choice B), used unchanged.
  - RE is the actual result; it is not used by the feature extractor.

Method: identical extraction to build_full8007_cache.py (same mmap parse, l1_gpu_metric features,
s72 mean/std copied from the parent cache). Existing rows are kept unchanged; the HD>=2 rows are appended
(one row per game). Players keep their pid index. CPU feature extraction only, no training.

Outputs (default OUT below):
  train_compact_full8007_hd2.npz, pid_players_full8007.json (unchanged), build_info_hd2.json
Run:  python build_hd2_append.py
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
BASE = REPO / "members" / "3rskine" / "data" / "T-435-t1-full-refit" / "cache_full8007"
OUT = REPO / "members" / "3rskine" / "data" / "T-435-t1-full-refit" / "cache_full8007_hd2"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    players = json.loads((BASE / "pid_players_full8007.json").read_text(encoding="utf-8"))
    pidx = {p: i for i, p in enumerate(players)}
    pset = set(players)

    with np.load(BASE / "train_compact_full8007.npz", allow_pickle=False) as old:
        keys = list(old.files)
        base = {k: old[k] for k in keys}
    n_base = len(base["pid_idx"])
    print(f"base rows {n_base}; players {len(players)}", flush=True)

    parts = {k: [] for k in ("coords", "side", "s72", "meta", "pid")}
    tot = 0
    n_has_ab = 0
    hd_counts = {}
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
                        if hd >= 2 and col in ("B", "W"):
                            row = next(csv.reader([mm[pos:end].decode("utf-8")]))
                            if "AB[" in row[4]:
                                n_has_ab += 1  # Q&A says these do not exist; counted to verify
                            hd_counts[hd] = hd_counts.get(hd, 0) + 1
                            tasks.append((len(tasks), col, row[4], hd))
                            pids.append(pidx[pid])
                    pos = end + 1
        if tasks:
            c, s, v, mt = m._extract_compact_list(tasks)
            parts["coords"].append(c); parts["side"].append(s); parts["s72"].append(v); parts["meta"].append(mt)
            parts["pid"].append(np.asarray(pids, dtype=np.int32))
            tot += len(tasks)
        del tasks, pids
        gc.collect()
        print(f"  {path.name}: HD2+ games so far {tot:,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    pid_new = np.concatenate(parts["pid"]) if parts["pid"] else np.zeros(0, dtype=np.int32)
    out_npz = OUT / "train_compact_full8007_hd2.npz"
    np.savez(out_npz,
             coords=np.concatenate([base["coords"]] + parts["coords"]),
             side=np.concatenate([base["side"]] + parts["side"]),
             s72=np.concatenate([base["s72"]] + parts["s72"]),
             meta=np.concatenate([base["meta"]] + parts["meta"]),
             pid_idx=np.concatenate([base["pid_idx"], pid_new]).astype(np.int32),
             n_players=np.int32(len(players)), s72_mean=base["s72_mean"], s72_std=base["s72_std"])
    (OUT / "pid_players_full8007.json").write_text(json.dumps(players), encoding="utf-8")
    counts = np.bincount(np.concatenate([base["pid_idx"], pid_new]), minlength=len(players))
    info = {"players": len(players), "base_rows": int(n_base), "added_hd2_games": int(tot),
            "added_by_hd": {str(k): v for k, v in sorted(hd_counts.items())},
            "games_total": int(counts.sum()), "players_with_0_games": int((counts == 0).sum()),
            "hd2_rows_with_AB_tag": int(n_has_ab),
            "note": "appended HD>=2 games (讓子 2-9) per user 11-23; handled by g3.parse_canonical_sgf_moves (Q13)"}
    (OUT / "build_info_hd2.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
