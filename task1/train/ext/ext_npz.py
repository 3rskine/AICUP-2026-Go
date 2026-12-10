import os, sys, csv, json, hashlib, time
import numpy as np
BUNDLE = "/data/t1_infer/bundle/t1_infer_bundle"
os.environ["AICUP_WORK_DIR"] = BUNDLE
sys.path.insert(0, BUNDLE + "/l1")
sys.path.insert(0, BUNDLE + "/l1/tools")  # l1_gpu_metric imports t1_repertoire_g3 from here
import l1_gpu_metric as g
g.WORKERS = 16  # use all 16 logical CPUs (8 cores x 2 threads)
OUT = "/data/t1_resume/ext_out/"
LABEL_IDX = {"D": 0, "C": 1, "B": 2, "A": 3, "1D": 4, "2D": 5, "3D": 6, "4D": 7, "5D": 8, "6D": 9}
BATCH = 200000
SOURCES = ["ogs", "nngs", "fox"]

pid_idx = {}; pid_list = []; rank_map = {}
coords_parts = []; side_parts = []; s72_parts = []; meta_parts = []; pid_parts = []
batch = []; batch_pid = []
stats = {"rows": {}, "rows_HD0": {}, "rows_HD1": {}, "rows_skipped_bad_color_or_hd": {}}
t0 = time.time()

def flush():
    if not batch:
        return
    c, s, v, m = g._extract_compact_list(batch)
    coords_parts.append(c); side_parts.append(s); s72_parts.append(v); meta_parts.append(m)
    pid_parts.append(np.asarray(batch_pid, dtype=np.int32))
    batch.clear(); batch_pid.clear()
    print("flushed batch, total rows so far", sum(len(x) for x in pid_parts), round(time.time() - t0), "s", flush=True)

for src in SOURCES:
    n = 0; h0 = 0; h1 = 0; skip = 0
    with open(OUT + src + "_labeled.csv", encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for row in rd:
            n += 1
            pid, color, off, hd = row[0], row[2], row[3], int(row[9])
            if hd > 1 or color not in ("B", "W"):
                skip += 1
                continue
            if pid not in pid_idx:
                pid_idx[pid] = len(pid_list)
                pid_list.append(pid)
                rank_map[pid] = LABEL_IDX[off]
            batch.append((len(batch), color, row[10], hd))
            batch_pid.append(pid_idx[pid])
            if hd == 0:
                h0 += 1
            else:
                h1 += 1
            if len(batch) >= BATCH:
                flush()
    stats["rows"][src] = n; stats["rows_HD0"][src] = h0; stats["rows_HD1"][src] = h1
    stats["rows_skipped_bad_color_or_hd"][src] = skip
    print(src, "done", n, flush=True)
flush()

coords = np.concatenate(coords_parts)
side = np.concatenate(side_parts)
s72 = np.concatenate(s72_parts)
meta = np.concatenate(meta_parts)
pidx = np.concatenate(pid_parts)
npz_path = OUT + "ext_clean.npz"
np.savez(npz_path, coords=coords, side=side, s72=s72, meta=meta, pid_idx=pidx)
json.dump(pid_list, open(OUT + "pid_players_ext.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(rank_map, open(OUT + "rank_map_ext.json", "w", encoding="utf-8"), ensure_ascii=False)

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

summ = {
    "npz": npz_path, "npz_sha256": sha256(npz_path),
    "keys": {"coords": [list(coords.shape), str(coords.dtype)], "side": [list(side.shape), str(side.dtype)],
             "s72": [list(s72.shape), str(s72.dtype)], "meta": [list(meta.shape), str(meta.dtype)],
             "pid_idx": [list(pidx.shape), str(pidx.dtype)]},
    "rows_total": int(coords.shape[0]), "accounts": len(pid_list),
    "pid_players_ext": OUT + "pid_players_ext.json", "pid_players_ext_sha256": sha256(OUT + "pid_players_ext.json"),
    "rank_map_ext": OUT + "rank_map_ext.json", "rank_map_ext_sha256": sha256(OUT + "rank_map_ext.json"),
    "rank_map_label_counts": {k: sum(1 for v in rank_map.values() if v == i) for k, i in LABEL_IDX.items()},
    "per_source": stats,
    "seconds": round(time.time() - t0),
}
json.dump(summ, open(OUT + "ext_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1), flush=True)
