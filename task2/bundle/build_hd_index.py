"""Build game_id -> HD index from official training CSVs, then count HD>=2 rows in the train partition meta."""
import csv, glob, json, re, sys
from collections import Counter
from pathlib import Path

SRC = Path(r"<WORKSPACE>\NOPE_AICUP\data\training")
CACHE = Path(r"<DATA_ROOT>\cache\t2_uint8_shards_f89_v1\train_folds_0_6_8_9")
OUT = Path(r"<WORKSPACE>\t2_bundle\hd_index.csv")
HD_RE = re.compile(r"HD\[(\d+)\]")
csv.field_size_limit(10**9)

hd = {}
missing_hd = 0
for f in sorted(SRC.glob("train_*.csv")):
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m = HD_RE.search(r["sgf_content"])
            if m is None:
                missing_hd += 1
                hd[r["game_id"]] = -1
            else:
                hd[r["game_id"]] = int(m.group(1))
print("games indexed:", len(hd), "missing HD tag:", missing_hd)

with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["game_id", "HD"])
    for g, h in hd.items():
        w.writerow([g, h])

total = Counter(); excl = Counter(); unmatched = 0
for mp in sorted(CACHE.glob("shard_*_meta.jsonl")):
    with open(mp, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["fold"] == 7:
                continue
            total["rows_fold_not7"] += 1
            h = hd.get(d["game_id"])
            if h is None:
                unmatched += 1
                continue
            if h >= 2:
                excl["HD>=2"] += 1
            else:
                excl["kept"] += 1
print("train rows (fold != 7):", dict(total))
print("result:", dict(excl), "unmatched game_id:", unmatched)
