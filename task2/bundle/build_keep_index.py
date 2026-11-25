"""Per-shard keep/exclude index for the official train partition (HD>=2 and fold==7 removed).
Does NOT modify the official cache. Output is small and lives on C:."""
import csv, json, sys
from collections import Counter
from pathlib import Path

CACHE = Path(r"<DATA_ROOT>\cache\t2_uint8_shards_f89_v1\train_folds_0_6_8_9")
HD_CSV = Path(r"<WORKSPACE>\t2_bundle\hd_index.csv")
OUT = Path(r"<WORKSPACE>\t2_bundle\cache_filter")
OUT.mkdir(parents=True, exist_ok=True)

hd = {}
with open(HD_CSV, newline="", encoding="utf-8") as fh:
    for r in csv.DictReader(fh):
        hd[r["game_id"]] = int(r["HD"])

keep = {}
stats = Counter()
for mp in sorted(CACHE.glob("shard_*_meta.jsonl"), key=lambda p: p.name):
    shard = mp.name.replace("_meta.jsonl", "")
    kept, excl_hd, excl_fold = [], [], []
    with open(mp, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            d = json.loads(line)
            if d["fold"] == 7:
                excl_fold.append(i); continue
            if hd[d["game_id"]] >= 2:
                excl_hd.append(i); continue
            kept.append(i)
    keep[shard] = {"kept_rows": kept, "excluded_HD_ge_2": excl_hd, "excluded_fold7": excl_fold}
    stats["kept"] += len(kept); stats["HD_ge_2"] += len(excl_hd); stats["fold7"] += len(excl_fold)
    stats["shards"] += 1

(OUT / "keep_index.json").write_text(json.dumps(keep), encoding="utf-8")
summary = {"source_partition": str(CACHE), "rule": "drop fold==7 and HD>=2; HD from NOPE_AICUP\data\training SGF",
           "shards": stats["shards"], "kept_rows": stats["kept"], "excluded_HD_ge_2": stats["HD_ge_2"], "excluded_fold7": stats["fold7"]}
(OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
