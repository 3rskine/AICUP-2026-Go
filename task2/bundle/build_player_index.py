"""Player -> kept rows index for K-episode sampling (train partition, HD<=1, fold!=7). Read-only on cache."""
import json
from collections import defaultdict, Counter
from pathlib import Path

CACHE = Path(r"<DATA_ROOT>\cache\t2_uint8_shards_f89_v1\train_folds_0_6_8_9")
KEEP = Path(r"<WORKSPACE>\t2_bundle\cache_filter\keep_index.json")
OUT = Path(r"<WORKSPACE>\t2_bundle\cache_filter\player_index.json")

keep = json.loads(KEEP.read_text(encoding="utf-8"))
players = defaultdict(list)   # player_id -> [[shard, row, rank, game_id], ...]
game_rows = Counter()
rank_of = {}
for shard, info in keep.items():
    rows = set(info["kept_rows"])
    if not rows:
        continue
    with open(CACHE / f"{shard}_meta.jsonl", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i not in rows:
                continue
            d = json.loads(line)
            players[d["player_id"]].append([shard, i, d["rank"], d["game_id"]])
            game_rows[d["game_id"]] += 1
            rank_of[d["player_id"]] = d["rank"]

sizes = Counter(len(v) for v in players.values())
summary = {
    "players": len(players),
    "rows": sum(len(v) for v in players.values()),
    "distinct_games": len(game_rows),
    "rows_per_game_hist": dict(Counter(game_rows.values())),
    "rows_per_player_min_med_max": [min(len(v) for v in players.values()), sorted(len(v) for v in players.values())[len(players)//2], max(len(v) for v in players.values())],
    "players_with_ge_20_rows": sum(1 for v in players.values() if len(v) >= 20),
}
OUT.write_text(json.dumps({"summary": summary, "players": players}, ensure_ascii=False), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
