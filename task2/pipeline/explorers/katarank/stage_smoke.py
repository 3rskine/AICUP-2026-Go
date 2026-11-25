"""Stage 3 Fold 0-6 training games for the KataRank smoke test.

Only players whose fold is 0..6 are read past the player_id filter. Fold 7/8/9 rows are dropped
before any SGF content is used. Writes <game_id>.sgf files and a manifest JSON.
"""
import csv
import json
import sys
from pathlib import Path

csv.field_size_limit(10**9)
TRAIN_DIR = Path(r"<WORKSPACE>\NOPE_AICUP\data\training")
FOLD_MAP = Path(r"<WORKSPACE>\AICUP-2026-Go\shared\splits\fold_assignment_v1.json")
OUT = Path(sys.argv[1])
N = int(sys.argv[2]) if len(sys.argv) > 2 else 3

fold_map = {pid: int(f) for pid, f in json.loads(FOLD_MAP.read_text(encoding="utf-8"))["train_player_fold"].items()}
OUT.mkdir(parents=True, exist_ok=True)
picked = []
seen_players = set()
with open(TRAIN_DIR / "train_5D.csv", encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        f = fold_map.get(row["player_id"])
        if f is None or f not in range(0, 7):
            continue
        if row["player_id"] in seen_players or row["color"] not in ("B", "W"):
            continue
        seen_players.add(row["player_id"])
        (OUT / f"{row['game_id']}.sgf").write_text(row["sgf_content"], encoding="utf-8")
        picked.append({"game_id": row["game_id"], "player_fold": f, "color": row["color"], "rank_label_used_for_smoke": False})
        if len(picked) >= N:
            break
(OUT.parent / "smoke_manifest.json").write_text(json.dumps(picked, indent=2), encoding="utf-8")
print(json.dumps(picked))
