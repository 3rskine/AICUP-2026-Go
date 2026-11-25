"""Player-grouped sample of Fold 0-6 training games for fitting the 29->10 mapping.

Only players whose fold is 0..6 (shared/splits/fold_assignment_v1.json) are considered. Rows of
Fold 7/8/9 players are dropped by player_id before any SGF content is used. Fold 7 is the
evaluation set and never enters the mapping fit.

Usage: stage_train_sample.py <out_dir> <n_players> <max_games_per_player> <seed>
Writes train_sample_games.tar (content-hash named SGFs) and train_sample_questions.json.
"""
import csv
import hashlib
import io
import json
import random
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
TRAIN_DIR = Path(r"<WORKSPACE>\NOPE_AICUP\data\training")
REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
OUT = Path(sys.argv[1])
N_PLAYERS = int(sys.argv[2])
MAX_G = int(sys.argv[3])
SEED = int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)

fold = {pid: int(f) for pid, f in json.loads((REPO / "shared/splits/fold_assignment_v1.json").read_text(encoding="utf-8"))["train_player_fold"].items()}
eligible = {pid for pid, f in fold.items() if f in range(0, 7)}

# pass 1: per-player game rows (no SGF kept)
rows_by_player = defaultdict(list)
rank_of = {}
for f in sorted(TRAIN_DIR.glob("train_*.csv")):
    with open(f, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = r["player_id"]
            if pid not in eligible or r["rank"] not in RANKS or r["color"] not in ("B", "W"):
                continue
            rows_by_player[pid].append((r["game_id"], r["color"]))
            rank_of[pid] = r["rank"]
pids = sorted(rows_by_player)
rng = random.Random(SEED)
chosen = rng.sample(pids, min(N_PLAYERS, len(pids)))
plan = {}
for pid in chosen:
    g = rows_by_player[pid]
    if len(g) > MAX_G:
        g = rng.sample(g, MAX_G)
    plan[pid] = g
need = {(pid, gid, c) for pid, gl in plan.items() for gid, c in gl}
print("eligible players", len(pids), "chosen", len(chosen), "game rows", len(need), flush=True)

# pass 2: keep SGF text only for chosen (player, game) rows
text = {}
for f in sorted(TRAIN_DIR.glob("train_*.csv")):
    with open(f, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            pid = r["player_id"]
            if pid not in plan:
                continue
            if (pid, r["game_id"], r["color"]) in need:
                text[(pid, r["game_id"], r["color"])] = r["sgf_content"]

contents = {}
questions = {}
for pid in chosen:
    refs = []
    for gid, c in plan[pid]:
        t = text.get((pid, gid, c))
        if t is None:
            continue
        h = "h" + hashlib.sha256(t.encode("utf-8")).hexdigest()[:16]
        contents[h] = t
        refs.append({"file_id": h, "color": c})
    questions[pid] = {"rank": rank_of[pid], "fold": fold[pid], "games": refs}
with tarfile.open(OUT / "train_sample_games.tar", "w") as tf:
    for name, t in sorted(contents.items()):
        data = t.encode("utf-8")
        info = tarfile.TarInfo(name=f"{name}.sgf")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
(OUT / "train_sample_questions.json").write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
folds = {q["fold"] for q in questions.values()}
ranks = defaultdict(int)
for q in questions.values():
    ranks[q["rank"]] += 1
print("players", len(questions), "games(slots)", sum(len(q["games"]) for q in questions.values()),
      "unique sgf", len(contents), "folds", sorted(folds), "rank counts", dict(sorted(ranks.items())), flush=True)
assert folds <= set(range(0, 7))
