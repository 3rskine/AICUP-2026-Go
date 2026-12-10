"""Create a compact CPU-prepared training/evaluation bundle for the HSL fine-tune."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
ROOT = next((p for p in Path(__file__).resolve().parents if (p / "shared/t2_pool").exists()),
            Path(__file__).resolve().parents[3])
FOLD_FILE = ROOT / "shared" / "splits" / "fold_assignment_v1.json"
POOL_REF = ROOT / "shared" / "t2_pool" / "RESNET-D4"
MAX_MOVES = 64
WORKERS = 4
MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")
HD_RE = re.compile(r"HD\[(\d+)\]")


def parse_record(task):
    """Pickle-friendly parser for worker processes."""
    item, sgf = task
    h = HD_RE.search(sgf)
    moves = []
    for color, point in MOVE_RE.findall(sgf):
        moves.append([color, ord(point[0]) - 97, ord(point[1]) - 97] if len(point) == 2 else [color, -1, -1])
        if len(moves) == MAX_MOVES:
            break
    return item, int(h.group(1)) if h else 0, moves


def parse_many(records):
    with mp.Pool(WORKERS) as pool:
        yield from pool.imap(parse_record, records, chunksize=32)


def csv_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def qids(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [r["question_id"] for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--fold7-q", type=Path, default=ROOT / "shared/splits/t2_fold7_questions_slim.json")
    ap.add_argument("--test-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261113)
    a = ap.parse_args()
    if not 0 < a.frac <= 1:
        ap.error("--frac must be in (0, 1]")
    a.out.mkdir(parents=True, exist_ok=True)
    assignment = json.loads(FOLD_FILE.read_text(encoding="utf-8"))["train_player_fold"]
    folds = {p: int(f) for p, f in assignment.items() if int(f) in range(7)}
    counts = Counter()
    ranks = {}
    files = sorted(a.train_dir.glob("train_*.csv"))
    if not files:
        ap.error(f"no train_*.csv files in {a.train_dir}")
    for path in files:
        for r in csv_rows(path):
            if r["player_id"] in folds:
                counts[r["player_id"]] += 1
                ranks.setdefault(r["player_id"], r["rank"])
    keep_n = {p: min(n, max(4, round(a.frac * n))) for p, n in counts.items()}
    rng = random.Random(a.seed)
    reservoirs = {p: [] for p in keep_n}
    fold7_games = defaultdict(lambda: {"B": [], "W": []})
    seen = Counter()
    for path in files:
        for r in csv_rows(path):
            p = r["player_id"]
            if int(assignment.get(p, -1)) == 7:
                color = r["color"].strip().upper()
                if color in ("B", "W"):
                    fold7_games[p][color].append((r["game_id"], r["sgf_content"]))
                continue
            if p not in keep_n:
                continue
            seen[p] += 1
            bucket = reservoirs[p]
            entry = (r["game_id"], r["color"].strip().upper(), r["sgf_content"])
            n = keep_n[p]
            if len(bucket) < n:
                bucket.append(entry)
            else:
                j = rng.randrange(seen[p])
                if j < n:
                    bucket[j] = entry
    train_rows = [(p, f, rank, gid, color, sgf)
                  for p, f in folds.items() if p in reservoirs
                  for gid, color, sgf in reservoirs[p]
                  for rank in (None,)]
    tasks = ((row, sgf) for row in train_rows for sgf in (row[-1],))
    t0 = time.perf_counter()
    out_path = a.out / "train_sub.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as w:
        for row, hd, moves in parse_many(tasks):
            p, f, _rank, gid, color, _sgf = row
            obj = {"player": p, "fold": f, "rank": ranks[p], "game_id": gid,
                   "color": color, "hd": hd, "moves": moves}
            w.write(json.dumps(obj, separators=(",", ":")) + "\n")
    n_train = sum(map(len, reservoirs.values()))
    print(f"train: players={len(reservoirs)} folds=0-6 source_games={sum(counts.values())} kept={n_train} frac={n_train / max(1, sum(counts.values())):.4f}")
    print(f"train_parse: {n_train / max(time.perf_counter()-t0, 1e-9):.1f} games/s workers={WORKERS}")

    questions = []
    question_rng = random.Random(20261105)
    sizes = (5, 10, 15, 20)
    for player in sorted(fold7_games):
        color = question_rng.choice("BW")
        if len(fold7_games[player][color]) < sum(sizes):
            color = "W" if color == "B" else "B"
        pool = sorted(fold7_games[player][color])
        if len(pool) < sum(sizes):
            continue
        question_rng.shuffle(pool)
        offset = 0
        for size in sizes:
            qid = f"f7_q_{len(questions) + 1:05d}"
            games = [{"game_id": gid, "color": color, "sgf_content": sgf}
                     for gid, sgf in pool[offset:offset + size]]
            questions.append({"question_id": qid, "query_size": size, "games": games})
            offset += size
    expected_questions = json.loads(a.fold7_q.read_text(encoding="utf-8"))
    ref_ids = qids(POOL_REF / "fold7_ids.csv")
    if ([q["question_id"] for q in questions] != ref_ids
            or [q["question_id"] for q in expected_questions] != ref_ids
            or [q["query_size"] for q in questions] != [q["query_size"] for q in expected_questions]):
        raise ValueError("fold7 question IDs/order do not match the shared pool")
    t0 = time.perf_counter()
    fold7_records = [( (qi, gi, game["color"].strip().upper()), game["sgf_content"])
                     for qi, q in enumerate(questions) for gi, game in enumerate(q["games"])]
    fold7_parsed = defaultdict(list)
    for (qi, gi, color), hd, moves in parse_many(fold7_records):
        fold7_parsed[qi].append((gi, color, hd, moves))
    with gzip.open(a.out / "fold7_questions.jsonl.gz", "wt", encoding="utf-8") as w:
        for qi, q in enumerate(questions):
            gs = [{"color": color, "hd": hd, "moves": mv}
                  for _gi, color, hd, mv in sorted(fold7_parsed[qi])]
            w.write(json.dumps({"question_id": q["question_id"], "games": gs}, separators=(",", ":")) + "\n")
    n_q7_games = sum(len(q["games"]) for q in questions)
    print(f"fold7: questions={len(questions)} games={n_q7_games} parse_rate={n_q7_games / max(time.perf_counter()-t0, 1e-9):.1f} games/s")

    test_ids = qids(POOL_REF / "test_ids.csv")
    test_rows = {}
    for name in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        for r in csv_rows(a.test_dir / name):
            n = int(r["num_games"])
            test_rows[r["question_id"]] = [(r[f"color_{i}"].strip().upper(), r[f"sgf_{i}"])
                                             for i in range(1, n + 1)]
    if set(test_rows) != set(test_ids):
        raise ValueError("official test question IDs differ from the shared pool")
    t0 = time.perf_counter()
    test_records = [((qid, gi, color), sgf) for qid in test_ids
                    for gi, (color, sgf) in enumerate(test_rows[qid])]
    test_parsed = defaultdict(list)
    for (qid, gi, color), hd, moves in parse_many(test_records):
        test_parsed[qid].append((gi, color, hd, moves))
    with gzip.open(a.out / "test_questions.jsonl.gz", "wt", encoding="utf-8") as w:
        for qid in test_ids:
            gs = [{"color": color, "hd": hd, "moves": mv}
                  for _gi, color, hd, mv in sorted(test_parsed[qid])]
            w.write(json.dumps({"question_id": qid, "games": gs}, separators=(",", ":")) + "\n")
    n_test_games = sum(map(len, test_rows.values()))
    print(f"test: questions={len(test_ids)} games={n_test_games} parse_rate={n_test_games / max(time.perf_counter()-t0, 1e-9):.1f} games/s")
    print(f"bundle_data_bytes={sum(p.stat().st_size for p in a.out.iterdir() if p.is_file())}")


if __name__ == "__main__":
    main()
