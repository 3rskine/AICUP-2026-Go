"""把 Fold 7 與訓練棋手的對局轉成 extract_hsl_ll.py 可讀的題目格式 CSV（question_id,num_games,sgf_i,color_i）。

- fold7.csv：Fold 7 的 1148 題原樣轉換（`_shared_t2_fold7_questions.json`），question_id 不變。
- train.csv：T2 訓練棋手（Fold 0–6、8、9，D4）每段位抽 --players 位、每位抽 --games 盤；question_id = player_id。
- train_meta.json：player_id → rank、fold、game_ids（依 sgf_i 順序）。

用法：
  python build_ll_inputs.py --out <DATA_ROOT>/hsl_ll/inputs --players 200 --games 10
"""
from __future__ import annotations

import argparse, csv, json, random
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
NOPE = Path(r"<WORKSPACE>\NOPE_AICUP")
TRAIN_DIR = NOPE / "data" / "training"
F7_Q = NOPE / "dispatch" / "_shared_t2_fold7_questions.json"
FOLDS = REPO / "shared" / "splits" / "fold_assignment_v1.json"
MANIFEST = REPO / "shared" / "splits" / "split_manifest_v1.json"
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
MAXG = 20


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question_id", "num_games"] + [x for i in range(1, MAXG + 1) for x in (f"sgf_{i}", f"color_{i}")])
        for qid, games in rows:
            cells = [qid, len(games)]
            for i in range(MAXG):
                cells += [games[i][0], games[i][1]] if i < len(games) else ["", ""]
            w.writerow(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--players", type=int, default=200, help="每段位抽幾位訓練棋手")
    ap.add_argument("--games", type=int, default=10, help="每位棋手抽幾盤（≤20）")
    ap.add_argument("--seed", type=int, default=20261123)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    csv.field_size_limit(10**9)

    f7 = json.load(open(F7_Q, encoding="utf-8"))
    write_rows(a.out / "fold7.csv", [(q["question_id"], [(g["sgf_content"], g["color"]) for g in q["games"]]) for q in f7])
    print(f"fold7.csv：{len(f7)} 題，{sum(len(q['games']) for q in f7)} 盤", flush=True)

    fa = json.load(open(FOLDS, encoding="utf-8"))["train_player_fold"]
    man = json.load(open(MANIFEST, encoding="utf-8"))
    fold_of = {p: int(f) for p, f in fa.items() if int(f) != 7}
    fold_of.update({p: 8 for p in man["inner_val_players"]})
    fold_of.update({p: 9 for p in man["outer_holdout_players"]})

    rng = random.Random(a.seed)
    rows, meta = [], {}
    for rk in RANKS:
        by_p = {}
        with open(TRAIN_DIR / f"train_{rk}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                if r["player_id"] in fold_of:
                    by_p.setdefault(r["player_id"], []).append((r["game_id"], r["sgf_content"], r["color"]))
        players = sorted(by_p)
        rng.shuffle(players)
        for p in players[: a.players]:
            gs = by_p[p][:]
            rng.shuffle(gs)
            gs = gs[: min(a.games, MAXG)]
            rows.append((p, [(s, c) for _, s, c in gs]))
            meta[p] = {"rank": rk, "fold": fold_of[p], "game_ids": [g for g, _, _ in gs]}
        print(f"{rk}：可用棋手 {len(players)}，抽 {min(a.players, len(players))}", flush=True)
    write_rows(a.out / "train.csv", rows)
    json.dump(meta, open(a.out / "train_meta.json", "w", encoding="utf-8"))
    print(f"train.csv：{len(rows)} 位，{sum(len(g) for _, g in rows)} 盤", flush=True)


if __name__ == "__main__":
    main()
