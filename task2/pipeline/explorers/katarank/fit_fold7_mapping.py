"""KataRank 29-class -> 10-label mapping fitted inside Fold 7 only (no Fold 0-6 sample, no tuning).

Fixed in advance:
- Question features (58): mean over the question's games of the subject-side 29-class probs, then
  mean over games of log(prob + 1e-6). The subject side of each game is its listed colour.
- Model: StandardScaler + multinomial LogisticRegression(C=1.0, max_iter=5000), no hyper-parameter search.
- fold7_probs: out-of-fold predictions from the same outer split the T2 nested judge uses,
  StableGroupKFold(5) over the Fold 7 questions in pool order with groups = player_id
  (tools/stable_groupkfold.py, which score_t2.py patches into the judge). Deterministic, no seed.
- test_probs: one fit on all Fold 7 questions, applied to the official public and private questions.

Usage:
  fit_fold7_mapping.py --npz-root <dir with fold7_full/ and test_full/> --out-dir <results dir> [--dry-run]
--dry-run runs the full code path on whatever chunks exist, skips questions without games, writes to
<out-dir>/dry_run/, and prints no reward or confusion numbers.
"""
import argparse
import csv
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
NOPE_EVAL = REPO / "members" / "3rskine" / "data" / "T-final-katarank" / "eval"
POOL = REPO / "shared" / "t2_pool" / "RESNET-D4"
sys.path.insert(0, str(REPO / "tools"))
from stable_groupkfold import StableGroupKFold  # noqa: E402  same class score_t2.py gives the judge

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJ = math.exp(-1.0)
PAYOFF = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0, 1.0,
                  np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0))
C_REG = 1.0
MODEL_ID = "KATARANK-FULL-F7MAP"


def load_games(d: Path):
    games, files = {}, sorted(glob.glob(str(d / "chunk_*_full.npz")))
    for f in files:
        z = np.load(f)
        for gid, b, w in zip(z["game_ids"], z["b_probs"], z["w_probs"]):
            games[str(gid)] = (b.astype(np.float64), w.astype(np.float64))
    return games, len(files)


def question_features(qmap, games, qids):
    X = np.zeros((len(qids), 58))
    keep = np.zeros(len(qids), dtype=bool)
    miss = Counter()
    for i, qid in enumerate(qids):
        sides = []
        for g in qmap[qid]["games"]:
            hit = games.get(g["file_id"])
            if hit is None:
                miss["game_missing"] += 1
                continue
            sides.append(hit[0] if g["color"] == "B" else hit[1])
        if not sides:
            miss["question_no_games"] += 1
            continue
        S = np.stack(sides)
        X[i, :29] = S.mean(axis=0)
        X[i, 29:] = np.log(S + 1e-6).mean(axis=0)
        keep[i] = True
    return X, keep, miss


def fit_predict(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C_REG, max_iter=5000).fit(sc.transform(Xtr), ytr)
    P = np.zeros((len(Xte), 10))
    P[:, clf.classes_] = clf.predict_proba(sc.transform(Xte))
    return P, clf.classes_


def read_ids(p: Path):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return [r["question_id"] for r in csv.DictReader(fh)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = a.out_dir / ("dry_run" if a.dry_run else "contract")
    out.mkdir(parents=True, exist_ok=True)

    ids7, idst = read_ids(POOL / "fold7_ids.csv"), read_ids(POOL / "test_ids.csv")
    truth = json.loads((REPO / "shared" / "splits" / "t2_fold7_truth.json").read_text(encoding="utf-8"))
    y = np.asarray([RANKS.index(truth[q]["rank"]) for q in ids7])
    groups = np.asarray([truth[q]["player_id"] for q in ids7])
    f7map = json.loads((NOPE_EVAL / "fold7_questions.json").read_text(encoding="utf-8"))
    tmap = json.loads((NOPE_EVAL / "test_questions.json").read_text(encoding="utf-8"))

    g7, n7 = load_games(a.npz_root / "fold7_full")
    gt, nt = load_games(a.npz_root / "test_full")
    X7, k7, m7 = question_features(f7map, g7, ids7)
    Xt, kt, mt = question_features(tmap, gt, idst)
    if not a.dry_run:
        assert k7.all(), f"Fold 7 questions without games: {int((~k7).sum())}"
        assert kt.all(), f"test questions without games: {int((~kt).sum())}"

    outer = list(StableGroupKFold(5).split(np.zeros(len(ids7)), y, groups))
    oof = np.zeros((len(ids7), 10))
    for tr, va in outer:
        tr_k, va_k = tr[k7[tr]], va[k7[va]]
        if len(va_k) == 0 or len(np.unique(y[tr_k])) < 2:
            assert a.dry_run, "empty fold or single-class training fold in the real run"
            continue
        P, cls = fit_predict(X7[tr_k], y[tr_k], X7[va_k])
        oof[va_k] = P
        if not a.dry_run:
            assert len(cls) == 10, f"fold classes {list(cls)}"

    tr_all = np.flatnonzero(k7)
    Pt = None
    if kt.any():
        Pt, cls_all = fit_predict(X7[tr_all], y[tr_all], Xt)
        assert len(cls_all) == 10 or a.dry_run
    else:
        assert a.dry_run, "no test questions with games in the real run"

    summary = {
        "dry_run": a.dry_run, "fold7_chunks": n7, "test_chunks": nt,
        "fold7_questions_with_games": int(k7.sum()), "test_questions_with_games": int(kt.sum()),
        "missing_fold7": dict(m7), "missing_test": dict(mt),
        "features": "58 = mean of subject-side 29-class probs (29) + mean of log(prob+1e-6) (29)",
        "classifier": f"StandardScaler + LogisticRegression(C={C_REG}, max_iter=5000), multinomial, no tuning",
        "outer_split": "StableGroupKFold(5) over fold7_ids.csv order, groups = player_id (same as judge)",
    }
    if a.dry_run:
        summary["scores"] = "suppressed (dry run, not for reporting)"
        (out / "dry_run_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return

    # Final: metrics on Fold 7 OOF (single model), written for the record.
    pred = np.argmax(oof @ PAYOFF.T, axis=1)
    d = np.abs(pred - y)
    rew = np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))
    cm = np.zeros((10, 10), dtype=int)
    for t, p_ in zip(y, pred):
        cm[t, p_] += 1
    per_class = {RANKS[i]: {"n": int((y == i).sum()), "recall_exact": float(cm[i, i] / max(1, cm[i].sum())),
                            "reward_mean": float(rew[y == i].mean())} for i in range(10)}
    summary.update({
        "fold7_single_model_reward_oof": float(rew.mean()),
        "fold7_exact_rate": float((d == 0).mean()), "fold7_adjacent_rate": float((d == 1).mean()),
        "fold_rewards": [float(rew[va].mean()) for _, va in outer],
        "per_class": per_class, "confusion_truth_rows_pred_cols": cm.tolist(), "class_order": list(RANKS),
    })
    (a.out_dir / "fold7_map_eval.json").write_text(json.dumps(summary | {"reward_per_question": rew.tolist()}, indent=2), encoding="utf-8")

    np.save(out / "fold7_probs.npy", oof.astype(np.float64))
    np.save(out / "test_probs.npy", Pt.astype(np.float64))
    for name, src in (("fold7_ids.csv", POOL / "fold7_ids.csv"), ("test_ids.csv", POOL / "test_ids.csv")):
        (out / name).write_bytes(src.read_bytes())
    contract = {
        "model_id": MODEL_ID,
        "method": "KataRank Full (nets/katarank/best.pt, sha256 5da24ebf7a63f061b2d6c5cefb291639dd8c76bbf4fa510bdaae82f2a6c9872c, 2026-10-16 checkpoint) per-game 29-class -> question features -> StandardScaler + multinomial LogisticRegression(C=1.0)",
        "train_folds": [7],
        "oof_fold7": True,
        "fold7_probs": "player-grouped out-of-fold within Fold 7 (StableGroupKFold(5), groups = player_id)",
        "test_probs": "fit on all Fold 7 questions",
        "seed": "deterministic (no randomness)",
        "command": "python members/3rskine/code/T-final-katarank/fit_fold7_mapping.py --npz-root <npz_root> --out-dir members/3rskine/results/T-final-katarank",
    }
    (out / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("per_class", "confusion_truth_rows_pred_cols", "fold_rewards")}, indent=2))


if __name__ == "__main__":
    main()
