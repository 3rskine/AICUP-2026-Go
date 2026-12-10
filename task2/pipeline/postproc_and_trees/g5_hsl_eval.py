#!/usr/bin/env python3
"""Aggregate G5 HSL outputs and evaluate K1/FUSE without Fold-9 access."""
from __future__ import annotations

import os
import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "g5_hsl_cache"
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.task2_features import extract_40dim_task2

PROFILES = ("rank_10k", "rank_8k", "rank_6k", "rank_4k", "rank_2k", "rank_1d", "rank_3d", "rank_5d", "rank_7d", "rank_9d")
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
QUERY_SIZES = (5, 10, 15, 20)
SEED = 20261105
M6_SCORES = Path(os.environ.get("AICUP_M6_REF", str(ROOT / "data" / "fold8_per_question_scores.csv")))
UPLOAD_DIR = Path(os.environ.get("AICUP_SUBMISSION_OUT", str(ROOT / "runs" / "submissions")))
OFFICIAL_DIR = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(ROOT / "data" / "official_tests" / "task2")))
EXP_NEG_1 = math.exp(-1.0)


def feature_names():
    names = [f"mean_nll_{p}" for p in PROFILES]
    names += [f"nll_q10_{p}" for p in PROFILES]
    names += [f"nll_q50_{p}" for p in PROFILES]
    names += [f"nll_q90_{p}" for p in PROFILES]
    names += [f"top1_hit_rate_{p}" for p in PROFILES]
    names += [f"top3_hit_rate_{p}" for p in PROFILES]
    names += [f"policy_entropy_{p}" for p in PROFILES]
    names += [f"adjacent_nll_gap_{PROFILES[i]}_to_{PROFILES[i+1]}" for i in range(9)]
    names += [f"argmin_profile_fraction_{p}" for p in PROFILES]
    names += [f"phase_{phase}_mean_nll_{p}" for phase in ("opening", "middle", "end") for p in PROFILES]
    return names


def feature40_worker(arg):
    key, sgf_content = arg
    arr = extract_40dim_task2([{"sgf_content": sgf_content}])
    return key, np.asarray(arr, dtype=np.float32).reshape(-1).tolist()


def game_vector(acc):
    profile_ix = {p: i for i, p in enumerate(PROFILES)}
    n = len(acc["ply_to_ix"])
    nll, top1_arr, top3_arr, ent_arr = (acc[k][:n] for k in ("nll", "top1", "top3", "entropy"))
    phases = acc["phases"][:n]
    means, q10, q50, q90, top1, top3, entropy = [], [], [], [], [], [], []
    for p in PROFILES:
        j = profile_ix[p]
        ns = nll[:, j]
        ns = ns[np.isfinite(ns)]
        means.append(float(ns.mean()) if len(ns) else math.nan)
        q10.append(float(np.quantile(ns, .10)) if len(ns) else math.nan)
        q50.append(float(np.quantile(ns, .50)) if len(ns) else math.nan)
        q90.append(float(np.quantile(ns, .90)) if len(ns) else math.nan)
        top1.append(float(np.nanmean(top1_arr[:, j])) if n else math.nan)
        top3.append(float(np.nanmean(top3_arr[:, j])) if n else math.nan)
        entropy.append(float(np.nanmean(ent_arr[:, j])) if n else math.nan)
    gaps = [means[i+1] - means[i] for i in range(9)]
    hist = np.zeros(10, dtype=np.float32)
    narg = 0
    valid_moves = np.isfinite(nll).all(axis=1)
    for ix in np.flatnonzero(valid_moves):
        hist[int(np.argmin(nll[ix]))] += 1
        narg += 1
    if narg:
        hist /= narg
    phase_means = []
    for phase in ("opening", "middle", "end"):
        phase_mask = np.asarray([x == phase for x in phases])
        for p in PROFILES:
            j = profile_ix[p]
            vals = nll[phase_mask, j] if n else np.asarray([])
            vals = vals[np.isfinite(vals)]
            phase_means.append(float(vals.mean()) if len(vals) else means[j])
    vec = np.asarray(means + q10 + q50 + q90 + top1 + top3 + entropy + gaps + hist.tolist() + phase_means, dtype=np.float32)
    return vec, {"move_count_per_profile": {p: int(np.isfinite(nll[:,i]).sum()) for i,p in enumerate(PROFILES)}, "argmin_count": narg}


def aggregate(path, output_prefix):
    per_game = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            key = (r["split"], r["question_id"], r["game_id"])
            acc = per_game.get(key)
            if acc is None:
                acc = {"meta": {k: r.get(k) for k in ("question_id", "rank_label", "player_id", "fold", "sgf_sha")},
                       "ply_to_ix": {}, "phases": [None]*24,
                       "nll": np.full((24,10), np.nan, dtype=np.float32),
                       "top1": np.full((24,10), np.nan, dtype=np.float32),
                       "top3": np.full((24,10), np.nan, dtype=np.float32),
                       "entropy": np.full((24,10), np.nan, dtype=np.float32)}
                per_game[key] = acc
            ply = int(r["ply"])
            pi = acc["ply_to_ix"].setdefault(ply, len(acc["ply_to_ix"]))
            if pi >= 24:
                raise RuntimeError(f"more than 24 target moves in {key}")
            pj = PROFILES.index(r["profile"])
            acc["phases"][pi] = r["phase"]
            for metric in ("nll", "top1", "top3", "entropy"):
                acc[metric][pi,pj] = float(r[metric])
    features = {}
    output_path = OUT / f"{output_prefix}_game_features.jsonl"
    (OUT / "hsl_feature_schema.json").write_text(json.dumps({"game_feature_names": feature_names(),
        "question_feature_names": [f"question_game_mean__{x}" for x in feature_names()] +
                                   [f"question_game_sd__{x}" for x in feature_names()]}, indent=2)+"\n", encoding="utf-8")
    with output_path.open("w", encoding="utf-8") as f:
        for key, acc in per_game.items():
            vec, info = game_vector(acc)
            item = {"split": key[0], "question_id": key[1], "game_id": key[2], **acc["meta"], "features": vec.tolist(), "info": info}
            features[key] = item
            f.write(json.dumps(item, separators=(",", ":")) + "\n")
    per_game.clear()
    return features, output_path


def question_vector(game_items):
    x = np.stack([np.asarray(g["features"], dtype=np.float32) for g in game_items])
    return np.concatenate([np.nanmean(x, axis=0), np.nanstd(x, axis=0)]).astype(np.float32)


def write_question_aggregates(game_features, path):
    groups = defaultdict(list)
    for (split, _, _), item in game_features.items():
        groups[(split, str(item.get("question_id")))].append(item)
    with path.open("w", encoding="utf-8") as f:
        for (split, qid), items in sorted(groups.items()):
            vec = question_vector(items)
            row = {"split": split, "question_id": qid, "game_count": len(items), "features": vec.tolist()}
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return {split: sum(1 for (s, _) in groups if s == split) for split, _ in groups}


def load_fold8_questions():
    p = Path(os.environ.get("AICUP_FOLD8_Q", str(ROOT / "data" / "splits" / "val_questions_task2.json")))
    return json.loads(p.read_text(encoding="utf-8"))


def load_train_raw():
    p = OUT / "training_sample_games.jsonl"
    rows = [json.loads(line) for line in p.open(encoding="utf-8")]
    return rows


def load_official_questions():
    questions = []
    for split, filename in (("official_public", "rank_prediction_test_public.csv"),
                            ("official_private", "rank_prediction_test_private.csv")):
        with (OFFICIAL_DIR / filename).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                qid = row["question_id"]
                games = [{"game_id": f"{qid}_g{i}", "sgf_content": row[f"sgf_{i}"]}
                         for i in range(1, int(row["num_games"])+1)]
                questions.append({"split": split, "question_id": qid, "games": games})
    return questions


def make_player_episodes(game_features, raw_rows, folds):
    fold_set = set(folds if isinstance(folds, (list, tuple, set, range)) else [folds])
    selected = [r for r in raw_rows if int(r["fold"]) in fold_set]
    by_player = defaultdict(list)
    for r in selected:
        by_player[str(r["player_id"])].append(r)
    rng = random.Random(SEED + sum(fold_set))
    Xh, X40, y, players = [], [], [], []
    for pid, rows in sorted(by_player.items()):
        if len(rows) < 20:
            continue
        for size in QUERY_SIZES:
            games = rng.sample(rows, size)
            row_fold = int(rows[0]["fold"])
            split = "train_f0_6" if row_fold <= 6 else "fold7_tuning"
            items = [game_features[(split, x["question_id"], x["game_id"])] for x in games]
            Xh.append(question_vector(items))
            X40.append(np.mean([np.asarray(x["m6_40d"], dtype=np.float32) for x in items], axis=0))
            y.append(RANKS.index(rows[0]["rank_label"]))
            players.append(pid)
    return np.stack(Xh), np.stack(X40), np.asarray(y, dtype=np.int32), players


def decode(prob):
    rewards = np.zeros((10, 10), dtype=np.float64)
    for truth in range(10):
        for pred in range(10):
            d = abs(truth-pred)
            rewards[truth, pred] = 1.0 if d == 0 else EXP_NEG_1 if d == 1 else 0.0
    return np.argmax(np.asarray(probabilities_to_matrix(prob)) @ rewards, axis=1)


def probabilities_to_matrix(x):
    return np.asarray(x, dtype=np.float64)


def reward_scores(y, pred):
    d = np.abs(np.asarray(y, dtype=int) - np.asarray(pred, dtype=int))
    return np.where(d == 0, 1.0, np.where(d == 1, EXP_NEG_1, 0.0))


def paired_ci(candidate, baseline, cluster_ids, seed=SEED, n_boot=5000):
    groups = defaultdict(list)
    for i, c in enumerate(cluster_ids):
        groups[str(c)].append(i)
    names = sorted(groups)
    delta = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for j in range(n_boot):
        chosen = rng.choice(names, size=len(names), replace=True)
        ix = [i for name in chosen for i in groups[str(name)]]
        draws[j] = delta[ix].mean()
    lo, hi = np.quantile(draws, [.025,.975])
    return {"delta": float(delta.mean()), "ci95_lower": float(lo), "ci95_upper": float(hi),
            "cluster_count": len(names), "bootstrap_unit": "player_id; question_id fallback if reference player_id absent", "n_boot": n_boot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-rows", type=Path, default=OUT / "results_t12_b24.jsonl")
    ap.add_argument("--train-rows", type=Path, default=OUT / "train_results_t12_b24.jsonl")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()
    main_games, main_feature_path = aggregate(args.main_rows, "primary")
    qfeature_path = OUT / "primary_question_features.jsonl"
    q_counts = write_question_aggregates(main_games, qfeature_path)
    report = {"main_result_rows": str(args.main_rows), "main_games": len(main_games),
              "main_game_features": str(main_feature_path), "main_question_features": str(qfeature_path),
              "questions_by_split": q_counts, "profile_order": list(PROFILES), "fold9_games_used": 0}
    if args.aggregate_only:
        (OUT / "aggregation_summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        return 0
    train_games, train_feature_path = aggregate(args.train_rows, "training")
    raw = load_train_raw()
    f8_questions = load_fold8_questions()
    f8game_to_raw = {}
    for q in f8_questions:
        qid = str(q.get("question_id", q.get("questionId", q.get("id", ""))))
        for j, g in enumerate(q["games"]):
            gid = str(g.get("game_id", f"{qid}_g{j+1}"))
            f8game_to_raw[("fold8", qid, gid)] = g["sgf_content"]
    raw_by_key = {(r["split"], r["question_id"], r["game_id"]): r["sgf_content"] for r in raw}
    all40args = [(key, content) for key, content in raw_by_key.items()]
    all40args += list(f8game_to_raw.items())
    with ProcessPoolExecutor(max_workers=3) as pool:
        features40 = dict(pool.map(feature40_worker, all40args, chunksize=8))
    for item in train_games.values():
        item["m6_40d"] = features40[(item["split"], item["question_id"], item["game_id"])]
    Xh_train, X40_train, y_train, p_train = make_player_episodes(train_games, raw, range(7))
    Xh_tune, X40_tune, y_tune, p_tune = [], [], [], []
    Xh_tune, X40_tune, y_tune, p_tune = make_player_episodes(train_games, raw, 7)
    Xh_tune, X40_tune = np.asarray(Xh_tune), np.asarray(X40_tune)
    y_tune = np.asarray(y_tune, dtype=np.int32)
    f8_groups = defaultdict(list)
    for q in f8_questions:
        qid = str(q.get("question_id", q.get("questionId", q.get("id", ""))))
        f8_groups[qid] = [main_games[("fold8", qid, str(g.get("game_id", f"{qid}_g{i+1}")))] for i, g in enumerate(q["games"])]
    qids = list(f8_groups)
    Xh_eval = np.stack([question_vector(f8_groups[qid]) for qid in qids])
    X40_eval = np.stack([np.mean([features40[("fold8", qid, str(g.get("game_id", f"{qid}_g{i+1}")))] for i,g in enumerate(next(q for q in f8_questions if str(q.get("question_id", q.get("questionId", q.get("id", "")))) == qid)["games"])], axis=0) for qid in qids])
    truth_rows = {}
    with M6_SCORES.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            truth_rows[r["question_id"]] = r
    if set(qids) != set(truth_rows):
        raise RuntimeError(f"Fold8 question IDs differ from M6 reference: {len(qids)} vs {len(truth_rows)}")
    y_eval = np.asarray([RANKS.index(truth_rows[q]["truth"]) for q in qids], dtype=np.int32)
    baseline_reward = np.asarray([float(truth_rows[q]["reward"]) for q in qids], dtype=np.float64)
    cluster_ids = [truth_rows[q].get("player_id") or q for q in qids]
    rank_nll = defaultdict(lambda: defaultdict(list))
    for (split, _qid, gid), item in train_games.items():
        if split == "train_f0_6":
            rank = item["rank_label"]
            vec = np.asarray(item["features"])
            for i, prof in enumerate(PROFILES):
                rank_nll[rank][prof].append(float(vec[i]))
    rank_table = {rank: {prof: float(np.mean(rank_nll[rank][prof])) if rank_nll[rank][prof] else None for prof in PROFILES} for rank in RANKS}
    rank_table_path = OUT / "per_rank_mean_nll_folds0_6.json"
    rank_table_path.write_text(json.dumps({"profile_order": list(PROFILES), "rank_mean_nll": rank_table}, indent=2)+"\n", encoding="utf-8")

    evaluations = {}
    trained_models = {}
    for model_name, Xtrain_h, Xtune_h, Xeval_h in (("T2-HSL-K1", Xh_train, Xh_tune, Xh_eval),
        ("T2-HSL-FUSE", np.concatenate([Xh_train, X40_train],axis=1), np.concatenate([Xh_tune,X40_tune],axis=1), np.concatenate([Xh_eval,X40_eval],axis=1))):
        best = None
        for n_estimators in (100, 200, 300):
            model = lgb.LGBMClassifier(objective="multiclass", num_class=10, n_estimators=n_estimators,
                learning_rate=.05, num_leaves=15, min_child_samples=10, colsample_bytree=.8,
                subsample=.8, random_state=SEED, n_jobs=3, verbosity=-1)
            model.fit(Xtrain_h, y_train)
            prob = model.predict_proba(Xtune_h)
            tuning_score = float(reward_scores(y_tune, decode(prob)).mean())
            if best is None or tuning_score > best["tune_reward"]:
                best = {"n_estimators": n_estimators, "tune_reward": tuning_score}
        model = lgb.LGBMClassifier(objective="multiclass", num_class=10, n_estimators=best["n_estimators"],
            learning_rate=.05, num_leaves=15, min_child_samples=10, colsample_bytree=.8,
            subsample=.8, random_state=SEED, n_jobs=3, verbosity=-1)
        model.fit(Xtrain_h, y_train)
        trained_models[model_name] = model
        prob = model.predict_proba(Xeval_h)
        pred = decode(prob)
        score = reward_scores(y_eval, pred)
        ci = paired_ci(score, baseline_reward, cluster_ids)
        evaluations[model_name] = {"fold8_official_reward": float(score.mean()), "exact_count": int(np.sum(np.abs(y_eval-pred)==0)),
            "adjacent_count": int(np.sum(np.abs(y_eval-pred)==1)), "paired_delta_vs_m6_clean": ci,
            "tune_fold7_reward": best["tune_reward"], "selected_n_estimators": best["n_estimators"],
            "training_examples": int(len(y_train)), "tuning_examples": int(len(y_tune)), "fold8_questions": int(len(y_eval)),
            "probability_shape": list(prob.shape), "model_object": None}
        np.save(OUT / f"{model_name.lower().replace('-','_')}_fold8_probabilities.npy", prob)
        with (OUT / f"{model_name.lower().replace('-','_')}_fold8_predictions.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f); w.writerow(["question_id", "pred_rank"])
            for qid, ix in zip(qids, pred):
                w.writerow([qid, RANKS[int(ix)]])
    gated = [(name, float(v["paired_delta_vs_m6_clean"]["ci95_lower"]))
             for name, v in evaluations.items() if v["paired_delta_vs_m6_clean"]["ci95_lower"] > 0]
    submission_info = {"gate_passed": bool(gated), "files_written": []}
    if gated:
        selected_model = max(gated, key=lambda x: x[1])[0]
        model = trained_models[selected_model]
        official_questions = load_official_questions()
        official_ids, Xoh, official40_args = [], [], []
        for q in official_questions:
            items = [main_games[(q["split"], q["question_id"], g["game_id"])] for g in q["games"]]
            official_ids.append(q["question_id"])
            Xoh.append(question_vector(items))
            official40_args.extend(((q["split"], q["question_id"], g["game_id"]), g["sgf_content"]) for g in q["games"])
        with ProcessPoolExecutor(max_workers=3) as pool:
            official40 = dict(pool.map(feature40_worker, official40_args, chunksize=8))
        Xo40 = []
        for q in official_questions:
            Xo40.append(np.mean([official40[(q["split"], q["question_id"], g["game_id"])] for g in q["games"]], axis=0))
        Xofficial = np.stack(Xoh) if selected_model == "T2-HSL-K1" else np.concatenate([np.stack(Xoh), np.stack(Xo40)], axis=1)
        prob_official = model.predict_proba(Xofficial)
        pred_official = decode(prob_official)
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        sub_path = UPLOAD_DIR / "submission_rank_G5_hsl.csv"
        prob_path = UPLOAD_DIR / "submission_rank_G5_hsl_probabilities.npy"
        with sub_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question_id", "pred_rank"])
            for qid, ix in zip(official_ids, pred_official):
                w.writerow([qid, RANKS[int(ix)]])
        np.save(prob_path, prob_official)
        readme = UPLOAD_DIR / "README.md"
        line = f"- HOLD: {selected_model} G5 HumanSL passed the Fold-8 paired lower-bound gate; local files `{sub_path.name}` and `{prob_path.name}` were not uploaded."
        with readme.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        submission_info = {"gate_passed": True, "selected_model": selected_model,
            "paired_ci_lower": max(x[1] for x in gated), "submission_csv": str(sub_path),
            "probability_file": str(prob_path), "probability_shape": list(prob_official.shape),
            "rows": len(official_ids), "readme_line": str(readme), "files_written": [str(sub_path), str(prob_path), str(readme)]}
    report.update({"training_feature_rows": str(train_feature_path), "fold8_questions": len(qids), "fold8_game_features": 5000,
        "fold9_games_used": 0, "per_rank_mean_nll_folds0_6": str(rank_table_path), "models": evaluations,
        "m6_reference_reward": float(baseline_reward.mean()), "ci_cluster_ids_source": "M6 reference player_id; question_id fallback for blank IDs",
        "training_n_jobs": 3, "feature_processes": 3, "submission_gate": "write HOLD only if paired 95% CI lower bound > 0",
        "submission": submission_info})
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
