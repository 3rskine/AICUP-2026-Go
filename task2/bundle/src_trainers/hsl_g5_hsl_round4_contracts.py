"""Train and emit auditable 64-move HSL Task-2 probability contracts."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

CPU_WORKERS = max(1, min(8, int(os.environ.get("G5_CPU_WORKERS", "8"))))
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = str(CPU_WORKERS)

import numpy as np
from sklearnex import patch_sklearn

patch_sklearn()
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
NOPE = Path(r"C:\Users\user\Desktop\NOPE_AICUP")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NOPE))
from tools import g5_hsl_eval as ev
from tools.g5_hsl_moves import aggregate_moves
from tools import g5_hsl_scale as scale
from tools import g5_hsl_scale_eval as scale_eval

CACHE = ROOT / "data" / "g5_hsl_cache"
MOVE_CACHE = CACHE / "moves_scale"
RUN_DIR = Path(os.environ.get(
    "G5_HSL_RUN_DIR",
    str(ROOT / "reports" / "2026" / "11_06" / "130700_G5_t2_hsl_50k_r2")))
CONTRACT_DIR = RUN_DIR / "t2_probs"
OLD_BAG = ROOT / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs" / "HSL-K1-21K-BAG"
OLD_FUSE = ROOT / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs" / "HSL-FUSE-21K"
TRUTH = Path(r"C:\Users\user\Desktop\NOPE_AICUP\dispatch\_shared_t2_fold7_questions.json.truth.json")
SEEDS = [20261106, 20261117, 20261143, 20261204, 20261212]
PARAMS = dict(objective="multiclass", num_class=10, n_estimators=120, learning_rate=.05,
              num_leaves=15, min_child_samples=10, colsample_bytree=.8, subsample=.8,
              n_jobs=CPU_WORKERS, verbosity=-1)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_map(path: Path) -> dict:
    rows = read_jsonl(path)
    return {(str(r["split"]), str(r["question_id"]), str(r["game_id"])): r for r in rows}


def ids_from_contract(split: str) -> list[str]:
    with (OLD_BAG / f"{split}_ids.csv").open(encoding="utf-8-sig", newline="") as f:
        return [str(r["question_id"]) for r in csv.DictReader(f)]


def id_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def complete_train_rows(raw: list[dict], feature_map: dict, min_moves: int) -> list[dict]:
    kept = []
    for r in raw:
        key = (str(r["split"]), str(r["question_id"]), str(r["game_id"]))
        f = feature_map.get(key)
        if f is None or int(r.get("fold", 9)) not in range(7):
            continue
        info = f.get("info", {})
        n = int(info.get("argmin_count", 0))
        counts = info.get("move_count_per_profile", {})
        if n < min_moves or set(counts) != set(ev.PROFILES) or len(set(counts.values())) != 1:
            continue
        vec = np.asarray(f.get("features", []), dtype=np.float32)
        if vec.shape != (119,) or not np.isfinite(vec).all():
            continue
        kept.append(r)
    return kept


def build_m6(raw_rows: list[dict]) -> tuple[dict, float, float]:
    args = [((str(r["split"]), str(r["question_id"]), str(r["game_id"])), r["sgf_content"])
            for r in raw_rows]
    t = time.perf_counter()
    with ProcessPoolExecutor(max_workers=CPU_WORKERS) as pool:
        values = list(pool.map(ev.feature40_worker, args, chunksize=16))
    elapsed = time.perf_counter() - t
    return dict(values), elapsed, len(values) / elapsed


def make_train_data(raw: list[dict], feats: dict, f40: dict):
    grouped = defaultdict(list)
    for r in raw:
        if int(r["fold"]) in range(7):
            grouped[(int(r["fold"]), str(r["rank_label"]), str(r["player_id"]))].append(r)
    Xh, X40, y, pids = [], [], [], []
    used_games = set()
    query_sizes = (5, 10, 15, 20)
    for (fold, rank, pid), games in sorted(grouped.items()):
        if rank not in ev.RANKS:
            raise RuntimeError(f"unknown rank {rank}")
        games = sorted(games, key=lambda x: str(x["game_id"]))
        seed = 20261105 + fold * 1009 + ev.RANKS.index(rank) * 97 + int(pid[:6], 16)
        order = np.random.default_rng(seed).permutation(len(games))
        ordered = [games[int(ix)] for ix in order]
        if len(ordered) >= min(query_sizes):
            used_games.update((str(r["question_id"]), str(r["game_id"])) for r in ordered)
        for qsize in query_sizes:
            if len(ordered) < qsize:
                continue
            selected = ordered[:qsize]
            keys = [(str(r["split"]), str(r["question_id"]), str(r["game_id"])) for r in selected]
            if any(k not in feats or k not in f40 for k in keys):
                raise RuntimeError(f"incomplete training features for fold={fold}, rank={rank}, pid={pid}")
            Xh.append(ev.question_vector([feats[k] for k in keys]))
            X40.append(np.mean([f40[k] for k in keys], axis=0))
            y.append(ev.RANKS.index(rank))
            pids.append(pid)
    if not Xh:
        raise RuntimeError("no training examples built")
    return np.stack(Xh), np.stack(X40), np.asarray(y, dtype=np.int32), pids, len(used_games)


def make_inference(ids: list[str], split: str, raw: list[dict], hsl_map: dict,
                   m6: dict) -> tuple[np.ndarray, np.ndarray]:
    raw_grouped = defaultdict(list)
    for r in raw:
        raw_grouped[(str(r["split"]), str(r["question_id"]))].append(r)
    hrows, xrows = [], []
    for qid in ids:
        actual = split
        if split == "test":
            actual = next((s for s in ("official_public", "official_private")
                           if (s, str(qid)) in raw_grouped), "")
        rows = raw_grouped.get((actual, str(qid)), [])
        keys = [(actual, str(qid), str(r["game_id"])) for r in rows]
        if not keys or any(k not in hsl_map or k not in m6 for k in keys):
            raise RuntimeError(f"missing {split} HSL/M6 features for question {qid}")
        hrows.append(ev.question_vector([hsl_map[k] for k in keys]))
        xrows.append(np.mean([m6[k] for k in keys], axis=0))
    return np.stack(hrows), np.stack(xrows)


def fit_models(name: str, Xh: np.ndarray, X40: np.ndarray, y: np.ndarray,
               player_ids: list[str], Xh7: np.ndarray, X407: np.ndarray):
    fuse = name.startswith("HSL-FUSE")
    X = np.concatenate([Xh, X40], axis=1) if fuse else Xh
    X7 = np.concatenate([Xh7, X407], axis=1) if fuse else Xh7
    if name.endswith("BAG"):
        by_player = defaultdict(list)
        for i, pid in enumerate(player_ids):
            by_player[str(pid)].append(i)
        players = sorted(by_player)
        rng = np.random.default_rng(20261106)
        models, p7s = [], []
        for seed in SEEDS:
            sampled = rng.choice(players, size=len(players), replace=True)
            ix = np.asarray([i for pid in sampled for i in by_player[pid]], dtype=np.int64)
            model = lgb.LGBMClassifier(**PARAMS, random_state=seed)
            model.fit(X[ix], y[ix])
            models.append(model)
            p7s.append(model.predict_proba(X7).astype(np.float32))
        return models, np.mean(p7s, axis=0).astype(np.float32)
    model = lgb.LGBMClassifier(**PARAMS, random_state=20261106)
    model.fit(X, y)
    return [model], model.predict_proba(X7).astype(np.float32)


def predict(models: list, name: str, Xh: np.ndarray, X40: np.ndarray) -> np.ndarray:
    X = np.concatenate([Xh, X40], axis=1) if name.startswith("HSL-FUSE") else Xh
    return np.mean([m.predict_proba(X).astype(np.float32) for m in models], axis=0).astype(np.float32)


def emit(name: str, models: list, p7: np.ndarray, Xh8: np.ndarray, X408: np.ndarray,
         Xht: np.ndarray, X40t: np.ndarray, ids: dict, fit_meta: dict,
         y7: np.ndarray) -> dict:
    folder = CONTRACT_DIR / name
    overwrite_name = os.environ.get("G5_OVERWRITE_CONTRACT_NAME", "")
    overwrite_existing = overwrite_name == name
    did_overwrite = False
    if folder.exists():
        if overwrite_existing:
            if not folder.is_dir() or not (folder / "contract_manifest.json").is_file():
                raise RuntimeError(f"refusing to overwrite an unaudited contract directory: {folder}")
            existing_manifest = json.loads((folder / "contract_manifest.json").read_text(encoding="utf-8"))
            if existing_manifest.get("name") != name:
                raise RuntimeError(f"contract overwrite name mismatch at {folder}")
            did_overwrite = True
        else:
            # Preserve already audited contract bytes on ordinary reruns.
            existing = np.load(folder / "fold7_probs.npy", allow_pickle=False)
            existing_score = float(ev.reward_scores(y7, ev.decode(existing)).mean())
            existing_manifest = json.loads((folder / "contract_manifest.json").read_text(encoding="utf-8"))
            if not np.isclose(existing_score, existing_manifest["fold7_reward_reloaded"], atol=1e-12, rtol=0):
                raise AssertionError(f"existing contract self-score mismatch {name}: {existing_score}")
            return {"path": str(folder.resolve()), "reward": existing_score,
                    "shapes": {"fold7": list(existing.shape)},
                    "reloaded_reward": existing_score, "preserved_existing_contract": True}
    else:
        folder.mkdir(parents=True, exist_ok=False)
    probs = {"fold7": p7, "fold8": predict(models, name, Xh8, X408),
             "test": predict(models, name, Xht, X40t)}
    shapes = {}
    for split, p in probs.items():
        if p.shape != (len(ids[split]), 10) or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1, atol=1e-5):
            raise RuntimeError(f"bad probability matrix {name}/{split}: {p.shape}")
        np.save(folder / f"{split}_probs.npy", p)
        with (folder / f"{split}_ids.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["question_id"])
            w.writerows([[x] for x in ids[split]])
        shapes[split] = list(p.shape)
    score = float(ev.reward_scores(y7, ev.decode(np.load(folder / "fold7_probs.npy", allow_pickle=False))).mean())
    if not np.isclose(score, fit_meta["fold7_reward_in_memory"], atol=1e-12, rtol=0):
        raise AssertionError(f"reload score mismatch {name}: {score} vs {fit_meta['fold7_reward_in_memory']}")
    manifest = {
        "name": name, "shapes": shapes, "column_order": list(ev.RANKS),
        "probability_rows_sum_to_1_atol": 1e-5,
        "id_sha256": {k: id_digest(v) for k, v in ids.items()},
        "fit_folds": list(range(7)), "fold9_read_or_featurized": False,
        "fold8_scored": False,
        "split_provenance": "same fitted folds0-6 model objects predict fold7, frozen fold8 and test",
        "feature_recipe": "10 KataGo HumanSL profiles; screened base games retain the existing 12-turn features, added games use up to 64 evenly sampled turns; per-profile mean/quantile NLL, top1/top3 agreement, entropy, phase mean NLL and profile gaps",
        "inference_feature_provenance": fit_meta.get("inference_feature_provenance", "unspecified HSL inference features"),
        "fold7_reward_reloaded": score, **fit_meta,
    }
    (folder / "contract_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {"path": str(folder.resolve()), "reward": score, "shapes": shapes,
            "reloaded_reward": score, "overwrote_existing": did_overwrite}


def main() -> int:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    CONTRACT_DIR.mkdir(parents=True, exist_ok=True)
    raw_base = read_jsonl(CACHE / "scaled_training_sample_games.jsonl")
    raw_extra = read_jsonl(MOVE_CACHE / "round4_additional_games.jsonl")
    if len(raw_base) != 21000 or any(int(r["fold"]) not in range(7) for r in raw_base + raw_extra):
        raise RuntimeError("fit data contains unexpected size or fold")
    if len({(r["question_id"], r["game_id"]) for r in raw_base + raw_extra}) != len(raw_base) + len(raw_extra):
        raise RuntimeError("duplicate player/game in combined fit data")
    all_raw = raw_base + raw_extra
    feature_path = MOVE_CACHE / "scaled_train_game_features_64.jsonl"
    feature_summary = MOVE_CACHE / "aggregate_64.json"
    agg = aggregate_moves(MOVE_CACHE / "train_moves_64.jsonl", feature_path, target_moves=64)
    feature_summary.write_text(json.dumps(agg, indent=2) + "\n", encoding="utf-8")
    move_feats = read_map(feature_path)
    feature24_path = MOVE_CACHE / "scaled_train_game_features_24.jsonl"
    agg24 = aggregate_moves(MOVE_CACHE / "train_moves_64.jsonl", feature24_path, target_moves=24)
    (MOVE_CACHE / "aggregate_24.json").write_text(json.dumps(agg24, indent=2) + "\n", encoding="utf-8")
    move24_feats = read_map(feature24_path)
    base_feats = read_map(CACHE / "scaled_train_game_features.jsonl")
    extra_fit = complete_train_rows(raw_extra, move_feats, min_moves=40)
    raw_base_fit = complete_train_rows(raw_base, base_feats, min_moves=12)
    raw_fit = raw_base_fit + extra_fit
    if len(raw_fit) < 21000 or len(raw_base_fit) < 20000:
        raise RuntimeError(f"insufficient complete train rows: base={len(raw_base_fit)}, additional={len(extra_fit)}")

    questions7, raw7 = scale.load_shared_fold7()
    raw8 = scale.runner.fold8_rows()
    raw_test = (scale.runner.official_rows(scale.runner.PUB, "official_public") +
                scale.runner.official_rows(scale.runner.PRIV, "official_private"))
    ids = {s: ids_from_contract(s) for s in ("fold7", "fold8", "test")}
    if [str(q["question_id"]) for q in questions7] != ids["fold7"]:
        raise RuntimeError("shared Fold7 question order differs from contract ids")
    infer_raw = raw7 + raw8 + raw_test
    inference64_path = MOVE_CACHE / "inference_moves_64.jsonl"
    infer_keys = {(str(r["split"]), str(r["question_id"]), str(r["game_id"])) for r in infer_raw}
    inference64_features = {}
    inference64_agg = None
    if inference64_path.exists() and inference64_path.stat().st_size:
        inference64_feature_path = MOVE_CACHE / "scaled_inference_game_features_64.jsonl"
        inference64_agg = aggregate_moves(inference64_path, inference64_feature_path, target_moves=64)
        inference64_features = read_map(inference64_feature_path)
    inference64_complete = (len(inference64_features) == len(infer_keys) and
                            {k for k in inference64_features if k in infer_keys} == infer_keys)
    inference64_complete_by_split = {
        split: ({k for k in inference64_features if k[0] == split} ==
                {k for k in infer_keys if k[0] == split})
        for split in ("fold7_shared", "fold8", "official_public", "official_private")
    }
    fold7_64_complete = inference64_complete_by_split["fold7_shared"]
    inference_provenance = ("64-move HSL features extracted for Fold7, frozen Fold8 and test"
                            if inference64_complete else
                            "existing screened 24-target-turn Fold7/Fold8/test HSL cache; 64-move inference incomplete")
    fit_raw_for_m6 = raw_fit + infer_raw
    m6, m6_elapsed, m6_rate = build_m6(fit_raw_for_m6)
    if len(m6) != len(fit_raw_for_m6):
        raise RuntimeError(f"M6 feature coverage: {len(m6)}/{len(fit_raw_for_m6)}")

    f7map24 = read_map(CACHE / "fold7_shared_game_features.jsonl")
    primary24 = read_map(CACHE / "primary_game_features.jsonl")
    f7map = inference64_features if fold7_64_complete else f7map24
    primary = inference64_features if inference64_complete else primary24
    ytruth = json.loads(TRUTH.read_text(encoding="utf-8"))
    y7 = np.asarray([ev.RANKS.index(ytruth[str(q)]['rank']) for q in ids['fold7']], dtype=np.int32)
    Xh7 = []
    X407 = []
    raw7_by_q = defaultdict(list)
    for r in raw7:
        raw7_by_q[str(r['question_id'])].append(r)
    for q in questions7:
        qid = str(q['question_id'])
        keys = [("fold7_shared", qid, str(g.get("game_id", f"{qid}_g{i+1}"))) for i, g in enumerate(q["games"])]
        Xh7.append(ev.question_vector([f7map[k] for k in keys]))
        X407.append(np.mean([m6[k] for k in keys], axis=0))
    Xh7, X407 = np.stack(Xh7), np.stack(X407)
    Xh8, X408 = make_inference(ids["fold8"], "fold8", infer_raw, primary, m6)
    Xht, X40t = make_inference(ids["test"], "test", infer_raw, primary, m6)

    feats = {**move_feats, **base_feats}
    base_Xh, base_X40, base_y, base_pid, base_used_games = make_train_data(raw_base_fit, feats, m6)
    full_Xh, full_X40, full_y, full_pid, full_used_games = make_train_data(raw_fit, feats, m6)
    curve = {}
    # Same-game 24/64 ablation: identical folds, player/game keys, query sizes,
    # and query sampling; only the number of HSL target moves changes.
    same24 = make_train_data(extra_fit, move24_feats, m6)
    same64 = make_train_data(extra_fit, move_feats, m6)
    Xh7_24 = []
    complete_f7_indices = []
    Xh7_64_available = []
    for q in questions7:
        qid = str(q["question_id"])
        keys = [("fold7_shared", qid, str(g.get("game_id", f"{qid}_g{i+1}")))
                for i, g in enumerate(q["games"])]
        Xh7_24.append(ev.question_vector([f7map24[k] for k in keys]))
        if all(k in inference64_features for k in keys):
            complete_f7_indices.append(len(Xh7_24) - 1)
            Xh7_64_available.append(ev.question_vector([inference64_features[k] for k in keys]))
    Xh7_24 = np.stack(Xh7_24)
    if complete_f7_indices:
        f7ix = np.asarray(complete_f7_indices, dtype=np.int64)
        y7_compare = y7[f7ix]
        X407_compare = X407[f7ix]
        Xh7_24_compare = Xh7_24[f7ix]
        Xh7_64_compare = np.stack(Xh7_64_available)
        models24, p24 = fit_models("HSL-K1-MOVES24", same24[0], same24[1], same24[2],
                                   same24[3], Xh7_24_compare, X407_compare)
        reward24 = float(ev.reward_scores(y7_compare, ev.decode(p24)).mean())
        models64, p64 = fit_models("HSL-K1-MOVES64", same64[0], same64[1], same64[2],
                                   same64[3], Xh7_64_compare, X407_compare)
        reward64 = float(ev.reward_scores(y7_compare, ev.decode(p64)).mean())
        curve["same_games_moves_comparison"] = {
            "training_games_24": same24[4], "training_games_64": same64[4],
            "fit_examples_24": len(same24[2]), "fit_examples_64": len(same64[2]),
            "fit_game_keys_identical": same24[4] == same64[4],
            "fold7_reward_24": reward24, "fold7_reward_64": reward64,
            "delta_64_minus_24": reward64 - reward24,
            "fold7_questions_compared": int(len(f7ix)),
            "inference_move_count": 64,
            "inference64_complete_by_split": inference64_complete_by_split}
        if inference64_complete and fold7_64_complete:
            meta64 = {"fit_game_count_actual": same64[4], "complete_feature_games_available": len(extra_fit),
                      "fit_players": len(set(same64[3])), "fit_examples": len(same64[2]),
                      "target_moves_per_fit_game": 64, "fit_folds": list(range(7)),
                      "lightgbm_parameters": {**PARAMS, "random_state": 20261106},
                      "seeds": [20261106], "fold7_reward_in_memory": reward64,
                      "fold7_questions": len(ids["fold7"]), "fold7_players": 287,
                      "fit_recipe": "additional-only 64-move HSL on same game keys as the 24-move comparison",
                      "inference_feature_provenance": inference_provenance,
                      "inference_feature_games": len(inference64_features),
                      "fit_game_keys_match_24_move_comparison": True,
                      "fold8_scored": False, "fold9_read_or_featurized": False}
            curve["contract/HSL-K1-MOVES64"] = emit(
                "HSL-K1-MOVES64", models64, p64, Xh8, X408, Xht, X40t, ids, meta64, y7)
            models64bag, p64bag = fit_models("HSL-K1-MOVES64-BAG", same64[0], same64[1], same64[2],
                                            same64[3], Xh7_64_compare, X407_compare)
            reward64bag = float(ev.reward_scores(y7_compare, ev.decode(p64bag)).mean())
            curve["HSL-K1-MOVES64-BAG-comparison"] = {
                "fold7_reward": reward64bag, "single_fold7_reward": reward64,
                "delta_bag_minus_single": reward64bag - reward64,
                "seeds": SEEDS, "bag_emitted": reward64bag > reward64}
            if reward64bag > reward64:
                bag_meta = {**meta64, "seeds": SEEDS,
                            "lightgbm_parameters": {**PARAMS, "random_state": SEEDS},
                            "fold7_reward_in_memory": reward64bag,
                            "fit_recipe": "additional-only 64-move HSL; five-seed player bootstrap bag"}
                curve["contract/HSL-K1-MOVES64-BAG"] = emit(
                    "HSL-K1-MOVES64-BAG", models64bag, p64bag, Xh8, X408, Xht, X40t,
                    ids, bag_meta, y7)
    else:
        curve["same_games_moves_comparison"] = {
            "training_games_24": same24[4], "training_games_64": same64[4],
            "fit_examples_24": len(same24[2]), "fit_examples_64": len(same64[2]),
            "fit_game_keys_identical": same24[4] == same64[4],
            "fold7_reward_24": None, "fold7_reward_64": None,
            "fold7_questions_compared": 0,
            "fold7_questions_64_complete_available": 0,
            "inference64_complete_by_split": inference64_complete_by_split,
            "inference_games_64": len(inference64_features),
            "inference_games_expected": len(infer_keys),
            "reason": "64-move inference feature coverage is incomplete"}
    for label, Xh, X40, y, pid, used_games in (("21K", base_Xh, base_X40, base_y, base_pid, base_used_games),
                                   (f"{len(raw_fit)//1000}K_actual", full_Xh, full_X40, full_y, full_pid, full_used_games)):
        for name in ("HSL-K1-BAG", "HSL-FUSE"):
            models, p7 = fit_models(name, Xh, X40, y, pid, Xh7, X407)
            reward = float(ev.reward_scores(y7, ev.decode(p7)).mean())
            curve[f"{label}/{name}"] = {"fold7_reward": reward, "fit_games_in_model": used_games,
                                        "fit_examples": len(y), "fit_players": len(set(pid)),
                                        "bag_seeds": SEEDS if name.endswith("BAG") else [20261106]}
            if label.endswith("actual"):
                contract_name = "HSL-K1-50K-BAG" if name.endswith("BAG") else "HSL-FUSE-50K"
                meta = {"fit_game_count_actual": used_games, "complete_feature_games_available": len(raw_fit),
                        "fit_players": len(set(pid)),
                        "fit_examples": len(y), "target_moves_per_fit_game": {"base": 12, "additional": 64},
                        "fit_folds": list(range(7)), "lightgbm_parameters": {**PARAMS,
                        "random_state": SEEDS if name.endswith("BAG") else 20261106},
                        "seeds": SEEDS if name.endswith("BAG") else [20261106],
                        "available_feature_games_by_fold_rank": dict(__import__("collections").Counter(f"{int(r['fold'])}:{r['rank_label']}" for r in raw_fit)),
                        "fold7_reward_in_memory": reward,
                        "fold7_questions": len(ids['fold7']), "fold7_players": 287,
                        "moves_feature_aggregation": agg,
                        "inference_feature_provenance": inference_provenance,
                        "inference_feature_aggregation_64": inference64_agg,
                        "m6_feature_games": len(m6), "m6_elapsed_s": m6_elapsed,
                        "m6_games_per_s": m6_rate}
                curve[f"contract/{contract_name}"] = emit(contract_name, models, p7, Xh8, X408,
                                                          Xht, X40t, ids, meta, y7)

    report = {"requested_contract_names": ["HSL-K1-50K-BAG", "HSL-FUSE-50K"],
              "actual_fit_games_total_selected": len(all_raw), "actual_fit_games_with_complete_features": len(raw_fit),
              "actual_fit_games_used_in_examples": full_used_games,
              "base_21k_games_with_complete_12_turn_features": len(raw_base_fit),
              "additional_games_with_at_least_40_of_64_sampled_turns": len(extra_fit),
              "additional_games_selected": len(raw_extra), "fit_folds": list(range(7)),
              "fold9_games_read": 0, "fold8_scored": False,
              "feature_aggregation": agg, "feature_aggregation_24": agg24,
              "inference64_complete": inference64_complete,
              "inference_feature_provenance": inference_provenance,
              "inference_feature_aggregation_64": inference64_agg,
              "m6_feature_games": len(m6),
              "m6_elapsed_s": m6_elapsed, "m6_games_per_s": m6_rate,
              "cpu_workers": CPU_WORKERS, "lightgbm_n_jobs": CPU_WORKERS, "dataloader_num_workers": 0,
              "curve": curve,
              "note": "Requested 50K labels are retained for routing, but manifests report actual safe fit counts. Base 21k games use the prior complete 12-turn HSL cache; new games use up to 64 target turns. The bounded manifest-certified source supports 29,571 selected games, not 50,000. Inference uses 64-move features only when complete; otherwise it uses the existing 24-move cache and reports the gap."}
    (RUN_DIR / "contract_training_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
