"""T-final-kuboki: simplified Kuboki-style strength estimator on the team's cached HumanSL and b28 features.

CPU only. LightGBM trees, no neural network, no backprop. Chen s-score is NOT used (blocked, see REPORT.md).

Ported from the official repo (go-chess-strength-estimation @ 633bfb1, evaluator_my_method.py), logic re-implemented here
(the official file is not executed; it needs Fox SGF/CSV inputs that are not in this repo):
  - feature schema "w/o s-score": per-player geometric-mean HumanSL priors for 10 ranks (prior_9d_gmean ... prior_10k_gmean),
    averaged over the games of a question; the "loss" block is replaced by the team's 64-dim b28 features (mean over games).
  - make_dataset: sample n games, average the per-game features (by-player variant).
  - train_model: LightGBM regression, mse, seed 42, num_boost_round 500, early_stopping 50, 80/20 split.
  - test_model: accuracy and accuracy+-1 on round(prediction).
Differences (all disclosed in REPORT.md):
  - Training samples are drawn per player (T2 questions are single-player), not per rank group.
  - The validation split is grouped by player (GroupShuffleSplit), not a stratified random split.
  - Rank-balanced sample weights (each rank gets the same total weight).
  - The regression output becomes a 10-class distribution through a discretized Gaussian; sigma is fit by negative
    log-likelihood on the player-grouped validation split (Folds 0-6 only).
  - Official reward decoding (argmax of expected payoff) instead of rounding.

Data: pm_unified_game_cache_v2.npz (tr_* = Folds 0-6 game rows; inf_* = Fold 7, official test and fold8 rows)
      pm_b28_blunder_kl_v1.npz (tr_b28, inf_b28). Only rows whose inf_split is fold7_shared, official_public or
      official_private are indexed. fold8 rows are never indexed or used (npz arrays load whole, so they sit in memory).

Usage: python -I members/3rskine/code/T-final-kuboki/run_simplified.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

for _p in (r"<USER_HOME>\AppData\Roaming\Python\Python314\site-packages", r"C:\Python314\Lib\site-packages"):
    if _p not in sys.path:
        sys.path.append(_p)

import numpy as np  # noqa: E402
import lightgbm as lgb  # noqa: E402
from scipy.special import ndtr  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
CACHE = Path(r"<WORKSPACE>\NOPE_AICUP\__3090_bundle\t2_g5_hsl_cache")
GAME_NPZ = CACHE / "pm_unified_game_cache_v2.npz"
B28_NPZ = CACHE / "pm_b28_blunder_kl_v1.npz"
POOL = REPO / "shared" / "t2_pool"
SPLITS = REPO / "shared" / "splits"
RES = REPO / "members" / "3rskine" / "results" / "T-final-kuboki"
CONTRACT = RES / "contract"
MODEL_ID = "KUBOKI-SIMPL-HSL-B28-LGBM"

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")  # tools/pm_nested_ensemble_judge_v2.py
ADJ = math.exp(-1.0)
PAYOFF = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0, 1.0,
                  np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0))
# cache column order (tools/g5_hsl_eval.py PROFILES) and author's prior column order (prior_9d ... prior_10k)
PROFILES = ("rank_10k", "rank_8k", "rank_6k", "rank_4k", "rank_2k", "rank_1d", "rank_3d", "rank_5d", "rank_7d", "rank_9d")
AUTHOR_PRIOR_IDX = [PROFILES.index(f"rank_{r}") for r in ("9d", "7d", "5d", "3d", "1d", "2k", "4k", "6k", "8k", "10k")]
QSIZES = (5, 10, 15, 20)
N_DRAWS = 20             # random n-game draws per player per question size
SEED = 20261122
LGB_PARAMS = {"objective": "regression", "metric": "mse", "verbosity": -1, "seed": 42, "force_col_wise": True}
N_ROUNDS = 500
EARLY_STOP = 50
SIGMA_GRID = np.round(np.arange(0.20, 3.0001, 0.05), 4)
VARIANTS = ("hsl_b28", "hsl_only", "b28_only")
INF_KEEP = ("fold7_shared", "official_public", "official_private")
N_BOOT = 2000


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_ids(p: Path) -> list[str]:
    with p.open("r", encoding="utf-8-sig", newline="") as f:
        return [r["question_id"] for r in csv.DictReader(f)]


def game_features(hsl: np.ndarray, b28: np.ndarray, variant: str) -> np.ndarray:
    gm = np.exp(-hsl[:, :10].astype(np.float64))[:, AUTHOR_PRIOR_IDX]   # per-game geometric mean of the played-move prior
    if variant == "hsl_b28":
        return np.concatenate([gm, b28.astype(np.float64)], axis=1).astype(np.float32)
    if variant == "hsl_only":
        return gm.astype(np.float32)
    if variant == "b28_only":
        return b28.astype(np.float32)
    raise ValueError(variant)


def load_inputs():
    g = np.load(GAME_NPZ, allow_pickle=False)
    b = np.load(B28_NPZ, allow_pickle=False)
    tr_fold = g["tr_fold"]
    if tr_fold.min() < 0 or tr_fold.max() > 6:
        raise RuntimeError("training rows must be Folds 0-6")
    tr = {"pid": g["tr_pid"], "rank": g["tr_rank"].astype(np.int64), "hsl": g["tr_hsl"], "b28": b["tr_b28"]}
    isp = g["inf_split"]
    keep = np.flatnonzero(np.isin(isp, INF_KEEP))   # fold8 rows are dropped here, before any feature is built
    inf = {"split": isp[keep], "qid": g["inf_qid"][keep], "hsl": g["inf_hsl"][keep], "b28": b["inf_b28"][keep]}
    return tr, inf


def question_rows(inf: dict, split_name: str, qids: list[str]) -> list[np.ndarray]:
    """Row positions (within the kept inf arrays) for each question id, in the order given by qids."""
    pos: dict[str, list[int]] = {}
    for i in np.flatnonzero(inf["split"] == split_name):
        pos.setdefault(str(inf["qid"][i]), []).append(int(i))
    return [np.asarray(pos.get(q, []), dtype=np.int64) for q in qids]


def gauss_probs(yhat: np.ndarray, sigma: float) -> np.ndarray:
    edges = np.concatenate([[-np.inf], np.arange(0.5, 9.5, 1.0), [np.inf]])   # 10 rank bins; tails go to the ends
    cdf = ndtr((edges[None, :] - yhat[:, None]) / sigma)
    p = np.clip(np.diff(cdf, axis=1), 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)


def reward_and_decode(p: np.ndarray, y: np.ndarray):
    pred = np.argmax(p @ PAYOFF.T, axis=1)
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0)), pred


def bootstrap_ci(x: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> int:
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True)
    CONTRACT.mkdir(parents=True, exist_ok=True)
    print(f"[start] {time.strftime('%Y-%m-%d %H:%M:%S')} python={sys.version.split()[0]} seed={SEED}", flush=True)

    # integrity: cache hashes against the bundle SHA256SUMS
    sums = {}
    for line in (CACHE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            h, name = line.split(None, 1)
            sums[name.strip().lstrip("*")] = h
    hashes = {}
    for p in (GAME_NPZ, B28_NPZ):
        hashes[p.name] = sha256(p)
        ok = hashes[p.name] == sums.get(p.name)
        print(f"[hash] {p.name} sha256={hashes[p.name]} matches_SHA256SUMS={ok}", flush=True)
        if not ok:
            raise RuntimeError(f"hash mismatch for {p.name}")

    tr, inf = load_inputs()
    kept = dict(zip(*np.unique(inf["split"], return_counts=True)))
    print(f"[data] train game rows={len(tr['pid'])} inf kept rows={len(inf['qid'])} splits={ {str(k): int(v) for k, v in kept.items()} }", flush=True)

    # player groups (training, Folds 0-6)
    uniq, inv = np.unique(tr["pid"], return_inverse=True)
    order = np.argsort(inv, kind="stable")
    player_rows = np.split(order, np.cumsum(np.bincount(inv))[:-1])
    player_rank = np.array([int(tr["rank"][r[0]]) for r in player_rows])
    assert all(len(set(tr["rank"][r].tolist())) == 1 for r in player_rows), "player with >1 rank"
    print(f"[data] players={len(player_rows)} players_per_rank={np.bincount(player_rank, minlength=10).tolist()}", flush=True)

    # questions
    f7_ids = read_ids(POOL / "RESNET-D4" / "fold7_ids.csv")
    te_ids = read_ids(POOL / "RESNET-D4" / "test_ids.csv")
    truth = json.loads((SPLITS / "t2_fold7_truth.json").read_text(encoding="utf-8-sig"))
    slim = {q["question_id"]: int(q["query_size"]) for q in json.loads((SPLITS / "t2_fold7_questions_slim.json").read_text(encoding="utf-8-sig"))}
    y7 = np.array([RANKS.index(truth[q]["rank"]) for q in f7_ids], dtype=np.int64)
    n7 = np.array([slim[q] for q in f7_ids], dtype=np.int64)
    te_n = {}
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        with (SPLITS / "t2_test" / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                te_n[r["question_id"]] = int(r["num_games"])
    nte = np.array([te_n[q] for q in te_ids], dtype=np.int64)
    f7_pos = question_rows(inf, "fold7_shared", f7_ids)
    pub_pos = question_rows(inf, "official_public", te_ids)
    priv_pos = question_rows(inf, "official_private", te_ids)
    te_pos = [np.concatenate([a, b]) for a, b in zip(pub_pos, priv_pos)]
    assert all(len(p) == n for p, n in zip(f7_pos, n7)), "fold7 game count != query_size"
    assert all(len(p) == n for p, n in zip(te_pos, nte)), "test game count != num_games"
    print(f"[data] fold7 questions={len(f7_ids)} sizes={ {int(k): int(v) for k, v in zip(*np.unique(n7, return_counts=True))} } "
          f"test questions={len(te_ids)} sizes={ {int(k): int(v) for k, v in zip(*np.unique(nte, return_counts=True))} }", flush=True)

    rng = np.random.default_rng(SEED)
    results = {}
    main_probs = {}
    for variant in VARIANTS:
        Xg_tr = game_features(tr["hsl"], tr["b28"], variant)
        Xg_inf = game_features(inf["hsl"], inf["b28"], variant)
        F = Xg_tr.shape[1]
        Xq7 = np.stack([Xg_inf[p].mean(axis=0) for p in f7_pos]).astype(np.float32)
        Xqt = np.stack([Xg_inf[p].mean(axis=0) for p in te_pos]).astype(np.float32)
        vres = {"n_features": F, "per_n": {}}
        p7_all = np.zeros((len(f7_ids), 10))
        pte_all = np.zeros((len(te_ids), 10))
        for n in QSIZES:
            elig = [i for i, r in enumerate(player_rows) if len(r) >= n]
            idx_rows, ys, groups = [], [], []
            for i in elig:
                rows = player_rows[i]
                for _ in range(N_DRAWS):
                    idx_rows.append(rng.choice(rows, size=n, replace=False))
                    ys.append(player_rank[i])
                    groups.append(i)
            idx = np.stack(idx_rows)
            X = np.empty((len(idx), F), dtype=np.float32)
            for s in range(0, len(idx), 8192):
                X[s:s + 8192] = Xg_tr[idx[s:s + 8192]].mean(axis=1)
            y = np.asarray(ys, dtype=np.float64)
            grp = np.asarray(groups)
            # player-grouped 80/20 split for early stopping (Folds 0-6 only)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            tri, vai = next(gss.split(X, y, groups=grp))
            dtr = lgb.Dataset(X[tri], y[tri], free_raw_data=False)
            dva = lgb.Dataset(X[vai], y[vai], reference=dtr, free_raw_data=False)
            model = lgb.train(LGB_PARAMS, dtr, num_boost_round=N_ROUNDS, valid_sets=[dtr, dva],
                              callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(period=0)])
            best = model.best_iteration or N_ROUNDS
            yv_hat = model.predict(X[vai], num_iteration=best)
            yv = y[vai].astype(np.int64)
            nll = [float(-np.log(np.clip(gauss_probs(yv_hat, s)[np.arange(len(yv)), yv], 1e-12, None)).mean()) for s in SIGMA_GRID]
            sigma = float(SIGMA_GRID[int(np.argmin(nll))])
            pv = np.round(yv_hat).clip(0, 9).astype(np.int64)
            val_acc = float((pv == yv).mean())
            val_acc1 = float((np.abs(pv - yv) <= 1).mean())
            # Fold 7 (out of sample; model trained on Folds 0-6 only)
            sel7 = np.flatnonzero(n7 == n)
            yhat7 = model.predict(Xq7[sel7], num_iteration=best)
            p7 = gauss_probs(yhat7, sigma)
            p7_all[sel7] = p7
            selt = np.flatnonzero(nte == n)
            pte_all[selt] = gauss_probs(model.predict(Xqt[selt], num_iteration=best), sigma)
            r7, pred7 = reward_and_decode(p7, y7[sel7])
            yh7 = np.round(yhat7).clip(0, 9).astype(np.int64)
            acc7 = float((yh7 == y7[sel7]).mean())
            acc71 = float((np.abs(yh7 - y7[sel7]) <= 1).mean())
            vres["per_n"][str(n)] = {
                "train_samples": int(len(idx)), "train_players": int(len(elig)),
                "fit_samples": int(len(tri)), "val_samples": int(len(vai)),
                "best_iteration": int(best), "sigma": sigma,
                "val_acc_round": val_acc, "val_acc_pm1_round": val_acc1,
                "fold7_questions": int(len(sel7)), "fold7_reward": float(r7.mean()),
                "fold7_acc_round": acc7, "fold7_acc_pm1_round": acc71,
                "fold7_exact_decode": float((pred7 == y7[sel7]).mean()),
            }
            print(f"[{variant}] n={n:2d} samples={len(idx)} players={len(elig)} best_iter={best} sigma={sigma:.2f} "
                  f"val_acc={val_acc:.4f} val_acc_pm1={val_acc1:.4f} | fold7 reward={r7.mean():.4f} "
                  f"acc={acc7:.4f} acc_pm1={acc71:.4f} (questions={len(sel7)})", flush=True)
        assert (p7_all.sum(axis=1) > 0.99).all() and (pte_all.sum(axis=1) > 0.99).all()
        rew, pred = reward_and_decode(p7_all, y7)
        lo, hi = bootstrap_ci(rew, seed=7)
        vres["fold7"] = {
            "reward_mean": float(rew.mean()), "reward_ci95_bootstrap": [lo, hi], "n_questions": int(len(rew)),
            "exact_acc_decoded": float((pred == y7).mean()),
            "adjacent_acc_decoded": float((np.abs(pred - y7) == 1).mean()),
            "reward_by_query_size": {str(n): float(rew[n7 == n].mean()) for n in QSIZES},
        }
        results[variant] = vres
        if variant == "hsl_b28":
            main_probs = {"fold7": p7_all, "test": pte_all}
        print(f"[{variant}] FOLD7 standalone reward={rew.mean():.4f} 95%CI=[{lo:.4f},{hi:.4f}] "
              f"exact={(pred == y7).mean():.4f}", flush=True)

    # contract (main variant only: hsl_b28)
    f7_pool = np.load(POOL / "RESNET-D4" / "fold7_probs.npy")
    dtype = f7_pool.dtype
    np.save(CONTRACT / "fold7_probs.npy", main_probs["fold7"].astype(dtype))
    np.save(CONTRACT / "test_probs.npy", main_probs["test"].astype(dtype))
    shutil.copyfile(POOL / "RESNET-D4" / "fold7_ids.csv", CONTRACT / "fold7_ids.csv")
    shutil.copyfile(POOL / "RESNET-D4" / "test_ids.csv", CONTRACT / "test_ids.csv")
    meta = {
        "model_id": MODEL_ID,
        "train_folds": [0, 1, 2, 3, 4, 5, 6],
        "seed": 42,
        "command": "python -I members/3rskine/code/T-final-kuboki/run_simplified.py",
        "method": "simplified Kuboki meta-model (LightGBM regression, per-question n in {5,10,15,20}) on HumanSL priors + b28 features; "
                  "Gaussian discretization of the regression output, sigma fit on player-grouped validation (Folds 0-6); Chen s-score not used",
        "features": "10 HumanSL per-game geometric-mean priors (author order 9d..10k) + 64 b28 features, averaged over the question's games",
        "source_repo": "https://github.com/kyotakuboki/go-chess-strength-estimation@633bfb13d58fa56d93c0b84438cf1282e22fb723",
        "external_models": "KataGo HumanSL b18c384nbt-humanv0 and KataGo kata1-b28c512nbt, via the team's cached features",
    }
    (CONTRACT / "contract.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[contract] wrote {CONTRACT} dtype={dtype}", flush=True)

    out = {"script": str(Path(__file__).resolve()), "model_id": MODEL_ID, "seed": SEED,
           "cache_sha256": hashes, "variants": results, "elapsed_s": round(time.time() - t0, 1)}
    (RES / "variants_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[done] elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
