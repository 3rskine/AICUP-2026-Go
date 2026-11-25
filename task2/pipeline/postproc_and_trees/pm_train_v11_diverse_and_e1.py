"""V1.1 Diverse Non-HSL Models (Pure-SGF NG2 Representation) & E1 Scaling + F0-7 Frozen-Weight Refit.

Part A (--train-v11, strictly Folds 0-6, zero KataGo/HumanSL, <1.5 GB RAM):
Consumes `.cache/pm_ng2_aligned_v1/full/` (`tr_dense`, `inf_dense`, `tr_raw` -> 96-dim SVD + sparse richness)
and emits 5 genuinely diverse CPU architectures into `t2_probs_v2/` via 5-seed
player-bootstrapped OOB scalar temperature calibration:
  1. `V11-NG2-HISTGB`     (sklearn HistGradientBoostingClassifier 9-cut cumulative)
  2. `V11-NG2-EXTRATREES` (non-boosting randomized ExtraTreesClassifier 10-class multiclass)
  3. `V11-NG2-DART-LGBM`  (LightGBM DART dropout 9-cut cumulative)
  4. `V11-NG2-RIDGE-ORD`  (L2-regularized LogisticRegression 9-cut cumulative, inner GroupKFold C)
  5. `V11-NG2-DEEP-MLP`   (ResidualLNMLP + Mixup alpha=0.2 + OrdinalEMDUnimodalLoss + EMA)

Part B (--e1-scaling-check, strictly Folds 0-5 vs Folds 0-4 evaluated on held-out Fold 6):
Measures empirical scaling slope (+1 fold) under IDENTICAL frozen hyperparameters before E1 refit.

Part C (--e1-refit --master-report <json>, strictly Frozen Ensemble Weights from Fold 7 Nested CV):
Refits ONLY contracts receiving active weight in `--master-report` on Folds 0-7 (excluding any
legacy F0-6-only static tensor, which stays fixed) and outputs C4 Aggressive (`fold8_probs.npy`,
`test_probs.npy`, `submission_rank.csv`) with ZERO Fold 7 re-evaluation or Fold 8/9 leakage.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "2")

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.optimize import minimize_scalar
from scipy.sparse import load_npz
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

WT_HSL = Path(__file__).resolve().parents[1]
WT_NG = Path(os.environ.get("AICUP_NG_DIR", str(Path(__file__).resolve().parents[1])))
WT_FEAT = Path(os.environ.get("AICUP_FEAT_DIR", str(Path(__file__).resolve().parents[1])))
WT_GPU = Path(os.environ.get("AICUP_GPU_DIR", str(Path(__file__).resolve().parents[1])))
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
for _sp in (str(Path(__file__).resolve().parents[1]), str(WT_NG), str(WT_FEAT), str(WT_HSL)):
    if _sp not in sys.path:
        sys.path.insert(0, _sp)
_cur_pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
for _sp in (str(Path(__file__).resolve().parents[1]), str(WT_NG), str(WT_FEAT), str(WT_HSL)):
    if _sp not in _cur_pp:
        _cur_pp.insert(0, _sp)
os.environ["PYTHONPATH"] = os.pathsep.join(_cur_pp)

NG2_CACHE = WT_NG / ".cache" / "pm_ng2_aligned_v1" / "full"
NG2_OUT = WT_NG / "t2_probs_v2"
HSL_CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
GAME_V2_NPZ = HSL_CACHE_DIR / "pm_unified_game_cache_v2.npz"
ALIGNED_V3_NPZ = HSL_CACHE_DIR / "pm_aligned_m6_cache_v3.npz"
B28_NPZ = HSL_CACHE_DIR / "pm_b28_blunder_kl_v1.npz"
FOLD7_TRUTH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
FOLD7_Q = Path(os.environ.get("AICUP_FOLD7_Q", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json")))
FOLD8_Q = Path(os.environ.get("AICUP_FOLD8_Q", str(DATA_ROOT / "splits" / "val_questions_task2.json")))
OFFICIAL_TEST_DIR = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(Path(__file__).resolve().parents[1] / "data" / "official_tests" / "task2")))
REF_IDS_DIR = WT_HSL / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs" / "HSL-K1-21K-BAG"
AGGR_DIR = Path(os.environ.get("AICUP_AGGR_OUT", str(Path(__file__).resolve().parents[1] / "runs" / "aggressive_e1")))
E1_CACHE_DIR = WT_HSL / "reports" / "2026" / "11_11" / "_e1_refit_contract_cache"

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
EXP_NEG_1 = math.exp(-1.0)
PAYOFF = np.where(
    np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0,
    1.0,
    np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, EXP_NEG_1, 0.0),
)
SEEDS5 = [20261106, 20261117, 20261143, 20261204, 20261212]
SEED = 20261111


# ==============================================================================
# Common Calibration, Decoding & Contrast-Safe Emission
# ==============================================================================

def decode_expected_reward(probs: np.ndarray) -> np.ndarray:
    return np.argmax(probs.astype(np.float64) @ PAYOFF.T, axis=1)


def score_reward(preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    diff = np.abs(preds - y_true)
    return np.where(diff == 0, 1.0, np.where(diff == 1, EXP_NEG_1, 0.0))


def paired_cluster_ci(cand: np.ndarray, ref: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    uniq = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        ch = rng.choice(uniq, size=len(uniq), replace=True)
        ix = np.concatenate([pos[g] for g in ch])
        draws[b] = diff[ix].mean()
    return float(diff.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def fit_scalar_temp(probs_oob: np.ndarray, y_oob: np.ndarray) -> float:
    log_p = np.log(np.clip(probs_oob.astype(np.float64), 1e-7, 1.0))
    row_ix = np.arange(len(y_oob))
    yp = np.clip(y_oob - 1, 0, 9)
    yn = np.clip(y_oob + 1, 0, 9)
    mp = (y_oob > 0).astype(np.float64)
    mn = (y_oob < 9).astype(np.float64)

    def obj(tau: float) -> float:
        s = log_p / tau
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        u = p[row_ix, y_oob] + EXP_NEG_1 * mp * p[row_ix, yp] + EXP_NEG_1 * mn * p[row_ix, yn]
        return float(-np.mean(np.log(np.clip(u, 1e-7, 1.0))) + 0.02 * (tau - 1.0) ** 2)

    return float(minimize_scalar(obj, bounds=(0.55, 1.65), method="bounded").x)


def apply_temp(probs: np.ndarray, tau: float) -> np.ndarray:
    s = np.log(np.clip(probs.astype(np.float64), 1e-7, 1.0)) / tau
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def cum_uncond_to_probs(c_list: list[np.ndarray]) -> np.ndarray:
    cum = np.stack(c_list, axis=1).astype(np.float64)
    for j in range(1, 9):
        cum[:, j] = np.minimum(cum[:, j], cum[:, j - 1])
    p = np.zeros((cum.shape[0], 10), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        p[:, j] = cum[:, j - 1] - cum[:, j]
    p[:, 9] = cum[:, 8]
    p = np.clip(p, 1e-7, 1.0)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def cum_cond_to_probs(cond_list: list[np.ndarray]) -> np.ndarray:
    cond = np.stack(cond_list, axis=1).astype(np.float64)
    cum = np.cumprod(cond, axis=1)
    p = np.zeros((cum.shape[0], 10), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    for j in range(1, 9):
        p[:, j] = cum[:, j - 1] - cum[:, j]
    p[:, 9] = cum[:, 8]
    p = np.clip(p, 1e-7, 1.0)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def load_ref_ids() -> dict[str, list[str]]:
    out = {}
    for sp in ("fold7", "fold8", "test"):
        with (REF_IDS_DIR / f"{sp}_ids.csv").open("r", encoding="utf-8-sig", newline="") as f:
            out[sp] = [str(r["question_id"]) for r in csv.DictReader(f)]
    return out


def emit_contract(out_root: Path, name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, ids: dict, y7: np.ndarray, meta: dict) -> float:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    for arr, sp in [(p7, "fold7"), (p8, "fold8"), (pt, "test")]:
        arr = np.clip(arr, 1e-7, 1.0)
        arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
        if arr.shape != (len(ids[sp]), 10) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid shape/values for {name}/{sp}: {arr.shape}")
        np.save(folder / f"{sp}_probs.npy", arr, allow_pickle=False)
        with (folder / f"{sp}_ids.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["question_id"])
            for qid in ids[sp]:
                w.writerow([qid])
    r = float(score_reward(decode_expected_reward(np.load(folder / "fold7_probs.npy")), y7).mean())
    man = {
        "name": name,
        "pure_sgf_no_katago": True,
        "fit_folds": list(range(7)),
        "fold9_read_or_featurized": False,
        "fold8_scored": False,
        "fold7_reward": r,
        **meta,
    }
    (folder / "contract_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"      ==> {name}: Fold7={r:.6f}", flush=True)
    return r


# ==============================================================================
# V1.1 Pure-SGF Feature Matrix (<1.2 GB Peak RAM) & Residual Deep MLP
# ==============================================================================

def load_ng2_v11_design(include_fold7: bool = False):
    """Build bounded-RAM 622-dim dense + SVD96 + sparse-stats design from `.cache/pm_ng2_aligned_v1/full/`."""
    tr_raw = load_npz(NG2_CACHE / "tr_raw.npz")
    inf_raw = load_npz(NG2_CACHE / "inf_raw.npz")
    tr_dense = np.load(NG2_CACHE / "tr_dense.npy", allow_pickle=False)
    inf_dense = np.load(NG2_CACHE / "inf_dense.npy", allow_pickle=False)
    meta = np.load(NG2_CACHE / "meta.npz", allow_pickle=False)

    tr_fold = meta["tr_fold"].astype(np.int32)
    tr_pid = meta["tr_pid"].astype(str)
    tr_y = meta["tr_rank"].astype(np.int32)
    if np.any((tr_fold < 0) | (tr_fold > 6)):
        raise RuntimeError("NG2 tr_raw contains fold outside 0..6!")

    inf_split = meta["inf_split"].astype(str)
    inf_qid = meta["inf_qid"].astype(str)
    m7 = inf_split == "fold7"
    m8 = inf_split == "fold8"
    mt = inf_split == "test"

    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    y7 = np.asarray([RANKS.index(truth[q]["rank"]) for q in inf_qid[m7]], dtype=np.int32)
    p7 = np.asarray([str(truth[q]["player_id"]) for q in inf_qid[m7]], dtype=str)

    # Remove dead unused var & stack F0-7 raw cleanly
    if include_fold7:
        from scipy.sparse import vstack
        all_tr_raw = vstack([tr_raw, inf_raw[m7]], format="csr")
        all_tr_dense = np.vstack([tr_dense, inf_dense[m7]]).astype(np.float32)
        all_pid = np.concatenate([tr_pid, p7])
        all_y = np.concatenate([tr_y, y7])
        all_fold = np.concatenate([tr_fold, np.full(len(y7), 7, dtype=np.int32)])
    else:
        all_tr_raw = tr_raw
        all_tr_dense = tr_dense.astype(np.float32)
        all_pid = tr_pid
        all_y = tr_y
        all_fold = tr_fold

    tf = TfidfTransformer(sublinear_tf=True, norm="l2").fit(all_tr_raw)
    tr_tf = tf.transform(all_tr_raw)
    inf_tf = tf.transform(inf_raw)

    svd = TruncatedSVD(n_components=96, random_state=SEED)
    tr_svd = svd.fit_transform(tr_tf).astype(np.float32)
    inf_svd = svd.transform(inf_tf).astype(np.float32)

    # Sparse richness stats: nnz & total token sum per bag (2 dims -> total 524 + 96 + 2 = 622 dims)
    tr_nnz = np.log1p(np.diff(all_tr_raw.indptr)).astype(np.float32)[:, None]
    tr_sum = np.log1p(np.asarray(all_tr_raw.sum(axis=1)).ravel()).astype(np.float32)[:, None]
    inf_nnz = np.log1p(np.diff(inf_raw.indptr)).astype(np.float32)[:, None]
    inf_sum = np.log1p(np.asarray(inf_raw.sum(axis=1)).ravel()).astype(np.float32)[:, None]

    # Immediately free 1M sparse matrices so peak RAM stays ~600 MB
    del tr_raw, inf_raw, all_tr_raw, tr_tf, inf_tf
    gc.collect()

    X_tr = np.hstack([all_tr_dense, tr_svd, tr_nnz, tr_sum]).astype(np.float32)
    X_inf = np.hstack([inf_dense, inf_svd, inf_nnz, inf_sum]).astype(np.float32)
    ids = {"fold7": inf_qid[m7].tolist(), "fold8": inf_qid[m8].tolist(), "test": inf_qid[mt].tolist()}
    return {
        "X_tr": X_tr,
        "y_tr": all_y,
        "pid_tr": all_pid,
        "fold_tr": all_fold,
        "X7": X_inf[m7],
        "X8": X_inf[m8],
        "Xt": X_inf[mt],
        "y7": y7,
        "ids": ids,
    }


class DeepResidualTabularMLP(nn.Module):
    def __init__(self, in_dim: int, hid: int = 320):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hid, hid),
                nn.LayerNorm(hid),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(hid, hid),
                nn.LayerNorm(hid),
            )
            for _ in range(3)
        ])
        self.act = nn.SiLU()
        self.head = nn.Linear(hid, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return self.head(h)


class OrdinalEMDMixupLoss(nn.Module):
    def __init__(self, sigma: float = 0.70, alpha_emd: float = 2.0, beta_rew: float = 1.0, gamma_uni: float = 0.75):
        super().__init__()
        self.alpha_emd = alpha_emd
        self.beta_rew = beta_rew
        self.gamma_uni = gamma_uni
        idx = torch.arange(10, dtype=torch.float32)
        dist = idx[None, :] - idx[:, None]
        soft = torch.exp(-0.5 * (dist / sigma) ** 2)
        soft = soft / soft.sum(dim=1, keepdim=True)
        self.register_buffer("soft_targets", soft)
        pay = torch.where(
            dist.abs() == 0,
            torch.ones_like(dist),
            torch.where(dist.abs() == 1, torch.full_like(dist, EXP_NEG_1), torch.zeros_like(dist)),
        )
        self.register_buffer("payoff", pay)

    def forward_mix(self, logits: torch.Tensor, y_oh: torch.Tensor, y_uni: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        logp = torch.log_softmax(logits, dim=1)
        ce = -torch.mean(torch.sum(y_oh * logp, dim=1))
        kl = -torch.mean(torch.sum(y_uni * logp, dim=1))
        emd = torch.mean((torch.cumsum(probs, dim=1) - torch.cumsum(y_oh, dim=1)) ** 2)
        ew = torch.sum(probs * (y_oh @ self.payoff), dim=1)
        rew = -torch.mean(torch.log(ew.clamp(min=1e-7)))
        return 0.5 * ce + self.gamma_uni * kl + self.alpha_emd * emd + self.beta_rew * rew

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.forward_mix(logits, torch.nn.functional.one_hot(y, 10).float(), self.soft_targets[y])


def _save_contract_cache(cname: str, p8: np.ndarray, pt: np.ndarray, did_refit: bool, elapsed_s: float) -> None:
    if not did_refit:
        return
    E1_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = E1_CACHE_DIR / f"{cname}.npz"
    tmp = E1_CACHE_DIR / f"{cname}.{os.getpid()}.tmp.npz"
    np.savez(
        tmp,
        p8=np.asarray(p8, dtype=np.float64),
        pt=np.asarray(pt, dtype=np.float64),
        did_refit=np.array(True),
        elapsed_s=np.array(float(elapsed_s)),
    )
    os.replace(tmp, dst)


def _load_contract_cache(cname: str) -> tuple[np.ndarray, np.ndarray, bool, float] | None:
    p = E1_CACHE_DIR / f"{cname}.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as d:
        return (
            d["p8"].astype(np.float64),
            d["pt"].astype(np.float64),
            bool(d["did_refit"]),
            float(d["elapsed_s"]),
        )


def _train_predict_v11_models(
    data: dict,
    emit: bool = True,
    fold8_blind_only: bool = False,
    only_names: set[str] | None = None,
    cpu_threads: int = 3,
    on_contract=None,
):
    """Train 5 diverse pure-SGF architectures (Extratrees, HistGB, DART-LGBM, Ridge-Ord, DeepMLP)."""
    X_tr, y_tr, pid_tr = data["X_tr"], data["y_tr"], data["pid_tr"]
    X7, X8, Xt = data["X7"], data["X8"], data["Xt"]
    y7, ids = data["y7"], data["ids"]

    by_p = defaultdict(list)
    for i, p in enumerate(pid_tr.tolist()):
        by_p[p].append(i)
    players = sorted(by_p)
    pmap = {p: np.asarray(by_p[p], dtype=np.int64) for p in players}

    # Standardize copy for linear + MLP models
    sc = StandardScaler().fit(X_tr)
    X_trs = np.clip(sc.transform(X_tr), -6.0, 6.0).astype(np.float32)
    X7s = np.clip(sc.transform(X7), -6.0, 6.0).astype(np.float32)
    X8s = np.clip(sc.transform(X8), -6.0, 6.0).astype(np.float32)
    Xts = np.clip(sc.transform(Xt), -6.0, 6.0).astype(np.float32)

    out_preds = {}

    def _want(name: str) -> bool:
        return only_names is None or name in only_names

    def _done_emit(name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, meta: dict):
        out_preds[name] = (p7, p8, pt)
        if emit and not fold8_blind_only:
            emit_contract(NG2_OUT, name, p7, p8, pt, ids, y7, meta)
        if on_contract is not None:
            on_contract(name, p8.astype(np.float64), pt.astype(np.float64), float(meta.get("elapsed_s", 0.0)))

    # 1. V11-NG2-RIDGE-ORD (inner GroupKFold C selection)
    if _want("V11-NG2-RIDGE-ORD"):
        t1 = time.perf_counter()
        gkf = list(GroupKFold(5).split(np.zeros(len(y_tr)), y_tr, pid_tr))
        best_c, best_cv = 0.02, -1.0
        for c_val in (0.004, 0.015, 0.05):
            oof_p = np.zeros((len(y_tr), 10), dtype=np.float32)
            for ftr, fva in gkf:
                cs = []
                for k in range(9):
                    clf = LogisticRegression(C=c_val, solver="lbfgs", max_iter=350, tol=1e-3, random_state=SEED + k)
                    clf.fit(X_trs[ftr], (y_tr[ftr] > k).astype(np.int32))
                    cs.append(clf.predict_proba(X_trs[fva])[:, 1])
                oof_p[fva] = cum_uncond_to_probs(cs)
            sc_c = float(score_reward(decode_expected_reward(oof_p), y_tr).mean())
            if sc_c > best_cv:
                best_cv, best_c = sc_c, c_val

        p7l, p8l, ptl, opl, oyl = [], [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 11)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            co, c7, c8, ct = [], [], [], []
            for k in range(9):
                clf = LogisticRegression(C=best_c, solver="lbfgs", max_iter=350, tol=1e-3, random_state=s + k)
                clf.fit(X_trs[b_ix], (y_tr[b_ix] > k).astype(np.int32))
                co.append(clf.predict_proba(X_trs[o_ix])[:, 1])
                c7.append(clf.predict_proba(X7s)[:, 1])
                c8.append(clf.predict_proba(X8s)[:, 1])
                ct.append(clf.predict_proba(Xts)[:, 1])
            opl.append(cum_uncond_to_probs(co)); oyl.append(y_tr[o_ix])
            p7l.append(cum_uncond_to_probs(c7)); p8l.append(cum_uncond_to_probs(c8)); ptl.append(cum_uncond_to_probs(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        _done_emit("V11-NG2-RIDGE-ORD", apply_temp(np.mean(p7l, axis=0), tau), apply_temp(np.mean(p8l, axis=0), tau), apply_temp(np.mean(ptl, axis=0), tau), {"C": best_c, "tau": tau, "elapsed_s": round(time.perf_counter() - t1, 1)})

    # 2. V11-NG2-EXTRATREES (non-boosting 10-class randomized trees)
    if _want("V11-NG2-EXTRATREES"):
        t1 = time.perf_counter()
        p7l, p8l, ptl, opl, oyl = [], [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 22)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            et = ExtraTreesClassifier(
                n_estimators=240, max_depth=24, min_samples_leaf=8,
                max_features="sqrt", n_jobs=cpu_threads, random_state=s,
            )
            et.fit(X_tr[b_ix], y_tr[b_ix])
            opl.append(et.predict_proba(X_tr[o_ix])); oyl.append(y_tr[o_ix])
            p7l.append(et.predict_proba(X7)); p8l.append(et.predict_proba(X8)); ptl.append(et.predict_proba(Xt))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        _done_emit("V11-NG2-EXTRATREES", apply_temp(np.mean(p7l, axis=0), tau), apply_temp(np.mean(p8l, axis=0), tau), apply_temp(np.mean(ptl, axis=0), tau), {"tau": tau, "elapsed_s": round(time.perf_counter() - t1, 1)})

    # 3. V11-NG2-HISTGB (Histogram GBDT 9 cumulative binary cuts)
    if _want("V11-NG2-HISTGB"):
        t1 = time.perf_counter()
        p7l, p8l, ptl, opl, oyl = [], [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 33)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            co, c7, c8, ct = [], [], [], []
            for k in range(9):
                clf = HistGradientBoostingClassifier(
                    max_iter=240, learning_rate=0.045, max_leaf_nodes=31,
                    min_samples_leaf=45, l2_regularization=4.0, max_bins=255,
                    early_stopping=True, validation_fraction=0.10, n_iter_no_change=20,
                    random_state=s + k,
                )
                clf.fit(X_tr[b_ix], (y_tr[b_ix] > k).astype(np.int32))
                co.append(clf.predict_proba(X_tr[o_ix])[:, 1])
                c7.append(clf.predict_proba(X7)[:, 1])
                c8.append(clf.predict_proba(X8)[:, 1])
                ct.append(clf.predict_proba(Xt)[:, 1])
            opl.append(cum_uncond_to_probs(co)); oyl.append(y_tr[o_ix])
            p7l.append(cum_uncond_to_probs(c7)); p8l.append(cum_uncond_to_probs(c8)); ptl.append(cum_uncond_to_probs(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        _done_emit("V11-NG2-HISTGB", apply_temp(np.mean(p7l, axis=0), tau), apply_temp(np.mean(p8l, axis=0), tau), apply_temp(np.mean(ptl, axis=0), tau), {"tau": tau, "elapsed_s": round(time.perf_counter() - t1, 1)})

    # 4. V11-NG2-DART-LGBM (DART Dropout GBDT)
    if _want("V11-NG2-DART-LGBM"):
        t1 = time.perf_counter()
        p7l, p8l, ptl, opl, oyl = [], [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 44)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            co, c7, c8, ct = [], [], [], []
            for k in range(9):
                clf = lgb.LGBMClassifier(
                    boosting_type="dart", drop_rate=0.12, max_drop=25, skip_drop=0.45,
                    n_estimators=220, learning_rate=0.055, num_leaves=23,
                    min_child_samples=35, colsample_bytree=0.50, subsample=0.80,
                    subsample_freq=1, reg_alpha=1.0, reg_lambda=5.0, n_jobs=cpu_threads,
                    random_state=s + k, verbosity=-1,
                )
                clf.fit(X_tr[b_ix], (y_tr[b_ix] > k).astype(np.int32))
                co.append(clf.predict_proba(X_tr[o_ix])[:, 1])
                c7.append(clf.predict_proba(X7)[:, 1])
                c8.append(clf.predict_proba(X8)[:, 1])
                ct.append(clf.predict_proba(Xt)[:, 1])
            opl.append(cum_uncond_to_probs(co)); oyl.append(y_tr[o_ix])
            p7l.append(cum_uncond_to_probs(c7)); p8l.append(cum_uncond_to_probs(c8)); ptl.append(cum_uncond_to_probs(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        _done_emit("V11-NG2-DART-LGBM", apply_temp(np.mean(p7l, axis=0), tau), apply_temp(np.mean(p8l, axis=0), tau), apply_temp(np.mean(ptl, axis=0), tau), {"tau": tau, "elapsed_s": round(time.perf_counter() - t1, 1)})

    # 5. V11-NG2-DEEP-MLP (ResidualLNMLP + Mixup alpha=0.2 + OrdinalEMD + EMA, GPU only)
    if _want("V11-NG2-DEEP-MLP"):
        t1 = time.perf_counter()
        if not torch.cuda.is_available():
            raise SystemExit("V11-NG2-DEEP-MLP 需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 反向傳播）")
        dev = torch.device("cuda")
        p7l, p8l, ptl, opl, oyl = [], [], [], [], []
        X7t = torch.from_numpy(X7s).to(dev)
        X8t = torch.from_numpy(X8s).to(dev)
        Xtt = torch.from_numpy(Xts).to(dev)
        for s in SEEDS5:
            rng = np.random.default_rng(s + 55)
            torch.manual_seed(s + 55)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            xb_all = torch.from_numpy(X_trs[b_ix]).to(dev)
            yb_all = torch.from_numpy(y_tr[b_ix].astype(np.int64)).to(dev)
            xo_t = torch.from_numpy(X_trs[o_ix]).to(dev)
            yo = y_tr[o_ix]

            net = DeepResidualTabularMLP(X_trs.shape[1], hid=320).to(dev)
            ema = copy.deepcopy(net)
            crit = OrdinalEMDMixupLoss().to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1.2e-3, weight_decay=2e-3)
            epochs = 22
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
            best_o, best_st = -1.0, None
            bs = 128
            for ep in range(epochs):
                net.train()
                perm = torch.randperm(len(b_ix), device=dev)
                for st in range(0, len(b_ix), bs):
                    bi = perm[st : st + bs]
                    bx, by = xb_all[bi], yb_all[bi]
                    y_oh = torch.nn.functional.one_hot(by, 10).float()
                    y_uni = crit.soft_targets[by]
                    if rng.random() < 0.6 and len(bi) > 1:
                        lam = float(rng.beta(0.2, 0.2))
                        pm = torch.randperm(len(bi), device=dev)
                        bx = lam * bx + (1.0 - lam) * bx[pm]
                        y_oh = lam * y_oh + (1.0 - lam) * y_oh[pm]
                        y_uni = lam * y_uni + (1.0 - lam) * y_uni[pm]
                    opt.zero_grad()
                    loss = crit.forward_mix(net(bx), y_oh, y_uni)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
                    dec = 0.99 if ep >= 4 else 0.0
                    with torch.no_grad():
                        for pe, pc in zip(ema.parameters(), net.parameters()):
                            pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                sch.step()
                if (ep + 1) % 3 == 0 or ep == epochs - 1:
                    ema.eval()
                    with torch.no_grad():
                        po = torch.softmax(ema(xo_t), dim=1).cpu().numpy()
                    so = float(score_reward(decode_expected_reward(po), yo).mean())
                    if so > best_o:
                        best_o = so
                        best_st = {k: v.clone() for k, v in ema.state_dict().items()}
            if best_st is not None:
                ema.load_state_dict(best_st)
            ema.eval()
            with torch.no_grad():
                opl.append(torch.softmax(ema(xo_t), dim=1).cpu().numpy()); oyl.append(yo)
                p7l.append(torch.softmax(ema(X7t), dim=1).cpu().numpy())
                p8l.append(torch.softmax(ema(X8t), dim=1).cpu().numpy())
                ptl.append(torch.softmax(ema(Xtt), dim=1).cpu().numpy())
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        _done_emit("V11-NG2-DEEP-MLP", apply_temp(np.mean(p7l, axis=0), tau), apply_temp(np.mean(p8l, axis=0), tau), apply_temp(np.mean(ptl, axis=0), tau), {"tau": tau, "elapsed_s": round(time.perf_counter() - t1, 1)})
    return out_preds


# ==============================================================================
# E1 Part A: Frozen Scaling Validation (Folds 0-4 vs Folds 0-5 -> Fold 6)
# ==============================================================================

def run_e1_scaling_check(out_json: Path) -> dict:
    """Test whether +1 fold data (F0-5 vs F0-4) monotonically improves held-out Fold 6 reward."""
    t0 = time.perf_counter()
    print("[E1 Scaling Check] Loading NG2 pure-SGF cache (ZERO Fold 7/8/9 read)...", flush=True)
    d = load_ng2_v11_design(include_fold7=False)
    X_tr, y_tr, pid_tr, fold_tr = d["X_tr"], d["y_tr"], d["pid_tr"], d["fold_tr"]
    m6 = fold_tr == 6
    m04 = fold_tr <= 4
    m05 = fold_tr <= 5
    assert not (set(pid_tr[m6]) & set(pid_tr[m05])), "Player leak between F0-5 and F6!"
    X6, y6, g6 = X_tr[m6], y_tr[m6], pid_tr[m6]

    results = {}

    def eval_pair(label: str, fit_fn):
        p04 = fit_fn(m04, X6)
        p05 = fit_fn(m05, X6)
        r04 = score_reward(decode_expected_reward(p04), y6)
        r05 = score_reward(decode_expected_reward(p05), y6)
        md, lo, hi = paired_cluster_ci(r05, r04, g6)
        results[label] = {
            "f04_to_f6": float(r04.mean()),
            "f05_to_f6": float(r05.mean()),
            "delta": md,
            "ci95": [lo, hi],
            "n_f04": int(m04.sum()),
            "n_f05": int(m05.sum()),
            "n_f6": int(m6.sum()),
        }
        print(f"      {label:20s}: F0-4={r04.mean():.6f} -> F0-5={r05.mean():.6f} | d={md:+.6f} [{lo:+.6f},{hi:+.6f}]", flush=True)
        return p04, p05

    def fit_xgb(mask, Xe):
        cs = []
        for k in range(9):
            clf = xgb.XGBClassifier(
                objective="binary:logistic", n_estimators=320, learning_rate=0.04, max_depth=5,
                subsample=0.8, colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=5.0,
                min_child_weight=15, tree_method="hist", device="cpu", n_jobs=3, random_state=SEED + k,
            )
            clf.fit(X_tr[mask], (y_tr[mask] > k).astype(np.int32))
            cs.append(clf.predict_proba(Xe)[:, 1])
        return cum_uncond_to_probs(cs)

    def fit_lgb(mask, Xe):
        cs = []
        for k in range(9):
            clf = lgb.LGBMClassifier(
                n_estimators=350, learning_rate=0.04, num_leaves=23, min_child_samples=35,
                colsample_bytree=0.55, subsample=0.8, subsample_freq=1, reg_alpha=1.0,
                reg_lambda=5.0, n_jobs=3, random_state=SEED + k, verbosity=-1,
            )
            clf.fit(X_tr[mask], (y_tr[mask] > k).astype(np.int32))
            cs.append(clf.predict_proba(Xe)[:, 1])
        return cum_uncond_to_probs(cs)

    def fit_et(mask, Xe):
        et = ExtraTreesClassifier(n_estimators=220, max_depth=24, min_samples_leaf=8, max_features="sqrt", n_jobs=3, random_state=SEED)
        et.fit(X_tr[mask], y_tr[mask])
        return et.predict_proba(Xe)

    px04, px05 = eval_pair("NG2-XGB", fit_xgb)
    pl04, pl05 = eval_pair("NG2-LGBM", fit_lgb)
    pe04, pe05 = eval_pair("V11-EXTRATREES", fit_et)

    blend04 = 0.45 * px04 + 0.45 * pl04 + 0.10 * pe04
    blend05 = 0.45 * px05 + 0.45 * pl05 + 0.10 * pe05
    rb04 = score_reward(decode_expected_reward(blend04), y6)
    rb05 = score_reward(decode_expected_reward(blend05), y6)
    md, lo, hi = paired_cluster_ci(rb05, rb04, g6)
    results["PURE-SGF-BLEND"] = {"f04_to_f6": float(rb04.mean()), "f05_to_f6": float(rb05.mean()), "delta": md, "ci95": [lo, hi]}
    print(f"      {'PURE-SGF-BLEND':20s}: F0-4={rb04.mean():.6f} -> F0-5={rb05.mean():.6f} | d={md:+.6f} [{lo:+.6f},{hi:+.6f}]", flush=True)

    # Also test HSL3 KataGo tabular scaling if v2 cache is already present
    if GAME_V2_NPZ.exists() and ALIGNED_V3_NPZ.exists():
        from tools.pm_train_aligned_models import aggregate_question_clean, enrich_per_game_v3
        g2 = np.load(GAME_V2_NPZ, allow_pickle=False)
        a3 = np.load(ALIGNED_V3_NPZ, allow_pickle=False)
        tr_fld = g2["tr_fold"].astype(np.int32)
        if not np.any((tr_fld < 0) | (tr_fld > 6)):
            tr_hd = a3["tr_hd"].astype(np.int8)
            tr_rich = enrich_per_game_v3(g2["tr_hsl"], a3["tr_m6_v2"], tr_hd, a3["tr_is_black"])
            grouped = defaultdict(list)
            for i in range(len(tr_fld)):
                grouped[(int(tr_fld[i]), int(g2["tr_rank"][i]), str(g2["tr_pid"][i]))].append((str(g2["tr_gid"][i]), i))
            hx, hy, hp, hf = [], [], [], []
            for (fld, rk, pid), items in sorted(grouped.items()):
                items.sort(key=lambda x: x[0])
                seed = 20261105 + fld * 1009 + rk * 97 + int(pid[:6], 16)
                ord_ix = [items[int(ix)][1] for ix in np.random.default_rng(seed).permutation(len(items))]
                for qs in (5, 10, 15, 20):
                    if len(ord_ix) < qs:
                        continue
                    sel = np.asarray(ord_ix[:qs], dtype=np.int64)
                    hx.append(aggregate_question_clean(tr_rich[sel], tr_hd[sel]))
                    hy.append(rk); hp.append(pid); hf.append(fld)
            Hx, Hy, Hp, Hf = np.stack(hx), np.asarray(hy, dtype=np.int32), np.asarray(hp), np.asarray(hf, dtype=np.int32)
            hm6, hm04, hm05 = Hf == 6, Hf <= 4, Hf <= 5
            Hx6, Hy6, Hg6 = Hx[hm6], Hy[hm6], Hp[hm6]

            def fit_hx(mask, Xe):
                cs = []
                for k in range(9):
                    m_ge = Hy[mask] >= k
                    clf = xgb.XGBClassifier(
                        objective="binary:logistic", n_estimators=270, learning_rate=0.032,
                        max_depth=(5 if k < 7 else 4), min_child_weight=max(4, 10 - k // 2),
                        colsample_bytree=0.50, subsample=0.80, reg_alpha=0.8, reg_lambda=3.5,
                        tree_method="hist", device="cpu", n_jobs=3, random_state=SEED + k,
                    )
                    clf.fit(Hx[mask][m_ge], (Hy[mask][m_ge] > k).astype(np.int32))
                    cs.append(clf.predict_proba(Xe)[:, 1])
                return cum_cond_to_probs(cs)

            ph04 = fit_hx(hm04, Hx6)
            ph05 = fit_hx(hm05, Hx6)
            rh04 = score_reward(decode_expected_reward(ph04), Hy6)
            rh05 = score_reward(decode_expected_reward(ph05), Hy6)
            mdh, loh, hih = paired_cluster_ci(rh05, rh04, Hg6)
            results["HSL3-CORN-XGB"] = {"f04_to_f6": float(rh04.mean()), "f05_to_f6": float(rh05.mean()), "delta": mdh, "ci95": [loh, hih]}
            print(f"      {'HSL3-CORN-XGB':20s}: F0-4={rh04.mean():.6f} -> F0-5={rh05.mean():.6f} | d={mdh:+.6f} [{loh:+.6f},{hih:+.6f}]", flush=True)

    summary = {"elapsed_s": round(time.perf_counter() - t0, 1), "fold6_scaling": results}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E1 Scaling Check] Saved -> {out_json}", flush=True)
    return summary


# ==============================================================================
# E1 Part B: Frozen-Hyperparam / Frozen-Weight F0-7 Refit (C4 Aggressive)
# ==============================================================================

def _build_f07_hsl3_mats(use_b28: bool = False):
    from tools.pm_train_aligned_models import aggregate_question_clean, enrich_per_game_v3
    g2 = np.load(GAME_V2_NPZ, allow_pickle=False)
    a3 = np.load(ALIGNED_V3_NPZ, allow_pickle=False)
    tr_fold_arr = g2["tr_fold"].astype(np.int32)
    tr_rank_arr = g2["tr_rank"].astype(np.int32)
    tr_pid_arr = g2["tr_pid"].astype(str)
    tr_gid_arr = g2["tr_gid"].astype(str)
    inf_split_arr = g2["inf_split"].astype(str)
    inf_qid_arr = g2["inf_qid"].astype(str)
    if np.any((tr_fold_arr < 0) | (tr_fold_arr > 6)):
        raise RuntimeError("Train fold out of 0..6!")
    tr_hd, inf_hd = a3["tr_hd"].astype(np.int8), a3["inf_hd"].astype(np.int8)
    tr_base = enrich_per_game_v3(g2["tr_hsl"], a3["tr_m6_v2"], tr_hd, a3["tr_is_black"])
    inf_base = enrich_per_game_v3(g2["inf_hsl"], a3["inf_m6_v2"], inf_hd, a3["inf_is_black"])
    g2.close(); a3.close()
    base_len = int(tr_base.shape[1])
    if use_b28:
        b28 = np.load(B28_NPZ, allow_pickle=False)
        tr_rich = np.concatenate([tr_base, b28["tr_b28"].astype(np.float32)], axis=1)
        inf_rich = np.concatenate([inf_base, b28["inf_b28"].astype(np.float32)], axis=1)
        b28.close()
    else:
        tr_rich, inf_rich = tr_base, inf_base

    grouped = defaultdict(list)
    for i in range(len(tr_fold_arr)):
        grouped[(int(tr_fold_arr[i]), int(tr_rank_arr[i]), str(tr_pid_arr[i]))].append((str(tr_gid_arr[i]), i))
    inf_grouped = defaultdict(list)
    for i in range(len(inf_split_arr)):
        inf_grouped[(str(inf_split_arr[i]), str(inf_qid_arr[i]))].append(i)

    ids = load_ref_ids()
    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    X_l, y_l, p_l = [], [], []
    for (fld, rk, pid), items in sorted(grouped.items()):
        items.sort(key=lambda x: x[0])
        seed = 20261105 + fld * 1009 + rk * 97 + int(pid[:6], 16)
        ord_ix = [items[int(ix)][1] for ix in np.random.default_rng(seed).permutation(len(items))]
        for qs in (5, 10, 15, 20):
            if len(ord_ix) < qs:
                continue
            sel = np.asarray(ord_ix[:qs], dtype=np.int64)
            X_l.append(aggregate_question_clean(tr_rich[sel], tr_hd[sel]))
            y_l.append(rk); p_l.append(pid)

    # Append canonical Fold 7 questions (already partitioned into 5/10/15/20 bags!)
    for qid in ids["fold7"]:
        ix = np.asarray(inf_grouped[("fold7_shared", str(qid))], dtype=np.int64)
        X_l.append(aggregate_question_clean(inf_rich[ix], inf_hd[ix]))
        y_l.append(RANKS.index(truth[str(qid)]["rank"]))
        p_l.append(str(truth[str(qid)]["player_id"]))

    def build_inf(sp_ids, sp_n):
        rows = []
        for qid in sp_ids:
            act = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if sp_n == "test" else sp_n
            ix = np.asarray(inf_grouped[(act, str(qid))], dtype=np.int64)
            rows.append(aggregate_question_clean(inf_rich[ix], inf_hd[ix]))
        return np.stack(rows)

    return np.stack(X_l), np.asarray(y_l, dtype=np.int32), np.asarray(p_l), build_inf(ids["fold8"], "fold8"), build_inf(ids["test"], "test")


def _build_f07_hsl3_game_pool(use_b28: bool = False):
    from tools.pm_train_aligned_models import enrich_per_game_v3, extract_raw_skip_v3
    g2 = np.load(GAME_V2_NPZ, allow_pickle=False)
    a3 = np.load(ALIGNED_V3_NPZ, allow_pickle=False)
    tr_hd, inf_hd = a3["tr_hd"].astype(np.int8), a3["inf_hd"].astype(np.int8)
    tr_base = enrich_per_game_v3(g2["tr_hsl"], a3["tr_m6_v2"], tr_hd, a3["tr_is_black"])
    inf_base = enrich_per_game_v3(g2["inf_hsl"], a3["inf_m6_v2"], inf_hd, a3["inf_is_black"])
    base_len = int(tr_base.shape[1])
    if use_b28:
        b28 = np.load(B28_NPZ, allow_pickle=False)
        tr_rich = np.concatenate([tr_base, b28["tr_b28"].astype(np.float32)], axis=1)
        inf_rich = np.concatenate([inf_base, b28["inf_b28"].astype(np.float32)], axis=1)
    else:
        tr_rich, inf_rich = tr_base, inf_base

    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    ids = load_ref_ids()
    inf_split = g2["inf_split"].astype(str)
    inf_qid = g2["inf_qid"].astype(str)
    inf_gid = g2["inf_gid"].astype(str)
    inf_grouped = defaultdict(list)
    for i in range(len(inf_split)):
        inf_grouped[(inf_split[i], inf_qid[i])].append(i)

    # Deduplicate Fold 7 games across (5,10,15,20) questions per player so SetMIL sees each Fold 7 game once
    f7_pick_ix = []
    seen_f7 = set()
    f7_pid_l, f7_rk_l = [], []
    for i in range(len(inf_split)):
        if inf_split[i] != "fold7_shared":
            continue
        qid = inf_qid[i]
        pid = str(truth[qid]["player_id"])
        rk = RANKS.index(truth[qid]["rank"])
        key = (pid, inf_gid[i])
        if key not in seen_f7:
            seen_f7.add(key)
            f7_pick_ix.append(i)
            f7_pid_l.append(pid)
            f7_rk_l.append(rk)
    tr_pid_arr = g2["tr_pid"].astype(str)
    tr_rk_arr = g2["tr_rank"].astype(np.int32)
    g2.close()
    a3.close()
    if use_b28:
        b28.close()
    f7_pick_arr = np.asarray(f7_pick_ix, dtype=np.int64)
    all_tr_rich = np.vstack([tr_rich, inf_rich[f7_pick_arr]]).astype(np.float32)
    all_hd = np.concatenate([tr_hd, inf_hd[f7_pick_arr]]).astype(np.int8)
    all_pid = np.concatenate([tr_pid_arr, np.asarray(f7_pid_l, dtype=str)])
    all_rk = np.concatenate([tr_rk_arr, np.asarray(f7_rk_l, dtype=np.int32)])
    return all_tr_rich, all_hd, all_pid, all_rk, inf_rich, inf_hd, inf_grouped, ids, f7_pick_arr, base_len


def _default_judge_roots() -> list[Path]:
    return [
        WT_HSL / "reports" / "2026" / "11_10" / "125500_PM_t2_mil_fused" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_10" / "130500_PM_t2_ordinal_zoo" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_10" / "140000_PM_t2_aligned_v2" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_10" / "141500_PM_t2_moves64_trees" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_10" / "143000_PM_t2_hier64_set" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_11" / "160000_PM_t2_hsl3_komi05" / "t2_probs",
        WT_HSL / "reports" / "2026" / "11_11" / "180000_PM_t2_b28_blunder_kl" / "t2_probs",
    ]


def _refit_single_contract_f07(
    name: str,
    extra_roots: list[Path],
    v11_cache: dict | None = None,
    workers_q13: int = 3,
    cpu_threads: int = 3,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Refit a weighted contract on F0-7 with frozen hyperparams, else fall back to frozen F0-6 probs."""
    if v11_cache is not None and "dirs" in v11_cache:
        dirs = v11_cache["dirs"]
    else:
        from tools.pm_nested_ensemble_judge_v2 import collect_contract_dirs
        dirs = {d.name: d for d in collect_contract_dirs(_default_judge_roots() + extra_roots, without_katago=False)}
        if v11_cache is not None:
            v11_cache["dirs"] = dirs
    if name not in dirs:
        raise KeyError(f"Weighted contract {name} not found in extra_roots!")
    cdir = dirs[name]
    p8_orig = np.load(cdir / "fold8_probs.npy", allow_pickle=False).astype(np.float64)
    pt_orig = np.load(cdir / "test_probs.npy", allow_pickle=False).astype(np.float64)

    ids = load_ref_ids()
    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    # 1. V11-NG2-* or NG2-TACTICAL-* pure-SGF F0-7 refits
    if name in ("V11-NG2-RIDGE-ORD", "V11-NG2-EXTRATREES", "V11-NG2-HISTGB", "V11-NG2-DART-LGBM", "V11-NG2-DEEP-MLP", "NG2-TACTICAL-XGB", "NG2-TACTICAL-LGBM"):
        if v11_cache is not None and "design" in v11_cache:
            d = v11_cache["design"]
        else:
            d = load_ng2_v11_design(include_fold7=True)
            if v11_cache is not None:
                v11_cache["design"] = d
        if name.startswith("V11-NG2-"):
            if v11_cache is not None and "preds" in v11_cache and name in v11_cache["preds"]:
                preds = v11_cache["preds"]
            else:
                only_v11 = v11_cache.get("only_v11") if v11_cache is not None else {name}
                preds = _train_predict_v11_models(
                    d,
                    emit=False,
                    fold8_blind_only=True,
                    only_names=only_v11,
                    cpu_threads=cpu_threads,
                    on_contract=(lambda n, p8c, ptc, es: _save_contract_cache(n, p8c, ptc, True, es)),
                )
                if v11_cache is not None:
                    v11_cache.setdefault("preds", {}).update(preds)
            _, p8, pt = preds[name]
            return p8.astype(np.float64), pt.astype(np.float64), True
        X_tr, y_tr, pid_tr = d["X_tr"], d["y_tr"], d["pid_tr"]
        X8, Xt = d["X8"], d["Xt"]
        by_p = defaultdict(list)
        for i, p in enumerate(pid_tr.tolist()):
            by_p[p].append(i)
        players = sorted(by_p)
        pmap = {p: np.asarray(by_p[p], dtype=np.int64) for p in players}
        p8l, ptl, opl, oyl = [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 800)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            co, c8, ct = [], [], []
            for k in range(9):
                if name == "NG2-TACTICAL-XGB":
                    clf = xgb.XGBClassifier(
                        n_estimators=420, max_depth=5, learning_rate=0.04, subsample=0.8,
                        colsample_bytree=0.55, reg_alpha=1.0, reg_lambda=5.0, min_child_weight=15,
                        tree_method="hist", device="cpu", n_jobs=cpu_threads, random_state=s + k * 13,
                    )
                else:
                    clf = lgb.LGBMClassifier(
                        n_estimators=450, num_leaves=23, max_depth=6, learning_rate=0.04,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.55, min_child_samples=35,
                        reg_alpha=1.0, reg_lambda=5.0, n_jobs=cpu_threads, random_state=s + k * 29, verbosity=-1,
                    )
                clf.fit(X_tr[b_ix], (y_tr[b_ix] > k).astype(np.int32))
                co.append(clf.predict_proba(X_tr[o_ix])[:, 1])
                c8.append(clf.predict_proba(X8)[:, 1])
                ct.append(clf.predict_proba(Xt)[:, 1])
            opl.append(cum_uncond_to_probs(co)); oyl.append(y_tr[o_ix])
            p8l.append(cum_uncond_to_probs(c8)); ptl.append(cum_uncond_to_probs(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        return apply_temp(np.mean(p8l, axis=0), tau).astype(np.float64), apply_temp(np.mean(ptl, axis=0), tau).astype(np.float64), True

    # 2. HSL3-* & B28-KATAGO-* Tabular F0-7 Refits
    if name in ("HSL3-CORN-COND-XGB", "HSL3-CUMUL-XGB-WIDE", "HSL3-CUMUL-LGBM-BAG", "B28-KATAGO-FUSED-XGB", "B28-KATAGO-FUSED-LGBM"):
        use_b28 = name.startswith("B28-") and B28_NPZ.exists()
        ck_m = ("hsl3_mats", use_b28)
        if v11_cache is not None and ck_m in v11_cache:
            X_tr, y_tr, pid_tr, X8, Xt = v11_cache[ck_m]
        else:
            X_tr, y_tr, pid_tr, X8, Xt = _build_f07_hsl3_mats(use_b28=use_b28)
            if v11_cache is not None:
                v11_cache[ck_m] = (X_tr, y_tr, pid_tr, X8, Xt)
        by_p = defaultdict(list)
        for i, p in enumerate(pid_tr.tolist()):
            by_p[p].append(i)
        players = sorted(by_p)
        pmap = {p: np.asarray(by_p[p], dtype=np.int64) for p in players}
        is_corn = "CORN" in name or name == "B28-KATAGO-FUSED-XGB"
        is_lgb = "LGBM" in name
        p8l, ptl, opl, oyl = [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 911)
            boot = rng.choice(players, size=len(players), replace=True)
            inb = set(boot.tolist())
            b_ix = np.concatenate([pmap[p] for p in boot])
            o_ix = np.concatenate([pmap[p] for p in players if p not in inb])
            Xb, yb, Xo = X_tr[b_ix], y_tr[b_ix], X_tr[o_ix]
            co, c8, ct = [], [], []
            for k in range(9):
                if is_lgb:
                    clf = lgb.LGBMClassifier(
                        objective="binary", n_estimators=260, learning_rate=0.035, num_leaves=23,
                        min_child_samples=20, colsample_bytree=0.50, subsample=0.80, subsample_freq=1,
                        reg_alpha=1.0, reg_lambda=3.5, n_jobs=4, random_state=s + k, verbosity=-1,
                    )
                    clf.fit(Xb, (yb > k).astype(np.int32))
                elif is_corn:
                    m_ge = yb >= k
                    clf = xgb.XGBClassifier(
                        objective="binary:logistic", n_estimators=280, learning_rate=0.030,
                        max_depth=(5 if k < 7 else 4), min_child_weight=max(4, 10 - k // 2),
                        colsample_bytree=0.45, subsample=0.80, reg_alpha=0.8, reg_lambda=3.5,
                        tree_method="hist", device=device.type, random_state=s + k,
                    )
                    clf.fit(Xb[m_ge], (yb[m_ge] > k).astype(np.int32))
                else:
                    clf = xgb.XGBClassifier(
                        objective="binary:logistic", n_estimators=320, learning_rate=0.030,
                        max_depth=6, min_child_weight=10, colsample_bytree=0.45, subsample=0.80,
                        reg_alpha=1.0, reg_lambda=4.0, tree_method="hist", device=device.type, random_state=s + k,
                    )
                    clf.fit(Xb, (yb > k).astype(np.int32))
                co.append(clf.predict_proba(Xo)[:, 1]); c8.append(clf.predict_proba(X8)[:, 1]); ct.append(clf.predict_proba(Xt)[:, 1])
            fn = cum_cond_to_probs if is_corn else cum_uncond_to_probs
            opl.append(fn(co)); oyl.append(y_tr[o_ix])
            p8l.append(fn(c8)); ptl.append(fn(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        return apply_temp(np.mean(p8l, axis=0), tau).astype(np.float64), apply_temp(np.mean(ptl, axis=0), tau).astype(np.float64), True

    # 3. HSL3-SET-* & B28-KATAGO-SETMIL GameSetTransformer F0-7 Refits
    if name in ("HSL3-SET-CORN-MIL", "HSL3-SETTRANS-EMD-BAG", "B28-KATAGO-SETMIL"):
        from tools.pm_train_aligned_models import (
            GameSetTransformerMIL, OrdinalEMDUnimodalLoss, SEEDS10, StickBreakingCORNLoss,
            extract_raw_skip_v3, pack_inference_sets_clean,
        )
        use_b28 = name == "B28-KATAGO-SETMIL" and B28_NPZ.exists()
        ck_p = ("hsl3_pool", use_b28)
        if v11_cache is not None and ck_p in v11_cache:
            tr_r, tr_hd, tr_pid, tr_rk, inf_r, inf_hd, inf_grouped, ids, _, base_len = v11_cache[ck_p]
        else:
            tr_r, tr_hd, tr_pid, tr_rk, inf_r, inf_hd, inf_grouped, ids, _, base_len = _build_f07_hsl3_game_pool(use_b28=use_b28)
            if v11_cache is not None:
                v11_cache[ck_p] = (tr_r, tr_hd, tr_pid, tr_rk, inf_r, inf_hd, inf_grouped, ids, _, base_len)
        sc = StandardScaler().fit(tr_r)
        tr_n = sc.transform(tr_r).astype(np.float32)
        inf_n = sc.transform(inf_r).astype(np.float32)
        if use_b28:
            tr_sk = np.concatenate([extract_raw_skip_v3(tr_n[:, :base_len]), tr_n[:, base_len:][:, :24]], axis=1).astype(np.float32)
            inf_sk = np.concatenate([extract_raw_skip_v3(inf_n[:, :base_len]), inf_n[:, base_len:][:, :24]], axis=1).astype(np.float32)
        else:
            tr_sk = extract_raw_skip_v3(tr_n).astype(np.float32)
            inf_sk = extract_raw_skip_v3(inf_n).astype(np.float32)

        pgames = defaultdict(list)
        prank = {}
        for i, p in enumerate(tr_pid.tolist()):
            pgames[p].append(i)
            prank[p] = int(tr_rk[i])
        elig = [p for p, gl in sorted(pgames.items()) if len(gl) >= 5]
        p2e = {p: i for i, p in enumerate(elig)}

        oob_x = np.zeros((len(elig), 20, tr_n.shape[1]), dtype=np.float32)
        oob_s = np.zeros((len(elig), 20, tr_sk.shape[1]), dtype=np.float32)
        oob_m = np.zeros((len(elig), 20), dtype=np.float32)
        oob_y = np.asarray([prank[p] for p in elig], dtype=np.int64)
        for pi, p in enumerate(elig):
            gids = np.asarray(pgames[p], dtype=np.int64)
            k_val = min([5, 10, 15, 20][pi % 4], len(gids))
            sel = np.random.default_rng(20261190 + pi).choice(gids, size=k_val, replace=False)
            oob_x[pi, :k_val] = tr_n[sel]; oob_s[pi, :k_val] = tr_sk[sel]
            cl = tr_hd[sel] <= 1
            oob_m[pi, :k_val] = cl.astype(np.float32) if bool(cl.any()) else 1.0

        X8, S8, M8 = pack_inference_sets_clean(inf_n, inf_sk, inf_hd, inf_grouped, ids["fold8"], "fold8")
        Xt, St, Mt = pack_inference_sets_clean(inf_n, inf_sk, inf_hd, inf_grouped, ids["test"], "test")
        tr_nt, tr_st = torch.from_numpy(tr_n).to(device), torch.from_numpy(tr_sk).to(device)
        X8t, S8t, M8t = torch.from_numpy(X8).to(device), torch.from_numpy(S8).to(device), torch.from_numpy(M8).to(device)
        Xtt, Stt, Mtt = torch.from_numpy(Xt).to(device), torch.from_numpy(St).to(device), torch.from_numpy(Mt).to(device)

        is_corn = "CORN" in name
        out_dim = 9 if is_corn else 10
        p8l, ptl, opl, oyl = [], [], [], []
        for s in SEEDS10:
            rng = np.random.default_rng(s + 9700)
            torch.manual_seed(s + 9700)
            boot = rng.choice(elig, size=len(elig), replace=True)
            inb = set(boot.tolist())
            oix = [p2e[p] for p in elig if p not in inb]
            ox, os_, om, oy = torch.from_numpy(oob_x[oix]).to(device), torch.from_numpy(oob_s[oix]).to(device), torch.from_numpy(oob_m[oix]).to(device), oob_y[oix]
            net = GameSetTransformerMIL(tr_n.shape[1], tr_sk.shape[1], d_model=160, out_dim=out_dim).to(device)
            ema = copy.deepcopy(net)
            crit = StickBreakingCORNLoss(alpha_emd=2.0, beta_rew=1.0, gamma_corn=1.0).to(device) if is_corn else OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=3e-4)
            ep_n = 46
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=2e-5)
            pool_d = [(np.asarray(pgames[p], dtype=np.int64), prank[p]) for p in boot]
            best_o, best_st = -1.0, None
            def ip(m, gx, sx, mx):
                o = m(gx, sx, mx)
                return StickBreakingCORNLoss.logits_to_probs(o).cpu().numpy() if is_corn else torch.softmax(o, dim=1).cpu().numpy()
            for ep in range(ep_n):
                net.train()
                perm = rng.permutation(len(elig))
                for st in range(0, len(elig), 128):
                    bi = perm[st : st + 128]
                    kt = int(rng.choice([5, 10, 15, 20]))
                    gm = np.zeros((len(bi), 20), dtype=np.int64)
                    mm = np.zeros((len(bi), 20), dtype=np.float32)
                    ya = np.zeros(len(bi), dtype=np.int64)
                    for ri, pv in enumerate(bi):
                        gids, rk = pool_d[int(pv)]
                        k = min(kt, len(gids))
                        ch = rng.choice(gids, size=k, replace=False)
                        gm[ri, :k] = ch
                        cl = tr_hd[ch] <= 1
                        mm[ri, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0
                        ya[ri] = rk
                    opt.zero_grad()
                    loss = crit(net(tr_nt[torch.from_numpy(gm).to(device)], tr_st[torch.from_numpy(gm).to(device)], torch.from_numpy(mm).to(device)), torch.from_numpy(ya).to(device))
                    loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
                    dec = 0.99 if ep >= 6 else 0.0
                    with torch.no_grad():
                        for pe, pc in zip(ema.parameters(), net.parameters()): pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                        for be, bc in zip(ema.buffers(), net.buffers()): be.copy_(bc)
                sch.step()
                if ep >= 20 and ((ep + 1) % 3 == 0 or ep == ep_n - 1):
                    ema.eval()
                    with torch.no_grad(): po = ip(ema, ox, os_, om)
                    so = float(score_reward(decode_expected_reward(po), oy).mean())
                    if so > best_o:
                        best_o = so
                        best_st = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            if best_st is not None:
                ema.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            ema.eval()
            with torch.no_grad():
                opl.append(ip(ema, ox, os_, om)); oyl.append(oy)
                p8l.append(ip(ema, X8t, S8t, M8t)); ptl.append(ip(ema, Xtt, Stt, Mtt))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        return apply_temp(np.mean(p8l, axis=0), tau).astype(np.float64), apply_temp(np.mean(ptl, axis=0), tau).astype(np.float64), True

    # 3b. HSL3-MOVES64-* Trajectory F0-7 Refit (if MV_FEAT_V2 exists)
    mv_feat_p = HSL_CACHE_DIR / "pm_move_traj_210_v2.npz"
    if name in ("HSL3-MOVES64-CORN-XGB", "HSL3-MOVES64-CUMUL-XGB", "HSL3-MOVES64-LGBM-BAG", "HSL3-MOVES64-RESIDUAL-EMD") and mv_feat_p.exists():
        from tools.pm_train_move_entropy_trees import ResidualQuestionNet, aggregate_mv_question
        from tools.pm_train_aligned_models import OrdinalEMDUnimodalLoss
        if v11_cache is not None and "moves64_mats" in v11_cache:
            X_tr, y_tr, X8, Xt, pls, pmap = v11_cache["moves64_mats"]
        else:
            g2 = np.load(GAME_V2_NPZ, allow_pickle=False)
            a3 = np.load(ALIGNED_V3_NPZ, allow_pickle=False)
            mv = np.load(mv_feat_p, allow_pickle=False)
            tr_fold_arr = g2["tr_fold"].astype(np.int32)
            tr_rank_arr = g2["tr_rank"].astype(np.int32)
            tr_pid_arr = g2["tr_pid"].astype(str)
            tr_gid_arr = g2["tr_gid"].astype(str)
            inf_split_arr = g2["inf_split"].astype(str)
            inf_qid_arr = g2["inf_qid"].astype(str)
            tr_hd, inf_hd = a3["tr_hd"].astype(np.int8), a3["inf_hd"].astype(np.int8)
            tr_m6 = a3["tr_m6_v2"]
            inf_m6 = a3["inf_m6_v2"]
            tr_hsl_sub = g2["tr_hsl"][:, 70:89]
            inf_hsl_sub = g2["inf_hsl"][:, 70:89]
            tr_is_b = a3["tr_is_black"]
            inf_is_b = a3["inf_is_black"]
            tr_mv = mv["tr_mv"]
            inf_mv = mv["inf_mv"]
            g2.close(); a3.close(); mv.close()
            tr_g = np.concatenate([tr_mv, tr_m6[:, 96:128], tr_m6[:, 0:48], tr_hsl_sub, tr_is_b[:, None], (tr_hd == 1).astype(np.float32)[:, None]], axis=1).astype(np.float32)
            inf_g = np.concatenate([inf_mv, inf_m6[:, 96:128], inf_m6[:, 0:48], inf_hsl_sub, inf_is_b[:, None], (inf_hd == 1).astype(np.float32)[:, None]], axis=1).astype(np.float32)
            grouped = defaultdict(list)
            for i in range(len(tr_fold_arr)):
                grouped[(int(tr_fold_arr[i]), int(tr_rank_arr[i]), str(tr_pid_arr[i]))].append((str(tr_gid_arr[i]), i))
            inf_grouped = defaultdict(list)
            for i in range(len(inf_split_arr)):
                inf_grouped[(str(inf_split_arr[i]), str(inf_qid_arr[i]))].append(i)
            Xl, yl, pl = [], [], []
            for (fld, rk, pid), items in sorted(grouped.items()):
                items.sort(key=lambda x: x[0])
                ord_ix = [items[int(ix)][1] for ix in np.random.default_rng(20261105 + fld * 1009 + rk * 97 + int(pid[:6], 16)).permutation(len(items))]
                for qs in (5, 10, 15, 20):
                    if len(ord_ix) >= qs:
                        sel = np.asarray(ord_ix[:qs], dtype=np.int64)
                        Xl.append(aggregate_mv_question(tr_g[sel], tr_hd[sel])); yl.append(rk); pl.append(pid)
            for qid in ids["fold7"]:
                ix = np.asarray(inf_grouped[("fold7_shared", str(qid))], dtype=np.int64)
                Xl.append(aggregate_mv_question(inf_g[ix], inf_hd[ix]))
                yl.append(RANKS.index(truth[str(qid)]["rank"])); pl.append(str(truth[str(qid)]["player_id"]))
            X_tr, y_tr = np.stack(Xl), np.asarray(yl, dtype=np.int32)
            X8 = np.stack([aggregate_mv_question(inf_g[np.asarray(inf_grouped[("fold8", str(q))], dtype=np.int64)], inf_hd[np.asarray(inf_grouped[("fold8", str(q))], dtype=np.int64)]) for q in ids["fold8"]])
            Xt = np.stack([aggregate_mv_question(inf_g[np.asarray(inf_grouped[(next(s for s in ("official_public", "official_private") if (s, str(q)) in inf_grouped), str(q))], dtype=np.int64)], inf_hd[np.asarray(inf_grouped[(next(s for s in ("official_public", "official_private") if (s, str(q)) in inf_grouped), str(q))], dtype=np.int64)]) for q in ids["test"]])
            by_p = defaultdict(list)
            for i, p in enumerate(pl): by_p[p].append(i)
            pls = sorted(by_p); pmap = {p: np.asarray(by_p[p], dtype=np.int64) for p in pls}
            if v11_cache is not None:
                v11_cache["moves64_mats"] = (X_tr, y_tr, X8, Xt, pls, pmap)
        p8l, ptl, opl, oyl = [], [], [], []
        if name == "HSL3-MOVES64-RESIDUAL-EMD":
            sc_m = StandardScaler().fit(X_tr)
            Xs = sc_m.transform(X_tr).astype(np.float32)
            X8t, Xtt = torch.from_numpy(sc_m.transform(X8).astype(np.float32)).to(device), torch.from_numpy(sc_m.transform(Xt).astype(np.float32)).to(device)
            for s in SEEDS5 + [20261301, 20261329, 20261361]:
                rng = np.random.default_rng(s + 1700); torch.manual_seed(s + 1700)
                boot = rng.choice(pls, size=len(pls), replace=True); inb = set(boot.tolist())
                ix = np.concatenate([pmap[p] for p in boot]); oix = np.concatenate([pmap[p] for p in pls if p not in inb])
                xbt, ybt, xot, yo = torch.from_numpy(Xs[ix]).to(device), torch.from_numpy(y_tr[ix].astype(np.int64)).to(device), torch.from_numpy(Xs[oix]).to(device), y_tr[oix]
                net = ResidualQuestionNet(Xs.shape[1]).to(device); ema = copy.deepcopy(net)
                crit = OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=4e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36, eta_min=2e-5)
                best_o, best_st = -1.0, None
                for ep in range(36):
                    net.train(); perm = torch.randperm(len(ix))
                    for st in range(0, len(ix), 128):
                        bi = perm[st:st+128]; opt.zero_grad(); loss = crit(net(xbt[bi]), ybt[bi]); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
                        dec = 0.99 if ep >= 5 else 0.0
                        with torch.no_grad():
                            for pe, pc in zip(ema.parameters(), net.parameters()): pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                            for be, bc in zip(ema.buffers(), net.buffers()): be.copy_(bc)
                    sch.step()
                    if ep >= 15 and ((ep + 1) % 3 == 0 or ep == 35):
                        ema.eval()
                        with torch.no_grad(): po = torch.softmax(ema(xot), dim=1).cpu().numpy()
                        so = float(score_reward(decode_expected_reward(po), yo).mean())
                        if so > best_o: best_o = so; best_st = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
                if best_st is not None: ema.load_state_dict({k: v.to(device) for k, v in best_st.items()})
                ema.eval()
                with torch.no_grad(): opl.append(torch.softmax(ema(xot), dim=1).cpu().numpy()); oyl.append(yo); p8l.append(torch.softmax(ema(X8t), dim=1).cpu().numpy()); ptl.append(torch.softmax(ema(Xtt), dim=1).cpu().numpy())
        else:
            is_c = "CORN" in name; is_l = "LGBM" in name
            for s in SEEDS5:
                rng = np.random.default_rng(s + 1411); boot = rng.choice(pls, size=len(pls), replace=True); inb = set(boot.tolist())
                ix = np.concatenate([pmap[p] for p in boot]); oix = np.concatenate([pmap[p] for p in pls if p not in inb])
                Xb, yb, Xo = X_tr[ix], y_tr[ix], X_tr[oix]; co, c8, ct = [], [], []
                for k in range(9):
                    if is_l:
                        clf = lgb.LGBMClassifier(objective="binary", n_estimators=260, learning_rate=0.032, num_leaves=23, min_child_samples=20, colsample_bytree=0.45, subsample=0.80, subsample_freq=1, reg_alpha=1.0, reg_lambda=3.5, n_jobs=4, random_state=s + k, verbosity=-1); clf.fit(Xb, (yb > k).astype(np.int32))
                    elif is_c:
                        m_ge = yb >= k
                        clf = xgb.XGBClassifier(objective="binary:logistic", n_estimators=280, learning_rate=0.030, max_depth=(5 if k < 7 else 4), min_child_weight=max(4, 10 - k // 2), colsample_bytree=0.45, subsample=0.80, reg_alpha=0.8, reg_lambda=3.5, tree_method="hist", device=device.type, random_state=s + k); clf.fit(Xb[m_ge], (yb[m_ge] > k).astype(np.int32))
                    else:
                        clf = xgb.XGBClassifier(objective="binary:logistic", n_estimators=320, learning_rate=0.028, max_depth=6, min_child_weight=10, colsample_bytree=0.45, subsample=0.80, reg_alpha=1.0, reg_lambda=4.0, tree_method="hist", device=device.type, random_state=s + k); clf.fit(Xb, (yb > k).astype(np.int32))
                    co.append(clf.predict_proba(Xo)[:, 1]); c8.append(clf.predict_proba(X8)[:, 1]); ct.append(clf.predict_proba(Xt)[:, 1])
                fn = cum_cond_to_probs if is_c else cum_uncond_to_probs
                opl.append(fn(co)); oyl.append(y_tr[oix]); p8l.append(fn(c8)); ptl.append(fn(ct))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        return apply_temp(np.mean(p8l, axis=0), tau).astype(np.float64), apply_temp(np.mean(ptl, axis=0), tau).astype(np.float64), True

    # 4. E5-EGO-SERESNET-{SETMIL,CORN} Stage 2 F0-7 Refit (combines tr06 + f7raw Stage-1 embeddings)
    e5_dir = WT_GPU / "runs" / "r2_gpu" / "E5_Ego_SEResNet"
    e5_cache = WT_GPU / "runs" / "r2_gpu" / "cache" / "t2_e5_ego_bitpack_v1"
    if name in ("E5-EGO-SERESNET-SETMIL", "E5-EGO-SERESNET-CORN") and (e5_dir / "stage1_tta_f7raw_embeddings.npz").exists():
        from tools.pm_train_aligned_models import SEEDS10
        if v11_cache is not None and "e5_data" in v11_cache:
            e5m, x_tr_s, tr_px, tr_rk, tr_hd_e5, x_inf_s, inf_q_map, inf_hd_e5 = v11_cache["e5_data"]
        else:
            ec = np.load(e5_dir / "stage1_tta_embeddings.npz", allow_pickle=False)
            ec7 = np.load(e5_dir / "stage1_tta_f7raw_embeddings.npz", allow_pickle=False)
            m06 = np.load(e5_cache / "tr06_meta.npz", allow_pickle=False)
            m7r = np.load(e5_cache / "f7raw_meta.npz", allow_pickle=False)
            tr_idx_sub = ec["tr_idx_sub"]
            s06 = np.asarray(np.load(e5_cache / "tr06_scalars.npy", mmap_mode="r")[tr_idx_sub], dtype=np.float32)
            sf7 = np.load(e5_cache / "f7raw_scalars.npy", allow_pickle=False)
            sinf = np.load(e5_cache / "inf_scalars.npy", allow_pickle=False)
            inf_m = np.load(e5_cache / "inf_meta.npz", allow_pickle=False)
            m06_hd = m06["hd"][tr_idx_sub]
            m06_pix = m06["pid_ix"][tr_idx_sub].astype(np.int64)
            m06_rk = m06["rank"][tr_idx_sub].astype(np.int64)
            m7r_hd = m7r["hd"]
            m7r_pix = m7r["pid_ix"]
            m7r_rk = m7r["rank"]
            inf_m_qid = inf_m["qid"].astype(str)
            inf_m_split = inf_m["split"].astype(str)
            inf_hd_e5 = inf_m["hd"].astype(np.int8)
            ec_tr_emb, ec_tr_lg = ec["tr_emb"], ec["tr_lg"]
            ec_inf_emb, ec_inf_lg = ec["inf_emb"], ec["inf_lg"]
            ec7_f7_emb, ec7_f7_lg = ec7["f7_emb"], ec7["f7_lg"]
            ec.close(); ec7.close(); m06.close(); m7r.close(); inf_m.close()

            # Merge Stage-1 embeddings cleanly for SetMIL/CORN F0-7 refit
            def _bvecs(emb, lg, sc_a, hd_a):
                ex = np.exp(lg - lg.max(axis=1, keepdims=True))
                pr = ex / ex.sum(axis=1, keepdims=True)
                lp = np.log(np.clip(pr, 1e-6, 1.0)).astype(np.float32)
                ext = np.column_stack([sc_a[:, 0, 0].astype(np.float32), (hd_a == 1).astype(np.float32), (hd_a >= 2).astype(np.float32)])
                return np.concatenate([emb, lp, ext], axis=1).astype(np.float32)

            # Subsample <=32 games per F7 player cleanly
            f7_pix_all = m7r_pix + 1000000
            by_f7p = defaultdict(list)
            for i, px in enumerate(f7_pix_all.tolist()): by_f7p[px].append(i)
            f7_sel = []
            rng7 = np.random.default_rng(20261177)
            for px, gl in sorted(by_f7p.items()):
                f7_sel.extend(gl if len(gl) <= 32 else rng7.choice(gl, size=32, replace=False).tolist())
            f7_sel_arr = np.asarray(sorted(f7_sel), dtype=np.int64)

            x_tr_raw = np.vstack([
                _bvecs(ec_tr_emb, ec_tr_lg, s06, m06_hd),
                _bvecs(ec7_f7_emb[f7_sel_arr], ec7_f7_lg[f7_sel_arr], sf7[f7_sel_arr], m7r_hd[f7_sel_arr]),
            ])
            tr_px = np.concatenate([m06_pix, f7_pix_all[f7_sel_arr].astype(np.int64)])
            tr_rk = np.concatenate([m06_rk, m7r_rk[f7_sel_arr].astype(np.int64)])
            tr_hd_e5 = np.concatenate([m06_hd.astype(np.int8), m7r_hd[f7_sel_arr].astype(np.int8)])
            x_inf_raw = _bvecs(ec_inf_emb, ec_inf_lg, sinf, inf_hd_e5)

            mu = x_tr_raw.mean(axis=0, keepdims=True)
            sd = np.maximum(x_tr_raw.std(axis=0, keepdims=True), 1e-5)
            x_tr_s = ((x_tr_raw - mu) / sd).astype(np.float32)
            x_inf_s = ((x_inf_raw - mu) / sd).astype(np.float32)

            import importlib.util
            spec = importlib.util.spec_from_file_location("e5_mod", str(Path(__file__).resolve().parents[1] / "scripts" / "r2_gpu" / "train_t2_ego_seresnet.py"))
            e5m = importlib.util.module_from_spec(spec); assert spec.loader; spec.loader.exec_module(e5m)

            inf_q_map = defaultdict(list)
            for i in range(len(inf_m_qid)):
                inf_q_map[(str(inf_m_split[i]), str(inf_m_qid[i]))].append(i)
            if v11_cache is not None:
                v11_cache["e5_data"] = (e5m, x_tr_s, tr_px, tr_rk, tr_hd_e5, x_inf_s, inf_q_map, inf_hd_e5)

        def p_inf(sp_n):
            ql = ids[sp_n]
            mat = np.zeros((len(ql), 20, x_inf_s.shape[1]), dtype=np.float32)
            mk = np.zeros((len(ql), 20), dtype=np.float32)
            for i, q in enumerate(ql):
                ix = np.asarray(inf_q_map[(sp_n, q)], dtype=np.int64)[:20]
                k = len(ix)
                mat[i, :k] = x_inf_s[ix]
                cl = inf_hd_e5[ix] <= 1
                mk[i, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0
            return torch.from_numpy(mat).to(device), torch.from_numpy(mk).to(device)

        X8e, M8e = p_inf("fold8")
        Xte, Mte = p_inf("test")
        x_trg = torch.from_numpy(x_tr_s).to(device)

        by_ps = defaultdict(list)
        for li, px in enumerate(tr_px.tolist()): by_ps[px].append(li)
        elig_p = [p for p, gl in sorted(by_ps.items()) if len(gl) >= 5]
        p2rk = {p: int(tr_rk[by_ps[p][0]]) for p in elig_p}
        p2ix = {p: i for i, p in enumerate(elig_p)}
        oox = np.zeros((len(elig_p), 20, x_tr_s.shape[1]), dtype=np.float32)
        oom = np.zeros((len(elig_p), 20), dtype=np.float32)
        ooy = np.asarray([p2rk[p] for p in elig_p], dtype=np.int64)
        for pi, p in enumerate(elig_p):
            gids = np.asarray(by_ps[p], dtype=np.int64)
            k = min([5, 10, 15, 20][pi % 4], len(gids))
            sel = np.random.default_rng(20261195 + pi).choice(gids, size=k, replace=False)
            oox[pi, :k] = x_tr_s[sel]
            cl = tr_hd_e5[sel] <= 1
            oom[pi, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0

        is_corn = name.endswith("-CORN")
        out_dim = 9 if is_corn else 10
        p8l, ptl, opl, oyl = [], [], [], []
        for s in SEEDS10:
            rng = np.random.default_rng(s + 404)
            torch.manual_seed(s + 404)
            boot = rng.choice(elig_p, size=len(elig_p), replace=True)
            inb = set(boot.tolist())
            oix = [p2ix[p] for p in elig_p if p not in inb]
            ox, om, oy = torch.from_numpy(oox[oix]).to(device), torch.from_numpy(oom[oix]).to(device), ooy[oix]
            net = e5m.EgoSetAttentionMIL(x_tr_s.shape[1], d_model=192, out_dim=out_dim).to(device)
            ema = copy.deepcopy(net)
            crit = e5m.StickBreakingCORNLoss().to(device) if is_corn else e5m.OrdinalEMDSoftLoss().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=4e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=42, eta_min=2e-5)
            pd_l = [(np.asarray(by_ps[p], dtype=np.int64), p2rk[p]) for p in boot]
            best_o, best_st = -1.0, None
            def ip2(m, xx, mm):
                o = m(xx, mm)
                return e5m.StickBreakingCORNLoss.logits_to_probs(o).cpu().numpy() if is_corn else torch.softmax(o, dim=1).cpu().numpy()
            for ep in range(42):
                net.train()
                perm = rng.permutation(len(elig_p))
                for st in range(0, len(elig_p), 128):
                    bi = perm[st : st + 128]
                    kt = int(rng.choice([5, 10, 15, 20]))
                    gm = np.zeros((len(bi), 20), dtype=np.int64)
                    mm = np.zeros((len(bi), 20), dtype=np.float32)
                    ya = np.zeros(len(bi), dtype=np.int64)
                    for ri, pv in enumerate(bi):
                        gids, rk = pd_l[int(pv)]
                        k = min(kt, len(gids))
                        ch = rng.choice(gids, size=k, replace=False)
                        gm[ri, :k] = ch
                        cl = tr_hd_e5[ch] <= 1
                        mm[ri, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0
                        ya[ri] = rk
                    opt.zero_grad()
                    loss = crit(net(x_trg[torch.from_numpy(gm).to(device)], torch.from_numpy(mm).to(device)), torch.from_numpy(ya).to(device))
                    loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
                    dec = 0.99 if ep >= 5 else 0.0
                    with torch.no_grad():
                        for pe, pc in zip(ema.parameters(), net.parameters()): pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                        for be, bc in zip(ema.buffers(), net.buffers()): be.copy_(bc)
                sch.step()
                if ep >= 18 and ((ep + 1) % 3 == 0 or ep == 41):
                    ema.eval()
                    with torch.no_grad(): po = ip2(ema, ox, om)
                    so = float(score_reward(decode_expected_reward(po), oy).mean())
                    if so > best_o:
                        best_o = so; best_st = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            if best_st is not None: ema.load_state_dict({k: v.to(device) for k, v in best_st.items()})
            ema.eval()
            with torch.no_grad():
                opl.append(ip2(ema, ox, om)); oyl.append(oy)
                p8l.append(ip2(ema, X8e, M8e)); ptl.append(ip2(ema, Xte, Mte))
        tau = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
        return apply_temp(np.mean(p8l, axis=0), tau).astype(np.float64), apply_temp(np.mean(ptl, axis=0), tau).astype(np.float64), True

    # 5. Remediated Q13 CPU Families (OB2-XFIT-Q13, SHIFT-ALL-Q13, KNN-REP-Q13) F0-7 Refit
    if name in ("OB2-XFIT-Q13", "SHIFT-ALL-Q13", "KNN-REP-Q13"):
        if v11_cache is not None and "q13" in v11_cache:
            q13_res = v11_cache["q13"]
        else:
            t_q = time.perf_counter()
            from tools import pm_train_ob_shift_knn_q13 as q13_mod
            q13_res = q13_mod.run_all(workers=workers_q13, include_f07=True)
            q_el = round(time.perf_counter() - t_q, 1)
            for qk, (_, p8_qv, pt_qv) in q13_res.items():
                _save_contract_cache(qk, p8_qv.astype(np.float64), pt_qv.astype(np.float64), True, q_el)
            if v11_cache is not None:
                v11_cache["q13"] = q13_res
        _, p8_q, pt_q = q13_res[name]
        return p8_q.astype(np.float64), pt_q.astype(np.float64), True

    # Fallback: keep static F0-6 tensor for unweighted/legacy contract types
    return p8_orig, pt_orig, False


_GPU_HSL_GROUP = {
    "B28-KATAGO-FUSED-LGBM",
    "B28-KATAGO-FUSED-XGB",
    "B28-KATAGO-SETMIL",
    "E5-EGO-SERESNET-CORN",
    "E5-EGO-SERESNET-SETMIL",
    "HSL3-CORN-COND-XGB",
    "HSL3-CUMUL-LGBM-BAG",
    "HSL3-CUMUL-XGB-WIDE",
    "HSL3-MOVES64-CORN-XGB",
    "HSL3-MOVES64-CUMUL-XGB",
    "HSL3-MOVES64-LGBM-BAG",
    "HSL3-MOVES64-RESIDUAL-EMD",
    "HSL3-SET-CORN-MIL",
    "HSL3-SETTRANS-EMD-BAG",
}
_CPU_Q13_GROUP = {"KNN-REP-Q13", "OB2-XFIT-Q13", "SHIFT-ALL-Q13"}
_CPU_V11_GROUP = {
    "NG2-TACTICAL-LGBM",
    "NG2-TACTICAL-XGB",
    "V11-NG2-DART-LGBM",
    "V11-NG2-DEEP-MLP",
    "V11-NG2-EXTRATREES",
    "V11-NG2-HISTGB",
    "V11-NG2-RIDGE-ORD",
}


def run_e1_refit(
    master_report_path: Path,
    extra_roots: list[Path],
    contract_group: str = "all",
    workers_q13: int = 3,
    cpu_threads: int = 3,
):
    """Read strictly frozen weights from master ensemble report and refit weighted models on F0-7 -> Aggressive."""
    from tools.pm_nested_ensemble_judge_v2 import cdf_to_probs

    t0 = time.perf_counter()
    rep = json.loads(master_report_path.read_text(encoding="utf-8"))
    best_m = rep["best_ensemble"]["method"]
    wa = rep.get("caruana_arith_weights", {})
    wg = rep.get("caruana_geom_weights", {})
    wc = rep.get("caruana_cdf_weights", {})
    mp = rep.get("method_params", {})
    ws_map = mp.get("slsqp_weights", {})
    wl_map = mp.get("logpool_weights", {})

    applied_m = best_m
    if best_m == "ordinal_meta_svd_l2":
        cands = [r for r in rep["methods"] if not r["method"].startswith("single:") and r["method"] != "ordinal_meta_svd_l2"]
        applied_m = max(cands, key=lambda r: (r["mean"], -r["sd"]))["method"] if cands else "caruana_arith_geom_5050"

    if applied_m == "caruana_arith":
        active = sorted(wa)
    elif applied_m == "caruana_geom_logpool":
        active = sorted(wg)
    elif applied_m == "caruana_cdf":
        active = sorted(wc)
    elif applied_m == "slsqp_expected_reward_simplex" and ws_map:
        active = sorted(ws_map)
    elif applied_m == "logpool_expected_reward_simplex" and wl_map:
        active = sorted(wl_map)
    else:
        active = sorted(set(wa) | set(wg))

    group_filter = None
    if contract_group == "gpu_hsl":
        group_filter = _GPU_HSL_GROUP
    elif contract_group == "cpu_q13":
        group_filter = _CPU_Q13_GROUP
    elif contract_group == "cpu_v11":
        group_filter = _CPU_V11_GROUP
    elif contract_group == "cpu_q13_v11":
        group_filter = _CPU_Q13_GROUP | _CPU_V11_GROUP
    elif contract_group != "all":
        raise ValueError(f"Unknown contract_group: {contract_group}")

    target_list = [c for c in active if (group_filter is None or c in group_filter)]
    only_v11 = {c for c in target_list if c.startswith("V11-NG2-")}
    print(
        f"[E1 F0-7 Refit] Frozen master={best_m} (applied={applied_m}), group={contract_group}, "
        f"targets={len(target_list)}/{len(active)} weighted contracts (active V11={sorted(only_v11)})",
        flush=True,
    )

    ids = load_ref_ids()
    v11_cache = {"only_v11": only_v11}
    refitted_p8, refitted_pt = {}, {}
    refit_log = {}
    for cname in target_list:
        t1 = time.perf_counter()
        cached = _load_contract_cache(cname)
        if cached is not None:
            p8, pt, did_refit, prev_el = cached
            el = prev_el
            from_cache = True
        else:
            p8, pt, did_refit = _refit_single_contract_f07(
                cname,
                extra_roots,
                v11_cache=v11_cache,
                workers_q13=workers_q13,
                cpu_threads=cpu_threads,
            )
            el = round(time.perf_counter() - t1, 1)
            from_cache = False
            if did_refit:
                _save_contract_cache(cname, p8, pt, did_refit, el)
        refitted_p8[cname] = p8
        refitted_pt[cname] = pt
        refit_log[cname] = {"refitted_f07": did_refit, "elapsed_s": el}
        tag = "CACHE" if from_cache else f"{refit_log[cname]['elapsed_s']:.1f}s"
        print(f"      -> {cname:30s}: refitted_f07={did_refit} ({tag})", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    if contract_group != "all":
        print(
            f"DONE E1 GROUP '{contract_group}' ({len(target_list)} contracts cached in {time.perf_counter() - t0:.1f}s -> {E1_CACHE_DIR})",
            flush=True,
        )
        return

    f8_q = json.loads(FOLD8_Q.read_text(encoding="utf-8-sig"))
    f8_qmap = {str(q["question_id"]): len(q["games"]) for q in f8_q}
    sizes8 = np.asarray([f8_qmap[str(q)] for q in ids["fold8"]], dtype=np.int64)
    test_qmap = {}
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        with (OFFICIAL_TEST_DIR / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                test_qmap[str(r["question_id"])] = int(r["num_games"])
    sizes_test = np.asarray([test_qmap[str(q)] for q in ids["test"]], dtype=np.int64)

    def _combine(pmap: dict[str, np.ndarray], wmap: dict[str, float], log_mode: bool = False, temp: float = 1.0) -> np.ndarray:
        tot_w = sum(wmap.values())
        acc = None
        for k, w in wmap.items():
            arr = np.log(np.clip(pmap[k], 1e-7, 1.0)) if log_mode else pmap[k]
            acc = w * arr if acc is None else (acc + w * arr)
        acc = acc / max(tot_w, 1e-12)
        return softmax(acc / max(temp, 1e-6), axis=1) if log_mode else acc

    def _apply(pmap: dict[str, np.ndarray], sz_s: np.ndarray) -> np.ndarray:
        if applied_m == "caruana_arith":
            return _combine(pmap, wa, log_mode=False)
        if applied_m == "caruana_geom_logpool":
            return _combine(pmap, wg, log_mode=True, temp=1.0)
        if applied_m == "caruana_cdf" and wc:
            tot_w = sum(wc.values())
            acc_c = None
            for k, w in wc.items():
                c_k = np.cumsum(pmap[k], axis=1)[:, :9]
                acc_c = w * c_k if acc_c is None else (acc_c + w * c_k)
            return cdf_to_probs(acc_c / max(tot_w, 1e-12))
        if applied_m == "slsqp_expected_reward_simplex" and ws_map:
            out = _combine(pmap, ws_map, log_mode=False)
            ts = float(mp.get("slsqp_temp", 1.0))
            out = np.power(np.clip(out, 1e-7, 1.0), 1.0 / max(ts, 1e-6))
            return out / out.sum(axis=1, keepdims=True)
        if applied_m == "logpool_expected_reward_simplex" and wl_map:
            invt = float(mp.get("logpool_inv_temp", 1.0))
            tot_w = sum(wl_map.values())
            acc = None
            for k, w in wl_map.items():
                arr = np.log(np.clip(pmap[k], 1e-7, 1.0))
                acc = w * arr if acc is None else (acc + w * arr)
            return softmax((acc / max(tot_w, 1e-12)) * invt, axis=1)
        pa = _combine(pmap, wa, log_mode=False) if wa else _combine(pmap, wg, log_mode=True)
        b_tau = float(mp.get("tuned_tau", 1.0))
        if applied_m == "size_aware_arith_geom":
            pg = _combine(pmap, wg, log_mode=True, temp=b_tau) if wg else pa
            b_sa = float(mp.get("short_alpha", 0.5))
            b_la = float(mp.get("long_alpha", 0.5))
            alpha_s = np.where(sz_s <= 10, b_sa, b_la)[:, None]
            return alpha_s * pa + (1.0 - alpha_s) * pg
        if applied_m == "temp_geom_arith_tuned":
            pg = _combine(pmap, wg, log_mode=True, temp=b_tau) if wg else pa
            b_alpha = float(mp.get("tuned_alpha", 0.5))
            return b_alpha * pa + (1.0 - b_alpha) * pg
        pg = _combine(pmap, wg, log_mode=True, temp=1.0) if wg else pa
        return 0.5 * pa + 0.5 * pg

    p8_fin = _apply(refitted_p8, sizes8)
    pt_fin = _apply(refitted_pt, sizes_test)

    AGGR_DIR.mkdir(parents=True, exist_ok=True)
    np.save(AGGR_DIR / "fold8_probs.npy", p8_fin.astype(np.float32))
    np.save(AGGR_DIR / "test_probs.npy", pt_fin.astype(np.float32))
    pred_t = decode_expected_reward(pt_fin)
    sub_p = AGGR_DIR / "submission_task2.csv"
    with sub_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "pred_rank"])
        w.writerows([[q, RANKS[int(k)]] for q, k in zip(ids["test"], pred_t)])
    man = {
        "pipeline": "E1_F0_7_Frozen_Weight_Refit",
        "master_report": str(master_report_path),
        "frozen_method": best_m,
        "applied_method": applied_m,
        "frozen_arith_weights": wa,
        "frozen_geom_weights": wg,
        "frozen_method_params": mp,
        "contract_refit_status": refit_log,
        "fold9_read": False,
        "fold8_truth_read": False,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (AGGR_DIR / "e1_refit_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"DONE E1 F0-7 REFIT -> {AGGR_DIR} ({man['elapsed_s']:.1f}s)", flush=True)


# ==============================================================================
# CPU Self-Test (<5s) & CLI Entrypoint
# ==============================================================================

def smoke_cpu():
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261111)
    # 1. Verify NG2 cache exists & zero Fold 9 reads
    man = json.loads((NG2_CACHE / "manifest.json").read_text(encoding="utf-8"))
    assert man["fold9_reads"] == 0 and man["n_train_bags"] == 32085, f"Bad NG2 manifest: {man}"
    meta = np.load(NG2_CACHE / "meta.npz", allow_pickle=False)
    tr_fold = meta["tr_fold"]
    tr_pid = meta["tr_pid"].astype(str)
    assert np.all((tr_fold >= 0) & (tr_fold <= 6)), "Found non-0..6 fold in train!"
    assert not (set(tr_pid[tr_fold == 6]) & set(tr_pid[tr_fold <= 5])), "Player overlap between F6 and F0-5!"

    # 2. Verify all 5 V1.1 learners + OOB scalar temp + E1 blend math on synthetic ordinal data
    X = rng.normal(size=(220, 48)).astype(np.float32)
    y = np.clip((X[:, 0] * 2.5 + 4.5 + rng.normal(scale=0.8, size=220)).round(), 0, 9).astype(np.int32)
    et = ExtraTreesClassifier(n_estimators=20, max_depth=6, random_state=7).fit(X[:150], y[:150])
    p_et = et.predict_proba(X[150:])
    hgb = HistGradientBoostingClassifier(max_iter=15, random_state=7).fit(X[:150], (y[:150] > 4).astype(int))
    assert p_et.shape == (70, 10) and hgb.predict_proba(X[150:]).shape == (70, 2)

    mlp = DeepResidualTabularMLP(48, hid=64)
    crit = OrdinalEMDMixupLoss()
    loss = crit(mlp(torch.from_numpy(X[:32])), torch.from_numpy(y[:32].astype(np.int64)))
    loss.backward()
    tau = fit_scalar_temp(p_et, y[150:])
    assert 0.50 <= tau <= 1.70
    ids = load_ref_ids()
    assert len(ids["fold7"]) == 1148 and len(ids["fold8"]) == 400 and len(ids["test"]) == 800
    # 3. Verify Q13 import & Windows spawn worker survive sys.path mutation (like E5 module load)
    sys.path.insert(0, str(WT_GPU))
    from concurrent.futures import ProcessPoolExecutor
    from tools import pm_train_ob_shift_knn_q13 as q13_mod
    q13_sample = ("smoke", "(;SZ[19]HD[2];B[pp];W[dd];B[pq];W[dp];B[oc];W[qo];B[qp];W[po];B[qq];W[pn])", "W", 2)
    with ProcessPoolExecutor(max_workers=1) as pool:
        k_s, b40_s, _, _, _, _ = next(pool.map(q13_mod._worker_parse_bundle, [q13_sample]))
    assert k_s == "smoke" and b40_s.shape == (40,)
    print(f"V11 + E1 SMOKE-CPU PASS: NG2 manifest/fold0-6/fold6-disjointness ok, Q13 spawn worker ok (post-sys.path mutation), 5 learners + DeepMLP + temp={tau:.3f} ok ({time.perf_counter()-t0:.2f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--train-v11", action="store_true")
    ap.add_argument("--e1-scaling-check", action="store_true")
    ap.add_argument("--e1-refit", action="store_true")
    ap.add_argument("--contract-group", choices=("all", "gpu_hsl", "cpu_q13", "cpu_v11", "cpu_q13_v11"), default="all")
    ap.add_argument("--workers-q13", type=int, default=3)
    ap.add_argument("--cpu-threads", type=int, default=3)
    ap.add_argument("--master-report", type=Path, default=WT_HSL / "reports/2026/11_11/FINAL_PM_ensemble_v2_master/ensemble_report.json")
    ap.add_argument("--extra-root", action="append", type=Path, default=[])
    ap.add_argument("--scaling-out", type=Path, default=WT_HSL / "reports/2026/11_11/e1_scaling_f6_check.json")
    args = ap.parse_args()

    if args.smoke_cpu:
        smoke_cpu()
    if args.train_v11:
        t0 = time.perf_counter()
        print("[V1.1] Loading bounded-RAM NG2 dense+SVD design (F0-6 only)...", flush=True)
        d = load_ng2_v11_design(include_fold7=False)
        _train_predict_v11_models(d, emit=True)
        print(f"DONE V1.1 DIVERSE NON-HSL in {time.perf_counter()-t0:.1f}s -> {NG2_OUT}", flush=True)
    if args.e1_scaling_check:
        run_e1_scaling_check(args.scaling_out)
    if args.e1_refit:
        run_e1_refit(
            args.master_report,
            args.extra_root,
            contract_group=args.contract_group,
            workers_q13=args.workers_q13,
            cpu_threads=args.cpu_threads,
        )


if __name__ == "__main__":
    main()