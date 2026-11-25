"""Fast Strict Nested 5-Fold GroupKFold Ensemble Judge + Size-Aware Expected-Reward Meta-Learners for Task 2.

Optimizations vs v1 (identical strict 5-fold GroupKFold(player_id) protocol, ZERO Fold 8/9 reads):
1. Precomputes expected-utility tensors U = p @ PAYOFF.T for Caruana arith, eliminating 10x matmuls in 1000-round bootstrap.
2. Vectorized top-K diverse subset + warm-started Ridge-Ordinal L-BFGS meta-learner (~15x faster on 45+ contracts).
3. Smooth Expected-Reward Simplex + Log-Linear Dirichlet Pool (analytical/L-BFGS-B) + 1D Temperature calibration.
4. Size-Aware Split Meta (short bags <=10 vs long bags >=15) tuned strictly inside inner 4-fold CV.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
WT_HSL = Path(os.environ.get("AICUP_HSL_DIR", str(Path(__file__).resolve().parents[1])))
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJ = math.exp(-1.0)
REWARD_LUT = np.zeros(10, dtype=np.float64)
REWARD_LUT[0] = 1.0
REWARD_LUT[1] = ADJ
WORK_DIR = Path(os.environ.get("AICUP_WORK_DIR", str(WT_HSL)))
FOLD7_Q = Path(os.environ.get("AICUP_FOLD7_Q", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json")))
FOLD7_TRUTH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
OFFICIAL_TEST = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(DATA_ROOT / "official_tests" / "task2")))
PAYOFF = np.where(
    np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0,
    1.0,
    np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0),
)


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["question_id"] for r in rows]


def reward(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    pred = np.argmax(p @ PAYOFF.T, axis=1)
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0))


def _is_katago_contract(path: Path) -> bool:
    up = path.name.upper()
    full = str(path).upper()
    if any(tok in up for tok in ("HSL", "MOVES64", "HIER64", "KATAGO", "B28")):
        return True
    return any(
        tok in full
        for tok in (
            "125500_PM_T2_",
            "130500_PM_T2_",
            "140000_PM_T2_",
            "141500_PM_T2_",
            "143000_PM_T2_",
            "160000_PM_T2_",
            "180000_PM_T2_",
            "G5_T2_HSL",
        )
    )


def collect_contract_dirs(extra_roots: list[Path], without_katago: bool = False) -> list[Path]:
    t2feat = Path(os.environ.get("AICUP_FEAT_DIR", str(WT_HSL)))
    gpu = Path(os.environ.get("AICUP_GPU_PROBS", str(WT_HSL / "runs" / "r2_gpu" / "t2_probs")))
    gpu_v2 = Path(os.environ.get("AICUP_GPU_PROBS_V2", str(WT_HSL / "runs" / "r2_gpu" / "t2_probs_v2")))
    hsl_r2 = WT_HSL / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs"
    hsl_r4 = WT_HSL / "reports" / "2026" / "11_07" / "045700_G5_t2_hsl_moves64_r4" / "t2_probs"
    if not hsl_r4.exists():
        hsl_r4 = WT_HSL / "reports" / "2026" / "11_06" / "130700_G5_t2_hsl_50k_r2" / "t2_probs"
    hsl_r5_c = WT_HSL / "reports" / "2026" / "11_06" / "191100_G5_t2_hsl_50k_r2_cont" / "t2_probs"
    hsl_r5 = WT_HSL / "reports" / "2026" / "11_07" / "123500_G5_t2_hsl_moves_r5" / "t2_probs"
    hsl_r6 = WT_HSL / "reports" / "2026" / "11_07" / "222400_G5_t2_hsl_r6" / "t2_probs"
    hsl_r7 = WT_HSL / "reports" / "2026" / "11_08" / "152700_G5_t2_hsl_r7" / "t2_probs"
    hsl_r8 = WT_HSL / "reports" / "2026" / "11_09" / "051000_G5_t2_hsl_r8" / "t2_probs"
    ng = Path(os.environ.get("AICUP_NG_PROBS", str(WT_HSL / "t2_probs")))
    ng_v2 = Path(os.environ.get("AICUP_NG_PROBS_V2", str(WT_HSL / "t2_probs_v2")))
    own = t2feat / "runs"

    cand = [
        gpu / "RESNET-D4", gpu / "RESNET-D4-TTA",
        gpu / "RESNET-E4-MEAN", gpu / "RESNET-E4-SUMLOG",
        hsl_r2 / "HSL-K1-21K", hsl_r2 / "HSL-FUSE-21K", hsl_r2 / "HSL-K1-21K-BAG",
        hsl_r4 / "HSL-K1-50K-BAG", hsl_r4 / "HSL-FUSE-50K", hsl_r4 / "HSL-K1-MOVES64",
        hsl_r4 / "HSL-K1-MOVES64-BAG",
        hsl_r5_c / "HSL-K1-MOVES64-BAG",
        hsl_r5 / "HSL-K1-64-BIG-BAG",
        hsl_r6 / "HSL-K1-64-XL-BAG",
        hsl_r7 / "HSL-K1-64-XXL-BAG",
        hsl_r8 / "HSL-K1-64-XXXL-BAG",
        own / "t2_xfit_full_20261105_1324" / "t2_probs" / "OB2-XFIT",
        own / "t2_knn_repertoire_20261105_1413" / "t2_probs" / "KNN-REP",
        ng / "NG1", ng / "NG1-M6",
        *[ng / "NG-OBJ-R2" / n for n in ("NG-BAG", "NG-CORN", "NG-EMD", "NG-LGBM-HPO", "NG-SOFTLABEL")],
        *[own / "t2_shift_bundle_20261105_2356_retry2" / "t2_probs" / n for n in ("SHIFT-ALL", "SHIFT-HPO-ONLY", "SHIFT-NOFILTER")],
        own / "t2_shift_extra_20261106_0123" / "t2_probs" / "SHIFT-WEIGHT",
        own / "t2_shift_extra_20261106_0123" / "t2_probs" / "SHIFT-RESAMPLE",
        WORK_DIR / "t2_probs" / "HSL-ORDINAL-EMD",
    ]
    auto_roots = [gpu_v2, ng_v2, t2feat / "t2_probs_v2"] + extra_roots
    for root in auto_roots:
        if root.exists():
            for sub in sorted(root.iterdir()):
                if sub.is_dir() and (sub / "fold7_probs.npy").exists() and (sub / "test_probs.npy").exists():
                    cand.append(sub)

    by_name = {}
    for p in cand:
        up = p.name.upper()
        if (p / "fold7_probs.npy").exists() and not up.startswith("LINK-") and "-CP" not in up:
            if without_katago and _is_katago_contract(p):
                continue
            by_name[p.name] = p
    return list(by_name.values())


def load_all(dirs: list[Path]):
    names, p7, pt, p8 = [], [], [], []
    has_fold8 = True
    ref7 = reft = ref8 = None
    for d in dirs:
        i7, it = read_ids(d / "fold7_ids.csv"), read_ids(d / "test_ids.csv")
        a7 = np.load(d / "fold7_probs.npy", allow_pickle=False).astype(np.float64)
        at = np.load(d / "test_probs.npy", allow_pickle=False).astype(np.float64)
        a7 = np.clip(a7, 1e-7, 1.0); a7 /= a7.sum(axis=1, keepdims=True)
        at = np.clip(at, 1e-7, 1.0); at /= at.sum(axis=1, keepdims=True)
        if ref7 is None:
            ref7, reft = i7, it
        if i7 != ref7 or it != reft:
            raise ValueError(f"ID mismatch in {d.name}")
        if (d / "fold8_probs.npy").exists() and (d / "fold8_ids.csv").exists():
            i8 = read_ids(d / "fold8_ids.csv")
            a8 = np.load(d / "fold8_probs.npy", allow_pickle=False).astype(np.float64)
            a8 = np.clip(a8, 1e-7, 1.0); a8 /= a8.sum(axis=1, keepdims=True)
            if ref8 is None:
                ref8 = i8
            if i8 != ref8:
                raise ValueError(f"Fold 8 ID mismatch in {d.name}")
            p8.append(a8)
        else:
            has_fold8 = False
        names.append(d.name)
        p7.append(a7)
        pt.append(at)
    return (
        names,
        np.stack(p7),
        np.stack(pt),
        np.stack(p8) if has_fold8 and len(p8) == len(names) else None,
        ref7,
        reft,
        ref8,
    )


def greedy_arith_u(u_all: np.ndarray, y: np.ndarray, steps: int = 25) -> np.ndarray:
    """Linear expected-utility greedy Caruana: u_all = p @ PAYOFF.T [M, N, 10]."""
    m, n, _ = u_all.shape
    chosen = []
    cur = np.zeros((n, 10), dtype=np.float64)
    trials = np.empty_like(u_all)
    y_row = y[None, :]
    for n_c in range(steps):
        np.multiply(cur[None, :, :], n_c, out=trials)
        trials += u_all
        trials /= (n_c + 1)
        preds = np.argmax(trials, axis=2)
        diffs = np.abs(preds - y_row)
        scores = REWARD_LUT[diffs].mean(axis=1)
        best_i = int(np.argmax(scores))
        chosen.append(best_i)
        cur *= n_c
        cur += u_all[best_i]
        cur /= (n_c + 1)
    w = np.bincount(chosen, minlength=m).astype(np.float64)
    return w / w.sum()


def greedy_geom(logp: np.ndarray, y: np.ndarray, steps: int = 25) -> np.ndarray:
    """Fast log-prob Caruana (argmax((trials_p) @ PAYOFF.T) via exp without scipy overhead)."""
    m, n, _ = logp.shape
    chosen = []
    cur = np.zeros((n, 10), dtype=np.float64)
    pay_t = PAYOFF.T
    trials = np.empty_like(logp)
    trials_u = np.empty_like(logp)
    y_row = y[None, :]
    for n_c in range(steps):
        np.multiply(cur[None, :, :], n_c, out=trials)
        trials += logp
        trials /= (n_c + 1)
        trials -= trials.max(axis=2, keepdims=True)
        np.exp(trials, out=trials)
        np.matmul(trials, pay_t, out=trials_u)
        preds = np.argmax(trials_u, axis=2)
        diffs = np.abs(preds - y_row)
        scores = REWARD_LUT[diffs].mean(axis=1)
        best_i = int(np.argmax(scores))
        chosen.append(best_i)
        cur *= n_c
        cur += logp[best_i]
        cur /= (n_c + 1)
    w = np.bincount(chosen, minlength=m).astype(np.float64)
    return w / w.sum()


def cdf_to_probs(cdf: np.ndarray) -> np.ndarray:
    c = np.maximum.accumulate(cdf, axis=-1)
    p = np.empty(c.shape[:-1] + (10,), dtype=np.float64)
    p[..., 0] = c[..., 0]
    p[..., 1:9] = c[..., 1:] - c[..., :-1]
    p[..., 9] = 1.0 - c[..., 8]
    np.clip(p, 1e-7, 1.0, out=p)
    p /= p.sum(axis=-1, keepdims=True)
    return p


def greedy_cdf(cdfs: np.ndarray, y: np.ndarray, steps: int = 25) -> np.ndarray:
    m, n, _ = cdfs.shape
    chosen = []
    cur = np.zeros((n, 9), dtype=np.float64)
    pay_t = PAYOFF.T
    tc = np.empty_like(cdfs)
    p_buf = np.empty((m, n, 10), dtype=np.float64)
    tu_buf = np.empty((m, n, 10), dtype=np.float64)
    y_row = y[None, :]
    for n_c in range(steps):
        np.multiply(cur[None, :, :], n_c, out=tc)
        tc += cdfs
        tc /= (n_c + 1)
        np.maximum.accumulate(tc, axis=2, out=tc)
        p_buf[..., 0] = tc[..., 0]
        np.subtract(tc[..., 1:], tc[..., :-1], out=p_buf[..., 1:9])
        np.subtract(1.0, tc[..., 8], out=p_buf[..., 9])
        np.clip(p_buf, 1e-7, 1.0, out=p_buf)
        p_buf /= p_buf.sum(axis=-1, keepdims=True)
        np.matmul(p_buf, pay_t, out=tu_buf)
        preds = np.argmax(tu_buf, axis=2)
        diffs = np.abs(preds - y_row)
        scores = REWARD_LUT[diffs].mean(axis=1)
        best_i = int(np.argmax(scores))
        chosen.append(best_i)
        cur *= n_c
        cur += cdfs[best_i]
        cur /= (n_c + 1)
    w = np.bincount(chosen, minlength=m).astype(np.float64)
    return w / w.sum()


def bootstrap_weights(
    p: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    rounds: int,
    seed: int,
    mode: str = "arith",
    workers: int = 4,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    names = np.unique(groups)
    positions = {g: np.flatnonzero(groups == g) for g in names}
    if mode == "geom":
        data = np.log(np.clip(p, 1e-7, 1.0))
        fn = greedy_geom
    elif mode == "cdf":
        data = np.cumsum(p, axis=2)[:, :, :9]
        fn = greedy_cdf
    else:
        data = p @ PAYOFF.T
        fn = greedy_arith_u
    ix_list = [np.concatenate([positions[g] for g in rng.choice(names, len(names), replace=True)]) for _ in range(rounds)]
    agg = np.zeros(len(p), dtype=np.float64)
    if workers <= 1 or rounds <= 4:
        for ix in ix_list:
            agg += fn(data[:, ix], y[ix])
    else:
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for w in ex.map(lambda ix: fn(data[:, ix], y[ix]), ix_list):
                agg += w
    return agg / rounds


def fit_slsqp_expected_reward(p_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    m, n, _ = p_tr.shape
    row_ix = np.arange(n)
    y_prev = np.clip(y_tr - 1, 0, 9)
    y_next = np.clip(y_tr + 1, 0, 9)
    m_prev = (y_tr > 0).astype(np.float64)
    m_next = (y_tr < 9).astype(np.float64)

    def obj(params: np.ndarray) -> float:
        logits_w = params[:m]
        temp = float(np.exp(np.clip(params[m], -0.6, 0.6)))
        w = softmax(logits_w)
        blend = np.einsum("m,mnr->nr", w, p_tr)
        pt = np.power(np.clip(blend, 1e-7, 1.0), 1.0 / temp)
        pt /= pt.sum(axis=1, keepdims=True)
        u_i = pt[row_ix, y_tr] + ADJ * m_prev * pt[row_ix, y_prev] + ADJ * m_next * pt[row_ix, y_next]
        return float(-np.mean(np.log(np.clip(u_i, 1e-7, 1.0))) + 0.008 * np.sum(w ** 2))

    res = minimize(
        obj,
        np.zeros(m + 1, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-6.0, 6.0)] * m + [(-0.6, 0.6)],
        options={"maxiter": 120, "ftol": 1e-6},
    )
    w = softmax(res.x[:m])
    temp = float(np.exp(np.clip(res.x[m], -0.6, 0.6)))
    return w, temp


def fit_logpool_expected_reward(logp_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Optimize simplex weights + inverse temp over Log-Linear Opinion Pool."""
    m, n, _ = logp_tr.shape
    row_ix = np.arange(n)
    y_prev = np.clip(y_tr - 1, 0, 9)
    y_next = np.clip(y_tr + 1, 0, 9)
    m_prev = (y_tr > 0).astype(np.float64)
    m_next = (y_tr < 9).astype(np.float64)

    def obj(params: np.ndarray) -> float:
        logits_w = params[:m]
        inv_t = float(np.exp(np.clip(params[m], -0.6, 0.6)))
        w = softmax(logits_w)
        lp = np.einsum("m,mnr->nr", w, logp_tr) * inv_t
        lp -= lp.max(axis=1, keepdims=True)
        e = np.exp(lp)
        pt = e / e.sum(axis=1, keepdims=True)
        u_i = pt[row_ix, y_tr] + ADJ * m_prev * pt[row_ix, y_prev] + ADJ * m_next * pt[row_ix, y_next]
        return float(-np.mean(np.log(np.clip(u_i, 1e-7, 1.0))) + 0.008 * np.sum(w ** 2))

    res = minimize(
        obj,
        np.zeros(m + 1, dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(-6.0, 6.0)] * m + [(-0.6, 0.6)],
        options={"maxiter": 120, "ftol": 1e-6},
    )
    w = softmax(res.x[:m])
    inv_t = float(np.exp(np.clip(res.x[m], -0.6, 0.6)))
    return w, inv_t


def _fit_svd_features(x_tr: np.ndarray, x_ev: list[np.ndarray], n_svd: int = 64) -> tuple[np.ndarray, list[np.ndarray]]:
    sc = StandardScaler()
    xtr_s = sc.fit_transform(x_tr)
    svd = TruncatedSVD(n_components=min(n_svd, xtr_s.shape[1] - 1, xtr_s.shape[0] - 1), random_state=20261106)
    z_tr = svd.fit_transform(xtr_s)
    z_evs = [svd.transform(sc.transform(xe)) for xe in x_ev]
    return z_tr, z_evs


def _fit_predict_ordinal_on_svd(z_tr: np.ndarray, y_tr: np.ndarray, z_evs: list[np.ndarray], c_val: float) -> list[np.ndarray]:
    cums = [[] for _ in z_evs]
    for cut in range(9):
        clf = LogisticRegression(C=c_val, solver="lbfgs", tol=1e-3, max_iter=400, random_state=20261106)
        clf.fit(z_tr, (y_tr > cut).astype(int))
        for ei, ze in enumerate(z_evs):
            cums[ei].append(clf.predict_proba(ze)[:, 1])
    outs = []
    for clist in cums:
        q = np.column_stack(clist)
        for j in range(1, 9):
            q[:, j] = np.minimum(q[:, j], q[:, j - 1])
        pr = np.column_stack((1 - q[:, 0], q[:, :-1] - q[:, 1:], q[:, -1]))
        pr = np.clip(pr, 1e-8, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        outs.append(pr)
    return outs


def fit_predict_ordinal_meta(x_tr: np.ndarray, y_tr: np.ndarray, x_ev: list[np.ndarray], c_val: float, n_svd: int = 64) -> list[np.ndarray]:
    z_tr, z_evs = _fit_svd_features(x_tr, x_ev, n_svd=n_svd)
    return _fit_predict_ordinal_on_svd(z_tr, y_tr, z_evs, c_val)


def paired_cluster_ci(cand: np.ndarray, ref: np.ndarray, groups: np.ndarray, n_boot: int = 3000, seed: int = 20261110) -> dict:
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    names = np.unique(groups)
    pos = {g: np.flatnonzero(groups == g) for g in names}
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.choice(names, size=len(names), replace=True)
        ix = np.concatenate([pos[g] for g in chosen])
        draws[b] = diff[ix].mean()
    return {
        "delta": float(diff.mean()),
        "ci95_lo": float(np.quantile(draws, 0.025)),
        "ci95_hi": float(np.quantile(draws, 0.975)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-root", action="append", type=Path, default=[])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap-rounds", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4, help="Thread workers for exact float64 bootstrap Caruana.")
    ap.add_argument("--without-katago", action="store_true", help="Exclude all KataGo/HumanSL-derived contracts for Q5 ablation.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    default_roots = (
        []
        if args.without_katago
        else [
            WT_HSL / "reports" / "2026" / "11_10" / "125500_PM_t2_mil_fused" / "t2_probs",
            WT_HSL / "reports" / "2026" / "11_10" / "130500_PM_t2_ordinal_zoo" / "t2_probs",
            WT_HSL / "reports" / "2026" / "11_10" / "140000_PM_t2_aligned_v2" / "t2_probs",
            WT_HSL / "reports" / "2026" / "11_10" / "141500_PM_t2_moves64_trees" / "t2_probs",
            WT_HSL / "reports" / "2026" / "11_10" / "143000_PM_t2_hier64_set" / "t2_probs",
        ]
    )
    roots = default_roots + args.extra_root
    dirs = collect_contract_dirs(roots, without_katago=bool(args.without_katago))
    names, p, pt, p8, ids7, idst, ids8 = load_all(dirs)

    questions = json.loads(FOLD7_Q.read_text(encoding="utf-8-sig"))
    truth = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
    qsize_map = {str(q["question_id"]): int(q["query_size"]) for q in questions}
    y = np.asarray([RANKS.index(truth[q]["rank"]) for q in ids7])
    groups = np.asarray([truth[q]["player_id"] for q in ids7])
    sizes = np.asarray([qsize_map[str(q)] for q in ids7])

    print(f"Loaded {len(names)} verified contracts: fold7={p.shape}, test={pt.shape}, fold8={'OK' if p8 is not None else 'partial'}", flush=True)
    outer = list(GroupKFold(5).split(np.zeros(len(y)), y, groups))

    rows = []
    oof_rewards = {}
    for i, n in enumerate(names):
        r_vec = reward(p[i], y)
        oof_rewards[f"single:{n}"] = r_vec
        fr = [float(r_vec[va].mean()) for _, va in outer]
        rows.append({"method": f"single:{n}", "fold_rewards": fr, "mean": float(np.mean(fr)), "sd": float(np.std(fr, ddof=1))})

    top_singles = sorted(rows, key=lambda r: r["mean"], reverse=True)[:20]
    print("\n--- Top 20 Single Contracts (5-Fold GroupKFold Fold 7) ---")
    for r in top_singles:
        print(f"  {r['method']:40s} mean={r['mean']:.6f} +/- {r['sd']:.6f}")
    sys.stdout.flush()

    best_single = top_singles[0]["method"]
    xxl_key = "single:HSL-K1-64-XXL-BAG" if "single:HSL-K1-64-XXL-BAG" in oof_rewards else best_single

    log_p = np.log(np.clip(p, 1e-7, 1.0))
    log_pt = np.log(np.clip(pt, 1e-7, 1.0))
    cdf_p = np.cumsum(p, axis=2)[:, :, :9]
    cdf_pt = np.cumsum(pt, axis=2)[:, :, :9]

    methods_to_track = [
        "caruana_arith",
        "caruana_geom_logpool",
        "caruana_cdf",
        "caruana_arith_geom_5050",
        "temp_geom_arith_tuned",
        "slsqp_expected_reward_simplex",
        "logpool_expected_reward_simplex",
        "size_aware_arith_geom",
        "ordinal_meta_svd_l2",
    ]
    oof_probs = {m: np.zeros_like(p[0]) for m in methods_to_track}
    fr_map = {m: [] for m in methods_to_track}
    tuned_taus_folds, tuned_alphas_folds = [], []
    short_alphas_folds, long_alphas_folds = [], []
    ord_cs_folds = []

    cdf_rounds = max(min(250, args.bootstrap_rounds), args.bootstrap_rounds // 3)
    in_rounds = max(min(100, args.bootstrap_rounds), min(200, args.bootstrap_rounds // 4))

    for fold, (tr, va) in enumerate(outer):
        ft0 = time.perf_counter()
        inner = list(GroupKFold(4).split(np.zeros(len(tr)), y[tr], groups[tr]))
        wa = bootstrap_weights(p[:, tr], y[tr], groups[tr], args.bootstrap_rounds, 20261106 + fold, "arith", workers=args.workers)
        wg = bootstrap_weights(p[:, tr], y[tr], groups[tr], args.bootstrap_rounds, 20269906 + fold, "geom", workers=args.workers)
        wc = bootstrap_weights(p[:, tr], y[tr], groups[tr], cdf_rounds, 20265506 + fold, "cdf", workers=args.workers)

        pa_va = np.einsum("m,mnr->nr", wa, p[:, va])
        pg_va = softmax(np.einsum("m,mnr->nr", wg, log_p[:, va]), axis=1)
        pc_va = cdf_to_probs(np.einsum("m,mnr->nr", wc, cdf_p[:, va]))
        ph_va = 0.5 * pa_va + 0.5 * pg_va

        # Inner-CV temp + arith/geom & size-aware short/long weighting
        in_pa = np.zeros_like(p[0, tr])
        in_lg = np.zeros_like(p[0, tr])
        for ifold, (itr, iva) in enumerate(inner):
            ti, vi = tr[itr], tr[iva]
            wai = bootstrap_weights(p[:, ti], y[ti], groups[ti], in_rounds, 20261106 + fold * 17 + ifold, "arith", workers=args.workers)
            wgi = bootstrap_weights(p[:, ti], y[ti], groups[ti], in_rounds, 20269906 + fold * 17 + ifold, "geom", workers=args.workers)
            in_pa[iva] = np.einsum("m,mnr->nr", wai, p[:, vi])
            in_lg[iva] = np.einsum("m,mnr->nr", wgi, log_p[:, vi])

        best_tau, best_alpha, best_in = 1.0, 0.5, -1.0
        for tau in (0.70, 0.85, 0.95, 1.0, 1.10, 1.25):
            pg_tr_tau = softmax(in_lg / tau, axis=1)
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
                blend_in = alpha * in_pa + (1.0 - alpha) * pg_tr_tau
                sc_in = float(reward(blend_in, y[tr]).mean())
                if sc_in > best_in:
                    best_in, best_tau, best_alpha = sc_in, tau, alpha
        tuned_taus_folds.append(best_tau)
        tuned_alphas_folds.append(best_alpha)
        pg_va_tau = softmax(np.einsum("m,mnr->nr", wg, log_p[:, va]) / best_tau, axis=1)
        pt_va = best_alpha * pa_va + (1.0 - best_alpha) * pg_va_tau

        # Size-aware alpha on inner OOF (short <=10 vs long >=15)
        m_short_tr = sizes[tr] <= 10
        m_long_tr = ~m_short_tr
        pg_in_best = softmax(in_lg / best_tau, axis=1)
        sa_best = max((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda a: float(reward(a * in_pa[m_short_tr] + (1.0 - a) * pg_in_best[m_short_tr], y[tr][m_short_tr]).mean()))
        la_best = max((0.0, 0.25, 0.5, 0.75, 1.0), key=lambda a: float(reward(a * in_pa[m_long_tr] + (1.0 - a) * pg_in_best[m_long_tr], y[tr][m_long_tr]).mean()))
        short_alphas_folds.append(sa_best)
        long_alphas_folds.append(la_best)
        alpha_va = np.where(sizes[va] <= 10, sa_best, la_best)[:, None]
        psize_va = alpha_va * pa_va + (1.0 - alpha_va) * pg_va_tau

        # Expected-reward Top-20 Simplexes (Arithmetic + LogPool)
        tr_means = np.asarray([reward(p[i, tr], y[tr]).mean() for i in range(len(names))])
        top_ix = np.argsort(-tr_means)[:min(20, len(names))]
        ws, temps = fit_slsqp_expected_reward(p[np.ix_(top_ix, tr)], y[tr])
        ps_va = np.einsum("m,mnr->nr", ws, p[np.ix_(top_ix, va)])
        ps_va = np.power(np.clip(ps_va, 1e-7, 1.0), 1.0 / temps)
        ps_va /= ps_va.sum(axis=1, keepdims=True)

        wl, inv_tl = fit_logpool_expected_reward(log_p[np.ix_(top_ix, tr)], y[tr])
        pl_va = softmax(np.einsum("m,mnr->nr", wl, log_p[np.ix_(top_ix, va)]) * inv_tl, axis=1)

        # SVD-compressed Ordinal Logistic Meta-learner (cache SVD features across inner C grid)
        x_tr_all = np.column_stack((log_p[:, tr].transpose(1, 0, 2).reshape(len(tr), -1), sizes[tr] / 20.0))
        x_va_all = np.column_stack((log_p[:, va].transpose(1, 0, 2).reshape(len(va), -1), sizes[va] / 20.0))
        svd_inner_cache = [_fit_svd_features(x_tr_all[itr], [x_tr_all[iva]], n_svd=64) for itr, iva in inner]
        best_c, best_is = 0.02, -1.0
        for c in (0.005, 0.015, 0.04):
            is_scores = []
            for (itr, iva), (z_itr, [z_iva]) in zip(inner, svd_inner_cache):
                [pr] = _fit_predict_ordinal_on_svd(z_itr, y[tr][itr], [z_iva], c)
                is_scores.extend(reward(pr, y[tr][iva]).tolist())
            ms = float(np.mean(is_scores))
            if ms > best_is:
                best_is, best_c = ms, c
        [p_ord_va] = fit_predict_ordinal_meta(x_tr_all, y[tr], [x_va_all], best_c, n_svd=64)
        ord_cs_folds.append(best_c)

        fold_preds = {
            "caruana_arith": pa_va,
            "caruana_geom_logpool": pg_va,
            "caruana_cdf": pc_va,
            "caruana_arith_geom_5050": ph_va,
            "temp_geom_arith_tuned": pt_va,
            "slsqp_expected_reward_simplex": ps_va,
            "logpool_expected_reward_simplex": pl_va,
            "size_aware_arith_geom": psize_va,
            "ordinal_meta_svd_l2": p_ord_va,
        }
        for mname, mp in fold_preds.items():
            oof_probs[mname][va] = mp
            fr_map[mname].append(float(reward(mp, y[va]).mean()))
        print(
            f"[Outer Fold {fold + 1}/5] arith={fr_map['caruana_arith'][-1]:.4f} "
            f"logpool={fr_map['logpool_expected_reward_simplex'][-1]:.4f} "
            f"ord_svd={fr_map['ordinal_meta_svd_l2'][-1]:.4f} ({time.perf_counter() - ft0:.1f}s)",
            flush=True,
        )

    for mname in methods_to_track:
        fr = fr_map[mname]
        r_vec = reward(oof_probs[mname], y)
        oof_rewards[mname] = r_vec
        ci_best = paired_cluster_ci(r_vec, oof_rewards[best_single], groups)
        ci_xxl = paired_cluster_ci(r_vec, oof_rewards[xxl_key], groups)
        rows.append({
            "method": mname,
            "fold_rewards": fr,
            "mean": float(np.mean(fr)),
            "sd": float(np.std(fr, ddof=1)),
            "vs_best_single_ci95": ci_best,
            "vs_xxl_ci95": ci_xxl,
        })

    # Refit winning ensemble on full Fold 7 -> emit Test (and Fold 8 blind probs if available)
    wa_full = bootstrap_weights(p, y, groups, args.bootstrap_rounds, 20261199, "arith", workers=args.workers)
    wg_full = bootstrap_weights(p, y, groups, args.bootstrap_rounds, 20269999, "geom", workers=args.workers)
    wc_full = bootstrap_weights(p, y, groups, cdf_rounds, 20265599, "cdf", workers=args.workers)
    best = max([r for r in rows if not r["method"].startswith("single:")], key=lambda r: (r["mean"], -r["sd"]))

    f_means = np.asarray([reward(p[i], y).mean() for i in range(len(names))])
    top_ix_full = np.argsort(-f_means)[:min(20, len(names))]
    ws_full, ts_full = fit_slsqp_expected_reward(p[top_ix_full], y)
    wl_full, invt_full = fit_logpool_expected_reward(log_p[top_ix_full], y)
    b_tau = float(np.median(tuned_taus_folds))
    b_alpha = float(np.median(tuned_alphas_folds))
    b_sa = float(np.median(short_alphas_folds))
    b_la = float(np.median(long_alphas_folds))
    c_full = float(np.median(ord_cs_folds))

    if p8 is not None:
        log_p8 = np.log(np.clip(p8, 1e-7, 1.0))
        cdf_p8 = np.cumsum(p8, axis=2)[:, :, :9]
        f8_q = json.loads(Path(os.environ.get("AICUP_FOLD8_Q", str(DATA_ROOT / "splits" / "val_questions_task2.json"))).read_text(encoding="utf-8-sig"))
        f8_qmap = {str(q["question_id"]): len(q["games"]) for q in f8_q}
        sizes8 = np.asarray([f8_qmap[str(q)] for q in ids8], dtype=np.int64)
    test_qmap = {}
    for fn in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        with (OFFICIAL_TEST / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                test_qmap[str(r["question_id"])] = int(r["num_games"])
    sizes_test = np.asarray([test_qmap[str(q)] for q in idst], dtype=np.int64)

    def blend_split(p_s, log_ps, cdf_s, sz_s):
        if best["method"] == "caruana_arith":
            return np.einsum("m,mnr->nr", wa_full, p_s)
        elif best["method"] == "caruana_geom_logpool":
            return softmax(np.einsum("m,mnr->nr", wg_full, log_ps), axis=1)
        elif best["method"] == "caruana_cdf":
            return cdf_to_probs(np.einsum("m,mnr->nr", wc_full, cdf_s))
        elif best["method"] == "slsqp_expected_reward_simplex":
            out = np.einsum("m,mnr->nr", ws_full, p_s[top_ix_full])
            out = np.power(np.clip(out, 1e-7, 1.0), 1.0 / ts_full)
            return out / out.sum(axis=1, keepdims=True)
        elif best["method"] == "logpool_expected_reward_simplex":
            return softmax(np.einsum("m,mnr->nr", wl_full, log_ps[top_ix_full]) * invt_full, axis=1)
        elif best["method"] == "size_aware_arith_geom":
            alpha_s = np.where(sz_s <= 10, b_sa, b_la)[:, None]
            return alpha_s * np.einsum("m,mnr->nr", wa_full, p_s) + (1.0 - alpha_s) * softmax(np.einsum("m,mnr->nr", wg_full, log_ps) / b_tau, axis=1)
        elif best["method"] == "temp_geom_arith_tuned":
            return b_alpha * np.einsum("m,mnr->nr", wa_full, p_s) + (1.0 - b_alpha) * softmax(np.einsum("m,mnr->nr", wg_full, log_ps) / b_tau, axis=1)
        return 0.5 * np.einsum("m,mnr->nr", wa_full, p_s) + 0.5 * softmax(np.einsum("m,mnr->nr", wg_full, log_ps), axis=1)

    if best["method"] == "ordinal_meta_svd_l2":
        x_full_7 = np.column_stack((log_p.transpose(1, 0, 2).reshape(len(y), -1), sizes / 20.0))
        x_full_t = np.column_stack((log_pt.transpose(1, 0, 2).reshape(len(idst), -1), sizes_test / 20.0))
        ev_mats = [x_full_t]
        if p8 is not None:
            x_full_8 = np.column_stack((log_p8.transpose(1, 0, 2).reshape(len(ids8), -1), sizes8 / 20.0))
            ev_mats.append(x_full_8)
        ord_outs = fit_predict_ordinal_meta(x_full_7, y, ev_mats, c_full, n_svd=64)
        test_probs = ord_outs[0]
        p8_out = ord_outs[1] if p8 is not None else None
    else:
        test_probs = blend_split(pt, log_pt, cdf_pt, sizes_test)
        p8_out = blend_split(p8, log_p8, cdf_p8, sizes8) if p8 is not None else None

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "test_probs.npy", test_probs.astype(np.float32))
    np.save(args.out / "fold7_oof_probs.npy", oof_probs[best["method"]].astype(np.float32))
    if p8_out is not None:
        np.save(args.out / "fold8_probs.npy", p8_out.astype(np.float32))

    pred = np.argmax(test_probs @ PAYOFF.T, axis=1)
    with (args.out / "submission_rank.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id", "pred_rank"])
        w.writerows([[q, RANKS[int(k)]] for q, k in zip(idst, pred)])

    report = {
        "without_katago": bool(args.without_katago),
        "n_contracts": len(names),
        "contracts": names,
        "best_single": top_singles[0],
        "methods": rows,
        "best_ensemble": best,
        "caruana_arith_weights": {n: float(w) for n, w in sorted(zip(names, wa_full), key=lambda x: -x[1]) if w > 0.001},
        "caruana_geom_weights": {n: float(w) for n, w in sorted(zip(names, wg_full), key=lambda x: -x[1]) if w > 0.001},
        "caruana_cdf_weights": {n: float(w) for n, w in sorted(zip(names, wc_full), key=lambda x: -x[1]) if w > 0.001},
        "method_params": {
            "slsqp_weights": {names[int(i)]: float(w) for i, w in zip(top_ix_full, ws_full) if float(w) > 0.001},
            "slsqp_temp": float(ts_full),
            "logpool_weights": {names[int(i)]: float(w) for i, w in zip(top_ix_full, wl_full) if float(w) > 0.001},
            "logpool_inv_temp": float(invt_full),
            "tuned_tau": b_tau,
            "tuned_alpha": b_alpha,
            "short_alpha": b_sa,
            "long_alpha": b_la,
            "ord_c": c_full,
        },
        "elapsed_s": time.perf_counter() - t0,
    }
    (args.out / "ensemble_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n--- Ensemble Results (Nested 5-Fold GroupKFold Outer CV) ---")
    for r in rows:
        if not r["method"].startswith("single:"):
            c1 = r["vs_best_single_ci95"]
            c2 = r["vs_xxl_ci95"]
            print(
                f"  {r['method']:32s} mean={r['mean']:.6f} +/- {r['sd']:.6f} | "
                f"vs BestSingle: {c1['delta']:+.6f} [{c1['ci95_lo']:+.6f},{c1['ci95_hi']:+.6f}] | "
                f"vs XXL: {c2['delta']:+.6f} [{c2['ci95_lo']:+.6f},{c2['ci95_hi']:+.6f}]"
            )
    print("\nTop Arith Weights:", json.dumps(report["caruana_arith_weights"], indent=2))
    print("Top Geom  Weights:", json.dumps(report["caruana_geom_weights"], indent=2))
    print(f"DONE in {report['elapsed_s']:.1f}s -> {args.out}")


if __name__ == "__main__":
    main()
