"""Train B28-KATAGO Blunder/Cross-KL Contracts (`B28-KATAGO-SOLO-XGB`, `B28-KATAGO-FUSED-XGB`, `B28-KATAGO-FUSED-LGBM`, `B28-KATAGO-SETMIL`).

Consumes strictly:
  - pm_b28_blunder_kl_v1.npz (`tr_b28`, `inf_b28`, 64-dim blunder/scoreLead/AI-regret/cross-KL features)
  - pm_unified_game_cache_v2.npz & pm_aligned_m6_cache_v3.npz (Q13 canonical HSL3 + M6 v3)
Fits strictly on Folds 0-6 with OOB temperature calibration and emits under:
  reports/2026/11_11/180000_PM_t2_b28_blunder_kl/t2_probs/
Named `B28-KATAGO-*` so `pm_nested_ensemble_judge_v2.py --without-katago` excludes them cleanly for Q5 ablation.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

WT_HSL = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
sys.path.insert(0, str(WT_HSL))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import g5_hsl_eval as ev
from tools import g5_hsl_round4_contracts as rc
from tools.pm_train_aligned_models import (
    GameSetTransformerMIL,
    OrdinalEMDUnimodalLoss,
    SEEDS5,
    SEEDS10,
    TRUTH_PATH,
    apply_temp_probs,
    cum_to_probs_cond,
    cum_to_probs_uncond,
    decode_expected_reward,
    enrich_per_game_v3,
    extract_raw_skip_v3,
    fit_scalar_temp_on_oob,
    score_reward,
)

CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
B28_NPZ = CACHE_DIR / "pm_b28_blunder_kl_v1.npz"
GAME_V2 = CACHE_DIR / "pm_unified_game_cache_v2.npz"
ALIGNED_V3 = CACHE_DIR / "pm_aligned_m6_cache_v3.npz"
OUT_ROOT = WT_HSL / "reports" / "2026" / "11_11" / "180000_PM_t2_b28_blunder_kl" / "t2_probs"
RANKS = ev.RANKS


def aggregate_q_clean(g_feats: np.ndarray, hd_vec: np.ndarray) -> np.ndarray:
    clean = np.flatnonzero(hd_vec <= 1)
    use = g_feats[clean] if len(clean) else g_feats
    mu = np.mean(use, axis=0)
    sd = np.std(use, axis=0) if len(use) > 1 else np.zeros_like(mu)
    q25 = np.quantile(use, 0.25, axis=0)
    q75 = np.quantile(use, 0.75, axis=0)
    meta = np.asarray([len(g_feats) / 20.0, len(use) / 20.0, float(np.mean(hd_vec == 1))], dtype=np.float32)
    return np.concatenate([mu, sd, q25, q75, meta]).astype(np.float32)


def emit_contract(out_root: Path, name: str, p7: np.ndarray, p8: np.ndarray, pt: np.ndarray, ids: dict, y7: np.ndarray, meta: dict) -> float:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    for arr, sp in [(p7, "fold7"), (p8, "fold8"), (pt, "test")]:
        arr = np.clip(arr, 1e-7, 1.0)
        arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
        np.save(folder / f"{sp}_probs.npy", arr, allow_pickle=False)
        with (folder / f"{sp}_ids.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["question_id"])
            for qid in ids[sp]:
                w.writerow([qid])
    r = float(score_reward(decode_expected_reward(np.load(folder / "fold7_probs.npy")), y7).mean())
    man = {"name": name, "katago_derived": True, "fit_folds": list(range(7)), "fold9_read": False, "fold8_scored": False, "fold7_reward": r, **meta}
    (folder / "contract_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(f"      ==> {name}: Fold7={r:.6f}", flush=True)
    return r


def smoke_cpu():
    rng = np.random.default_rng(7)
    gf = rng.normal(size=(10, 64)).astype(np.float32)
    hd = np.array([0, 0, 1, 2, 0, 1, 0, 0, 1, 0], dtype=np.int8)
    vec = aggregate_q_clean(gf, hd)
    assert vec.shape == (64 * 4 + 3,) and np.isfinite(vec).all()
    print("B28 MODELS SMOKE-CPU PASS: aggregation & shapes verified.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    if args.smoke_cpu:
        smoke_cpu()
        return 0

    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA GPU（AGENTS.md 最高規範：禁止 CPU 訓練，不得退回 CPU）")
    device = torch.device("cuda")
    b28 = np.load(B28_NPZ, allow_pickle=False)
    d = np.load(GAME_V2, allow_pickle=False)
    a = np.load(ALIGNED_V3, allow_pickle=False)
    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
    if np.any((tr_fold < 0) | (tr_fold > 6)):
        raise RuntimeError("Train fold out of 0..6 range!")

    tr_b28, inf_b28 = b28["tr_b28"].astype(np.float32), b28["inf_b28"].astype(np.float32)
    tr_hd, inf_hd = a["tr_hd"].astype(np.int8), a["inf_hd"].astype(np.int8)
    tr_hsl_rich = enrich_per_game_v3(d["tr_hsl"], a["tr_m6_v2"], tr_hd, a["tr_is_black"])
    inf_hsl_rich = enrich_per_game_v3(d["inf_hsl"], a["inf_m6_v2"], inf_hd, a["inf_is_black"])

    # Solo feature matrix (b28 + M6 + meta, zero b18 HSL!) vs Fused feature matrix (b28 + full HSL3 + M6)
    tr_solo_g = np.concatenate([tr_b28, a["tr_m6_v2"], a["tr_is_black"][:, None], (tr_hd == 1).astype(np.float32)[:, None]], axis=1).astype(np.float32)
    inf_solo_g = np.concatenate([inf_b28, a["inf_m6_v2"], a["inf_is_black"][:, None], (inf_hd == 1).astype(np.float32)[:, None]], axis=1).astype(np.float32)
    tr_fused_g = np.concatenate([tr_hsl_rich, tr_b28], axis=1).astype(np.float32)
    inf_fused_g = np.concatenate([inf_hsl_rich, inf_b28], axis=1).astype(np.float32)

    ids = {sp: rc.ids_from_contract(sp) for sp in ("fold7", "fold8", "test")}
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    y7 = np.asarray([RANKS.index(truth[q]["rank"]) for q in ids["fold7"]], dtype=np.int32)

    inf_grouped = defaultdict(list)
    for i in range(len(d["inf_split"])):
        inf_grouped[(str(d["inf_split"][i]), str(d["inf_qid"][i]))].append(i)

    grouped = defaultdict(list)
    player_games = defaultdict(list)
    player_rank = {}
    for i in range(len(tr_fold)):
        pid = str(tr_pid[i])
        grouped[(int(tr_fold[i]), int(tr_rank[i]), pid)].append((str(tr_gid[i]), i))
        player_games[pid].append((str(tr_gid[i]), i))
        player_rank[pid] = int(tr_rank[i])

    def build_q_mats(tr_feat, inf_feat):
        xl, yl, pl = [], [], []
        for (fld, rk, pid), items in sorted(grouped.items()):
            items.sort(key=lambda x: x[0])
            seed = 20261105 + fld * 1009 + rk * 97 + int(pid[:6], 16)
            ord_ix = [items[int(ix)][1] for ix in np.random.default_rng(seed).permutation(len(items))]
            for qs in (5, 10, 15, 20):
                if len(ord_ix) < qs:
                    continue
                sel = np.asarray(ord_ix[:qs], dtype=np.int64)
                xl.append(aggregate_q_clean(tr_feat[sel], tr_hd[sel]))
                yl.append(rk); pl.append(pid)

        def build_inf(sp_ids, sp_n):
            rows = []
            for qid in sp_ids:
                act = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if sp_n == "test" else sp_n
                ix = np.asarray(inf_grouped[(act, str(qid))], dtype=np.int64)
                rows.append(aggregate_q_clean(inf_feat[ix], inf_hd[ix]))
            return np.stack(rows)

        return np.stack(xl), np.asarray(yl, dtype=np.int32), pl, build_inf(ids["fold7"], "fold7_shared"), build_inf(ids["fold8"], "fold8"), build_inf(ids["test"], "test")

    def run_bagged_trees(name: str, X_tr, y_tr, pid_l, X7, X8, Xt, kind: str):
        by_p = defaultdict(list)
        for i, p in enumerate(pid_l):
            by_p[p].append(i)
        pls = sorted(by_p)
        pmap = {p: np.asarray(by_p[p], dtype=np.int64) for p in pls}
        p7s, p8s, pts, ops, oys = [], [], [], [], []
        for s in SEEDS5:
            rng = np.random.default_rng(s + 333)
            boot = rng.choice(pls, size=len(pls), replace=True)
            inb = set(boot.tolist())
            ix = np.concatenate([pmap[p] for p in boot])
            oob = np.concatenate([pmap[p] for p in pls if p not in inb])
            Xb, yb, Xo, yo = X_tr[ix], y_tr[ix], X_tr[oob], y_tr[oob]
            co, c7, c8, ct = [], [], [], []
            for k in range(9):
                if kind == "lgbm":
                    clf = lgb.LGBMClassifier(
                        objective="binary", n_estimators=280, learning_rate=0.032,
                        num_leaves=23, min_child_samples=25, colsample_bytree=0.45,
                        subsample=0.80, subsample_freq=1, reg_alpha=1.0, reg_lambda=4.0,
                        n_jobs=4, random_state=s + k, verbosity=-1,
                    )
                    clf.fit(Xb, (yb > k).astype(np.int32))
                elif kind == "corn_xgb":
                    m_ge = yb >= k
                    clf = xgb.XGBClassifier(
                        objective="binary:logistic", n_estimators=290, learning_rate=0.030,
                        max_depth=(5 if k < 7 else 4), min_child_weight=max(4, 10 - k // 2),
                        colsample_bytree=0.45, subsample=0.80, reg_alpha=1.0, reg_lambda=4.0,
                        tree_method="hist", device=device.type, random_state=s + k,
                    )
                    clf.fit(Xb[m_ge], (yb[m_ge] > k).astype(np.int32))
                else:
                    clf = xgb.XGBClassifier(
                        objective="binary:logistic", n_estimators=320, learning_rate=0.028,
                        max_depth=5, min_child_weight=10, colsample_bytree=0.45,
                        subsample=0.80, reg_alpha=1.0, reg_lambda=4.0,
                        tree_method="hist", device=device.type, random_state=s + k,
                    )
                    clf.fit(Xb, (yb > k).astype(np.int32))
                co.append(clf.predict_proba(Xo)[:, 1]); c7.append(clf.predict_proba(X7)[:, 1])
                c8.append(clf.predict_proba(X8)[:, 1]); ct.append(clf.predict_proba(Xt)[:, 1])
            fn = cum_to_probs_cond if kind == "corn_xgb" else cum_to_probs_uncond
            ops.append(fn(co)); oys.append(yo)
            p7s.append(fn(c7)); p8s.append(fn(c8)); pts.append(fn(ct))
        tau = fit_scalar_temp_on_oob(np.concatenate(ops), np.concatenate(oys))
        emit_contract(
            args.out_root, name,
            apply_temp_probs(np.mean(p7s, axis=0), tau),
            apply_temp_probs(np.mean(p8s, axis=0), tau),
            apply_temp_probs(np.mean(pts, axis=0), tau),
            ids, y7, {"model": f"B28-KATAGO {kind}", "tau": tau, "feats": int(X_tr.shape[1])},
        )

    print("[b28 1/3] Training B28-KATAGO-SOLO-XGB (b28 + M6 only)...", flush=True)
    Xs, ys, ps, X7s, X8s, Xts = build_q_mats(tr_solo_g, inf_solo_g)
    run_bagged_trees("B28-KATAGO-SOLO-XGB", Xs, ys, ps, X7s, X8s, Xts, "corn_xgb")
    del Xs, X7s, X8s, Xts; gc.collect()

    print("[b28 2/3] Training B28-KATAGO-FUSED-{XGB,LGBM} (b28 + HSL3 + M6)...", flush=True)
    Xf, yf, pf, X7f, X8f, Xtf = build_q_mats(tr_fused_g, inf_fused_g)
    run_bagged_trees("B28-KATAGO-FUSED-XGB", Xf, yf, pf, X7f, X8f, Xtf, "corn_xgb")
    run_bagged_trees("B28-KATAGO-FUSED-LGBM", Xf, yf, pf, X7f, X8f, Xtf, "lgbm")
    del Xf, X7f, X8f, Xtf; gc.collect()

    print("[b28 3/3] Training B28-KATAGO-SETMIL on GPU...", flush=True)
    sc = StandardScaler()
    tr_fn = sc.fit_transform(tr_fused_g).astype(np.float32)
    inf_fn = sc.transform(inf_fused_g).astype(np.float32)
    tr_sk = np.concatenate([extract_raw_skip_v3(tr_fn[:, :tr_hsl_rich.shape[1]]), tr_fn[:, tr_hsl_rich.shape[1]:][:, :24]], axis=1).astype(np.float32)
    inf_sk = np.concatenate([extract_raw_skip_v3(inf_fn[:, :tr_hsl_rich.shape[1]]), inf_fn[:, tr_hsl_rich.shape[1]:][:, :24]], axis=1).astype(np.float32)

    elig = [p for p, gl in sorted(player_games.items()) if len(gl) >= 5]
    p2e = {p: i for i, p in enumerate(elig)}
    oob_x = np.zeros((len(elig), 20, tr_fn.shape[1]), dtype=np.float32)
    oob_s = np.zeros((len(elig), 20, tr_sk.shape[1]), dtype=np.float32)
    oob_m = np.zeros((len(elig), 20), dtype=np.float32)
    oob_y = np.asarray([player_rank[p] for p in elig], dtype=np.int64)
    for pi, p in enumerate(elig):
        gids = np.asarray([ix for _, ix in sorted(player_games[p], key=lambda z: z[0])], dtype=np.int64)
        k = min([5, 10, 15, 20][pi % 4], len(gids))
        sel = np.random.default_rng(20261150 + pi).choice(gids, size=k, replace=False)
        oob_x[pi, :k] = tr_fn[sel]; oob_s[pi, :k] = tr_sk[sel]
        cl = tr_hd[sel] <= 1
        oob_m[pi, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0

    def pack_i(qlist, sp_n):
        mat = np.zeros((len(qlist), 20, inf_fn.shape[1]), dtype=np.float32)
        sk = np.zeros((len(qlist), 20, inf_sk.shape[1]), dtype=np.float32)
        mk = np.zeros((len(qlist), 20), dtype=np.float32)
        for i, qid in enumerate(qlist):
            act = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped) if sp_n == "test" else sp_n
            ix = np.asarray(inf_grouped[(act, str(qid))], dtype=np.int64)[:20]
            k = len(ix)
            mat[i, :k] = inf_fn[ix]; sk[i, :k] = inf_sk[ix]
            cl = inf_hd[ix] <= 1
            mk[i, :k] = cl.astype(np.float32) if bool(cl.any()) else 1.0
        return torch.from_numpy(mat).to(device), torch.from_numpy(sk).to(device), torch.from_numpy(mk).to(device)

    X7_g, S7_g, M7_g = pack_i(ids["fold7"], "fold7_shared")
    X8_g, S8_g, M8_g = pack_i(ids["fold8"], "fold8")
    Xt_g, St_g, Mt_g = pack_i(ids["test"], "test")
    tr_ft = torch.from_numpy(tr_fn).to(device)
    tr_st = torch.from_numpy(tr_sk).to(device)

    p7s, p8s, pts, oob_ps, oob_ys = [], [], [], [], []
    for seed in SEEDS10:
        rng = np.random.default_rng(seed + 1700)
        torch.manual_seed(seed + 1700)
        boot = rng.choice(elig, size=len(elig), replace=True)
        inb = set(boot.tolist())
        oix = [p2e[p] for p in elig if p not in inb]
        ox, os_, om, oy = torch.from_numpy(oob_x[oix]).to(device), torch.from_numpy(oob_s[oix]).to(device), torch.from_numpy(oob_m[oix]).to(device), oob_y[oix]
        net = GameSetTransformerMIL(game_dim=tr_fn.shape[1], skip_dim=tr_sk.shape[1], d_model=160, out_dim=10).to(device)
        ema = copy.deepcopy(net)
        crit = OrdinalEMDUnimodalLoss(sigma=0.70, alpha_emd=2.0, beta_rew=1.0, gamma_uni=0.75).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=8e-4, weight_decay=3e-4)
        ep_n = 46
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ep_n, eta_min=2e-5)
        pool_d = [(np.asarray([ix for _, ix in player_games[p]], dtype=np.int64), player_rank[p]) for p in boot]
        best_o, best_st = -1.0, None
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
                loss = crit(net(tr_ft[torch.from_numpy(gm).to(device)], tr_st[torch.from_numpy(gm).to(device)], torch.from_numpy(mm).to(device)), torch.from_numpy(ya).to(device))
                loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
                dec = 0.99 if ep >= 6 else 0.0
                with torch.no_grad():
                    for pe, pc in zip(ema.parameters(), net.parameters()):
                        pe.data.mul_(dec).add_(pc.data, alpha=1.0 - dec)
                    for be, bc in zip(ema.buffers(), net.buffers()):
                        be.copy_(bc)
            sch.step()
            if ep >= 20 and ((ep + 1) % 3 == 0 or ep == ep_n - 1):
                ema.eval()
                with torch.no_grad():
                    po = torch.softmax(ema(ox, os_, om), dim=1).cpu().numpy()
                so = float(score_reward(decode_expected_reward(po), oy).mean())
                if so > best_o:
                    best_o = so
                    best_st = {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
        if best_st is not None:
            ema.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        ema.eval()
        with torch.no_grad():
            oob_ps.append(torch.softmax(ema(ox, os_, om), dim=1).cpu().numpy()); oob_ys.append(oy)
            p7s.append(torch.softmax(ema(X7_g, S7_g, M7_g), dim=1).cpu().numpy())
            p8s.append(torch.softmax(ema(X8_g, S8_g, M8_g), dim=1).cpu().numpy())
            pts.append(torch.softmax(ema(Xt_g, St_g, Mt_g), dim=1).cpu().numpy())

    tau_s = fit_scalar_temp_on_oob(np.concatenate(oob_ps), np.concatenate(oob_ys))
    emit_contract(
        args.out_root, "B28-KATAGO-SETMIL",
        apply_temp_probs(np.mean(p7s, axis=0), tau_s),
        apply_temp_probs(np.mean(p8s, axis=0), tau_s),
        apply_temp_probs(np.mean(pts, axis=0), tau_s),
        ids, y7, {"model": "B28+HSL3 SetTransformerMIL", "tau": tau_s, "seeds": list(SEEDS10)},
    )
    print(f"DONE B28 MODELS in {time.perf_counter()-t0:.1f}s -> {args.out_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
