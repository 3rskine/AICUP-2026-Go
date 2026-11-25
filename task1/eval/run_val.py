"""在驗證池上比較後處理。指標：官方 reward（top-5 指數遞減）＋ top1、by_k。

用法：python run_val.py --ckpt <pt> --pools <DATA_ROOT>/t1_val --out <dir>
NN 分數與 run_t1_infer.py 相同組合（無符號／NCD）：0.70*(0.65 cent+0.35 samec)+0.30*(0.65 g2g+0.35 g2g_col)。
"""
from __future__ import annotations

import argparse, importlib.util, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
B = Path(os.environ.get("T1_INFER_BUNDLE", "<WORKSPACE>/t1_work/t1_infer_bundle"))
L1 = B / "l1"
sys.path[:0] = [str(HERE), str(L1), str(L1 / "tools")]
import postproc as pp  # noqa: E402


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s)
    sys.modules[name] = m; s.loader.exec_module(m); return m


def slices(owner):
    idx = np.flatnonzero(np.diff(np.r_[-1, owner]))
    ends = np.r_[idx[1:], len(owner)]
    return np.stack([idx, ends], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--pools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    os.environ["L1_DIR"] = str(L1)
    scorer = load("scorer_v", B / "score_ext50_ncd_tuning.py")
    os.environ["L1_DIR"] = str(L1)
    metric = load("metric_v", L1 / "l1_gpu_metric.py")
    with np.load(L1 / "nn_cache" / "train_compact.npz") as tr:
        mu, sd = tr["s72_mean"], tr["s72_std"]
    dev = torch.device("cuda")
    model = metric.GoPlayerNet(mu, sd, emb_dim=384).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval()
    rows = []
    for pf in sorted(a.pools.glob("val_pool*.npz")):
        z = dict(np.load(pf))
        comp = {k: z[k] for k in z if k[:2] in ("q_", "c_")}
        comp["q_slices"], comp["c_slices"] = slices(z["q_owner"]), slices(z["c_owner"])
        comp["q_colors"] = (z["q_meta"][:, 0] > 0.5).astype(np.int64)
        comp["c_colors"] = (z["c_meta"][:, 0] > 0.5).astype(np.int64)
        cache = a.out / f"{pf.stem}_emb.npz"
        if cache.is_file():
            e = np.load(cache); qzb, czb, qzc, czc = e["qzb"], e["czb"], e["qzc"], e["czc"]
        else:
            with torch.no_grad():
                qzb, czb, qzc, czc = scorer.extract_embeddings_dim(model, comp, dev, n_tta=8, emb_dim=384)
            np.savez(cache, qzb=qzb, czb=czb, qzc=qzc, czc=czc)
        truth, sizes = z["truth"], z["q_K"].astype(int)

        def nn_score(qb, cb, qc, cc):
            nv = metric.score_neural_pool(qb, cb, qc, cc, comp)
            return 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])

        def cents(x, sl):
            c = np.stack([x[s:e].mean(0) for s, e in sl]); return c / np.linalg.norm(c, axis=1, keepdims=True)

        variants = {"raw": (qzb, czb, qzc, czc)}
        for al in (0.25, 0.5):
            m1, W1 = pp.whiten_fit(czb, al); m2, W2 = pp.whiten_fit(czc, al)
            variants[f"wh{al}"] = (pp.whiten_apply(qzb, m1, W1), pp.whiten_apply(czb, m1, W1),
                                   pp.whiten_apply(qzc, m2, W2), pp.whiten_apply(czc, m2, W2))
        def nrm(x): return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        mb, mc = czb.mean(0), czc.mean(0)  # 池均值中心化（只用候選參考盤估計）
        variants["center"] = (nrm(qzb - mb), nrm(czb - mb), nrm(qzc - mc), nrm(czc - mc))
        for vn, (qb, cb, qc, cc) in variants.items():
            S = nn_score(qb, cb, qc, cc)
            qe, ce = cents(qb, comp["q_slices"]), cents(cb, comp["c_slices"])
            posts = {"none": S, "csls20": pp.csls(S, 20), "asnorm20": pp.asnorm(S, 20), "asnorm50": pp.asnorm(S, 50),
                     "asnorm100": pp.asnorm(S, 100), "dsl5": pp.dsl(S, 5.0), "dsl10": pp.dsl(S, 10.0)}
            if vn not in ("raw", "center"):
                continue
            for t in (2.0, 3.0, 5.0):
                posts[f"csls20>dsl{t:g}"] = pp.dsl(pp.csls(S, 20), t)
            for t in (2.0, 3.0):
                posts[f"dsl{t:g}"] = pp.dsl(S, t)
            for base_n in ("csls20", "dsl5", "dsl3"):
                if base_n in posts:
                    posts[base_n + "+hung"] = pp.hungarian_boost(posts[base_n])
            if False:
                for k1, lam in ((20, 0.3), (20, 0.5), (10, 0.3)):
                    posts[f"csls20+krecip{k1}_{lam}"] = pp.krecip(pp.csls(S, 20), qe @ qe.T, ce @ ce.T, k1=k1, lam=lam)
            for pn, M in posts.items():
                r = load_eval(M, truth, sizes)
                rows.append({"pool": pf.stem, "emb": vn, "post": pn, **r})
                print(json.dumps(rows[-1]), flush=True)
    (a.out / "val_results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    summarize(rows, a.out)


REWARD = np.exp(-np.arange(5))


def load_eval(M, truth, sizes):
    rk = np.argsort(-M, axis=1, kind="stable")[:, :5]
    hits = rk == truth[:, None]
    rew = (hits * REWARD).sum(1)
    return {"reward": float(rew.mean()), "top1": float(hits[:, 0].mean()), "distinct_top1": int(len(set(rk[:, 0]))),
            "by_k": {int(k): float(rew[sizes == k].mean()) for k in (1, 2, 3, 5)}}


def summarize(rows, out):
    base = {r["pool"]: r["reward"] for r in rows if r["emb"] == "raw" and r["post"] == "csls20"}
    agg = {}
    for r in rows:
        agg.setdefault((r["emb"], r["post"]), []).append(r["reward"] - base[r["pool"]])
    lines = ["| emb | post | 平均 Δreward | 最差池 Δ | 每池都不輸 |", "|---|---|---|---|---|"]
    for (e, p), d in sorted(agg.items(), key=lambda x: -np.mean(x[1])):
        lines.append(f"| {e} | {p} | {np.mean(d):+.4f} | {min(d):+.4f} | {'是' if min(d) >= 0 else '否'} |")
    (out / "val_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
