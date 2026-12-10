"""每池 600 候選 × 10 盤的判別器（官方 Q15 允許使用候選標籤），在驗證池上測。

- slda：類內協方差 S_W（候選 10 盤減各自中心）＋縮減 → 白化後以 centroid cosine 計分。
- logreg：GPU 上訓練 600 類 L2 邏輯迴歸（輸入 [z_base, z_col]），題目分數 = 各盤 log 機率平均。
與基準（centroid cosine → CSLS20）單獨比，也以 row_z 加權混合。
"""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import postproc as pp  # noqa: E402
from run_val import load_eval, slices  # noqa: E402


def cent(x, sl):
    c = np.stack([x[s:t].mean(0) for s, t in sl]); return c / np.linalg.norm(c, axis=1, keepdims=True)


def slda_score(qz, cz, qsl, csl, lam):
    mu = np.stack([cz[s:t].mean(0) for s, t in csl])
    own = np.concatenate([np.full(t - s, i) for i, (s, t) in enumerate(csl)])
    R = cz - mu[own]
    Sw = R.T @ R / len(R)
    Sw = (1 - lam) * Sw + lam * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    w, U = np.linalg.eigh(Sw)
    W = U @ np.diag(1 / np.sqrt(np.maximum(w, 1e-9))) @ U.T
    q = np.stack([qz[s:t].mean(0) for s, t in qsl]) @ W
    c = mu @ W
    q /= np.linalg.norm(q, axis=1, keepdims=True); c /= np.linalg.norm(c, axis=1, keepdims=True)
    return q @ c.T


def logreg_score(qx, cx, qsl, csl, wd, dev, steps=300):
    y = torch.from_numpy(np.concatenate([np.full(t - s, i) for i, (s, t) in enumerate(csl)])).to(dev)
    X = torch.from_numpy(cx).float().to(dev)
    lin = torch.nn.Linear(X.shape[1], len(csl)).to(dev)
    with torch.no_grad():  # 以 centroid 初始化（等同 cosine 分類器起點）
        lin.weight.copy_(torch.from_numpy(np.stack([cx[s:t].mean(0) for s, t in csl])).float() * 10)
        lin.bias.zero_()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(X), y).backward(); opt.step()
    with torch.no_grad():
        lp = torch.log_softmax(lin(torch.from_numpy(qx).float().to(dev)), 1).cpu().numpy()
    return np.stack([lp[s:t].mean(0) for s, t in qsl])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-sets", nargs="+", type=Path, required=True)
    ap.add_argument("--emb-sub", default="ep50")
    a = ap.parse_args()
    dev = torch.device("cuda")
    for ps in a.pool_sets:
        res = {}
        for pf in sorted(ps.glob("val_pool*.npz")):
            v = dict(np.load(pf)); e = np.load(ps / a.emb_sub / f"{pf.stem}_emb.npz")
            qsl, csl = slices(v["q_owner"]), slices(v["c_owner"])
            truth, sizes = v["truth"], v["q_K"].astype(int)
            S0 = cent(e["qzb"], qsl) @ cent(e["czb"], csl).T
            base = pp.csls(S0)
            M = {"base": base}
            qx = np.concatenate([e["qzb"], e["qzc"]], 1); cx = np.concatenate([e["czb"], e["czc"]], 1)
            for lam in (0.3, 0.6):
                Sl = slda_score(e["qzb"], e["czb"], qsl, csl, lam)
                M[f"slda{lam}"] = pp.csls(Sl)
                for w in (0.3, 0.5):
                    M[f"base+{w}slda{lam}"] = base + w * base.std() * pp.row_z(pp.csls(Sl))
            for wd in (1e-2, 1e-1):
                Lr = logreg_score(qx, cx, qsl, csl, wd, dev)
                M[f"logreg{wd}"] = pp.csls(Lr)
                for w in (0.3, 0.5):
                    M[f"base+{w}logreg{wd}"] = base + w * base.std() * pp.row_z(pp.csls(Lr))
            for n, m in M.items():
                res.setdefault(n, []).append(load_eval(m, truth, sizes)["reward"])
        b0 = np.array(res["base"])
        print(f"== {ps.name}（基準 {b0.mean():.4f}）", flush=True)
        for n, r in sorted(res.items(), key=lambda x: -np.mean(np.array(x[1]) - b0)):
            d = np.array(r) - b0
            print(f"| {n} | {np.mean(r):.4f} | {d.mean():+.4f} | {d.min():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
