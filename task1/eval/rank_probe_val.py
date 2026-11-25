"""段位探針＋段位差懲罰，在驗證池上測（GPU 訓練小線性分類器，不碰主模型）。

探針輸入：[z_base, z_col, s72 正規化, meta]，標籤：官方棋手段位（rank_map，0–9）。只用官方棋手（與驗證池外部棋手不重疊）。
懲罰（加在 CSLS20 分數上）：linear β|E[r_q]-E[r_c]|、hinge β·max(0,|Δ|-δ)、overlap β·log(p_q·p_c)。
"""
from __future__ import annotations

import argparse, importlib.util, json, os, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import postproc as pp  # noqa: E402
from run_val import load_eval, slices, load, B, L1  # noqa: E402


def feats(zb, zc, s72, meta, mu, sd):
    s = (s72.astype(np.float32) - mu) / np.maximum(sd, 1e-6)
    return np.concatenate([zb, zc, s, meta.astype(np.float32)], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--pids", type=Path, required=True)
    ap.add_argument("--rank-map", type=Path, required=True)
    ap.add_argument("--pool-sets", nargs="+", type=Path, required=True, help="含 val_pool*.npz 與 ep50/ 快取的資料夾")
    ap.add_argument("--emb-sub", default="ep50")
    ap.add_argument("--n-train", type=int, default=40000)
    a = ap.parse_args()
    dev = torch.device("cuda")
    os.environ["L1_DIR"] = str(L1)
    scorer = load("scorer_rp", B / "score_ext50_ncd_tuning.py"); os.environ["L1_DIR"] = str(L1)
    metric = load("metric_rp", L1 / "l1_gpu_metric.py")
    with np.load(L1 / "nn_cache" / "train_compact.npz") as tr:
        mu, sd = tr["s72_mean"], tr["s72_std"]
    model = metric.GoPlayerNet(mu, sd, emb_dim=384).to(dev)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"], strict=True); model.eval()

    # 1. 探針訓練資料：官方棋手隨機盤
    z = np.load(a.npz); pids = json.load(open(a.pids, encoding="utf-8"))
    rk = json.load(open(a.rank_map, encoding="utf-8"))
    pid_idx = z["pid_idx"]
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(np.flatnonzero(pid_idx < 8007), a.n_train, replace=False))
    comp = {f"c_{k}": z[k][rows] for k in ("coords", "side", "s72", "meta")}
    comp.update({f"q_{k}": comp[f"c_{k}"][:1] for k in ("coords", "side", "s72", "meta")})
    with torch.no_grad():
        _, czb, _, czc = scorer.extract_embeddings_dim(model, comp, dev, n_tta=8, emb_dim=384)
    X = torch.from_numpy(feats(czb, czc, comp["c_s72"], comp["c_meta"], mu, sd)).to(dev)
    y = torch.tensor([rk[pids[p]] for p in pid_idx[rows]], device=dev)
    perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(dev)  # 官方列依棋手排序，先打亂再切驗證
    X, y = X[perm], y[perm]
    print("段位分布", torch.bincount(y, minlength=10).tolist(), flush=True)
    lin = torch.nn.Linear(X.shape[1], 10).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=3e-3, weight_decay=1e-3)
    n_val = len(X) // 10
    for ep in range(300):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(lin(X[n_val:]), y[n_val:]); loss.backward(); opt.step()
    with torch.no_grad():
        pv = lin(X[:n_val]).argmax(1)
        print(f"探針（官方，單盤）：準確率 {(pv == y[:n_val]).float().mean():.3f}，±1 段內 {((pv - y[:n_val]).abs() <= 1).float().mean():.3f}", flush=True)

    def logp(zb, zc, s72, meta):
        with torch.no_grad():
            return torch.log_softmax(lin(torch.from_numpy(feats(zb, zc, s72, meta, mu, sd)).to(dev)), 1).cpu().numpy()

    ranks = np.arange(10)
    for ps in a.pool_sets:
        res = {}
        for pf in sorted(ps.glob("val_pool*.npz")):
            v = dict(np.load(pf)); e = np.load(ps / a.emb_sub / f"{pf.stem}_emb.npz")
            qsl, csl = slices(v["q_owner"]), slices(v["c_owner"])
            truth, sizes = v["truth"], v["q_K"].astype(int)
            def cent(x, sl):
                c = np.stack([x[s:t].mean(0) for s, t in sl]); return c / np.linalg.norm(c, axis=1, keepdims=True)
            base = pp.csls(cent(e["qzb"], qsl) @ cent(e["czb"], csl).T)
            lq = logp(e["qzb"], e["qzc"], v["q_s72"], v["q_meta"]); lc = logp(e["czb"], e["czc"], v["c_s72"], v["c_meta"])
            def agg(l, sl):  # 多盤：log 機率相加（獨立假設）後正規化
                s = np.stack([l[a_:b_].sum(0) for a_, b_ in sl]); s -= s.max(1, keepdims=True)
                p = np.exp(s); return p / p.sum(1, keepdims=True)
            Pq, Pc = agg(lq, qsl), agg(lc, csl)
            Eq, Ec = Pq @ ranks, Pc @ ranks
            D = np.abs(Eq[:, None] - Ec[None, :])
            ov = np.log(Pq @ Pc.T + 1e-6)
            sdb = base.std()
            cands = {"base": base}
            for b in (0.1, 0.2, 0.4):
                cands[f"lin{b}"] = base - b * sdb * D
                for dl in (1.0, 1.5):
                    cands[f"hinge{b}_d{dl}"] = base - b * sdb * np.maximum(0, D - dl)
                cands[f"ovl{b}"] = base + b * sdb * ov / max(ov.std(), 1e-9)
            for n, M in cands.items():
                res.setdefault(n, []).append(load_eval(M, truth, sizes)["reward"])
        b0 = np.array(res["base"])
        print(f"== {ps.name}", flush=True)
        for n, v_ in sorted(res.items(), key=lambda x: -np.mean(np.array(x[1]) - b0))[:10]:
            d = np.array(v_) - b0
            print(f"| {n} | {np.mean(v_):.4f} | {d.mean():+.4f} | {d.min():+.4f} |", flush=True)


if __name__ == "__main__":
    main()
