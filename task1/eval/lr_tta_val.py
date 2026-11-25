"""NN 每池 600 類邏輯迴歸：逐視角訓練（8 個 D4 對稱視角）對照 8 視角平均後訓練（lr05），驗證池上比較。

變體：
- lr05：與 lr_variants_val.py 相同，訓練與查詢都用 8 視角平均後的 embedding。
- views：訓練改用 48000 筆單視角樣本（6000 候選局 × 8 視角，每筆為 concat(zb, zc) 共 768 維，標籤重複 8 次）；
  查詢時逐視角算 log_softmax，對 8 視角與題目的 K 場取平均。
- views_trainonly：與 views 相同的逐視角分類器，但查詢仍用 8 視角平均後的 embedding。

用法：PYTHONIOENCODING=utf-8 python lr_tta_val.py（訓練與推論都在 CUDA 上執行）。
"""
import os, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postproc as pp  # noqa: E402
from run_val import load_eval, slices, load, L1  # noqa: E402

W = Path("<WORKSPACE>/t1_work")
POOLSETS = ("t1_val_rep", "t1_val")
CKPT = "<DATA_ROOT>/t1_ep50/epoch_050.pt"
NV = 8      # D4 對稱視角數
BS = 256    # 抽 embedding 時每批的局數
DIM = 384   # 單一分支的 embedding 維度
dev = torch.device("cuda")

# 載入模型（與 lr_variants_val.py、run_val.py 相同的 metric 與 s72 標準化統計量）
os.environ["L1_DIR"] = str(L1)
metric = load("m_tta", L1 / "l1_gpu_metric.py")
with np.load(L1 / "nn_cache" / "train_compact.npz") as tr:
    mu, sd = tr["s72_mean"], tr["s72_std"]
model = metric.GoPlayerNet(mu, sd, emb_dim=DIM).cuda()
model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=False)["model"], strict=True)
model.eval()


@torch.no_grad()
def run_views(coords, side, s72, meta):
    """對一組局做 8 個視角的前向，回傳兩個分支 zb、zc，形狀皆為 [8, 局數, DIM]。每個視角各自 L2 正規化。"""
    n = len(coords)
    out_b = np.zeros((NV, n, DIM), np.float32)
    out_c = np.zeros((NV, n, DIM), np.float32)
    for s in range(0, n, BS):
        e = min(s + BS, n)
        c_t = torch.from_numpy(coords[s:e].astype(np.int64)).to(dev)
        sd_t = torch.from_numpy(side[s:e]).to(dev)
        st_t = torch.from_numpy(s72[s:e]).to(dev)
        mt_t = torch.from_numpy(meta[s:e]).to(dev)
        for t in range(NV):
            sym_ids = torch.full((e - s,), t, device=dev, dtype=torch.long)
            zb, zc = model(c_t, sd_t, st_t, mt_t, sym_ids=sym_ids)
            out_b[t, s:e] = F.normalize(zb.float(), dim=-1).cpu().numpy()
            out_c[t, s:e] = F.normalize(zc.float(), dim=-1).cpu().numpy()
    return out_b, out_c


def get_views(P, stem, v):
    """取得逐視角 embedding；快取檔不存在時才抽取並寫入 <池集>/ep50/<stem>_views.npz。"""
    cache = P / "ep50" / f"{stem}_views.npz"
    if cache.is_file():
        with np.load(cache) as z:
            return z["qb"], z["qc"], z["cb"], z["cc"]
    qb, qc = run_views(v["q_coords"], v["q_side"], v["q_s72"], v["q_meta"])
    cb, cc = run_views(v["c_coords"], v["c_side"], v["c_s72"], v["c_meta"])
    np.savez(cache, qb=qb, qc=qc, cb=cb, cc=cc)
    return qb, qc, cb, cc


def check_cos(V, cached):
    """健全性檢查：每視角各自正規化後平均再正規化，與快取 _emb 的餘弦相似度（快取是原始輸出加總後正規化）。"""
    m = V.mean(0)
    m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    c = (m * cached).sum(1)
    return float(c.mean()), float(c.min())


def fit(X, y, init, wd=1e-2, steps=300):
    """與 lr_variants_val.py 的 fit() 相同超參數：AdamW lr 1e-2、wd 1e-2、300 步全批次、seed 0；
    權重以類別中心 ×10 初始化、bias 歸零。X 為 [樣本, 維度]，y 為類別索引，init 為 [類別數, 維度]。"""
    Xt = torch.from_numpy(X).float().to(dev)
    yt = torch.from_numpy(y).long().to(dev)
    torch.manual_seed(0)
    lin = torch.nn.Linear(Xt.shape[1], init.shape[0]).to(dev)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(init).float().to(dev) * 10)
        lin.bias.zero_()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(Xt), yt).backward()
        opt.step()
    return lin


@torch.no_grad()
def lin_logits(lin, X):
    """輸入為 [樣本, 維度] 的 numpy，回傳 GPU 上的 logits。"""
    return lin(torch.from_numpy(X).float().to(dev))


def agg_mean(logits, q_sl):
    """與 lr_variants_val.py 的 agg(mode='mean') 相同：逐局 log_softmax 後，對題目的 K 場取平均。"""
    lp = torch.log_softmax(logits, 1).cpu().numpy()
    return np.stack([lp[s:e].mean(0) for s, e in q_sl])


@torch.no_grad()
def agg_views(lin, qb, qc, q_sl):
    """逐視角：每個查詢局、每個視角各算 log_softmax，先對 8 視角平均，再對題目的 K 場取平均。"""
    X = torch.from_numpy(np.concatenate([qb, qc], -1)).float().to(dev)  # [8, 局數, 768]
    lp = torch.log_softmax(lin(X), -1).mean(0).cpu().numpy()          # [局數, 類別數]
    return np.stack([lp[s:e].mean(0) for s, e in q_sl])


def mix(L, base):
    """與 lr_variants_val.py 相同的混合：base + 0.5*base.std()*row_z(csls(L, 20))。"""
    return base + 0.5 * base.std() * pp.row_z(pp.csls(L, 20))


for ps in POOLSETS:
    P = W / ps
    res = {}  # 變體名稱 -> 每池的 reward
    for i in range(3):
        stem = f"val_pool{i}"
        v = dict(np.load(P / f"{stem}.npz"))
        emb = np.load(P / "ep50" / f"{stem}_emb.npz")
        qsl, csl = slices(v["q_owner"]), slices(v["c_owner"])
        assert len(csl) == 600, len(csl)
        comp = {"q_slices": qsl, "c_slices": csl,
                "q_colors": (v["q_meta"][:, 0] > .5).astype(int), "c_colors": (v["c_meta"][:, 0] > .5).astype(int)}

        # 基底 NN 分數（與 lr_variants_val.py 相同，使用快取的 8 視角平均 embedding）
        nv = metric.score_neural_pool(emb["qzb"], emb["czb"], emb["qzc"], emb["czc"], comp)
        base = pp.csls(0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"]), 20)

        # 8 視角平均後的 embedding（baseline 的訓練與查詢都用這組）
        qx = np.concatenate([emb["qzb"], emb["qzc"]], 1)
        cx = np.concatenate([emb["czb"], emb["czc"]], 1)

        # 逐視角 embedding（先抽取或讀快取）
        qb, qc, cb, cc = get_views(P, stem, v)
        c_b = check_cos(cb, emb["czb"]); c_c = check_cos(cc, emb["czc"])
        q_b = check_cos(qb, emb["qzb"]); q_c = check_cos(qc, emb["qzc"])
        print(f"[check] {ps}/{stem} 逐視角平均 vs 快取 _emb 餘弦 (mean, min): "
              f"qb {q_b[0]:.5f},{q_b[1]:.5f} | qc {q_c[0]:.5f},{q_c[1]:.5f} | "
              f"cb {c_b[0]:.5f},{c_b[1]:.5f} | cc {c_c[0]:.5f},{c_c[1]:.5f}", flush=True)

        # 類別標籤與類別中心初始化（中心來自 8 視角平均後的候選 embedding）
        y = np.concatenate([np.full(t - s, k) for k, (s, t) in enumerate(csl)]).astype(np.int64)
        init = np.stack([cx[s:t].mean(0) for s, t in csl]).astype(np.float32)

        # lr05：8 視角平均後訓練（與 lr_variants_val.py 相同）
        f0 = fit(cx, y, init)

        # views：48000 筆單視角樣本訓練，標籤重複 8 次（reshape 後第 t*n+g 列對應視角 t、候選 g）
        n_c = len(cx)
        Xv = np.concatenate([cb, cc], -1).reshape(NV * n_c, -1)
        yv = np.tile(y, NV)
        fv = fit(Xv, yv, init)
        del Xv

        M = {
            "lr05": mix(agg_mean(lin_logits(f0, qx), qsl), base),
            "views": mix(agg_views(fv, qb, qc, qsl), base),
            "views_trainonly": mix(agg_mean(lin_logits(fv, qx), qsl), base),
        }
        for n, m in M.items():
            res.setdefault(n, []).append(load_eval(m, v["truth"], v["q_K"].astype(int))["reward"])
        print(f"[done] {ps}/{stem}", flush=True)

    b0 = np.array(res["lr05"])
    print(f"\n== {ps}（每池 {len(b0)} 個）", flush=True)
    print("| name | mean reward | mean delta vs lr05 | worst-pool delta |", flush=True)
    print("|---|---|---|---|", flush=True)
    for n, r in res.items():
        r = np.array(r); d = r - b0
        print(f"| {n} | {r.mean():.4f} | {d.mean():+.4f} | {d.min():+.4f} |", flush=True)
    for n, r in res.items():
        print(f"  per-pool {n}: {np.round(np.array(r), 4).tolist()}", flush=True)
