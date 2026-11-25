"""T1 逐池測試時微調（TTT）驗證：每池複製 ep50 模型，只解凍最後的投影層，其餘全凍結。

流程（每池）：
1. 重新載入 ep50 權重；凍結全部參數，只解凍 fuse_proj.4（融合投影，產生 z_base 的最後一層）
   與 color_delta.2（色彩差分頭，產生 z_col 的最後一層）。模型全程 eval()，BN 與 dropout 不變。
2. 凍結主幹（空間 SE-ResNet、序列 Transformer、風格 MLP）的輸出與權重不變，因此先用 8 個 D4 視角
   算好 fuse_proj 的輸入（704 維），訓練時每局隨機抽一個視角（torch.randint(0, 8)）。
3. 頭：兩個餘弦分類器（z_base 一個、z_col 一個），權重初始化為原模型 8 視角平均 z 的每候選 10 局均值再正規化，
   縮放 s=16，可訓練。損失 = CE(z_base) + 0.3 * CE(z_col) + 1e-2 * sum((θ-θ0)^2)（L2-SP 只罩住被解凍的模型參數，
   新增的分類器頭不在內）。每步使用全部 6000 個候選局（全批次），AdamW，weight_decay=0。
4. 第 50、150 步各取一次快照，對查詢與候選用 8 視角平均重抽 embedding（逐視角 z 相加後 F.normalize），
   接與 lr05 相同的管線：nn_mix -> csls20 基底 + 0.5*base.std()*row_z(csls(logreg, 20))，logreg 於新 embedding 上重訓。

變體命名：ttt_lr{lr}_s{S}；基線 lr05 為原模型快取 embedding（與 lr_variants_val.py 相同）。
用法：PYTHONIOENCODING=utf-8 python ttt_val.py（訓練與推論都在 CUDA 上執行）。
"""
import os, sys, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postproc as pp  # noqa: E402
from run_val import load_eval, slices, load, L1  # noqa: E402

W = Path("<WORKSPACE>/t1_work")
POOLSETS = ("t1_val_rep", "t1_val")
EXPECT_LR05 = {"t1_val_rep": 0.6588, "t1_val": 0.6559}  # 期望的 lr05 三池平均（只用來確認）
CKPT = "<DATA_ROOT>/t1_ep50/epoch_050.pt"
NV = 8                                # D4 對稱視角數
BS = 256                              # 抽主幹特徵時每批的局數
DIM = 384                             # embedding 維度
SCALE = 16.0                          # 餘弦分類器的縮放 s
W_COL = 0.3                           # z_col 頭的損失權重
L2SP = 1e-2                           # L2-SP 懲罰係數
LR_CFG = {"1e-4": 1e-4, "3e-4": 3e-4}  # 學習率（名稱 -> 數值）
STEP_LIST = (50, 150)                 # 要評估的步數（同一次 150 步訓練中取快照）
UNFREEZE = ("fuse_proj.4", "color_delta.2")  # 只解凍的最後投影層（參數名前綴）
dev = torch.device("cuda")
assert torch.cuda.is_available(), "需要 CUDA"

# 載入模型定義與 s72 標準化統計量（與 lr_variants_val.py 相同）
os.environ["L1_DIR"] = str(L1)
metric = load("m_ttt", L1 / "l1_gpu_metric.py")
with np.load(L1 / "nn_cache" / "train_compact.npz") as tr:
    MU, SD = tr["s72_mean"], tr["s72_std"]


# 以下 fit() 與 agg() 逐行複製自 lr_variants_val.py
def fit(cx, c_sl, ls=0.0, wd=1e-2, mlp=False, steps=300):
    y = torch.from_numpy(np.concatenate([np.full(e - s, i) for i, (s, e) in enumerate(c_sl)])).to(dev)
    X = torch.from_numpy(cx).float().to(dev); torch.manual_seed(0)
    lin = torch.nn.Linear(X.shape[1], len(c_sl)).to(dev)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(np.stack([cx[s:e].mean(0) for s, e in c_sl])).float() * 10); lin.bias.zero_()
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], X.shape[1]), torch.nn.GELU(), torch.nn.Dropout(0.2)).to(dev) if mlp else None
    params = list(lin.parameters()) + (list(net.parameters()) if net else [])
    if net:
        torch.nn.init.zeros_(net[0].weight); torch.nn.init.zeros_(net[0].bias)
    f = (lambda x: lin(x + net(x))) if net else lin
    opt = torch.optim.AdamW(params, lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy(f(X), y, label_smoothing=ls).backward(); opt.step()
    if net: net.eval()
    return lambda q: f(torch.from_numpy(q).float().to(dev)).detach()


def agg(logits, q_sl, mode, T=1.0, w=None):
    lp = torch.log_softmax(logits / T, 1).cpu().numpy()
    if mode == "prob":
        p = np.exp(lp); return np.log(np.stack([p[s:e].mean(0) for s, e in q_sl]) + 1e-12)
    if mode == "movew":
        return np.stack([(lp[s:e] * w[s:e, None]).sum(0) / w[s:e].sum() for s, e in q_sl])
    return np.stack([lp[s:e].mean(0) for s, e in q_sl])


def nn_base(qzb, czb, qzc, czc, comp):
    """與 lr_variants_val.py 相同：nn_mix（0.70*(0.65 cent+0.35 samec)+0.30*(0.65 g2g+0.35 g2g_col)）後接 csls20。"""
    nv = metric.score_neural_pool(qzb, czb, qzc, czc, comp)
    return pp.csls(0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"]), 20)


def full_score(qzb, czb, qzc, czc, v, comp, qsl, csl):
    """整套管線（與 lr05 相同）：基底 + 0.5*base.std()*row_z(csls(logreg 邏輯值, 20))，logreg 於這組 embedding 上重訓。回傳 reward。"""
    base = nn_base(qzb, czb, qzc, czc, comp)
    qx = np.concatenate([qzb, qzc], 1); cx = np.concatenate([czb, czc], 1)
    lg = fit(cx, csl)(qx)
    m = base + 0.5 * base.std() * pp.row_z(pp.csls(agg(lg, qsl, "mean"), 20))
    return load_eval(m, v["truth"], v["q_K"].astype(int))["reward"]


def trunk_feats(model, coords, side, s72, meta):
    """凍結主幹的 fuse_proj 輸入（704 維 = 空間 256 + 序列 320 + 風格 128），8 個視角，形狀 [8, 局數, 704]，留在 GPU。
    用 forward pre-hook 攔截輸入，不改動模型計算。"""
    cap = {}

    def _grab(mod, inp):
        cap["x"] = inp[0]

    hook = model.fuse_proj.register_forward_pre_hook(_grab)
    n = len(coords)
    out = torch.empty((NV, n, model.fuse_proj[0].in_features), device=dev, dtype=torch.float32)
    try:
        with torch.no_grad():
            for t in range(NV):
                for s in range(0, n, BS):
                    e = min(s + BS, n)
                    sym = torch.full((e - s,), t, device=dev, dtype=torch.long)
                    model(torch.from_numpy(coords[s:e].astype(np.int64)).to(dev),
                          torch.from_numpy(side[s:e]).to(dev),
                          torch.from_numpy(s72[s:e]).to(dev),
                          torch.from_numpy(meta[s:e]).to(dev), sym_ids=sym)
                    out[t, s:e] = cap["x"].float()
    finally:
        hook.remove()
    return out


def head_fwd(model, feat, meta):
    """GoPlayerNet.forward 中 fuse_proj 之後的部分（與原程式逐行相同）。回傳已 L2 正規化的 z_base、z_col。"""
    z_base = F.normalize(model.fuse_proj(feat).float(), dim=-1)
    z_delta = model.color_delta(torch.cat([z_base, meta], dim=-1)).float()
    return z_base, F.normalize(z_base + model.col_alpha.float() * z_delta, dim=-1)


@torch.no_grad()
def embed(model, feats, meta):
    """8 視角：逐視角取 z_base、z_col（各自已正規化）相加，再 F.normalize（與快取 _emb 的做法相同）。"""
    ab = torch.zeros((feats.shape[1], DIM), device=dev); ac = torch.zeros_like(ab)
    for t in range(NV):
        zb, zc = head_fwd(model, feats[t], meta)
        ab += zb; ac += zc
    return F.normalize(ab, dim=-1).cpu().numpy(), F.normalize(ac, dim=-1).cpu().numpy()


def set_trainable(model, sd0):
    """重新載入 ep50 權重（乾淨副本）；凍結全部參數，只解凍 UNFREEZE 前綴的參數；模型維持 eval()。回傳被解凍的 (名稱, 參數) 列表。"""
    model.load_state_dict(sd0, strict=True)
    model.eval()
    named = []
    for n, p in model.named_parameters():
        on = any(n.startswith(u + ".") for u in UNFREEZE)
        p.requires_grad_(on)
        if on:
            named.append((n, p))
    return named


def train_ttt(model, sd0, feats_c, meta_c, y_t, init_b, init_c, lr, tag):
    """訓練最多 max(STEP_LIST) 步，於 STEP_LIST 取模型參數快照。
    學習率固定、亂數種子固定，因此 150 步訓練在第 50 步的快照與單獨跑 50 步等價。"""
    named = set_trainable(model, sd0)
    names = [n for n, _ in named]
    tr = [p for _, p in named]
    ref = [p.detach().clone() for p in tr]  # L2-SP 的錨點 θ0
    Wb = torch.nn.Parameter(torch.from_numpy(init_b).to(dev))  # z_base 分類器（餘弦）
    Wc = torch.nn.Parameter(torch.from_numpy(init_c).to(dev))  # z_col 分類器（餘弦）
    opt = torch.optim.AdamW([{"params": tr}, {"params": [Wb, Wc]}], lr=lr, weight_decay=0.0)
    g = torch.Generator(device=dev); g.manual_seed(0)
    nc = feats_c.shape[1]; ar = torch.arange(nc, device=dev)
    snaps = {}
    for step in range(1, max(STEP_LIST) + 1):
        sym = torch.randint(0, NV, (nc,), generator=g, device=dev)  # 每局隨機一個 D4 視角
        zb, zc = head_fwd(model, feats_c[sym, ar], meta_c)
        lb = SCALE * zb @ F.normalize(Wb, dim=-1).T
        lc = SCALE * zc @ F.normalize(Wc, dim=-1).T
        ce_b = F.cross_entropy(lb, y_t)
        ce_c = F.cross_entropy(lc, y_t)
        l2 = sum(((p - r) ** 2).sum() for p, r in zip(tr, ref))
        loss = ce_b + W_COL * ce_c + L2SP * l2
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step in STEP_LIST:
            snaps[step] = [p.detach().clone() for p in tr]
            acc = (lb.argmax(1) == y_t).float().mean().item()
            print(f"    [{tag}] step={step} ce_b={ce_b.item():.4f} ce_c={ce_c.item():.4f} "
                  f"l2sp={l2.item():.3e} train_acc_b={acc:.4f}（本步視角隨機，更新前）", flush=True)
    return names, snaps


def restore(model, names, snap):
    """把快照的參數寫回模型。"""
    pd = dict(model.named_parameters())
    with torch.no_grad():
        for n, s in zip(names, snap):
            pd[n].copy_(s)


def cos_stats(a, b):
    """兩組逐列 embedding 的餘弦相似度（平均, 最小）。"""
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    c = (a * b).sum(1)
    return float(c.mean()), float(c.min())


def main():
    t_all = time.perf_counter()
    print(f"[設定] 解凍前綴={UNFREEZE} s={SCALE} W_col={W_COL} L2-SP={L2SP} 步數={STEP_LIST} lr={LR_CFG} 亂數種子=0", flush=True)
    res_all, time_all = {}, {}
    for ps in POOLSETS:
        P = W / ps
        res, times = {}, []
        for i in range(3):
            t0 = time.perf_counter()
            stem = f"val_pool{i}"
            v = dict(np.load(P / f"{stem}.npz"))
            emb = np.load(P / "ep50" / f"{stem}_emb.npz")
            qsl, csl = slices(v["q_owner"]), slices(v["c_owner"])
            assert len(csl) == 600, len(csl)
            assert csl[-1][1] == len(v["c_coords"]) and csl[0][0] == 0  # 候選局須連續且覆蓋全部
            comp = {"q_slices": qsl, "c_slices": csl,
                    "q_colors": (v["q_meta"][:, 0] > .5).astype(int), "c_colors": (v["c_meta"][:, 0] > .5).astype(int)}

            # 基線 lr05：快取的原模型 embedding（與 lr_variants_val.py 相同）
            r_lr05 = full_score(emb["qzb"], emb["czb"], emb["qzc"], emb["czc"], v, comp, qsl, csl)
            res.setdefault("lr05", []).append(r_lr05)

            # 每池載入新的 ep50 模型副本（從檔案重新讀取 state_dict）
            sd0 = torch.load(CKPT, map_location="cpu", weights_only=False)["model"]
            model = metric.GoPlayerNet(MU, SD, emb_dim=DIM).to(dev)
            model.load_state_dict(sd0, strict=True); model.eval()
            feats_c = trunk_feats(model, v["c_coords"], v["c_side"], v["c_s72"], v["c_meta"])
            feats_q = trunk_feats(model, v["q_coords"], v["q_side"], v["q_s72"], v["q_meta"])
            meta_c = torch.from_numpy(v["c_meta"].astype(np.float32)).to(dev)
            meta_q = torch.from_numpy(v["q_meta"].astype(np.float32)).to(dev)

            if ps == POOLSETS[0] and i == 0:
                named = set_trainable(model, sd0)
                print("[解凍參數] " + ", ".join(n for n, _ in named), flush=True)
                print(f"[解凍參數] 可訓練參數數 = {sum(p.numel() for _, p in named):,}；"
                      f"其餘參數全部 requires_grad=False", flush=True)

            # 健全性檢查：原權重重抽 embedding 應與快取一致（只驗證管線，不訓練）
            qzb_r, qzc_r = embed(model, feats_q, meta_q)
            czb_r, czc_r = embed(model, feats_c, meta_c)
            cs = [cos_stats(qzb_r, emb["qzb"]), cos_stats(czb_r, emb["czb"]),
                  cos_stats(qzc_r, emb["qzc"]), cos_stats(czc_r, emb["czc"])]
            print(f"[check] {ps}/{stem} 原權重重抽 vs 快取 cos (mean,min): qzb {cs[0][0]:.5f},{cs[0][1]:.5f} | "
                  f"czb {cs[1][0]:.5f},{cs[1][1]:.5f} | qzc {cs[2][0]:.5f},{cs[2][1]:.5f} | czc {cs[3][0]:.5f},{cs[3][1]:.5f}", flush=True)
            r_chk = full_score(qzb_r, czb_r, qzc_r, czc_r, v, comp, qsl, csl)
            print(f"[check] {ps}/{stem} 原權重重抽管線 reward={r_chk:.4f}（快取 lr05 reward={r_lr05:.4f}）", flush=True)

            # 候選局的標籤與類別中心初始化（原模型 8 視角平均 embedding 的每候選 10 局均值，再正規化）
            y_t = torch.from_numpy(np.concatenate([np.full(e - s, k) for k, (s, e) in enumerate(csl)]).astype(np.int64)).to(dev)
            assert len(y_t) == feats_c.shape[1]
            init_b = np.stack([emb["czb"][s:e].mean(0) for s, e in csl]).astype(np.float32)
            init_c = np.stack([emb["czc"][s:e].mean(0) for s, e in csl]).astype(np.float32)
            init_b /= np.linalg.norm(init_b, axis=1, keepdims=True)
            init_c /= np.linalg.norm(init_c, axis=1, keepdims=True)

            for tag, lr in LR_CFG.items():
                t1 = time.perf_counter()
                names, snaps = train_ttt(model, sd0, feats_c, meta_c, y_t, init_b, init_c, lr, tag=f"{ps}/{stem} lr={tag}")
                print(f"    訓練耗時 {time.perf_counter() - t1:.1f}s", flush=True)
                for S in STEP_LIST:
                    restore(model, names, snaps[S])
                    qzb, qzc = embed(model, feats_q, meta_q)
                    czb, czc = embed(model, feats_c, meta_c)
                    r = full_score(qzb, czb, qzc, czc, v, comp, qsl, csl)
                    res.setdefault(f"ttt_lr{tag}_s{S}", []).append(r)
                    print(f"    {ps}/{stem} ttt_lr{tag}_s{S} reward={r:.4f} Δ={r - r_lr05:+.4f}", flush=True)

            del model, feats_c, feats_q, sd0
            torch.cuda.empty_cache()
            dt = time.perf_counter() - t0
            times.append(dt)
            print(f"[pool] {ps}/{stem} 耗時 {dt:.1f}s", flush=True)
        res_all[ps] = res
        time_all[ps] = times

        b0 = np.array(res["lr05"])
        print(f"\n== {ps}（每池 {len(b0)} 個）", flush=True)
        print(f"[確認] {ps} lr05 mean = {b0.mean():.4f}，期望 {EXPECT_LR05[ps]:.4f}"
              f"（{'一致' if abs(b0.mean() - EXPECT_LR05[ps]) < 5e-5 else '不一致'}）", flush=True)
        print("| name | mean reward | mean delta vs lr05 | worst-pool delta |", flush=True)
        print("|---|---|---|---|", flush=True)
        for n, r in res.items():
            r = np.array(r); d = r - b0
            print(f"| {n} | {r.mean():.4f} | {d.mean():+.4f} | {d.min():+.4f} |", flush=True)
        for n, r in res.items():
            print(f"  per-pool {n}: {np.round(np.array(r), 4).tolist()}", flush=True)
        print(f"[time] {ps} 三池耗時 {[round(x, 1) for x in times]} s，合計 {sum(times):.1f}s\n", flush=True)

    print(f"[time] 全部耗時 {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
