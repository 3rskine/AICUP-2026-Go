"""NN 每池邏輯迴歸的便宜變體（溫度、聚合、輸入加 s72/meta、label smoothing、2 層 MLP），驗證池上比較。"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import postproc as pp
from run_val import load_eval, slices, load, L1
W = "<WORKSPACE>/t1_work"
os.environ["L1_DIR"] = str(L1); metric = load("m3", L1 / "l1_gpu_metric.py")
with np.load(L1 / "nn_cache" / "train_compact.npz") as tr: MU, SD = tr["s72_mean"], tr["s72_std"]
dev = torch.device("cuda")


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


for P in ("t1_val_rep", "t1_val"):
    res = {}
    for i in range(3):
        v = dict(np.load(f"{W}/{P}/val_pool{i}.npz")); e = np.load(f"{W}/{P}/ep50/val_pool{i}_emb.npz")
        qsl, csl = slices(v["q_owner"]), slices(v["c_owner"])
        comp = {"q_slices": qsl, "c_slices": csl, "q_colors": (v["q_meta"][:, 0] > .5).astype(int), "c_colors": (v["c_meta"][:, 0] > .5).astype(int)}
        nv = metric.score_neural_pool(e["qzb"], e["czb"], e["qzc"], e["czc"], comp)
        base = pp.csls(0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"]), 20)
        qx = np.concatenate([e["qzb"], e["qzc"]], 1); cx = np.concatenate([e["czb"], e["czc"]], 1)
        ex = lambda s72, meta: np.concatenate([(s72.astype(np.float32) - MU) / np.maximum(SD, 1e-6) * 0.1, meta.astype(np.float32)], 1)
        qx2 = np.concatenate([qx, ex(v["q_s72"], v["q_meta"])], 1); cx2 = np.concatenate([cx, ex(v["c_s72"], v["c_meta"])], 1)
        mw = v["q_meta"][:, 2].astype(np.float64) + 0.05
        mix = lambda L: base + 0.5 * base.std() * pp.row_z(pp.csls(L, 20))
        f0 = fit(cx, csl); lg = f0(qx)
        M = {"lr05": mix(agg(lg, qsl, "mean"))}
        for T in (1.5, 2.0, 3.0): M[f"T{T}"] = mix(agg(lg, qsl, "mean", T))
        M["probmean"] = mix(agg(lg, qsl, "prob")); M["movew"] = mix(agg(lg, qsl, "movew", w=mw))
        M["s72meta"] = mix(agg(fit(cx2, csl)(qx2), qsl, "mean"))
        M["ls0.1"] = mix(agg(fit(cx, csl, ls=0.1)(qx), qsl, "mean"))
        M["mlp"] = mix(agg(fit(cx, csl, mlp=True)(qx), qsl, "mean"))
        for n, m in M.items(): res.setdefault(n, []).append(load_eval(m, v["truth"], v["q_K"].astype(int))["reward"])
    b0 = np.array(res["lr05"]); print("==", P, "lr05", b0.mean().round(4), flush=True)
    for n, r in sorted(res.items(), key=lambda x: -np.mean(np.array(x[1]) - b0)):
        d = np.array(r) - b0; print(f"| {n} | {np.mean(r):.4f} | {d.mean():+.4f} | {d.min():+.4f} |", flush=True)
