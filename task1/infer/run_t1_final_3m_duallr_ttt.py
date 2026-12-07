"""Build T1 Final Bullet delivery_1600.csv:
- 3 Models: ep100 (0.50) + A100_C6_SWA (0.35) + A100_preC6_SWA (0.15)
  (reuses cached ep100 & A100_C6_SWA from pair_concat_055/cache; extracts A100_preC6_SWA on CUDA!)
- Optional non-double-fitted TTT (--ttt-weight > 0): runs 50-step TTT (lr=3e-4, L2-SP=1e-2) on ep100 & A100_C6_SWA
  and blends ONLY into nn_mix (zero double-fitting in LR!).
- Dual-Head Concat LR (lr_w=0.75): 50% Standard Linear LR (wd=1e-2, ls=0.0) + 50% Cosine Classifier LR (temp=22.0, ls=0.05)
- Exact official symb_unp (0.2) + NCD local_d4 K120 zlib (0.30) + CSLS20 + post_t=0
- Combines with v1 (800 rows) via make_delivery.py -> validated 1600-row UTF-8 LF no-BOM delivery_1600.csv!
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("T1_WORK_DIR", "./data/t1_work"))
B = Path(os.environ.get("T1_INFER_BUNDLE", str(ROOT / "t1_infer_bundle")))
L1 = Path(os.environ.get("T1_L1_DIR", str(Path(__file__).resolve().parents[1] / "l1")))
OFF = B / "off"
NCD = B / "ncd"
HERE = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "pair_concat_055" / "cache"
W_NN, NCD_WEIGHT, CSLS_K, EMB = 0.8, 0.30, 20, 384

os.environ["L1_DIR"] = str(L1)
sys.path[:0] = [str(L1), str(L1 / "tools")]


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_ncd(which: str, nq: int, nc: int) -> np.ndarray:
    with np.load(NCD / f"{which}_len_local_d4_K120_zlib.npz", allow_pickle=False) as L:
        lengths = dict(L)
    c_dc = lengths["c_dc"].astype(np.float64)
    c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1.0)
    owners = lengths["q_owner"]
    gain = -(lengths["c_dc_gq"].astype(np.float64) - c_dc) / c_gq
    assert gain.shape[1] == nc and len(lengths["c_xq"]) == nq and len(owners) == gain.shape[0]
    ncd = np.zeros((nq, nc), dtype=np.float64)
    np.add.at(ncd, owners, gain)
    ncd /= np.maximum(np.bincount(owners, minlength=nq), 1)[:, None]
    return ncd


def ensure_cache(stem: str, ckpt_path: Path, which: str, compact: dict, qids, cids, scorer, metric, model_mu_sd, device) -> dict:
    f = CACHE_DIR / f"{stem}_{which}.npz"
    if f.is_file():
        with np.load(f, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        assert list(map(str, d["qids"])) == qids and list(map(str, d["cids"])) == cids, f"ID mismatch in {f}"
        print(f"  [cache hit] {f.name}", flush=True)
        return {"qzb": d["qzb"], "czb": d["czb"], "qzc": d["qzc"], "czc": d["czc"], "nn_mix": d["nn_mix"]}

    print(f"  [extracting] {stem} on {which}...", flush=True)
    t0 = time.perf_counter()
    mu, sd = model_mu_sd
    model = metric.GoPlayerNet(mu, sd, emb_dim=EMB).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    with torch.no_grad():
        qzb, czb, qzc, czc = scorer.extract_embeddings_dim(model, compact, device, n_tta=8, emb_dim=EMB)
    nv = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
    nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(f, qzb=qzb.astype(np.float32), czb=czb.astype(np.float32),
             qzc=qzc.astype(np.float32), czc=czc.astype(np.float32),
             nn_mix=np.asarray(nn_mix, dtype=np.float64),
             qids=np.array(qids), cids=np.array(cids),
             pool=np.array(which), ckpt=np.array(stem), ckpt_sha256=np.array(sha256(ckpt_path)),
             epoch=np.array(int(state.get("epoch", -1))))
    print(f"  [saved] {f.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    del model; torch.cuda.empty_cache()
    return {"qzb": qzb, "czb": czb, "qzc": qzc, "czc": czc, "nn_mix": nn_mix}


def run_ttt_nn(ckpt_path: Path, compact: dict, metric, model_mu_sd, device, steps=50, lr_ttt=3e-4) -> np.ndarray:
    t0 = time.perf_counter()
    mu, sd = model_mu_sd
    model = metric.GoPlayerNet(mu, sd, emb_dim=EMB).to(device)
    sd0 = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(sd0, strict=True); model.eval()

    def get_feats(coords, side, s72, meta, bs=384):
        cap = {}
        hook = model.fuse_proj.register_forward_pre_hook(lambda mod, inp: cap.__setitem__("x", inp[0]))
        n = len(coords)
        out = torch.empty((8, n, model.fuse_proj[0].in_features), device=device, dtype=torch.float32)
        with torch.no_grad():
            for t in range(8):
                for s in range(0, n, bs):
                    e = min(s + bs, n)
                    model(torch.from_numpy(coords[s:e].astype(np.int64)).to(device),
                          torch.from_numpy(side[s:e]).to(device),
                          torch.from_numpy(s72[s:e]).to(device),
                          torch.from_numpy(meta[s:e]).to(device),
                          sym_ids=torch.full((e - s,), t, device=device, dtype=torch.long))
                    out[t, s:e] = cap["x"].float()
        hook.remove()
        return out

    def head_fwd(feat, meta_t):
        zb = F.normalize(model.fuse_proj(feat).float(), dim=-1)
        zd = model.color_delta(torch.cat([zb, meta_t], dim=-1)).float()
        return zb, F.normalize(zb + model.col_alpha.float() * zd, dim=-1)

    @torch.no_grad()
    def emb(feats, meta_t):
        ab = torch.zeros((feats.shape[1], EMB), device=device); ac = torch.zeros_like(ab)
        for t in range(8):
            zb, zc = head_fwd(feats[t], meta_t); ab += zb; ac += zc
        return F.normalize(ab, dim=-1).cpu().numpy(), F.normalize(ac, dim=-1).cpu().numpy()

    fc = get_feats(compact["c_coords"], compact["c_side"], compact["c_s72"], compact["c_meta"])
    fq = get_feats(compact["q_coords"], compact["q_side"], compact["q_s72"], compact["q_meta"])
    mc_t = torch.from_numpy(compact["c_meta"]).float().to(device)
    mq_t = torch.from_numpy(compact["q_meta"]).float().to(device)
    c_sl = compact["c_slices"]
    y_c = torch.from_numpy(np.concatenate([np.full(int(e) - int(s), i) for i, (s, e) in enumerate(c_sl)])).long().to(device)

    czb0, czc0 = emb(fc, mc_t)
    init_b = np.stack([czb0[int(s):int(e)].mean(0) for s, e in c_sl]); init_b /= np.maximum(np.linalg.norm(init_b, axis=1, keepdims=True), 1e-12)
    init_c = np.stack([czc0[int(s):int(e)].mean(0) for s, e in c_sl]); init_c /= np.maximum(np.linalg.norm(init_c, axis=1, keepdims=True), 1e-12)

    tr_params = []
    for n, p in model.named_parameters():
        on = n.startswith("fuse_proj.4.") or n.startswith("color_delta.2.")
        p.requires_grad_(on)
        if on: tr_params.append(p)
    ref = [p.detach().clone() for p in tr_params]
    Wb = torch.nn.Parameter(torch.from_numpy(init_b).float().to(device))
    Wc = torch.nn.Parameter(torch.from_numpy(init_c).float().to(device))
    torch.manual_seed(0)
    opt = torch.optim.AdamW([{"params": tr_params}, {"params": [Wb, Wc]}], lr=lr_ttt, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad()
        v = torch.randint(0, 8, (fc.shape[1],), device=device)
        zb, zc = head_fwd(fc[v, torch.arange(fc.shape[1], device=device)], mc_t)
        loss = (F.cross_entropy((zb @ F.normalize(Wb, dim=1).T) * 16.0, y_c)
                + 0.3 * F.cross_entropy((zc @ F.normalize(Wc, dim=1).T) * 16.0, y_c)
                + 1e-2 * sum(((p - r) ** 2).sum() for p, r in zip(tr_params, ref)))
        loss.backward(); opt.step()

    czb, czc = emb(fc, mc_t); qzb, qzc = emb(fq, mq_t)
    nv = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
    nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
    print(f"  [TTT] {ckpt_path.name} done in {time.perf_counter()-t0:.1f}s", flush=True)
    del model, fc, fq; torch.cuda.empty_cache()
    return nn_mix


def pool_logreg(qx, cx, q_sl, c_sl, device, wd=1e-2, steps=300, ls=0.0, cosine=False, temp=22.0):
    y = torch.from_numpy(np.concatenate([np.full(int(e) - int(s), i) for i, (s, e) in enumerate(c_sl)])).to(device)
    X = torch.from_numpy(cx).float().to(device)
    Q = torch.from_numpy(qx).float().to(device)
    nc = len(c_sl)
    if not cosine:
        lin = torch.nn.Linear(X.shape[1], nc).to(device)
        with torch.no_grad():
            lin.weight.copy_(torch.from_numpy(np.stack([cx[int(s):int(e)].mean(0) for s, e in c_sl])).float() * 10)
            lin.bias.zero_()
        torch.manual_seed(0)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad(); F.cross_entropy(lin(X), y, label_smoothing=ls).backward(); opt.step()
        with torch.no_grad():
            lp = F.log_softmax(lin(Q), dim=1).cpu().numpy()
    else:
        Xn = F.normalize(X, dim=1); Qn = F.normalize(Q, dim=1)
        W = torch.nn.Parameter(F.normalize(torch.from_numpy(np.stack([cx[int(s):int(e)].mean(0) for s, e in c_sl])).float().to(device), dim=1))
        torch.manual_seed(0)
        opt = torch.optim.AdamW([W], lr=1e-2, weight_decay=wd)
        for _ in range(steps):
            opt.zero_grad(); F.cross_entropy((Xn @ F.normalize(W, dim=1).T) * temp, y, label_smoothing=ls).backward(); opt.step()
        with torch.no_grad():
            lp = F.log_softmax((Qn @ F.normalize(W, dim=1).T) * temp, dim=1).cpu().numpy()
    return np.stack([lp[int(s):int(e)].mean(0) for s, e in q_sl])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr-w", type=float, default=0.75)
    ap.add_argument("--ttt-weight", type=float, default=0.0, help="Blend weight of TTT nn_mix inside nn_ens (0=off)")
    a = ap.parse_args()

    t0 = time.perf_counter()
    a.out.mkdir(parents=True, exist_ok=True)
    scorer = load_mod("ext50_scorer_328", HERE / "score_ext50_ncd_tuning.py")
    os.environ["L1_DIR"] = str(L1)
    metric = load_mod("l1_gpu_metric_328", L1 / "l1_gpu_metric.py")
    sym = load_mod("l1_symbolic_328", L1 / "l1_symbolic_solve.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(L1 / "nn_cache/train_compact.npz", allow_pickle=False) as tr:
        mu_sd = (tr["s72_mean"], tr["s72_std"])

    specs = [
        ("epoch_100", Path(os.environ.get("T1_EPOCH100", str(ROOT / "epoch_100.pt"))), 0.50),
        ("A100_C6_SWA", ROOT / "swa/A100_C6_SWA.pt", 0.35),
        ("A100_preC6_SWA", ROOT / "swa/A100_preC6_SWA.pt", 0.15),
    ]

    preds = {}
    for which in ("pub2", "priv2"):
        print(f"\n=== PROCESSING {which} ===", flush=True)
        compact = dict(np.load(OFF / "nn_cache" / f"official_{which}_compact.npz", allow_pickle=False))
        scores = dict(np.load(OFF / "sym_cache" / f"official_{which}_scores.npz", allow_pickle=False))
        assert np.array_equal(compact["qids"], scores["qids"]) and np.array_equal(compact["cids"], scores["cids"])
        qids = [str(x) for x in scores["qids"].tolist()]
        cids = [str(x) for x in scores["cids"].tolist()]
        symb = sym.compute_named_bundles(scores)["symb_unp"]
        ncd = load_ncd(which, symb.shape[0], symb.shape[1])

        embs = {}
        for stem, ckpt, _ in specs:
            embs[stem] = ensure_cache(stem, ckpt, which, compact, qids, cids, scorer, metric, mu_sd, device)

        nn_raw = sum(w * sym.row_z(embs[stem]["nn_mix"]) for stem, _, w in specs)
        if a.ttt_weight > 0:
            ttt_ep = run_ttt_nn(specs[0][1], compact, metric, mu_sd, device, steps=50, lr_ttt=3e-4)
            ttt_c6 = run_ttt_nn(specs[1][1], compact, metric, mu_sd, device, steps=50, lr_ttt=3e-4)
            nn_ttt = 0.50 * sym.row_z(ttt_ep) + 0.35 * sym.row_z(ttt_c6) + 0.15 * sym.row_z(embs["A100_preC6_SWA"]["nn_mix"])
            nn_ens = (1.0 - a.ttt_weight) * nn_raw + a.ttt_weight * nn_ttt
        else:
            nn_ens = nn_raw

        base = sym.csls(W_NN * nn_ens + (1.0 - W_NN) * symb, CSLS_K)
        final = base + NCD_WEIGHT * sym.row_z(sym.csls(ncd, CSLS_K))

        # Dual-Head Concat LR: 50% Standard (wd=1e-2, ls=0.0) + 50% Cosine (temp=22, ls=0.05)
        qx = np.concatenate([math.sqrt(w) * np.concatenate([embs[stem]["qzb"], embs[stem]["qzc"]], 1) for stem, _, w in specs], 1)
        cx = np.concatenate([math.sqrt(w) * np.concatenate([embs[stem]["czb"], embs[stem]["czc"]], 1) for stem, _, w in specs], 1)
        lz_std = sym.row_z(sym.csls(pool_logreg(qx, cx, compact["q_slices"], compact["c_slices"], device, wd=1e-2, ls=0.0, cosine=False), CSLS_K))
        lz_cos = sym.row_z(sym.csls(pool_logreg(qx, cx, compact["q_slices"], compact["c_slices"], device, wd=1e-2, ls=0.05, cosine=True, temp=22.0), CSLS_K))
        lz = 0.5 * lz_std + 0.5 * lz_cos
        final = final + a.lr_w * base.std() * lz

        p = a.out / f"preds_{which}_t1_29.csv"
        scorer.write_preds(p, qids, cids, final)
        preds[which] = p
        print(f"  wrote {p} (sha256={sha256(p)[:12]}...)", flush=True)

    dl = a.out / "delivery_1600.csv"
    subprocess.check_call([sys.executable, str(HERE / "make_delivery.py"),
                           "--v1", str(B / "submission_task1_v1.csv"),
                           "--pub2", str(preds["pub2"]),
                           "--priv2", str(preds["priv2"]),
                           "--out", str(dl)])
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {dl} (sha256={sha256(dl)})", flush=True)


if __name__ == "__main__":
    main()
