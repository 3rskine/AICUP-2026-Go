"""T1 ensemble 驗證：比較多個 ckpt 的 NN 分數與邏輯迴歸（LR）融合方式，在乾淨驗證池上評分。

用法：
  python ens_val.py --ckpts a.pt b.pt --pools DIR --out DIR --lr-ws 0.5 0.7 1.0

流程：
1. 每個 ckpt：載入模型（相容 {"model": ...} 的 SWA 匯出檔與純 state_dict），用
   scorer.extract_embeddings_dim 做 8-TTA embedding（與 run_val.py 相同）。結果快取於
   <out>/<ckpt_stem>/<pool>_emb.npz，下次直接讀取。
2. NN 分數與 run_val.py 相同：0.70*(0.65 cent+0.35 samec)+0.30*(0.65 g2g+0.35 g2g_col)。
3. LR 與 lr_variants_val.py 相同：fit() 為邏輯迴歸（類別 = 候選，輸入 [czb, czc]），
   查詢端 log_softmax 後對每題取平均。fit() 由該檔複製（該檔模組層級會直接跑實驗，無法 import）。
4. 變體（每池、每個 lr_w；另加 lr_w=0 的純 NN 基準）：
   - single:<ckpt>：單一模型，csls(NN_i,20) + w*std*row_z(csls(LR_i,20))
   - ens_score：NN 先各自 row_z 再平均；LR 項為各模型 row_z(csls(LR_i,20)) 的平均
   - ens_concat：NN 同 ens_score；LR 吃各模型 [czb,czc] 串接後的單一 LR
5. 指標：官方 reward（run_val.load_eval），分池報告，並給全池平均。
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# run_val.py 的 main() 有 __main__ 保護，import 安全；取得 bundle 路徑、載入器、slices、reward
from run_val import B, L1, load, load_eval, slices  # noqa: E402
import postproc as pp  # noqa: E402

dev = torch.device("cuda")
EMB_DIM = 384


def fit(cx, c_sl, ls=0.0, wd=1e-2, mlp=False, steps=300):
    """邏輯迴歸：輸入參考盤 embedding cx，標籤為候選索引；權重初始化為各候選均值 ×10。與 lr_variants_val.py 相同。"""
    y = torch.from_numpy(np.concatenate([np.full(e - s, i, dtype=np.int64) for i, (s, e) in enumerate(c_sl)])).to(dev)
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
    if net:
        net.eval()
    return lambda q: f(torch.from_numpy(q).float().to(dev)).detach()


def agg_mean(logits, q_sl):
    """每題：各盤 log_softmax 後取平均（與 lr_variants_val.py 的 agg(..., 'mean') 相同）。"""
    lp = torch.log_softmax(logits, 1).cpu().numpy()
    return np.stack([lp[s:e].mean(0) for s, e in q_sl])


def nn_score(metric, qb, cb, qc, cc, comp):
    """NN 分數組合，與 run_val.py 的 nn_score 相同。"""
    nv = metric.score_neural_pool(qb, cb, qc, cc, comp)
    return 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])


def build_comp(z):
    """組裝 comp，與 run_val.py 相同。"""
    comp = {k: z[k] for k in z if k[:2] in ("q_", "c_")}
    comp["q_slices"], comp["c_slices"] = slices(z["q_owner"]), slices(z["c_owner"])
    comp["q_colors"] = (z["q_meta"][:, 0] > 0.5).astype(np.int64)
    comp["c_colors"] = (z["c_meta"][:, 0] > 0.5).astype(np.int64)
    return comp


def load_model(ckpt, metric, mu, sd):
    """載入模型。SWA 匯出檔為 {"model": state, "epoch": ..., ...}，也相容純 state_dict。"""
    model = metric.GoPlayerNet(mu, sd, emb_dim=EMB_DIM).to(dev)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", type=Path, nargs="+", required=True)
    ap.add_argument("--pools", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr-ws", type=float, nargs="+", default=[0.5, 0.7, 1.0])
    a = ap.parse_args()
    stems = [c.stem for c in a.ckpts]
    if len(set(stems)) != len(stems):
        raise SystemExit(f"ckpt 檔名重複，快取會互相覆蓋：{stems}")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    os.environ["L1_DIR"] = str(L1)
    scorer = load("scorer_v", B / "score_ext50_ncd_tuning.py")
    os.environ["L1_DIR"] = str(L1)
    metric = load("metric_v", L1 / "l1_gpu_metric.py")
    with np.load(L1 / "nn_cache" / "train_compact.npz") as tr:
        mu, sd = tr["s72_mean"], tr["s72_std"]

    pools = []
    for pf in sorted(a.pools.glob("val_pool*.npz")):
        z = dict(np.load(pf))
        pools.append({"name": pf.stem, "z": z, "comp": build_comp(z)})
    if not pools:
        raise SystemExit(f"{a.pools} 內沒有 val_pool*.npz")
    print(f"池數 {len(pools)}，ckpt 數 {len(a.ckpts)}", flush=True)

    # 1. 每個 ckpt 的 8-TTA embedding（有快取且列數吻合就直接讀）
    emb = {}  # emb[(ckpt_stem, pool_name)] = (qzb, czb, qzc, czc)
    for ck in a.ckpts:
        cdir = a.out / ck.stem
        cdir.mkdir(parents=True, exist_ok=True)
        model = None
        for p in pools:
            cache = cdir / f"{p['name']}_emb.npz"
            hit = None
            if cache.is_file():
                e = np.load(cache)
                if e["qzb"].shape[0] == len(p["z"]["q_owner"]) and e["czb"].shape[0] == len(p["z"]["c_owner"]):
                    hit = tuple(e[k] for k in ("qzb", "czb", "qzc", "czc"))
            if hit is None:
                if model is None:
                    model = load_model(ck, metric, mu, sd)
                with torch.no_grad():
                    hit = tuple(np.asarray(x) for x in scorer.extract_embeddings_dim(model, p["comp"], dev, n_tta=8, emb_dim=EMB_DIM))
                np.savez(cache, qzb=hit[0], czb=hit[1], qzc=hit[2], czc=hit[3])
                print(f"  {ck.stem} {p['name']}：embedding 完成", flush=True)
            emb[(ck.stem, p["name"])] = hit
        del model
        torch.cuda.empty_cache()
    t_emb = time.time() - t0
    print(f"embedding 階段完成，耗時 {t_emb:.1f}s", flush=True)

    # 2. 每池：各模型的 NN 分數與 LR，串接 LR，再組合各變體
    res = {}  # res[(variant, lr_w)][pool_name] = load_eval 結果

    def put(variant, w, pool_name, M, truth, sizes):
        res.setdefault((variant, w), {})[pool_name] = load_eval(M, truth, sizes)

    for p in pools:
        name, z, comp = p["name"], p["z"], p["comp"]
        truth, sizes = z["truth"], z["q_K"].astype(int)
        q_sl, c_sl = comp["q_slices"], comp["c_slices"]
        nn_list, lr_list = [], []
        for ck in a.ckpts:
            qzb, czb, qzc, czc = emb[(ck.stem, name)]
            nn_list.append(nn_score(metric, qzb, czb, qzc, czc, comp))
            cx = np.concatenate([czb, czc], 1); qx = np.concatenate([qzb, qzc], 1)
            lr_list.append(agg_mean(fit(cx, c_sl)(qx), q_sl))
        # 串接 LR：各模型 [czb, czc] 接在一起，訓練一個 LR
        cx_cat = np.concatenate([np.concatenate([emb[(ck.stem, name)][1], emb[(ck.stem, name)][3]], 1) for ck in a.ckpts], 1)
        qx_cat = np.concatenate([np.concatenate([emb[(ck.stem, name)][0], emb[(ck.stem, name)][2]], 1) for ck in a.ckpts], 1)
        lr_cat = agg_mean(fit(cx_cat, c_sl)(qx_cat), q_sl)

        # 單一模型
        for ck, nn, L in zip(a.ckpts, nn_list, lr_list):
            base = pp.csls(nn, 20)
            lr_term = pp.row_z(pp.csls(L, 20))
            put(f"single:{ck.stem}", 0.0, name, base, truth, sizes)
            for w in a.lr_ws:
                put(f"single:{ck.stem}", w, name, base + w * base.std() * lr_term, truth, sizes)

        # 集成：NN 分數先 row_z 再平均
        nn_mix = np.mean([pp.row_z(x) for x in nn_list], axis=0)
        base_e = pp.csls(nn_mix, 20)
        lr_mean = np.mean([pp.row_z(pp.csls(L, 20)) for L in lr_list], axis=0)
        lr_cat_term = pp.row_z(pp.csls(lr_cat, 20))
        put("ens_score", 0.0, name, base_e, truth, sizes)
        put("ens_concat", 0.0, name, base_e, truth, sizes)
        for w in a.lr_ws:
            put("ens_score", w, name, base_e + w * base_e.std() * lr_mean, truth, sizes)
            put("ens_concat", w, name, base_e + w * base_e.std() * lr_cat_term, truth, sizes)
        print(f"  {name} 評分完成", flush=True)

    # 3. 表格（每池 reward，與全池平均）
    pool_names = [p["name"] for p in pools]
    variants = [f"single:{c.stem}" for c in a.ckpts] + ["ens_score", "ens_concat"]
    lines = ["| variant | lr_w | mean reward | " + " | ".join(pool_names) + " |",
             "|---|---|---|" + "---|" * len(pool_names)]
    summary = []
    for v in variants:
        for w in [0.0] + a.lr_ws:
            per = [res[(v, w)][pn]["reward"] for pn in pool_names]
            lines.append(f"| {v} | {w:g} | {np.mean(per):.4f} | " + " | ".join(f"{x:.4f}" for x in per) + " |")
            summary.append({"variant": v, "lr_w": w, "mean_reward": float(np.mean(per)),
                            "per_pool": {pn: res[(v, w)][pn] for pn in pool_names}})
    table = "\n".join(lines)
    print(table, flush=True)
    (a.out / "ens_val_summary.md").write_text(table + "\n", encoding="utf-8")
    (a.out / "ens_val_results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"全部完成，總耗時 {time.time() - t0:.1f}s（embedding 階段 {t_emb:.1f}s）", flush=True)


if __name__ == "__main__":
    main()
