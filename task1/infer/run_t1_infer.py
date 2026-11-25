"""T1 推論（可攜版）：與 run_t435_submit.py 相同的 T1-29 組合，但所有路徑都相對於 bundle 資料夾，169／Linux 可直接跑。

組合：NN（emb384）0.8 + 符號 0.2 → CSLS20，再 + 0.30 × row_z(CSLS20(NCD local_d4 K120 zlib))。
只算官方新題 pub2、priv2（全量 refit 後 tuning 不是乾淨分數，略過），再用 make_delivery.py 併成 1600 列。
只做推論，不做反向傳播。

bundle 結構（解壓後）：
  run_t1_infer.py  score_ext50_ncd_tuning.py  make_delivery.py  submission_task1_v1.csv
  l1/   （l1_gpu_metric.py、l1_symbolic_solve.py、tools/、nn_cache/train_compact.npz、sim2_cache/ 等）
  off/  nn_cache/official_{pub2,priv2}_compact.npz、sym_cache/official_{pub2,priv2}_scores.npz
  ncd/  {pub2,priv2}_len_local_d4_K120_zlib.npz

用法：
  python run_t1_infer.py --ckpt <latest.pt 或 epoch_XXX.pt> --out <輸出資料夾>
輸出：preds_pub2_t1_29.csv、preds_priv2_t1_29.csv、delivery_1600.csv、result.json
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path

import numpy as np
import torch

B = Path(__file__).resolve().parent
L1 = B / "l1"
OFF = B / "off"
NCD = B / "ncd"
W_NN, NCD_WEIGHT, CSLS_K, EMB = 0.8, 0.30, 20, 384
os.environ["L1_DIR"] = str(L1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def dsl(a, t):
    """Dual softmax（驗證池 3 池皆勝；作用在最終分數上）。"""
    x = np.asarray(a, np.float64)
    b = 0.5 * ((x - x.mean(1, keepdims=True)) / np.maximum(x.std(1, keepdims=True), 1e-12)
               + (x - x.mean(0, keepdims=True)) / np.maximum(x.std(0, keepdims=True), 1e-12)) * t
    return (b - np.logaddexp.reduce(b, axis=1, keepdims=True)) + (b - np.logaddexp.reduce(b, axis=0, keepdims=True))


POST_T = 3.0  # 由 --post-t 覆寫；0 = 關閉
LR_W = 0.0  # 由 --lr-w 覆寫；每池 600 類邏輯迴歸（官方 Q15：用候選標籤），0 = 關閉


def pool_logreg(qx, cx, q_sl, c_sl, device, wd=1e-2, steps=300):
    """每池以候選 10 盤訓練 600 類 L2 邏輯迴歸（GPU，centroid 初始化），題目分數 = 各盤 log 機率平均。"""
    y = torch.from_numpy(np.concatenate([np.full(int(e) - int(s), i) for i, (s, e) in enumerate(c_sl)])).to(device)
    X = torch.from_numpy(cx).float().to(device)
    lin = torch.nn.Linear(X.shape[1], len(c_sl)).to(device)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(np.stack([cx[int(s):int(e)].mean(0) for s, e in c_sl])).float() * 10)
        lin.bias.zero_()
    torch.manual_seed(0)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); torch.nn.functional.cross_entropy(lin(X), y).backward(); opt.step()
    with torch.no_grad():
        lp = torch.log_softmax(lin(torch.from_numpy(qx).float().to(device)), 1).cpu().numpy()
    return np.stack([lp[int(s):int(e)].mean(0) for s, e in q_sl])


def score_set(which, out, scorer, metric, sym, model, device):
    compact = dict(np.load(OFF / "nn_cache" / f"official_{which}_compact.npz", allow_pickle=False))
    scores = dict(np.load(OFF / "sym_cache" / f"official_{which}_scores.npz", allow_pickle=False))
    if not (np.array_equal(compact["qids"], scores["qids"]) and np.array_equal(compact["cids"], scores["cids"])):
        raise SystemExit(f"{which}: NN／符號的 ID 順序不同")
    qids = [str(x) for x in scores["qids"].tolist()]
    cids = [str(x) for x in scores["cids"].tolist()]
    with torch.no_grad():
        qzb, czb, qzc, czc = scorer.extract_embeddings_dim(model, compact, device, n_tta=8, emb_dim=EMB)
    nv = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
    nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
    symb = sym.compute_named_bundles(scores)["symb_unp"]
    base = sym.csls(W_NN * nn_mix + (1.0 - W_NN) * symb, CSLS_K)
    with np.load(NCD / f"{which}_len_local_d4_K120_zlib.npz", allow_pickle=False) as L:
        lengths = dict(L)
    c_dc = lengths["c_dc"].astype(np.float64)
    c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1.0)
    owners = lengths["q_owner"]
    gain = -(lengths["c_dc_gq"].astype(np.float64) - c_dc) / c_gq
    nq, nc = symb.shape
    if gain.shape[1] != nc or len(lengths["c_xq"]) != nq or len(owners) != gain.shape[0]:
        raise SystemExit(f"{which}: NCD 快取形狀不符")
    ncd = np.zeros((nq, nc), dtype=np.float64)
    np.add.at(ncd, owners, gain)
    ncd /= np.maximum(np.bincount(owners, minlength=nq), 1)[:, None]
    final = base + NCD_WEIGHT * sym.row_z(sym.csls(ncd, CSLS_K))
    if LR_W > 0:
        lr = pool_logreg(np.concatenate([qzb, qzc], 1), np.concatenate([czb, czc], 1),
                         compact["q_slices"], compact["c_slices"], device)
        final = final + LR_W * base.std() * sym.row_z(sym.csls(lr, CSLS_K))
    if POST_T > 0:
        final = dsl(final, POST_T)
    p = out / f"preds_{which}_t1_29.csv"
    scorer.write_preds(p, qids, cids, final)
    return p, len(qids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lr-w", type=float, default=0.0, help="每池邏輯迴歸權重；驗證池 0.5 兩種出題假設皆勝（+0.020～+0.025 reward）")
    ap.add_argument("--post-t", type=float, default=0.0, help="DSL 溫度；0 = 關閉（T1-29 原版）。同人多題時 DSL 會扣分，先用 public 驗證")
    a = ap.parse_args()
    ap2 = None
    global POST_T, LR_W
    POST_T = a.post_t
    LR_W = a.lr_w
    a.out.mkdir(parents=True, exist_ok=True)
    scorer = load("ext50_scorer_328", B / "score_ext50_ncd_tuning.py")
    os.environ["L1_DIR"] = str(L1)  # scorer 載入時會改寫 L1_DIR，這裡改回 bundle 路徑
    sys.path[:0] = [str(L1), str(L1 / "tools")]
    metric = load("l1_gpu_metric_328", L1 / "l1_gpu_metric.py")
    sym = load("l1_symbolic_328", L1 / "l1_symbolic_solve.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"推論裝置：{device}", flush=True)
    with np.load(L1 / "nn_cache" / "train_compact.npz", allow_pickle=False) as tr:
        s72_mean, s72_std = tr["s72_mean"], tr["s72_std"]
    model = metric.GoPlayerNet(s72_mean, s72_std, emb_dim=EMB).to(device)
    state = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    rep = {"lr_w": LR_W, "post_t": POST_T, "ckpt": str(a.ckpt), "ckpt_sha256": sha256(a.ckpt), "ckpt_epoch": state.get("epoch"), "sets": {}}
    preds = {}
    for which in ("pub2", "priv2"):
        p, n = score_set(which, a.out, scorer, metric, sym, model, device)
        preds[which] = p
        rep["sets"][which] = {"rows": n, "sha256": sha256(p)}
        print(f"{which}: rows={n} sha256={rep['sets'][which]['sha256']}", flush=True)
    dl = a.out / "delivery_1600.csv"
    subprocess.check_call([sys.executable, str(B / "make_delivery.py"), "--v1", str(B / "submission_task1_v1.csv"),
                           "--pub2", str(preds["pub2"]), "--priv2", str(preds["priv2"]), "--out", str(dl)])
    rep["delivery_sha256"] = sha256(dl)
    (a.out / "result.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"delivery_1600.csv sha256={rep['delivery_sha256']}", flush=True)


if __name__ == "__main__":
    main()
