"""加權 score 模式集成：對已快取的 embedding 計算 NN + LR 加權融合，並以官方 reward 評分（三池平均）。

只讀既有快取（ens_v3_three）與驗證池（t1_val_unseen），不訓練、不做 TTA 推論、不碰遠端主機。
"""
import os
import sys
from pathlib import Path

import numpy as np

ENS_DIR = Path(r"<WORKSPACE>\AICUP-2026-Go\members\3rskine\code\T-435-t1-full-refit\eval")
sys.path.insert(0, str(ENS_DIR))
from ens_val import nn_score, fit, agg_mean, build_comp  # noqa: E402
from run_val import L1, load, load_eval  # noqa: E402
import postproc as pp  # noqa: E402

T1 = Path(r"<WORKSPACE>\t1_work")
CACHE = T1 / "ens_v3_three"
POOLS = T1 / "t1_val_unseen"
OUT = T1 / "weighted_ens_results.md"

CKPTS = ["epoch_070", "3060_ep15", "3090_ep15"]  # A100 epoch_070, 3060_ep15, 3090_ep15
POOL_NAMES = ["val_pool0", "val_pool1", "val_pool2"]
WEIGHTS = [(1, 0, 0), (1, 0.1, 0.1), (1, 0.25, 0.25), (1, 0.25, 0), (1, 0, 0.25), (1, 0.5, 0.5), (0.6, 0.2, 0.2)]
LR_WS = [0.0, 0.7, 1.0]  # 0.0 為純 NN 參考


def main():
    os.environ["L1_DIR"] = str(L1)
    metric = load("metric_v", L1 / "l1_gpu_metric.py")

    res = {}  # res[(key, lr_w)][pool] = reward ; key = weight tuple 或 "A100單模(ens_val)"
    for pn in POOL_NAMES:
        z = dict(np.load(POOLS / f"{pn}.npz"))
        comp = build_comp(z)
        truth, sizes = z["truth"], z["q_K"].astype(int)
        q_sl, c_sl = comp["q_slices"], comp["c_slices"]

        nn_raw, lr_raw = [], []
        for ck in CKPTS:
            e = np.load(CACHE / ck / f"{pn}_emb.npz")
            qzb, czb, qzc, czc = e["qzb"], e["czb"], e["qzc"], e["czc"]
            if qzb.shape[0] != len(z["q_owner"]) or czb.shape[0] != len(z["c_owner"]):
                raise SystemExit(f"快取列數與驗證池不符：{ck} {pn}")
            nn_raw.append(nn_score(metric, qzb, czb, qzc, czc, comp))
            cx = np.concatenate([czb, czc], 1)
            qx = np.concatenate([qzb, qzc], 1)
            lr_raw.append(agg_mean(fit(cx, c_sl)(qx), q_sl))
            print(f"  {pn} {ck}：NN/LR 完成", flush=True)

        rz_nn = [pp.row_z(x) for x in nn_raw]
        rz_lr = [pp.row_z(pp.csls(L, 20)) for L in lr_raw]

        # 對照：單模 A100，與 ens_val.py 單模公式相同（不 row_z NN）
        base_single = pp.csls(nn_raw[0], 20)
        for lw in LR_WS:
            M = base_single if lw == 0 else base_single + lw * base_single.std() * rz_lr[0]
            res.setdefault(("A100單模(ens_val)", lw), {})[pn] = load_eval(M, truth, sizes)["reward"]

        for w in WEIGHTS:
            s = float(sum(w))
            nn_mix = sum(wi * x for wi, x in zip(w, rz_nn)) / s
            lr_mix = sum(wi * x for wi, x in zip(w, rz_lr)) / s
            base = pp.csls(nn_mix, 20)
            for lw in LR_WS:
                M = base if lw == 0 else base + lw * base.std() * lr_mix
                res.setdefault((w, lw), {})[pn] = load_eval(M, truth, sizes)["reward"]

    lines = [
        "# 加權 score 模式集成結果（驗證池 val_pool0-2，官方 reward）",
        "",
        "權重順序：A100 epoch_070, 3060_ep15, 3090_ep15。權重直接取比例後除以總和做加權平均。",
        "",
        "| 權重組合 | lr_w | 平均 reward | val_pool0 | val_pool1 | val_pool2 |",
        "|---|---|---|---|---|---|",
    ]
    keys = [("A100單模(ens_val)", lw) for lw in LR_WS] + [(w, lw) for w in WEIGHTS for lw in LR_WS]
    for key in keys:
        per = [res[key][pn] for pn in POOL_NAMES]
        name = key[0] if isinstance(key[0], str) else str(key[0])
        lines.append(f"| {name} | {key[1]:g} | {np.mean(per):.4f} | "
                     + " | ".join(f"{x:.4f}" for x in per) + " |")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
