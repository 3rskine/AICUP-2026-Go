"""Read-only drift diagnostic for T1 embedding caches (pub2 / priv2).

Reads only; writes drift_diag.md in t1_work.
"""
import glob
import os

import numpy as np

BASE = r"<WORKSPACE>\t1_work"
CACHE = os.path.join(BASE, "pair_concat_055", "cache")
OUT_MD = os.path.join(BASE, "drift_diag.md")
MODELS = ["epoch_100", "A100_C6_SWA"]
SETS = ["pub2", "priv2"]
N_PAIRS = 20000
RNG = np.random.default_rng(20261124)

rows = []  # (model, set, metric, value)
notes = []


def l2n(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def add(model, setname, metric, value):
    rows.append((model, setname, metric, value))
    print(f"[{model}|{setname}] {metric} = {value}", flush=True)


for model in MODELS:
    for s in SETS:
        path = os.path.join(CACHE, f"{model}_{s}.npz")
        if not os.path.exists(path):
            notes.append(f"缺檔：{path}")
            print("MISSING", path, flush=True)
            continue
        d = np.load(path, allow_pickle=True)
        qzb = d["qzb"].astype(np.float64)
        czb = d["czb"].astype(np.float64)
        nn = d["nn_mix"].astype(np.float64)
        print(f"loaded {path} qzb{qzb.shape} czb{czb.shape} nn{nn.shape}", flush=True)

        # 1. candidate centroid offset (on L2-normalized candidate rows)
        cn = l2n(czb)
        c_mean = cn.mean(axis=0)
        add(model, s, "norm of c_mean (L2-normalized czb mean)", f"{np.linalg.norm(c_mean):.6f}")

        # 2. pairwise cos among candidate rows (cids is 600 ids vs 6000 rows,
        #    grouping to 10 per candidate is not verifiable -> use all 6000 rows)
        i = RNG.integers(0, cn.shape[0], N_PAIRS)
        j = RNG.integers(0, cn.shape[0], N_PAIRS)
        keep = i != j
        cos = np.sum(cn[i[keep]] * cn[j[keep]], axis=1)
        add(model, s, "candidate pairwise cos mean (20000 sampled pairs, all 6000 rows)", f"{cos.mean():.6f}")
        add(model, s, "candidate pairwise cos std", f"{cos.std():.6f}")

        # 3. top1 - top2 margin of nn_mix per query row
        srt = np.sort(nn, axis=1)[:, ::-1]
        margin = srt[:, 0] - srt[:, 1]
        add(model, s, "nn_mix top1-top2 margin mean (400 queries, overall)", f"{margin.mean():.6f}")
        add(model, s, "nn_mix top1-top2 margin std", f"{margin.std():.6f}")
        notes.append(
            f"{model}|{s}: 快取的 qids/cids（{d['qids'][0]}…、{d['cids'][0]}…）與官方 val_pool 的 cand_pids（hex）無法對應，"
            "且快取無 q_K，故 margin 只報總體，未依 K 分開。"
        )

        # 4. embedding norms
        add(model, s, "qzb L2 norm mean (raw)", f"{np.linalg.norm(qzb, axis=1).mean():.6f}")
        add(model, s, "czb L2 norm mean (raw)", f"{np.linalg.norm(czb, axis=1).mean():.6f}")

# Official ab_official embeddings check (not available yet)
ab = os.path.join(BASE, "t1_val_official", "ab_official")
if not os.path.isdir(ab):
    notes.append("缺口：t1_val_official\\ab_official 不存在，官方池 val_pool{0,1,2} 的 embedding 部分未計算。")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("# T1 漂移診斷（唯讀）\n\n")
    f.write("| 模型 | 集合 | 指標 | 數值 |\n|---|---|---|---|\n")
    for m, s, k, v in rows:
        f.write(f"| {m} | {s} | {k} | {v} |\n")
    f.write("\n## 缺口與備註\n\n")
    for n in notes:
        f.write(f"- {n}\n")
print("wrote", OUT_MD, flush=True)
