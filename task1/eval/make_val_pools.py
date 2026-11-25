"""T1 驗證題：用 ep100 沒看過的外部棋手，照官方新題格式出 3 個池。

每池：600 位候選 × 10 盤參考；400 題，K=1/2/3/5 各 100；每題的 K 盤查詢來自某位候選、且不與其參考盤重疊。
輸出 <out>/val_pool{i}.npz：q_coords/q_side/q_s72/q_meta（查詢盤）、q_owner（題號）、q_K、truth（候選索引）、
c_coords/...（參考盤）、c_owner（候選索引），以及 cand_pids。
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

KS = (1, 2, 3, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--pids", type=Path, required=True)
    ap.add_argument("--seen-pids", type=Path, required=True, help="ep100 訓練名單（排除）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--replace", action="store_true", help="題目主人有放回抽樣（同一人可對應多題，符合官方說明）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.npz)
    pid_idx = z["pid_idx"]
    pids = json.load(open(a.pids, encoding="utf-8"))
    seen = set(json.load(open(a.seen_pids, encoding="utf-8")))
    order = np.argsort(pid_idx, kind="stable")
    bounds = np.searchsorted(pid_idx[order], np.arange(len(pids) + 1))
    unseen = [i for i, p in enumerate(pids) if p not in seen and p.startswith(("fox_", "ogs_", "nngs_"))
              and bounds[i + 1] - bounds[i] >= 15]
    print(f"未見過且 ≥15 盤的外部棋手：{len(unseen)}", flush=True)
    need = 600 * a.pools
    if len(unseen) < need:
        raise SystemExit(f"人數不足：需 {need}")
    rng = np.random.default_rng(a.seed)
    rng.shuffle(unseen)
    arrs = {k: z[k] for k in ("coords", "side", "s72", "meta")}
    for pi in range(a.pools):
        cands = unseen[pi * 600:(pi + 1) * 600]
        c_rows, c_own, q_rows, q_own, q_K, truth = [], [], [], [], [], []
        ref_left = {}
        for ci, p in enumerate(cands):
            rows = order[bounds[p]:bounds[p + 1]].copy()
            rng.shuffle(rows)
            c_rows += rows[:10].tolist(); c_own += [ci] * 10
            ref_left[ci] = rows[10:]
        Ks = np.repeat(KS, 100)
        if a.replace:
            owners = []
            for K in Ks:
                while True:
                    ci = int(rng.integers(600))
                    if len(ref_left[ci]) >= K:
                        owners.append(ci); break
        else:
            owners = rng.choice(600, size=400, replace=False)  # 每題一位不同的候選
        for qi, (ci, K) in enumerate(zip(owners, Ks)):
            pick = ref_left[int(ci)][:K]
            ref_left[int(ci)] = ref_left[int(ci)][K:]
            assert len(pick) == K
            q_rows += pick.tolist(); q_own += [qi] * K; q_K.append(int(K)); truth.append(int(ci))
        assert not set(q_rows) & set(c_rows)
        c_rows, q_rows = np.array(c_rows), np.array(q_rows)
        out = {f"c_{k}": v[c_rows] for k, v in arrs.items()} | {f"q_{k}": v[q_rows] for k, v in arrs.items()}
        out.update(c_owner=np.array(c_own, np.int32), q_owner=np.array(q_own, np.int32),
                   q_K=np.array(q_K, np.int16), truth=np.array(truth, np.int32),
                   cand_pids=np.array([pids[p] for p in cands]))
        np.savez(a.out / f"val_pool{pi}.npz", **out)
        print(f"pool{pi}：不同主人 {len(set(map(int, owners)))}、候選 600、題 400、查詢盤 {len(q_rows)}、參考盤 {len(c_rows)}", flush=True)


if __name__ == "__main__":
    main()
