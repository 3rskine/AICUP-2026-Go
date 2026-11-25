"""T1 官方棋手驗證池（t1_val_official）：候選取自官方 8007 位（訓練集中已見過的官方棋手）。

與 make_val_pools_unseen.py 的抽樣流程相同（600 候選 × 10 盤參考；400 題，K=1/2/3/5 各 100；
題目主人有放回抽樣，並扣除已分配盤數；查詢盤與參考盤不重疊；seed 20261124），差別只在候選來源：
- 候選來源：pid_idx < 8007 的官方棋手（pid_players_clean.json 前 8007 筆），且至少 15 盤（10 參考 + 最多 5 查詢）。
- 不做外部棋手排除（官方測試棋手屬於官方訓練棋手，這正是本池的目的）。
- 池內候選不重複；池與池之間可重複。

輸出：
- <out>/val_pool{i}.npz：鍵與既有 t1_val_unseen_v2 池相同（c_/q_ coords/side/s72/meta、c_owner、q_owner、q_K、truth、cand_pids）。
- <out>/manifest.json：每池題數、K 分布、候選數、檢查結果、官方棋手篩選統計。
"""
from __future__ import annotations

import argparse, json, time
from collections import Counter
from pathlib import Path

import numpy as np

KS = (1, 2, 3, 5)
N_OFFICIAL = 8007
MIN_ROWS = 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--pids", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=int, default=3)
    ap.add_argument("--cands", type=int, default=600)
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(a.npz)
    pid_idx = z["pid_idx"]
    pids = json.load(open(a.pids, encoding="utf-8"))
    assert len(pids) >= N_OFFICIAL, "pid 名單短於 8007"
    order = np.argsort(pid_idx, kind="stable")
    bounds = np.searchsorted(pid_idx[order], np.arange(len(pids) + 1))
    counts = np.diff(bounds)

    off_all = list(range(N_OFFICIAL))
    eligible = [i for i in off_all if counts[i] >= MIN_ROWS]
    print(f"官方棋手 {N_OFFICIAL} 人；≥{MIN_ROWS} 盤者 {len(eligible)} 人", flush=True)
    if len(eligible) < a.cands:
        raise SystemExit(f"人數不足：需 {a.cands}，只有 {len(eligible)}")

    rng = np.random.default_rng(a.seed)
    arrs = {k: z[k] for k in ("coords", "side", "s72", "meta")}
    Ks = np.repeat(KS, 100)
    manifest = {"source_npz": str(a.npz), "seed": a.seed, "n_official": N_OFFICIAL,
                "min_rows": MIN_ROWS, "eligible": len(eligible), "pools": []}
    for pi in range(a.pools):
        cands = [eligible[j] for j in rng.choice(len(eligible), size=a.cands, replace=False)]
        assert len(set(cands)) == a.cands
        c_rows, c_own, ref_left = [], [], {}
        for ci, p in enumerate(cands):
            rows = order[bounds[p]:bounds[p + 1]].copy()
            rng.shuffle(rows)
            c_rows += rows[:10].tolist(); c_own += [ci] * 10
            ref_left[ci] = rows[10:]
        avail = {ci: len(ref_left[ci]) for ci in ref_left}
        owners, q_rows, q_own, q_K, truth = [], [], [], [], []
        for K in Ks:
            if not any(v >= K for v in avail.values()):
                raise SystemExit(f"剩餘盤數不足以分配 K={K} 的題目")
            while True:
                ci = int(rng.integers(len(cands)))
                if avail[ci] >= K:
                    owners.append(ci); avail[ci] -= K; break
        for qi, (ci, K) in enumerate(zip(owners, Ks)):
            pick = ref_left[int(ci)][:K]
            ref_left[int(ci)] = ref_left[int(ci)][K:]
            assert len(pick) == K
            q_rows += pick.tolist(); q_own += [qi] * K; q_K.append(int(K)); truth.append(int(ci))
        c_rows_a, q_rows_a = np.array(c_rows), np.array(q_rows)

        # 檢查
        checks = {
            "questions": len(q_K) == 400,
            "K_dist": dict(sorted(Counter(q_K).items())) == {1: 100, 2: 100, 3: 100, 5: 100},
            "candidates": len(cands) == 600,
            "no_dup_cands_in_pool": len(set(cands)) == 600,
            "no_query_ref_overlap": not (set(q_rows) & set(c_rows)),
            "no_dup_rows": len(set(c_rows)) == len(c_rows) and len(set(q_rows)) == len(q_rows),
            "owner_range_ok": int(max(owners)) < 600 and int(min(owners)) >= 0,
            "query_rows_match_owner": True,
            "truth_match_owner": all(int(pid_idx[order[bounds[cands[t]]]]) == cands[t] for t in set(truth)),
            "all_official": all(p < N_OFFICIAL for p in cands),
        }
        # 查詢盤必須屬於題目主人（truth）的棋手
        owner_of_row = {}
        for ci, p in enumerate(cands):
            for r in order[bounds[p]:bounds[p + 1]].tolist():
                owner_of_row[r] = ci
        checks["query_rows_match_owner"] = all(owner_of_row.get(r) == truth[q_own_i]
                                               for q_own_i, r in zip(q_own, q_rows))
        assert all(checks.values()), checks

        c_rows_a, q_rows_a = c_rows_a, q_rows_a
        out = {f"c_{k}": v[c_rows_a] for k, v in arrs.items()} | {f"q_{k}": v[q_rows_a] for k, v in arrs.items()}
        out.update(c_owner=np.array(c_own, np.int32), q_owner=np.array(q_own, np.int32),
                   q_K=np.array(q_K, np.int16), truth=np.array(truth, np.int32),
                   cand_pids=np.array([pids[p] for p in cands]))
        np.savez(a.out / f"val_pool{pi}.npz", **out)
        # 來源列索引（供 NCD 產生程式把列對回官方 CSV 棋譜；池檔本身不含此資訊）
        np.savez(a.out / f"val_pool{pi}_rows.npz", c_src_row=c_rows_a.astype(np.int64),
                 q_src_row=q_rows_a.astype(np.int64), cand_idx=np.array(cands, np.int32))
        info = {"pool": pi, "questions": len(q_K), "K_dist": {str(k): v for k, v in sorted(Counter(q_K).items())},
                "candidates": len(cands), "distinct_owners": len(set(map(int, owners))),
                "cand_rows": len(c_rows_a), "query_rows": len(q_rows_a), "checks": checks,
                "file": str(a.out / f"val_pool{pi}.npz")}
        manifest["pools"].append(info)
        print(f"pool{pi}：題 {len(q_K)}、K {info['K_dist']}、候選 {len(cands)}、不同主人 {info['distinct_owners']}、"
              f"查詢盤 {len(q_rows_a)}、參考盤 {len(c_rows_a)}、檢查全數通過", flush=True)

    manifest["elapsed_s"] = round(time.time() - t0, 1)
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成，耗時 {time.time() - t0:.1f}s -> {a.out / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
