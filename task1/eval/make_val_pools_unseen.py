"""T1 未見過驗證池（val_unseen）：先排除亂碼名字，再照 make_val_pools.py --replace 的邏輯出 3 個池。

流程（抽樣順序與 make_val_pools.py 相同，只多了亂碼名排除這一步）：
1. 亂碼名排除：讀舊訓練名單 pid_players_parent.json，凡含 "�" 或 "?" 的 id，轉成 regex
   （字面字元做 re.escape，亂碼字元換成 ".+"，錨定 ^...$）。字面部分（去掉 fox_/ogs_/nngs_ 前綴、
   扣掉亂碼字元）不足 2 字的 pattern 略過不用。驗證帳號的 id 若與某 pattern 相符（且前綴相同）即排除。
2. 其餘照 make_val_pools.py：600 候選 × 10 盤參考；400 題，K=1/2/3/5 各 100；
   題目主人有放回抽樣；查詢盤不與參考盤重疊；seed 20261124。
輸出 <out>/val_pool{i}.npz，鍵與既有 t1_val_rep 池相同，另加 cand_pids。
"""
from __future__ import annotations

import argparse, json, re, time
from collections import defaultdict
from pathlib import Path

import numpy as np

KS = (1, 2, 3, 5)
PREFIXES = ("fox_", "ogs_", "nngs_")
GARBLED = ("�", "?")  # 亂碼字元：� 為替換字元，? 為編碼失敗後的替代字元


def known_prefix(pid):
    """回傳 id 的已知前綴（沒有則為空字串）。"""
    return next((p for p in PREFIXES if pid.startswith(p)), "")


def garbled_regex(pid):
    """亂碼 id 轉 regex：字面字元做 re.escape，每個亂碼字元換成 .+，錨定 ^...$。"""
    body = "".join(".+" if ch in GARBLED else re.escape(ch) for ch in pid)
    return re.compile("^" + body + "$")


def literal_len(pid):
    """去掉前綴後的字面字元數（不計亂碼字元）。"""
    return sum(1 for ch in pid[len(known_prefix(pid)):] if ch not in GARBLED)


def garbled_exclusion(val_ids, parent_ids):
    """回傳 (用到的 pattern 數, 略過的 pattern 數, {被排除的驗證 id: 命中的舊 id}, 實際命中的 pattern 集合)。"""
    by_pref = defaultdict(list)  # 依前綴分組，前綴不同的 pattern 不比對
    used, skipped = 0, 0
    for p in parent_ids:
        if not any(ch in p for ch in GARBLED):
            continue
        if literal_len(p) < 3:  # 字面不足 3 字，太寬，略過
            skipped += 1
            continue
        by_pref[known_prefix(p)].append((p, garbled_regex(p)))
        used += 1
    excluded, hit = {}, set()
    for v in val_ids:
        for p, rx in by_pref.get(known_prefix(v), []):
            if rx.match(v):
                excluded[v] = p
                hit.add(p)
                break
    return used, skipped, excluded, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--pids", type=Path, required=True)
    ap.add_argument("--rank-map", type=Path, required=True, help="驗證名單排名表（只檢查覆蓋率）")
    ap.add_argument("--seen-pids", type=Path, required=True, help="舊訓練名單：亂碼 pattern 來源，也做精確排除")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pools", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--replace", action="store_true", help="題目主人有放回抽樣（同 make_val_pools.py --replace）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    z = np.load(a.npz)
    print("npz 鍵與形狀：", flush=True)
    for k in z.files:
        print(f"  {k}: shape={z[k].shape} dtype={z[k].dtype}", flush=True)
    pid_idx = z["pid_idx"]
    pids = json.load(open(a.pids, encoding="utf-8"))
    rank_map = json.load(open(a.rank_map, encoding="utf-8"))
    print(f"驗證名單 {len(pids)} 人；rank_map 覆蓋 {sum(p in rank_map for p in pids)} 人", flush=True)

    # 1. 亂碼名排除（pattern 來源：舊訓練名單中含亂碼的 id）
    parent = json.load(open(a.seen_pids, encoding="utf-8"))
    used, skipped, garbled_hit, hit_pats = garbled_exclusion(pids, parent)
    print(f"亂碼 pattern：用到 {used}、略過（字面 <2 字）{skipped}、實際命中至少一個驗證帳號 {len(hit_pats)}", flush=True)
    print(f"亂碼排除的驗證帳號：{len(garbled_hit)} 人，例：", flush=True)
    for v, p in list(garbled_hit.items())[:10]:
        print(f"  {v}  ← 舊 id {p}", flush=True)

    # 1b. 驗證名單內名字含亂碼（"?" 或 U+FFFD）的棋手，抽題前移除
    garbled_names = [p for p in pids if any(ch in p for ch in GARBLED)]
    garbled_name_set = set(garbled_names)
    print(f"名字含亂碼而移除的驗證棋手：{len(garbled_names)} 人，例：{garbled_names[:10]}", flush=True)

    # 2. 精確舊名單排除 + 前綴 + 至少 15 盤
    seen = set(parent)
    order = np.argsort(pid_idx, kind="stable")
    bounds = np.searchsorted(pid_idx[order], np.arange(len(pids) + 1))
    n_exact = sum(p in seen for p in pids)
    unseen = [i for i, p in enumerate(pids)
              if p not in seen and p not in garbled_hit and p not in garbled_name_set
              and p.startswith(PREFIXES) and bounds[i + 1] - bounds[i] >= 15]
    print(f"精確舊名單命中 {n_exact} 人；未見過、未亂碼排除、≥15 盤的外部棋手：{len(unseen)}", flush=True)
    need = 600  # 每池各自從 unseen 抽 600 位候選；池與池之間允許重複
    if len(unseen) < need:
        raise SystemExit(f"人數不足：需 {need}，只有 {len(unseen)}")

    # 抽樣：每池獨立從 unseen 抽 600 位（池內不重複，池間可重複）
    rng = np.random.default_rng(a.seed)
    arrs = {k: z[k] for k in ("coords", "side", "s72", "meta")}
    for pi in range(a.pools):
        cands = [unseen[j] for j in rng.choice(len(unseen), size=600, replace=False)]
        c_rows, c_own, q_rows, q_own, q_K, truth = [], [], [], [], [], []
        ref_left = {}
        for ci, p in enumerate(cands):
            rows = order[bounds[p]:bounds[p + 1]].copy()
            rng.shuffle(rows)
            c_rows += rows[:10].tolist(); c_own += [ci] * 10
            ref_left[ci] = rows[10:]
        Ks = np.repeat(KS, 100)
        if a.replace:
            # 抽樣時就扣掉已分配的盤數。原版 make_val_pools.py 只在抽樣時看剩餘盤數、不扣減，
            # 同一候選被抽到多題時會超額（15 盤的候選剩 5 盤，被抽到 K=3 兩次就超額），這裡修正。
            avail = {ci: len(ref_left[ci]) for ci in ref_left}
            owners = []
            for K in Ks:
                if not any(v >= K for v in avail.values()):
                    raise SystemExit(f"剩餘盤數不足以分配 K={K} 的題目")
                while True:
                    ci = int(rng.integers(len(cands)))
                    if avail[ci] >= K:  # 剩餘盤數不足的候選不能當主人
                        owners.append(ci); avail[ci] -= K; break
        else:
            owners = rng.choice(len(cands), size=400, replace=False)
        for qi, (ci, K) in enumerate(zip(owners, Ks)):
            pick = ref_left[int(ci)][:K]
            ref_left[int(ci)] = ref_left[int(ci)][K:]
            assert len(pick) == K
            q_rows += pick.tolist(); q_own += [qi] * K; q_K.append(int(K)); truth.append(int(ci))
        assert not set(q_rows) & set(c_rows)  # 查詢盤與參考盤不重疊
        c_rows, q_rows = np.array(c_rows), np.array(q_rows)
        out = {f"c_{k}": v[c_rows] for k, v in arrs.items()} | {f"q_{k}": v[q_rows] for k, v in arrs.items()}
        out.update(c_owner=np.array(c_own, np.int32), q_owner=np.array(q_own, np.int32),
                   q_K=np.array(q_K, np.int16), truth=np.array(truth, np.int32),
                   cand_pids=np.array([pids[p] for p in cands]))
        np.savez(a.out / f"val_pool{pi}.npz", **out)
        print(f"pool{pi}：不同主人 {len(set(map(int, owners)))}、候選 {len(cands)}、題 400、"
              f"查詢盤 {len(q_rows)}、參考盤 {len(c_rows)}", flush=True)

    # 排除紀錄（供稽核）
    report = {"patterns_used": used, "patterns_skipped": skipped, "patterns_matched": len(hit_pats),
              "garbled_excluded": garbled_hit, "garbled_name_dropped": len(garbled_names),
              "exact_seen_hit": n_exact, "eligible": len(unseen)}
    (a.out / "garbled_exclusion.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"完成，耗時 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
