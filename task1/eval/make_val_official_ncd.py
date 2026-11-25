"""官方驗證池的 NCD 長度快取（local_d4, K=120, zlib）。產生方式與 T-016 ncd_t1.py 的 cmd_predict 相同，
只是棋譜來源換成官方訓練 CSV（aicup2026-go-dataset/training），題目／候選來自 make_val_official.py 的池。

步驟：
1. 把 train_compact_clean.npz 的列對回官方 CSV 棋譜：第 i 位棋手的第 k 盤 = 該棋手在 CSV（檔案順序）的第 k 盤，
   對應 npz 中該棋手的第 k 列（依列索引遞增）。逐盤核對前 min(120, 手數) 手的座標與色別，全部 8007 位都要對上才繼續。
2. 每池組出 sim 結構（候選 600 × 10 盤、題目 400 × K 盤，ID 以零填補排序，與索引一致），呼叫 ncd_t1 的
   encode_pool_strings 與 compute_compression_lengths，寫成 val_pool{i}_len_local_d4_K120_zlib.npz。
鍵：c_dc, c_xq, c_gq, c_dc_xq, c_dc_gq, q_owner（與 t1_infer_bundle/ncd 的官方快取相同）。
"""
from __future__ import annotations

import csv, glob, json, re, sys, time
from pathlib import Path

import numpy as np

csv.field_size_limit(10**9)
NCD_DIR = Path(r"<WORKSPACE>\AICUP-2026-Go\.claude\worktrees\agent-a2af32f338bfa76a7\members\3rskine\code\T-016-t1-ncd")
SYMBEST_DIR = Path(r"<WORKSPACE>\AICUP-2026-Go\task1_player_id")
DATA = Path(r"<WORKSPACE>\t1_bundle_new\data")
TRAIN_CSV = Path(r"<WORKSPACE>\aicup2026-go-dataset\training")
POOL_DIR = Path(r"<WORKSPACE>\t1_work\t1_val_official")
N_OFF = 8007
K_MOVES = 120
MOVE = re.compile(r";([BW])\[([a-z]{0,2})\]")

sys.path.insert(0, str(SYMBEST_DIR))
sys.path.insert(0, str(NCD_DIR))
import ncd_t1 as nt  # noqa: E402  (encode_pool_strings / compute_compression_lengths，不改動原檔)


def parse_moves(sgf, n=K_MOVES):
    xs, sides = [], []
    for m in MOVE.finditer(sgf):
        if len(xs) >= n:
            break
        xy = m.group(2)
        if len(xy) < 2:
            continue  # 虛手（pass）
        xs.append((ord(xy[0]) - 97) * 19 + (ord(xy[1]) - 97))
        sides.append(1 if m.group(1) == "B" else 2)
    return np.array(xs, np.int64), np.array(sides, np.int64)


def main():
    t0 = time.time()
    pids = json.load(open(DATA / "pid_players_clean.json", encoding="utf-8"))[:N_OFF]
    pid_pos = {p: i for i, p in enumerate(pids)}
    games = [[] for _ in range(N_OFF)]  # 每位棋手：CSV 檔案順序的 (color, sgf)
    for f in sorted(glob.glob(str(TRAIN_CSV / "*.csv"))):
        with open(f, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                i = pid_pos.get(r["player_id"])
                if i is not None:
                    games[i].append((r["color"].upper(), r["sgf_content"]))
    print(f"CSV 棋譜載入：{sum(map(len, games))} 盤，耗時 {time.time() - t0:.1f}s", flush=True)

    z = np.load(DATA / "train_compact_clean.npz")
    pid_idx = z["pid_idx"]
    order = np.argsort(pid_idx, kind="stable")
    bounds = np.searchsorted(pid_idx[order], np.arange(N_OFF + 1))
    pos = np.empty(len(pid_idx), np.int64)
    pos[order] = np.arange(len(pid_idx))
    coords = z["coords"]
    side = z["side"]

    # 1. 逐盤核對列與棋譜（全部 8007 位）
    mism, cnt_bad, checked = 0, 0, 0
    for i in range(N_OFF):
        rows = order[bounds[i]:bounds[i + 1]]
        if len(rows) != len(games[i]):
            cnt_bad += 1
            continue
        for k, r in enumerate(rows):
            xs, ss = parse_moves(games[i][k][1])
            m = len(xs)
            checked += 1
            if m == 0 or not (np.array_equal(coords[r, :m].astype(np.int64), xs)
                              and np.array_equal(side[r, :m].astype(np.int64), ss)):
                mism += 1
    print(f"列對齊核對：檢查 {checked} 盤，座標／色別不符 {mism} 盤，盤數不符棋手 {cnt_bad} 位", flush=True)
    if mism or cnt_bad:
        raise SystemExit("列與官方 CSV 無法對齊，停止產生 NCD 快取")
    print("列對齊核對通過", flush=True)

    # 2. 每池組 sim 並產生 NCD 快取
    for pi in range(3):
        pool = np.load(POOL_DIR / f"val_pool{pi}.npz")
        rows = np.load(POOL_DIR / f"val_pool{pi}_rows.npz")
        cand_idx = rows["cand_idx"]
        c_src, q_src = rows["c_src_row"], rows["q_src_row"]
        q_owner_q = pool["q_owner"]  # 每盤所屬題號
        K = pool["q_K"]
        n_q = len(K)
        assert len(cand_idx) == 600 and n_q == 400 and len(c_src) == 6000 and len(q_src) == len(q_owner_q)

        def game_of(r):
            p = int(pid_idx[r])
            k = int(pos[r] - bounds[p])
            c, sgf = games[p][k]
            return {"sgf_content": sgf, "color": c}

        cand_ids = [f"c{ci:04d}" for ci in range(600)]
        qid_names = [f"q{qi:04d}" for qi in range(n_q)]
        sim = {"candidates": {}, "questions": {}}
        for ci, cid in enumerate(cand_ids):
            sim["candidates"][cid] = [game_of(r) for r in c_src[10 * ci:10 * ci + 10]]
        q_by = {qi: [] for qi in range(n_q)}
        for r, qi in zip(q_src, q_owner_q):
            q_by[int(qi)].append(game_of(r))
        for qi, qid in enumerate(qid_names):
            sim["questions"][qid] = q_by[qi]
        # 每題盤數須與 q_K 一致
        assert all(len(sim["questions"][qid]) == int(K[qi]) for qi, qid in enumerate(qid_names))

        enc = nt.encode_pool_strings(sim, k_moves=K_MOVES, mode="local_d4", workers=2)
        assert enc["cids"] == cand_ids and enc["qids"] == qid_names
        lengths = nt.compute_compression_lengths(enc, comp="zlib", workers=2)
        lengths = {k: np.asarray(v) for k, v in lengths.items()}
        # 與官方快取的 owner 對齊：q_owner 須等於每盤所屬題號（以 sim 內的順序計）
        flat_owner = np.concatenate([np.full(len(sim["questions"][q]), qi, np.int32) for qi, q in enumerate(qid_names)])
        assert len(flat_owner) == len(q_owner_q)
        lengths["q_owner"] = flat_owner
        assert lengths["c_dc"].shape == (600,) and lengths["c_xq"].shape == (n_q,)
        assert lengths["c_gq"].shape == (len(q_owner_q),) and lengths["c_dc_gq"].shape == (len(q_owner_q), 600)
        out = POOL_DIR / f"val_pool{pi}_len_local_d4_K120_zlib.npz"
        np.savez_compressed(out, **lengths)
        print(f"pool{pi} NCD 快取：{out.name} 鍵={sorted(lengths)} "
              f"形狀 c_dc{lengths['c_dc'].shape} c_dc_gq{lengths['c_dc_gq'].shape} q_owner{lengths['q_owner'].shape}", flush=True)

    print(f"完成，耗時 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
