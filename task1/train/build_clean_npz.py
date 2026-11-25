"""把上等馬的外部 npz 接在官方 8,007 位棋手後面，產出 data/train_compact_clean.npz 等檔。

用法：
  python build_clean_npz.py --merged <DATA_ROOT>/t1_merged/train_compact_merged.npz
      --merged-pids <DATA_ROOT>/t1_merged/pid_players_merged.json
      --ext <ext.npz> --ext-pids <pid_players_ext.json> --ext-rank <rank_map_ext.json>
      --out <bundle>/data
官方列原樣複製（pid_idx < 8007）；s72_mean/std 沿用 merged（與 ep100 parent 相同）。
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np

N_OFF = 8007
KEYS = ("coords", "side", "s72", "meta")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--merged-pids", type=Path, required=True)
    ap.add_argument("--ext", type=Path, required=True)
    ap.add_argument("--ext-pids", type=Path, required=True)
    ap.add_argument("--ext-rank", type=Path, required=True)
    ap.add_argument("--official-rank", type=Path, default=Path(__file__).parent / "data" / "rank_map_official.json")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    a = ap.parse_args()

    m = np.load(a.merged)
    mp = json.load(open(a.merged_pids, encoding="utf-8"))
    off_pids = mp[:N_OFF]
    assert not any(p.startswith(("fox_", "ogs_", "nngs_")) for p in off_pids), "官方段落混入外部 ID"
    pid = m["pid_idx"]
    keep = pid < N_OFF
    print(f"官方列 {keep.sum():,}", flush=True)

    e = np.load(a.ext)
    ep = json.load(open(a.ext_pids, encoding="utf-8"))
    assert all(p.startswith(("fox_", "ogs_", "nngs_")) for p in ep), "外部 ID 缺前綴"
    assert len(set(ep)) == len(ep) and not set(ep) & set(off_pids)
    epid = e["pid_idx"].astype(np.int64)
    assert epid.min() >= 0 and epid.max() < len(ep)
    for k in KEYS:
        assert e[k].shape[1:] == m[k].shape[1:], (k, e[k].shape, m[k].shape)
    print(f"外部列 {len(epid):,}，棋手 {len(ep):,}", flush=True)

    out = {k: np.concatenate([m[k][keep], e[k].astype(m[k].dtype)]) for k in KEYS}
    out["pid_idx"] = np.concatenate([pid[keep], (epid + N_OFF)]).astype(np.int32)
    out["s72_mean"] = m["s72_mean"]; out["s72_std"] = m["s72_std"]
    out["n_players"] = np.int32(N_OFF + len(ep))
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez(a.out / "train_compact_clean.npz", **out)
    pids = off_pids + ep
    (a.out / "pid_players_clean.json").write_text(json.dumps(pids, ensure_ascii=False), encoding="utf-8")

    rk = json.load(open(a.official_rank, encoding="utf-8"))
    rk.update(json.load(open(a.ext_rank, encoding="utf-8")))
    assert all(0 <= int(v) <= 9 for v in rk.values())
    rk = {p: int(rk[p]) for p in pids if p in rk}
    (a.out / "rank_map.json").write_text(json.dumps(rk, ensure_ascii=False), encoding="utf-8")
    print(f"完成：{len(out['pid_idx']):,} 列，{len(pids):,} 位棋手，段位 {len(rk):,} 位", flush=True)


if __name__ == "__main__":
    main()
