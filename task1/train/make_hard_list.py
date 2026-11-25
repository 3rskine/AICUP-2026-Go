"""CPU only (numpy). 從 episode_loss/epoch_NNN.npz 找出反覆排在前 frac 高損失的關卡，輸出 --hard-list JSON。

ADR-022 取消丟棄後，沒有任何關卡被丟掉。這支程式只做「偵測」：哪些 (棋手, K) 在多個 epoch 都是最難的。
是否加權、加權多少，由使用者決定（訓練端預設 --hard-weight 1.0 = 不加權）。

輸入：continue_emb384_headinit.py 的 --episode-log（預設開）寫出的 out-dir/episode_loss/epoch_NNN.npz。
      每個檔有 pid（字串）、K（int16）、loss（float32），一列一個關卡。
輸出：JSON 陣列 [[pid, K], ...]，給 --hard-list 用。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def top_keys(pids, ks, losses, frac: float):
    """(pid, K) of the floor(n * frac) highest-loss episodes in one epoch. Empty when floor is 0."""
    n = len(losses)
    k = int(np.floor(n * frac))
    if k <= 0:
        return []
    idx = np.argsort(-np.asarray(losses, dtype=np.float64), kind="stable")[:k]
    return [(str(pids[i]), int(ks[i])) for i in idx]


def select_hard_episodes(epochs, frac: float, min_count: int):
    """epochs: iterable of (pids, ks, losses), one tuple per epoch.

    Returns (hard, counts, flagged_per_epoch): hard = sorted [(pid, K)] that were in the top `frac`
    of at least `min_count` epochs; counts = Counter of (pid, K) over all epochs.
    """
    counts: Counter = Counter()
    flagged = []
    for pids, ks, losses in epochs:
        keys = top_keys(pids, ks, losses, frac)
        counts.update(keys)
        flagged.append(len(keys))
    hard = sorted((key for key, c in counts.items() if c >= min_count), key=lambda t: (t[0], t[1]))
    return hard, counts, flagged


def load_epoch(path):
    with np.load(path, allow_pickle=False) as d:
        return d["pid"].astype(str), d["K"].astype(np.int64), d["loss"].astype(np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="找出反覆高損失的 (棋手, K) 關卡，輸出 --hard-list JSON（CPU）")
    ap.add_argument("--episode-dir", required=True, help="訓練輸出資料夾下的 episode_loss/")
    ap.add_argument("--frac", type=float, default=0.01, help="每個 epoch 取損失最高的比例（與 ADR-022 前相同為 0.01）")
    ap.add_argument("--min-count", type=int, default=2, help="在幾個 epoch 都進入前 frac 才列入名單")
    ap.add_argument("--out", required=True, help="輸出 JSON 路徑，內容為 [[pid, K], ...]")
    ap.add_argument("--report", default=None, help="可選：統計 JSON 路徑")
    args = ap.parse_args(argv)

    paths = sorted(Path(args.episode_dir).glob("epoch_*.npz"))
    if not paths:
        print(f"沒有 episode_loss 紀錄：{args.episode_dir}", file=sys.stderr)
        return 1
    epochs = [load_epoch(p) for p in paths]
    hard, counts, flagged = select_hard_episodes(epochs, args.frac, args.min_count)
    Path(args.out).write_text(json.dumps([[p, k] for p, k in hard], ensure_ascii=False), encoding="utf-8")
    if args.report:
        report = {
            "epochs": [p.name for p in paths],
            "frac": args.frac,
            "min_count": args.min_count,
            "n_hard": len(hard),
            "flagged_per_epoch": flagged,
            "top_counts": [[p, k, c] for (p, k), c in counts.most_common(50)],
        }
        Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"epoch {len(paths)} 個；名單 {len(hard)} 個關卡（frac={args.frac}, min_count={args.min_count}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
