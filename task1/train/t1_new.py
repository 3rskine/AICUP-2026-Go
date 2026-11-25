"""T1 重訓（t1_bundle_new）的 Colab 啟動器。一行啟動，固定參數寫在 COMMON。

bundle 解壓後的結構（Colab 預設 /content/t1_bundle_new）：
  continue_emb384_headinit.py  episodic_qg.py  make_hard_list.py  t1_new.py  CHANGES.md
  l1/       l1_gpu_metric.py、l1_symbolic_solve.py、tools/、sim2_cache/、nn_cache/（train_compact.npz 只取 s72 統計時用不到，可不放）
  parent/   ext50_best_440896ea.pt
  data/     train_compact_clean.npz、pid_players_clean.json（上等馬清洗後的資料）
            rank_map.json（C5，棋手 ID → 段位索引 0=D … 9=6D）
            exclude_pids.json（C9 驗證集棋手，可省略）

子命令：
  start    從 parent 起跑（新資料，ArcFace 頭重建）
  resume   從 --drive 的 latest.pt 續跑（Colab 斷線後用）
  history  看 loss 趨勢

例：
  python /content/t1_bundle_new/t1_new.py start --epochs 120
  python /content/t1_bundle_new/t1_new.py resume --epochs 120
  python /content/t1_bundle_new/t1_new.py history
加 --dry-run 只印指令。
"""
from __future__ import annotations

import argparse, json, os, shlex, subprocess, sys
from pathlib import Path

B = Path(__file__).resolve().parent
DEFAULT_DRIVE = "/content/drive/MyDrive/t1_new"
SHA_PREFIX = "440896ea"


def common(args) -> list[str]:
    d = Path(args.data)
    cmd = [
        "--parent-ckpt", args.parent, "--parent-sha256-prefix", args.parent_sha,
        "--out-dir", args.drive, "--folds", "0-9",
        "--train-npz", str(d / args.npz), "--pid-players", str(d / args.pids),
        "--mixed-k", "--emb-dim", "384", "--lr", "2e-4", "--eta-min", "2e-4",
        "--epochs", str(args.epochs), "--batch-p", str(args.batch_p),
        "--epi-weight", "0.65", "--arc-w-base", "0.70", "--arc-w-col", "0.30",
        "--save-every", "5", "--early-stop", "15", "--head-warmup-steps", "0", "--eval-every", "0",
        # C4 記憶庫
        "--xbm-size", str(args.xbm_size), "--xbm-start-epoch", str(args.xbm_start),
        # C10 官方／HD1 加權、C11 進度回報
        "--official-weight", str(args.official_weight), "--hd1-weight", str(args.hd1_weight),
        "--progress-every", str(args.progress_every),
    ]
    if args.parent_copy_rows > 0:  # parent = 先前混合 K 訓練（ep100）：只沿用官方棋手的頭
        cmd += ["--parent-copy-rows", str(args.parent_copy_rows), "--parent-pid-players", args.parent_pids]
    if args.final_margin:  # C6 手動觸發（使用者 11-24 選 B）
        cmd += ["--force-final-margin"]
    if (d / "rank_map.json").is_file() and not args.no_rank_group:  # C5
        cmd += ["--rank-map", str(d / "rank_map.json")]
    if (d / "exclude_pids.json").is_file():  # C9
        cmd += ["--exclude-pids", str(d / "exclude_pids.json")]
    return cmd


def env() -> dict:
    l1 = B / "l1"
    e = {"L1_ROOT": str(l1), "L1_METRIC_PATH": str(l1 / "l1_gpu_metric.py"), "L1_SYM_PATH": str(l1 / "l1_symbolic_solve.py"),
         "L1_TOOLS": str(l1 / "tools"), "L1_SPLITS": str(l1 / "sim2_cache" / "player_splits.json"),
         "L1_NN_CACHE": str(l1 / "nn_cache"), "L1_SYM_CACHE": str(l1 / "sym_cache"),
         "L1_DIR": str(l1), "NOPE_DIR": str(B)}  # l1 模組的 Windows 預設路徑在 Linux 上沒有上層，會 IndexError
    return {k: v for k, v in e.items() if k not in os.environ}


def run(extra, args) -> int:
    cmd = [sys.executable, str(B / "continue_emb384_headinit.py")] + common(args) + extra
    print("指令：\n  " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if args.dry_run:
        return 0
    os.environ.update(env())
    return subprocess.call(cmd)


def cmd_history(args) -> int:
    p = Path(args.drive) / "history.jsonl"
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []
    if not rows:
        print(f"沒有 history：{p}"); return 1
    best = float("inf")
    for i, r in enumerate(rows):
        r["_d"] = None if i == 0 else 100 * (r["loss"] - rows[i - 1]["loss"]) / rows[i - 1]["loss"]
        best = min(best, r["loss"]); r["_b"] = best
    for r in rows[-10:]:
        d = "" if r["_d"] is None else f"{r['_d']:+.2f}%"
        print(f"epoch {r['epoch']:>4}  loss {r['loss']:.4f}  較上個 {d:>8}  最佳 {r['_b']:.4f}  {r['seconds']:.0f}s  arc_m {r.get('arc_m')}")
        for w in r.get("worst", [])[:3]:
            print(f"      最難：{w['pid']}  K={w['K']}  loss {w['loss']}  段位 {w['rank']}  官方 {w['official']}  {w['n_games']} 盤")
    try:  # 折線圖：epoch loss＋每 N 步的 running loss
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        ax[0].plot([r["epoch"] for r in rows], [r["loss"] for r in rows], marker="o", label="epoch loss")
        ax[0].plot([r["epoch"] for r in rows], [r["_b"] for r in rows], "--", label="best")
        ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].set_title("epoch loss（設定切換時不可直接比）")
        pp = Path(args.drive) / "progress.jsonl"
        pr = [json.loads(x) for x in pp.read_text(encoding="utf-8").splitlines() if x.strip()] if pp.is_file() else []
        if pr:
            ax[1].plot([p["epoch"] - 1 + p["step"] / (p["of"] or p["step"]) for p in pr], [p["run_loss"] for p in pr])
            ax[1].set_xlabel("epoch（含步內進度）"); ax[1].set_title("running loss")
        out = Path(args.drive) / "loss.png"; fig.tight_layout(); fig.savefig(out, dpi=100)
        print(f"折線圖：{out}")
        try:
            from IPython.display import Image, display; display(Image(str(out)))
        except Exception:
            pass
    except ImportError:
        pass
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T1 重訓啟動器（t1_bundle_new）")
    ap.add_argument("--drive", default=DEFAULT_DRIVE, help="輸出資料夾（checkpoint、history）")
    ap.add_argument("--data", default=str(B / "data"))
    ap.add_argument("--parent", default="/content/drive/MyDrive/t1_mixedk/epoch_100.pt",
                    help="使用者 11-24：從 ep100 起跑。改回 ext50 用 --parent <bundle>/parent/ext50_best_440896ea.pt --parent-copy-rows 0")
    ap.add_argument("--parent-sha", default="", help="parent sha256 前綴（空 = 不檢查）")
    ap.add_argument("--parent-copy-rows", type=int, default=8007, help="沿用 parent 前 N 位（官方）棋手的 ArcFace 頭")
    ap.add_argument("--parent-pids", default=str(B / "data" / "pid_players_parent.json"),
                    help="parent 訓練時的 pid 名單（ep100 = t435-t1-merged-v2 的 pid_players_merged.json）")
    ap.add_argument("--npz", default="train_compact_clean.npz")
    ap.add_argument("--pids", default="pid_players_clean.json")
    ap.add_argument("--epochs", type=int, default=300, help="使用者 11-24：300（上限；到截止前取最後完成的 epoch）")
    ap.add_argument("--batch-p", type=int, default=128, help="C3")
    ap.add_argument("--xbm-size", type=int, default=512, help="C4；0 = 關閉")
    ap.add_argument("--xbm-start", type=int, default=2, help="C4 從第幾個 epoch 起用")
    ap.add_argument("--final-margin", action="store_true",
                    help="C6 手動觸發：截止前幾小時停掉訓練，用 `resume --final-margin` 續跑，之後每個 epoch 都用大 margin")
    ap.add_argument("--no-rank-group", action="store_true", help="關閉 C5")
    ap.add_argument("--official-weight", type=float, default=2.0, help="C10 官方棋手關卡倍率（使用者 11-24 定案 2）")
    ap.add_argument("--hd1-weight", type=float, default=1.2, help="C10 查詢盤 HD1 倍率（使用者 11-24 定案 1.2；官方訓練 HD1 20.7%，測試 24%）")
    ap.add_argument("--progress-every", type=int, default=200, help="C11 每 N 步回報")
    ap.add_argument("--dry-run", action="store_true")
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = [x for x in argv if x in ("start", "resume", "history")]
    if not cmds:
        ap.error("需要子命令：start、resume 或 history")
    argv.remove(cmds[0])  # 子命令可寫在任何位置；選項前後都認得
    a, extra = ap.parse_known_args(argv)  # 其餘參數原樣傳給訓練程式（例如 --smoke-steps 3）
    if cmds[0] == "history":
        return cmd_history(a)
    return run((["--resume"] if cmds[0] == "resume" else []) + extra, a)


if __name__ == "__main__":
    sys.exit(main())
