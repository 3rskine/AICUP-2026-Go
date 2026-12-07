"""T-435 步驟 0／1：T1 NN 分支續訓（ext50 復原版）。

基底：members/3rskine/code/T-031-t1-l1-continue/continue_l1.py（改動與行號對照見 README.md）。

新增：
- --emb-dim（預設 384）；超參數全部改成 CLI 參數，預設值照 T-031。
- --folds（預設 0-7）。含 8 或 9 必須帶 --adr-full-refit，否則在讀任何資料前退出 2。
- Fold 篩選在解析列資料之前完成：先只讀 pid_idx 決定保留哪些列，再切片其餘欄位。
- --parent-ckpt、--out-dir，每個 epoch 寫 latest.pt，--resume 續跑。
- bf16 autocast；沒有 CUDA 直接退出，不退回 CPU。
- --repro-epochs N + --history：跑 N 個 epoch 後與參考 history 比對，寫 repro_gate.json。

只能在 CUDA GPU 上執行。
"""
from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# ---- 路徑（與 T-031 相同；Linux 上請用環境變數覆寫）----
ROOT = Path(__file__).resolve().parents[4]
L1 = Path(os.environ.get("L1_ROOT", r"C:\Users\user\Desktop\NOPE_AICUP\reports\local_20261112\L1_t1_v2_upgrade"))
NN = Path(os.environ.get("L1_NN_CACHE", str(L1 / "nn_cache")))
SYM = Path(os.environ.get("L1_SYM_CACHE", str(L1 / "sym_cache")))
METRIC_PATH = Path(os.environ.get("L1_METRIC_PATH", str(L1 / "l1_gpu_metric.py")))
SYM_PATH = Path(os.environ.get("L1_SYM_PATH", str(L1 / "l1_symbolic_solve.py")))
TOOLS = Path(os.environ.get("L1_TOOLS", r"C:\Users\user\Desktop\NOPE_AICUP\data\legacy\aicup-wt-t1rm\tools"))
SPLITS = Path(os.environ.get("L1_SPLITS", str(L1 / "sim2_cache" / "player_splits.json")))
TUNING = Path(os.environ.get("T1_TUNING", str(ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz")))
FOLD_ASSIGN = ROOT / "shared" / "splits" / "fold_assignment_v1.json"
SPLIT_MANIFEST = ROOT / "shared" / "splits" / "split_manifest_v1.json"
DECISIONS = ROOT / "docs" / "DECISIONS.md"

EXIT_REFUSED = 2   # 參數錯誤、Fold／ADR 閘門、parent 不符：尚未讀任何資料
EXIT_FAILED = 1    # 無 CUDA，或重現閘門 BLOCKED
REPRO_TOL = 0.01   # 重現閘門門檻（工單寫死，不開放參數）
ROW_KEYS = ("coords", "side", "s72", "meta")  # 列對齊的陣列；pid_idx 另外處理
ADR_RE = re.compile(r"ADR-\d+")
REFIT_FOLDS = frozenset({8, 9})


def refuse(msg: str) -> None:
    print(f"[拒跑] {msg}", file=sys.stderr, flush=True)
    sys.exit(EXIT_REFUSED)


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def parse_folds(text: str) -> frozenset[int]:
    out: set[int] = set()
    for part in text.split(","):
        m = re.fullmatch(r"\s*([0-9])(?:-([0-9]))?\s*", part)
        if not m:
            raise ValueError(f"無法解析 {part!r}（格式：0-7 或 0,2,8）")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) else lo
        if hi < lo:
            raise ValueError(f"區間反向：{part!r}")
        out.update(range(lo, hi + 1))
    return frozenset(out)


def check_adr(adr: str | None) -> None:
    if not adr or not ADR_RE.fullmatch(adr):
        refuse("Fold 8/9 需要 --adr-full-refit ADR-<編號>（ADR-002）。未帶 ADR 時不讀任何資料。")
    text = DECISIONS.read_text(encoding="utf-8") if DECISIONS.is_file() else ""
    if not re.search(rf"^### {re.escape(adr)}(?!\d)", text, re.M):
        refuse(f"{adr} 尚未寫入 docs/DECISIONS.md。ADR 存在後才能跑 Fold 8/9。")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.is_file():
        return rows
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"[警告] {path} 第 {lineno} 行無法解析，忽略（可能是中斷時寫到一半）", flush=True)
    return rows


def truncate_history(path: Path, upto: int) -> None:
    """續跑前把 history 截到 checkpoint 的 epoch，避免中斷後重複列。"""
    if not path.is_file():
        return
    kept = [r for r in read_jsonl(path) if int(r["epoch"]) <= upto]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)
    print(f"history 截到 epoch<={upto}，保留 {len(kept)} 行", flush=True)


def save_atomic(payload: dict, path: Path) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_pid_players(path: Path | None) -> list[str]:
    if path is None:
        split = json.loads(SPLITS.read_text(encoding="utf-8"))
        return [str(p) for p in split["neural_train_players"]]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        refuse(f"--pid-players 必須是 JSON 陣列：{path}")
    return [str(p) for p in data]


def build_fold_map(full_refit: bool) -> dict[str, int]:
    """棋手 ID -> Fold。Fold 8/9 的名單只在 ADR 路徑下讀取。"""
    assign = json.loads(FOLD_ASSIGN.read_text(encoding="utf-8"))
    fmap = {str(p): int(f) for p, f in assign["train_player_fold"].items()}
    if full_refit:
        manifest = json.loads(SPLIT_MANIFEST.read_text(encoding="utf-8"))
        for p in manifest["inner_val_players"]:
            fmap[str(p)] = 8
        for p in manifest["outer_holdout_players"]:
            fmap[str(p)] = 9
    return fmap


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-435 步驟 0／1：T1 NN 分支續訓（需要 CUDA）")
    ap.add_argument("--parent-ckpt", required=True, type=Path,
                    help="parent 權重；只載入 model 權重，ArcFace 頭重新初始化")
    ap.add_argument("--parent-sha256-prefix", default="",
                    help="若給，parent 的 sha256 必須以此開頭，否則拒跑")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--resume", action="store_true",
                    help="從 out-dir/latest.pt 續跑；沒有 latest.pt 時從 parent 重新開始")
    # Fold
    ap.add_argument("--folds", default="0-7", help="訓練用 Fold，預設 0-7；含 8 或 9 必須帶 --adr-full-refit")
    ap.add_argument("--adr-full-refit", default=None, metavar="ADR-N",
                    help="Fold 8/9 續訓的 ADR 編號（必須已寫入 docs/DECISIONS.md）")
    ap.add_argument("--train-npz", type=Path, default=None,
                    help="訓練快取；預設 L1 nn_cache/train_compact.npz。Fold 8/9 必須明確指定")
    ap.add_argument("--pid-players", type=Path, default=None,
                    help="JSON 陣列：第 i 個 pid_idx 對應的棋手 ID。預設為 player_splits.json 的 neural_train_players（順序待確認）。Fold 8/9 必須明確指定")
    # 模型與優化（預設值照 T-031 continue_l1.py；標註「待確認」者見 README）
    ap.add_argument("--emb-dim", type=int, default=384)
    ap.add_argument("--epochs", type=int, default=50,
                    help="排程長度（CosineAnnealingLR 的 T_max = epochs*steps）。T-031 預設 16；ext50 的 lr 紀錄顯示 50，見 README")
    ap.add_argument("--steps-per-epoch", type=int, default=700)
    ap.add_argument("--batch-p", type=int, default=48)
    ap.add_argument("--batch-g", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261115, help="numpy 抽樣種子（待確認）")
    ap.add_argument("--torch-seed", type=int, default=None,
                    help="torch 種子；預設不設，與 T-031 相同（ArcFace 頭初始化與 dropout 不固定，待確認）")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eta-min", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--clip-norm", type=float, default=2.0)
    ap.add_argument("--head-warmup-steps", type=int, default=700, help="前幾步只訓練 ArcFace 頭（待確認）")
    ap.add_argument("--arc-k", type=int, default=3)
    ap.add_argument("--arc-base-s", type=float, default=24.0)
    ap.add_argument("--arc-base-m", type=float, default=0.22)
    ap.add_argument("--arc-col-s", type=float, default=22.0)
    ap.add_argument("--arc-col-m", type=float, default=0.18)
    ap.add_argument("--arc-w-base", type=float, default=0.70)
    ap.add_argument("--arc-w-col", type=float, default=0.30)
    ap.add_argument("--epi-weight", type=float, default=0.65)
    ap.add_argument("--precision", choices=["bf16", "fp32"], default="bf16",
                    help="訓練前向精度；工單要求 bf16。ext50 原本用 fp32 還是 bf16 待確認")
    # 只做記錄（不用於選擇）
    ap.add_argument("--eval-every", type=int, default=2, help="每隔幾個 epoch 記錄 tuning 分數；0 表示不算。只記錄，不挑 epoch")
    ap.add_argument("--eval-tta", type=int, default=4)
    # 重現閘門
    ap.add_argument("--repro-epochs", type=int, default=0, help="跑到第 N 個 epoch 就停，並與 --history 比對")
    ap.add_argument("--history", type=Path, default=None, help="參考 history.jsonl（169 的 runs_cont32_ext50）")
    return ap


def repro_gate(args: argparse.Namespace, out_dir: Path, n: int, parent_sha: str, folds: frozenset[int], config: dict) -> dict:
    ours = {int(r["epoch"]): r for r in read_jsonl(out_dir / "history.jsonl") if int(r["epoch"]) <= n}
    ref = {int(r["epoch"]): r for r in read_jsonl(args.history)}
    rows = []
    for e in range(1, n + 1):
        o, r = ours.get(e), ref.get(e)
        if o is None or r is None:
            rows.append({"epoch": e, "ok": False, "note": "缺列（本次或參考 history 沒有這個 epoch）"})
            continue
        a, b = float(o["loss"]), float(r["loss"])
        rel = abs(a - b) / abs(b) if b else None
        row = {"epoch": e, "ours_loss": a, "ref_loss": b,
               "rel_diff": rel, "ok": rel is not None and rel <= REPRO_TOL}
        if "tune_nn_solo" in o and "tune_nn_solo" in r:  # 只供參考，不計入判定
            row["info_tune_reward"] = {"ours": o["tune_nn_solo"]["reward"], "ref": r["tune_nn_solo"]["reward"]}
        rows.append(row)
    passed = len(rows) == n and all(row["ok"] for row in rows)
    return {
        "ticket": "T-435",
        "gate": "t1-435-repro",
        "verdict": "PASS" if passed else "BLOCKED",
        "pass": passed,
        "tolerance_rel": REPRO_TOL,
        "rule": "每個比較的 epoch 的 |ours_loss - ref_loss| / |ref_loss| 都要 <= tolerance_rel",
        "epochs_compared": n,
        "rows": rows,
        "ref_history": str(args.history),
        "ref_history_sha256": sha256_file(args.history),
        "parent_ckpt": str(args.parent_ckpt),
        "parent_sha256": parent_sha,
        "folds": sorted(folds),
        "schedule_epochs": args.epochs,
        "emb_dim": args.emb_dim,
        "precision": args.precision,
        "torch_seed": args.torch_seed,
        "config": config,
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # ---- 閘門 1：Fold 與 ADR。尚未讀任何資料、尚未碰 CUDA ----
    try:
        folds = parse_folds(args.folds)
    except ValueError as exc:
        refuse(f"--folds：{exc}")
    full_refit = bool(folds & REFIT_FOLDS)
    if full_refit:
        check_adr(args.adr_full_refit)
        if args.train_npz is None or args.pid_players is None:
            refuse("Fold 8/9 續訓必須明確指定 --train-npz 與 --pid-players（含 Fold 8/9 棋手的快取；預設快取沒有）")
    if args.repro_epochs:
        if full_refit:
            refuse("重現閘門只用 Fold 0–7（工單步驟 1）")
        if not 1 <= args.repro_epochs <= args.epochs:
            refuse("--repro-epochs 必須介於 1 與 --epochs 之間")
        if args.history is None or not args.history.is_file():
            refuse("--repro-epochs 需要 --history 指向既有的參考 history.jsonl")
    if not args.parent_ckpt.is_file():
        refuse(f"找不到 parent：{args.parent_ckpt}")
    parent_sha = sha256_file(args.parent_ckpt)
    if args.parent_sha256_prefix and not parent_sha.startswith(args.parent_sha256_prefix.lower()):
        refuse(f"parent sha256 為 {parent_sha[:16]}…，與 --parent-sha256-prefix 不符")
    history_path = args.out_dir / "history.jsonl"
    if not args.resume and ((args.out_dir / "latest.pt").exists() or history_path.exists()):
        refuse(f"{args.out_dir} 已有 latest.pt 或 history.jsonl；請加 --resume，或換一個 --out-dir")

    # ---- 閘門 2：CUDA。沒有就退出，不退回 CPU ----
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        sys.exit("最高規範：禁止用純 CPU 訓練模型（AGENTS.md）。需要 CUDA GPU。")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        sys.exit("此 GPU 不支援 bf16；本腳本不退回 fp32（若要 fp32 請明確帶 --precision fp32）。")
    device = torch.device("cuda")
    torch.set_num_threads(min(3, torch.get_num_threads()))
    if args.torch_seed is not None:
        torch.manual_seed(args.torch_seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(L1))
    sys.path.insert(0, str(TOOLS))
    metric = import_module("l1_gpu_metric_continue", METRIC_PATH)

    # ---- Fold 篩選：先只讀 pid_idx 決定保留哪些列，之後才切片其他欄位 ----
    pid_players = load_pid_players(args.pid_players)
    fmap = build_fold_map(full_refit)
    unknown = [p for p in pid_players if p not in fmap]
    if unknown:
        refuse(f"{len(unknown)} 位棋手不在 fold 表中（可能屬於 Fold 8/9，或來源錯誤），拒跑")
    npz = np.load(args.train_npz or (NN / "train_compact.npz"), allow_pickle=False)
    n_players = int(npz["n_players"])
    if len(pid_players) != n_players:
        refuse(f"pid 清單有 {len(pid_players)} 位棋手，但快取的 n_players 是 {n_players}")
    pid_all = npz["pid_idx"].astype(np.int64)
    if pid_all.size == 0 or pid_all.min() < 0 or pid_all.max() >= n_players:
        refuse("pid_idx 超出範圍")
    allowed = np.array([fmap[p] in folds for p in pid_players], dtype=bool)
    keep = allowed[pid_all]
    if not keep.any():
        refuse(f"folds={sorted(folds)} 沒有任何訓練局")
    print(f"Fold 篩選 folds={sorted(folds)}：保留 {int(keep.sum())} / {keep.size} 局（其餘列不解析）", flush=True)
    train: dict[str, np.ndarray] = {"s72_mean": npz["s72_mean"], "s72_std": npz["s72_std"], "pid_idx": pid_all[keep]}
    for key in ROW_KEYS:
        arr = npz[key]
        if arr.shape[0] != keep.shape[0]:
            refuse(f"快取欄位 {key} 的列數 {arr.shape[0]} 與 pid_idx 不同")
        train[key] = arr[keep]
        del arr

    p_to_games: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(train["pid_idx"].tolist()):
        p_to_games[p].append(i)
    valid = np.asarray([p for p, ix in p_to_games.items() if len(ix) >= args.batch_g], dtype=np.int32)
    if args.batch_p > len(valid):
        refuse(f"batch-p {args.batch_p} 超過可用棋手數 {len(valid)}")
    p_arrays = {p: np.asarray(p_to_games[p], dtype=np.int32) for p in valid}

    # ---- tuning 只在 Fold 0–7 路徑下記錄；Fold 8/9 續訓後 tuning 分數已失效，不算 ----
    eval_on = args.eval_every > 0 and not full_refit
    if not full_refit:
        split = json.loads(SPLITS.read_text(encoding="utf-8"))
        tune_players = set(map(str, split["tune_players"]))
        if set(pid_players) & tune_players:
            refuse("訓練棋手與 SIM2 tuning 棋手重疊")
    else:
        print("Fold 8/9 續訓：tuning 與 confirm 分數已失效，本次不計算、不用於任何選擇（工單；ADR-004/009）", flush=True)
    if eval_on:
        sym = import_module("l1_symbolic_solve_continue", SYM_PATH)
        qz = dict(np.load(NN / "sim2_tuning_compact.npz", allow_pickle=False))
        sz = dict(np.load(SYM / "sim2_tuning_scores.npz", allow_pickle=False))
        with gzip.open(TUNING, "rt", encoding="utf-8") as f:
            tuning_meta = json.load(f)
        if "truth" not in tuning_meta:
            refuse("tuning 檔沒有 truth 欄位")
        if list(tuning_meta["questions"]) != sz["qids"].tolist() or list(tuning_meta["candidates"]) != sz["cids"].tolist():
            refuse("tuning 題目或候選人 ID 與 score 檔不一致")
        if not (np.array_equal(qz["qids"], sz["qids"]) and np.array_equal(qz["cids"], sz["cids"])):
            refuse("tuning compact 與 score 檔的 ID 不一致")

    # ---- 模型與優化器（與 T-031 相同的結構，emb_dim 改為參數）----
    model = metric.GoPlayerNet(train["s72_mean"], train["s72_std"], emb_dim=args.emb_dim).to(device)
    arc_base = metric.SubCenterArcFace(n_classes=n_players, emb_dim=args.emb_dim, k=args.arc_k,
                                       s=args.arc_base_s, m=args.arc_base_m).to(device)
    arc_col = metric.SubCenterArcFace(n_classes=n_players, emb_dim=args.emb_dim, k=args.arc_k,
                                      s=args.arc_col_s, m=args.arc_col_m).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(arc_base.parameters()) + list(arc_col.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch, eta_min=args.eta_min)
    rng = np.random.default_rng(args.seed)
    config = {
        "emb_dim": args.emb_dim, "folds": sorted(folds), "full_refit": full_refit, "adr": args.adr_full_refit,
        "precision": args.precision, "schedule_epochs": args.epochs, "steps_per_epoch": args.steps_per_epoch,
        "batch_p": args.batch_p, "batch_g": args.batch_g, "seed": args.seed, "torch_seed": args.torch_seed,
        "lr": args.lr, "parent_ckpt": str(args.parent_ckpt), "parent_sha256": parent_sha,
    }

    latest = args.out_dir / "latest.pt"
    start_epoch = 0
    if args.resume and latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        saved = state.get("config", {})
        if saved.get("emb_dim") != args.emb_dim or saved.get("folds") != sorted(folds):
            refuse(f"checkpoint 的設定 {saved.get('emb_dim')}／{saved.get('folds')} 與本次參數不同")
        model.load_state_dict(state["model"])
        arc_base.load_state_dict(state["arc_base"])
        arc_col.load_state_dict(state["arc_col"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        rng.bit_generator.state = state["rng_state"]
        print(f"續跑：從 epoch {start_epoch} 之後繼續（{latest}）", flush=True)
        del state
    else:
        if args.resume:
            print("--resume：out-dir 沒有 latest.pt，從 parent 重新開始", flush=True)
        state = torch.load(args.parent_ckpt, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(state["model"], strict=True)
        except RuntimeError as exc:
            refuse(f"parent 與 --emb-dim={args.emb_dim} 不相容（維度或鍵名不同）：{str(exc)[:300]}")
        del state
    truncate_history(history_path, start_epoch)

    # ---- 訓練迴圈（順序與 T-031 相同，隨機數消耗順序也相同）----
    stop_epoch = args.repro_epochs or args.epochs

    def amp_ctx():
        if args.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    for epoch in range(start_epoch + 1, stop_epoch + 1):
        model.train(); arc_base.train(); arc_col.train()
        loss_sum = 0.0
        started = time.perf_counter()
        for _ in range(args.steps_per_epoch):
            players = rng.choice(valid, size=args.batch_p, replace=False)
            indices, labels = [], []
            for p in players:
                ids = p_arrays[int(p)]
                indices.extend(rng.choice(ids, size=args.batch_g, replace=len(ids) < args.batch_g).tolist())
                labels.extend([int(p)] * args.batch_g)
            gi = np.asarray(indices, dtype=np.int64)
            c = torch.from_numpy(train["coords"][gi].astype(np.int64)).to(device)
            side = torch.from_numpy(train["side"][gi]).to(device)
            s72 = torch.from_numpy(train["s72"][gi]).to(device)
            meta = torch.from_numpy(train["meta"][gi]).to(device)
            y = torch.tensor(labels, dtype=torch.long, device=device)
            aug = torch.from_numpy(rng.integers(0, 8, size=len(gi), dtype=np.int64)).to(device)
            step = int(sched.last_epoch)
            for prm in model.parameters():
                prm.requires_grad_(step >= args.head_warmup_steps)
            opt.zero_grad(set_to_none=True)
            with amp_ctx():
                zb, zc = model(c, side, s72, meta, sym_ids=aug)
                loss_arc = args.arc_w_base * arc_base(zb, y) + args.arc_w_col * arc_col(zc, y)
                loss_epi = metric.episodic_contrastive_loss(zb, zc, args.batch_p, args.batch_g, rng, device)
                loss = loss_arc + args.epi_weight * loss_epi
            loss.backward()  # 反向傳播在 autocast 之外
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            opt.step(); sched.step()
            loss_sum += float(loss.detach())
        result = {"epoch": epoch, "loss": loss_sum / args.steps_per_epoch,
                  "seconds": time.perf_counter() - started, "lr": opt.param_groups[0]["lr"]}
        if eval_on and (epoch % args.eval_every == 0 or epoch == args.epochs):
            model.eval()
            with torch.no_grad():
                qzb, czb, qzc, czc = metric.extract_embeddings(model, qz, device, n_tta=args.eval_tta)
                nnscore = metric.score_neural_pool(qzb, czb, qzc, czc, qz)
                nn_mix = (0.35 * nnscore["nn_cent"] + 0.15 * nnscore["nn_samec"]
                          + 0.35 * nnscore["nn_g2g"] + 0.15 * nnscore["nn_g2g_col"])
                result["tune_nn_solo"] = sym.eval_score_matrix(nn_mix, qz["truth_indices"], qz["query_sizes"])
        # 先寫 history 再寫 checkpoint；中斷時續跑會把多出的 history 行截掉
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        save_atomic({"model": model.state_dict(), "arc_base": arc_base.state_dict(),
                     "arc_col": arc_col.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "epoch": epoch,
                     "rng_state": rng.bit_generator.state, "config": config}, latest)
        print(json.dumps(result), flush=True)

    if args.repro_epochs:
        gate = repro_gate(args, args.out_dir, args.repro_epochs, parent_sha, folds, config)
        (args.out_dir / "repro_gate.json").write_text(json.dumps(gate, ensure_ascii=False, indent=2), encoding="utf-8")
        for row in gate["rows"]:
            print(json.dumps(row, ensure_ascii=False), flush=True)
        if not gate["pass"]:
            print(f"重現閘門 BLOCKED：有 epoch 的 |相對差| > {REPRO_TOL}，不做 refit（工單否證條件）", flush=True)
            sys.exit(EXIT_FAILED)
        print(f"重現閘門 PASS（門檻 {REPRO_TOL}）", flush=True)
        return

    # 不挑 epoch：只取最後一個 epoch 的權重（工單步驟 2）
    if stop_epoch == args.epochs:
        tmp = args.out_dir / "final.pt.tmp"
        shutil.copyfile(latest, tmp)
        os.replace(tmp, args.out_dir / "final.pt")
        print(f"完成：final.pt = epoch {args.epochs}（最後一個 epoch，未依任何分數挑選）", flush=True)


if __name__ == "__main__":
    main()
