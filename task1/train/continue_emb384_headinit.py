"""T-435 步驟 0／1：T1 NN 分支續訓（ext50 復原版）。

基底：members/3rskine/code/T-031-t1-l1-continue/continue_l1.py（改動與行號對照見 README.md）。

新增：
- --emb-dim（預設 384）；超參數全部改成 CLI 參數，預設值照 T-031。
- --folds（預設 0-7）。t1_bundle_new：不再有 ADR 閘門。
- Fold 篩選在解析列資料之前完成：先只讀 pid_idx 決定保留哪些列，再切片其餘欄位。
- --parent-ckpt、--out-dir，每個 epoch 寫 latest.pt，--resume 續跑。
- bf16 autocast；沒有 CUDA 直接退出，不退回 CPU。
- --repro-epochs N + --history：跑 N 個 epoch 後與參考 history 比對，寫 repro_gate.json。
- --mixed-k（FC C0-T1，預設關）：混合 K 關卡，程式在 members/3rskine/code/T-final-refit/t1/episodic_qg.py。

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
_P = Path(__file__).resolve().parents
ROOT = _P[4] if len(_P) > 4 else _P[0]  # Colab /content/t1_bundle_new 只有兩層；ROOT 只用於不存在也無妨的舊路徑
L1 = Path(os.environ.get("L1_ROOT", r"<WORKSPACE>\NOPE_AICUP\reports\local_20261112\L1_t1_v2_upgrade"))
NN = Path(os.environ.get("L1_NN_CACHE", str(L1 / "nn_cache")))
SYM = Path(os.environ.get("L1_SYM_CACHE", str(L1 / "sym_cache")))
METRIC_PATH = Path(os.environ.get("L1_METRIC_PATH", str(L1 / "l1_gpu_metric.py")))
SYM_PATH = Path(os.environ.get("L1_SYM_PATH", str(L1 / "l1_symbolic_solve.py")))
TOOLS = Path(os.environ.get("L1_TOOLS", r"<WORKSPACE>\NOPE_AICUP\data\legacy\aicup-wt-t1rm\tools"))
SPLITS = Path(os.environ.get("L1_SPLITS", str(L1 / "sim2_cache" / "player_splits.json")))
TUNING = Path(os.environ.get("T1_TUNING", str(ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz")))
_BUNDLE = Path(__file__).resolve().parent  # t1_bundle_new：fold 檔放在 bundle/splits/
FOLD_ASSIGN = _BUNDLE / "splits" / "fold_assignment_v1.json"
SPLIT_MANIFEST = _BUNDLE / "splits" / "split_manifest_v1.json"
DECISIONS = ROOT / "docs" / "DECISIONS.md"

EXIT_REFUSED = 2   # 參數錯誤、Fold／ADR 閘門、parent 不符：尚未讀任何資料
EXIT_FAILED = 1    # 無 CUDA，或重現閘門 BLOCKED
REPRO_TOL = 0.01   # 重現閘門門檻（工單寫死，不開放參數）
ROW_KEYS = ("coords", "side", "s72", "meta")  # 列對齊的陣列；pid_idx 另外處理
EXT_PREFIXES = ("fox:", "ogs:", "nngs:")  # 外部棋手 ID 前綴（使用者 11-22：T1 全量含外部資料）
ADR_RE = re.compile(r"ADR-\d+")
REFIT_FOLDS = frozenset({8, 9})
ARC_PARENT_PLAYERS = 4123  # parent ArcFace 頭的棋手數（neural_train，工單預期值）
MIXED_K_DIR = Path(__file__).resolve().parent  # t1_bundle_new：用同資料夾的 episodic_qg.py（C1／C2 改動），不讀 repo 舊版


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


# t1_bundle_new：ADR 閘門已整個刪除（使用者 11-24）。--adr-full-refit 只保留為可選參數，不檢查任何東西。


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


# ---- ArcFace 頭初始化（只用於 parent 起跑；resume 仍從 latest.pt 還原）----
# SubCenterArcFace.weight 形狀 [n_classes*k, emb]；棋手 p 的 k 個子中心是列 p*k .. p*k+k-1
# （l1_gpu_metric.SubCenterArcFace.forward 用 view(-1, n_classes, k)）。


def read_parent_heads(state: dict, k: int, emb_dim: int):
    """取出 parent 的 arc_base／arc_col weight。鍵不存在就拒跑，不退回隨機重建。"""
    print(f"parent ckpt 頂層鍵：{sorted(state.keys())}", flush=True)
    for name in ("arc_base", "arc_col"):
        sub = state.get(name)
        if not isinstance(sub, dict) or "weight" not in sub:
            refuse(f"parent ckpt 缺少 {name}['weight']（頂層鍵：{sorted(state.keys())}）；拒跑，不隨機重建 ArcFace 頭")
        print(f"parent {name} 鍵：{sorted(sub.keys())}，weight 形狀 {tuple(sub['weight'].shape)}", flush=True)
    wb, wc = state["arc_base"]["weight"], state["arc_col"]["weight"]
    if tuple(wb.shape) != tuple(wc.shape) or wb.dim() != 2 or wb.shape[0] % k or wb.shape[1] != emb_dim:
        refuse(f"parent 的 ArcFace 頭形狀 {tuple(wb.shape)}／{tuple(wc.shape)} 與 --arc-k={k}、--emb-dim={emb_dim} 不符")
    return wb.detach().clone(), wc.detach().clone()


def check_parent_pid_order(state: dict, pid_players: list[str], n_parent: int) -> None:
    """parent 若有存 pid 順序，必須與快取前 n_parent 位一致；沒存就警告，依 build_full_cache.py 的保證。"""
    stored = state.get("pid_players")
    if stored is None and isinstance(state.get("config"), dict):
        stored = state["config"].get("pid_players")
    if stored is None:
        print("[警告] parent ckpt 沒有存 pid 順序，無法直接比對。依 build_full_cache.py 的保證："
              "舊棋手排在前、索引與 parent cache 相同；本次未驗證此保證。", flush=True)
        return
    if [str(p) for p in stored] != [str(p) for p in pid_players[:n_parent]]:
        refuse(f"parent 的 pid 順序與快取前 {n_parent} 位不同，舊棋手的 ArcFace 列會對錯人")
    print(f"parent pid 順序與快取前 {n_parent} 位一致", flush=True)


def new_player_body_means(model, train: dict, p_to_games: dict, new_pids: list[int], device,
                         precision: str, emb_dim: int, batch: int = 384) -> tuple[dict, dict]:
    """新棋手（至少有 1 局）所有訓練局的平均，未正規化。回傳 (zb 平均, zc 平均)，各為 {pid: Tensor[emb]}。
    zb 給 arc_base（訓練時 arc_base(zb, y)），zc 給 arc_col（訓練時 arc_col(zc, y)）。
    eval 模式、no_grad、與訓練同精度（bf16 autocast）、sym_ids=0（與 extract_embeddings 的第 0 個視角相同）。"""
    import numpy as np
    import torch

    pids = sorted(int(p) for p in new_pids if p_to_games.get(int(p)))
    if not pids:
        return {}, {}
    lists = [p_to_games[p] for p in pids]
    gi = np.asarray([i for ix in lists for i in ix], dtype=np.int64)
    owner = np.repeat(np.arange(len(pids), dtype=np.int64), [len(ix) for ix in lists])
    counts = torch.tensor([len(ix) for ix in lists], dtype=torch.float32, device=device).unsqueeze(1)
    sums_b = torch.zeros(len(pids), emb_dim, dtype=torch.float32, device=device)
    sums_c = torch.zeros(len(pids), emb_dim, dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(gi), batch):
            idx = gi[s:s + batch]
            c = torch.from_numpy(train["coords"][idx].astype(np.int64)).to(device)
            side = torch.from_numpy(train["side"][idx]).to(device)
            s72 = torch.from_numpy(train["s72"][idx]).to(device)
            meta = torch.from_numpy(train["meta"][idx]).to(device)
            sym = torch.zeros(len(idx), dtype=torch.long, device=device)
            ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                   if precision == "bf16" else contextlib.nullcontext())
            with ctx:
                zb, zc = model(c, side, s72, meta, sym_ids=sym)
            if zb.shape[1] != emb_dim or zc.shape[1] != emb_dim:
                raise ValueError(f"embedding 維度 {zb.shape[1]}／{zc.shape[1]} 與 --emb-dim={emb_dim} 不符")
            rows = torch.from_numpy(owner[s:s + batch]).to(device)
            sums_b.index_add_(0, rows, zb.float())
            sums_c.index_add_(0, rows, zc.float())
    means_b = sums_b / counts
    means_c = sums_c / counts
    return ({p: means_b[r].detach().cpu() for r, p in enumerate(pids)},
            {p: means_c[r].detach().cpu() for r, p in enumerate(pids)})


def fill_arc_heads(base_w, col_w, parent_base, parent_col, k: int, centroids_b: dict, centroids_c: dict) -> dict:
    """原地寫入新頭的 weight（base_w、col_w 形狀 [n_players*k, emb]，已是隨機初始化）。
    - 列 [0, P*k)：逐位元複製 parent（P = parent 的棋手數）。
    - arc_base 的新棋手列：k 個子中心都設成 zb 平均的 L2 正規化值（centroids_b）。
    - arc_col 的新棋手列：k 個子中心都設成 zc 平均的 L2 正規化值（centroids_c）。
      每個頭用它自己在訓練時吃的空間（arc_base(zb)、arc_col(zc)）初始化。
    - 沒有局的新棋手列：保留隨機初始化。
    """
    import torch
    import torch.nn.functional as F

    if base_w.shape != col_w.shape or base_w.shape[0] % k or base_w.shape[1] != parent_base.shape[1]:
        raise ValueError(f"新頭形狀 {tuple(base_w.shape)}／{tuple(col_w.shape)} 與 k={k} 或 emb 不符")
    if parent_base.shape != parent_col.shape or parent_base.shape[0] % k:
        raise ValueError(f"parent 頭形狀 {tuple(parent_base.shape)}／{tuple(parent_col.shape)} 與 k={k} 不符")
    if set(centroids_b) != set(centroids_c):
        raise ValueError("zb 與 zc 的有局棋手集合不同，無法一致初始化兩個頭")
    n_parent = parent_base.shape[0] // k
    n_players = base_w.shape[0] // k
    if n_parent > n_players:
        raise ValueError(f"parent 棋手數 {n_parent} 多於新頭的 {n_players}")
    bad = [p for p in centroids_b if not (n_parent <= p < n_players)]
    if bad:
        raise ValueError(f"centroid 列不在新棋手範圍 [{n_parent}, {n_players}) 內：{bad[:5]}")

    def unit(mu, p):
        v = F.normalize(mu.detach().float().reshape(-1), dim=0)
        if not bool(torch.isfinite(v).all()) or float(v.norm()) == 0.0:
            raise ValueError(f"棋手 {p} 的 embedding 平均無效（非有限或為零向量）")
        return v

    with torch.no_grad():
        base_w[: n_parent * k].copy_(parent_base)
        col_w[: n_parent * k].copy_(parent_col)
        for p, mu in centroids_b.items():
            base_w[p * k:(p + 1) * k].copy_(unit(mu, p).expand(k, -1))
        for p, mu in centroids_c.items():
            col_w[p * k:(p + 1) * k].copy_(unit(mu, p).expand(k, -1))
    m = len(centroids_b)
    return {"heads_copied_rows": n_parent, "heads_centroid_rows": m,
            "heads_random_rows": n_players - n_parent - m}


def init_arc_heads_from_parent(state: dict, arc_base, arc_col, model, train: dict, p_to_games: dict,
                               pid_players: list[str], args, device, n_players: int) -> None:
    """parent 起跑時的 ArcFace 頭初始化：舊棋手列複製 parent；新棋手列 arc_base 用 zb 平均、arc_col 用 zc 平均（無局者保留隨機）。"""
    k = args.arc_k
    parent_base, parent_col = read_parent_heads(state, k, args.emb_dim)
    n_parent = parent_base.shape[0] // k
    if args.parent_copy_rows > 0:
        # t1_bundle_new（11-24）：parent 是先前的混合 K 訓練（例如 ep100，18,259 位棋手），只複製前 N 位
        # （官方棋手）的頭；外部棋手名單已換，其餘一律用平均向量重建。順序必須與 parent 的 pid 名單逐一相同。
        n_copy = args.parent_copy_rows
        if n_copy > n_parent or n_copy > n_players:
            refuse(f"--parent-copy-rows {n_copy} 超過 parent 棋手數 {n_parent} 或本次棋手數 {n_players}")
        if args.parent_pid_players is None:
            refuse("--parent-copy-rows 需要 --parent-pid-players（parent 訓練時的 pid 名單）以核對順序")
        ppids = [str(p) for p in json.loads(args.parent_pid_players.read_text(encoding="utf-8"))]
        if len(ppids) != n_parent:
            refuse(f"--parent-pid-players 有 {len(ppids)} 位，但 parent 頭有 {n_parent} 位")
        if ppids[:n_copy] != [str(p) for p in pid_players[:n_copy]]:
            bad = next(i for i in range(n_copy) if ppids[i] != str(pid_players[i]))
            refuse(f"前 {n_copy} 位棋手順序與 parent 不同（第一個不同在第 {bad} 位：{ppids[bad]} vs {pid_players[bad]}）")
        print(f"parent 頭：{n_parent} 位，複製前 {n_copy} 位（順序已核對一致），其餘重建", flush=True)
        parent_base, parent_col = parent_base[: n_copy * k], parent_col[: n_copy * k]
        n_parent = n_copy
    else:
        if n_parent != ARC_PARENT_PLAYERS:
            refuse(f"parent ArcFace 頭有 {n_parent} 位棋手，預期 {ARC_PARENT_PLAYERS}（若 parent 是混合 K 的續訓 checkpoint，請帶 --parent-copy-rows）")
        if n_parent > n_players:
            refuse(f"parent 棋手數 {n_parent} 多於快取的 n_players {n_players}")
        check_parent_pid_order(state, pid_players, n_parent)
    means_b, means_c = new_player_body_means(model, train, p_to_games, list(range(n_parent, n_players)),
                                             device, args.precision, args.emb_dim)
    stats = fill_arc_heads(arc_base.weight, arc_col.weight, parent_base, parent_col, k, means_b, means_c)
    n_loaded = len(state["model"]) + 2  # model 以 strict 載入的張量數，加上 arc_base.weight、arc_col.weight
    print(json.dumps({"parent_tensors_loaded": n_loaded, "reinitialized": [], **stats}), flush=True)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="T-435 步驟 0／1：T1 NN 分支續訓（需要 CUDA）")
    ap.add_argument("--parent-ckpt", required=True, type=Path,
                    help="parent 權重；只載入 model 權重，ArcFace 頭重新初始化")
    ap.add_argument("--parent-sha256-prefix", default="",
                    help="若給，parent 的 sha256 必須以此開頭，否則拒跑")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--resume", action="store_true",
                    help="從 out-dir/latest.pt 續跑；沒有 latest.pt 時從 parent 重新開始")
    ap.add_argument("--resume-from", type=Path, default=None,
                    help="從指定的 checkpoint 續跑（例如 out-dir/epoch_050.pt），取代 latest.pt；history 會截到該 epoch")
    # Fold
    ap.add_argument("--folds", default="0-7", help="訓練用 Fold，預設 0-7")
    ap.add_argument("--adr-full-refit", default=None, metavar="ADR-N",
                    help="只記錄在 config，不檢查（ADR 閘門已刪除）")
    ap.add_argument("--train-npz", type=Path, default=None,
                    help="訓練快取；預設 L1 nn_cache/train_compact.npz。Fold 8/9 必須明確指定")
    ap.add_argument("--pid-players", type=Path, default=None,
                    help="JSON 陣列：第 i 個 pid_idx 對應的棋手 ID。預設為 player_splits.json 的 neural_train_players（順序待確認）。Fold 8/9 必須明確指定")
    # 模型與優化（預設值照 T-031 continue_l1.py；標註「待確認」者見 README）
    ap.add_argument("--ext-npz", type=Path, action="append", default=[],
                    help="外部棋手 compact 快取（可重複），欄位同官方 train_compact，s72 統計需沿用官方值")
    ap.add_argument("--ext-pid-players", type=Path, action="append", default=[],
                    help="與 --ext-npz 一一對應的外部棋手 ID JSON 陣列（ID 需帶 fox:／ogs:／nngs: 前綴）")
    ap.add_argument("--full-pass", action="store_true",
                    help="每個 epoch 每盤棋恰好用一次（取代 --steps-per-epoch 的隨機抽樣）")
    ap.add_argument("--save-every", type=int, default=0, help="每 N 個 epoch 另存 epoch_NNN.pt；0 = 不存")
    ap.add_argument("--early-stop", type=int, default=0,
                    help="訓練 loss 連續 N 個 epoch 沒有創新低就停（全量沒有驗證集）；0 = 關閉")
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
    ap.add_argument("--mixed-k", action="store_true",
                    help="FC C0-T1 混合 K：關卡 = 一位棋手 + K 盤查詢 + 其他盤候選；每批同一個 K；K 權重表見 episodic_qg.K_WEIGHT（K=1→10，K=2,3→5，K=5→3，K=10→2，K=15,20→1）；丟棄已取消（ADR-022，DROP_FRAC=0）。"
                         "每個 epoch 走完所有關卡一次，--steps-per-epoch 不再使用。預設關閉，關閉時行為不變")
    ap.add_argument("--episode-log", action=argparse.BooleanOptionalAction, default=True,
                    help="只mixed-K：每個 epoch 把每個關卡的訓練損失寫到 out-dir/episode_loss/epoch_NNN.npz（pid、K、loss），用來偵測反覆高損失的關卡。不影響訓練；--no-episode-log 關閉")
    ap.add_argument("--hard-list", default=None,
                    help="make_hard_list.py 輸出的 JSON（[[pid, K], ...]）。名單內關卡的損失乘上 --hard-weight；未指定 = 不加權")
    ap.add_argument("--official-weight", type=float, default=1.0, help="C10：官方棋手關卡損失倍率")
    ap.add_argument("--hd1-weight", type=float, default=1.0, help="C10：查詢盤全為 HD1 時的損失倍率（依 HD1 比例線性內插）")
    ap.add_argument("--progress-every", type=int, default=0, help="C11：每 N 步印進度並寫 progress.jsonl；0 = 關")
    ap.add_argument("--hard-weight", type=float, default=1.0,
                    help="名單內關卡的損失倍率。1.0 = 不變（預設）；權重由使用者決定，尚未定案")
    ap.add_argument("--detect-hard-list", type=Path, default=None,
                    help="偵測模式：載入 --detect-ckpt 的模型，抽 --detect-epochs 個 epoch 的關卡，每個 epoch 取損失最高的 --detect-frac，寫出 hard list JSON 後結束（不訓練、不寫 history）")
    ap.add_argument("--detect-ckpt", type=Path, default=None, help="偵測用的模型，例如 epoch_045.pt")
    ap.add_argument("--detect-epochs", type=int, default=3, help="偵測時抽樣的 epoch 數")
    ap.add_argument("--detect-frac", type=float, default=0.01, help="每個抽樣 epoch 取損失最高的比例（與 1%% 丟棄相同）")
    # ---- t1_bundle_new（11-23）C4／C5／C6／C9 ----
    ap.add_argument("--rank-map", type=Path, default=None,
                    help="C5：JSON {棋手ID: 段位索引(int)}。給了就同段位分批（pack_batches_by_rank）；沒給 = 原本隨機打包")
    ap.add_argument("--xbm-size", type=int, default=0,
                    help="C4：跨批次記憶庫大小（候選 centroid 數）。0 = 關閉。建議 batch-p 128 時約 512，使每題負例 ≈ 600")
    ap.add_argument("--xbm-start-epoch", type=int, default=1,
                    help="C4：從第幾個 epoch 起使用記憶庫（從 parent 起跑時建議晚 1–2 個 epoch，等 embedding 穩定）")
    ap.add_argument("--final-margin-epochs", type=int, default=0,
                    help="C6：最後幾個 epoch 改用較大的 ArcFace margin。0 = 關閉")
    ap.add_argument("--force-final-margin", action="store_true",
                    help="C6（手動觸發，使用者 11-24 選 B）：本次執行的每個 epoch 都用較大 margin。截止前停掉訓練，加此旗標續跑")
    ap.add_argument("--final-arc-base-m", type=float, default=0.30, help="C6：最後階段 arc_base 的 m（原 0.22）")
    ap.add_argument("--final-arc-col-m", type=float, default=0.25, help="C6：最後階段 arc_col 的 m（原 0.18）")
    ap.add_argument("--parent-copy-rows", type=int, default=0,
                    help="parent 是混合 K 續訓 checkpoint 時（如 ep100）：只複製前 N 位棋手的 ArcFace 頭（官方 8007），其餘重建")
    ap.add_argument("--parent-pid-players", type=Path, default=None,
                    help="parent 訓練時的 pid 名單（JSON 陣列），用來核對前 N 位順序")
    ap.add_argument("--smoke-steps", type=int, default=0,
                    help="試跑：每個 epoch 只跑前 N 個 batch（0 = 全部）。只用來檢查程式，不用於正式訓練")
    ap.add_argument("--exclude-pids", type=Path, default=None,
                    help="C9：JSON 陣列，驗證集保留的棋手 ID；這些棋手的棋不進訓練")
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
        # ADR 閘門已移除（使用者指示）：不再檢查 --adr-full-refit / DECISIONS.md。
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
    resuming = args.resume or args.resume_from is not None
    if not resuming and ((args.out_dir / "latest.pt").exists() or history_path.exists()):
        refuse(f"{args.out_dir} 已有 latest.pt 或 history.jsonl；請加 --resume（或 --resume-from），或換一個 --out-dir")
    if args.resume_from is not None and not args.resume_from.is_file():
        refuse(f"--resume-from 找不到檔案：{args.resume_from}")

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
    # 外部棋手（fox:／ogs:／nngs:）不在官方 fold 表內，屬正常情況；只在全量 refit 路徑下放行。
    # 其他不認得的 ID 仍然拒跑。
    # 不在 fold 表的棋手（外部資料）直接保留，不擋。只印數量，方便核對。
    unknown = [p for p in pid_players if p not in fmap]
    if unknown:
        print(f"注意：{len(unknown)} 位棋手不在 fold 表中，已保留（例：{unknown[:5]}）", flush=True)
    npz = np.load(args.train_npz or (NN / "train_compact.npz"), allow_pickle=False)
    n_players = int(npz["n_players"])
    if len(pid_players) != n_players:
        refuse(f"pid 清單有 {len(pid_players)} 位棋手，但快取的 n_players 是 {n_players}")
    pid_all = npz["pid_idx"].astype(np.int64)
    if pid_all.size == 0 or pid_all.min() < 0 or pid_all.max() >= n_players:
        refuse("pid_idx 超出範圍")
    allowed = np.array([(p not in fmap) or (fmap[p] in folds) for p in pid_players], dtype=bool)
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

    # ---- 外部棋手（Fox／OGS／NNGS）：接在官方棋手之後，parent 頭的列順序不變 ----
    if args.ext_npz:
        if len(args.ext_npz) != len(args.ext_pid_players):
            refuse("--ext-npz 與 --ext-pid-players 的數量必須相同、順序一一對應")
        for ep, ej in zip(args.ext_npz, args.ext_pid_players):
            ext_ids = load_pid_players(ej)
            bad = [p for p in ext_ids if not p.startswith(EXT_PREFIXES) or p in fmap]
            if bad:
                refuse(f"外部棋手 ID 必須以 {EXT_PREFIXES} 開頭且不在官方 fold 表內：{bad[:5]}")
            if set(ext_ids) & set(pid_players):
                refuse(f"{ep}：外部棋手與已載入棋手重複")
            ez = np.load(ep, allow_pickle=False)
            if int(ez["n_players"]) != len(ext_ids):
                refuse(f"{ep}：n_players {int(ez['n_players'])} 與 pid 清單 {len(ext_ids)} 不符")
            if not (np.array_equal(ez["s72_mean"], train["s72_mean"]) and np.array_equal(ez["s72_std"], train["s72_std"])):
                refuse(f"{ep}：s72_mean／s72_std 必須沿用官方 train_compact 的值")
            epid = ez["pid_idx"].astype(np.int64)
            if epid.size == 0 or epid.min() < 0 or epid.max() >= len(ext_ids):
                refuse(f"{ep}：pid_idx 超出範圍")
            train["pid_idx"] = np.concatenate([train["pid_idx"], epid + len(pid_players)])
            for key in ROW_KEYS:
                if ez[key].shape[0] != epid.shape[0]:
                    refuse(f"{ep}：欄位 {key} 列數與 pid_idx 不同")
                train[key] = np.concatenate([train[key], ez[key]])
            pid_players = pid_players + ext_ids
            print(f"外部快取 {ep}：{len(ext_ids)} 位棋手、{epid.size} 局", flush=True)
        n_players = len(pid_players)

    excluded_idx: set[int] = set()
    if args.exclude_pids is not None:  # C9：驗證集棋手不進訓練（ArcFace 頭仍保留其列，無局 → 不更新）
        ex = set(map(str, json.loads(args.exclude_pids.read_text(encoding="utf-8"))))
        excluded_idx = {i for i, p in enumerate(pid_players) if p in ex}
        print(f"C9 排除驗證集棋手：名單 {len(ex)} 位，對到 {len(excluded_idx)} 位", flush=True)
    p_to_games: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(train["pid_idx"].tolist()):
        if p in excluded_idx:
            continue
        p_to_games[p].append(i)
    rank_of: dict[int, int] = {}
    if args.rank_map is not None:  # C5
        rmap = {str(k): int(v) for k, v in json.loads(args.rank_map.read_text(encoding="utf-8")).items()}
        rank_of = {i: rmap[p] for i, p in enumerate(pid_players) if p in rmap}
        print(f"C5 同段位分批：{len(rank_of)} / {len(pid_players)} 位棋手有段位", flush=True)
    # C10：官方棋手（ID 無外部前綴）的關卡損失乘 --official-weight
    is_official = np.array([not str(p).startswith(("fox_", "ogs_", "nngs_")) for p in pid_players], dtype=bool)
    print(f"C10 官方棋手 {int(is_official.sum())} 位 ×{args.official_weight}；查詢盤 HD1 比例 r → ×(1+r·({args.hd1_weight}-1))", flush=True)
    valid = np.asarray([p for p, ix in p_to_games.items() if len(ix) >= args.batch_g], dtype=np.int32)
    if args.batch_p > len(valid):
        refuse(f"batch-p {args.batch_p} 超過可用棋手數 {len(valid)}")
    p_arrays = {p: np.asarray(p_to_games[p], dtype=np.int32) for p in valid}
    eq = None
    player_games: dict = {}
    if args.mixed_k:
        sys.path.insert(0, str(MIXED_K_DIR))
        import episodic_qg as eq  # noqa: E402  FC C0-T1 關卡、權重、丟棄規則
        player_games = {int(p): np.asarray(ix, dtype=np.int64) for p, ix in p_to_games.items()}
        if not any(len(v) >= eq.G_MIN + 1 for v in player_games.values()):
            refuse("--mixed-k：沒有任何棋手達到最少盤數（K=1 + G_MIN）")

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
        "lr": args.lr, "parent_ckpt": str(args.parent_ckpt), "parent_sha256": parent_sha, "mixed_k": args.mixed_k,
        "bundle": "t1_bundle_new", "test_ks": list(eq.TEST_KS) if eq else None,
        "k_weight": {str(k): v for k, v in eq.K_WEIGHT.items()} if eq else None,
        "rank_grouped": bool(rank_of), "xbm_size": args.xbm_size, "xbm_start_epoch": args.xbm_start_epoch,
        "final_margin_epochs": args.final_margin_epochs, "final_arc_base_m": args.final_arc_base_m,
        "final_arc_col_m": args.final_arc_col_m, "excluded_players": len(excluded_idx),
    }

    latest = args.out_dir / "latest.pt"
    start_epoch = 0
    resume_src = args.resume_from if args.resume_from is not None else latest
    if resuming and resume_src.is_file():
        state = torch.load(resume_src, map_location="cpu", weights_only=False)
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
        resume_best = (float(state.get("best_loss", float("inf"))), int(state.get("since_best", 0)))
        print(f"續跑：從 epoch {start_epoch} 之後繼續（{resume_src}）", flush=True)
        del state
    else:
        if args.resume:
            print("--resume：out-dir 沒有 latest.pt，從 parent 重新開始", flush=True)
        state = torch.load(args.parent_ckpt, map_location="cpu", weights_only=False)
        try:
            model.load_state_dict(state["model"], strict=True)
        except RuntimeError as exc:
            refuse(f"parent 與 --emb-dim={args.emb_dim} 不相容（維度或鍵名不同）：{str(exc)[:300]}")
        init_arc_heads_from_parent(state, arc_base, arc_col, model, train, p_to_games, pid_players,
                                   args, device, n_players)
        del state
    if args.detect_hard_list is None:  # 偵測模式不動 history
        truncate_history(history_path, start_epoch)

    # ---- 訓練迴圈（順序與 T-031 相同，隨機數消耗順序也相同）----
    stop_epoch = args.repro_epochs or args.epochs

    def amp_ctx():
        if args.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def full_pass_batches():
        """One epoch = every game exactly once: shuffle each player's games, cut into batch_g chunks
        (the short tail chunk is topped up by resampling that player's own games), then pack chunks into
        batches of batch_p DISTINCT players (greedy; leftovers carry to the next batch)."""
        chunks = []
        for p in valid:
            ids = rng.permutation(p_arrays[int(p)])
            for s in range(0, len(ids), args.batch_g):
                ch = ids[s:s + args.batch_g]
                if len(ch) < args.batch_g:
                    ch = np.concatenate([ch, rng.choice(p_arrays[int(p)], size=args.batch_g - len(ch), replace=True)])
                chunks.append((int(p), ch))
        order = rng.permutation(len(chunks))
        held: list = []  # chunks whose player was already in the batch being filled
        batch, seen = [], set()
        for i in order:
            item = chunks[i]
            if item[0] in seen:
                held.append(item); continue
            batch.append(item); seen.add(item[0])
            if len(batch) == args.batch_p:
                yield batch
                batch, seen = [], set()
                keep = []
                for h in held:  # re-offer held chunks first (each player at most once per batch)
                    if h[0] in seen or len(batch) == args.batch_p:
                        keep.append(h)
                    else:
                        batch.append(h); seen.add(h[0])
                held = keep
                if len(batch) == args.batch_p:
                    yield batch
                    batch, seen = [], set()
        # tail: the last partial batch and any chunks still held are dropped (logged as dropped_chunks)
        full_pass_batches.dropped = len(batch) + len(held)

    best_loss, since_best = locals().get("resume_best", (float("inf"), 0))
    # 偵測／加權（ADR-022 後的記錄與名單；預設不改變訓練）
    if (args.hard_list is not None or args.hard_weight != 1.0) and not args.mixed_k:
        raise SystemExit("--hard-list / --hard-weight 只能搭配 --mixed-k")
    hard_set = set()
    if args.hard_list is not None:
        with open(args.hard_list, encoding="utf-8") as hf:
            hard_set = {(str(p), int(k)) for p, k in json.load(hf)}
        print(f"hard list：{len(hard_set)} 個關卡，損失倍率 {args.hard_weight}", flush=True)
    if args.mixed_k and args.episode_log:
        (args.out_dir / "episode_loss").mkdir(parents=True, exist_ok=True)
    def mixed_batch_index(batch):
        (kq, kg), items = batch  # 同一批的關卡 K 與候選數相同
        n_per = kq + kg
        indices = [int(i) for e in items for i in np.concatenate([e["query"], e["gallery"]])]
        labels = [e["pid"] for e in items for _ in range(n_per)]
        return kq, kg, n_per, items, indices, labels

    def epoch_drop_masks(batches_list):
        # ADR-022：DROP_FRAC 為 0 時不做丟棄，直接回傳全部保留，也不跑週期開始前的排名前向。
        if eq.DROP_FRAC <= 0:
            return [np.ones(len(b[1]), dtype=bool) for b in batches_list]
        # 整個訓練週期的丟棄名單（user 11-23，ADR-022 前為 1%）：用週期開始時的模型（eval、無梯度）算每個關卡的損失，
        # 全週期一起排名，丟掉最高的 floor(N×DROP_FRAC)。BatchNorm 與 Dropout 在 eval 下不改變狀態。
        model.eval()
        per_batch = []
        with torch.no_grad():
            for batch in batches_list:
                kq, kg, n_per, items, indices, _ = mixed_batch_index(batch)
                gi = np.asarray(indices, dtype=np.int64)
                c = torch.from_numpy(train["coords"][gi].astype(np.int64)).to(device)
                side = torch.from_numpy(train["side"][gi]).to(device)
                s72 = torch.from_numpy(train["s72"][gi]).to(device)
                meta = torch.from_numpy(train["meta"][gi]).to(device)
                ident = torch.zeros(len(gi), dtype=torch.long, device=device)  # D4 第 0 種 = 恆等
                with amp_ctx():
                    zb, zc = model(c, side, s72, meta, sym_ids=ident)
                n_ep = len(items)
                zb3, zc3 = zb.view(n_ep, n_per, -1), zc.view(n_ep, n_per, -1)
                rows = eq.episodic_rows_qg(zb3[:, :kq], zb3[:, kq:], zc3[:, :kq], zc3[:, kq:])
                per_batch.append(rows.float().cpu().numpy())
        model.train()
        return eq.epoch_keep_masks(per_batch, eq.DROP_FRAC)

    if args.detect_hard_list is not None:
        # 偵測：用 detect-ckpt 的模型（eval、無梯度）抽樣數個 epoch 的關卡，每個 epoch 取損失最高的 detect-frac。
        # 無法還原 1–45 epoch 真正被丟掉的關卡（當時的抽樣沒有記錄），這是用同一個模型重新抽樣的近似。
        if not args.mixed_k or args.detect_ckpt is None:
            refuse("--detect-hard-list 需要 --mixed-k 與 --detect-ckpt")
        import make_hard_list as mhl  # 與 episodic_qg.py 同資料夾
        model.load_state_dict(torch.load(args.detect_ckpt, map_location="cpu", weights_only=False)["model"])
        model.eval()
        samples = []
        for si in range(args.detect_epochs):
            eps = eq.enumerate_episodes(player_games, rng)
            batches_d, _ = eq.pack_batches(eps, args.batch_p, rng)
            pids_l, ks_l, loss_l = [], [], []
            with torch.no_grad():
                for (kq, kg), items in batches_d:
                    n_per = kq + kg
                    indices = [int(i) for e in items for i in np.concatenate([e["query"], e["gallery"]])]
                    gi = np.asarray(indices, dtype=np.int64)
                    c = torch.from_numpy(train["coords"][gi].astype(np.int64)).to(device)
                    side = torch.from_numpy(train["side"][gi]).to(device)
                    s72 = torch.from_numpy(train["s72"][gi]).to(device)
                    meta = torch.from_numpy(train["meta"][gi]).to(device)
                    ident = torch.zeros(len(gi), dtype=torch.long, device=device)
                    with amp_ctx():
                        zb, zc = model(c, side, s72, meta, sym_ids=ident)
                    n_ep = len(items)
                    zb3, zc3 = zb.view(n_ep, n_per, -1), zc.view(n_ep, n_per, -1)
                    rows = eq.episodic_rows_qg(zb3[:, :kq], zb3[:, kq:], zc3[:, :kq], zc3[:, kq:])
                    loss_l.append(rows.float().cpu().numpy())
                    pids_l.extend(str(e["pid"]) for e in items)
                    ks_l.extend(int(e["K"]) for e in items)
            samples.append((np.array(pids_l, dtype=str), np.array(ks_l, dtype=np.int64),
                            np.concatenate(loss_l).astype(np.float64)))
            print(f"偵測抽樣 {si + 1}/{args.detect_epochs}：{len(pids_l)} 個關卡", flush=True)
        hard, _, flagged = mhl.select_hard_episodes(samples, frac=args.detect_frac, min_count=1)
        args.detect_hard_list.write_text(json.dumps([[p, k] for p, k in hard], ensure_ascii=False), encoding="utf-8")
        print(f"偵測完成：每次抽樣標出 {flagged} 個，名單 {len(hard)} 個關卡 → {args.detect_hard_list}", flush=True)
        return

    memory = eq.CentroidMemory(args.xbm_size) if (args.mixed_k and args.xbm_size > 0) else None  # C4
    base_m, col_m = arc_base.m, arc_col.m
    for epoch in range(start_epoch + 1, stop_epoch + 1):
        model.train(); arc_base.train(); arc_col.train()
        # C6：最後 final_margin_epochs 個 epoch 改用較大 margin（每個 epoch 開頭設定，續跑也正確）
        late = args.force_final_margin or (args.final_margin_epochs > 0 and epoch > args.epochs - args.final_margin_epochs)
        arc_base.m = args.final_arc_base_m if late else base_m
        arc_col.m = args.final_arc_col_m if late else col_m
        use_mem = memory is not None and epoch >= args.xbm_start_epoch
        # 設定切換（記憶庫開始、margin 加大）會讓訓練 loss 跳高，與前面的 loss 不可比。
        # 切換的那個 epoch 重設 early stop 的最佳值與計數，避免誤停。
        regime = (bool(use_mem), bool(late))
        if epoch == start_epoch + 1:
            prev_regime = regime
            if args.force_final_margin:  # 手動觸發 C6 續跑：前面的 loss 是小 margin 的，不可比
                print("C6 手動觸發：重設 early stop 計數", flush=True)
                best_loss, since_best = float("inf"), 0
        if regime != prev_regime:
            print(f"設定切換 {prev_regime} → {regime}：重設 early stop 計數", flush=True)
            best_loss, since_best = float("inf"), 0
            prev_regime = regime
        loss_sum = 0.0
        n_steps = 0
        started = time.perf_counter()
        epi_dropped = 0
        worst_buf = []
        epi_keys, epi_losses = [], []  # 偵測用：每個關卡的 (pid, K) 與本 epoch 的訓練損失（未乘權重）
        if args.mixed_k:
            episodes = eq.enumerate_episodes(player_games, rng)
            if rank_of:  # C5
                batches, pack_dropped = eq.pack_batches_by_rank(episodes, args.batch_p, rng, rank_of)
            else:
                batches, pack_dropped = eq.pack_batches(episodes, args.batch_p, rng)
            batches = list(batches)
            keep_masks = epoch_drop_masks(batches)
        else:
            batches = full_pass_batches() if args.full_pass else (
                [(int(p), None) for p in rng.choice(valid, size=args.batch_p, replace=False)] for _ in range(args.steps_per_epoch))
        for bi, batch in enumerate(batches):
            if args.smoke_steps and bi >= args.smoke_steps:
                break
            if args.mixed_k:
                kq, kg, n_per, items, indices, labels = mixed_batch_index(batch)
            else:
                indices, labels = [], []
                for p, ch in batch:
                    ids = p_arrays[p]
                    pick = ch if ch is not None else rng.choice(ids, size=args.batch_g, replace=len(ids) < args.batch_g)
                    indices.extend(pick.tolist())
                    labels.extend([p] * args.batch_g)
            n_steps += 1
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
                if args.mixed_k:
                    n_ep = len(items)
                    zb3, zc3 = zb.view(n_ep, n_per, -1), zc.view(n_ep, n_per, -1)
                    if use_mem:  # C4
                        bpids = torch.tensor([int(e["pid"]) for e in items], dtype=torch.long, device=device)
                        rows, new_cm, new_cmc = eq.episodic_rows_qg_mem(zb3[:, :kq], zb3[:, kq:], zc3[:, :kq],
                                                                        zc3[:, kq:], bpids, memory)
                    else:
                        rows = eq.episodic_rows_qg(zb3[:, :kq], zb3[:, kq:], zc3[:, :kq], zc3[:, kq:])
                    rd = rows.detach().float()  # C12：本批損失最大的關卡（未乘權重；不在每步同步 GPU）
                    mx, am = rd.max(0)
                    worst_buf.append((torch.stack([mx, am.float()]), items, kq))
                    if args.episode_log:
                        epi_losses.append(rows.detach().float())
                        epi_keys.extend((str(e["pid"]), int(e["K"])) for e in items)
                    if hard_set:
                        mult = eq.hard_multiplier(items, hard_set, args.hard_weight)
                        rows = rows * torch.from_numpy(mult).to(rows.device, dtype=rows.dtype)
                    if args.official_weight != 1.0 or args.hd1_weight != 1.0:  # C10
                        ow = np.where(is_official[[int(e["pid"]) for e in items]], args.official_weight, 1.0)
                        hd_frac = meta.view(n_ep, n_per, -1)[:, :kq, 1].float().mean(1)
                        w10 = torch.from_numpy(ow).to(rows.device, torch.float32) * (1.0 + hd_frac * (args.hd1_weight - 1.0))
                        rows = rows * w10.to(rows.dtype)
                    loss_epi, n_drop = eq.weighted_mean_keep(rows, keep_masks[bi], eq.episode_weight(kq))
                    epi_dropped += n_drop
                else:
                    loss_epi = metric.episodic_contrastive_loss(zb, zc, args.batch_p, args.batch_g, rng, device)
                loss = loss_arc + args.epi_weight * loss_epi
            loss.backward()  # 反向傳播在 autocast 之外
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_norm)
            opt.step(); sched.step()
            if args.mixed_k and use_mem:  # C4：本批 centroid 在更新後才入庫（detach）
                memory.enqueue(new_cm, new_cmc, bpids)
            loss_sum += float(loss.detach())
            if args.progress_every and n_steps % args.progress_every == 0:  # C11 每 N 步回報
                run = loss_sum / n_steps
                prog = {"epoch": epoch, "step": n_steps, "of": len(batches) if args.mixed_k else None,
                        "run_loss": round(run, 4), "best_epoch_loss": None if best_loss == float("inf") else round(best_loss, 4),
                        "vs_best_pct": None if best_loss == float("inf") else round(100 * (run - best_loss) / best_loss, 2),
                        "sec": round(time.perf_counter() - started, 1)}
                print("進度 " + json.dumps(prog, ensure_ascii=False), flush=True)
                with (args.out_dir / "progress.jsonl").open("a", encoding="utf-8") as pf:
                    pf.write(json.dumps(prog) + "\n")
        result = {"epoch": epoch, "loss": loss_sum / max(n_steps, 1), "steps": n_steps,
                  "seconds": time.perf_counter() - started, "lr": opt.param_groups[0]["lr"],
                  "arc_m": [arc_base.m, arc_col.m], "xbm_used": bool(use_mem),
                  "xbm_len": len(memory) if memory is not None else 0}
        if worst_buf:  # C12：本 epoch 損失最大的 5 個關卡
            vals = torch.stack([w[0] for w in worst_buf]).cpu().numpy()
            top = []
            for bi_ in np.argsort(-vals[:, 0])[:5]:
                _, its, kq_ = worst_buf[bi_]
                e = its[int(vals[bi_, 1])]
                pi = int(e["pid"])
                top.append({"pid": str(pid_players[pi]), "K": int(kq_), "loss": round(float(vals[bi_, 0]), 4),
                            "rank": rank_of.get(pi), "official": bool(is_official[pi]),
                            "n_games": len(p_to_games.get(pi, []))})
            result["worst"] = top
        if args.full_pass:
            result["dropped_chunks"] = int(getattr(full_pass_batches, "dropped", 0))
        if args.mixed_k:
            result["pack_dropped_episodes"] = int(pack_dropped)
            result["epi_dropped_rows"] = int(epi_dropped)
        if eval_on and (epoch % args.eval_every == 0 or epoch == args.epochs):
            model.eval()
            with torch.no_grad():
                qzb, czb, qzc, czc = metric.extract_embeddings(model, qz, device, n_tta=args.eval_tta)
                nnscore = metric.score_neural_pool(qzb, czb, qzc, czc, qz)
                nn_mix = (0.35 * nnscore["nn_cent"] + 0.15 * nnscore["nn_samec"]
                          + 0.35 * nnscore["nn_g2g"] + 0.15 * nnscore["nn_g2g_col"])
                result["tune_nn_solo"] = sym.eval_score_matrix(nn_mix, qz["truth_indices"], qz["query_sizes"])
        if args.mixed_k and args.episode_log and epi_losses:
            ep_path = args.out_dir / "episode_loss" / f"epoch_{epoch:03d}.npz"
            ep_tmp = ep_path.with_name(ep_path.name + ".tmp")
            with open(ep_tmp, "wb") as ef:
                np.savez(ef, pid=np.array([p for p, _ in epi_keys], dtype=str),
                         K=np.array([k for _, k in epi_keys], dtype=np.int16),
                         loss=torch.cat(epi_losses).cpu().numpy().astype(np.float32))
            os.replace(ep_tmp, ep_path)
        # 先寫 history 再寫 checkpoint；中斷時續跑會把多出的 history 行截掉
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        save_atomic({"model": model.state_dict(), "arc_base": arc_base.state_dict(),
                     "arc_col": arc_col.state_dict(), "optimizer": opt.state_dict(),
                     "scheduler": sched.state_dict(), "epoch": epoch,
                     "rng_state": rng.bit_generator.state, "config": config,
                     "best_loss": best_loss, "since_best": since_best}, latest)
        if args.save_every and epoch % args.save_every == 0:
            shutil.copyfile(latest, args.out_dir / f"epoch_{epoch:03d}.pt")
        print(json.dumps(result), flush=True)
        # early stop on TRAINING loss (full refit has no held-out set); stopping does not select an epoch:
        # the last epoch trained is what final.pt holds.
        if result["loss"] < best_loss:
            best_loss, since_best = result["loss"], 0
            shutil.copyfile(latest, args.out_dir / "best.pt")  # best by TRAINING loss (no held-out set)
        else:
            since_best += 1
        if args.early_stop and since_best >= args.early_stop:
            print(f"early stop：訓練 loss 連續 {since_best} 個 epoch 沒有創新低，停在 epoch {epoch}", flush=True)
            stop_epoch = epoch
            break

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

    # 11-23 確認：保留兩個 checkpoint，不挑 epoch、不依任何分數選擇。
    #   best.pt = 訓練 loss 最低的那一個 epoch（上方迴圈已寫入）
    #   last.pt = 最後一個完成的 epoch（停在早停或跑完 --epochs 時的 latest.pt）
    if latest.is_file():
        tmp = args.out_dir / "last.pt.tmp"
        shutil.copyfile(latest, tmp)
        os.replace(tmp, args.out_dir / "last.pt")
        print(f"完成：last.pt = 最後一個完成的 epoch（未依任何分數挑選）；best.pt 存在：{(args.out_dir / 'best.pt').is_file()}", flush=True)


if __name__ == "__main__":
    main()
