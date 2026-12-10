"""E5-EGO-SERESNET stage-2 fine-tune for the T2 bundle.

Starts from a stage-1 checkpoint (--init-ckpt), fine-tunes on the training rows selected by
cache_filter_v2/keep_rows_v2.npy with a lower learning rate (--lr), plain cross-entropy loss,
and selects the checkpoint by holdout fold 7 accuracy only. Fold 7 is never trained on.

Per-epoch fold-7 accuracy is written to <out-dir>/stage2_log.json. The best checkpoint
(by fold-7 accuracy) is written to <out-dir>/best_fold7.pth.

Row selection:
- keep_rows_v2.npy holds GLOBAL row ids in the uint8 shard-cache order (train partition, Folds
  0-6, 8, 9). Each global id is mapped to (player_id, game_id, rank) through the shard meta
  files (shard_*_meta.jsonl) in --cache-meta-dir, then used to filter the official SGF rows.
- Fold 7 rows come from the official SGF rows with fold == 7 (not filtered by keep_rows; the
  keep file only covers the train partition).

Imports used:
- data_adapters: RANKS, read_official_sgf_rows, sgf_to_e5_inputs
- models.registry: build_model
- train_t2.py is NOT imported. Its SGFDataset requires a K value per row from --sidecar-csv
  (K is still TODO in SIDECAR.md), and its loss uses K x rank weights. This script uses plain
  cross-entropy as specified.

Dry check (no data, no training):
  python e5_stage2.py --dry-check
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

BUNDLE = Path(__file__).resolve().parent
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))

from data_adapters import RANKS, read_official_sgf_rows, sgf_to_e5_inputs  # noqa: E402
from models.registry import build_model  # noqa: E402

MODEL_NAME = "E5-EGO-SERESNET"
HOLDOUT_FOLD = 7
NUM_FOLDS = 10
SEED = 20261105
DEFAULT_KEEP = BUNDLE / "cache_filter_v2" / "keep_rows_v2.npy"
DEFAULT_OUT = BUNDLE / "runs" / "E5_stage2"


# ------------------------------------------------------------------ row selection
def load_keep_keys(cache_meta_dir: Path, keep_path: Path) -> set[tuple[str, str, str]]:
    """Map global keep_rows ids to (player_id, game_id, rank) keys via shard meta files."""
    keep = np.load(keep_path, allow_pickle=False).astype(np.int64)
    keep_set = set(keep.tolist())
    metas = sorted(cache_meta_dir.glob("shard_*_meta.jsonl"))
    if not metas:
        raise FileNotFoundError(f"no shard_*_meta.jsonl under {cache_meta_dir}")
    keys: set[tuple[str, str, str]] = set()
    g = 0
    for mp in metas:
        with mp.open("r", encoding="utf-8") as f:
            for line in f:
                if g in keep_set:
                    m = json.loads(line)
                    if int(m["fold"]) == HOLDOUT_FOLD:
                        raise ValueError(f"keep_rows id {g} is fold {HOLDOUT_FOLD} (holdout)")
                    keys.add((str(m["player_id"]), str(m["game_id"]), str(m["rank"])))
                g += 1
    if int(keep.max()) >= g:
        raise ValueError(f"keep_rows max id {int(keep.max())} >= cache row count {g}")
    if len(keys) != len(keep):
        raise ValueError(f"keep key count {len(keys)} != keep_rows {len(keep)} (duplicate keys?)")
    logging.info("keep_rows mapped: %d keys from %d cache rows", len(keys), g)
    return keys


def select_rows(args, keep_keys):
    train_folds = set(range(NUM_FOLDS)) - {HOLDOUT_FOLD}
    rows = read_official_sgf_rows(args.train_dir, args.fold_assignment, args.split_manifest, train_folds)
    train = [r for r in rows if (r["player_id"], r["game_id"], r["rank"]) in keep_keys]
    if any(r["fold"] == HOLDOUT_FOLD for r in train):
        raise RuntimeError("fold 7 row leaked into training rows")
    holdout = read_official_sgf_rows(args.train_dir, args.fold_assignment, args.split_manifest,
                                     {HOLDOUT_FOLD})
    if not holdout or any(r["fold"] != HOLDOUT_FOLD for r in holdout):
        raise RuntimeError("holdout fold 7 selection failed")
    logging.info("train rows (after keep_rows)=%d (raw train-fold rows=%d); holdout fold 7 rows=%d",
                 len(train), len(rows), len(holdout))
    return train, holdout


class E5RowDataset(Dataset):
    """One official game -> (bits [6,19,19] uint16-as-float, scalars [6,3], rank index)."""

    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows[i]
        bits, sc = sgf_to_e5_inputs(r["sgf"], r["color"])
        return bits, sc, RANKS.index(r["rank"])


# ------------------------------------------------------------------ model / eval
def load_init(model: torch.nn.Module, path: Path) -> None:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    if not any(k.startswith("game.") for k in state):
        # checkpoint saved from the bare EgoSEResNetGame (no E5Stage1 wrapper)
        model.game.load_state_dict(state, strict=True)
    else:
        model.load_state_dict(state, strict=True)


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, int]:
    model.eval()
    correct = n = 0
    for bits, sc, y in loader:
        logits = model(bits.to(device, torch.float32), sc.to(device, torch.float32))
        correct += int((logits.argmax(dim=1).cpu() == y).sum())
        n += len(y)
    return correct / max(n, 1), n


def write_log(path: Path, log: dict) -> None:
    path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


def train(args) -> int:
    missing = [name for name in ("init_ckpt", "train_dir", "fold_assignment", "split_manifest", "cache_meta_dir")
               if getattr(args, name) is None]
    if missing:
        raise SystemExit(f"training needs: {', '.join('--' + m.replace('_', '-') for m in missing)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.out_dir / "stage2.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    torch.manual_seed(SEED)
    device = torch.device(args.device)

    keep_keys = load_keep_keys(args.cache_meta_dir, args.keep_rows)
    train_rows, holdout_rows = select_rows(args, keep_keys)

    model = build_model(MODEL_NAME)
    load_init(model, args.init_ckpt)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    gen = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(E5RowDataset(train_rows), batch_size=args.batch_size, shuffle=True,
                              generator=gen, num_workers=args.workers)
    holdout_loader = DataLoader(E5RowDataset(holdout_rows), batch_size=args.batch_size, shuffle=False,
                                num_workers=args.workers)

    log = {
        "model": MODEL_NAME, "init_ckpt": str(args.init_ckpt), "holdout_fold": HOLDOUT_FOLD,
        "selection": "best epoch by fold-7 accuracy (epochs 1..N; baseline logged, not selectable)",
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_rows": len(train_rows), "holdout_rows": len(holdout_rows),
        "baseline_fold7_acc": None, "epochs": [], "best_epoch": None, "best_fold7_acc": None,
    }
    base_acc, _ = evaluate(model, holdout_loader, device)
    log["baseline_fold7_acc"] = base_acc
    logging.info("baseline (init ckpt) fold-7 acc=%.4f", base_acc)

    best_acc = -1.0
    best_path = args.out_dir / "best_fold7.pth"
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, n = 0.0, 0
        for bits, sc, y in train_loader:
            logits = model(bits.to(device, torch.float32), sc.to(device, torch.float32))
            loss = F.cross_entropy(logits, y.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
            n += len(y)
        train_loss = loss_sum / max(n, 1)
        acc, nh = evaluate(model, holdout_loader, device)
        is_best = acc > best_acc
        if is_best:
            best_acc, best_epoch = acc, epoch
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "fold7_acc": acc,
                        "init_ckpt": str(args.init_ckpt), "lr": args.lr}, best_path)
        entry = {"epoch": epoch, "train_loss": train_loss, "fold7_acc": acc, "fold7_n": nh,
                 "lr": args.lr, "seconds": round(time.time() - t0, 1), "is_best": is_best}
        log["epochs"].append(entry)
        log["best_epoch"], log["best_fold7_acc"] = best_epoch, best_acc
        write_log(args.out_dir / "stage2_log.json", log)
        logging.info("epoch %d loss=%.4f fold7_acc=%.4f%s", epoch, train_loss, acc, " (best)" if is_best else "")
    logging.info("done. best epoch=%s fold7_acc=%.4f -> %s", best_epoch, best_acc, best_path)
    return 0


def dry_check() -> int:
    """Forward a random (2,18,19,19) tensor through the game net only. No data, no training."""
    model = build_model(MODEL_NAME).eval()
    x = torch.rand(2, 18, 19, 19)
    sc = torch.zeros(2, 1, 3)
    with torch.no_grad():
        out = model.game(x.unsqueeze(1), sc)  # game net takes (B, T, 18, 19, 19); T=1 here
    assert tuple(out.shape) == (2, 10), out.shape
    print(f"dry check ok: input {tuple(x.shape)} -> logits {tuple(out.shape)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-check", action="store_true", help="random-tensor forward only; exit")
    ap.add_argument("--init-ckpt", type=Path, default=None, help="stage-1 checkpoint to start from")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--train-dir", type=Path, default=None, help="dir of official train_<RANK>.csv")
    ap.add_argument("--fold-assignment", type=Path, default=None, help="fold_assignment_v1.json")
    ap.add_argument("--split-manifest", type=Path, default=None, help="split_manifest_v1.json")
    ap.add_argument("--cache-meta-dir", type=Path, default=None,
                    help="dir with shard_*_meta.jsonl in the cache order that keep_rows_v2 indexes")
    ap.add_argument("--keep-rows", type=Path, default=DEFAULT_KEEP)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    if args.dry_check:
        return dry_check()
    if args.epochs < 1:
        raise SystemExit("--epochs must be >= 1")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
