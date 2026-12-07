"""#437 v118 / RESNET-E4-MEAN: fine-tune the Folds-0-6 parent on official F0-6 rows + v117D external rows.

Parent: legacy M3_T2_ResNet_cached_adaptive/epoch_04.pth (sha256 checked below). This is the checkpoint
behind the RESNET-E4-MEAN contract (contract_manifest.json: source epoch_04.pth, aggregation mean).

Differences from legacy scripts/r2_gpu/train_t2_cached.py (full list in CHANGES.md):
- initialises from the parent weights (strict load) instead of random init
- data = union of official train_folds_0_6 shards (702,111 rows) and external shards (v117D)
- one epoch over the union (external rows mixed in by uniform shuffle, so their share is their row share)
- constant lr 1e-3, AdamW wd 1e-4, bf16 autocast, clip 2.0, batch 256 (the legacy run had no decay schedule)
- the parent's optimizer state was not saved (epoch_*.pth holds model weights only), so Adam moments start at zero
- per-epoch deterministic permutation (seeded), so a resumed epoch replays the same batches
- Fold 7, 8 and 9 are never read: both cache manifests must show fold9 = 0 and no fold-8 or fold-7 partition is used.

GPU only: refuses to run without CUDA (AGENTS.md: no CPU backprop).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

LEGACY = Path(r"<DESKTOP>\NOPE_AICUP\data\legacy\aicup-wt-gpu")
sys.path.insert(0, str(LEGACY))
from models.network import GoRankResNet  # noqa: E402

PARENT = LEGACY / "runs/r2_gpu/M3_T2_ResNet_cached_adaptive/epoch_04.pth"
PARENT_SHA256 = "9654803d535fcf5f9c28d83e60869da8f4d2826c9cd54e400fa5750f16744bb4"
OFFICIAL_CACHE = LEGACY / "runs/r2_gpu/cache/t2_uint8_shards_v1"
OFFICIAL_PART = "train_folds_0_6"
OFFICIAL_ROWS = 702111
EXT_CACHE = Path(r"D:\AICUP_T118\cache\ext_fox_v117d_v1")
EXT_PART = "train_external_fox_v117d"
SEED = 20261105  # same seed as the legacy trainer
RUN_DIR = Path(r"D:\AICUP_T118\runs\RESNET-E4-MEAN-v118")
LOG_DIR = Path(r"<DESKTOP>\AICUP-2026-Go\members\3rskine\results\T-437-fox-official-map\v118\RESNET-E4-MEAN\logs")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class UnionShardDataset(Dataset):
    """Concatenates shard lists from several cache partitions (uint8 x, int labels y)."""

    def __init__(self, sources: list[tuple[Path, str]]):
        self.shards: list[tuple[Path, dict]] = []
        ends, total = [], 0
        for root, part in sources:
            manifest = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8"))
            for sh in manifest["shards"][part]["shards"]:
                self.shards.append((root / part, sh))
                total += int(sh["count"])
                ends.append(total)
        self.ends = np.asarray(ends, dtype=np.int64)
        self.starts = np.concatenate(([0], self.ends[:-1])).astype(np.int64)
        self.total = total
        self._arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int):
        si = int(np.searchsorted(self.ends, index, side="right"))
        if si not in self._arrays:
            d, sh = self.shards[si]
            x = np.load(d / sh["features"], mmap_mode="r", allow_pickle=False)
            y = np.load(d / sh["labels"], mmap_mode="r", allow_pickle=False)
            self._arrays[si] = (x, y)
        x, y = self._arrays[si]
        j = index - int(self.starts[si])
        return torch.from_numpy(np.array(x[j], copy=True)), int(y[j])


class EpochPermSampler(Sampler):
    """Seeded permutation per epoch: resume skips N batches and replays the same order."""

    def __init__(self, n: int, seed: int):
        self.n = int(n)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + 1000003 * self.epoch)
        yield from torch.randperm(self.n, generator=g).tolist()

    def __len__(self) -> int:
        return self.n


def gpu_util() -> int | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5)
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def gpu_mem() -> str:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                       text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines()[0].strip()
    except Exception:
        return ""


def train_effective_batch(model, optimizer, x: torch.Tensor, y: torch.Tensor, device: torch.device):
    """Same as legacy: effective batch = len(y); halves the micro-batch on CUDA OOM."""
    n = len(y)
    micro = n
    while micro >= 1:
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        correct = 0
        try:
            for start in range(0, n, micro):
                xb = x[start:start + micro].to(device=device, dtype=torch.float32, non_blocking=True)
                yb = y[start:start + micro].to(device=device, dtype=torch.long, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float(), yb)
                (loss * (len(yb) / n)).backward()
                loss_total += float(loss.detach()) * len(yb)
                correct += int((logits.detach().argmax(dim=1) == yb).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            return loss_total / n, correct / n, micro
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            optimizer.zero_grad(set_to_none=True)
            xb = yb = logits = loss = None
            torch.cuda.empty_cache()
            gc.collect()
            if micro == 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("CUDA OOM; retrying effective batch=%d with microbatch=%d", n, micro)
    raise RuntimeError("Could not fit one sample on the GPU")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-cache", type=Path, default=OFFICIAL_CACHE)
    ap.add_argument("--ext-cache", type=Path, default=EXT_CACHE)
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--gate-minutes", type=float, default=10.0)
    ap.add_argument("--gpu-util-min", type=float, default=85.0)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Task 2 training (AGENTS.md: no CPU backprop)")
    if sha256(PARENT) != PARENT_SHA256:
        raise ValueError("parent checkpoint sha256 mismatch")
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"refusing to overwrite nonempty run dir {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    off_manifest_path = args.official_cache / "cache_manifest.json"
    ext_manifest_path = args.ext_cache / "cache_manifest.json"
    off_manifest = json.loads(off_manifest_path.read_text(encoding="utf-8"))
    ext_manifest = json.loads(ext_manifest_path.read_text(encoding="utf-8"))
    if int(off_manifest.get("fold9_sgfs_read_or_featurized", -1)) != 0:
        raise ValueError("official cache does not certify zero Fold 9 SGFs")
    if int(off_manifest["counts"][OFFICIAL_PART]) != OFFICIAL_ROWS:
        raise ValueError("official Folds 0-6 row count differs from the parent cache")
    if int(ext_manifest.get("fold9_sgfs_read_or_featurized", -1)) != 0 or ext_manifest.get("fold7_read") is not False:
        raise ValueError("external cache manifest does not certify its Fold 7/9 status")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.log_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ds = UnionShardDataset([(args.official_cache, OFFICIAL_PART), (args.ext_cache, EXT_PART)])
    ext_rows = int(ext_manifest["counts"][EXT_PART])
    logging.info("dataset rows official=%d external=%d total=%d external_share=%.4f",
                 OFFICIAL_ROWS, ext_rows, ds.total, ext_rows / ds.total)
    if ds.total != OFFICIAL_ROWS + ext_rows:
        raise ValueError("union dataset size mismatch")

    model = GoRankResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    identity = {"official_manifest": str(off_manifest_path), "official_manifest_sha256": sha256(off_manifest_path),
                "external_manifest": str(ext_manifest_path), "external_manifest_sha256": sha256(ext_manifest_path),
                "parent": str(PARENT), "parent_sha256": PARENT_SHA256}
    start_epoch, resume_skip_batches = 1, 0
    steps = images = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("identity") != identity:
            raise ValueError("resume checkpoint was built from a different parent or cache")
        model.load_state_dict(state["model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("epoch_complete", False):
            start_epoch = int(state["epoch"]) + 1
        else:
            start_epoch = int(state["epoch"])
            resume_skip_batches = int(state.get("epoch_step", 0))
        steps = int(state.get("step", 0))
        images = int(state.get("training_images", 0))
        logging.info("resumed from %s next_epoch=%d skip_batches=%d", args.resume, start_epoch, resume_skip_batches)
    else:
        parent_state = torch.load(PARENT, map_location="cpu", weights_only=False)
        model.load_state_dict(parent_state["model_state_dict"])
        logging.info("initialised from parent %s (sha256 verified)", PARENT)

    sampler = EpochPermSampler(ds.total, SEED)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None, drop_last=True)

    def ckpt_payload(epoch, epoch_step, epoch_complete):
        return {"epoch": epoch, "step": steps, "training_images": images, "epoch_step": epoch_step,
                "epoch_complete": epoch_complete, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "identity": identity}

    gpu_csv = args.log_dir / "gpu_util.csv"
    write_header = not gpu_csv.exists() or gpu_csv.stat().st_size == 0
    active_gpu: list[float] = []
    gate_done = False
    epoch_records: list[dict] = []
    losses: list[float] = []
    min_micro = args.batch_size
    started = time.perf_counter()
    last_gpu_sample = 0.0
    with gpu_csv.open("a", encoding="utf-8", newline="") as gf:
        gw = csv.writer(gf)
        if write_header:
            gw.writerow(["elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
        logging.info("config batch=%d workers=%d lr=%g wd=%g epochs=%d steps_per_epoch=%d",
                     args.batch_size, args.workers, args.lr, args.weight_decay, args.epochs, ds.total // args.batch_size)
        for epoch in range(start_epoch, args.epochs + 1):
            sampler.set_epoch(epoch)
            epoch_started = time.perf_counter()
            epoch_start_steps, epoch_start_images = steps, images
            epoch_losses: list[float] = []
            epoch_step = resume_skip_batches if epoch == start_epoch else 0
            model.train()
            for batch_index, (x, y) in enumerate(loader):
                if epoch == start_epoch and batch_index < resume_skip_batches:
                    continue
                now = time.perf_counter() - started
                if now - last_gpu_sample >= 5.0:
                    util = gpu_util()
                    gw.writerow([f"{now:.2f}", "" if util is None else util, gpu_mem()])
                    gf.flush()
                    if util is not None:
                        active_gpu.append(float(util))
                    last_gpu_sample = now
                loss_value, _acc, micro = train_effective_batch(model, optimizer, x, y, device)
                min_micro = min(min_micro, micro)
                steps += 1
                images += len(y)
                losses.append(loss_value)
                epoch_losses.append(loss_value)
                epoch_step += 1
                if steps % 50 == 0:
                    rate = images / max(time.perf_counter() - started, 1e-9)
                    logging.info("epoch=%d step=%d images=%d loss=%.5f images_per_sec=%.2f elapsed=%.1fs",
                                 epoch, steps, images, float(np.mean(losses[-50:])), rate,
                                 time.perf_counter() - started)
                if steps % args.ckpt_every == 0:
                    torch.save(ckpt_payload(epoch, epoch_step, False), RUN_DIR_CKPT(args))
                if not gate_done and time.perf_counter() - started >= args.gate_minutes * 60:
                    gf.flush()
                    mean_util = float(np.mean(active_gpu)) if active_gpu else 0.0
                    (args.log_dir / "gpu_gate.json").write_text(json.dumps({
                        "gate_elapsed_seconds": time.perf_counter() - started,
                        "samples": len(active_gpu), "mean_gpu_util_percent": mean_util,
                        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                        "required_percent": args.gpu_util_min, "passed": mean_util >= args.gpu_util_min,
                    }, indent=2) + "\n", encoding="utf-8")
                    if mean_util < args.gpu_util_min:
                        raise RuntimeError(f"GPU utilization gate failed: {mean_util:.2f}% < {args.gpu_util_min:.2f}%")
                    logging.info("GPU utilization gate passed: %.2f%% (%d samples)", mean_util, len(active_gpu))
                    gate_done = True
                if args.max_steps and steps >= args.max_steps:
                    break
            torch.save(ckpt_payload(epoch, 0, True), RUN_DIR_CKPT(args))
            torch.save({"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                        "training_images": images, "epoch_step": 0, "epoch_complete": True,
                        "identity": identity}, args.run_dir / f"epoch_{epoch:02d}.pth")
            elapsed = time.perf_counter() - epoch_started
            epoch_records.append({"epoch": epoch, "steps": steps - epoch_start_steps,
                                  "training_images": images - epoch_start_images,
                                  "mean_train_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
                                  "train_seconds": elapsed,
                                  "images_per_second": (images - epoch_start_images) / max(elapsed, 1e-9)})
            logging.info("epoch %d complete: %s", epoch, json.dumps(epoch_records[-1]))
            if args.max_steps and steps >= args.max_steps:
                break

    final = args.run_dir / f"epoch_{args.epochs:02d}.pth"
    manifest = {
        "ticket": "T-437 v118", "member": "RESNET-E4-MEAN", "model": "models.network.GoRankResNet",
        "parent": str(PARENT), "parent_sha256": PARENT_SHA256,
        "initialisation": "parent model_state_dict (strict); fresh AdamW (parent optimizer state not saved)",
        "official_cache_manifest_sha256": identity["official_manifest_sha256"],
        "external_cache_manifest_sha256": identity["external_manifest_sha256"],
        "rows": {"official_folds_0_6": OFFICIAL_ROWS, "external_v117d": ext_rows, "union": ds.total,
                 "external_share": ext_rows / ds.total},
        "schedule": {"epochs": args.epochs, "lr": args.lr, "scheduler": None, "weight_decay": args.weight_decay,
                     "batch_size": args.batch_size, "drop_last": True, "bf16_autocast": True, "grad_clip": 2.0,
                     "sampler": "seeded per-epoch permutation"},
        "epochs": epoch_records, "total_steps": steps, "total_training_images": images,
        "minimum_microbatch": min_micro, "mean_loss_last_250": float(np.mean(losses[-250:])) if losses else None,
        "checkpoint_final": str(final),
        "checkpoint_final_sha256": sha256(final) if final.exists() else None,
        "fold7_read": False, "fold8_read": False, "fold9_sgfs_read_or_featurized": 0,
        "resume_from": str(args.resume) if args.resume else None,
        "wall_seconds": time.perf_counter() - started,
    }
    (args.log_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logging.info("training complete steps=%d images=%d final=%s", steps, images, final)
    return 0


def RUN_DIR_CKPT(args) -> Path:
    return args.run_dir / "last_checkpoint.pth"


if __name__ == "__main__":
    raise SystemExit(main())
