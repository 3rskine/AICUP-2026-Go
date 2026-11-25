"""Headless GoRankResNet trainer for precomputed fold-safe uint8 shards."""
from __future__ import annotations

import os
import argparse
import csv
import hashlib
import json
import logging
import math
import gc
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.network import GoRankResNet

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")


class ShardDataset(Dataset):
    def __init__(self, cache: Path):
        manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
        if manifest.get("fold9_sgfs_read_or_featurized") != 0:
            raise ValueError("Feature cache does not certify zero Fold 9 SGFs")
        self.shards = manifest["shards"]["train_folds_0_6"]["shards"]
        self.ends = np.cumsum([int(x["count"]) for x in self.shards])
        self.total = int(self.ends[-1]) if len(self.ends) else 0
        self.cache = cache / "train_folds_0_6"
        self._arrays: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.max_cached_shards: int | None = None

    def __len__(self):
        return self.total

    def __getitem__(self, index: int):
        shard_idx = int(np.searchsorted(self.ends, index, side="right"))
        start = 0 if shard_idx == 0 else int(self.ends[shard_idx - 1])
        if shard_idx not in self._arrays:
            if self.max_cached_shards is not None:
                while len(self._arrays) >= self.max_cached_shards:
                    self._arrays.pop(next(iter(self._arrays)))
            shard = self.shards[shard_idx]
            x = np.load(self.cache / shard["features"], mmap_mode="r", allow_pickle=False)
            y = np.load(self.cache / shard["labels"], mmap_mode="r", allow_pickle=False)
            self._arrays[shard_idx] = (x, y)
        x, y = self._arrays[shard_idx]
        return torch.from_numpy(np.array(x[index - start], copy=True)), int(y[index - start])


def gpu_util() -> int | None:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                                      text=True, stderr=subprocess.DEVNULL, timeout=5)
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def train_effective_batch(model, optimizer, x: torch.Tensor, y: torch.Tensor, device: torch.device):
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
            try:
                del xb, yb, logits, loss
            except UnboundLocalError:
                pass
            torch.cuda.empty_cache(); gc.collect()
            if micro == 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("CUDA OOM; retrying effective batch=%d with microbatch=%d", n, micro)
    raise RuntimeError("Could not fit one sample on the GPU")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/t2_uint8_shards_v1")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--gate-minutes", type=float, default=10.0)
    ap.add_argument("--gpu-util-min", type=float, default=85.0)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"Refusing to overwrite nonempty run directory: {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.run_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Task 2 training")
    torch.manual_seed(20261105); np.random.seed(20261105)
    device = torch.device("cuda")
    model = GoRankResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    start_epoch = 1; resume_state = None; resume_skip_batches = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "model_state_dict" not in state:
            raise ValueError("Resume checkpoint has no model_state_dict")
        if not state.get("cache_manifest"):
            raise ValueError("Resume checkpoint lacks the precomputed-cache identity; refusing a format/split mismatch")
        if Path(state["cache_manifest"]).resolve() != (args.cache_dir / "cache_manifest.json").resolve():
            raise ValueError("Resume checkpoint was trained from a different feature cache")
        model.load_state_dict(state["model_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if state.get("epoch_complete", False):
            start_epoch = int(state.get("epoch", 0)) + 1
        else:
            start_epoch = int(state.get("epoch", 1))
            resume_skip_batches = int(state.get("epoch_step", 0))
        resume_state = state
        logging.info("resumed checkpoint=%s next_epoch=%d", args.resume, start_epoch)
    ds = ShardDataset(args.cache_dir)
    if ds.total == 0:
        raise ValueError("No training shards found")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None, drop_last=True)
    gpu_csv = args.run_dir / "gpu_util.csv"
    write_header = not gpu_csv.exists() or gpu_csv.stat().st_size == 0
    active_gpu_values: list[float] = []
    with gpu_csv.open("a", encoding="utf-8", newline="") as gf:
        gw = csv.writer(gf)
        if write_header:
            gw.writerow(["elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
        logging.info("dataset_games=%d batch_size=%d dataloader_workers=%d pin_memory=true persistent_workers=true",
                     ds.total, args.batch_size, args.workers)
        started = time.perf_counter(); last_gpu_sample = 0.0
        steps = int(resume_state.get("step", 0)) if resume_state else 0
        images = int(resume_state.get("training_images", 0)) if resume_state else 0
        losses = []; epoch_records = []; min_microbatch = args.batch_size
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_started = time.perf_counter(); epoch_start_images = images; epoch_start_steps = steps
            epoch_losses = []
            epoch_step = resume_skip_batches if epoch == start_epoch else 0
            model.train()
            for batch_index, (x, y) in enumerate(loader):
                if epoch == start_epoch and batch_index < resume_skip_batches:
                    continue
                now = time.perf_counter() - started
                if now - last_gpu_sample >= 5.0:
                    util = gpu_util()
                    try:
                        mem = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                                      text=True, stderr=subprocess.DEVNULL, timeout=5).splitlines()[0].strip()
                    except Exception:
                        mem = ""
                    gw.writerow([f"{now:.2f}", "" if util is None else util, mem]); gf.flush()
                    if util is not None:
                        active_gpu_values.append(float(util))
                    last_gpu_sample = now
                loss_value, batch_accuracy, micro = train_effective_batch(model, optimizer, x, y, device)
                min_microbatch = min(min_microbatch, micro)
                steps += 1; images += len(y); losses.append(loss_value); epoch_losses.append(loss_value)
                epoch_step += 1
                if steps % 50 == 0:
                    rate = images / max(time.perf_counter() - started, 1e-9)
                    logging.info("epoch=%d step=%d images=%d loss=%.5f images_per_sec=%.2f elapsed=%.1fs",
                                 epoch, steps, images, float(np.mean(losses[-50:])), rate,
                                 time.perf_counter() - started)
                if steps % 250 == 0:
                    torch.save({"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(), "training_images": images,
                                "epoch_step": epoch_step, "epoch_complete": False,
                                "cache_manifest": str(args.cache_dir / "cache_manifest.json")},
                               args.run_dir / "last_checkpoint.pth")
                if args.max_steps and steps >= args.max_steps:
                    break
                if time.perf_counter() - started >= args.gate_minutes * 60:
                    gf.flush()
                    mean_util = float(np.mean(active_gpu_values)) if active_gpu_values else 0.0
                    (args.run_dir / "gpu_gate.json").write_text(json.dumps({
                        "gate_elapsed_seconds": time.perf_counter() - started,
                        "samples": len(active_gpu_values), "mean_gpu_util_percent": mean_util,
                        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / (1024 ** 2),
                        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / (1024 ** 2),
                        "required_percent": args.gpu_util_min, "passed": mean_util >= args.gpu_util_min,
                    }, indent=2) + "\n", encoding="utf-8")
                    if mean_util < args.gpu_util_min:
                        raise RuntimeError(f"GPU utilization gate failed: {mean_util:.2f}% < {args.gpu_util_min:.2f}%")
                    logging.info("10-minute GPU utilization gate passed: %.2f%% (%d samples)", mean_util, len(active_gpu_values))
                    args.gate_minutes = float("inf")
            torch.save({"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "training_images": images,
                        "epoch_step": 0, "epoch_complete": True,
                        "cache_manifest": str(args.cache_dir / "cache_manifest.json")},
                       args.run_dir / "last_checkpoint.pth")
            torch.save({"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                        "training_images": images, "epoch_step": 0, "epoch_complete": True,
                        "cache_manifest": str(args.cache_dir / "cache_manifest.json")},
                       args.run_dir / f"epoch_{epoch:02d}.pth")
            epoch_elapsed = time.perf_counter() - epoch_started
            epoch_records.append({"epoch": epoch, "steps": steps - epoch_start_steps,
                                  "training_images": images - epoch_start_images,
                                  "mean_train_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
                                  "train_seconds": epoch_elapsed,
                                  "images_per_second": (images - epoch_start_images) / max(epoch_elapsed, 1e-9)})
            if args.max_steps and steps >= args.max_steps:
                break
    with (args.run_dir / "training_curves.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "steps", "training_images", "mean_train_loss", "train_seconds", "images_per_second"])
        writer.writeheader(); writer.writerows(epoch_records)
    checkpoint_path = args.run_dir / "last_checkpoint.pth"
    manifest = {"model": "models.network.GoRankResNet", "cache_manifest": str(args.cache_dir / "cache_manifest.json"),
                "epochs": epoch_records, "total_steps": steps, "total_training_images": images,
                "total_wall_seconds": time.perf_counter() - started,
                "overall_images_per_second": images / max(time.perf_counter() - started, 1e-9),
                "checkpoint_sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
                "fold9_sgfs_read_or_featurized": 0, "batch_size": args.batch_size,
                "dataloader_workers": args.workers, "pin_memory": True, "persistent_workers": args.workers > 0,
                "minimum_effective_batch_microbatch": min_microbatch,
                "bf16_autocast": True, "resume_from": str(args.resume) if args.resume else None}
    (args.run_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logging.info("training complete epochs_requested=%d steps=%d images=%d", args.epochs, steps, images)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
