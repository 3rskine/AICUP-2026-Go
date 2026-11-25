"""Stabilized cached T2 ResNet training with EMA and Fold-7-only selection."""
from __future__ import annotations

import os
import argparse
import copy
import csv
import gc
import json
import logging
import math
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.network import GoRankResNet
from train_t2_cached import ShardDataset
from shared_t2_eval import evaluate_model


def save_state(path: Path, model, ema, optimizer, epoch, step, epoch_step, cache_dir, images, complete=False):
    torch.save({"epoch": epoch, "step": step, "epoch_step": epoch_step, "epoch_complete": complete,
                "images": images,
                "model_state_dict": model.state_dict(), "ema_model_state_dict": ema.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "cache_manifest": str((cache_dir / "cache_manifest.json").resolve()),
                "configuration": {"optimizer": "AdamW", "weight_decay": 0.05,
                                  "label_smoothing": 0.1, "ema_decay": 0.999,
                                  "d4_augmentation": True}}, path)


def set_lr(optimizer, step: int, total_steps: int, warmup_steps: int, base_lr: float):
    if step <= warmup_steps:
        lr = base_lr * step / max(1, warmup_steps)
    else:
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def d4_batch(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    # Official parser features are 250 pairs of spatial binary stone planes;
    # each D4 symmetry acts only on the two 19x19 spatial dimensions.
    k = int(rng.integers(0, 4))
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    if int(rng.integers(0, 2)):
        x = torch.flip(x, dims=(-1,))
    return x


def gpu_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip().splitlines()[0]
        fields = [p.strip() for p in out.split(",")]
        return fields[0], float(fields[1]), float(fields[2])
    except Exception:
        return "", float("nan"), float("nan")


def optimizer_batch(model, optimizer, x, y, device):
    n = len(y); micro = n
    while micro >= 1:
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0; correct = 0
        try:
            for start in range(0, n, micro):
                xb = x[start:start + micro].to(device=device, dtype=torch.float32, non_blocking=True)
                yb = y[start:start + micro]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.1)
                (loss * (len(yb) / n)).backward()
                loss_sum += float(loss.detach()) * len(yb)
                correct += int((logits.detach().argmax(1) == yb).sum())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            return loss_sum / n, correct / n, micro
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            optimizer.zero_grad(set_to_none=True)
            try:
                del xb, yb, logits, loss
            except UnboundLocalError:
                pass
            torch.cuda.empty_cache(); gc.collect()
            if micro <= 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("OOM; retrying effective batch=%d with microbatch=%d", n, micro)


class ShardLocalSampler(Sampler[int]):
    """Interleave ranks while keeping rows local to a small set of shards."""
    def __init__(self, dataset: ShardDataset, seed: int = 20261105):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0
        self.class_rows: dict[int, list[np.ndarray]] = {}
        for shard_idx, shard in enumerate(dataset.shards):
            start = 0 if shard_idx == 0 else int(dataset.ends[shard_idx - 1])
            labels = np.load(dataset.cache / shard["labels"], mmap_mode="r", allow_pickle=False)
            for label in np.unique(labels):
                local = np.flatnonzero(labels == label)
                self.class_rows.setdefault(int(label), []).append(start + local)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.dataset)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        labels = [int(x) for x in self.class_rows]
        rng.shuffle(labels)
        rows_by_label = {}
        for label in labels:
            shards = self.class_rows[label]
            order = rng.permutation(len(shards))
            parts = [rng.permutation(shards[int(i)]) for i in order]
            rows_by_label[label] = np.concatenate(parts)
        max_rows = max(len(rows) for rows in rows_by_label.values())
        for offset in range(max_rows):
            for label in labels:
                rows = rows_by_label[label]
                if offset < len(rows):
                    yield int(rows[offset])


def prefetch_batches(loader, depth: int = 2):
    """Load upcoming batches on one bounded thread to overlap disk reads and GPU work."""
    items: queue.Queue = queue.Queue(maxsize=depth)
    done = object()

    def produce():
        try:
            for batch in loader:
                items.put(batch)
        except BaseException as exc:
            items.put(exc)
        finally:
            items.put(done)

    threading.Thread(target=produce, name="t2-batch-prefetch", daemon=True).start()
    while True:
        batch = items.get()
        if batch is done:
            break
        if isinstance(batch, BaseException):
            raise batch
        yield batch


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/t2_uint8_shards_v1")
    ap.add_argument("--shared-cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/shared_fold7_v1")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=288)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--gate-minutes", type=float, default=10)
    ap.add_argument("--gpu-util-min", type=float, default=85)
    ap.add_argument("--gpu-memory-min-mib", type=float, default=7000)
    args = ap.parse_args()
    if args.workers < 0 or args.workers > 8:
        raise ValueError("DataLoader workers must be between 0 and the PM cap of 8")
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Refusing to overwrite nonempty run dir {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.run_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for v2 training")
    torch.manual_seed(20261105); np.random.seed(20261105)
    rng = np.random.default_rng(20261105)
    device = torch.device("cuda")
    model = GoRankResNet().to(device)
    ema = copy.deepcopy(model).to(device).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.05)
    ds = ShardDataset(args.cache_dir)
    ds.max_cached_shards = 20
    if ds.total != 702111:
        raise ValueError(f"Expected only folds 0-6 training (702,111 games), received {ds.total}")
    sampler = ShardLocalSampler(ds)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=3 if args.workers > 0 else None, drop_last=True)
    total_steps = len(loader) * args.epochs
    start_epoch = 1; step = 0; resume_skip = 0; images = 0
    prior_run_seconds = 0.0; resume_epoch_seconds = 0.0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if Path(state.get("cache_manifest", "")).resolve() != (args.cache_dir / "cache_manifest.json").resolve():
            raise ValueError("Resume cache identity mismatch")
        model.load_state_dict(state["model_state_dict"])
        ema.load_state_dict(state["ema_model_state_dict"])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        step = int(state["step"]); images = int(state.get("images", 0))
        if state.get("epoch_complete"):
            start_epoch = int(state["epoch"]) + 1
        else:
            start_epoch = int(state["epoch"]); resume_skip = int(state.get("epoch_step", 0))
        try:
            lines = (args.run_dir / "train.log").read_text(encoding="utf-8").splitlines()
            first_time = datetime.strptime(lines[0][:23], "%Y-%m-%d %H:%M:%S,%f")
            target = None
            for line in lines:
                m = re.search(r"step=(\d+).*epoch_loss=([0-9.]+) epoch_acc=([0-9.]+)", line)
                if m and int(m.group(1)) == step:
                    target = (line, float(m.group(2)), float(m.group(3)))
            if target:
                last_time = datetime.strptime(target[0][:23], "%Y-%m-%d %H:%M:%S,%f")
                prior_run_seconds = max(0.0, (last_time - first_time).total_seconds())
                if resume_skip:
                    resume_epoch_seconds = prior_run_seconds
                    resume_prior_seen = resume_skip * args.batch_size
                    resume_prior_loss = target[1] * resume_prior_seen
                    resume_prior_correct = round(target[2] * resume_prior_seen)
                else:
                    resume_prior_seen = resume_prior_loss = resume_prior_correct = 0
            else:
                resume_prior_seen = resume_prior_loss = resume_prior_correct = 0
        except (OSError, ValueError, IndexError):
            resume_prior_seen = resume_prior_loss = resume_prior_correct = 0
        logging.info("resume checkpoint=%s epoch=%d step=%d", args.resume, start_epoch, step)

    gpu_path = args.run_dir / "nvidia_smi_30s.csv"
    gpu_rows = []
    if gpu_path.exists():
        with gpu_path.open("r", encoding="utf-8", newline="") as f:
            gpu_rows = list(csv.DictReader(f))
    started = time.perf_counter(); last_sample = 0.0; gate_done = bool(args.resume and (args.run_dir / "gpu_gate.json").exists())
    epoch_rows = []
    for prior_epoch in range(1, start_epoch):
        prior_path = args.run_dir / f"fold7_eval_epoch_{prior_epoch:02d}.json"
        if prior_path.is_file():
            epoch_rows.append(json.loads(prior_path.read_text(encoding="utf-8")))
    logging.info("v2 config epochs=%d games=%d batch=%d workers=%d AdamW(wd=0.05) warmup=%d cosine label_smoothing=0.1 EMA=%.4f D4=batch_symmetry",
                 args.epochs, ds.total, args.batch_size, args.workers, args.warmup_steps, args.ema_decay)

    for epoch in range(start_epoch, args.epochs + 1):
        sampler.set_epoch(epoch)
        epoch_start = time.perf_counter()
        resume_this_epoch = bool(args.resume and epoch == start_epoch and resume_skip)
        remaining_batches = len(loader) - resume_skip if resume_this_epoch else len(loader)
        processed_batches = 0
        epoch_images = resume_prior_seen if resume_this_epoch else 0
        loss_sum = resume_prior_loss if resume_this_epoch else 0.0
        correct = resume_prior_correct if resume_this_epoch else 0
        seen = resume_prior_seen if resume_this_epoch else 0
        min_microbatch = args.batch_size
        model.train()
        for batch_index, (x, y) in enumerate(prefetch_batches(loader, depth=2)):
            if processed_batches >= remaining_batches:
                break
            elapsed = prior_run_seconds + time.perf_counter() - started
            if elapsed - last_sample >= 30:
                ts, util, mem = gpu_sample()
                gpu_rows.append({"timestamp": ts, "elapsed_seconds": f"{elapsed:.2f}",
                                 "gpu_util_percent": "" if math.isnan(util) else f"{util:.1f}",
                                 "memory_used_mib": "" if math.isnan(mem) else f"{mem:.0f}"})
                with gpu_path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["timestamp", "elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
                    w.writeheader(); w.writerows(gpu_rows)
                last_sample = elapsed
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, dtype=torch.long, non_blocking=True)
            x = d4_batch(x, rng)
            lr = set_lr(optimizer, step + 1, total_steps, args.warmup_steps, args.learning_rate)
            loss_value, batch_accuracy, effective_micro = optimizer_batch(model, optimizer, x, y, device)
            min_microbatch = min(min_microbatch, effective_micro)
            with torch.no_grad():
                for ep, p in zip(ema.parameters(), model.parameters()):
                    ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                for eb, b in zip(ema.buffers(), model.buffers()):
                    eb.copy_(b)
            count = len(y); loss_sum += loss_value * count
            correct += int(batch_accuracy * count); seen += count; epoch_images += count; images += count; step += 1
            processed_batches += 1
            logical_epoch_step = (resume_skip if resume_this_epoch else 0) + processed_batches
            if step % 50 == 0:
                logging.info("epoch=%d step=%d lr=%.7g epoch_loss=%.5f epoch_acc=%.4f microbatch=%d gpu=%s memory_mib=%s",
                             epoch, step, lr, loss_sum / max(1, seen), correct / max(1, seen),
                             effective_micro,
                             gpu_rows[-1]["gpu_util_percent"] if gpu_rows else "", gpu_rows[-1]["memory_used_mib"] if gpu_rows else "")
            if step % 250 == 0:
                save_state(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, epoch, step,
                           logical_epoch_step, args.cache_dir, images, complete=False)
                # Make progress visible and flush small log files.
            if args.max_steps and step >= args.max_steps:
                break
            if not gate_done and elapsed >= args.gate_minutes * 60:
                samples = [r for r in gpu_rows if float(r["elapsed_seconds"]) <= args.gate_minutes * 60 and r["gpu_util_percent"]]
                util_mean = float(np.mean([float(r["gpu_util_percent"]) for r in samples])) if samples else 0.0
                mem_mean = float(np.mean([float(r["memory_used_mib"]) for r in samples])) if samples else 0.0
                gate = {"elapsed_seconds": elapsed, "samples": len(samples), "gpu_util_mean_percent": util_mean,
                        "gpu_memory_mean_mib": mem_mean, "gpu_memory_min_mib": min((float(r["memory_used_mib"]) for r in samples), default=0),
                        "gpu_util_required_percent": args.gpu_util_min, "gpu_memory_required_mib": args.gpu_memory_min_mib,
                        "passed": util_mean >= args.gpu_util_min and mem_mean >= args.gpu_memory_min_mib,
                        "nvidia_smi_interval_seconds": 30}
                (args.run_dir / "gpu_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
                logging.info("10-minute GPU gate %s: util_mean=%.2f memory_mean=%.0f MiB",
                             "passed" if gate["passed"] else "FAILED", util_mean, mem_mean)
                if not gate["passed"]:
                    save_state(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, epoch, step,
                       logical_epoch_step, args.cache_dir, images, complete=False)
                    raise RuntimeError("GPU utilization/VRAM gate failed; resume with a larger batch after adjustment")
                gate_done = True
        if args.max_steps and step >= args.max_steps:
            save_state(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, epoch, step,
                       batch_index + 1, args.cache_dir, images, complete=False)
            logging.info("max_steps reached; smoke run stopped before validation")
            return 0

        ema.eval()
        val_metrics, qids, mean_p, sumlog_p = evaluate_model(ema, args.shared_cache_dir, device, batch_size=64)
        epoch_seconds = time.perf_counter() - epoch_start
        record = {"epoch": epoch, "steps": len(loader), "training_images": epoch_images,
                  "train_loss": loss_sum / max(1, seen), "train_accuracy": correct / max(1, seen),
                  "validation_game_loss": val_metrics["validation_game_loss"],
                  "validation_game_accuracy": val_metrics["validation_game_accuracy"],
                  "epoch_seconds": (resume_epoch_seconds if resume_this_epoch else 0.0) + epoch_seconds,
                  "images_per_second": epoch_images / max((resume_epoch_seconds if resume_this_epoch else 0.0) + epoch_seconds, 1e-9),
                  "ema": True, "label_smoothing": 0.1, "d4_augmentation": True,
                  "minimum_effective_microbatch": min_microbatch}
        metrics_path = args.run_dir / f"fold7_eval_epoch_{epoch:02d}.json"
        np.savez_compressed(args.run_dir / f"fold7_probs_epoch_{epoch:02d}.npz",
                            question_ids=qids, mean_probs=mean_p, sumlog_probs=sumlog_p)
        metrics_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        scorer = Path(__file__).with_name("score_shared_t2.py")
        subprocess.run([sys.executable, str(scorer), "--probs-npz",
                        str(args.run_dir / f"fold7_probs_epoch_{epoch:02d}.npz"),
                        "--epoch", str(epoch), "--metrics-json", str(metrics_path)],
                       cwd=ROOT, check=True)
        record = json.loads(metrics_path.read_text(encoding="utf-8"))
        epoch_rows.append(record)
        # Per-epoch checkpoints carry EMA weights only. Last checkpoint remains resumable.
        torch.save({"epoch": epoch, "step": step, "ema_model_state_dict": ema.state_dict(),
                    "cache_manifest": str((args.cache_dir / "cache_manifest.json").resolve()),
                    "fold7_reward_mean": record["fold7_mean_reward"],
                    "fold7_reward_sumlog": record["fold7_sumlog_reward"]},
                   args.run_dir / f"epoch_{epoch:02d}.pth")
        save_state(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, epoch, step, 0,
                   args.cache_dir, images, complete=True)
        logging.info("epoch=%d train_loss=%.5f val_loss=%.5f val_acc=%.4f reward_mean=%.6f reward_sumlog=%.6f elapsed=%.1fs",
                     epoch, record["train_loss"], record["validation_game_loss"], record["validation_game_accuracy"],
                     record["fold7_mean_reward"], record["fold7_sumlog_reward"], epoch_seconds)
        model.train()
        if epoch == start_epoch:
            resume_skip = 0

    fields = ["epoch", "steps", "training_images", "train_loss", "train_accuracy", "validation_game_loss",
              "validation_game_accuracy", "fold7_mean_reward", "fold7_sumlog_reward", "fold7_mean_exact",
              "fold7_sumlog_exact", "epoch_seconds", "images_per_second", "ema", "label_smoothing",
              "d4_augmentation", "minimum_effective_microbatch"]
    with (args.run_dir / "training_curves.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(epoch_rows)
    if not (args.run_dir / "gpu_gate.json").is_file():
        raise RuntimeError("Training finished without recording the 10-minute GPU gate")
    best = max(epoch_rows, key=lambda r: max(r["fold7_mean_reward"], r["fold7_sumlog_reward"]))
    best_agg = "mean" if best["fold7_mean_reward"] >= best["fold7_sumlog_reward"] else "sumlog"
    ranked = sorted(epoch_rows, key=lambda r: max(r["fold7_mean_reward"], r["fold7_sumlog_reward"]), reverse=True)
    (args.run_dir / "best_fold7_selection.json").write_text(json.dumps({"epoch": best["epoch"],
        "aggregation": best_agg, "reward": best[f"fold7_{best_agg}_reward"],
        "top_two_epochs": [int(r["epoch"]) for r in ranked[:2]],
        "rule": "maximize official Fold-7 reward across epoch and aggregation; no Fold-8 scoring"}, indent=2) + "\n", encoding="utf-8")
    gate = json.loads((args.run_dir / "gpu_gate.json").read_text(encoding="utf-8"))
    (args.run_dir / "training_manifest.json").write_text(json.dumps({
        "epochs": epoch_rows, "total_steps": step, "training_images": images,
        "overall_images_per_second": images / max(time.perf_counter() - started, 1e-9),
        "total_wall_seconds": prior_run_seconds + time.perf_counter() - started, "batch_size": args.batch_size,
        "minimum_effective_microbatch": min(int(r["minimum_effective_microbatch"]) for r in epoch_rows) if epoch_rows else args.batch_size,
        "dataloader_workers": args.workers, "pin_memory": True, "persistent_workers": args.workers > 0,
        "bf16": True, "d4_augmentation": True, "label_smoothing": 0.1,
        "optimizer": "AdamW", "weight_decay": 0.05, "warmup_steps": args.warmup_steps,
        "schedule": "linear warmup then cosine decay", "ema_decay": args.ema_decay,
        "gpu_gate": gate, "gpu_log_interval_seconds": 30, "fold9_read_or_featurized": 0
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"epochs_completed": len(epoch_rows), "total_steps": step, "training_images": images,
                      "best_epoch": best["epoch"], "aggregation": best_agg,
                      "fold7_reward": best[f"fold7_{best_agg}_reward"], "fold9_read_or_featurized": 0}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
