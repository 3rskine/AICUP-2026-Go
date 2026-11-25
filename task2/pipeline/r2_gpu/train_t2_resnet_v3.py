"""Conservative T2 ResNet v3: v1 recipe with EMA, clipped gradients and Fold-7 half-epoch selection."""
from __future__ import annotations

import os
import argparse
import copy
import csv
import json
import logging
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models.network import GoRankResNet
from shared_t2_eval import evaluate_model
from train_t2_cached import ShardDataset
from train_t2_resnet_v2 import ShardLocalSampler, prefetch_batches, set_lr


def gpu_sample():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
             "--format=csv,noheader,nounits"], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip().splitlines()[0]
        ts, util, mem = [part.strip() for part in out.split(",")]
        return ts, float(util), float(mem)
    except Exception:
        return "", float("nan"), float("nan")


class GpuMonitor:
    def __init__(self, path: Path, interval: float = 30.0):
        self.path = path
        self.interval = interval
        self.started = time.monotonic()
        self.rows: list[dict[str, str]] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="nvidia-smi-30s", daemon=True)

    def _run(self):
        while not self.stop_event.is_set():
            ts, util, mem = gpu_sample()
            if ts:
                self.rows.append({"timestamp": ts,
                                  "elapsed_seconds": f"{time.monotonic()-self.started:.1f}",
                                  "gpu_util_percent": "" if math.isnan(util) else f"{util:.1f}",
                                  "memory_used_mib": "" if math.isnan(mem) else f"{mem:.0f}"})
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["timestamp", "elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
                    w.writeheader(); w.writerows(self.rows)
            self.stop_event.wait(self.interval)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=8)


def optimizer_batch(model, optimizer, x, y, device):
    n = len(y)
    micro = n
    while micro >= 1:
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        correct = 0
        try:
            for start in range(0, n, micro):
                xb = x[start:start + micro].to(device=device, dtype=torch.float32, non_blocking=True)
                yb = y[start:start + micro]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.float(), yb)
                (loss * (len(yb) / n)).backward()
                loss_sum += float(loss.detach()) * len(yb)
                correct += int((logits.detach().argmax(dim=1) == yb).sum())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()
            return loss_sum / n, correct / n, micro, grad_norm
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            optimizer.zero_grad(set_to_none=True)
            try:
                del xb, yb, logits, loss
            except UnboundLocalError:
                pass
            torch.cuda.empty_cache()
            if micro <= 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("CUDA OOM; retrying batch=%d with microbatch=%d", n, micro)
    raise RuntimeError("Could not fit one sample on the GPU")


def gpu_prefetch_batches(cpu_batches, depth: int = 4):
    """Stage future, real training batches on a CUDA copy stream to overlap I/O and transfer."""
    stream = torch.cuda.Stream()
    pending = []
    exhausted = False

    def enqueue_one():
        nonlocal exhausted
        if exhausted:
            return
        try:
            x_cpu, y_cpu = next(cpu_batches)
        except StopIteration:
            exhausted = True
            return
        with torch.cuda.stream(stream):
            x_gpu = x_cpu.to(device="cuda", dtype=torch.float32, non_blocking=True)
            y_gpu = y_cpu.to(device="cuda", dtype=torch.long, non_blocking=True)
        pending.append((x_gpu, y_gpu))

    for _ in range(depth):
        enqueue_one()
    current = torch.cuda.current_stream()
    while pending:
        current.wait_stream(stream)
        x, y = pending.pop(0)
        x.record_stream(current); y.record_stream(current)
        yield x, y
        enqueue_one()


def save_last(path: Path, model, ema, optimizer, cache_dir: Path, *, epoch: int,
              batch_in_epoch: int, step: int, images: int, complete: bool):
    tmp = path.with_name(path.stem + ".tmp.pth")
    try:
        # Preserve the inference EMA in FP16. This keeps the required last
        # checkpoint compact enough for the constrained C: volume; training
        # itself continues in FP32 parameters with BF16 autocast.
        ema_state = {key: value.detach().to(dtype=torch.float16).cpu()
                     if value.is_floating_point() else value.detach().cpu()
                     for key, value in ema.state_dict().items()}
        torch.save({"epoch": epoch, "batch_in_epoch": batch_in_epoch, "step": step,
                    "images": images, "epoch_complete": complete,
                    "ema_model_state_dict": ema_state,
                    "cache_manifest": str((cache_dir / "cache_manifest.json").resolve()),
                    "configuration": {"optimizer": "AdamW", "peak_lr": 3e-4,
                                      "weight_decay": 0.01, "label_smoothing": 0,
                                      "ema_decay": 0.999, "d4_training_augmentation": False,
                                      "gradient_clip": 1.0,
                                      "checkpoint_weights": "EMA FP16 inference-only"}}, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def score_checkpoint(ema, shared_cache: Path, device, run_dir: Path, eval_index: int,
                     epoch_position: float, train_loss: float, train_acc: float,
                     grad_norm: float, images: int, interval_seconds: float):
    ema.eval()
    val_metrics, qids, mean_p, sumlog_p = evaluate_model(ema, shared_cache, device, batch_size=64)
    npz = run_dir / f"fold7_probs_h{eval_index:02d}.npz"
    metrics_path = run_dir / f"fold7_eval_h{eval_index:02d}.json"
    np.savez_compressed(npz, question_ids=qids, mean_probs=mean_p, sumlog_probs=sumlog_p)
    record = {**val_metrics, "eval_index": eval_index, "epoch_position": epoch_position,
              "train_loss": train_loss, "train_accuracy": train_acc,
              "mean_grad_norm_preclip": grad_norm, "training_images": images,
              "interval_training_seconds": interval_seconds,
              "ema": True, "optimizer": "AdamW", "peak_lr": 3e-4,
              "weight_decay": 0.01, "label_smoothing": 0,
              "d4_training_augmentation": False, "gradient_clip_norm": 1.0,
              "fold8_truth_read": False, "fold9_read_or_featurized": 0}
    metrics_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    scorer = Path(__file__).with_name("score_shared_t2.py")
    subprocess.run([sys.executable, str(scorer), "--probs-npz", str(npz), "--epoch", str(eval_index),
                    "--metrics-json", str(metrics_path)], cwd=ROOT, check=True)
    return json.loads(metrics_path.read_text(encoding="utf-8")), npz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/t2_uint8_shards_v1")
    ap.add_argument("--shared-cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/shared_fold7_v1")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--learning-rate", type=float, default=3e-4)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--gate-minutes", type=float, default=10)
    ap.add_argument("--gpu-util-min", type=float, default=85)
    ap.add_argument("--gpu-memory-min-mib", type=float, default=7000)
    args = ap.parse_args()
    if args.workers < 0 or args.workers > 8:
        raise ValueError("DataLoader workers must be between 0 and the PM cap of 8")
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty run dir {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.run_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for v3 training")
    torch.manual_seed(20261106); np.random.seed(20261106)
    device = torch.device("cuda")
    model = GoRankResNet().to(device)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    ds = ShardDataset(args.cache_dir)
    ds.max_cached_shards = 20
    if ds.total != 702111:
        raise ValueError(f"Expected only folds 0-6 training (702,111 games), received {ds.total}")
    sampler = ShardLocalSampler(ds, seed=20261106)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=3 if args.workers > 0 else None, drop_last=True)
    steps_per_epoch = len(loader)
    half_steps = steps_per_epoch // 2
    total_steps = steps_per_epoch * args.epochs
    logging.info("v3 config epochs=%d games=%d steps_per_epoch=%d batch=%d workers=%d cuda_prefetch_batches=6 AdamW(wd=0.01) peak_lr=%g warmup=%d cosine label_smoothing=0 EMA=%.4f D4_train=false gradient_clip=1.0",
                 args.epochs, ds.total, steps_per_epoch, args.batch_size, args.workers,
                 args.learning_rate, args.warmup_steps, args.ema_decay)

    gpu_monitor = GpuMonitor(args.run_dir / "nvidia_smi_30s.csv", interval=30)
    gpu_monitor.start()
    start_time = time.monotonic()
    gate_done = False
    step = 0
    images = 0
    records: list[dict] = []
    ranked_snapshots: list[tuple[float, int, Path]] = []
    global_best = -float("inf")
    consecutive_drops = 0
    eval_index = 0
    interval_start = time.monotonic()
    interval_loss = 0.0; interval_correct = 0; interval_seen = 0; interval_grad = 0.0
    epoch_rows = []
    logging.info("Fold-7 evaluation cadence: every %d batches (%d half-epoch points); no Fold-8 evaluation",
                 half_steps, args.epochs * 2)
    try:
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch)
            model.train()
            epoch_loss = 0.0; epoch_correct = 0; epoch_seen = 0
            cpu_batches = iter(prefetch_batches(loader, depth=2))
            for batch_index, (x, y) in enumerate(gpu_prefetch_batches(cpu_batches, depth=6), start=1):
                step += 1
                lr = set_lr(optimizer, step, total_steps, args.warmup_steps, args.learning_rate)
                loss, acc, micro, grad_norm = optimizer_batch(model, optimizer, x, y, device)
                with torch.no_grad():
                    for ep, p in zip(ema.parameters(), model.parameters()):
                        ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                    for eb, b in zip(ema.buffers(), model.buffers()):
                        eb.copy_(b)
                n = len(y); images += n
                interval_loss += loss * n; interval_correct += round(acc * n); interval_seen += n
                interval_grad += grad_norm * n
                epoch_loss += loss * n; epoch_correct += round(acc * n); epoch_seen += n
                if step % 50 == 0:
                    logging.info("epoch=%d step=%d lr=%.7g train_loss=%.5f train_acc=%.4f grad_norm_preclip=%.4f microbatch=%d gpu=%s memory_mib=%s",
                                 epoch, step, lr, interval_loss / max(1, interval_seen),
                                 interval_correct / max(1, interval_seen),
                                 interval_grad / max(1, interval_seen), micro,
                                 gpu_monitor.rows[-1]["gpu_util_percent"] if gpu_monitor.rows else "",
                                 gpu_monitor.rows[-1]["memory_used_mib"] if gpu_monitor.rows else "")
                if step % 250 == 0:
                    save_last(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, args.cache_dir,
                              epoch=epoch, batch_in_epoch=batch_index, step=step, images=images, complete=False)
                if not gate_done and time.monotonic() - start_time >= args.gate_minutes * 60:
                    # The monitor's t=0 sample is taken before model allocation and
                    # is not a training sample; score only after the first interval.
                    samples = [r for r in gpu_monitor.rows if r["gpu_util_percent"] and
                               30.0 <= float(r["elapsed_seconds"]) <= args.gate_minutes * 60]
                    util_mean = float(np.mean([float(r["gpu_util_percent"]) for r in samples])) if samples else 0.0
                    mem_mean = float(np.mean([float(r["memory_used_mib"]) for r in samples])) if samples else 0.0
                    gate = {"elapsed_seconds": time.monotonic() - start_time, "samples": len(samples),
                            "gpu_util_mean_percent": util_mean, "gpu_memory_mean_mib": mem_mean,
                            "gpu_memory_min_mib": min((float(r["memory_used_mib"]) for r in samples), default=0),
                            "gpu_util_required_percent": args.gpu_util_min,
                            "gpu_memory_required_mib": args.gpu_memory_min_mib,
                            "nvidia_smi_interval_seconds": 30,
                            "passed": util_mean >= args.gpu_util_min and mem_mean >= args.gpu_memory_min_mib}
                    (args.run_dir / "gpu_gate.json").write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
                    logging.info("10-minute GPU gate %s: util_mean=%.2f%% memory_mean=%.0f MiB",
                                 "passed" if gate["passed"] else "FAILED", util_mean, mem_mean)
                    if not gate["passed"]:
                        raise RuntimeError("GPU utilization/VRAM gate failed; adjust data loading/batch before continuing")
                    gate_done = True
                if args.max_steps and step >= args.max_steps:
                    save_last(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, args.cache_dir,
                              epoch=epoch, batch_in_epoch=batch_index, step=step, images=images, complete=False)
                    logging.info("smoke stop at %d steps (%d/%d batches per epoch), before fold-7 evaluation",
                                 step, batch_index, steps_per_epoch)
                    return 0

                if batch_index in (half_steps, steps_per_epoch):
                    eval_index += 1
                    interval_seconds = time.monotonic() - interval_start
                    record, probs_path = score_checkpoint(
                        ema, args.shared_cache_dir, device, args.run_dir, eval_index,
                        epoch - 0.5 if batch_index == half_steps else float(epoch),
                        interval_loss / max(1, interval_seen), interval_correct / max(1, interval_seen),
                        interval_grad / max(1, interval_seen), images, interval_seconds)
                    score = max(record["fold7_mean_reward"], record["fold7_sumlog_reward"])
                    prior_best = global_best
                    if score < prior_best - 0.03:
                        consecutive_drops += 1
                    else:
                        consecutive_drops = 0
                    global_best = max(global_best, score)
                    record.update({"best_v3_reward_before_eval": prior_best,
                                   "best_v3_reward_after_eval": global_best,
                                   "drop_more_than_0_03": bool(score < prior_best - 0.03),
                                   "consecutive_drops": consecutive_drops})
                    (args.run_dir / f"fold7_eval_h{eval_index:02d}.json").write_text(
                        json.dumps(record, indent=2) + "\n", encoding="utf-8")
                    snapshot = args.run_dir / f"snapshot_h{eval_index:02d}.pth"
                    snapshot_ema = {key: value.detach().to(dtype=torch.float16).cpu()
                                    if value.is_floating_point() else value.detach().cpu()
                                    for key, value in ema.state_dict().items()}
                    torch.save({"eval_index": eval_index, "epoch_position": record["epoch_position"],
                                "step": step, "ema_model_state_dict": snapshot_ema,
                                "fold7_reward_mean": record["fold7_mean_reward"],
                                "fold7_reward_sumlog": record["fold7_sumlog_reward"],
                                "cache_manifest": str((args.cache_dir / "cache_manifest.json").resolve()),
                                "checkpoint_weights": "EMA FP16 inference-only"}, snapshot)
                    ranked_snapshots.append((score, eval_index, snapshot))
                    ranked_snapshots.sort(key=lambda x: (x[0], -x[1]), reverse=True)
                    if len(ranked_snapshots) > 2:
                        old = ranked_snapshots.pop()[2]
                        if old.exists(): old.unlink()
                    records.append(record)
                    epoch_rows.append({"eval_index": eval_index, "epoch_position": record["epoch_position"],
                                       "train_loss": record["train_loss"], "train_accuracy": record["train_accuracy"],
                                       "validation_game_loss": record["validation_game_loss"],
                                       "validation_game_accuracy": record["validation_game_accuracy"],
                                       "fold7_mean_reward": record["fold7_mean_reward"],
                                       "fold7_sumlog_reward": record["fold7_sumlog_reward"],
                                       "fold7_mean_exact": record["fold7_mean_exact"],
                                       "fold7_sumlog_exact": record["fold7_sumlog_exact"],
                                       "checkpoint": snapshot.name})
                    (args.run_dir / "half_epoch_table.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
                    logging.info("HALF_EVAL position=%.1f reward_mean=%.6f reward_sumlog=%.6f val_loss=%.5f val_acc=%.4f best=%.6f consecutive_drops=%d",
                                 record["epoch_position"], record["fold7_mean_reward"], record["fold7_sumlog_reward"],
                                 record["validation_game_loss"], record["validation_game_accuracy"],
                                 global_best, consecutive_drops)
                    interval_start = time.monotonic()
                    interval_loss = 0.0; interval_correct = 0; interval_seen = 0; interval_grad = 0.0
                    if consecutive_drops >= 2:
                        logging.info("early stopping after two consecutive Fold-7 drops > 0.03")
                        save_last(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, args.cache_dir,
                                  epoch=epoch, batch_in_epoch=batch_index, step=step, images=images, complete=True)
                        break
                    model.train()
            else:
                save_last(args.run_dir / "last_checkpoint.pth", model, ema, optimizer, args.cache_dir,
                          epoch=epoch, batch_in_epoch=0, step=step, images=images, complete=True)
                continue
            break
    finally:
        gpu_monitor.stop()

    if not gate_done:
        # A short smoke run intentionally exits before the full-run gate.
        logging.info("GPU gate not evaluated because this was a short smoke run")
        return 0
    fields = ["eval_index", "epoch_position", "train_loss", "train_accuracy", "validation_game_loss",
              "validation_game_accuracy", "fold7_mean_reward", "fold7_sumlog_reward", "fold7_mean_exact",
              "fold7_sumlog_exact", "checkpoint"]
    with (args.run_dir / "training_curves_half_epoch.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(epoch_rows)
    ranked_snapshots.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    best = records[max(range(len(records)), key=lambda i: max(records[i]["fold7_mean_reward"], records[i]["fold7_sumlog_reward"]))]
    (args.run_dir / "best_fold7_selection.json").write_text(json.dumps({
        "eval_index": best["eval_index"], "epoch_position": best["epoch_position"],
        "aggregation": "mean" if best["fold7_mean_reward"] >= best["fold7_sumlog_reward"] else "sumlog",
        "reward": max(best["fold7_mean_reward"], best["fold7_sumlog_reward"]),
        "top_three_eval_indices": [i for _, i, _ in ranked_snapshots],
        "early_stop_consecutive_drops": consecutive_drops,
        "fold8_truth_read": False, "fold9_read_or_featurized": 0}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"evaluations": len(records), "best_fold7": best["epoch_position"],
                      "best_reward": max(best["fold7_mean_reward"], best["fold7_sumlog_reward"]),
                      "top_three_eval_indices": [i for _, i, _ in ranked_snapshots],
                      "fold9_read_or_featurized": 0}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
