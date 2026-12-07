"""Final full-data refit of RESNET-E4-MEAN (FINAL_CONFIG.md C0/C1, user 2026-11-22).

Copied from #437 v118 finetune_e4_v118.py. Changes:
- random init, same as the original E4 run (legacy train_t2_cached.py: 4 epochs from scratch, epoch_04 taken).
- data = ALL official Folds 0-9 training rows (T-438 cache: train_folds_0_6_8_9 908,781 + tune_fold_7 91,219)
  plus every --ext-cache given (Fox+OGS v117D, NNGS when ready). Nothing is held out (C0).
- uniform seeded per-epoch permutation over the whole union (replaces the T-438 block-shuffle sampler).
- aligned to T1 (user 11-24): epoch cap 300, early stop 30 on training loss, save every 5. Constant lr 1e-3 (the original E4 peak; NOT aligned to T1's 2e-4, E4 trains from scratch), AdamW wd 1e-4,
  bf16, clip 2.0, batch 256, no warmup, no decay, no dropout or crop augmentation. Steps scale with the data.
- user 11-22: --epochs 150, epoch_NNN.pth every 10 epochs, best.pth = lowest TRAINING loss, early stop 30; final = best.pth. There is no offline score for this model (C0): checked on public only.
- checkpoint every 250 steps + --resume (same batch order on resume).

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

LEGACY = Path(r"C:\Users\user\Desktop\NOPE_AICUP\data\legacy\aicup-wt-gpu")
sys.path.insert(0, str(LEGACY))
from models.network import GoRankResNet  # noqa: E402

OFFICIAL_CACHE = Path(r"D:\AICUP_T438\cache\t2_uint8_shards_f89_v1")
OFFICIAL_PARTS = {"train_folds_0_6_8_9": 908781, "tune_fold_7": 91219}  # = all official F0-9 training rows
OFFICIAL_ROWS = sum(OFFICIAL_PARTS.values())
EXT_CACHES = [Path(r"D:\AICUP_T118\cache\ext_fox_v117d_v1")]
SEED = 20261105  # same seed as the legacy trainer
RUN_DIR = Path(r"D:\AICUP_FINAL\runs\RESNET-E4-MEAN-full")
LOG_DIR = Path(r"C:\Users\user\Desktop\AICUP-2026-Go\members\3rskine\results\T-final-refit\e4\logs")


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
    ap.add_argument("--ext-cache", type=Path, action="append", default=None,
                    help="external uint8 shard cache; repeat for several (default: Fox+OGS v117D)")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--epochs", type=int, default=300)  # 對齊 T1（使用者 11-24）
    ap.add_argument("--save-every", type=int, default=5, help="save epoch_NNN.pth every N epochs (user 11-22: 5)")
    ap.add_argument("--early-stop", type=int, default=30, help="stop after N epochs without a new training-loss low; 0 = off")
    ap.add_argument("--include-fold7", action="store_true",
                    help="T2 policy (user 11-22): default OFF = Fold 7 held out for ensemble refit; T1 unaffected")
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
    global OFFICIAL_PARTS, OFFICIAL_ROWS
    if not args.include_fold7:
        # T2 policy: drop the Fold 7 partition from training; Fold 7 stays for ensemble weight refit
        OFFICIAL_PARTS = {"train_folds_0_6_8_9": OFFICIAL_PARTS["train_folds_0_6_8_9"]}
        OFFICIAL_ROWS = sum(OFFICIAL_PARTS.values())
    if args.ext_cache is None:
        args.ext_cache = list(EXT_CACHES)
    if args.run_dir.exists() and any(args.run_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"refusing to overwrite nonempty run dir {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    off_manifest_path = args.official_cache / "cache_manifest.json"
    off_manifest = json.loads(off_manifest_path.read_text(encoding="utf-8"))
    if off_manifest.get("adr") != "ADR-021":
        raise ValueError("official cache is not the ADR-021 full-data cache")
    for part, n in OFFICIAL_PARTS.items():
        if int(off_manifest["counts"][part]) != n:
            raise ValueError(f"official partition {part} row count {off_manifest['counts'][part]} != {n}")
    ext = []  # (cache dir, partition, rows, manifest path)
    for c in args.ext_cache:
        mp = c / "cache_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        if "test_hash_guard" not in m:
            raise ValueError(f"{c}: external cache must drop official TEST hashes (test_hash_guard missing)")
        ext.append((c, m["partition"], int(m["counts"][m["partition"]]), mp))
    ext_rows = sum(e[2] for e in ext)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.log_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    ds = UnionShardDataset([(args.official_cache, p) for p in OFFICIAL_PARTS] + [(c, p) for c, p, _, _ in ext])
    logging.info("dataset rows official=%d external=%d total=%d external_share=%.4f ext=%s",
                 OFFICIAL_ROWS, ext_rows, ds.total, ext_rows / ds.total, [(str(c), p, n) for c, p, n, _ in ext])
    if ds.total != OFFICIAL_ROWS + ext_rows:
        raise ValueError("union dataset size mismatch")

    model = GoRankResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    identity = {"official_manifest": str(off_manifest_path), "official_manifest_sha256": sha256(off_manifest_path),
                "official_parts": OFFICIAL_PARTS,
                "external_manifests": {str(mp): sha256(mp) for _, _, _, mp in ext},
                "init": "random (seed %d)" % SEED, "epochs": args.epochs, "lr": args.lr}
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
        logging.info("random init (seed %d), same as the original E4 run", SEED)

    sampler = EpochPermSampler(ds.total, SEED)
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=args.workers > 0,
                        prefetch_factor=4 if args.workers > 0 else None, drop_last=True)

    es = {"best": float("inf"), "since": 0, "best_epoch": None}
    if args.resume:
        es.update(state.get("early_stop", {}))

    def ckpt_payload(epoch, epoch_step, epoch_complete):
        return {"epoch": epoch, "step": steps, "training_images": images, "epoch_step": epoch_step,
                "epoch_complete": epoch_complete, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "identity": identity, "early_stop": dict(es)}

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
            ep_mean = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            weights = {"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                       "training_images": images, "epoch_step": 0, "epoch_complete": True, "identity": identity}
            if ep_mean < es["best"]:  # best by TRAINING loss (full refit has no held-out set; user 11-22)
                es["best"], es["since"], es["best_epoch"] = ep_mean, 0, epoch
                torch.save(weights, args.run_dir / "best.pth")
            else:
                es["since"] += 1
            torch.save(ckpt_payload(epoch, 0, True), RUN_DIR_CKPT(args))
            if args.save_every and epoch % args.save_every == 0:
                torch.save(weights, args.run_dir / f"epoch_{epoch:03d}.pth")
            elapsed = time.perf_counter() - epoch_started
            epoch_records.append({"epoch": epoch, "steps": steps - epoch_start_steps,
                                  "training_images": images - epoch_start_images,
                                  "mean_train_loss": float(np.mean(epoch_losses)) if epoch_losses else None,
                                  "train_seconds": elapsed,
                                  "images_per_second": (images - epoch_start_images) / max(elapsed, 1e-9)})
            logging.info("epoch %d complete: %s best=%.5f@%s since_best=%d", epoch, json.dumps(epoch_records[-1]),
                         es["best"], es["best_epoch"], es["since"])
            if args.max_steps and steps >= args.max_steps:
                break
            if args.early_stop and es["since"] >= args.early_stop:
                logging.info("early stop: no new training-loss low for %d epochs (best epoch %s)", es["since"], es["best_epoch"])
                break

    final = args.run_dir / "best.pth"  # final model = lowest training loss (user 11-22)
    manifest = {
        "ticket": "T-final-refit (FINAL_CONFIG C0/C1)", "member": "RESNET-E4-MEAN", "model": "models.network.GoRankResNet",
        "initialisation": identity["init"],
        "official_cache_manifest_sha256": identity["official_manifest_sha256"],
        "external_cache_manifests": identity["external_manifests"],
        "rows": {"official_folds_0_9": OFFICIAL_ROWS, "official_parts": OFFICIAL_PARTS, "external": ext_rows,
                 "union": ds.total, "external_share": ext_rows / ds.total},
        "schedule": {"epochs": args.epochs, "lr": args.lr, "scheduler": None, "weight_decay": args.weight_decay,
                     "batch_size": args.batch_size, "drop_last": True, "bf16_autocast": True, "grad_clip": 2.0,
                     "sampler": "seeded per-epoch permutation"},
        "epochs": epoch_records, "total_steps": steps, "total_training_images": images,
        "minimum_microbatch": min_micro, "mean_loss_last_250": float(np.mean(losses[-250:])) if losses else None,
        "checkpoint_final": str(final),
        "checkpoint_final_sha256": sha256(final) if final.exists() else None,
        "folds_in_training": ("official 0-9 (ADR-021 / FINAL_CONFIG C0), nothing held out" if args.include_fold7
                              else "official 0-6,8,9; Fold 7 held out for T2 ensemble refit (user 11-22)"),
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
