"""Fold-7 shared-question inference and official-reward evaluation helpers."""
from __future__ import annotations

import os
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.network import GoRankResNet

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
ADJACENT = math.exp(-1)


def load_fold7_cache(cache: Path):
    manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
    metadata, arrays = [], []
    for shard in manifest["shards"]:
        base = cache / "features"
        metadata.extend(json.loads(line) for line in (base / shard["meta"]).read_text(encoding="utf-8").splitlines())
        arrays.append(np.load(base / shard["features"], mmap_mode="r", allow_pickle=False))
    return manifest, metadata, arrays


def aggregate_probs(game_probs: np.ndarray, group: list[int]):
    p = game_probs[group]
    mean = p.mean(axis=0)
    logs = np.log(np.clip(p, 1e-12, 1.0)).sum(axis=0)
    logs -= logs.max()
    sumlog = np.exp(logs)
    sumlog /= sumlog.sum()
    return mean, sumlog


def expected_reward_decode(p: np.ndarray) -> int:
    reward = np.zeros((10, 10), dtype=np.float64)
    for truth in range(10):
        for pred in range(10):
            d = abs(truth - pred)
            reward[truth, pred] = 1.0 if d == 0 else ADJACENT if d == 1 else 0.0
    return int(np.argmax(p @ reward))


def evaluate_model(model, cache: Path, device=None, batch_size: int = 64):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest, metadata, arrays = load_fold7_cache(cache)
    model.eval()
    game_probs = np.empty((len(metadata), 10), dtype=np.float32)
    cursor = 0
    with torch.inference_mode():
        for x_mem in arrays:
            for start in range(0, len(x_mem), batch_size):
                end = min(start + batch_size, len(x_mem))
                x = torch.from_numpy(np.array(x_mem[start:end], copy=True)).to(device=device, dtype=torch.float32)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(x)
                game_probs[cursor + start:cursor + end] = torch.softmax(logits.float(), dim=1).cpu().numpy()
            cursor += len(x_mem)
    groups = defaultdict(list)
    for i, row in enumerate(metadata):
        groups[row["question_id"]].append(i)
    qids = list(groups)
    mean_probs, sumlog_probs, sizes = [], [], []
    for qid in qids:
        inds = sorted(groups[qid], key=lambda i: int(metadata[i]["game_index"]))
        labels = {int(metadata[i]["label"]) for i in inds}
        if len(labels) != 1:
            raise ValueError(f"Rank label varies within Fold-7 question {qid}")
        mean, sumlog = aggregate_probs(game_probs, inds)
        mean_probs.append(mean); sumlog_probs.append(sumlog)
        sizes.append(len(inds))
    mean_probs = np.asarray(mean_probs, dtype=np.float64)
    sumlog_probs = np.asarray(sumlog_probs, dtype=np.float64)
    labels_all = np.asarray([int(r["label"]) for r in metadata], dtype=np.int64)
    ptrue = np.clip(game_probs[np.arange(len(labels_all)), labels_all], 1e-12, 1.0)
    metrics = {"questions": len(qids), "players": len(qids) // 4, "games": len(metadata),
               "validation_game_loss": float(-np.log(ptrue).mean()),
               "validation_game_accuracy": float((game_probs.argmax(axis=1) == labels_all).mean()),
               "query_size_counts": {str(n): int(sizes.count(n)) for n in (5, 10, 15, 20)},
               "fold9_read_or_featurized": 0}
    return metrics, np.asarray(qids), mean_probs, sumlog_probs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/shared_fold7_v1")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--ema", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GoRankResNet().to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    weights = state.get("ema_model_state_dict") if args.ema else None
    weights = weights or state.get("model_state_dict")
    model.load_state_dict(weights)
    metrics, qids, mean_probs, sumlog_probs = evaluate_model(model, args.cache_dir, device, args.batch_size)
    metrics.update({"epoch": args.epoch, "checkpoint": str(args.checkpoint), "ema": bool(args.ema)})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / f"fold7_eval_epoch_{args.epoch:02d}.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(args.output_dir / f"fold7_probs_epoch_{args.epoch:02d}.npz",
                        question_ids=qids, mean_probs=mean_probs, sumlog_probs=sumlog_probs)
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
