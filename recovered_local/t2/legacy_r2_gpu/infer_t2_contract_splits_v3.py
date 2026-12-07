"""Fold-8/test inference (and optional D4 TTA) for a frozen v3 checkpoint; no truth is loaded."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.network import GoRankResNet
from shared_t2_eval import aggregate_probs


def predict_partition(model, cache: Path, name: str, device, batch_size: int, tta_d4: bool):
    manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
    part = cache / name
    metadata, game_probs = [], []
    model.eval()
    transforms = [(k, flip) for k in range(4) for flip in (False, True)] if tta_d4 else [(0, False)]
    with torch.inference_mode():
        for shard in manifest["shards"][name]["shards"]:
            x_mem = np.load(part / shard["features"], mmap_mode="r", allow_pickle=False)
            meta_path = part / shard["features"].replace("_x.npy", "_meta.jsonl")
            rows = [json.loads(line) for line in meta_path.read_text(encoding="utf-8").splitlines()]
            for start in range(0, len(x_mem), batch_size):
                xb = torch.from_numpy(np.array(x_mem[start:start + batch_size], copy=True)).to(
                    device=device, dtype=torch.float32, non_blocking=True)
                probs = []
                for k, flip in transforms:
                    x_view = torch.rot90(xb, k, dims=(-2, -1)) if k else xb
                    if flip:
                        x_view = torch.flip(x_view, dims=(-1,))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(x_view)
                    probs.append(torch.softmax(logits.float(), dim=1))
                game_probs.extend(torch.stack(probs, dim=0).mean(dim=0).cpu().numpy().astype(np.float32))
            metadata.extend(rows)
    groups = defaultdict(list)
    for i, row in enumerate(metadata):
        groups[row["question_id"]].append(i)
    qids = list(groups)
    mean_probs, sumlog_probs = [], []
    game_probs_np = np.asarray(game_probs, dtype=np.float32)
    for qid in qids:
        inds = sorted(groups[qid], key=lambda i: int(metadata[i]["game_index"]))
        pm, ps = aggregate_probs(game_probs_np, inds)
        mean_probs.append(pm); sumlog_probs.append(ps)
    return metadata, qids, np.asarray(mean_probs, dtype=np.float32), np.asarray(sumlog_probs, dtype=np.float32)


def predict_fold7(model, cache: Path, device, batch_size: int, tta_d4: bool):
    manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
    metadata, arrays = [], []
    base = cache / "features"
    for shard in manifest["shards"]:
        metadata.extend(json.loads(line) for line in (base / shard["meta"]).read_text(encoding="utf-8").splitlines())
        arrays.append(np.load(base / shard["features"], mmap_mode="r", allow_pickle=False))
    transforms = [(k, flip) for k in range(4) for flip in (False, True)] if tta_d4 else [(0, False)]
    game_probs = np.empty((len(metadata), 10), dtype=np.float32)
    cursor = 0
    model.eval()
    with torch.inference_mode():
        for x_mem in arrays:
            for start in range(0, len(x_mem), batch_size):
                xb = torch.from_numpy(np.array(x_mem[start:start + batch_size], copy=True)).to(
                    device=device, dtype=torch.float32, non_blocking=True)
                probs = []
                for k, flip in transforms:
                    x_view = torch.rot90(xb, k, dims=(-2, -1)) if k else xb
                    if flip:
                        x_view = torch.flip(x_view, dims=(-1,))
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(x_view)
                    probs.append(torch.softmax(logits.float(), dim=1))
                game_probs[cursor + start:cursor + start + len(xb)] = torch.stack(probs, dim=0).mean(dim=0).cpu().numpy()
            cursor += len(x_mem)
    groups = defaultdict(list)
    for i, row in enumerate(metadata):
        groups[row["question_id"]].append(i)
    qids, mean_probs, sumlog_probs = [], [], []
    for qid, inds in groups.items():
        inds = sorted(inds, key=lambda i: int(metadata[i]["game_index"]))
        pm, ps = aggregate_probs(game_probs, inds)
        qids.append(qid); mean_probs.append(pm); sumlog_probs.append(ps)
    y = np.asarray([int(row["label"]) for row in metadata], dtype=np.int64)
    ptrue = np.clip(game_probs[np.arange(len(y)), y], 1e-12, 1)
    metrics = {"questions": len(qids), "games": len(metadata),
               "validation_game_loss": float(-np.log(ptrue).mean()),
               "validation_game_accuracy": float((game_probs.argmax(axis=1) == y).mean()),
               "fold9_read_or_featurized": 0}
    return metrics, qids, np.asarray(mean_probs, np.float32), np.asarray(sumlog_probs, np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/t2_uint8_shards_v1")
    ap.add_argument("--shared-cache-dir", type=Path, default=ROOT / "runs/r2_gpu/cache/shared_fold7_v1")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--tta-d4", action="store_true")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GoRankResNet().to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    weights = state.get("ema_model_state_dict") or state.get("model_state_dict")
    model.load_state_dict(weights)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fold7_metrics, fold7_ids, fold7_mean, fold7_sumlog = predict_fold7(
        model, args.shared_cache_dir, device, args.batch_size, args.tta_d4)
    np.savez_compressed(args.out_dir / "fold7_probs_raw.npz", question_ids=np.asarray(fold7_ids),
                        mean_probs=fold7_mean, sumlog_probs=fold7_sumlog)
    fold8_meta, fold8_ids, fold8_mean, fold8_sumlog = predict_partition(
        model, args.cache_dir, "fold8_questions", device, args.batch_size, args.tta_d4)
    if len(fold8_ids) != 400:
        raise ValueError(f"Expected 400 Fold-8 questions, got {len(fold8_ids)}")
    np.savez_compressed(args.out_dir / "fold8_probs_raw.npz", question_ids=np.asarray(fold8_ids),
                        official_probabilities=fold8_mean, sumlog_probabilities=fold8_sumlog)
    test_meta, test_ids, test_mean, test_sumlog = predict_partition(
        model, args.cache_dir, "official_test", device, args.batch_size, args.tta_d4)
    if len(test_ids) != 800:
        raise ValueError(f"Expected 800 official test questions, got {len(test_ids)}")
    seen, splits = set(), []
    for row in test_meta:
        if row["question_id"] not in seen:
            seen.add(row["question_id"]); splits.append(row["split"])
    if splits[:400] != ["public"] * 400 or splits[400:] != ["private"] * 400:
        raise ValueError("Official test order must be public then private")
    np.savez_compressed(args.out_dir / "test_probs_raw.npz", question_ids=np.asarray(test_ids),
                        mean_probabilities=test_mean, sumlog_probabilities=test_sumlog)
    manifest = {"checkpoint": str(args.checkpoint), "tta_d4": args.tta_d4,
                "fold7": {**fold7_metrics, "fold8_truth_read": False},
                "fold8_questions": len(fold8_ids), "official_test_questions": len(test_ids),
                "test_order": "public then private, source file order", "fold8_truth_read": False,
                "fold9_read_or_featurized": 0}
    (args.out_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
