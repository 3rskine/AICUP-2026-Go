"""T-final-refit RESNET-E4-MEAN (full data F0-9 + external): Fold-7 and official-test inference, then the contract.
Copied unchanged from #437 v118 infer_contract_v118.py except the recorded parent/provenance field.
NOTE: the full model was trained on Fold 7, so fold7_probs are IN-SAMPLE and must not be scored or used to pick anything.

Fold 7 and the official test only. Fold 8 and Fold 9 are never read:
- the legacy infer_t2_contract_splits_v3.main() also runs Fold-8 inference, so main() is NOT called; its
  predict_fold7 and predict_partition functions are imported and used unmodified.
- no TTA (the parent contract's TTA flag is not recorded in the repo; the RESNET-E4 name carries no "-TTA",
  and the legacy inference default is no TTA; see README/ETA).

Contract files written to --out-dir: fold7_probs.npy (1148,10), fold7_ids.csv, test_probs.npy (800,10),
test_ids.csv, contract.json. Row order of Fold 7 is checked against the parent contract's fold7_ids.csv.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

LEGACY = Path(r"<WORKSPACE>\NOPE_AICUP\data\legacy\aicup-wt-gpu")
sys.path.insert(0, str(LEGACY / "scripts" / "r2_gpu"))
sys.path.insert(0, str(LEGACY))
import infer_t2_contract_splits_v3 as I  # noqa: E402  (legacy, unmodified)
from models.network import GoRankResNet  # noqa: E402

SHARED_F7 = LEGACY / "runs/r2_gpu/cache/shared_fold7_v1"
OFFICIAL_CACHE = LEGACY / "runs/r2_gpu/cache/t2_uint8_shards_v1"
PARENT_CONTRACT = LEGACY / "runs/r2_gpu/t2_probs/RESNET-E4-MEAN"
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
PARENT_FOLD7_IDS_SHA = "5b5bd921fb66ebc2a59fdc15e4c278750fe541d5814caf2eee863569d0c4f84a"
PARENT_TEST_IDS_SHA = "3b6a0c6e8639bde5b162942d16df1e103b703d511dfbd4a47517bff631ab981b"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ordered_test_ids(cache: Path) -> list[str]:
    manifest = json.loads((cache / "cache_manifest.json").read_text(encoding="utf-8"))
    ids, seen = [], set()
    for shard in manifest["shards"]["official_test"]["shards"]:
        p = cache / "official_test" / shard["features"].replace("_x.npy", "_meta.jsonl")
        for line in p.read_text(encoding="utf-8").splitlines():
            qid = json.loads(line)["question_id"]
            if qid not in seen:
                seen.add(qid)
                ids.append(qid)
    return ids


def write_ids(path: Path, qids: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id"])
        w.writerows((q,) for q in qids)


def reorder(prob: np.ndarray, source_ids: list[str], desired_ids: list[str], name: str) -> np.ndarray:
    if prob.shape != (len(source_ids), 10):
        raise ValueError(f"{name} shape mismatch: {prob.shape}, ids={len(source_ids)}")
    mapping = {q: i for i, q in enumerate(source_ids)}
    if len(mapping) != len(source_ids) or set(mapping) != set(desired_ids):
        raise ValueError(f"{name} IDs do not match required contract rows")
    out = np.asarray([prob[mapping[q]] for q in desired_ids], dtype=np.float32)
    if not np.all(np.isfinite(out)) or float(np.max(np.abs(out.sum(axis=1) - 1))) > 1e-5:
        raise ValueError(f"{name} contains invalid probabilities or row sums")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    model = GoRankResNet().to(device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    f7_metrics, ids7, mean7, sumlog7 = I.predict_fold7(model, SHARED_F7, device, args.batch_size, tta_d4=False)
    np.savez_compressed(args.raw_dir / "fold7_probs_raw.npz", question_ids=np.asarray(ids7),
                        mean_probs=mean7, sumlog_probs=sumlog7)
    _meta, ids_t, mean_t, sumlog_t = I.predict_partition(model, OFFICIAL_CACHE, "official_test", device,
                                                         args.batch_size, tta_d4=False)
    np.savez_compressed(args.raw_dir / "test_probs_raw.npz", question_ids=np.asarray(ids_t),
                        mean_probabilities=mean_t, sumlog_probabilities=sumlog_t)

    # Contract checks
    ids7 = [str(x) for x in ids7]
    if len(ids7) != 1148 or len(set(ids7)) != 1148:
        raise ValueError(f"Fold-7 rows {len(ids7)} (expected 1148 unique)")
    ids_required = ordered_test_ids(OFFICIAL_CACHE)
    if len(ids_required) != 800:
        raise ValueError("official test must have 800 questions")
    ptest = reorder(mean_t, [str(x) for x in ids_t], ids_required, "test")
    if mean7.shape != (1148, 10) or not np.all(np.isfinite(mean7)):
        raise ValueError("bad fold-7 shape")
    p7 = np.asarray(mean7, dtype=np.float32)
    if float(np.max(np.abs(p7.sum(axis=1) - 1))) > 1e-5:
        raise ValueError("fold-7 row sums invalid")

    fold7_sha = hashlib.sha256("\n".join(ids7).encode()).hexdigest()
    test_sha = hashlib.sha256("\n".join(ids_required).encode()).hexdigest()
    parent_ids7_match = fold7_sha == PARENT_FOLD7_IDS_SHA
    parent_test_match = test_sha == PARENT_TEST_IDS_SHA

    np.save(args.out_dir / "fold7_probs.npy", p7, allow_pickle=False)
    np.save(args.out_dir / "test_probs.npy", ptest, allow_pickle=False)
    write_ids(args.out_dir / "fold7_ids.csv", ids7)
    write_ids(args.out_dir / "test_ids.csv", ids_required)
    parent_ids7_file_equal = (PARENT_CONTRACT / "fold7_ids.csv").read_bytes() == (args.out_dir / "fold7_ids.csv").read_bytes()
    parent_test_file_equal = (PARENT_CONTRACT / "test_ids.csv").read_bytes() == (args.out_dir / "test_ids.csv").read_bytes()

    contract = {
        "name": "RESNET-E4-MEAN",
        "ticket": "T-437 v118",
        "source": args.source,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256(args.checkpoint),
        "parent": "none (random init, full refit; FINAL_CONFIG C0)", "fold7_probs_in_sample": True,
        "parent_sha256": "9654803d535fcf5f9c28d83e60869da8f4d2826c9cd54e400fa5750f16744bb4",
        "aggregation": "mean",
        "inference": "no_tta",
        "rank_columns": RANKS,
        "fold7_shape": list(p7.shape),
        "test_shape": list(ptest.shape),
        "fold8_shape": None,
        "fold8_contract_written": False,
        "fold8_truth_read": False,
        "fold8_read": False,
        "fold9_read_or_featurized": 0,
        "fold7_ids_sha256": fold7_sha,
        "test_ids_sha256": test_sha,
        "fold7_ids_match_parent_contract_order": parent_ids7_match,
        "fold7_ids_csv_byte_equal_parent": parent_ids7_file_equal,
        "test_ids_match_parent_contract_order": parent_test_match,
        "test_ids_csv_byte_equal_parent": parent_test_file_equal,
        "max_row_sum_error": float(max(np.max(np.abs(p7.sum(axis=1) - 1)), np.max(np.abs(ptest.sum(axis=1) - 1)))),
        "fold7_game_metrics_diagnostic": f7_metrics,
    }
    (args.out_dir / "contract.json").write_text(json.dumps(contract, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(contract, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
