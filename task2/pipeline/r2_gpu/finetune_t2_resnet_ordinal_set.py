"""ResNet-D4 OrdinalEMDUnimodal Fine-Tuning (Stage 1) + SetAttention-MIL (Stage 2) + Contract Emitter (Stage 3).

Strict Data Isolation Guard:
- Folds 0-6 (`train_folds_0_6`): training ONLY (Stage 1 fine-tuning + Stage 2 SetMIL training/OOB).
- Fold 7 (`shared_fold7_v1`): validation / half-epoch checkpoint selection & post-hoc contract evaluation ONLY.
- Fold 8 (`fold8_questions`): blind shape-only inference ONLY (`fold8_truth_read=False`, `fold8_tuned_or_scored=False`).
  Fold 8 `HD[n]` metadata is matched strictly via `(game_id, color, move_sig)` from `val_questions_task2.json` and
  `train_*.csv` without reading `player_id` or `rank`.
- Fold 9 (`outer_holdout_players`): NEVER read, inspected, or featurized (`fold9_read_or_featurized=0`).
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.network import GoRankResNet
from shared_t2_eval import expected_reward_decode, load_fold7_cache
from train_t2_cached import ShardDataset
from train_t2_resnet_d4 import d4_view, rewards, sample_d4
from train_t2_resnet_v2 import prefetch_batches

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
EXP_NEG_1 = math.exp(-1.0)
HD_RE = re.compile(r"HD\[(\d+)\]")
SEEDS10 = (
    20261106,
    20261117,
    20261143,
    20261204,
    20261212,
    20261221,
    20261233,
    20261247,
    20261259,
    20261271,
)

DEFAULT_RESUME_CKPT = ROOT / "runs/r2_gpu/M3_T2_ResNet_D4_unbounded-cache/best_candidate_07.pth"
DEFAULT_CACHE_DIR = ROOT / "runs/r2_gpu/cache/t2_uint8_shards_v1"
DEFAULT_FOLD7_CACHE = ROOT / "runs/r2_gpu/cache/shared_fold7_v1"
DEFAULT_REF_CONTRACT = ROOT / "runs/r2_gpu/t2_probs/RESNET-E4-SUMLOG"
DEFAULT_RUN_DIR = ROOT / "runs/r2_gpu/M4_T2_ResNet_Ordinal_Set"
DEFAULT_OUT_PROBS_DIR = ROOT / "runs/r2_gpu/t2_probs_v2"
DEFAULT_HD_CACHE_DIR = ROOT / "runs/r2_gpu/cache/t2_hd_meta_safe_v2"

TRAIN_CSV_DIR = Path(os.environ.get("AICUP_TRAIN_DIR", str(ROOT / "data" / "training")))
OFFICIAL_TEST_DIR = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(Path(__file__).resolve().parents[1] / "data" / "official_tests" / "task2")))
FOLD7_Q_JSON = Path(os.environ.get("AICUP_FOLD7_Q", str(ROOT / "data" / "splits" / "_shared_t2_fold7_questions.json")))
FOLD7_TRUTH_JSON = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(ROOT / "data" / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
FOLD8_Q_JSON = Path(os.environ.get("AICUP_FOLD8_Q", str(ROOT / "data" / "splits" / "val_questions_task2.json")))

EXPECTED_REF_PREFIXES = {
    "fold7": ("5b5bd921", 1148),
    "fold8": ("b12b743f", 400),
    "test": ("3b6a0c6e", 800),
}


# ---------------------------------------------------------------------------
# General helpers & contract ID verification
# ---------------------------------------------------------------------------

def sha_ids(rows: list[str]) -> str:
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def read_ids_csv(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [r["question_id"] for r in csv.DictReader(f)]
    if not rows or len(rows) != len(set(rows)) or any(not x for x in rows):
        raise ValueError(f"Invalid or duplicate question_ids in {path}")
    return rows


def write_ids_csv(path: Path, rows: list[str]) -> None:
    tmp = path.with_name(path.stem + ".tmp.csv")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["question_id"])
        w.writerows([[x] for x in rows])
    tmp.replace(path)


def save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    with tmp.open("wb") as f:
        np.save(f, arr, allow_pickle=False)
    tmp.replace(path)


def parse_hd(sgf: str) -> int:
    m = HD_RE.search(sgf[:128])
    return int(m.group(1)) if m else 0


def strip_sgf_prefix(sgf: str) -> str:
    idx = sgf.find(";", 2)
    return sgf[idx + 1 :] if idx != -1 else sgf


def load_shard_split_meta(cache_dir: Path, split: str) -> list[dict]:
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("fold9_sgfs_read_or_featurized") != 0:
        raise ValueError("Feature cache does not certify fold9_sgfs_read_or_featurized == 0")
    shards = manifest["shards"][split]["shards"]
    base = cache_dir / split
    meta: list[dict] = []
    for shard in shards:
        meta_name = shard.get("meta") or shard["features"].replace("_x.npy", "_meta.jsonl")
        meta.extend(json.loads(line) for line in (base / meta_name).read_text(encoding="utf-8").splitlines())
    return meta


def ordered_unique_qids(meta: list[dict]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for row in meta:
        qid = str(row["question_id"])
        if qid not in seen:
            seen.add(qid)
            out.append(qid)
    return out


def verify_id_alignment(
    ref_contract_dir: Path,
    fold7_cache: Path,
    cache_dir: Path,
) -> dict[str, dict]:
    """Verify exact question_id alignment & SHA-256 prefixes across cache & reference contract."""
    ref7 = read_ids_csv(ref_contract_dir / "fold7_ids.csv")
    ref8 = read_ids_csv(ref_contract_dir / "fold8_ids.csv")
    reft = read_ids_csv(ref_contract_dir / "test_ids.csv")

    f7_manifest, f7_meta, _ = load_fold7_cache(fold7_cache)
    if f7_manifest.get("fold9_games_read_or_featurized") != 0:
        raise ValueError("shared_fold7_v1 manifest does not certify fold9_games_read_or_featurized == 0")
    q7 = ordered_unique_qids(f7_meta)

    m8 = load_shard_split_meta(cache_dir, "fold8_questions")
    mt = load_shard_split_meta(cache_dir, "official_test")
    q8 = ordered_unique_qids(m8)
    qt = ordered_unique_qids(mt)

    if q7 != ref7:
        raise AssertionError("shared_fold7_v1 question_id order differs from RESNET-E4-SUMLOG/fold7_ids.csv")
    if q8 != ref8:
        raise AssertionError("fold8_questions question_id order differs from RESNET-E4-SUMLOG/fold8_ids.csv")
    if qt != reft:
        raise AssertionError("official_test question_id order differs from RESNET-E4-SUMLOG/test_ids.csv")

    results = {}
    for split_name, qids, ref in [("fold7", q7, ref7), ("fold8", q8, ref8), ("test", qt, reft)]:
        digest = sha_ids(qids)
        exp_prefix, exp_n = EXPECTED_REF_PREFIXES[split_name]
        if len(qids) != exp_n or not digest.startswith(exp_prefix):
            raise AssertionError(
                f"{split_name} mismatch: len={len(qids)} (expected {exp_n}), sha256={digest} (expected prefix {exp_prefix})"
            )
        results[split_name] = {"count": len(qids), "sha256": digest, "ids": qids}
    return results


# ---------------------------------------------------------------------------
# Safe HD metadata extraction / caching (strictly zero Fold-9 or Fold-8 truth)
# ---------------------------------------------------------------------------

def parse_is_black(color_val: str) -> int:
    c = str(color_val).strip().upper()
    if c == "B":
        return 1
    if c == "W":
        return 0
    raise ValueError(f"Unexpected player color value: {color_val!r}")


def _hd_stats_dict(hd: np.ndarray, is_black: np.ndarray) -> dict:
    n = int(len(hd))
    hd0 = int((hd == 0).sum())
    hd1 = int((hd == 1).sum())
    hd2 = int((hd >= 2).sum())
    nb = int((is_black == 1).sum())
    return {
        "total": n,
        "hd0": hd0,
        "hd1": hd1,
        "hd_ge2": hd2,
        "hd_le1": hd0 + hd1,
        "is_black_count": nb,
        "is_black_fraction": float(nb / max(1, n)),
    }


def resolve_or_build_safe_hd_metadata(
    cache_dir: Path,
    fold7_cache: Path,
    hd_cache_dir: Path = DEFAULT_HD_CACHE_DIR,
    train_csv_dir: Path = TRAIN_CSV_DIR,
    official_test_dir: Path = OFFICIAL_TEST_DIR,
    fold8_q_json: Path = FOLD8_Q_JSON,
    force_rebuild: bool = False,
) -> dict:
    """Resolve safe HD & is_black tags for Folds 0-6, Fold 7, Fold 8 (gid/color/move_sig), and Official Test.

    Never opens any Fold 9 file (`outer_holdout_players`, `fold_assignment_v1.json`, `split_manifest_v1.json`)
    or Fold 8 ground-truth file (`val_ground_truth*`, `val_truth*`).
    """
    manifest_file = hd_cache_dir / "hd_manifest.json"
    npz_file = hd_cache_dir / "hd_arrays.npz"
    required_keys = {
        "fold0_6_hd",
        "fold0_6_is_black",
        "fold7_hd",
        "fold7_is_black",
        "fold8_hd",
        "fold8_is_black",
        "official_test_hd",
        "official_test_is_black",
    }
    if not force_rebuild and manifest_file.exists() and npz_file.exists():
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") == 2
            and manifest.get("fold8_truth_read") is False
            and manifest.get("fold9_read_or_featurized") == 0
            and manifest.get("matched_complete") is True
        ):
            arrs = np.load(npz_file, allow_pickle=False)
            if required_keys.issubset(arrs.files):
                return {**{k: arrs[k] for k in required_keys}, "manifest": manifest}

    t0 = time.perf_counter()
    logging.info("Resolving safe HD & is_black metadata (v2) for Folds 0-6, Fold 7, Fold 8, and Official Test...")

    # 1. Official test: inline HD[n] and color_{k} from public + private official CSVs
    test_meta = load_shard_split_meta(cache_dir, "official_test")
    test_hd_lookup: dict[tuple[str, int], int] = {}
    test_blk_lookup: dict[tuple[str, int], int] = {}
    for fname in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        with (official_test_dir / fname).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                qid = str(row["question_id"])
                num_games = int(row["num_games"])
                for k in range(1, num_games + 1):
                    sgf = row.get(f"sgf_{k}", "")
                    col = row.get(f"color_{k}", "")
                    test_hd_lookup[(qid, k - 1)] = parse_hd(sgf)
                    test_blk_lookup[(qid, k - 1)] = parse_is_black(col)
    official_test_hd = np.asarray(
        [test_hd_lookup[(str(r["question_id"]), int(r["game_index"]))] for r in test_meta],
        dtype=np.uint8,
    )
    official_test_is_black = np.asarray(
        [test_blk_lookup[(str(r["question_id"]), int(r["game_index"]))] for r in test_meta],
        dtype=np.uint8,
    )

    # 2. Load shard metadata for Folds 0-6, shared Fold 7, and blind Fold 8 questions (no truth!)
    train_meta = load_shard_split_meta(cache_dir, "train_folds_0_6")
    _, f7_meta, _ = load_fold7_cache(fold7_cache)
    f8_meta = load_shard_split_meta(cache_dir, "fold8_questions")

    fold0_6_pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    fold0_7_pids: set[str] = set()
    for idx, row in enumerate(train_meta):
        pid = str(row["player_id"])
        gid = str(row["game_id"])
        fold0_7_pids.add(pid)
        fold0_6_pairs[(pid, gid)].append(idx)

    fold7_pairs: dict[tuple[str, str], list[int]] = defaultdict(list)
    f7_expected_is_black = np.empty(len(f7_meta), dtype=np.uint8)
    for idx, row in enumerate(f7_meta):
        pid = str(row["player_id"])
        gid = str(row["game_id"])
        fold0_7_pids.add(pid)
        fold7_pairs[(pid, gid)].append(idx)
        f7_expected_is_black[idx] = parse_is_black(row["target_color"])

    # Fold 8 blind candidate map keyed by (game_id, color) and (game_id, color, move_sig)
    f8_questions = json.loads(fold8_q_json.read_text(encoding="utf-8-sig"))
    f8_q_map = {str(q["question_id"]): q["games"] for q in f8_questions}
    f8_cand_gid_col: set[tuple[str, str]] = set()
    f8_sig_indices: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    f8_expected_is_black = np.empty(len(f8_meta), dtype=np.uint8)
    for idx, row in enumerate(f8_meta):
        qid = str(row["question_id"])
        gidx = int(row["game_index"])
        g = f8_q_map[qid][gidx]
        gid = str(g["game_id"])
        col = str(g["color"]).strip().upper()
        sig = strip_sgf_prefix(str(g["sgf_content"]))
        f8_cand_gid_col.add((gid, col))
        f8_sig_indices[(gid, col, sig)].append(idx)
        f8_expected_is_black[idx] = parse_is_black(col)

    fold0_6_hd = np.full(len(train_meta), 255, dtype=np.uint8)
    fold0_6_is_black = np.full(len(train_meta), 255, dtype=np.uint8)
    fold7_hd = np.full(len(f7_meta), 255, dtype=np.uint8)
    fold7_is_black = np.full(len(f7_meta), 255, dtype=np.uint8)
    fold8_hd = np.full(len(f8_meta), 255, dtype=np.uint8)
    fold8_is_black = np.full(len(f8_meta), 255, dtype=np.uint8)
    f8_ambiguous = 0
    color_mismatch = 0

    for rank in RANKS:
        csv_path = train_csv_dir / f"train_{rank}.csv"
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            i_pid = header.index("player_id")
            i_gid = header.index("game_id")
            i_col = header.index("color")
            i_sgf = header.index("sgf_content")
            # Intentionally NEVER read `rank` column.
            for row in reader:
                gid = row[i_gid]
                col = row[i_col].strip().upper()
                matched_f8 = False
                if (gid, col) in f8_cand_gid_col:
                    sgf = row[i_sgf]
                    sig = strip_sgf_prefix(sgf)
                    if (gid, col, sig) in f8_sig_indices:
                        # Strictly ignore player_id and rank for Fold 8 matches.
                        hd_val = parse_hd(sgf)
                        is_blk = parse_is_black(col)
                        for idx in f8_sig_indices[(gid, col, sig)]:
                            if fold8_hd[idx] != 255 and fold8_hd[idx] != hd_val:
                                f8_ambiguous += 1
                            fold8_hd[idx] = hd_val
                            fold8_is_black[idx] = is_blk
                        matched_f8 = True
                if matched_f8:
                    continue
                pid = row[i_pid]
                if pid not in fold0_7_pids:
                    # Strictly skip Fold 9 outer holdout rows without inspecting SGF or label.
                    continue
                pair = (pid, gid)
                in_06 = pair in fold0_6_pairs
                in_7 = pair in fold7_pairs
                if in_06 or in_7:
                    hd_val = parse_hd(row[i_sgf])
                    is_blk = parse_is_black(col)
                    if in_06:
                        for idx in fold0_6_pairs[pair]:
                            if fold0_6_is_black[idx] != 255 and fold0_6_is_black[idx] != is_blk:
                                color_mismatch += 1
                            fold0_6_hd[idx] = hd_val
                            fold0_6_is_black[idx] = is_blk
                    if in_7:
                        for idx in fold7_pairs[pair]:
                            if f7_expected_is_black[idx] != is_blk:
                                color_mismatch += 1
                            fold7_hd[idx] = hd_val
                            fold7_is_black[idx] = is_blk

    if (
        (fold0_6_hd == 255).any()
        or (fold0_6_is_black == 255).any()
        or (fold7_hd == 255).any()
        or (fold7_is_black == 255).any()
        or (fold8_hd == 255).any()
        or (fold8_is_black == 255).any()
        or f8_ambiguous > 0
        or color_mismatch > 0
        or not np.array_equal(fold7_is_black, f7_expected_is_black)
        or not np.array_equal(fold8_is_black, f8_expected_is_black)
    ):
        raise RuntimeError(
            f"Incomplete/ambiguous HD or color resolution: miss06={int((fold0_6_hd==255).sum())}, "
            f"miss7={int((fold7_hd==255).sum())}, miss8={int((fold8_hd==255).sum())}, "
            f"ambig8={f8_ambiguous}, color_mismatch={color_mismatch}"
        )

    hd_cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_npz = hd_cache_dir / "hd_arrays.tmp.npz"
    np.savez(
        tmp_npz,
        fold0_6_hd=fold0_6_hd,
        fold0_6_is_black=fold0_6_is_black,
        fold7_hd=fold7_hd,
        fold7_is_black=fold7_is_black,
        fold8_hd=fold8_hd,
        fold8_is_black=fold8_is_black,
        official_test_hd=official_test_hd,
        official_test_is_black=official_test_is_black,
    )
    tmp_npz.replace(npz_file)

    splits_summary = {
        "fold0_6": _hd_stats_dict(fold0_6_hd, fold0_6_is_black),
        "fold7_shared": _hd_stats_dict(fold7_hd, fold7_is_black),
        "fold8_questions": _hd_stats_dict(fold8_hd, fold8_is_black),
        "official_test": _hd_stats_dict(official_test_hd, official_test_is_black),
    }
    manifest = {
        "schema_version": 2,
        "matched_complete": True,
        "elapsed_seconds": time.perf_counter() - t0,
        "splits": splits_summary,
        "fold8_ambiguous_matches": int(f8_ambiguous),
        "color_mismatch_count": int(color_mismatch),
        "fold8_truth_read": False,
        "fold9_read_or_featurized": 0,
    }
    manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logging.info(
        "Safe HD & color metadata v2 resolved in %.2fs: f0_6=%s, f7=%s, f8=%s, test=%s",
        manifest["elapsed_seconds"],
        splits_summary["fold0_6"],
        splits_summary["fold7_shared"],
        splits_summary["fold8_questions"],
        splits_summary["official_test"],
    )
    return {
        "fold0_6_hd": fold0_6_hd,
        "fold0_6_is_black": fold0_6_is_black,
        "fold7_hd": fold7_hd,
        "fold7_is_black": fold7_is_black,
        "fold8_hd": fold8_hd,
        "fold8_is_black": fold8_is_black,
        "official_test_hd": official_test_hd,
        "official_test_is_black": official_test_is_black,
        "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Stage 1: GoRankResNet Penultimate Hook + Meta Planes + OrdinalEMDUnimodalLoss
# ---------------------------------------------------------------------------

def append_meta_planes(xb: torch.Tensor, is_black: torch.Tensor, is_hd1: torch.Tensor) -> torch.Tensor:
    """Append 2 constant 19x19 planes (is_black, is_hd1) onto [B, 500, 19, 19] float tensor -> [B, 502, 19, 19].

    Because constant planes are invariant under all 8 D4 symmetries, appending them after
    spatial D4 transformations saves memory/compute and is mathematically exact.
    """
    h, w = xb.shape[-2], xb.shape[-1]
    blk_plane = is_black.float().view(-1, 1, 1, 1).expand(-1, 1, h, w)
    hd1_plane = is_hd1.float().view(-1, 1, 1, 1).expand(-1, 1, h, w)
    return torch.cat([xb, blk_plane, hd1_plane], dim=1)


def load_resnet_with_optional_meta_planes(
    ckpt_path: Path,
    add_meta_planes: bool,
    prefer_ema: bool = False,
) -> tuple[GoRankResNet, int, dict]:
    """Instantiate GoRankResNet(in_channels=502 or 500), zero-initializing new [500:502] filters if needed."""
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = (
        (ck.get("ema_model_state_dict") or ck["model_state_dict"])
        if prefer_ema
        else (ck.get("model_state_dict") or ck.get("ema_model_state_dict"))
    )
    if state_dict is None or "conv_in.weight" not in state_dict:
        raise KeyError(f"Checkpoint {ckpt_path} does not contain valid GoRankResNet weights")

    ck_in_ch = int(state_dict["conv_in.weight"].shape[1])
    target_in_ch = 502 if add_meta_planes else 500
    model = GoRankResNet(in_channels=target_in_ch)

    if ck_in_ch == target_in_ch:
        model.load_state_dict(state_dict, strict=True)
        zero_init_expanded = False
    elif ck_in_ch == 500 and target_in_ch == 502:
        new_sd = {k: v.clone() for k, v in state_dict.items()}
        w_old = state_dict["conv_in.weight"]
        w_new = torch.zeros(w_old.shape[0], 502, w_old.shape[2], w_old.shape[3], dtype=w_old.dtype)
        w_new[:, :500, :, :].copy_(w_old)
        new_sd["conv_in.weight"] = w_new
        model.load_state_dict(new_sd, strict=True)
        zero_init_expanded = True
    else:
        raise ValueError(
            f"Incompatible conv_in channels: checkpoint has {ck_in_ch}, target pipeline expects {target_in_ch}. "
            f"Pass matching --add-meta-planes / --no-add-meta-planes."
        )

    info = {
        "checkpoint_in_channels": ck_in_ch,
        "model_in_channels": target_in_ch,
        "zero_init_expanded": zero_init_expanded,
        "ckpt_meta": ck,
    }
    return model, target_in_ch, info


class IndexedShardDataset(ShardDataset):
    """ShardDataset returning (uint8_500_planes, label, is_black_uint8, is_hd1_uint8)."""

    def __init__(self, cache: Path, is_black: np.ndarray, hd: np.ndarray):
        super().__init__(cache)
        if len(is_black) != self.total or len(hd) != self.total:
            raise ValueError(
                f"Metadata length mismatch vs shard dataset ({self.total}): is_black={len(is_black)}, hd={len(hd)}"
            )
        self.is_black = np.asarray(is_black, dtype=np.uint8)
        self.is_hd1 = (np.asarray(hd, dtype=np.uint8) == 1).astype(np.uint8)

    def __getitem__(self, index: int):
        x, y = super().__getitem__(index)
        return x, y, int(self.is_black[index]), int(self.is_hd1[index])


class FilteredShardLocalSampler(Sampler[int]):
    """Class-balanced shard-local sampler supporting an optional boolean allowed_mask (e.g., HD <= 1)."""

    def __init__(self, dataset: ShardDataset, allowed_mask: np.ndarray | None = None, seed: int = 20261110):
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0
        if allowed_mask is not None and len(allowed_mask) != len(dataset):
            raise ValueError(f"allowed_mask len {len(allowed_mask)} != dataset len {len(dataset)}")
        self.class_rows: dict[int, list[np.ndarray]] = {}
        total_selected = 0
        for shard_idx, shard in enumerate(dataset.shards):
            start = 0 if shard_idx == 0 else int(dataset.ends[shard_idx - 1])
            labels = np.load(dataset.cache / shard["labels"], mmap_mode="r", allow_pickle=False)
            m_len = len(labels)
            shard_ok = np.ones(m_len, dtype=bool) if allowed_mask is None else np.asarray(allowed_mask[start : start + m_len], dtype=bool)
            for label in np.unique(labels):
                local = np.flatnonzero((labels == label) & shard_ok)
                if len(local):
                    self.class_rows.setdefault(int(label), []).append(start + local)
                    total_selected += int(len(local))
        if total_selected == 0:
            raise ValueError("FilteredShardLocalSampler selected 0 rows")
        self.total_selected = total_selected

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total_selected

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


class SubsetShuffleSampler(Sampler[int]):
    """Reproducible epoch-aware global shuffle over allowed indices."""

    def __init__(self, indices: np.ndarray, seed: int = 20261110):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = rng.permutation(len(self.indices))
        for idx in self.indices[order]:
            yield int(idx)


def forward_features_and_logits(model: GoRankResNet, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run GoRankResNet returning 722-dim post-ReLU penultimate feature (before dropout/fc_2) and 10 logits."""
    out = F.relu(model.bn_in(model.conv_in(x)))
    out = model.layers(out)
    out = F.relu(model.bn_in2(model.conv_in2(out)))
    out = out.view(out.size(0), -1)
    feat = F.relu(model.fc(out))
    logits = model.fc_2(model.dropout(feat))
    return feat, logits


class OrdinalEMDUnimodalLoss(nn.Module):
    """Ordinal loss combining CE, Gaussian Unimodal KL, squared CDF EMD, and NegLog Expected Reward."""

    def __init__(
        self,
        ce_weight: float = 0.5,
        kl_weight: float = 0.75,
        emd_weight: float = 2.0,
        rew_weight: float = 1.0,
        sigma: float = 0.70,
    ):
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.kl_weight = float(kl_weight)
        self.emd_weight = float(emd_weight)
        self.rew_weight = float(rew_weight)
        self.sigma = float(sigma)
        self.register_buffer("classes", torch.arange(10, dtype=torch.float32).unsqueeze(0))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets = targets.long()
        log_probs = F.log_softmax(logits_f, dim=1)
        probs = torch.exp(log_probs)

        # 1. Cross-Entropy
        ce_loss = F.cross_entropy(logits_f, targets)

        # 2. Gaussian Unimodal KL(q || p), sigma=0.70
        diff = self.classes.to(device=logits_f.device) - targets.float().unsqueeze(1)
        q = torch.softmax(-0.5 * (diff / self.sigma) ** 2, dim=1)
        unimodal_kl = F.kl_div(log_probs, q, reduction="batchmean")

        # 3. Squared CDF Earth Mover's Distance
        truth_onehot = F.one_hot(targets, num_classes=10).float()
        cdf_pred = torch.cumsum(probs, dim=1)
        cdf_true = torch.cumsum(truth_onehot, dim=1)
        emd_loss = torch.mean((cdf_pred - cdf_true) ** 2)

        # 4. Negative Log Expected Official Reward
        batch_size = targets.shape[0]
        row_idx = torch.arange(batch_size, device=targets.device)
        p_y = probs[row_idx, targets]
        p_prev = torch.where(targets > 0, probs[row_idx, (targets - 1).clamp(min=0)], torch.zeros_like(p_y))
        p_next = torch.where(targets < 9, probs[row_idx, (targets + 1).clamp(max=9)], torch.zeros_like(p_y))
        exp_reward = p_y + EXP_NEG_1 * p_prev + EXP_NEG_1 * p_next
        rew_loss = -torch.mean(torch.log(exp_reward + 1e-7))

        return (
            self.ce_weight * ce_loss
            + self.kl_weight * unimodal_kl
            + self.emd_weight * emd_loss
            + self.rew_weight * rew_loss
        )


def sample_d4_fast(x: torch.Tensor) -> torch.Tensor:
    """Apply an independent random D4 symmetry per sample (supports uint8 or float)."""
    codes = torch.randint(0, 8, (len(x),), device=x.device)
    out = torch.empty_like(x)
    for code in range(8):
        idx = torch.where(codes == code)[0]
        if not idx.numel():
            continue
        part = x.index_select(0, idx)
        k = code // 2
        if k:
            part = torch.rot90(part, k, dims=(-2, -1))
        if code & 1:
            part = torch.flip(part, dims=(-1,))
        out.index_copy_(0, idx, part)
    return out


class GpuMonitor:
    def __init__(self, path: Path, interval: float = 30.0):
        self.path = path
        self.interval = interval
        self.started = time.monotonic()
        self.rows: list[dict[str, str]] = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="nvidia-smi-30s", daemon=True)

    def _run(self) -> None:
        import subprocess
        while not self.stop_event.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip().splitlines()[0]
                ts, util, mem = [part.strip() for part in out.split(",")]
                self.rows.append(
                    {
                        "timestamp": ts,
                        "elapsed_seconds": f"{time.monotonic() - self.started:.1f}",
                        "gpu_util_percent": util,
                        "memory_used_mib": mem,
                    }
                )
                with self.path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["timestamp", "elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
                    w.writeheader()
                    w.writerows(self.rows)
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=8)


def gpu_prefetch_uint8_batches(cpu_batches, device: torch.device, depth: int = 4):
    """Overlap H2D DMA transfers in uint8 (4x smaller than float32) on a copy stream."""
    if device.type != "cuda":
        for x_cpu, y_cpu, b_cpu, h_cpu in cpu_batches:
            yield (
                x_cpu.to(device=device, non_blocking=False),
                y_cpu.to(device=device, dtype=torch.long, non_blocking=False),
                b_cpu.to(device=device, dtype=torch.float32, non_blocking=False),
                h_cpu.to(device=device, dtype=torch.float32, non_blocking=False),
            )
        return

    stream = torch.cuda.Stream()
    pending = []
    exhausted = False

    def enqueue():
        nonlocal exhausted
        if exhausted:
            return
        try:
            xc, yc, bc, hc = next(cpu_batches)
        except StopIteration:
            exhausted = True
            return
        with torch.cuda.stream(stream):
            x_gpu = xc.to(device=device, non_blocking=True)
            y_gpu = yc.to(device=device, dtype=torch.long, non_blocking=True)
            b_gpu = bc.to(device=device, dtype=torch.float32, non_blocking=True)
            h_gpu = hc.to(device=device, dtype=torch.float32, non_blocking=True)
        pending.append((x_gpu, y_gpu, b_gpu, h_gpu))

    for _ in range(depth):
        enqueue()
    current = torch.cuda.current_stream()
    while pending:
        current.wait_stream(stream)
        x_gpu, y_gpu, b_gpu, h_gpu = pending.pop(0)
        x_gpu.record_stream(current)
        y_gpu.record_stream(current)
        b_gpu.record_stream(current)
        h_gpu.record_stream(current)
        enqueue()
        yield x_gpu, y_gpu, b_gpu, h_gpu


def optimizer_step_with_oom_fallback(
    model: GoRankResNet,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    is_black: torch.Tensor,
    is_hd1: torch.Tensor,
    device: torch.device,
    grad_clip: float,
    add_meta_planes: bool,
) -> tuple[float, float, int, float]:
    """Accumulate over microbatches automatically if CUDA OOM occurs at batch=256."""
    n = len(y)
    micro = n
    use_bf16 = device.type == "cuda"
    while micro >= 1:
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        correct = 0
        try:
            for start in range(0, n, micro):
                end = start + micro
                xb = sample_d4_fast(x[start:end]).float()
                if add_meta_planes:
                    xb = append_meta_planes(xb, is_black[start:end], is_hd1[start:end])
                yb = y[start:end]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(xb)
                    loss = criterion(logits.float(), yb)
                (loss * (len(yb) / n)).backward()
                loss_sum += float(loss.detach()) * len(yb)
                correct += int((logits.detach().argmax(dim=1) == yb).sum())
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            optimizer.step()
            return loss_sum / n, correct / n, micro, grad_norm
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            optimizer.zero_grad(set_to_none=True)
            try:
                del xb
            except UnboundLocalError:
                pass
            try:
                del yb
            except UnboundLocalError:
                pass
            try:
                del logits
            except UnboundLocalError:
                pass
            try:
                del loss
            except UnboundLocalError:
                pass
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()
            if micro <= 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("CUDA OOM at batch=%d; retrying with microbatch=%d", n, micro)
    raise RuntimeError("Unreachable microbatch fallback")


def eval_fold7_both(
    model: GoRankResNet,
    fold7_cache: Path,
    device: torch.device,
    batch_size: int = 128,
    fold7_is_black: np.ndarray | None = None,
    fold7_hd: np.ndarray | None = None,
    add_meta_planes: bool = False,
) -> dict:
    """Evaluate Fold 7 (shared_fold7_v1) for BOTH no-TTA (view 0) and 8-view D4 TTA in one shard pass."""
    _, metadata, arrays = load_fold7_cache(fold7_cache)
    model.eval()
    use_bf16 = device.type == "cuda"
    n_games = len(metadata)
    if add_meta_planes:
        if fold7_is_black is None or fold7_hd is None or len(fold7_is_black) != n_games or len(fold7_hd) != n_games:
            raise ValueError("add_meta_planes=True requires fold7_is_black and fold7_hd matching Fold 7 length")
    lp_no_tta = np.empty((n_games, 10), dtype=np.float32)
    lp_tta = np.empty((n_games, 10), dtype=np.float32)
    cursor = 0

    with torch.inference_mode():
        for arr in arrays:
            m = len(arr)
            for s in range(0, m, batch_size):
                e = min(s + batch_size, m)
                x = torch.from_numpy(np.array(arr[s:e], copy=True)).to(device=device, dtype=torch.float32)
                if add_meta_planes:
                    blk_t = torch.from_numpy(fold7_is_black[cursor + s : cursor + e]).to(device=device, dtype=torch.float32)
                    hd1_t = torch.from_numpy((fold7_hd[cursor + s : cursor + e] == 1).astype(np.float32)).to(device=device)
                logs = []
                for code in range(8):
                    xv = d4_view(x, code)
                    if add_meta_planes:
                        xv = append_meta_planes(xv, blk_t, hd1_t)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(xv)
                    logs.append(F.log_softmax(logits.float(), dim=1))
                lp0 = logs[0]
                lp8 = torch.stack(logs, dim=0).mean(dim=0)
                lp8 = lp8 - torch.logsumexp(lp8, dim=1, keepdim=True)
                lp_no_tta[cursor + s : cursor + e] = lp0.cpu().numpy()
                lp_tta[cursor + s : cursor + e] = lp8.cpu().numpy()
            cursor += m

    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(metadata):
        groups[str(row["question_id"])].append(i)
    qids = list(groups)
    probs_notta, probs_tta, labels = [], [], []
    for q in qids:
        inds = sorted(groups[q], key=lambda i: int(metadata[i]["game_index"]))
        labs = {int(metadata[i]["label"]) for i in inds}
        if len(labs) != 1:
            raise ValueError(f"Varying Fold-7 labels in {q}")
        labels.append(next(iter(labs)))
        for lp_src, out_list in ((lp_no_tta, probs_notta), (lp_tta, probs_tta)):
            agg = lp_src[inds].sum(axis=0).astype(np.float64)
            agg -= agg.max()
            p = np.exp(agg)
            p /= p.sum()
            out_list.append(p.astype(np.float32))

    p_notta = np.asarray(probs_notta, dtype=np.float32)
    p_tta = np.asarray(probs_tta, dtype=np.float32)
    y_q = np.asarray(labels, dtype=np.int64)
    y_game = np.asarray([int(r["label"]) for r in metadata], dtype=np.int64)

    r_notta = rewards(p_notta, y_q)
    r_tta = rewards(p_tta, y_q)
    return {
        "question_ids": qids,
        "labels": y_q,
        "probs_no_tta": p_notta,
        "probs_tta": p_tta,
        "no_tta_reward": float(r_notta.mean()),
        "tta_reward": float(r_tta.mean()),
        "no_tta_exact": float((r_notta == 1.0).mean()),
        "tta_exact": float((r_tta == 1.0).mean()),
        "game_ce_tta": float(-lp_tta[np.arange(n_games), y_game].mean()),
        "game_acc_tta": float((lp_tta.argmax(axis=1) == y_game).mean()),
        "questions": len(qids),
        "games": n_games,
    }


def save_stage1_ckpt(path: Path, model: GoRankResNet, ema: GoRankResNet, meta: dict) -> None:
    tmp = path.with_name(path.stem + ".tmp.pth")
    payload = {
        **meta,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "ema_model_state_dict": {k: v.detach().cpu() for k, v in ema.state_dict().items()},
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def run_stage1_finetune(args: argparse.Namespace, hd_meta: dict, device: torch.device) -> Path:
    best_ckpt_path = args.run_dir / "best_stage1_tta.pth"
    expected_in_ch = 502 if args.add_meta_planes else 500
    if args.stage1_checkpoint is not None:
        logging.info("Skipping Stage 1 training; using provided --stage1-checkpoint: %s", args.stage1_checkpoint)
        return args.stage1_checkpoint
    if args.reuse_stage1 and best_ckpt_path.exists():
        ck_exist = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        sd_exist = ck_exist.get("ema_model_state_dict") or ck_exist.get("model_state_dict")
        exist_in_ch = int(sd_exist["conv_in.weight"].shape[1]) if sd_exist and "conv_in.weight" in sd_exist else 500
        if exist_in_ch == expected_in_ch:
            logging.info("Reusing existing Stage 1 best checkpoint (%d-ch): %s", exist_in_ch, best_ckpt_path)
            return best_ckpt_path
        raise ValueError(
            f"Existing Stage 1 checkpoint {best_ckpt_path} has conv_in={exist_in_ch}, "
            f"but current config expects {expected_in_ch}. Use a new --run-dir or matching --add-meta-planes flag."
        )

    logging.info("=== STAGE 1: OrdinalEMDUnimodal Fine-Tuning from %s ===", args.resume_checkpoint)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model, in_channels, load_info = load_resnet_with_optional_meta_planes(
        args.resume_checkpoint,
        add_meta_planes=args.add_meta_planes,
        prefer_ema=False,
    )
    model = model.to(device)
    ck = load_info["ckpt_meta"]
    logging.info(
        "Loaded resume weights (ckpt_in=%d -> model_in=%d, zero_init_meta=%s, M3 fold7_no_tta_reward=%s) "
        "with fresh AdamW & CosineAnnealingLR",
        load_info["checkpoint_in_channels"],
        in_channels,
        load_info["zero_init_expanded"],
        ck.get("fold7_no_tta_reward"),
    )

    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    ds = IndexedShardDataset(args.cache_dir, hd_meta["fold0_6_is_black"], hd_meta["fold0_6_hd"])
    if ds.total != 702111:
        raise ValueError(f"Expected 702,111 Fold 0-6 games, got {ds.total}")

    allowed_mask = (hd_meta["fold0_6_hd"] <= 1) if args.filter_clean_hd else None
    kept_games = int(allowed_mask.sum()) if allowed_mask is not None else ds.total
    skipped_games = ds.total - kept_games
    logging.info(
        "Stage 1 HD filter: filter_clean_hd=%s kept=%d / %d games (skipped HD>=2: %d)",
        args.filter_clean_hd,
        kept_games,
        ds.total,
        skipped_games,
    )

    if args.sampler == "shardlocal":
        ds.max_cached_shards = 24
        sampler = FilteredShardLocalSampler(ds, allowed_mask=allowed_mask, seed=args.seed)
    else:
        ds.max_cached_shards = None
        sel_indices = np.flatnonzero(allowed_mask) if allowed_mask is not None else np.arange(ds.total, dtype=np.int64)
        sampler = SubsetShuffleSampler(sel_indices, seed=args.seed)

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=3 if args.workers > 0 else None,
        drop_last=True,
    )

    steps_per_epoch = len(loader)
    half_steps = steps_per_epoch // 2
    total_steps = steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.eta_min)
    criterion = OrdinalEMDUnimodalLoss(
        ce_weight=0.5, kl_weight=0.75, emd_weight=2.0, rew_weight=1.0, sigma=args.sigma
    ).to(device)

    logging.info(
        "Stage 1 config: epochs=%d steps_per_epoch=%d total_steps=%d batch=%d workers=%d sampler=%s "
        "in_ch=%d filter_clean_hd=%s lr=%.2e->%.2e wd=%.2e grad_clip=%.2f ema_decay=%.4f sigma=%.2f",
        args.epochs,
        steps_per_epoch,
        total_steps,
        args.batch_size,
        args.workers,
        args.sampler,
        in_channels,
        args.filter_clean_hd,
        args.lr,
        args.eta_min,
        args.weight_decay,
        args.grad_clip,
        args.ema_decay,
        args.sigma,
    )

    eval_records: list[dict] = []
    best_tta_reward = -1.0

    # Baseline check at epoch 0.0 so Stage 1 guarantees >= baseline Fold-7 TTA performance
    t_eval0 = time.perf_counter()
    ev0 = eval_fold7_both(
        ema,
        args.fold7_cache,
        device,
        batch_size=args.eval_batch_size,
        fold7_is_black=hd_meta["fold7_is_black"],
        fold7_hd=hd_meta["fold7_hd"],
        add_meta_planes=args.add_meta_planes,
    )
    best_tta_reward = ev0["tta_reward"]
    save_stage1_ckpt(
        best_ckpt_path,
        model,
        ema,
        {
            "eval_index": 0,
            "epoch_position": 0.0,
            "step": 0,
            "in_channels": in_channels,
            "add_meta_planes": bool(args.add_meta_planes),
            "filter_clean_hd": bool(args.filter_clean_hd),
            "fold7_no_tta_reward": ev0["no_tta_reward"],
            "fold7_tta_reward": ev0["tta_reward"],
            "source_resume": str(args.resume_checkpoint.resolve()),
        },
    )
    rec0 = {
        "eval_index": 0,
        "epoch_position": 0.0,
        "step": 0,
        "in_channels": in_channels,
        "fold7_no_tta_reward": ev0["no_tta_reward"],
        "fold7_tta_reward": ev0["tta_reward"],
        "fold7_tta_exact": ev0["tta_exact"],
        "game_ce_tta": ev0["game_ce_tta"],
        "game_acc_tta": ev0["game_acc_tta"],
        "eval_seconds": time.perf_counter() - t_eval0,
        "selected_best_tta": True,
    }
    eval_records.append(rec0)
    logging.info(
        "STAGE1_EVAL pos=0.00 no_tta=%.6f tta=%.6f exact_tta=%.4f game_ce=%.4f game_acc=%.4f (baseline saved %.1fs)",
        ev0["no_tta_reward"],
        ev0["tta_reward"],
        ev0["tta_exact"],
        ev0["game_ce_tta"],
        ev0["game_acc_tta"],
        rec0["eval_seconds"],
    )

    monitor = GpuMonitor(args.run_dir / "nvidia_smi_30s.csv", interval=30.0)
    monitor.start()
    step = 0
    images = 0
    eval_index = 0
    train_start = time.monotonic()

    try:
        for epoch in range(1, args.epochs + 1):
            sampler.set_epoch(epoch)
            model.train()
            win_loss = 0.0
            win_acc = 0.0
            win_grad = 0.0
            win_n = 0

            cpu_batches = iter(prefetch_batches(loader, depth=2))
            for batch_idx, (x, y, is_blk, is_hd1) in enumerate(
                gpu_prefetch_uint8_batches(cpu_batches, device=device, depth=4), start=1
            ):
                loss_val, acc_val, micro, grad_norm = optimizer_step_with_oom_fallback(
                    model,
                    optimizer,
                    criterion,
                    x,
                    y,
                    is_blk,
                    is_hd1,
                    device,
                    args.grad_clip,
                    args.add_meta_planes,
                )
                scheduler.step()
                step += 1
                bs = len(y)
                images += bs
                with torch.no_grad():
                    for ep, p in zip(ema.parameters(), model.parameters()):
                        ep.mul_(args.ema_decay).add_(p, alpha=1.0 - args.ema_decay)
                    for eb, b in zip(ema.buffers(), model.buffers()):
                        eb.copy_(b)

                win_loss += loss_val * bs
                win_acc += acc_val * bs
                win_grad += grad_norm * bs
                win_n += bs

                if step % 50 == 0 or (args.max_stage1_steps and step >= args.max_stage1_steps):
                    elapsed = max(1e-6, time.monotonic() - train_start)
                    lr_now = optimizer.param_groups[0]["lr"]
                    logging.info(
                        "STAGE1 epoch=%d step=%d/%d lr=%.6e loss=%.5f acc=%.4f grad=%.3f micro=%d img_s=%.1f",
                        epoch,
                        step,
                        total_steps,
                        lr_now,
                        win_loss / max(1, win_n),
                        win_acc / max(1, win_n),
                        win_grad / max(1, win_n),
                        micro,
                        images / elapsed,
                    )
                    win_loss = 0.0
                    win_acc = 0.0
                    win_grad = 0.0
                    win_n = 0

                if batch_idx in (half_steps, steps_per_epoch):
                    eval_index += 1
                    pos = epoch - 0.5 if batch_idx == half_steps else float(epoch)
                    t_eval = time.perf_counter()
                    ev = eval_fold7_both(
                        ema,
                        args.fold7_cache,
                        device,
                        batch_size=args.eval_batch_size,
                        fold7_is_black=hd_meta["fold7_is_black"],
                        fold7_hd=hd_meta["fold7_hd"],
                        add_meta_planes=args.add_meta_planes,
                    )
                    is_best = ev["tta_reward"] > best_tta_reward
                    if is_best:
                        best_tta_reward = ev["tta_reward"]
                        save_stage1_ckpt(
                            best_ckpt_path,
                            model,
                            ema,
                            {
                                "eval_index": eval_index,
                                "epoch_position": pos,
                                "step": step,
                                "in_channels": in_channels,
                                "add_meta_planes": bool(args.add_meta_planes),
                                "filter_clean_hd": bool(args.filter_clean_hd),
                                "fold7_no_tta_reward": ev["no_tta_reward"],
                                "fold7_tta_reward": ev["tta_reward"],
                                "source_resume": str(args.resume_checkpoint.resolve()),
                            },
                        )
                    rec = {
                        "eval_index": eval_index,
                        "epoch_position": pos,
                        "step": step,
                        "in_channels": in_channels,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "fold7_no_tta_reward": ev["no_tta_reward"],
                        "fold7_tta_reward": ev["tta_reward"],
                        "fold7_tta_exact": ev["tta_exact"],
                        "game_ce_tta": ev["game_ce_tta"],
                        "game_acc_tta": ev["game_acc_tta"],
                        "eval_seconds": time.perf_counter() - t_eval,
                        "selected_best_tta": bool(is_best),
                    }
                    eval_records.append(rec)
                    (args.run_dir / "stage1_eval_history.json").write_text(
                        json.dumps(eval_records, indent=2) + "\n", encoding="utf-8"
                    )
                    logging.info(
                        "STAGE1_EVAL pos=%.2f no_tta=%.6f tta=%.6f best_tta=%.6f exact_tta=%.4f game_ce=%.4f (%.1fs)%s",
                        pos,
                        ev["no_tta_reward"],
                        ev["tta_reward"],
                        best_tta_reward,
                        ev["tta_exact"],
                        ev["game_ce_tta"],
                        rec["eval_seconds"],
                        " *BEST*" if is_best else "",
                    )
                    model.train()

                if args.max_stage1_steps and step >= args.max_stage1_steps:
                    break
            if args.max_stage1_steps and step >= args.max_stage1_steps:
                break
    finally:
        monitor.stop()
        try:
            loader._iterator._shutdown_workers()
        except Exception:
            pass

    save_stage1_ckpt(
        args.run_dir / "last_stage1.pth",
        model,
        ema,
        {
            "eval_index": eval_index,
            "epoch_position": float(args.epochs),
            "step": step,
            "in_channels": in_channels,
            "add_meta_planes": bool(args.add_meta_planes),
            "filter_clean_hd": bool(args.filter_clean_hd),
            "best_fold7_tta_reward": best_tta_reward,
            "fold8_truth_read": False,
            "fold9_read_or_featurized": 0,
        },
    )
    (args.run_dir / "stage1_eval_history.json").write_text(json.dumps(eval_records, indent=2) + "\n", encoding="utf-8")
    logging.info("Stage 1 finished in %.1fs; best Fold-7 TTA reward = %.6f", time.monotonic() - train_start, best_tta_reward)
    del model, ema, optimizer, scheduler, loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_ckpt_path


# ---------------------------------------------------------------------------
# Stage 2A: Penultimate & Logprob Feature Extraction
# ---------------------------------------------------------------------------

def extract_eval_split_8view_tta(
    model: GoRankResNet,
    arrays: list[np.ndarray],
    device: torch.device,
    batch_size: int = 128,
    is_black_arr: np.ndarray | None = None,
    hd_arr: np.ndarray | None = None,
    add_meta_planes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 8-view D4 TTA mean penultimate features [N, 722] (fp16) and normalized mean logprobs [N, 10] (fp32)."""
    model.eval()
    use_bf16 = device.type == "cuda"
    total = sum(len(a) for a in arrays)
    if add_meta_planes:
        if is_black_arr is None or hd_arr is None or len(is_black_arr) != total or len(hd_arr) != total:
            raise ValueError("add_meta_planes=True requires matching is_black_arr and hd_arr")
    feats = np.empty((total, 722), dtype=np.float16)
    logps = np.empty((total, 10), dtype=np.float32)
    cursor = 0
    with torch.inference_mode():
        for arr in arrays:
            m = len(arr)
            for s in range(0, m, batch_size):
                e = min(s + batch_size, m)
                x = torch.from_numpy(np.array(arr[s:e], copy=True)).to(device=device, dtype=torch.float32)
                if add_meta_planes:
                    blk_t = torch.from_numpy(is_black_arr[cursor + s : cursor + e]).to(device=device, dtype=torch.float32)
                    hd1_t = torch.from_numpy((hd_arr[cursor + s : cursor + e] == 1).astype(np.float32)).to(device=device)
                feat_sum = None
                log_list = []
                for code in range(8):
                    xv = d4_view(x, code)
                    if add_meta_planes:
                        xv = append_meta_planes(xv, blk_t, hd1_t)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        f_c, l_c = forward_features_and_logits(model, xv)
                    f_c32 = f_c.float()
                    feat_sum = f_c32 if feat_sum is None else (feat_sum + f_c32)
                    log_list.append(F.log_softmax(l_c.float(), dim=1))
                feat_mean = feat_sum / 8.0
                lp_mean = torch.stack(log_list, dim=0).mean(dim=0)
                lp_mean = lp_mean - torch.logsumexp(lp_mean, dim=1, keepdim=True)
                feats[cursor + s : cursor + e] = feat_mean.to(dtype=torch.float16).cpu().numpy()
                logps[cursor + s : cursor + e] = lp_mean.cpu().numpy()
            cursor += m
    return feats, logps


def select_player_stratified_indices(
    train_meta: list[dict],
    max_games_per_player: int,
    max_train_extract: int,
    seed: int,
) -> np.ndarray:
    """Round-robin stratified sampling covering EVERY Fold 0-6 player without missing any player."""
    by_player: dict[str, list[int]] = defaultdict(list)
    for idx, row in enumerate(train_meta):
        by_player[str(row["player_id"])].append(idx)

    rng = np.random.default_rng(seed)
    pids = sorted(by_player.keys())
    per_player_lists: list[list[int]] = []
    cap = max_games_per_player if max_games_per_player > 0 else 10**9
    for pid in pids:
        arr = np.asarray(by_player[pid], dtype=np.int64)
        rng.shuffle(arr)
        per_player_lists.append(arr[:cap].tolist())

    selected: list[int] = []
    pos = 0
    limit = max_train_extract if max_train_extract > 0 else len(train_meta)
    while len(selected) < limit:
        added_round = False
        order = rng.permutation(len(pids))
        for pi in order:
            plist = per_player_lists[int(pi)]
            if pos < len(plist):
                selected.append(plist[pos])
                added_round = True
                if len(selected) >= limit:
                    break
        if not added_round:
            break
        pos += 1

    sel_arr = np.sort(np.asarray(selected, dtype=np.int64))
    return sel_arr


def extract_train_subset_1view(
    model: GoRankResNet,
    cache_dir: Path,
    selected_indices: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
    seed: int = 20261110,
    is_black_all: np.ndarray | None = None,
    hd_all: np.ndarray | None = None,
    add_meta_planes: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 1-view D4 penultimate [N, 722] (fp16) and log_softmax [N, 10] (fp32) sequentially from shards."""
    manifest = json.loads((cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    shards = manifest["shards"]["train_folds_0_6"]["shards"]
    base = cache_dir / "train_folds_0_6"
    ends = np.cumsum([int(s["count"]) for s in shards])
    starts = np.concatenate(([0], ends[:-1]))

    n = len(selected_indices)
    if add_meta_planes and (is_black_all is None or hd_all is None):
        raise ValueError("add_meta_planes=True requires is_black_all and hd_all")
    feats = np.empty((n, 722), dtype=np.float16)
    logps = np.empty((n, 10), dtype=np.float32)

    shard_ids = np.searchsorted(ends, selected_indices, side="right")
    rng = np.random.default_rng(seed)
    views_all = rng.integers(0, 8, size=n, dtype=np.int64)

    model.eval()
    use_bf16 = device.type == "cuda"
    cursor = 0
    unique_shards, shard_starts = np.unique(shard_ids, return_index=True)

    with torch.inference_mode():
        for k, sh_idx in enumerate(unique_shards):
            sh_idx = int(sh_idx)
            s_pos = int(shard_starts[k])
            e_pos = int(shard_starts[k + 1]) if k + 1 < len(unique_shards) else n
            local_rows = selected_indices[s_pos:e_pos] - int(starts[sh_idx])
            arr = np.load(base / shards[sh_idx]["features"], mmap_mode="r", allow_pickle=False)
            x_np = np.array(arr[local_rows], copy=True)
            del arr

            # Process in batches
            m = len(x_np)
            for bs in range(0, m, batch_size):
                be = min(bs + batch_size, m)
                xb = torch.from_numpy(x_np[bs:be]).to(device=device, dtype=torch.float32)
                vcodes = views_all[s_pos + bs : s_pos + be]
                # Group by view code for fast vectorized D4
                xb_v = torch.empty_like(xb)
                for code in range(8):
                    idx_c = np.flatnonzero(vcodes == code)
                    if len(idx_c):
                        t_idx = torch.from_numpy(idx_c).to(device=device, dtype=torch.long)
                        xb_v.index_copy_(0, t_idx, d4_view(xb.index_select(0, t_idx), code))
                if add_meta_planes:
                    g_rows = selected_indices[s_pos + bs : s_pos + be]
                    blk_t = torch.from_numpy(is_black_all[g_rows]).to(device=device, dtype=torch.float32)
                    hd1_t = torch.from_numpy((hd_all[g_rows] == 1).astype(np.float32)).to(device=device)
                    xb_v = append_meta_planes(xb_v, blk_t, hd1_t)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    f_out, l_out = forward_features_and_logits(model, xb_v)
                lp_out = F.log_softmax(l_out.float(), dim=1)
                feats[cursor : cursor + (be - bs)] = f_out.float().to(dtype=torch.float16).cpu().numpy()
                logps[cursor : cursor + (be - bs)] = lp_out.cpu().numpy()
                cursor += be - bs
    assert cursor == n
    return feats, logps


def extract_stage2_features(
    args: argparse.Namespace,
    ckpt_path: Path,
    hd_meta: dict,
    device: torch.device,
) -> dict:
    """Load/extract all Stage 2 penultimate features, logprobs, and safe metadata."""
    feat_cache = args.run_dir / "stage2_features_cache"
    done_flag = feat_cache / "extract_manifest.json"
    expected_in_ch = 502 if args.add_meta_planes else 500
    if args.reuse_stage2_cache and done_flag.exists():
        meta_inf = json.loads(done_flag.read_text(encoding="utf-8"))
        if (
            meta_inf.get("schema_version") == 2
            and meta_inf.get("in_channels") == expected_in_ch
            and meta_inf.get("fold8_truth_read") is False
            and meta_inf.get("fold9_read_or_featurized") == 0
            and str(meta_inf.get("stage1_checkpoint")) == str(ckpt_path.resolve())
        ):
            logging.info("Reusing existing Stage 2 v2 extracted features from %s", feat_cache)
            tr_npz = np.load(feat_cache / "train_subset.npz", allow_pickle=False)
            inf_npz = np.load(feat_cache / "eval_8view_tta.npz", allow_pickle=False)
            tr_pids = json.loads((feat_cache / "train_pids.json").read_text(encoding="utf-8"))
            f7_qids = json.loads((feat_cache / "eval_qids.json").read_text(encoding="utf-8"))
            return {
                "train_feat": tr_npz["feat"],
                "train_logp": tr_npz["logp"],
                "train_hd": tr_npz["hd"],
                "train_is_black": tr_npz["is_black"],
                "train_labels": tr_npz["labels"],
                "train_pids": tr_pids,
                "fold7_feat": inf_npz["fold7_feat"],
                "fold7_logp": inf_npz["fold7_logp"],
                "fold7_hd": hd_meta["fold7_hd"],
                "fold7_is_black": hd_meta["fold7_is_black"],
                "fold7_labels_game": inf_npz["fold7_labels_game"],
                "fold8_feat": inf_npz["fold8_feat"],
                "fold8_logp": inf_npz["fold8_logp"],
                "fold8_hd": hd_meta["fold8_hd"],
                "fold8_is_black": hd_meta["fold8_is_black"],
                "test_feat": inf_npz["test_feat"],
                "test_logp": inf_npz["test_logp"],
                "test_hd": hd_meta["official_test_hd"],
                "test_is_black": hd_meta["official_test_is_black"],
                "eval_groups": f7_qids,
                "in_channels": expected_in_ch,
            }

    logging.info("=== STAGE 2A: Extracting 8-View D4 TTA & Fold 0-6 Penultimate Features ===")
    t0 = time.perf_counter()
    model, in_channels, _ = load_resnet_with_optional_meta_planes(
        ckpt_path, add_meta_planes=args.add_meta_planes, prefer_ema=True
    )
    model = model.to(device).eval()

    # 1. Inference splits (8-view D4 TTA): shared_fold7_v1, fold8_questions, official_test
    _, f7_meta, f7_arrays = load_fold7_cache(args.fold7_cache)
    f7_feat, f7_logp = extract_eval_split_8view_tta(
        model,
        f7_arrays,
        device,
        batch_size=args.eval_batch_size,
        is_black_arr=hd_meta["fold7_is_black"],
        hd_arr=hd_meta["fold7_hd"],
        add_meta_planes=args.add_meta_planes,
    )
    f7_labels_game = np.asarray([int(r["label"]) for r in f7_meta], dtype=np.int64)
    logging.info("Extracted shared_fold7_v1 (8-view TTA): feat=%s in %.1fs", f7_feat.shape, time.perf_counter() - t0)

    def load_split_arrays(split_name: str):
        cm = json.loads((args.cache_dir / "cache_manifest.json").read_text(encoding="utf-8"))
        arrs = [
            np.load(args.cache_dir / split_name / sh["features"], mmap_mode="r", allow_pickle=False)
            for sh in cm["shards"][split_name]["shards"]
        ]
        meta = load_shard_split_meta(args.cache_dir, split_name)
        return arrs, meta

    t_f8 = time.perf_counter()
    f8_arrays, f8_meta = load_split_arrays("fold8_questions")
    f8_feat, f8_logp = extract_eval_split_8view_tta(
        model,
        f8_arrays,
        device,
        batch_size=args.eval_batch_size,
        is_black_arr=hd_meta["fold8_is_black"],
        hd_arr=hd_meta["fold8_hd"],
        add_meta_planes=args.add_meta_planes,
    )
    logging.info("Extracted fold8_questions (8-view TTA): feat=%s in %.1fs", f8_feat.shape, time.perf_counter() - t_f8)

    t_ft = time.perf_counter()
    test_arrays, test_meta = load_split_arrays("official_test")
    test_feat, test_logp = extract_eval_split_8view_tta(
        model,
        test_arrays,
        device,
        batch_size=args.eval_batch_size,
        is_black_arr=hd_meta["official_test_is_black"],
        hd_arr=hd_meta["official_test_hd"],
        add_meta_planes=args.add_meta_planes,
    )
    logging.info("Extracted official_test (8-view TTA): feat=%s in %.1fs", test_feat.shape, time.perf_counter() - t_ft)

    # Question-level index groupings sorted by game_index
    def build_eval_groups(meta_rows: list[dict], include_label: bool) -> dict:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, r in enumerate(meta_rows):
            groups[str(r["question_id"])].append(i)
        qids = list(groups)
        idx_lists = [sorted(groups[q], key=lambda i: int(meta_rows[i]["game_index"])) for q in qids]
        out = {"qids": qids, "idx_lists": idx_lists}
        if include_label:
            out["labels"] = [int(meta_rows[inds[0]]["label"]) for inds in idx_lists]
        return out

    eval_groups = {
        "fold7": build_eval_groups(f7_meta, include_label=True),
        "fold8": build_eval_groups(f8_meta, include_label=False),
        "test": build_eval_groups(test_meta, include_label=False),
    }

    # 2. Training Folds 0-6 player-stratified 1-view D4 feature extraction (keep all HDs so SetMIL sees clean + HD>=2 mix)
    t_tr = time.perf_counter()
    train_meta = load_shard_split_meta(args.cache_dir, "train_folds_0_6")
    sel_idx = select_player_stratified_indices(
        train_meta, args.max_games_per_player, args.max_train_extract, seed=args.seed
    )
    train_feat, train_logp = extract_train_subset_1view(
        model,
        args.cache_dir,
        sel_idx,
        device,
        batch_size=args.batch_size,
        seed=args.seed,
        is_black_all=hd_meta["fold0_6_is_black"],
        hd_all=hd_meta["fold0_6_hd"],
        add_meta_planes=args.add_meta_planes,
    )
    train_hd = hd_meta["fold0_6_hd"][sel_idx]
    train_is_black = hd_meta["fold0_6_is_black"][sel_idx]
    train_labels = np.asarray([int(train_meta[int(i)]["label"]) for i in sel_idx], dtype=np.int64)
    train_pids = [str(train_meta[int(i)]["player_id"]) for i in sel_idx]
    logging.info(
        "Extracted Fold 0-6 subset (1-view D4): games=%d unique_players=%d in %.1fs",
        len(sel_idx),
        len(set(train_pids)),
        time.perf_counter() - t_tr,
    )
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    feat_cache.mkdir(parents=True, exist_ok=True)
    np.savez(
        feat_cache / "train_subset.npz",
        feat=train_feat,
        logp=train_logp,
        hd=train_hd,
        is_black=train_is_black,
        labels=train_labels,
    )
    np.savez(
        feat_cache / "eval_8view_tta.npz",
        fold7_feat=f7_feat,
        fold7_logp=f7_logp,
        fold7_labels_game=f7_labels_game,
        fold8_feat=f8_feat,
        fold8_logp=f8_logp,
        test_feat=test_feat,
        test_logp=test_logp,
    )
    (feat_cache / "train_pids.json").write_text(json.dumps(train_pids), encoding="utf-8")
    (feat_cache / "eval_qids.json").write_text(json.dumps(eval_groups), encoding="utf-8")
    done_flag.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "in_channels": in_channels,
                "stage1_checkpoint": str(ckpt_path.resolve()),
                "train_games": int(len(sel_idx)),
                "train_unique_players": int(len(set(train_pids))),
                "fold7_games": int(len(f7_feat)),
                "fold8_games": int(len(f8_feat)),
                "test_games": int(len(test_feat)),
                "elapsed_seconds": time.perf_counter() - t0,
                "fold8_truth_read": False,
                "fold9_read_or_featurized": 0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "train_feat": train_feat,
        "train_logp": train_logp,
        "train_hd": train_hd,
        "train_is_black": train_is_black,
        "train_labels": train_labels,
        "train_pids": train_pids,
        "fold7_feat": f7_feat,
        "fold7_logp": f7_logp,
        "fold7_hd": hd_meta["fold7_hd"],
        "fold7_is_black": hd_meta["fold7_is_black"],
        "fold7_labels_game": f7_labels_game,
        "fold8_feat": f8_feat,
        "fold8_logp": f8_logp,
        "fold8_hd": hd_meta["fold8_hd"],
        "fold8_is_black": hd_meta["fold8_is_black"],
        "test_feat": test_feat,
        "test_logp": test_logp,
        "test_hd": hd_meta["official_test_hd"],
        "test_is_black": hd_meta["official_test_is_black"],
        "eval_groups": eval_groups,
        "in_channels": in_channels,
    }


# ---------------------------------------------------------------------------
# Stage 2B: ResNet-SetAttention-MIL Network (734-dim) & 10-Seed Bagged Training
# ---------------------------------------------------------------------------

class ResNetSetAttentionMIL(nn.Module):
    """Permutation-invariant SetAttention + 5-way Pooling MIL aggregator over game representations.

    Input per game in set: `[722] penultimate + [10] log_softmax + [1] is_hd1 + [1] is_black = [734]`.
    Pooling: `[attn_pool, mean_pool, std_pool, max_pool, hd_le1_clean_mean_pool]` (`5 * d_model`).
    """

    def __init__(
        self,
        feat_dim: int = 722,
        logp_dim: int = 10,
        meta_dim: int = 2,
        d_model: int = 256,
        nhead: int = 4,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.logp_dim = logp_dim
        self.meta_dim = meta_dim
        self.d_model = d_model

        # Sub-projections preserve balanced SNR across 722-dim features, 10-dim logprobs, and 2-dim [is_hd1, is_black]
        d_feat = (d_model * 3) // 4   # 192 when d_model=256
        d_meta = 16
        d_logp = d_model - d_feat - d_meta  # 48 when d_model=256
        if d_logp <= 0:
            raise ValueError(f"d_model={d_model} too small for d_feat={d_feat} and d_meta={d_meta}")

        self.feat_norm = nn.LayerNorm(feat_dim)
        self.feat_drop = nn.Dropout(dropout * 0.6)
        self.feat_proj = nn.Linear(feat_dim, d_feat)
        self.logp_proj = nn.Linear(logp_dim, d_logp)
        self.meta_proj = nn.Linear(meta_dim, d_meta)

        self.token_norm = nn.LayerNorm(d_model)
        self.token_ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout * 0.5, batch_first=True)
        self.attn_drop = nn.Dropout(dropout * 0.5)
        self.sa_ffn_norm = nn.LayerNorm(d_model)
        self.sa_ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout * 0.5),
        )

        # Ilse et al. gated attention pooling
        self.gate_v = nn.Linear(d_model, d_model // 2)
        self.gate_u = nn.Linear(d_model, d_model // 2)
        self.gate_w = nn.Linear(d_model // 2, 1)

        pooled_dim = d_model * 5
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 10),
        )

    def forward(
        self,
        tokens_734: torch.Tensor,
        mask: torch.Tensor,
        clean_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            tokens_734: [B, L, 734] concat of (feat_722, logp_10, is_hd1_1, is_black_1)
            mask: [B, L] bool tensor, True for real games
            clean_mask: [B, L] bool tensor, True for real games with HD <= 1
        Returns:
            logits: [B, 10]
        """
        feat = tokens_734[..., : self.feat_dim]
        logp = tokens_734[..., self.feat_dim : self.feat_dim + self.logp_dim].clamp(min=-15.0, max=0.0)
        meta = tokens_734[..., self.feat_dim + self.logp_dim : self.feat_dim + self.logp_dim + self.meta_dim]

        f_emb = self.feat_proj(self.feat_drop(self.feat_norm(feat)))
        l_emb = self.logp_proj(logp)
        m_emb = self.meta_proj(meta)

        x = F.gelu(self.token_norm(torch.cat([f_emb, l_emb, m_emb], dim=-1)))
        x = x + self.token_ffn(x)

        h_norm = self.attn_norm(x)
        attn_out, _ = self.self_attn(h_norm, h_norm, h_norm, key_padding_mask=~mask, need_weights=False)
        x = x + self.attn_drop(attn_out)
        x = x + self.sa_ffn(self.sa_ffn_norm(x))

        m_f = mask.unsqueeze(-1).float()
        x = x * m_f

        # 1. Gated attention pooling
        gate = torch.tanh(self.gate_v(x)) * torch.sigmoid(self.gate_u(x))
        attn_logits = self.gate_w(gate).masked_fill(~mask.unsqueeze(-1), -1e9)
        attn_weights = torch.softmax(attn_logits, dim=1)
        attn_pool = (attn_weights * x).sum(dim=1)

        # 2. Masked mean pooling
        denom = m_f.sum(dim=1).clamp_min(1.0)
        mean_pool = x.sum(dim=1) / denom

        # 3. Masked std pooling (zero-variance safe when count == 1)
        diff = (x - mean_pool.unsqueeze(1)) * m_f
        std_pool = torch.sqrt((diff * diff).sum(dim=1) / denom + 1e-5)

        # 4. Masked max pooling
        max_pool = x.masked_fill(~mask.unsqueeze(-1), -1e4).max(dim=1).values

        # 5. HD<=1 clean-subset mean pooling (smooth fallback to mean_pool if 0 clean games in question)
        cm_f = clean_mask.unsqueeze(-1).float()
        c_cnt = cm_f.sum(dim=1)
        clean_raw = (x * cm_f).sum(dim=1) / c_cnt.clamp_min(1.0)
        clean_mean_pool = torch.where(c_cnt > 0, clean_raw, mean_pool)

        pooled = torch.cat([attn_pool, mean_pool, std_pool, max_pool, clean_mean_pool], dim=-1)
        return self.head(pooled)


def pack_question_bags(
    idx_lists: list[list[int]],
    feat_np: np.ndarray,
    logp_np: np.ndarray,
    hd_np: np.ndarray,
    is_black_np: np.ndarray,
    max_len: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length questions into padded CPU tensors ([N, L, 734], [N, L], [N, L])."""
    n = len(idx_lists)
    tokens = np.zeros((n, max_len, 734), dtype=np.float32)
    mask = np.zeros((n, max_len), dtype=bool)
    clean_mask = np.zeros((n, max_len), dtype=bool)
    for row_i, inds in enumerate(idx_lists):
        m = min(len(inds), max_len)
        sel = inds[:m]
        tokens[row_i, :m, :722] = feat_np[sel].astype(np.float32, copy=False)
        tokens[row_i, :m, 722:732] = logp_np[sel]
        hd_vals = hd_np[sel]
        tokens[row_i, :m, 732] = (hd_vals == 1).astype(np.float32)
        tokens[row_i, :m, 733] = is_black_np[sel].astype(np.float32)
        mask[row_i, :m] = True
        clean_mask[row_i, :m] = hd_vals <= 1
    return torch.from_numpy(tokens), torch.from_numpy(mask), torch.from_numpy(clean_mask)


def pack_bags_from_gpu_pool(
    bag_idx_pad: np.ndarray,
    bag_lens: np.ndarray,
    feat_pool: torch.Tensor,
    logp_pool: torch.Tensor,
    hd_pool: torch.Tensor,
    is_black_pool: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble a batch of padded 734-dim bags directly from in-memory (GPU/CPU) game pools."""
    b, max_len = bag_idx_pad.shape
    dev = feat_pool.device
    idx_t = torch.from_numpy(bag_idx_pad).to(device=dev, dtype=torch.long)
    len_t = torch.from_numpy(bag_lens).to(device=dev, dtype=torch.long).unsqueeze(1)
    ar = torch.arange(max_len, device=dev, dtype=torch.long).unsqueeze(0)
    mask = ar < len_t

    f_b = feat_pool[idx_t].float()
    l_b = logp_pool[idx_t].float()
    hd_b = hd_pool[idx_t]
    is_hd1 = (hd_b == 1).float().unsqueeze(-1)
    is_blk = is_black_pool[idx_t].float().unsqueeze(-1)
    clean_mask = mask & (hd_b <= 1)

    tokens = torch.cat([f_b, l_b, is_hd1, is_blk], dim=-1)
    tokens = tokens * mask.unsqueeze(-1).float()
    return tokens, mask, clean_mask


def sample_player_bags(
    players_list: list[str],
    by_player: dict[str, np.ndarray],
    player_label: dict[str, int],
    bags_per_player: int,
    rng: np.random.Generator,
    max_len: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample variable-length bags (from {5, 10, 15, 20}) without replacement within each bag."""
    total_bags = len(players_list) * bags_per_player
    idx_pad = np.zeros((total_bags, max_len), dtype=np.int64)
    lens = np.zeros(total_bags, dtype=np.int64)
    labels = np.zeros(total_bags, dtype=np.int64)
    qsizes = (5, 10, 15, 20)
    cursor = 0
    for pid in players_list:
        pool = by_player[pid]
        n_g = len(pool)
        lbl = player_label[pid]
        for b in range(bags_per_player):
            qsz = qsizes[int(rng.integers(0, 4))] if bags_per_player != 4 else qsizes[b]
            actual = min(qsz, n_g)
            chosen = pool if n_g == actual else rng.choice(pool, size=actual, replace=False)
            idx_pad[cursor, :actual] = chosen
            lens[cursor] = actual
            labels[cursor] = lbl
            cursor += 1
    return idx_pad, lens, labels


def predict_mil_probs(
    model: ResNetSetAttentionMIL,
    tokens: torch.Tensor,
    mask: torch.Tensor,
    clean_mask: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    probs = []
    with torch.inference_mode():
        for s in range(0, len(tokens), batch_size):
            tb = tokens[s : s + batch_size].to(device=device)
            mb = mask[s : s + batch_size].to(device=device)
            cb = clean_mask[s : s + batch_size].to(device=device)
            logits = model(tb, mb, cb)
            probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    out = np.concatenate(probs, axis=0).astype(np.float32)
    out /= out.sum(axis=1, keepdims=True)
    return out


def apply_temperature(probs: np.ndarray, tau: float) -> np.ndarray:
    """Apply scalar logit temperature scaling q = softmax(log(p) / tau) cleanly preserving row sum = 1."""
    p = np.clip(probs.astype(np.float64, copy=False), 1e-12, 1.0)
    scaled = np.log(p) / float(tau)
    scaled -= scaled.max(axis=1, keepdims=True)
    q = np.exp(scaled)
    q /= q.sum(axis=1, keepdims=True)
    return q.astype(np.float32)


def fit_oob_temperature(
    probs: np.ndarray,
    targets: np.ndarray,
    tau_min: float = 0.50,
    tau_max: float = 2.00,
) -> tuple[float, dict]:
    """Fit scalar calibration temperature tau on pooled Folds 0-6 OOB probabilities minimizing OOB NLL."""
    p = np.clip(probs.astype(np.float64, copy=False), 1e-12, 1.0)
    log_p = np.log(p)
    row_idx = np.arange(len(targets))
    y = np.asarray(targets, dtype=np.int64)

    def nll_at(tau: float) -> float:
        scaled = log_p / tau
        m = scaled.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(scaled - m).sum(axis=1))
        return float(np.mean(lse - scaled[row_idx, y]))

    grid = np.linspace(tau_min, tau_max, 151)
    losses = [nll_at(float(t)) for t in grid]
    best_i = int(np.argmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1, f2 = nll_at(x1), nll_at(x2)
    for _ in range(36):
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = nll_at(x1)
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = nll_at(x2)
    tau_best = float(0.5 * (lo + hi))
    nll_best = nll_at(tau_best)
    nll_raw = nll_at(1.0)
    if nll_raw <= nll_best + 1e-12:
        tau_best = 1.0
        nll_best = nll_raw

    q_cal = apply_temperature(p, tau_best)
    raw_reward = float(rewards(p.astype(np.float32), y).mean())
    cal_reward = float(rewards(q_cal, y).mean())
    stats = {
        "tau": float(tau_best),
        "oob_bags": int(len(y)),
        "oob_raw_nll": float(nll_raw),
        "oob_cal_nll": float(nll_best),
        "oob_raw_reward": raw_reward,
        "oob_cal_reward": cal_reward,
    }
    return tau_best, stats


def update_setmil_ema(
    mil_ema: ResNetSetAttentionMIL,
    mil_model: ResNetSetAttentionMIL,
    decay: float,
    blend: bool,
) -> None:
    """Sync directly before ema_start_epoch, then track EMA weights/buffers."""
    with torch.no_grad():
        if blend:
            for ep, p in zip(mil_ema.parameters(), mil_model.parameters()):
                ep.mul_(decay).add_(p, alpha=1.0 - decay)
        else:
            for ep, p in zip(mil_ema.parameters(), mil_model.parameters()):
                ep.copy_(p)
        for eb, b in zip(mil_ema.buffers(), mil_model.buffers()):
            eb.copy_(b)


def train_stage2_setmil(
    args: argparse.Namespace,
    s2_data: dict,
    device: torch.device,
) -> dict:
    logging.info(
        "=== STAGE 2B: Training %d-Seed Bagged ResNet-SetAttention-MIL (734-dim, EMA=%.3f from ep>=%d) ===",
        len(SEEDS10),
        args.mil_ema_decay,
        args.mil_ema_start_epoch,
    )
    t0 = time.perf_counter()

    train_pids = s2_data["train_pids"]
    train_labels = s2_data["train_labels"]
    by_player_list: dict[str, list[int]] = defaultdict(list)
    player_label: dict[str, int] = {}
    for i, pid in enumerate(train_pids):
        by_player_list[pid].append(i)
        player_label[pid] = int(train_labels[i])
    by_player = {pid: np.asarray(ix, dtype=np.int64) for pid, ix in by_player_list.items()}
    unique_players = sorted(by_player.keys())

    # Canonical Folds 0-6 player bags (4 per player covering {5, 10, 15, 20}) used strictly per-seed OOB
    canon_rng = np.random.default_rng(args.seed + 777)
    canon_idx, canon_lens, canon_y = sample_player_bags(
        unique_players, by_player, player_label, bags_per_player=4, rng=canon_rng, max_len=20
    )
    canon_pids = np.repeat(np.asarray(unique_players), 4)
    oob_prob_sum = np.zeros((len(canon_y), 10), dtype=np.float64)
    oob_prob_cnt = np.zeros(len(canon_y), dtype=np.int32)

    # Try keeping extracted Fold 0-6 pool on GPU (~235 MB) for millisecond bag assembly; fallback to CPU
    pool_device = device
    try:
        feat_pool = torch.from_numpy(s2_data["train_feat"]).to(device=pool_device)
        logp_pool = torch.from_numpy(s2_data["train_logp"]).to(device=pool_device)
        hd_pool = torch.from_numpy(s2_data["train_hd"]).to(device=pool_device)
        blk_pool = torch.from_numpy(s2_data["train_is_black"]).to(device=pool_device)
    except Exception:
        pool_device = torch.device("cpu")
        feat_pool = torch.from_numpy(s2_data["train_feat"])
        logp_pool = torch.from_numpy(s2_data["train_logp"])
        hd_pool = torch.from_numpy(s2_data["train_hd"])
        blk_pool = torch.from_numpy(s2_data["train_is_black"])

    # Pre-pack fixed inference bags for Fold 7, Fold 8, and Official Test (CPU tensors)
    f7_tok, f7_m, f7_cm = pack_question_bags(
        s2_data["eval_groups"]["fold7"]["idx_lists"],
        s2_data["fold7_feat"],
        s2_data["fold7_logp"],
        s2_data["fold7_hd"],
        s2_data["fold7_is_black"],
    )
    f8_tok, f8_m, f8_cm = pack_question_bags(
        s2_data["eval_groups"]["fold8"]["idx_lists"],
        s2_data["fold8_feat"],
        s2_data["fold8_logp"],
        s2_data["fold8_hd"],
        s2_data["fold8_is_black"],
    )
    ft_tok, ft_m, ft_cm = pack_question_bags(
        s2_data["eval_groups"]["test"]["idx_lists"],
        s2_data["test_feat"],
        s2_data["test_logp"],
        s2_data["test_hd"],
        s2_data["test_is_black"],
    )
    y7_q = np.asarray(s2_data["eval_groups"]["fold7"]["labels"], dtype=np.int64)

    seed_p7, seed_p8, seed_pt = [], [], []
    seed_logs = []
    mil_ckpt_dir = args.run_dir / "setmil_checkpoints"
    mil_ckpt_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, seed in enumerate(SEEDS10):
        s_start = time.perf_counter()
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.default_rng(seed)

        boot_players = list(rng.choice(unique_players, size=len(unique_players), replace=True))
        boot_set = set(boot_players)
        oob_players = [p for p in unique_players if p not in boot_set]
        strict_unseen = True
        if not oob_players:
            strict_unseen = False
            oob_players = unique_players[: max(1, len(unique_players) // 5)]

        oob_mask = np.isin(canon_pids, list(oob_players))
        oob_rows = np.flatnonzero(oob_mask)
        oob_idx = canon_idx[oob_rows]
        oob_lens = canon_lens[oob_rows]
        oob_y = canon_y[oob_rows]

        mil_model = ResNetSetAttentionMIL(
            feat_dim=722, logp_dim=10, meta_dim=2, d_model=args.mil_dim, nhead=4, dropout=args.mil_dropout
        ).to(device)
        mil_ema = copy.deepcopy(mil_model).eval()
        for p in mil_ema.parameters():
            p.requires_grad_(False)

        optimizer = torch.optim.AdamW(mil_model.parameters(), lr=args.mil_lr, weight_decay=args.mil_weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.mil_epochs, eta_min=2e-5)
        criterion = OrdinalEMDUnimodalLoss(
            ce_weight=0.5, kl_weight=0.75, emd_weight=2.0, rew_weight=1.0, sigma=args.sigma
        ).to(device)

        best_oob_reward = -1.0
        best_state = None
        best_oob_probs = None
        best_epoch = 0

        for epoch in range(1, args.mil_epochs + 1):
            mil_model.train()
            blend_ema = epoch >= args.mil_ema_start_epoch
            tr_idx, tr_lens, tr_y = sample_player_bags(
                boot_players, by_player, player_label, bags_per_player=args.mil_bags_per_player, rng=rng, max_len=20
            )
            perm = rng.permutation(len(tr_y))
            for bstart in range(0, len(perm), args.mil_batch_size):
                sel = perm[bstart : bstart + args.mil_batch_size]
                tok, mk, cmk = pack_bags_from_gpu_pool(
                    tr_idx[sel], tr_lens[sel], feat_pool, logp_pool, hd_pool, blk_pool
                )
                tok = tok.to(device=device)
                mk = mk.to(device=device)
                cmk = cmk.to(device=device)
                yb = torch.from_numpy(tr_y[sel]).to(device=device, dtype=torch.long)

                optimizer.zero_grad(set_to_none=True)
                logits = mil_model(tok, mk, cmk)
                loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mil_model.parameters(), args.grad_clip)
                optimizer.step()
                update_setmil_ema(mil_ema, mil_model, args.mil_ema_decay, blend=blend_ema)
            scheduler.step()

            # Evaluate EMA weights strictly on Folds 0-6 Out-Of-Bag players for checkpoint selection
            mil_ema.eval()
            oob_probs = []
            with torch.inference_mode():
                for ostart in range(0, len(oob_y), 512):
                    oend = min(ostart + 512, len(oob_y))
                    tok, mk, cmk = pack_bags_from_gpu_pool(
                        oob_idx[ostart:oend], oob_lens[ostart:oend], feat_pool, logp_pool, hd_pool, blk_pool
                    )
                    logits = mil_ema(tok.to(device=device), mk.to(device=device), cmk.to(device=device))
                    oob_probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            oob_p = np.concatenate(oob_probs, axis=0)
            oob_reward = float(rewards(oob_p, oob_y).mean())
            if oob_reward > best_oob_reward:
                best_oob_reward = oob_reward
                best_epoch = epoch
                best_oob_probs = oob_p
                best_state = {k: v.detach().cpu().clone() for k, v in mil_ema.state_dict().items()}

        assert best_state is not None and best_oob_probs is not None
        if strict_unseen:
            oob_prob_sum[oob_rows] += best_oob_probs
            oob_prob_cnt[oob_rows] += 1

        mil_ema.load_state_dict(best_state)
        torch.save(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_oob_reward": best_oob_reward,
                "ema_decay": args.mil_ema_decay,
                "state_dict": best_state,
            },
            mil_ckpt_dir / f"setmil_seed_{seed}.pth",
        )

        p7_s = predict_mil_probs(mil_ema, f7_tok, f7_m, f7_cm, device)
        p8_s = predict_mil_probs(mil_ema, f8_tok, f8_m, f8_cm, device)
        pt_s = predict_mil_probs(mil_ema, ft_tok, ft_m, ft_cm, device)
        seed_p7.append(p7_s)
        seed_p8.append(p8_s)
        seed_pt.append(pt_s)

        f7_s_reward = float(rewards(p7_s, y7_q).mean())
        seed_logs.append(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "fold0_6_oob_players": len(oob_players),
                "fold0_6_oob_reward": best_oob_reward,
                "fold7_reward": f7_s_reward,
                "seconds": time.perf_counter() - s_start,
            }
        )
        logging.info(
            "SETMIL seed %d (%d/%d): best_ep=%d F0-6_OOB=%.6f Fold7=%.6f (%.1fs)",
            seed,
            s_idx + 1,
            len(SEEDS10),
            best_epoch,
            best_oob_reward,
            f7_s_reward,
            seed_logs[-1]["seconds"],
        )

    p7_raw = np.mean(seed_p7, axis=0).astype(np.float32)
    p8_raw = np.mean(seed_p8, axis=0).astype(np.float32)
    pt_raw = np.mean(seed_pt, axis=0).astype(np.float32)
    for arr in (p7_raw, p8_raw, pt_raw):
        arr /= arr.sum(axis=1, keepdims=True)
    raw_fold7_reward = float(rewards(p7_raw, y7_q).mean())

    valid_oob = oob_prob_cnt > 0
    if valid_oob.any():
        oob_pooled = oob_prob_sum[valid_oob] / oob_prob_cnt[valid_oob, None]
        oob_pooled /= oob_pooled.sum(axis=1, keepdims=True)
        tau_fit, oob_cal_stats = fit_oob_temperature(oob_pooled, canon_y[valid_oob])
        covered_players = int(len(set(canon_pids[valid_oob])))
    else:
        tau_fit = 1.0
        covered_players = 0
        oob_cal_stats = {"tau": 1.0, "oob_bags": 0}
    oob_cal_stats["oob_covered_players"] = covered_players
    oob_cal_stats["total_fold0_6_players"] = len(unique_players)

    applied_tau = tau_fit if args.calibrate_oob_temp else 1.0
    if args.calibrate_oob_temp and abs(applied_tau - 1.0) > 1e-6:
        p7_mil = apply_temperature(p7_raw, applied_tau)
        p8_mil = apply_temperature(p8_raw, applied_tau)
        pt_mil = apply_temperature(pt_raw, applied_tau)
    else:
        p7_mil, p8_mil, pt_mil = p7_raw, p8_raw, pt_raw

    cal_fold7_reward = float(rewards(p7_mil, y7_q).mean())
    logging.info(
        "SETMIL %d-seed ensemble Fold-7 raw=%.6f calibrated(tau=%.4f)=%.6f | F0-6 OOB NLL: %.5f->%.5f (%d/%d players, %.1fs)",
        len(SEEDS10),
        raw_fold7_reward,
        applied_tau,
        cal_fold7_reward,
        oob_cal_stats.get("oob_raw_nll", float("nan")),
        oob_cal_stats.get("oob_cal_nll", float("nan")),
        covered_players,
        len(unique_players),
        time.perf_counter() - t0,
    )
    return {
        "fold7_probs": p7_mil,
        "fold8_probs": p8_mil,
        "test_probs": pt_mil,
        "raw_fold7_probs": p7_raw,
        "seed_logs": seed_logs,
        "raw_fold7_reward": raw_fold7_reward,
        "cal_fold7_reward": cal_fold7_reward,
        "fold7_reward": cal_fold7_reward,
        "applied_tau": applied_tau,
        "oob_calibration": oob_cal_stats,
        "runtime_seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Stage 3: Contract Emission & Reloaded Self-Verification
# ---------------------------------------------------------------------------

def sumlog_aggregate_probs(idx_lists: list[list[int]], game_logp: np.ndarray) -> np.ndarray:
    out = []
    for inds in idx_lists:
        agg = game_logp[inds].sum(axis=0).astype(np.float64)
        agg -= agg.max()
        p = np.exp(agg)
        p /= p.sum()
        out.append(p.astype(np.float32))
    return np.asarray(out, dtype=np.float32)


def paired_bootstrap_ci(r_new: np.ndarray, r_ref: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    diff = r_new - r_ref
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(diff, size=len(diff), replace=True))) for _ in range(n_boot)]
    return {
        "mean_delta": float(np.mean(diff)),
        "ci_95_low": float(np.percentile(boots, 2.5)),
        "ci_95_high": float(np.percentile(boots, 97.5)),
    }


def emit_and_verify_contract(
    contract_name: str,
    out_dir: Path,
    p7: np.ndarray,
    p8: np.ndarray,
    pt: np.ndarray,
    ref_alignment: dict[str, dict],
    fold7_truth_json: Path,
    shared_fold7_labels: np.ndarray,
    reported_reward: float,
    extra_manifest: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    q7 = ref_alignment["fold7"]["ids"]
    q8 = ref_alignment["fold8"]["ids"]
    qt = ref_alignment["test"]["ids"]

    save_npy_atomic(out_dir / "fold7_probs.npy", p7.astype(np.float32))
    write_ids_csv(out_dir / "fold7_ids.csv", q7)
    save_npy_atomic(out_dir / "fold8_probs.npy", p8.astype(np.float32))
    write_ids_csv(out_dir / "fold8_ids.csv", q8)
    save_npy_atomic(out_dir / "test_probs.npy", pt.astype(np.float32))
    write_ids_csv(out_dir / "test_ids.csv", qt)

    # Strict disk-reloaded verification
    reloaded = {}
    max_err = 0.0
    for split, expected_ids in (("fold7", q7), ("fold8", q8), ("test", qt)):
        r_ids = read_ids_csv(out_dir / f"{split}_ids.csv")
        if r_ids != expected_ids or sha_ids(r_ids) != ref_alignment[split]["sha256"]:
            raise AssertionError(f"{contract_name}/{split}: reloaded IDs mismatch reference contract")
        arr = np.load(out_dir / f"{split}_probs.npy", allow_pickle=False)
        if arr.shape != (len(expected_ids), 10) or not np.isfinite(arr).all() or np.any(arr < 0):
            raise AssertionError(f"{contract_name}/{split}: invalid shape or non-finite/negative probs {arr.shape}")
        row_err = float(np.max(np.abs(arr.sum(axis=1) - 1.0)))
        if row_err > 1e-5:
            raise AssertionError(f"{contract_name}/{split}: max row-sum error {row_err} > 1e-5")
        max_err = max(max_err, row_err)
        reloaded[split] = arr

    truth_map = json.loads(fold7_truth_json.read_text(encoding="utf-8-sig"))
    truth_labels = np.asarray([RANKS.index(truth_map[q]["rank"]) for q in q7], dtype=np.int64)
    if not np.array_equal(truth_labels, shared_fold7_labels):
        raise AssertionError("shared_fold7_v1 labels disagree with _shared_t2_fold7_questions.json.truth.json")

    r_reloaded = rewards(reloaded["fold7"], truth_labels)
    reward_reloaded = float(r_reloaded.mean())
    if not np.isclose(reward_reloaded, reported_reward, rtol=0.0, atol=1e-12):
        raise AssertionError(f"{contract_name}: reloaded reward {reward_reloaded} != reported {reported_reward}")

    exact_reloaded = float((r_reloaded == 1.0).mean())
    within1_reloaded = float((r_reloaded > 0.0).mean())

    manifest = {
        "name": contract_name,
        "rank_columns": list(RANKS),
        "fold7_shape": list(reloaded["fold7"].shape),
        "fold8_shape": list(reloaded["fold8"].shape),
        "test_shape": list(reloaded["test"].shape),
        "fold7_ids_sha256": ref_alignment["fold7"]["sha256"],
        "fold8_ids_sha256": ref_alignment["fold8"]["sha256"],
        "test_ids_sha256": ref_alignment["test"]["sha256"],
        "max_row_sum_error": max_err,
        "fold7_reward_reported": reported_reward,
        "fold7_reward_reloaded": reward_reloaded,
        "fold7_exact_rate_reloaded": exact_reloaded,
        "fold7_within1_rate_reloaded": within1_reloaded,
        "fold7_self_check_pass": True,
        "fold8_truth_read": False,
        "fold8_tuned_or_scored": False,
        "fold9_read_or_featurized": 0,
        **extra_manifest,
    }
    (out_dir / "contract_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    logging.info(
        "Emitted & verified contract %s -> %s (fold7_reward_reloaded=%.6f, exact=%.4f, within1=%.4f, max_sum_err=%.2e)",
        contract_name,
        out_dir,
        reward_reloaded,
        exact_reloaded,
        within1_reloaded,
        max_err,
    )
    return manifest


# ---------------------------------------------------------------------------
# Fast CPU Smoke Test (<= 2s)
# ---------------------------------------------------------------------------

def run_smoke_cpu(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Verify real ID & SHA-256 alignment across RESNET-E4-SUMLOG and feature caches (< 0.1s)
    alignment = verify_id_alignment(args.ref_contract_dir, args.fold7_cache, args.cache_dir)

    # 1b. Verify HD/color parsers, SGF prefix stripper, and player-stratified bag samplers
    assert parse_hd("(;SZ[19]HD[1];B[dd])") == 1 and parse_hd("(;SZ[19]HD[0];B[dd])") == 0
    assert parse_is_black("B") == 1 and parse_is_black("W") == 0
    assert strip_sgf_prefix("(;SZ[19]HD[3];B[dd];W[pp])") == "B[dd];W[pp])"
    syn_meta = [{"player_id": f"p{i // 40}"} for i in range(200)]
    syn_sel = select_player_stratified_indices(syn_meta, max_games_per_player=10, max_train_extract=50, seed=7)
    assert len(syn_sel) == 50 and len({syn_meta[i]["player_id"] for i in syn_sel}) == 5
    by_p = {f"p{k}": np.arange(k * 20, (k + 1) * 20, dtype=np.int64) for k in range(4)}
    p_lbl = {f"p{k}": k for k in range(4)}
    b_idx, b_len, b_y = sample_player_bags(list(by_p), by_p, p_lbl, bags_per_player=4, rng=np.random.default_rng(7))
    assert b_idx.shape == (16, 20) and set(b_len.tolist()) == {5, 10, 15, 20}
    f_pool = torch.randn(80, 722)
    l_pool = torch.log_softmax(torch.randn(80, 10), dim=1)
    h_pool = torch.randint(0, 3, (80,), dtype=torch.uint8)
    k_pool = torch.randint(0, 2, (80,), dtype=torch.uint8)
    btok, bmask, bcm = pack_bags_from_gpu_pool(b_idx, b_len, f_pool, l_pool, h_pool, k_pool)
    assert btok.shape == (16, 20, 734) and bmask.shape == (16, 20) and bcm.shape == (16, 20)

    # 2. Verify GoRankResNet(500 -> 502) zero-init expansion equivalence & D4 meta-plane invariance
    model_500 = GoRankResNet(in_channels=500).eval()
    x_dummy = torch.randint(0, 2, (4, 500, 19, 19), dtype=torch.uint8)
    x_f = sample_d4_fast(x_dummy).float()
    blk_t = torch.tensor([1.0, 0.0, 1.0, 0.0])
    hd1_t = torch.tensor([1.0, 0.0, 0.0, 1.0])

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # 2a. Zero-init ckpt load check
        syn_ckpt = td_path / "syn_500.pth"
        torch.save({"model_state_dict": model_500.state_dict()}, syn_ckpt)
        model, in_ch, linfo = load_resnet_with_optional_meta_planes(syn_ckpt, add_meta_planes=True, prefer_ema=False)
        assert in_ch == 502 and linfo["zero_init_expanded"] is True
        assert torch.all(model.conv_in.weight[:, 500:502] == 0.0)
        model.eval()

        x_502 = append_meta_planes(x_f, blk_t, hd1_t)
        assert torch.allclose(d4_view(x_502, 5), append_meta_planes(d4_view(x_f, 5), blk_t, hd1_t), atol=0.0)
        feat_500, logits_500 = forward_features_and_logits(model_500, x_f)
        feat, logits = forward_features_and_logits(model, x_502)
        logits_ref = model(x_502)
        assert feat.shape == (4, 722) and logits.shape == (4, 10)
        assert torch.allclose(logits, logits_ref, atol=1e-6), "Hook logits diverge from GoRankResNet.forward"
        assert torch.allclose(feat, feat_500, atol=1e-5), "Zero-init 502-ch features diverge from 500-ch baseline"
        assert torch.allclose(logits, logits_500, atol=1e-5), "Zero-init 502-ch logits diverge from 500-ch baseline"

        # 2b. Tiny synthetic IndexedShardDataset + FilteredShardLocalSampler HD<=1 exclusion check
        mock_cache = td_path / "mock_cache"
        (mock_cache / "train_folds_0_6").mkdir(parents=True)
        x_sh = np.zeros((10, 500, 19, 19), dtype=np.uint8)
        y_sh = np.arange(10, dtype=np.int64)
        np.save(mock_cache / "train_folds_0_6" / "s0_x.npy", x_sh)
        np.save(mock_cache / "train_folds_0_6" / "s0_y.npy", y_sh)
        (mock_cache / "cache_manifest.json").write_text(
            json.dumps(
                {
                    "fold9_sgfs_read_or_featurized": 0,
                    "shards": {"train_folds_0_6": {"shards": [{"features": "s0_x.npy", "labels": "s0_y.npy", "count": 10}]}},
                }
            ),
            encoding="utf-8",
        )
        hd_sh = np.array([0, 1, 2, 0, 1, 3, 0, 1, 0, 2], dtype=np.uint8)
        blk_sh = np.array([1, 0, 1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
        ds_mock = IndexedShardDataset(mock_cache, blk_sh, hd_sh)
        samp_mock = FilteredShardLocalSampler(ds_mock, allowed_mask=(hd_sh <= 1), seed=7)
        picked = list(samp_mock)
        assert len(picked) == 7 and all(hd_sh[idx] <= 1 for idx in picked)

    # 3. Verify OrdinalEMDUnimodalLoss forward & finite backward on 502-ch GoRankResNet
    criterion = OrdinalEMDUnimodalLoss(ce_weight=0.5, kl_weight=0.75, emd_weight=2.0, rew_weight=1.0, sigma=0.70)
    model.train()
    feat_tr, logits_tr = forward_features_and_logits(model, x_502)
    assert feat_tr.shape == (4, 722)
    y_dummy = torch.tensor([0, 3, 6, 9], dtype=torch.long)
    loss = criterion(logits_tr, y_dummy)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    assert model.conv_in.weight.grad is not None and torch.isfinite(model.conv_in.weight.grad).all()
    assert model.conv_in.weight.grad[:, 500:502].abs().sum() > 0, "Zero-init meta planes failed to receive gradient"
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.fc.parameters())
    assert grad_ok, "Missing or non-finite gradients on GoRankResNet.fc"

    # 4. Verify ResNetSetAttentionMIL (734-dim) variable lengths (5, 10, 15, 20), zero-clean fallback, EMA, and OOB tau
    mil = ResNetSetAttentionMIL(feat_dim=722, logp_dim=10, meta_dim=2, d_model=args.mil_dim, nhead=4, dropout=args.mil_dropout)
    mil_ema = copy.deepcopy(mil).eval()
    mil.train()
    tokens = torch.randn(4, 20, 734)
    lengths = [5, 10, 15, 20]
    mask = torch.zeros(4, 20, dtype=torch.bool)
    clean_mask = torch.zeros(4, 20, dtype=torch.bool)
    for i, ln in enumerate(lengths):
        mask[i, :ln] = True
        if i != 1:  # Case i == 1 intentionally has ZERO clean HD<=1 games to verify fallback
            clean_mask[i, :ln] = True
    mil_logits = mil(tokens, mask, clean_mask)
    assert mil_logits.shape == (4, 10), f"Unexpected SetMIL logits shape {mil_logits.shape}"
    mil_loss = criterion(mil_logits, y_dummy)
    assert torch.isfinite(mil_loss), f"Non-finite SetMIL loss: {mil_loss}"
    mil_loss.backward()
    with torch.no_grad():
        for p in mil.parameters():
            if p.grad is not None:
                p.add_(-1e-2 * p.grad)
    update_setmil_ema(mil_ema, mil, args.mil_ema_decay, blend=True)

    # Check permutation invariance in eval mode
    mil.eval()
    perm = torch.randperm(5)
    with torch.inference_mode():
        out_a = mil(tokens[:1, :5], mask[:1, :5], clean_mask[:1, :5])
        out_b = mil(tokens[:1, :5][:, perm], mask[:1, :5][:, perm], clean_mask[:1, :5][:, perm])
    assert torch.allclose(out_a, out_b, atol=1e-5), f"SetMIL not permutation invariant: diff={(out_a-out_b).abs().max()}"

    # Check fit_oob_temperature on synthetic overconfident predictions (tau > 1 should lower NLL)
    syn_logits = np.zeros((200, 10), dtype=np.float64)
    syn_y = np.arange(200) % 10
    syn_logits[np.arange(200), syn_y] = 2.0
    syn_logits[np.arange(200), (syn_y + 1) % 10] = 0.8
    # Flip 35% labels to make logits overconfident
    syn_y[:70] = (syn_y[:70] + 1) % 10
    syn_logits -= syn_logits.max(axis=1, keepdims=True)
    syn_probs = np.exp(syn_logits)
    syn_probs /= syn_probs.sum(axis=1, keepdims=True)
    tau_syn, tau_info = fit_oob_temperature(syn_probs, syn_y)
    assert tau_info["oob_cal_nll"] <= tau_info["oob_raw_nll"] + 1e-9

    # 5. Verify synthetic contract emit & disk-reload check inside a temp dir
    with tempfile.TemporaryDirectory() as td:
        tmp_out = Path(td) / "SYNTH-CONTRACT"
        p7_syn = np.full((1148, 10), 0.1, dtype=np.float32)
        p8_syn = np.full((400, 10), 0.1, dtype=np.float32)
        pt_syn = np.full((800, 10), 0.1, dtype=np.float32)
        q7 = alignment["fold7"]["ids"]
        truth_map = json.loads(FOLD7_TRUTH_JSON.read_text(encoding="utf-8-sig"))
        y7_true = np.asarray([RANKS.index(truth_map[q]["rank"]) for q in q7], dtype=np.int64)
        rep = float(rewards(p7_syn, y7_true).mean())
        emit_and_verify_contract(
            "SMOKE-SYNTH",
            tmp_out,
            p7_syn,
            p8_syn,
            pt_syn,
            alignment,
            FOLD7_TRUTH_JSON,
            y7_true,
            rep,
            {"smoke_cpu": True},
        )

    elapsed = time.perf_counter() - t0
    summary = {
        "smoke_cpu_pass": True,
        "elapsed_seconds": round(elapsed, 3),
        "model_in_channels": in_ch,
        "setmil_token_dim": 734,
        "setmil_seeds": len(SEEDS10),
        "penultimate_shape": list(feat.shape),
        "resnet_logits_shape": list(logits.shape),
        "setmil_logits_shape": list(mil_logits.shape),
        "permutation_invariance_max_diff": float((out_a - out_b).abs().max()),
        "synthetic_oob_tau": round(tau_syn, 4),
        "id_alignment": {
            k: {"count": v["count"], "sha256_prefix": v["sha256"][:8]} for k, v in alignment.items()
        },
        "fold8_truth_read": False,
        "fold9_read_or_featurized": 0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------------------
# CLI & Full Pipeline Entrypoint
# ---------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="GoRankResNet Ordinal Fine-Tuning + SetAttention MIL Pipeline")
    ap.add_argument("--smoke-cpu", action="store_true", help="Run <=2s CPU shape/loss/SetMIL/ID-alignment smoke test.")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--fold7-cache", type=Path, default=DEFAULT_FOLD7_CACHE)
    ap.add_argument("--ref-contract-dir", type=Path, default=DEFAULT_REF_CONTRACT)
    ap.add_argument("--resume-checkpoint", type=Path, default=DEFAULT_RESUME_CKPT)
    ap.add_argument("--stage1-checkpoint", type=Path, default=None, help="Skip Stage 1 and use an existing checkpoint.")
    ap.add_argument("--reuse-stage1", action="store_true", help="Reuse run_dir/best_stage1_tta.pth if already complete.")
    ap.add_argument("--reuse-stage2-cache", action="store_true", help="Reuse extracted penultimate features if present.")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-probs-dir", type=Path, default=DEFAULT_OUT_PROBS_DIR)
    ap.add_argument("--hd-cache-dir", type=Path, default=DEFAULT_HD_CACHE_DIR)

    # Stage 1 hyperparameters
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sampler", choices=("shardlocal", "shuffle"), default="shardlocal")
    ap.add_argument("--filter-clean-hd", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--add-meta-planes", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--eta-min", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--grad-clip", type=float, default=1.5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--sigma", type=float, default=0.70)
    ap.add_argument("--max-stage1-steps", type=int, default=0, help="Optional cap on Stage 1 steps for debug.")

    # Stage 2 hyperparameters
    ap.add_argument("--max-games-per-player", type=int, default=35)
    ap.add_argument("--max-train-extract", type=int, default=165000)
    ap.add_argument("--mil-dim", type=int, default=256)
    ap.add_argument("--mil-dropout", type=float, default=0.25)
    ap.add_argument("--mil-epochs", type=int, default=24)
    ap.add_argument("--mil-batch-size", type=int, default=128)
    ap.add_argument("--mil-bags-per-player", type=int, default=3)
    ap.add_argument("--mil-lr", type=float, default=6e-4)
    ap.add_argument("--mil-weight-decay", type=float, default=3e-4)
    ap.add_argument("--mil-ema-decay", type=float, default=0.99)
    ap.add_argument("--mil-ema-start-epoch", type=int, default=3)
    ap.add_argument("--calibrate-oob-temp", action=argparse.BooleanOptionalAction, default=True)

    ap.add_argument("--seed", type=int, default=20261110)
    return ap


def main() -> int:
    args = build_argparser().parse_args()
    if args.smoke_cpu:
        logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)s | %(message)s")
        return run_smoke_cpu(args)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full Stage 1/2 execution (pass --smoke-cpu for CPU smoke test)")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(args.run_dir / "pipeline.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )

    pipeline_start = time.perf_counter()
    device = torch.device("cuda")
    logging.info("Starting GoRankResNet Ordinal Fine-Tuning + SetMIL Pipeline on %s", torch.cuda.get_device_name(0))

    # 0. Strict ID alignment & Safe HD+Color Metadata Resolution
    alignment = verify_id_alignment(args.ref_contract_dir, args.fold7_cache, args.cache_dir)
    hd_meta = resolve_or_build_safe_hd_metadata(args.cache_dir, args.fold7_cache, args.hd_cache_dir)

    # 1. Stage 1: Fine-tune GoRankResNet with OrdinalEMDUnimodalLoss (+ clean HD filter + [is_black, is_hd1] planes)
    best_stage1_ckpt = run_stage1_finetune(args, hd_meta, device)

    # 2. Stage 2: Extract 8-view D4 TTA eval features & Fold 0-6 stratified 1-view features + Train 10-seed SetMIL
    s2_data = extract_stage2_features(args, best_stage1_ckpt, hd_meta, device)
    mil_res = train_stage2_setmil(args, s2_data, device)

    # 3. Stage 3: Emit & self-verify BOTH contracts into runs/r2_gpu/t2_probs_v2/
    logging.info("=== STAGE 3: Emitting & Verifying Contracts in %s ===", args.out_probs_dir)
    eg = s2_data["eval_groups"]
    y7_q = np.asarray(eg["fold7"]["labels"], dtype=np.int64)

    p7_ord = sumlog_aggregate_probs(eg["fold7"]["idx_lists"], s2_data["fold7_logp"])
    p8_ord = sumlog_aggregate_probs(eg["fold8"]["idx_lists"], s2_data["fold8_logp"])
    pt_ord = sumlog_aggregate_probs(eg["test"]["idx_lists"], s2_data["test_logp"])
    r_ord = rewards(p7_ord, y7_q)
    rep_ord = float(r_ord.mean())

    m_ord = emit_and_verify_contract(
        "RESNET-D4-ORD-TTA",
        args.out_probs_dir / "RESNET-D4-ORD-TTA",
        p7_ord,
        p8_ord,
        pt_ord,
        alignment,
        FOLD7_TRUTH_JSON,
        y7_q,
        rep_ord,
        {
            "source_checkpoint": str(best_stage1_ckpt.resolve()),
            "in_channels": int(s2_data["in_channels"]),
            "filter_clean_hd_stage1": bool(args.filter_clean_hd),
            "add_meta_planes": bool(args.add_meta_planes),
            "aggregation": "SUMLOG",
            "inference": "8_view_d4_tta_mean_logprobs",
            "loss": "OrdinalEMDUnimodalLoss(0.5*CE + 0.75*UnimodalKL(0.70) + 2.0*CDF_EMD^2 + 1.0*NegLogExpReward)",
            "fold8_games_inferred": int(len(s2_data["fold8_logp"])),
            "official_test_games_inferred": int(len(s2_data["test_logp"])),
        },
    )

    r_mil = rewards(mil_res["fold7_probs"], y7_q)
    boot_vs_ord = paired_bootstrap_ci(r_mil, r_ord)
    m_mil = emit_and_verify_contract(
        "RESNET-D4-SETMIL",
        args.out_probs_dir / "RESNET-D4-SETMIL",
        mil_res["fold7_probs"],
        mil_res["fold8_probs"],
        mil_res["test_probs"],
        alignment,
        FOLD7_TRUTH_JSON,
        y7_q,
        mil_res["fold7_reward"],
        {
            "source_checkpoint": str(best_stage1_ckpt.resolve()),
            "in_channels": int(s2_data["in_channels"]),
            "aggregation": f"SetAttentionMIL_{len(SEEDS10)}seed_bagged_ema{args.mil_ema_decay}",
            "feature_recipe": "8view_D4_TTA_penultimate_722 + log_softmax_10 + is_hd1 + is_black -> attn+mean+std+max+clean_mean(HD<=1)",
            "loss": "OrdinalEMDUnimodalLoss(0.5*CE + 0.75*UnimodalKL(0.70) + 2.0*CDF_EMD^2 + 1.0*NegLogExpReward)",
            "seeds": list(SEEDS10),
            "mil_ema_decay": float(args.mil_ema_decay),
            "mil_ema_start_epoch": int(args.mil_ema_start_epoch),
            "calibrate_oob_temp": bool(args.calibrate_oob_temp),
            "oob_temperature": float(mil_res["applied_tau"]),
            "oob_calibration": mil_res["oob_calibration"],
            "raw_fold7_reward": float(mil_res["raw_fold7_reward"]),
            "cal_fold7_reward": float(mil_res["cal_fold7_reward"]),
            "seed_logs": mil_res["seed_logs"],
            "paired_bootstrap_vs_ord_tta": boot_vs_ord,
            "fold8_games_inferred": int(len(s2_data["fold8_logp"])),
            "official_test_games_inferred": int(len(s2_data["test_logp"])),
        },
    )

    summary = {
        "pipeline_seconds": time.perf_counter() - pipeline_start,
        "best_stage1_checkpoint": str(best_stage1_ckpt.resolve()),
        "in_channels": int(s2_data["in_channels"]),
        "filter_clean_hd_stage1": bool(args.filter_clean_hd),
        "add_meta_planes": bool(args.add_meta_planes),
        "RESNET-D4-ORD-TTA": {
            "fold7_reward_reloaded": m_ord["fold7_reward_reloaded"],
            "fold7_exact": m_ord["fold7_exact_rate_reloaded"],
            "fold7_within1": m_ord["fold7_within1_rate_reloaded"],
        },
        "RESNET-D4-SETMIL": {
            "raw_fold7_reward": mil_res["raw_fold7_reward"],
            "oob_temperature": mil_res["applied_tau"],
            "fold7_reward_reloaded": m_mil["fold7_reward_reloaded"],
            "fold7_exact": m_mil["fold7_exact_rate_reloaded"],
            "fold7_within1": m_mil["fold7_within1_rate_reloaded"],
            "paired_bootstrap_vs_ord_tta": boot_vs_ord,
        },
        "fold8_truth_read": False,
        "fold9_read_or_featurized": 0,
    }
    (args.run_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logging.info("ALL STAGES COMPLETE: %s", json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
