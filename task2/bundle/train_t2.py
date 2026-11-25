"""T2 training script, based on members/3rskine/code/T-final-refit/e4/train_e4_full.py.

Changes from the e4 full-refit script:
- Hyperparameter defaults come from t2_bundle/config.json (epochs, save_every, k_weight,
  rank_weight, holdout_fold, train_folds). Command-line flags override them.
- Default epochs 20 (was 300), save_every 3 (was 5).
- Fold 7 (holdout_fold) is never trained on; the script refuses to start if it is in train_folds.
- Official data comes from --official-data; external caches from repeated --ext-data (no D: paths).
- Sample weight = K weight x rank (segment) weight.
- best.pth = checkpoint with the lowest training loss; this is the final model.
- Per-epoch log line: epoch, train loss, learning rate, seconds.
- GPU only: raises if CUDA is unavailable.
- Resume: --resume <checkpoint path>; last_checkpoint.pth is written every ckpt-every steps and every epoch.

Input paths by model:
- RESNET-E4: uint8 shard cache (cache_manifest.json). Rank comes from the meta "label"; per-row K is not
  used. Default --sampling question draws question batches via sampler_t2.T2QuestionSampler on kept official rows.
- E5-EGO-SERESNET, HSL-TRUNK-SETMIL, CNN-BILSTM: official SGF text rows via data_adapters.py.
  Needs --sgf-train-dir, --fold-assignment, --split-manifest and --sidecar-csv. K is not in the
  official train CSVs and is supplied by the sidecar (see SIDECAR.md). CNN-BILSTM raises a TODO.

K and rank field definitions and their sources are in SIDECAR.md.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import hashlib
import json
import logging
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.json"
RUN_CONFIG_PATH = HERE / "run_config.json"
sys.path.insert(0, str(HERE))
from models.registry import MODELS, SGF_MODELS, SHARD_CACHE_COMPATIBLE, build_model  # noqa: E402
from sampler_t2 import ExtRankFilteredQuestionSampler, K_WEIGHTS, T2QuestionSampler  # noqa: E402
from data_adapters import (HSL_SET_SIZE, RANKS, read_official_sgf_rows,  # noqa: E402
                           sgf_to_cnn_bilstm_inputs, sgf_to_e5_inputs, sgf_to_hsl_set)
from ext_union import ExtShards, load_ext_shards  # noqa: E402

OFFICIAL_PART_TRAIN = "train_folds_0_6_8_9"  # partition name in the ADR-021 official cache (Folds 0-6, 8, 9)
OFFICIAL_PART_FOLD7 = "tune_fold_7"          # never used for training
SEED = 20261105
RUN_DIR = HERE / "runs" / "T2"
KEEP_INDEX_DEFAULT = HERE / "cache_filter_v2" / "keep_rows_v2.npy"
LOG_DIR = HERE / "logs"
MAX_OPEN_SHARDS = 512


def load_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def load_deadline() -> datetime:
    """Wall-clock stop time from run_config.json (timezone-aware ISO 8601)."""
    raw = json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))["deadline"]
    deadline = datetime.fromisoformat(raw)
    if deadline.tzinfo is None:
        raise ValueError(f"run_config.json deadline must include a timezone offset: {raw}")
    return deadline


def k_weight(k: int, table: dict) -> float:
    return float(table.get(str(k), 1))


def rank_weight(rank: str, table: dict) -> float:
    return float(table.get(str(rank), table.get("default", 1)))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_meta_labels(meta_path: Path) -> np.ndarray:
    """Labels (int 0..9) from a shard *_meta.jsonl file, one JSON object per line, in row order."""
    with meta_path.open("r", encoding="utf-8") as f:
        return np.asarray([int(json.loads(line)["label"]) for line in f if line.strip()], dtype=np.int64)


def meta_name_for(sh: dict) -> str:
    """shard_XXXXXX_x.npy -> shard_XXXXXX_meta.jsonl"""
    feat = sh["features"]
    if not feat.endswith("_x.npy"):
        raise ValueError(f"unexpected feature file name {feat!r}; cannot derive meta file")
    return feat[:-len("_x.npy")] + "_meta.jsonl"


class UnionShardDataset(Dataset):
    """Concatenates shard lists from several cache partitions (uint8 x and int labels).

    sources[0] is the official partition. If keep_global is given, only those official global row ids
    (position in the concatenated shard order, shard_000000 first) are used. Official labels come from
    the *_meta.jsonl "label" field (shard_*_y.npy is only checked against it on the first shard).
    External sources (sources[1:]) are used in full with labels from the manifest labels .npy.
    Per-row K is not stored in the cache; question-level K comes from sampler_t2.T2QuestionSampler.
    """

    SRC_OFFICIAL, SRC_MANIFEST, SRC_EXT = 0, 1, 2

    def __init__(self, sources: list[tuple[Path, str]], keep_global: np.ndarray | None = None,
                 ext_shards: ExtShards | None = None):
        """sources[0] = official partition; sources[1:] = manifest external caches (row mode only).
        ext_shards = shard folder from --ext-shards-dir (all rows, appended after official kept rows)."""
        def manifest_shards(root: Path, part: str) -> list[tuple[Path, dict]]:
            manifest = json.loads((root / "cache_manifest.json").read_text(encoding="utf-8"))
            return [(root / part, sh) for sh in manifest["shards"][part]["shards"]]

        self.off_shards = manifest_shards(*sources[0])
        self.man_shards: list[tuple[Path, dict]] = []
        for root, part in sources[1:]:
            self.man_shards += manifest_shards(root, part)
        self.ext = ext_shards

        off_cnt = np.asarray([int(sh["count"]) for _, sh in self.off_shards], dtype=np.int64)
        off_ends = np.cumsum(off_cnt)
        off_starts = off_ends - off_cnt
        off_total = int(off_ends[-1]) if off_cnt.size else 0

        if keep_global is None:
            keep = np.arange(off_total, dtype=np.int64)
        else:
            keep = np.asarray(keep_global, dtype=np.int64).reshape(-1)
            if keep.size == 0:
                raise ValueError("--keep-index contains no row ids")
            if keep.min() < 0 or keep.max() >= off_total:
                raise ValueError(f"--keep-index ids must be in [0, {off_total}); got [{keep.min()}, {keep.max()}]")
            if np.any(np.diff(keep) <= 0):
                raise ValueError("--keep-index ids must be strictly increasing and unique")
        self.official_rows = int(keep.size)
        off_si = np.searchsorted(off_ends, keep, side="right").astype(np.int64)
        off_loc = keep - off_starts[off_si]

        man_cnt = np.asarray([int(sh["count"]) for _, sh in self.man_shards], dtype=np.int64)
        man_ends = np.cumsum(man_cnt)
        man_starts = man_ends - man_cnt
        man_total = int(man_ends[-1]) if man_cnt.size else 0
        man_g = np.arange(man_total, dtype=np.int64)
        man_si = np.searchsorted(man_ends, man_g, side="right").astype(np.int64)
        man_loc = man_g - man_starts[man_si]
        self.manifest_rows = man_total

        if self.ext is not None:
            ext_si, ext_loc = self.ext.kept_shard, self.ext.kept_local
        else:
            ext_si = np.zeros(0, dtype=np.int64)
            ext_loc = np.zeros(0, dtype=np.int64)
        ext_n = int(ext_si.size)

        self.sample_src = np.concatenate([np.full(self.official_rows, self.SRC_OFFICIAL, dtype=np.int64),
                                          np.full(man_total, self.SRC_MANIFEST, dtype=np.int64),
                                          np.full(ext_n, self.SRC_EXT, dtype=np.int64)])
        self.sample_shard = np.concatenate([off_si, man_si, ext_si]).astype(np.int64)
        self.sample_local = np.concatenate([off_loc, man_loc, ext_loc]).astype(np.int64)
        self.total = int(self.sample_src.size)
        self.ext_rows = ext_n
        self.keep = keep  # official global ids, strictly increasing; dataset index i < official_rows maps to keep[i]
        self.off_total, self.off_starts, self.off_ends = off_total, off_starts, off_ends
        self._arrays: collections.OrderedDict[tuple[int, int], tuple] = collections.OrderedDict()

        if self.off_shards:  # one-time check on the first official shard: shard_*_y.npy must equal meta labels
            d, sh = self.off_shards[0]
            meta = read_meta_labels(d / meta_name_for(sh))
            y0 = np.asarray(np.load(d / sh["labels"], mmap_mode="r", allow_pickle=False), dtype=np.int64)
            if meta.shape[0] != int(sh["count"]) or y0.shape != meta.shape or not np.array_equal(y0, meta):
                raise AssertionError(f"{d / sh['labels']} does not match meta labels in {meta_name_for(sh)}")

    def __len__(self) -> int:
        return self.total

    def _open(self, src: int, si: int):
        """Memory-mapped x and labels of one shard (bounded LRU to avoid FD exhaustion)."""
        key = (src, si)
        if key in self._arrays:
            self._arrays.move_to_end(key)
            return self._arrays[key]
        if src == self.SRC_OFFICIAL:  # official: label from meta jsonl
            d, sh = self.off_shards[si]
            x = np.load(d / sh["features"], mmap_mode="r", allow_pickle=False)
            y = read_meta_labels(d / meta_name_for(sh))
        elif src == self.SRC_MANIFEST:  # manifest external cache: labels .npy
            d, sh = self.man_shards[si]
            x = np.load(d / sh["features"], mmap_mode="r", allow_pickle=False)
            y = np.load(d / sh["labels"], mmap_mode="r", allow_pickle=False)
        else:  # --ext-shards-dir: x and y .npy of the shard
            sh = self.ext.shards[si]
            x = np.load(sh["x"], mmap_mode="r", allow_pickle=False)
            y = np.load(sh["y"], mmap_mode="r", allow_pickle=False)
        self._arrays[key] = (x, y)
        while len(self._arrays) > MAX_OPEN_SHARDS:
            self._arrays.popitem(last=False)
        return self._arrays[key]

    def row(self, index: int) -> tuple[np.ndarray, int]:
        """Uint8 input (copy) and int label of dataset row `index`."""
        x, y = self._open(int(self.sample_src[index]), int(self.sample_shard[index]))
        j = int(self.sample_local[index])
        return np.array(x[j], copy=True), int(y[j])

    def question_meta_rows(self) -> list:
        """Per dataset row (full union index space): {"player_id", "rank"} for T2QuestionSampler.

        Player keys are source-qualified ("off:" / "ext:") so the same string id in two sources never merges.
        Manifest external rows (row mode only) carry no meta here, so they are refused.
        """
        if self.manifest_rows:
            raise ValueError("question sampling does not support --ext-data manifest caches; use --ext-shards-dir")
        off_meta = self.official_meta_rows()
        rows: list = []
        for i in range(self.official_rows):
            r = off_meta[int(self.keep[i])]
            rows.append({"player_id": "off:" + str(r["player_id"]), "rank": r["rank"]})
        if self.ext is not None:
            for m in self.ext.meta:
                rows.append({"player_id": "ext:" + m["player_id"], "rank": m["rank"]})
        if len(rows) != self.total:
            raise AssertionError(f"question meta rows {len(rows)} != dataset rows {self.total}")
        return rows

    def __getitem__(self, index: int):
        # Row-order mode: no per-row K in the cache, so the row weight is 1.0.
        x, label = self.row(index)
        return torch.from_numpy(x), label, 1.0

    def official_meta_rows(self) -> list:
        """Per official global row id: {"player_id", "rank"} for kept rows only (None elsewhere).

        rank is the string RANKS[label] from the meta "label" field; the meta "rank" field must agree.
        Only shards that contain kept rows are read.
        """
        meta: list = [None] * self.off_total
        kept = np.zeros(self.off_total, dtype=bool)
        kept[self.keep] = True
        shard_ids = np.unique(np.searchsorted(self.off_ends, self.keep, side="right"))
        for si in shard_ids.tolist():
            d, sh = self.off_shards[si]
            start = int(self.off_starts[si])
            with (d / meta_name_for(sh)).open("r", encoding="utf-8") as f:
                lines = [ln for ln in f if ln.strip()]
            if len(lines) != int(sh["count"]):
                raise AssertionError(f"{meta_name_for(sh)}: {len(lines)} rows, manifest count {sh['count']}")
            for j, ln in enumerate(lines):
                g = start + j
                if not kept[g]:
                    continue
                rec = json.loads(ln)
                rank = RANKS[int(rec["label"])]
                if rec.get("rank") != rank:
                    raise AssertionError(f"global row {g}: meta rank {rec.get('rank')!r} != label rank {rank!r}")
                meta[g] = {"player_id": rec["player_id"], "rank": rank}
        return meta


_HD_RE = re.compile(r"HD\[(\d+)\]")


class OfficialSGFAndExtDataset(Dataset):
    """On-the-fly SGF -> uint8 (500,19,19) for official rows (HD<2), unioned with precomputed ext shards.

    Drop-in replacement for UnionShardDataset in question sampling mode when building the 185 GB
    official uint8 shard cache upfront is too slow or disk-constrained.
    """

    def __init__(self, sgf_train_dir: Path, fold_assignment: Path, split_manifest: Path,
                 train_folds: list[int], ext_shards: ExtShards | None = None):
        raw_rows = read_official_sgf_rows(sgf_train_dir, fold_assignment, split_manifest, set(train_folds))
        kept = []
        excluded_hd = 0
        for r in raw_rows:
            m = _HD_RE.search(r["sgf"])
            if m and int(m.group(1)) >= 2:
                excluded_hd += 1
                continue
            kept.append((r["sgf"], RANKS.index(r["rank"]), r["player_id"], r["rank"]))
        self.off_rows = kept
        self.excluded_hd = excluded_hd
        self.official_rows = len(kept)
        self.ext = ext_shards
        self.ext_rows = int(ext_shards.n_kept) if ext_shards is not None else 0
        self.manifest_rows = 0
        self.total = self.official_rows + self.ext_rows
        self._parser = None
        self._ext_arrays: collections.OrderedDict[int, tuple] = collections.OrderedDict()

    def __len__(self) -> int:
        return self.total

    def _get_parser(self):
        if self._parser is None:
            cb = str(HERE / "cache_builder")
            if cb not in sys.path:
                sys.path.insert(0, cb)
            from tools.baseline_task2 import SGFParseRankPrediction
            self._parser = SGFParseRankPrediction()
        return self._parser

    def _open_ext(self, si: int):
        if si in self._ext_arrays:
            self._ext_arrays.move_to_end(si)
            return self._ext_arrays[si]
        sh = self.ext.shards[si]
        x = np.load(sh["x"], mmap_mode="r", allow_pickle=False)
        y = np.load(sh["y"], mmap_mode="r", allow_pickle=False)
        self._ext_arrays[si] = (x, y)
        while len(self._ext_arrays) > MAX_OPEN_SHARDS:
            self._ext_arrays.popitem(last=False)
        return self._ext_arrays[si]

    def row(self, index: int) -> tuple[np.ndarray, int]:
        if index < self.official_rows:
            sgf, label, _pid, _rank = self.off_rows[index]
            features, err = self._get_parser().features_from_sgf_content(sgf)
            if err is not None or features is None:
                raise ValueError(f"SGF parse failed at official row {index}: {err}")
            arr = np.asarray(features)
            if arr.dtype != np.uint8:
                arr = arr.astype(np.uint8)
            return arr, int(label)
        ei = index - self.official_rows
        si = int(self.ext.kept_shard[ei])
        loc = int(self.ext.kept_local[ei])
        x, y = self._open_ext(si)
        return np.array(x[loc], copy=True), int(y[loc])

    def question_meta_rows(self) -> list:
        rows = [{"player_id": "off:" + str(r[2]), "rank": r[3]} for r in self.off_rows]
        if self.ext is not None:
            for m in self.ext.meta:
                rows.append({"player_id": "ext:" + m["player_id"], "rank": m["rank"]})
        if len(rows) != self.total:
            raise AssertionError(f"question meta rows {len(rows)} != dataset rows {self.total}")
        return rows

    def __getitem__(self, index: int):
        x, label = self.row(index)
        return torch.from_numpy(x), label, 1.0


class QuestionStepDataset(Dataset):
    """One item = one training step of question-level sampling (batch_size=None in the DataLoader).

    Item `step` draws batch_size questions with T2QuestionSampler, seeded from (epoch, step) so resume
    replays the same batches. Returns (uint8 rows, labels, per-row weight). Per-row weight = the rank weight
    of the question the row belongs to (sampler weight K_weight * rank_weight divided by K_weight).
    """

    def __init__(self, ds: UnionShardDataset, qsampler, epoch: int, steps: int, batch_size: int, seed: int):
        self.ds, self.qsampler = ds, qsampler
        self.epoch, self.steps, self.batch_size, self.seed = int(epoch), int(steps), int(batch_size), int(seed)

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step: int):
        self.qsampler.rng = np.random.default_rng(self.seed + 1000003 * self.epoch + int(step))
        row_ids, _qids, q_weights = self.qsampler.sample_batch(self.batch_size)
        ks = np.asarray(self.qsampler.last_ks, dtype=np.int64)
        ds_idx = np.asarray(row_ids, dtype=np.int64)  # sampler ids are dataset (union) indices
        if ds_idx.size and (ds_idx.min() < 0 or ds_idx.max() >= self.ds.total):
            raise KeyError("sampled row id is outside the dataset")
        pairs = [self.ds.row(int(i)) for i in ds_idx]
        x = torch.from_numpy(np.stack([p[0] for p in pairs]))
        y = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        # K is applied only at sampling (question draw); the loss weight is the rank weight alone.
        rank_w = np.asarray(q_weights, dtype=np.float32) / np.array([K_WEIGHTS[int(k)] for k in ks], dtype=np.float32)
        w = torch.from_numpy(np.repeat(rank_w, ks))
        if w.shape[0] != y.shape[0]:
            raise AssertionError("per-row weight length mismatch")
        return x, y, w


def load_sidecar(path: Path, k_col: str, rank_col: str) -> dict[tuple[str, str], tuple[int, str]]:
    """SIDECAR.md: CSV keyed by (player_id, game_id) with a K column and a rank column."""
    out: dict[tuple[str, str], tuple[int, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            k = int(r[k_col])
            if k not in (5, 10, 15, 20):
                raise ValueError(f"{path}: K must be one of 5, 10, 15, 20; got {k}")
            out[(str(r["player_id"]).strip(), str(r["game_id"]).strip())] = (k, str(r[rank_col]).strip())
    return out


class SGFDataset(Dataset):
    """Rows from data_adapters.read_official_sgf_rows with K attached from the sidecar.

    batch_fn(list_of_rows) -> tuple of float32 tensors for ONE item:
      E5: one game (row); HSL: one player set of HSL_SET_SIZE games (rows of the same player);
      CNN-BILSTM: adapter TODO (raises).
    __getitem__ returns (inputs_tuple, label, weight); weight = K weight x rank weight.
    """

    def __init__(self, rows: list[dict], batch_fn, per_player_sets: bool, seed: int, k_tab: dict, r_tab: dict):
        self.rows = rows
        self.batch_fn = batch_fn
        self.seed = seed
        self.epoch = 0
        self.k_tab, self.r_tab = k_tab, r_tab
        self.groups: list[list[int]] | None = None
        if per_player_sets:
            by: dict[str, list[int]] = {}
            for i, r in enumerate(rows):
                by.setdefault(r["player_id"], []).append(i)
            self.groups = [by[p] for p in sorted(by)]
        self.total = len(self.groups) if self.groups is not None else len(rows)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, index: int):
        if self.groups is None:
            picked = [self.rows[index]]
        else:
            g = self.groups[index]
            rng = np.random.default_rng(self.seed + 1000003 * self.epoch + index)  # fresh 4-game set each epoch
            picked = [self.rows[g[int(j)]] for j in rng.choice(len(g), size=HSL_SET_SIZE, replace=len(g) < HSL_SET_SIZE)]
        first = picked[0]
        inputs = self.batch_fn(picked)
        kw = k_weight(int(first["k"]), self.k_tab) if first.get("k") is not None else 1.0
        w = kw * rank_weight(first["rank"], self.r_tab)
        return inputs, RANKS.index(first["rank"]), float(w)


def build_sgf_dataset(args, train_folds: list[int], k_tab: dict, r_tab: dict) -> SGFDataset:
    if args.sgf_train_dir is None or args.fold_assignment is None or args.split_manifest is None:
        raise ValueError("SGF models need --sgf-train-dir, --fold-assignment and --split-manifest")
    rows = read_official_sgf_rows(args.sgf_train_dir, args.fold_assignment, args.split_manifest, set(train_folds))
    if args.sidecar_csv is not None:
        side = load_sidecar(args.sidecar_csv, args.k_col, args.rank_col)
        missing = 0
        for r in rows:
            hit = side.get((r["player_id"], r["game_id"]))
            if hit is None:
                missing += 1
                continue
            k, rk = hit
            if rk != r["rank"]:
                raise ValueError(f"sidecar rank {rk!r} != file rank {r['rank']!r} for game {r['game_id']}")
            r["k"] = k
        if missing:
            raise ValueError(f"{missing} training rows have no sidecar K/rank entry (see SIDECAR.md)")
    elif args.model not in ("HSL-TRUNK-SETMIL", "E5-EGO-SERESNET"):
        raise ValueError(f"{args.model} needs --sidecar-csv (see SIDECAR.md)")
    if args.model == "E5-EGO-SERESNET":
        return SGFDataset(rows, lambda rs: tuple(sgf_to_e5_inputs(rs[0]["sgf"], rs[0]["color"])),
                          False, SEED, k_tab, r_tab)
    if args.model == "HSL-TRUNK-SETMIL":
        return SGFDataset(rows, lambda rs: tuple(sgf_to_hsl_set([(r["sgf"], r["color"]) for r in rs])),
                          True, SEED, k_tab, r_tab)
    if args.model == "CNN-BILSTM":
        return SGFDataset(rows, lambda rs: tuple(sgf_to_cnn_bilstm_inputs(rs[0]["sgf"], rs[0]["color"])),
                          False, SEED, k_tab, r_tab)
    raise KeyError(args.model)


def _take(x, sl, device):
    """Slice the batch and move it to device. Shard batches are one tensor; SGF batches are tuples."""
    if isinstance(x, (tuple, list)):
        return tuple(t[sl].to(device=device, dtype=torch.float32, non_blocking=True) for t in x)
    return (x[sl].to(device=device, dtype=torch.float32, non_blocking=True),)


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


def batch_loss(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weighted mean softmax cross-entropy."""
    per = F.cross_entropy(logits, y, reduction="none")
    return (per * w).sum() / w.sum().clamp_min(1e-12)


def _cuda_amp_dtype() -> torch.dtype:
    return torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16


def train_effective_batch(model, optimizer, x, y, w, device, max_micro: int | None = None, scaler=None):
    """Effective batch = len(y); halves the micro-batch on CUDA OOM."""
    n = len(y)
    micro = min(n, max_micro) if max_micro else n
    amp_dtype = _cuda_amp_dtype()
    use_scaler = scaler is not None and scaler.is_enabled()
    while micro >= 1:
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        try:
            wsum = float(w.sum())
            for start in range(0, n, micro):
                xb = _take(x, slice(start, start + micro), device)
                yb = y[start:start + micro].to(device=device, dtype=torch.long, non_blocking=True)
                wb = w[start:start + micro].to(device=device, dtype=torch.float32, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(*xb)
                    loss_part = batch_loss(logits.float(), yb, wb)
                # rescale so the summed micro-batch gradients equal the full weighted mean
                scale = float(wb.sum()) / max(wsum, 1e-12)
                scaled_loss = loss_part * scale
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                loss_total += float(loss_part.detach()) * scale
            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            return loss_total, micro
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            optimizer.zero_grad(set_to_none=True)
            xb = yb = logits = loss_part = None
            torch.cuda.empty_cache()
            gc.collect()
            if micro == 1:
                raise
            micro = max(1, micro // 2)
            logging.warning("CUDA OOM; retrying effective batch=%d with microbatch=%d", n, micro)
    raise RuntimeError("Could not fit one sample on the GPU")


def load_init_ckpt(model, path: Path) -> tuple[int, int]:
    """Load weights from a raw state_dict or a {"model_state_dict": ...} checkpoint with strict=False."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    res = model.load_state_dict(sd, strict=False)
    logging.info("init-ckpt %s loaded (strict=False): missing=%d unexpected=%d",
                 path, len(res.missing_keys), len(res.unexpected_keys))
    return len(res.missing_keys), len(res.unexpected_keys)


def check_holdout_meta(ds: "UnionShardDataset", fold: int) -> None:
    """If meta rows carry a "fold" field, every holdout row must be in the holdout fold."""
    for d, sh in ds.off_shards:
        with (d / meta_name_for(sh)).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if "fold" in rec and int(rec["fold"]) != fold:
                        raise AssertionError(f"holdout row in {d} has fold {rec['fold']}, expected {fold}")


def eval_holdout(model, ds, device, batch_size: int) -> float:
    """Mean unweighted cross-entropy over all rows of the holdout dataset (model.eval, no grad)."""
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, drop_last=False)
    total, n = 0.0, 0
    amp_dtype = _cuda_amp_dtype()
    model.eval()
    try:
        with torch.no_grad():
            for x, y, _w in loader:
                xb = _take(x, slice(None), device)
                yb = y.to(device=device, dtype=torch.long)
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(*xb)
                total += float(F.cross_entropy(logits.float(), yb, reduction="sum"))
                n += int(yb.numel())
    finally:
        model.train()
    if n == 0:
        raise ValueError("holdout evaluation set is empty")
    return total / n


def early_stop_update(st: dict, loss: float, patience: int) -> bool:
    """Record one holdout eval. Returns True when no strict improvement for `patience` consecutive evals."""
    st["history"].append(float(loss))
    if loss < st["best"]:
        st["best"], st["best_eval"], st["bad"] = float(loss), len(st["history"]), 0
    else:
        st["bad"] += 1
    return patience > 0 and st["bad"] >= patience


def swa_average(states: list[dict]) -> dict:
    """Uniform mean of state dicts (floating tensors averaged; other entries taken from the last state)."""
    if not states:
        raise ValueError("swa_average needs at least one state dict")
    out = {}
    for k, v in states[0].items():
        if torch.is_floating_point(v):
            out[k] = torch.stack([s[k].to(torch.float32) for s in states]).mean(0).to(v.dtype)
        else:
            out[k] = states[-1][k].clone()
    return out


def load_swa_seed(run_dir: Path, identity: dict, k: int) -> list[dict]:
    """Model state dicts of the last k saved epoch checkpoints of THIS run (identity must match)."""
    out = []
    for p in sorted(run_dir.glob("epoch_*.pth")):  # zero-padded epoch numbers sort by epoch
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if obj.get("identity") == identity:
            out.append(obj["model_state_dict"])
    return out[-k:]


def main() -> int:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-data", type=Path, required=True,
                    help="official uint8 shard cache root (ADR-021 cache_manifest.json)")
    ap.add_argument("--ext-data", type=Path, action="append", default=None,
                    help="external uint8 shard cache root; repeat for several")
    ap.add_argument("--ext-shards-dir", type=Path, default=None,
                    help="folder of extracted external shards (shard_XXXXXX_{x.npy,y.npy,meta.jsonl}); "
                         "all rows are used (question mode included)")
    ap.add_argument("--ext-filter-field", type=str, default=None,
                    help="optional meta boolean field to filter ext rows by; default none (external set is "
                         "already filtered upstream)")
    ap.add_argument("--ext-ranks", type=str, default=None,
                    help="optional comma-separated allowed ranks for external players "
                         "(e.g. B,A,1D,2D,3D,5D,6D; also accepts D1..D6); official players are never filtered")
    ap.add_argument("--run-dir", type=Path, default=RUN_DIR)
    ap.add_argument("--log-dir", type=Path, default=LOG_DIR)
    ap.add_argument("--epochs", type=int, default=int(cfg.get("epochs", 20)))
    ap.add_argument("--save-every", type=int, default=int(cfg.get("save_every", 3)),
                    help="save epoch_NNN.pth every N epochs")
    ap.add_argument("--holdout-fold", type=int, default=int(cfg.get("holdout_fold", 7)))
    ap.add_argument("--train-folds", type=str, default=",".join(str(f) for f in cfg.get("train_folds", [])),
                    help="comma-separated official folds used for training")
    sampling_cfg = cfg.get("sampling", {})
    ap.add_argument("--k-weight", type=str,
                    default=json.dumps(cfg.get("k_weight", sampling_cfg.get("k_weight", {}))),
                    help="JSON map K -> weight; other K = 1")
    ap.add_argument("--rank-weight", type=str,
                    default=json.dumps(cfg.get("rank_weight", sampling_cfg.get("rank_weight", {}))),
                    help='JSON map rank -> weight; key "default" for others (1)')
    ap.add_argument("--model", type=str, required=True, choices=sorted(MODELS),
                    help="registry model name (models/registry.py)")
    ap.add_argument("--k-col", type=str, default=None,
                    help="SGF models only: sidecar K column (SIDECAR.md). Shard models do not use it.")
    ap.add_argument("--rank-col", type=str, default=None,
                    help="SGF models only: sidecar rank column. Shard models take rank from the meta label.")
    ap.add_argument("--sampling", choices=["question", "row"], default="question",
                    help="shard models: question = T2QuestionSampler batches on kept official rows "
                         "(per-question weight); row = in-order pass over the dataset, weight 1.0")
    ap.add_argument("--sgf-train-dir", type=Path, default=None, help="SGF models: dir of official train_<RANK>.csv")
    ap.add_argument("--fold-assignment", type=Path, default=None, help="SGF models: fold_assignment_v1.json")
    ap.add_argument("--split-manifest", type=Path, default=None, help="SGF models: split_manifest_v1.json")
    ap.add_argument("--sidecar-csv", type=Path, default=None, help="SGF models: K/rank sidecar CSV (SIDECAR.md)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--resume", type=Path, default=None, help="path to a last_checkpoint.pth to resume from")
    ap.add_argument("--gate-minutes", type=float, default=10.0)
    ap.add_argument("--gpu-util-min", type=float, default=85.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--keep-index", type=Path, default=KEEP_INDEX_DEFAULT,
                    help="npy of kept official global row ids (strictly increasing); only these official rows are used")
    ap.add_argument("--init-ckpt", type=Path, default=None,
                    help="optional: load model weights (model_state_dict or raw state_dict, strict=False) before "
                         "training; off by default")
    ap.add_argument("--early-stop", type=int, default=0,
                    help="stop after N consecutive saved-epoch evals with no fold-7 holdout loss improvement (0=off)")
    ap.add_argument("--swa-last", type=int, default=0,
                    help="average the last K saved epoch checkpoints of this run into swa.pth (0=off, K>=2)")
    ap.add_argument("--official-sgf-mode", action="store_true",
                    help="RESNET-E4 fast start: parse official SGFs on-the-fly (skip 185 GB cache build) "
                         "while still supporting --ext-shards-dir")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Task 2 training (AGENTS.md: no CPU backprop)")

    train_folds = sorted(int(f) for f in args.train_folds.split(",") if f.strip() != "")
    if args.holdout_fold in train_folds:
        raise ValueError(f"holdout fold {args.holdout_fold} must not be in train folds {train_folds}")
    if sorted(set(range(10)) - set(train_folds)) != [args.holdout_fold]:
        raise ValueError(f"train folds {train_folds} + holdout {args.holdout_fold} must cover official folds 0-9")
    if args.model in SGF_MODELS and args.sidecar_csv is not None and (args.k_col is None or args.rank_col is None):
        raise ValueError("SGF models with --sidecar-csv need --k-col and --rank-col (SIDECAR.md)")
    if args.model in SGF_MODELS and args.model not in ("HSL-TRUNK-SETMIL", "E5-EGO-SERESNET") and args.sidecar_csv is None:
        raise ValueError(f"{args.model} needs --sidecar-csv, --k-col and --rank-col (SIDECAR.md)")
    if args.model not in SHARD_CACHE_COMPATIBLE and args.model not in SGF_MODELS:
        raise KeyError(f"model {args.model} has no input path (models/registry.py)")
    if args.early_stop < 0:
        raise ValueError("--early-stop must be >= 0")
    if args.swa_last and args.swa_last < 2:
        raise ValueError("--swa-last must be 0 (off) or >= 2")
    if (args.early_stop or args.swa_last) and args.save_every <= 0:
        raise ValueError("--early-stop and --swa-last use saved epoch checkpoints; need --save-every > 0")
    if args.early_stop and (args.model in SGF_MODELS or args.official_sgf_mode):
        raise ValueError("--early-stop is implemented for shard-cache mode only (pass --early-stop 0 with --official-sgf-mode)")
    if args.init_ckpt is not None and not args.init_ckpt.is_file():
        raise FileNotFoundError(f"--init-ckpt not found: {args.init_ckpt}")
    deadline = load_deadline()
    if not args.ext_data:
        args.ext_data = []
    k_tab = json.loads(args.k_weight)
    r_tab = json.loads(args.rank_weight)

    if args.run_dir.exists() and any(args.run_dir.iterdir()) and args.resume is None:
        raise FileExistsError(f"refusing to overwrite nonempty run dir {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)

    off_manifest_path = args.official_data / "cache_manifest.json"
    if (args.model in SGF_MODELS or args.official_sgf_mode) and not off_manifest_path.is_file():
        off_manifest_sha = None
        off_rows = 0
    else:
        off_manifest = json.loads(off_manifest_path.read_text(encoding="utf-8"))
        off_manifest_sha = sha256(off_manifest_path)
        off_rows = int(off_manifest["counts"][OFFICIAL_PART_TRAIN])
    ext = []  # (cache dir, partition, rows, manifest path)
    for c in args.ext_data:
        mp = c / "cache_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        if "test_hash_guard" not in m:
            raise ValueError(f"{c}: external cache must drop official TEST hashes (test_hash_guard missing)")
        ext.append((c, m["partition"], int(m["counts"][m["partition"]]), mp))
    ext_shards = (load_ext_shards(args.ext_shards_dir, args.ext_filter_field, allowed_ranks=args.ext_ranks)
                  if args.ext_shards_dir else None)
    ext_rows = sum(e[2] for e in ext) + (ext_shards.n_kept if ext_shards is not None else 0)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                        handlers=[logging.FileHandler(args.log_dir / "train.log", encoding="utf-8"),
                                  logging.StreamHandler()])
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    hold_ds = None
    if args.model in SGF_MODELS:
        ds = build_sgf_dataset(args, train_folds, k_tab, r_tab)
        logging.info("SGF dataset model=%s items=%d holdout_fold=%d (never trained) train_folds=%s",
                     args.model, ds.total, args.holdout_fold, train_folds)
    else:
        if args.official_sgf_mode:
            sgf_dir = args.sgf_train_dir or (HERE / "data" / "training")
            fa_path = args.fold_assignment or (HERE / "cache_builder" / "fold_assignment_v1.json")
            sm_path = args.split_manifest or (HERE / "cache_builder" / "split_manifest_v1.json")
            ds = OfficialSGFAndExtDataset(sgf_dir, fa_path, sm_path, train_folds, ext_shards=ext_shards)
            logging.info("on-the-fly SGF dataset official=%d (excluded HD>=2: %d) external=%d (shards=%s) total=%d "
                         "holdout_fold=%d (never trained) train_folds=%s",
                         ds.official_rows, ds.excluded_hd, ext_rows,
                         ext_shards.summary() if ext_shards is not None else None, ds.total,
                         args.holdout_fold, train_folds)
        else:
            keep_global = np.load(args.keep_index, allow_pickle=False) if args.keep_index else None
            sources = [(args.official_data, OFFICIAL_PART_TRAIN)] + [(c, p) for c, p, _, _ in ext]
            ds = UnionShardDataset(sources, keep_global=keep_global, ext_shards=ext_shards)
            logging.info("dataset rows official=%d (of %d, keep_index=%s) external=%d (shards=%s) total=%d "
                         "holdout_fold=%d (never trained) train_folds=%s",
                         ds.official_rows, off_rows, args.keep_index, ext_rows,
                         ext_shards.summary() if ext_shards is not None else None, ds.total,
                         args.holdout_fold, train_folds)
        if ds.total != ds.official_rows + ext_rows:
            raise ValueError("union dataset size mismatch")
        if args.early_stop:
            hold_ds = UnionShardDataset([(args.official_data, OFFICIAL_PART_FOLD7)])
            check_holdout_meta(hold_ds, args.holdout_fold)
            if hold_ds.total == 0:
                raise ValueError(f"{OFFICIAL_PART_FOLD7} partition has no rows")
            logging.info("holdout eval set: partition %s rows=%d (fold %d, never trained)",
                         OFFICIAL_PART_FOLD7, hold_ds.total, args.holdout_fold)
        if args.sampling == "question":
            if ext:
                raise ValueError("--sampling question does not support --ext-data manifest caches; "
                                 "use --ext-shards-dir or --sampling row")
            if args.ext_ranks:
                qsampler = ExtRankFilteredQuestionSampler(
                    ds.question_meta_rows(), np.arange(ds.total, dtype=np.int64),
                    allowed_ext_ranks=args.ext_ranks, seed=SEED,
                )
            else:
                qsampler = T2QuestionSampler(ds.question_meta_rows(), np.arange(ds.total, dtype=np.int64), seed=SEED)
            mean_k = float(np.dot(qsampler.k_probs, qsampler.active_ks))
            questions_per_epoch = int(np.ceil(ds.total / mean_k))
            steps_per_epoch = int(np.ceil(questions_per_epoch / args.batch_size))
            logging.info("question sampling: mean K=%.4f questions/epoch=%d steps/epoch=%d (batch=%d questions)",
                         mean_k, questions_per_epoch, steps_per_epoch, args.batch_size)

    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    identity = {"model": args.model,
                "official_manifest": str(off_manifest_path) if off_manifest_sha else str(args.sgf_train_dir),
                "official_manifest_sha256": off_manifest_sha,
                "official_part": OFFICIAL_PART_TRAIN, "holdout_fold": args.holdout_fold, "train_folds": train_folds,
                "external_manifests": {str(mp): sha256(mp) for _, _, _, mp in ext},
                "init": "random (seed %d)" % SEED, "epochs": args.epochs, "lr": args.lr,
                "k_weight": k_tab, "rank_weight": r_tab}
    if ext_shards is not None:  # added only when used, so existing run identities are unchanged
        identity["ext_shards"] = ext_shards.summary()
    if args.init_ckpt is not None:  # only when given; default run identity and behavior are unchanged
        identity["init"] = "init_ckpt sha256=" + sha256(args.init_ckpt)
        load_init_ckpt(model, args.init_ckpt)  # resume below overwrites these weights if resuming
    start_epoch, resume_skip_batches = 1, 0
    steps = images = 0
    state = None
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state.get("identity") != identity:
            raise ValueError("resume checkpoint was built from a different parent, cache, or config")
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
        logging.info("random init (seed %d)", SEED)

    sampler = EpochPermSampler(ds.total, SEED)
    is_sgf = args.model in SGF_MODELS
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, persistent_workers=(args.workers > 0 and not is_sgf),
                        prefetch_factor=4 if args.workers > 0 else None, drop_last=True)
    question_mode = not is_sgf and args.sampling == "question"

    def question_loader(epoch: int) -> DataLoader:
        """Per-epoch loader: one item per step, each item is a full question batch (batch_size=None)."""
        step_ds = QuestionStepDataset(ds, qsampler, epoch, steps_per_epoch, args.batch_size, SEED)
        return DataLoader(step_ds, batch_size=None, num_workers=args.workers, pin_memory=True,
                          prefetch_factor=2 if args.workers > 0 else None)

    best = {"loss": float("inf"), "epoch": None}
    if state is not None:
        best.update(state.get("best", {}))
    hold = {"best": float("inf"), "best_eval": None, "bad": 0, "history": []}  # fold-7 early-stop state
    if state is not None:
        hold.update(state.get("holdout_state", {}))
    swa_states: collections.deque = collections.deque(maxlen=max(args.swa_last, 1))
    if state is not None and args.swa_last:
        seeded = load_swa_seed(args.run_dir, identity, args.swa_last)
        swa_states.extend(seeded)
        logging.info("SWA seeded from %d same-run epoch checkpoints on resume", len(seeded))
    early_reason = None

    def ckpt_payload(epoch, epoch_step, epoch_complete):
        return {"epoch": epoch, "step": steps, "training_images": images, "epoch_step": epoch_step,
                "epoch_complete": epoch_complete, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(), "identity": identity, "best": dict(best),
                "holdout_state": {**hold, "history": list(hold["history"])}}

    last_ckpt = args.run_dir / "last_checkpoint.pth"
    best_path = args.run_dir / "best.pth"
    gpu_csv = args.log_dir / "gpu_util.csv"
    write_header = not gpu_csv.exists() or gpu_csv.stat().st_size == 0
    active_gpu: list[float] = []
    gate_done = False
    started = time.perf_counter()
    last_gpu_sample = 0.0
    amp_dtype = _cuda_amp_dtype()
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    learned_micro: int | None = None
    logging.info("CUDA amp_dtype=%s (GradScaler=%s)", amp_dtype, scaler.is_enabled())
    with gpu_csv.open("a", encoding="utf-8", newline="") as gf:
        gw = csv.writer(gf)
        if write_header:
            gw.writerow(["elapsed_seconds", "gpu_util_percent", "memory_used_mib"])
        logging.info("config batch=%d workers=%d lr=%g wd=%g epochs=%d save_every=%d",
                     args.batch_size, args.workers, args.lr, args.weight_decay, args.epochs, args.save_every)
        for epoch in range(start_epoch, args.epochs + 1):
            sampler.set_epoch(epoch)
            if hasattr(ds, "set_epoch"):
                ds.set_epoch(epoch)
            epoch_started = time.perf_counter()
            epoch_losses: list[float] = []
            epoch_step = resume_skip_batches if epoch == start_epoch else 0
            model.train()
            deadline_hit = False
            epoch_loader = question_loader(epoch) if question_mode else loader
            for batch_index, (x, y, w) in enumerate(epoch_loader):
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
                loss_value, used_micro = train_effective_batch(
                    model, optimizer, x, y, w, device, max_micro=learned_micro, scaler=scaler
                )
                if used_micro < len(y):
                    learned_micro = used_micro if learned_micro is None else min(learned_micro, used_micro)
                steps += 1
                images += len(y)
                epoch_losses.append(loss_value)
                epoch_step += 1
                if steps % 50 == 0:
                    logging.info("epoch=%d step=%d images=%d loss=%.5f elapsed=%.1fs",
                                 epoch, steps, images, float(np.mean(epoch_losses[-50:])),
                                 time.perf_counter() - started)
                if steps % args.ckpt_every == 0:
                    torch.save(ckpt_payload(epoch, epoch_step, False), last_ckpt)
                if datetime.now(timezone.utc) >= deadline:
                    torch.save(ckpt_payload(epoch, epoch_step, False), last_ckpt)
                    logging.info("deadline %s reached; saved resumable checkpoint and stopping", deadline.isoformat())
                    deadline_hit = True
                    break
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
            if deadline_hit:
                break  # partial epoch already saved as resumable last_checkpoint.pth
            ep_mean = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
            weights = {"epoch": epoch, "step": steps, "model_state_dict": model.state_dict(),
                       "training_images": images, "epoch_step": 0, "epoch_complete": True, "identity": identity}
            if ep_mean < best["loss"]:  # final = lowest training loss
                best["loss"], best["epoch"] = ep_mean, epoch
                torch.save(weights, best_path)
            is_save_epoch = bool(args.save_every) and epoch % args.save_every == 0
            stop_now = False
            if is_save_epoch and args.early_stop:
                hold_loss = eval_holdout(model, hold_ds, device, args.batch_size)
                stop_now = early_stop_update(hold, hold_loss, args.early_stop)
                logging.info("holdout fold %d eval epoch=%d loss=%.6f best=%.6f (eval %s) no_improve=%d/%d",
                             args.holdout_fold, epoch, hold_loss, hold["best"], hold["best_eval"],
                             hold["bad"], args.early_stop)
            torch.save(ckpt_payload(epoch, 0, True), last_ckpt)
            if is_save_epoch:
                torch.save(weights, args.run_dir / f"epoch_{epoch:03d}.pth")
                if args.swa_last:
                    swa_states.append({k: v.detach().clone().cpu() for k, v in weights["model_state_dict"].items()})
            if stop_now:
                early_reason = (f"holdout fold {args.holdout_fold} loss did not improve for {args.early_stop} "
                                f"consecutive evals (best {hold['best']:.6f} at eval {hold['best_eval']}; "
                                f"stopped after epoch {epoch})")
                logging.info("early stop: %s", early_reason)
            logging.info("epoch=%d train_loss=%.6f lr=%.3e seconds=%.1f best_epoch=%s",
                         epoch, ep_mean, optimizer.param_groups[0]["lr"],
                         time.perf_counter() - epoch_started, best["epoch"])
            if stop_now:
                break
            if args.max_steps and steps >= args.max_steps:
                break
            if datetime.now(timezone.utc) >= deadline:
                logging.info("deadline %s reached after epoch %d; stopping", deadline.isoformat(), epoch)
                break

    if args.early_stop:
        logging.info("early stop: %s", early_reason or (
            f"not triggered (holdout best {hold['best']:.6f} at eval {hold['best_eval']}, "
            f"no_improve={hold['bad']}/{args.early_stop}, {len(hold['history'])} evals)"))
    if args.swa_last:
        if len(swa_states) >= 2:
            swa_path = args.run_dir / "swa.pth"
            torch.save(swa_average(list(swa_states)), swa_path)
            logging.info("SWA: averaged %d same-run epoch checkpoints (requested last %d) -> %s",
                         len(swa_states), args.swa_last, swa_path)
        else:
            logging.warning("SWA: only %d same-run epoch checkpoints; swa.pth not written (need >=2)",
                            len(swa_states))
    logging.info("training complete steps=%d images=%d final=%s (epoch %s, train loss %.6f)",
                 steps, images, best_path, best["epoch"], best["loss"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
