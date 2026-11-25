"""Canonical Q13 + V1.1 Clean Remediation for CPU Opening/Shift/KNN Families (C2 + C1 Diversity).

Remediates the three non-KataGo legacy CPU families discovered in the C2 audit:
  1. `OB2-XFIT-Q13`: Rank-conditioned global+corner opening prefix tries (`OpeningDictionaries`)
     + response-context + **egocentric** 40-dim behavioral features (fixes legacy B-only hardcoded
     `extract_40dim_task2` bug + v1.0 missing `HD>=2` AB/swap). Cross-fit inside Folds 0-6.
  2. `SHIFT-ALL-Q13`: Game-level LightGBM with `sum_log` naive-Bayes bag pooling on `v1.1` + Q13
     canonical rules (`komi=0.5` on `HD>=1`, `AB`+`;B<->;W` swap on `HD>=2`), eliminating the legacy
     v1.0 `has_HD=0` train/test domain shift and fixing legacy Fold 7 leakage on refit.
  3. `KNN-REP-Q13`: Color-aware sublinear TF-IDF `n2/n3` cosine kNN over up to 100 games/player-color,
     with Q13 `HD>=2` move swap and Fold-6-vs-F0..5 internal tuning (zero Fold 7 hyperparameter tuning).

Contracts emitted to `t2_probs_v2/`:
  - `OB2-XFIT-Q13`
  - `SHIFT-ALL-Q13`
  - `KNN-REP-Q13`

Strict Data Isolation & Compliance:
  - Streams `data/training/train_*.csv` (`v1.1`) rank-by-rank in binary,
    skipping Fold 9, Fold 8, and Fold 7 (> max_train_fold) BEFORE UTF-8/CSV/SGF decoding.
  - Fold 7 / Fold 8 `inf_hd` metadata loaded cleanly from `pm_unified_game_cache_v1.npz` +
    `pm_aligned_m6_cache_v2.npz` (since frozen JSON SGF strings lack `HD[]` tags).
  - Peak RAM < 1.2 GB; CPU only (`CUDA_VISIBLE_DEVICES=""`).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

for _env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_env, "2")

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_sample_weight

WT_FEAT = Path(__file__).resolve().parents[1]
WT_HSL = Path(os.environ.get("AICUP_HSL_DIR", str(Path(__file__).resolve().parents[1])))
DATA_ROOT = Path(os.environ.get("AICUP_DATA_DIR", str(Path(__file__).resolve().parents[1] / "data")))
TRAIN_V11_DIR = Path(os.environ.get("AICUP_TRAIN_DIR", str(DATA_ROOT / "training")))
ASSIGN_JSON = Path(os.environ.get("AICUP_ASSIGN_JSON", str(DATA_ROOT / "splits" / "fold_assignment_v1.json")))
SPLIT_JSON = Path(os.environ.get("AICUP_SPLIT_JSON", str(DATA_ROOT / "splits" / "split_manifest_v1.json")))
FOLD7_Q = Path(os.environ.get("AICUP_FOLD7_Q", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json")))
FOLD7_TRUTH = Path(os.environ.get("AICUP_FOLD7_TRUTH", str(DATA_ROOT / "splits" / "_shared_t2_fold7_questions.json.truth.json")))
FOLD8_Q = Path(os.environ.get("AICUP_FOLD8_Q", str(DATA_ROOT / "splits" / "val_questions_task2.json")))
OFFICIAL_TEST_DIR = Path(os.environ.get("AICUP_T2_OFFICIAL_DIR", str(Path(__file__).resolve().parents[1] / "data" / "official_tests" / "task2")))
REF_IDS_DIR = WT_HSL / "reports" / "2026" / "11_06" / "020100_G5_t2_hsl_clean_contract" / "t2_probs" / "HSL-K1-21K-BAG"
UNIFIED_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_unified_game_cache_v1.npz"
ALIGNED_NPZ = WT_HSL / "data" / "g5_hsl_cache" / "pm_aligned_m6_cache_v2.npz"
OUT_ROOT = WT_FEAT / "t2_probs_v2"

if str(WT_FEAT) not in sys.path:
    sys.path.insert(0, str(WT_FEAT))
if str(WT_HSL) not in sys.path:
    sys.path.insert(0, str(WT_HSL))

from tools.task2_opening_block import (  # noqa: E402
    GLOBAL_OPENING_PLIES,
    OpeningDictionaries,
    _corner_sequences,
    _first_variation_mainline,
    canonical_moves,
)

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
EXP_NEG_1 = math.exp(-1.0)
PAYOFF = np.where(
    np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0,
    1.0,
    np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, EXP_NEG_1, 0.0),
)
SEED = 20261111
SEEDS5 = [20261106, 20261117, 20261143, 20261204, 20261212]
QUERY_SIZES = (5, 10, 15, 20)

HD_STAR_SGF: dict[int, tuple[str, ...]] = {
    2: ("pd", "dp"),
    3: ("pd", "dp", "dd"),
    4: ("pd", "dp", "dd", "pp"),
    5: ("pd", "dp", "dd", "pp", "jj"),
    6: ("pd", "dp", "dd", "pp", "dj", "pj"),
    7: ("pd", "dp", "dd", "pp", "dj", "pj", "jj"),
    8: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"),
    9: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"),
}

_HD_RE = re.compile(r"\bHD\[(\d+)\]")
_KM_RE = re.compile(r"\bKM\[([^\]]+)\]")
_RE_RE = re.compile(r"\bRE\[([^\]]+)\]", re.I)
_AB_BLOCK_RE = re.compile(r"AB((?:\[[a-s]{2}\])+)")
_PT_RE = re.compile(r"\[([a-s]{2})\]")
_MOVE_RE = re.compile(r";([BW])\[([a-s]{0,2})\]")

_STAR_PTS = {(3, 3), (3, 15), (15, 3), (15, 15)}
_SANSAN_PTS = {(2, 2), (2, 16), (16, 2), (16, 16)}

OPEN_NAMES = (
    ["opening_deviation_ply"]
    + [f"rank_loglik_{r}" for r in RANKS]
    + ["rank_loglik_argmax", "rank_loglik_entropy", "corner_completion_rate"]
    + [f"corner_deviation_{i}" for i in range(4)]
)
RESP_NAMES = [
    "response_valid_fraction",
    *[f"response_local_share_d{i}" for i in (1, 2, 3, 5, 9)],
    "response_tenuki_share",
    *[f"response_distance_bin_{i}" for i in range(8)],
    *[f"response_{p}_{m}" for p in ("opening", "middle", "end") for m in ("local_d3", "tenuki")],
]


# ==============================================================================
# Common Scoring, Calibration & Contract Utilities
# ==============================================================================

def decode_expected_reward(probs: np.ndarray) -> np.ndarray:
    return np.argmax(probs.astype(np.float64) @ PAYOFF.T, axis=1)


def score_reward(preds: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    d = np.abs(preds - y_true)
    return np.where(d == 0, 1.0, np.where(d == 1, EXP_NEG_1, 0.0))


def fit_scalar_temp(probs_oob: np.ndarray, y_oob: np.ndarray) -> float:
    log_p = np.log(np.clip(probs_oob.astype(np.float64), 1e-7, 1.0))
    row_ix = np.arange(len(y_oob))
    yp = np.clip(y_oob - 1, 0, 9)
    yn = np.clip(y_oob + 1, 0, 9)
    mp = (y_oob > 0).astype(np.float64)
    mn = (y_oob < 9).astype(np.float64)

    def obj(tau: float) -> float:
        s = log_p / tau
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        u = p[row_ix, y_oob] + EXP_NEG_1 * mp * p[row_ix, yp] + EXP_NEG_1 * mn * p[row_ix, yn]
        return float(-np.mean(np.log(np.clip(u, 1e-7, 1.0))) + 0.02 * (tau - 1.0) ** 2)

    return float(minimize_scalar(obj, bounds=(0.55, 1.75), method="bounded").x)


def apply_temp(probs: np.ndarray, tau: float) -> np.ndarray:
    s = np.log(np.clip(probs.astype(np.float64), 1e-7, 1.0)) / tau
    s -= s.max(axis=1, keepdims=True)
    e = np.exp(s)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def sum_log_pool(game_probs: np.ndarray) -> np.ndarray:
    logp = np.log(np.clip(np.asarray(game_probs, dtype=np.float64), 1e-12, 1.0)).sum(axis=0)
    logp -= logp.max()
    e = np.exp(logp)
    return (e / e.sum()).astype(np.float64)


def load_ref_ids() -> dict[str, list[str]]:
    out = {}
    for sp in ("fold7", "fold8", "test"):
        with (REF_IDS_DIR / f"{sp}_ids.csv").open("r", encoding="utf-8-sig", newline="") as f:
            out[sp] = [str(r["question_id"]) for r in csv.DictReader(f)]
    return out


def emit_contract(
    out_root: Path,
    name: str,
    p7: np.ndarray,
    p8: np.ndarray,
    pt: np.ndarray,
    ids: dict[str, list[str]],
    y7: np.ndarray | None,
    meta: dict[str, Any],
) -> float | None:
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    for arr, sp in [(p7, "fold7"), (p8, "fold8"), (pt, "test")]:
        arr = np.clip(np.asarray(arr, dtype=np.float64), 1e-7, 1.0)
        arr = (arr / arr.sum(axis=1, keepdims=True)).astype(np.float32)
        if arr.shape != (len(ids[sp]), 10) or not np.isfinite(arr).all():
            raise RuntimeError(f"Invalid shape/values for {name}/{sp}: {arr.shape}")
        np.save(folder / f"{sp}_probs.npy", arr, allow_pickle=False)
        with (folder / f"{sp}_ids.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["question_id"])
            w.writerows([[qid] for qid in ids[sp]])
    r7 = None
    if y7 is not None:
        r7 = float(score_reward(decode_expected_reward(np.load(folder / "fold7_probs.npy")), y7).mean())
    man = {
        "name": name,
        "pure_sgf_no_katago": True,
        "q13_canonical_compliant": True,
        "egocentric_features": True,
        "fold9_read_or_featurized": False,
        "fold8_scored": False,
        "fold7_reward": r7,
        **meta,
    }
    (folder / "contract_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    if r7 is not None:
        print(f"      ==> {name}: Fold7={r7:.6f}", flush=True)
    return r7


# ==============================================================================
# Canonical Q13 SGF Parser, Egocentric 40-Dim & Response-Context Extractors
# ==============================================================================

def parse_sgf_q13(sgf_content: str, hd_override: int | None = None) -> dict[str, Any]:
    """Parse main-line SGF applying official Q13 rules (AB + ;B<->;W swap on HD>=2, komi=0.5)."""
    mainline = _first_variation_mainline(sgf_content) if sgf_content.count("(") > 1 else sgf_content
    header = mainline[:600]

    if hd_override is not None:
        hd = int(hd_override)
    else:
        hm = _HD_RE.search(header)
        hd = int(hm.group(1)) if hm else 0

    ab_coords: list[tuple[int, int]] = []
    for m_ab in _AB_BLOCK_RE.finditer(mainline[:1500]):
        for pm in _PT_RE.finditer(m_ab.group(1)):
            c, r = ord(pm.group(1)[0]) - 97, ord(pm.group(1)[1]) - 97
            if 0 <= c < 19 and 0 <= r < 19:
                ab_coords.append((c, r))

    need_swap = (hd >= 2) and (len(ab_coords) == 0)
    if need_swap and hd in HD_STAR_SGF:
        setup_b = [(ord(xy[0]) - 97, ord(xy[1]) - 97) for xy in HD_STAR_SGF[hd]]
    else:
        setup_b = ab_coords

    km_m = _KM_RE.search(header)
    komi_raw = None
    if km_m is not None:
        try:
            komi_raw = float(km_m.group(1))
        except ValueError:
            komi_raw = None
    komi = 0.5 if hd >= 1 else (komi_raw if komi_raw is not None else 6.5)

    re_m = _RE_RE.search(header)
    res_txt = re_m.group(1).upper() if re_m else ""
    resigned = "+R" in res_txt

    moves: list[tuple[str, tuple[int, int] | None, str]] = []
    for col, coord in _MOVE_RE.findall(mainline):
        c_up = col
        if need_swap:
            c_up = "W" if col == "B" else "B"
        cl = coord.lower()
        if len(cl) == 2 and "a" <= cl[0] <= "s" and "a" <= cl[1] <= "s":
            pt: tuple[int, int] | None = (ord(cl[0]) - 97, ord(cl[1]) - 97)
        else:
            pt = None
            cl = "tt" if cl == "tt" or len(cl) == 0 else cl
        moves.append((c_up, pt, cl))

    return {
        "hd": hd,
        "swapped": need_swap,
        "setup_b": tuple(setup_b),
        "komi": float(komi),
        "komi_explicit": float(km_m is not None),
        "resigned": resigned,
        "moves": moves,  # list[(color, (col, row)|None, coord_str)]
    }


def _norm_entropy(vals: np.ndarray, n_bins: int = 19) -> float:
    if len(vals) == 0:
        return 0.0
    hist, _ = np.histogram(vals, bins=n_bins, range=(0, 18))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1e-9)
    return float(-np.sum(p * np.log2(p + 1e-9)) / np.log2(n_bins))


def extract_40dim_ego_q13(parsed: dict[str, Any], target_color: str) -> np.ndarray:
    """Egocentric 40-dim SGF behavioral vector: indices 0..24,30..31,35..39 = OWN, 25..29,32..33 = OPP."""
    tc = target_color.upper()
    moves = parsed["moves"]
    own = [pt for col, pt, _ in moves if col == tc and pt is not None]
    opp = [pt for col, pt, _ in moves if col != tc and pt is not None]
    all_cr = [pt for _, pt, _ in moves if pt is not None]
    total = len(all_cr)
    if total < 10:
        return np.zeros(40, dtype=np.float32)

    n_own = len(own)
    n_opp = len(opp)
    own_cols = np.asarray([c for c, _ in own], dtype=np.float64) if own else np.asarray([9.0])
    own_rows = np.asarray([r for _, r in own], dtype=np.float64) if own else np.asarray([9.0])
    gf = np.zeros(40, dtype=np.float32)

    # 0-4: Own opening preference
    early_own = own[: min(20, n_own)]
    if early_own:
        gf[0] = sum(1 for c, r in early_own if c <= 1 or c >= 17 or r <= 1 or r >= 17) / len(early_own)
        gf[1] = sum(1 for c, r in early_own if (c, r) in _STAR_PTS) / len(early_own)
        gf[2] = sum(1 for c, r in early_own if c == 9 and r == 9) / len(early_own)
        c0, r0 = early_own[0]
        gf[3] = (abs(c0 - 9) + abs(r0 - 9)) / 18.0
        gf[4] = np.mean([min(c, r, 18 - c, 18 - r) for c, r in early_own[:10]]) / 9.0

    # 5-9: Own global board distribution
    gf[5] = np.mean(own_cols) / 18.0
    gf[6] = np.std(own_cols) / 18.0 if n_own > 1 else 0.0
    gf[7] = np.mean(own_rows) / 18.0
    gf[8] = np.std(own_rows) / 18.0 if n_own > 1 else 0.0
    gf[9] = sum(1 for c, r in own if 6 <= c <= 12 and 6 <= r <= 12) / n_own if n_own else 0.0

    # 10-14: Own edge & quadrants
    gf[10] = sum(1 for c, r in own if c <= 1 or c >= 17 or r <= 1 or r >= 17) / n_own if n_own else 0.0
    gf[11] = sum(1 for c, r in own if c < 9 and r < 9) / n_own if n_own else 0.0
    gf[12] = sum(1 for c, r in own if c >= 9 and r < 9) / n_own if n_own else 0.0
    gf[13] = sum(1 for c, r in own if c < 9 and r >= 9) / n_own if n_own else 0.0
    gf[14] = sum(1 for c, r in own if c >= 9 and r >= 9) / n_own if n_own else 0.0

    # 15-19: Whole-board pace / tempo
    if total > 1:
        ac = np.asarray([c for c, _ in all_cr], dtype=np.float64)
        ar = np.asarray([r for _, r in all_cr], dtype=np.float64)
        jumps = np.abs(np.diff(ac)) + np.abs(np.diff(ar))
        gf[15] = np.mean(jumps) / 18.0
        gf[16] = np.std(jumps) / 18.0 if len(jumps) > 1 else 0.0
        gf[17] = np.mean(jumps > 10)
        gf[18] = np.mean(jumps < 3)
        mid = len(jumps) // 2
        if mid > 0:
            gf[19] = float(np.clip(np.mean(jumps[mid:]) / (np.mean(jumps[:mid]) + 1e-6) - 1.0, -2.0, 2.0))

    # 20-24: Own self-jumps & share
    if n_own > 1:
        mj = np.abs(np.diff(own_cols)) + np.abs(np.diff(own_rows))
        gf[20] = np.mean(mj) / 18.0
        gf[21] = np.std(mj) / 18.0 if len(mj) > 1 else 0.0
        gf[22] = np.mean(mj > 10)
        gf[23] = np.mean(mj < 3)
        gf[24] = n_own / max(total, 1)

    # 25-29: Opponent spatial stats
    if opp:
        opp_cols = np.asarray([c for c, _ in opp], dtype=np.float64)
        opp_rows = np.asarray([r for _, r in opp], dtype=np.float64)
        gf[25] = np.mean(opp_cols) / 18.0
        gf[26] = np.std(opp_cols) / 18.0 if n_opp > 1 else 0.0
        gf[27] = np.mean([min(c, r, 18 - c, 18 - r) for c, r in opp]) / 9.0
        gf[28] = sum(1 for c, r in opp if 6 <= c <= 12 and 6 <= r <= 12) / n_opp
        gf[29] = n_opp / max(total, 1)

    # 30-33: Entropy of own (30-31) and opponent (32-33) coordinates
    gf[30] = _norm_entropy(own_cols)
    gf[31] = _norm_entropy(own_rows)
    if opp:
        gf[32] = _norm_entropy(opp_cols)
        gf[33] = _norm_entropy(opp_rows)

    # 34: Game length
    gf[34] = total / 361.0

    # 35-39: Own uniqueness, asymmetry, sansan, overall edge depth
    gf[35] = len(set(own)) / n_own if n_own else 0.0
    if n_own:
        left = sum(1 for c, _ in own if c < 9) / n_own
        right = sum(1 for c, _ in own if c > 9) / n_own
        top = sum(1 for _, r in own if r < 9) / n_own
        bot = sum(1 for _, r in own if r > 9) / n_own
        gf[36] = abs(left - right)
        gf[37] = abs(top - bot)
        early20 = own[: min(20, n_own)]
        gf[38] = sum(1 for pt in early20 if pt in _SANSAN_PTS) / len(early20)
        gf[39] = np.mean([min(c, r, 18 - c, 18 - r) for c, r in own]) / 9.0

    return np.nan_to_num(gf, nan=0.0, posinf=5.0, neginf=-5.0).astype(np.float32)


def extract_response_and_shift_q13(parsed: dict[str, Any], target_color: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical 21-dim response_context + 14-dim Q13 metadata shift vector."""
    tc = target_color.upper()
    moves = parsed["moves"]
    target_indices = [i for i, (c, _, _) in enumerate(moves) if c == tc]
    distances = []
    for i in target_indices:
        prior = next((moves[j][1] for j in range(i - 1, -1, -1) if moves[j][0] != tc and moves[j][1] is not None), None)
        here = moves[i][1]
        distances.append(None if prior is None or here is None else abs(prior[0] - here[0]) + abs(prior[1] - here[1]))
    valid = [d for d in distances if d is not None]
    nv = max(1, len(valid))
    nd = max(1, len(distances))

    resp = [len(valid) / nd]
    for th in (1, 2, 3, 5, 9):
        resp.append(sum(d <= th for d in valid) / nv)
    resp.append(sum(d > 9 for d in valid) / nv)
    hist, _ = np.histogram(valid, bins=[0, 1, 2, 3, 5, 9, 19, 37, 362])
    resp.extend(float(v / nv) for v in hist)
    for lo, hi in ((0, 60), (60, 180), (180, 10000)):
        pd = [d for i, d in zip(target_indices, distances) if lo <= i < hi and d is not None]
        npd = max(1, len(pd))
        resp.append(sum(d <= 3 for d in pd) / npd)
        resp.append(sum(d > 9 for d in pd) / npd)

    hd = int(parsed["hd"])
    n_moves = len(moves)
    first_col = moves[0][0] if moves else ""
    first_target = next((i for i, (c, _, _) in enumerate(moves) if c == tc), 0)
    shift = [
        float(hd == 0),
        float(hd == 1),
        float(hd >= 2),
        float(min(hd, 9)),
        float(len(parsed["setup_b"])),
        float(parsed["komi"]),
        float(first_col == "W"),
        float(bool(moves) and first_col == tc),
        float(first_target % 2),
        float(n_moves),
        math.log1p(n_moves),
        float(n_moves <= 80),
        float(parsed["resigned"] and n_moves <= 100),
        float(tc == "W"),
    ]
    return np.asarray(resp, dtype=np.float32), np.asarray(shift, dtype=np.float32)


def conformity_from_trie_data(
    dictionary: OpeningDictionaries,
    trie_data: tuple[tuple[str, ...], dict[int, tuple[str, ...]], tuple[int, ...]],
    *,
    min_count: int = 1,
    alpha: float = 0.5,
    apply_min_support: bool = False,
) -> np.ndarray:
    """Compute 18-dim OpeningDictionaries conformity directly from precomputed D4 trie data."""
    tokens, corners, target_plies = trie_data
    prefix_nodes = [dictionary.global_root]
    node = dictionary.global_root
    for tok in tokens:
        node = node.children.get(tok) if node is not None else None
        prefix_nodes.append(node)
    ll = []
    for rank in RANKS:
        score = 0.0
        for i in target_plies:
            prior, child = prefix_nodes[i], prefix_nodes[i + 1]
            if prior is None:
                score += math.log(1e-9)
                continue
            prior_cnt = prior.rank_counts[rank]
            if apply_min_support and prior.count < min_count:
                prior_cnt = 0
            child_cnt = child.rank_counts[rank] if child is not None else 0
            if child is None or (apply_min_support and child.count < min_count):
                child_cnt = 0
            support = max(1, len(prior.children))
            score += math.log(child_cnt + alpha) - math.log(prior_cnt + alpha * support)
        ll.append(score / max(1, len(target_plies)))
    ll_arr = np.asarray(ll, dtype=np.float64)
    probs = np.exp(ll_arr - np.max(ll_arr))
    probs /= probs.sum()

    deviation = 0
    for i in range(1, len(tokens) + 1):
        nd = prefix_nodes[i]
        if nd is None or nd.count < min_count:
            deviation = i
            break
    corner_devs = []
    corner_complete = 0
    for corner in range(4):
        seq = corners[corner]
        nd = dictionary.corner_roots[corner]
        path = [nd]
        for tok in seq:
            nd = nd.children.get(tok) if nd is not None else None
            path.append(nd)
        if bool(seq) and path[-1] is not None:
            corner_complete += 1
        d = len(path) - 1
        for i, n_c in enumerate(path[1:], 1):
            if n_c is None or n_c.count < min_count:
                d = i
                break
        corner_devs.append(d)

    out = [
        float(deviation or len(tokens) + 1),
        *[float(v) for v in ll],
        float(int(np.argmax(ll_arr))),
        float(-np.sum(probs * np.log(probs + 1e-12))),
        float(corner_complete / 4.0),
        *[float(v) for v in corner_devs],
    ]
    return np.asarray(out, dtype=np.float32)


def token_bags_q13(parsed: dict[str, Any], target_color: str) -> tuple[Counter[str], Counter[str]]:
    """Q13-canonical n=2/n=3 opponent-context move token counters for one side of a game."""
    tc = target_color.upper()
    moves = parsed["moves"]
    own = [i for i, (c, _, _) in enumerate(moves) if c == tc]
    b2: Counter[str] = Counter()
    b3: Counter[str] = Counter()
    for j, i in enumerate(own):
        if i < 1:
            continue
        opp_c = moves[i - 1][2]
        if j >= 1:
            seq2 = [moves[q][2] for q in own[j - 1 : j + 1]]
            b2[f"n2|o={opp_c}|b=" + "/".join(seq2)] += 1
        if j >= 2:
            seq3 = [moves[q][2] for q in own[j - 2 : j + 1]]
            b3[f"n3|o={opp_c}|b=" + "/".join(seq3)] += 1
    return b2, b3


# ==============================================================================
# Parallel Game Worker (OB2 / SHIFT Dense + Trie Summary + KNN Token Bags)
# ==============================================================================

def _prefix_pid(raw_line: bytes) -> str:
    first = raw_line.partition(b",")[0]
    if first.startswith(b'"') and first.endswith(b'"'):
        first = first[1:-1]
    return first.decode("ascii")


def _worker_parse_bundle(
    item: tuple[str, str, str, int | None]
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, int, tuple[tuple[str, ...], dict[int, tuple[str, ...]], tuple[int, ...]]]:
    """Parse one (key, sgf, target_color, hd_ov) once and precompute all D4 trie tokens."""
    key, sgf, tc, hd_ov = item
    tc = tc.upper()
    parsed = parse_sgf_q13(sgf, hd_override=hd_ov)
    base40 = extract_40dim_ego_q13(parsed, tc)
    resp21, shift14 = extract_response_and_shift_q13(parsed, tc)
    mv_only = [(c, pt) for c, pt, _ in parsed["moves"]]
    n_moves = len(mv_only)
    seq = canonical_moves(mv_only[:GLOBAL_OPENING_PLIES])
    corners = _corner_sequences(mv_only[:80])
    target_plies = tuple(i for i, (col, _) in enumerate(mv_only[:GLOBAL_OPENING_PLIES]) if col == tc)[: GLOBAL_OPENING_PLIES // 2]
    trie_data = (tuple(f"{c}:{p}" for c, p in seq), corners, target_plies)
    return key, base40, resp21, shift14, n_moves, trie_data


def _worker_parse_knn_only(item: tuple[str, str, str, int | None]) -> tuple[str, str, Counter[str], Counter[str]]:
    pid, color, sgf, hd_ov = item
    parsed = parse_sgf_q13(sgf, hd_override=hd_ov)
    b2, b3 = token_bags_q13(parsed, color)
    return pid, color, b2, b3


# ==============================================================================
# Core Training + Inference Orchestrator
# ==============================================================================

def load_inf_splits_and_hd(ref_ids: dict[str, list[str]]) -> tuple[dict[str, list[dict[str, Any]]], set[str]]:
    u = np.load(UNIFIED_NPZ, allow_pickle=False)
    a = np.load(ALIGNED_NPZ, allow_pickle=False)
    inf_hd_lut = {
        (str(s), str(q), str(g)): int(h)
        for s, q, g, h in zip(u["inf_split"], u["inf_qid"], u["inf_gid"], a["inf_hd"])
    }
    u.close()
    a.close()

    q7_raw = {str(q["question_id"]): q for q in json.loads(FOLD7_Q.read_text(encoding="utf-8-sig"))}
    q8_raw = {str(q["question_id"]): q for q in json.loads(FOLD8_Q.read_text(encoding="utf-8-sig"))}
    val_hashes = {
        hashlib.sha256(g["sgf_content"].encode("utf-8")).hexdigest()
        for q in q8_raw.values()
        for g in q["games"]
    }
    test_raw: dict[str, tuple[str, dict[str, str]]] = {}
    for fn, sp_name in [("rank_prediction_test_public.csv", "official_public"), ("rank_prediction_test_private.csv", "official_private")]:
        with (OFFICIAL_TEST_DIR / fn).open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                test_raw[str(row["question_id"])] = (sp_name, row)

    splits: dict[str, list[dict[str, Any]]] = {"fold7": [], "fold8": [], "test": []}
    for qid in ref_ids["fold7"]:
        q = q7_raw[qid]
        q_col = str(q.get("target_color", "B")).upper()
        gs = []
        for j, gr in enumerate(q["games"]):
            gid = str(gr.get("game_id", f"{qid}_g{j+1}"))
            gs.append({
                "game_id": gid,
                "color": str(gr.get("color", q_col)).upper(),
                "sgf_content": gr["sgf_content"],
                "hd": inf_hd_lut[("fold7_shared", qid, gid)],
            })
        splits["fold7"].append({"question_id": qid, "query_size": len(gs), "games": gs})

    for qid in ref_ids["fold8"]:
        q = q8_raw[qid]
        q_col = str(q.get("target_color", "B")).upper()
        gs = []
        for j, gr in enumerate(q["games"]):
            gid = str(gr.get("game_id", f"{qid}_g{j+1}"))
            gs.append({
                "game_id": gid,
                "color": str(gr.get("color", q_col)).upper(),
                "sgf_content": gr["sgf_content"],
                "hd": inf_hd_lut[("fold8", qid, gid)],
            })
        splits["fold8"].append({"question_id": qid, "query_size": len(gs), "games": gs})

    for qid in ref_ids["test"]:
        sp_name, row = test_raw[qid]
        k = int(row["num_games"])
        gs = []
        for gi in range(1, k + 1):
            gid = f"{qid}_g{gi}"
            gs.append({
                "game_id": gid,
                "color": str(row.get(f"color_{gi}", row["color_1"])).upper(),
                "sgf_content": row[f"sgf_{gi}"],
                "hd": inf_hd_lut[(sp_name, qid, gid)],
            })
        splits["test"].append({"question_id": qid, "query_size": k, "games": gs})

    return splits, val_hashes


def stream_v11_rank_by_rank(
    *,
    max_train_fold: int,
    val_hashes: set[str],
    workers: int,
    cap_ob_shift: int = 20,
    cap_knn: int = 100,
    knn_bags_seed: int = SEED,
) -> tuple[
    dict[int, dict[str, list[dict[str, Any]]]],  # by_fold sampled (<=20 games/player) for OB2/SHIFT
    dict[tuple[str, str], dict[str, Any]],        # knn gallery_bags per (pid, color)
    dict[str, int],
]:
    """Stream v1.1 train_*.csv one rank at a time to keep RAM <1.0 GB while skipping fold>max_train_fold at byte level."""
    assign = json.loads(ASSIGN_JSON.read_text(encoding="utf-8-sig"))
    split_m = json.loads(SPLIT_JSON.read_text(encoding="utf-8-sig"))
    fold_map = {str(k): int(v) for k, v in assign["train_player_fold"].items()}
    f8_pids = set(map(str, split_m["inner_val_players"]))
    f9_pids = set(map(str, split_m["outer_holdout_players"]))
    if f9_pids.intersection(fold_map):
        raise RuntimeError("outer_holdout_players overlap fold_assignment")

    by_fold: dict[int, dict[str, list[dict[str, Any]]]] = {f: {} for f in range(max_train_fold + 1)}
    knn_gallery: dict[tuple[str, str], dict[str, Any]] = {}
    audit = Counter()

    for rank_str in RANKS:
        path = TRAIN_V11_DIR / f"train_{rank_str}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        t_r = time.perf_counter()
        rng_main = random.Random(SEED + RANKS.index(rank_str) * 101)
        p_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        p_seen: Counter[str] = Counter()
        knn_samples: dict[tuple[str, str], list[tuple[str, int | None]]] = defaultdict(list)
        knn_seen: Counter[tuple[str, str]] = Counter()
        knn_rngs: dict[tuple[str, str], random.Random] = {}
        p_fold_local: dict[str, int] = {}

        with path.open("rb") as stream:
            header = stream.readline().decode("utf-8-sig")
            if not header.startswith("player_id,"):
                raise ValueError(f"Unexpected CSV header in {path.name}")
            for raw_line in stream:
                audit["raw_rows_streamed"] += 1
                pid = _prefix_pid(raw_line)
                if pid in f9_pids:
                    audit["fold9_skipped_before_parse"] += 1
                    continue
                if pid in f8_pids:
                    audit["fold8_skipped_before_parse"] += 1
                    continue
                fld = fold_map.get(pid)
                if fld is None or fld > max_train_fold:
                    audit["non_fit_fold_skipped_before_parse"] += 1
                    continue
                row = next(csv.reader([raw_line.decode("utf-8")]))
                if len(row) != 5:
                    raise ValueError(f"Malformed row in {path.name}")
                r_pid, gid, r_rank, col, sgf = row
                col = col.upper()
                if r_rank != rank_str or col not in ("B", "W"):
                    raise ValueError(f"Invalid rank/color in {path.name}: {r_rank}/{col}")
                digest = hashlib.sha256(sgf.encode("utf-8")).hexdigest()
                if digest in val_hashes:
                    audit["fold8_dup_dropped"] += 1
                    continue
                audit[f"fold_{fld}_rows_parsed"] += 1
                p_fold_local[r_pid] = fld

                # Sample <=20 per player for OB2/SHIFT
                p_seen[r_pid] += 1
                pb = p_samples[r_pid]
                if len(pb) < cap_ob_shift:
                    pb.append({"player_id": r_pid, "game_id": gid, "rank": r_rank, "color": col, "sgf_content": sgf, "sgf_sha256": digest, "fold": fld})
                else:
                    rep = rng_main.randrange(p_seen[r_pid])
                    if rep < cap_ob_shift:
                        pb[rep] = {"player_id": r_pid, "game_id": gid, "rank": r_rank, "color": col, "sgf_content": sgf, "sgf_sha256": digest, "fold": fld}

                # Reservoir <=100 per (pid, color) for KNN-REP
                kc = (r_pid, col)
                if kc not in knn_rngs:
                    st_seed = int(hashlib.sha256(f"{knn_bags_seed}:{r_pid}:{col}".encode()).hexdigest()[:16], 16)
                    knn_rngs[kc] = random.Random(st_seed)
                knn_seen[kc] += 1
                kb = knn_samples[kc]
                if len(kb) < cap_knn:
                    kb.append((sgf, None))
                else:
                    rep = knn_rngs[kc].randrange(knn_seen[kc])
                    if rep < cap_knn:
                        kb[rep] = (sgf, None)

        for pid, games in p_samples.items():
            by_fold[p_fold_local[pid]][pid] = games

        # Immediately parse KNN token bags for this rank and discard the <=100/side SGF strings!
        tasks = [(pid, col, sgf, hd_ov) for (pid, col), gs in knn_samples.items() for sgf, hd_ov in gs]
        for (pid, col) in knn_samples:
            knn_gallery[(pid, col)] = {
                "rank": rank_str,
                "fold": p_fold_local[pid],
                "n2": Counter(),
                "n3": Counter(),
            }
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for pid, col, b2, b3 in pool.map(_worker_parse_knn_only, tasks, chunksize=64):
                ent = knn_gallery[(pid, col)]
                ent["n2"].update(b2)
                ent["n3"].update(b3)

        audit["knn_games_parsed"] += len(tasks)
        del knn_samples, tasks, p_samples
        gc.collect()
        print(f"      streamed & parsed KNN rank={rank_str:3s} (cum knn_games={audit['knn_games_parsed']:,}) in {time.perf_counter()-t_r:.1f}s", flush=True)

    return by_fold, knn_gallery, dict(audit)


def build_ob_shift_episodes(players_by_id: dict[str, list[dict[str, Any]]], seed: int) -> list[dict[str, Any]]:
    """Build (5, 10, 15, 20)-sized episodes from each player's sampled games (<=20 games)."""
    rng = random.Random(seed)
    qs = []
    for pid in sorted(players_by_id):
        gs = players_by_id[pid]
        if len(gs) < 5:
            continue
        for sz in QUERY_SIZES:
            if len(gs) < sz:
                continue
            qs.append({
                "question_id": f"tr_{pid}_{sz}",
                "player_id": pid,
                "rank": gs[0]["rank"],
                "query_size": sz,
                "games": rng.sample(gs, sz),
            })
    return qs


def run_ob2_and_shift(
    by_fold: dict[int, dict[str, list[dict[str, Any]]]],
    inf_splits: dict[str, list[dict[str, Any]]],
    ref_ids: dict[str, list[str]],
    y7: np.ndarray | None,
    *,
    max_train_fold: int,
    workers: int,
    include_f07: bool,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    t0 = time.perf_counter()
    print("[OB2+SHIFT 1/3] Parallel Q13 SGF parse & feature extraction...", flush=True)

    # Deduplicate all games needed by (key, color, hd)
    unique_jobs: dict[tuple[str, str, int], tuple[str, str, str, int | None]] = {}
    for fld in range(max_train_fold + 1):
        for gs in by_fold[fld].values():
            for g in gs:
                k = (g["sgf_sha256"], g["color"], -1)
                if k not in unique_jobs:
                    unique_jobs[k] = (f"{g['sgf_sha256']}|{g['color']}|-1", g["sgf_content"], g["color"], None)

    for sp_name, qs in inf_splits.items():
        for q in qs:
            for g in q["games"]:
                dig = hashlib.sha256(g["sgf_content"].encode("utf-8")).hexdigest()
                g["sgf_sha256"] = dig
                hd_v = int(g["hd"])
                k = (dig, g["color"], hd_v)
                if k not in unique_jobs:
                    unique_jobs[k] = (f"{dig}|{g['color']}|{hd_v}", g["sgf_content"], g["color"], hd_v)

    parsed_cache: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_worker_parse_bundle, list(unique_jobs.values()), chunksize=64):
            key, base40, resp21, shift14, n_moves, trie_data = res
            parsed_cache[key] = {
                "base40": base40,
                "resp21": resp21,
                "shift14": shift14,
                "n_moves": n_moves,
                "trie_data": trie_data,
            }
    print(f"      Parsed {len(parsed_cache):,} unique Q13 game views in {time.perf_counter()-t0:.1f}s", flush=True)

    def gkey(g: dict[str, Any], is_inf: bool) -> str:
        hd_tag = int(g["hd"]) if is_inf else -1
        return f"{g['sgf_sha256']}|{g['color']}|{hd_tag}"

    # Build cross-fit OpeningDictionaries per held fold in 0..max_train_fold, plus full dictionary for inf
    print("[OB2+SHIFT 2/3] Cross-fitting canonical Q13 OpeningDictionaries...", flush=True)
    td0 = time.perf_counter()
    open_m1: dict[tuple[int, str], np.ndarray] = {}
    open_m3: dict[tuple[int, str], np.ndarray] = {}

    def build_dict(source_folds: Iterable[int]) -> OpeningDictionaries:
        d = OpeningDictionaries()
        for f in source_folds:
            for gs in by_fold[f].values():
                for g in gs:
                    rk = g["rank"]
                    seq, corners, _ = parsed_cache[gkey(g, False)]["trie_data"]
                    d._add(d.global_root, seq, rk)
                    for cr in range(4):
                        d._add(d.corner_roots[cr], corners[cr], rk)
                    d.n_games += 1
        return d

    n_folds = max_train_fold + 1
    for held in range(n_folds):
        dic = build_dict(f for f in range(n_folds) if f != held)
        for gs in by_fold[held].values():
            for g in gs:
                k = gkey(g, False)
                if (held, k) not in open_m1:
                    td = parsed_cache[k]["trie_data"]
                    open_m1[(held, k)] = conformity_from_trie_data(dic, td, min_count=1, alpha=0.5, apply_min_support=False)
                    open_m3[(held, k)] = conformity_from_trie_data(dic, td, min_count=3, alpha=0.5, apply_min_support=False)
        del dic

    # Full training folds dictionary for Fold 7 / Fold 8 / Test
    dic_full = build_dict(range(n_folds))
    for sp_name, qs in inf_splits.items():
        for q in qs:
            for g in q["games"]:
                k = gkey(g, True)
                if (99, k) not in open_m1:
                    td = parsed_cache[k]["trie_data"]
                    open_m1[(99, k)] = conformity_from_trie_data(dic_full, td, min_count=1, alpha=0.5, apply_min_support=False)
                    open_m3[(99, k)] = conformity_from_trie_data(dic_full, td, min_count=3, alpha=0.5, apply_min_support=False)
    del dic_full
    gc.collect()
    print(f"      Cross-fit tries done in {time.perf_counter()-td0:.1f}s", flush=True)

    # Free heavy trie_data objects from parsed_cache now that tries are scored
    for v in parsed_cache.values():
        v["trie_data"] = None
    gc.collect()

    # ---------- Model A: OB2-XFIT-Q13 (Bag-level mean + std + HD shares) ----------
    def ob2_bag_vec(games: list[dict[str, Any]], qsize: int, fold_slot: int, is_inf: bool) -> np.ndarray:
        rows = []
        hd1_c = 0.0
        hd2p_c = 0.0
        for g in games:
            k = gkey(g, is_inf)
            pc = parsed_cache[k]
            op = open_m1[(fold_slot, k)]
            rows.append(np.concatenate([pc["base40"], op, pc["resp21"]]))
            hd1_c += float(pc["shift14"][1])
            hd2p_c += float(pc["shift14"][2])
        mat = np.stack(rows)
        n_g = max(1, len(games))
        mean_v = mat.mean(axis=0)
        std_ego = mat[:, :40].std(axis=0)
        extra = np.array([hd1_c / n_g, hd2p_c / n_g, float(qsize)], dtype=np.float32)
        return np.concatenate([mean_v, std_ego, extra]).astype(np.float32)

    all_players = {p: gs for f in range(n_folds) for p, gs in by_fold[f].items()}
    ep_qs = build_ob_shift_episodes(all_players, seed=SEED)
    p2fold = {p: f for f in range(n_folds) for p in by_fold[f]}

    X_ob = np.stack([ob2_bag_vec(q["games"], q["query_size"], p2fold[q["player_id"]], False) for q in ep_qs]).astype(np.float32)
    y_ob = np.asarray([RANKS.index(q["rank"]) for q in ep_qs], dtype=np.int32)
    pid_ob = np.asarray([q["player_id"] for q in ep_qs], dtype=object)

    X7_ob = np.stack([ob2_bag_vec(q["games"], q["query_size"], 99, True) for q in inf_splits["fold7"]]).astype(np.float32)
    X8_ob = np.stack([ob2_bag_vec(q["games"], q["query_size"], 99, True) for q in inf_splits["fold8"]]).astype(np.float32)
    Xt_ob = np.stack([ob2_bag_vec(q["games"], q["query_size"], 99, True) for q in inf_splits["test"]]).astype(np.float32)

    # Inner 5-fold GroupKFold inside training folds (ZERO Fold 7!) for OB2 hyperparams
    ob_grid = [
        {"min_child_samples": 60, "max_depth": 5, "num_leaves": 23, "colsample_bytree": 0.70, "reg_lambda": 10.0},
        {"min_child_samples": 120, "max_depth": 6, "num_leaves": 31, "colsample_bytree": 0.70, "reg_lambda": 12.0},
        {"min_child_samples": 240, "max_depth": 6, "num_leaves": 31, "colsample_bytree": 0.80, "reg_lambda": 15.0},
        {"min_child_samples": 400, "max_depth": 7, "num_leaves": 31, "colsample_bytree": 0.85, "reg_lambda": 20.0},
    ]
    gkf = list(GroupKFold(5).split(X_ob, y_ob, pid_ob))
    best_ob_par, best_ob_cv = ob_grid[0], -1.0
    for par in ob_grid:
        oof = np.zeros((len(y_ob), 10), dtype=np.float64)
        for tr_ix, va_ix in gkf:
            clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=10, n_estimators=550, learning_rate=0.03,
                subsample=0.8, subsample_freq=1, random_state=SEED, n_jobs=workers, verbosity=-1, **par,
            )
            clf.fit(
                X_ob[tr_ix], y_ob[tr_ix],
                eval_set=[(X_ob[va_ix], y_ob[va_ix])],
                callbacks=[lgb.early_stopping(35, verbose=False)],
            )
            oof[va_ix] = clf.predict_proba(X_ob[va_ix])
        sc = float(score_reward(decode_expected_reward(oof), y_ob).mean())
        if sc > best_ob_cv:
            best_ob_cv, best_ob_par = sc, par

    # 5-seed player-bootstrapped OB2-XFIT-Q13 + OOB scalar temp calibration
    uniq_p_ob = sorted({str(p) for p in pid_ob.tolist()})
    p_ix_ob: dict[str, np.ndarray] = {}
    by_p_tmp = defaultdict(list)
    for i, p in enumerate(pid_ob.tolist()):
        by_p_tmp[str(p)].append(i)
    for p, l in by_p_tmp.items():
        p_ix_ob[p] = np.asarray(l, dtype=np.int64)

    opl, oyl, p7l, p8l, ptl = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 101)
        boot = rng.choice(uniq_p_ob, size=len(uniq_p_ob), replace=True)
        inb = set(boot.tolist())
        b_ix = np.concatenate([p_ix_ob[str(p)] for p in boot])
        o_ix = np.concatenate([p_ix_ob[p] for p in uniq_p_ob if p not in inb])
        va_s = o_ix[::2]
        es_x, es_y = X_ob[va_s], y_ob[va_s]
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=10, n_estimators=550, learning_rate=0.03,
            subsample=0.8, subsample_freq=1, random_state=s, n_jobs=workers, verbosity=-1, **best_ob_par,
        )
        clf.fit(X_ob[b_ix], y_ob[b_ix], eval_set=[(es_x, es_y)], callbacks=[lgb.early_stopping(35, verbose=False)])
        opl.append(clf.predict_proba(X_ob[o_ix]))
        oyl.append(y_ob[o_ix])
        p7l.append(clf.predict_proba(X7_ob))
        p8l.append(clf.predict_proba(X8_ob))
        ptl.append(clf.predict_proba(Xt_ob))
    tau_ob = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl))
    p7_ob = apply_temp(np.mean(p7l, axis=0), tau_ob).astype(np.float64)
    p8_ob = apply_temp(np.mean(p8l, axis=0), tau_ob).astype(np.float64)
    pt_ob = apply_temp(np.mean(ptl, axis=0), tau_ob).astype(np.float64)

    if not include_f07:
        emit_contract(
            OUT_ROOT, "OB2-XFIT-Q13", p7_ob, p8_ob, pt_ob, ref_ids, y7,
            {"fit_folds": list(range(n_folds)), "inner_cv_reward": round(best_ob_cv, 6), "params": best_ob_par, "tau": round(tau_ob, 4)},
        )

    # ---------- Model B: SHIFT-ALL-Q13 (Game-level LGBM + sum_log bag pooling) ----------
    def shift_game_vec(g: dict[str, Any], qsize: int, fold_slot: int, is_inf: bool) -> np.ndarray:
        k = gkey(g, is_inf)
        pc = parsed_cache[k]
        op = open_m3[(fold_slot, k)]
        return np.concatenate([pc["base40"], op, pc["resp21"], pc["shift14"], np.array([float(qsize)], np.float32)]).astype(np.float32)

    xs_sh, ys_sh, pid_sh = [], [], []
    for fld in range(n_folds):
        for pid, gs in by_fold[fld].items():
            for gi, g in enumerate(gs):
                k = gkey(g, False)
                if parsed_cache[k]["n_moves"] < 20:
                    continue
                qsz = QUERY_SIZES[(gi + int(hashlib.sha1(pid.encode()).hexdigest()[:4], 16)) % 4]
                xs_sh.append(shift_game_vec(g, qsz, fld, False))
                ys_sh.append(RANKS.index(g["rank"]))
                pid_sh.append(pid)
    X_sh = np.stack(xs_sh).astype(np.float32)
    y_sh = np.asarray(ys_sh, dtype=np.int32)
    g_sh = np.asarray(pid_sh, dtype=object)

    sh_grid = [
        {"n_estimators": 220, "learning_rate": 0.04, "num_leaves": 15, "max_depth": 5, "min_child_samples": 50, "colsample_bytree": 0.80, "reg_lambda": 10.0},
        {"n_estimators": 260, "learning_rate": 0.035, "num_leaves": 23, "max_depth": 6, "min_child_samples": 80, "colsample_bytree": 0.75, "reg_lambda": 12.0},
        {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 31, "max_depth": 6, "min_child_samples": 120, "colsample_bytree": 0.80, "reg_lambda": 15.0},
        {"n_estimators": 240, "learning_rate": 0.04, "num_leaves": 15, "max_depth": 4, "min_child_samples": 100, "colsample_bytree": 0.70, "reg_lambda": 20.0},
    ]
    gkf_sh = list(GroupKFold(4).split(X_sh, y_sh, g_sh))
    best_sh_par, best_sh_cv = sh_grid[0], -1.0
    for par in sh_grid:
        oof = np.zeros((len(y_sh), 10), dtype=np.float64)
        for tr_ix, va_ix in gkf_sh:
            sw = compute_sample_weight("balanced", y_sh[tr_ix])
            clf = lgb.LGBMClassifier(
                objective="multiclass", num_class=10, subsample=0.8, subsample_freq=1,
                random_state=SEED, n_jobs=workers, verbosity=-1, **par,
            )
            clf.fit(X_sh[tr_ix], y_sh[tr_ix], sample_weight=sw)
            oof[va_ix] = clf.predict_proba(X_sh[va_ix])
        sc = float(score_reward(decode_expected_reward(oof), y_sh).mean())
        if sc > best_sh_cv:
            best_sh_cv, best_sh_par = sc, par

    def predict_shift_bags(clf: lgb.LGBMClassifier, qs: list[dict[str, Any]], is_inf: bool) -> np.ndarray:
        flat_x, lens = [], []
        for q in qs:
            f_slot = 99 if is_inf else p2fold[q["player_id"]]
            for g in q["games"]:
                flat_x.append(shift_game_vec(g, int(q["query_size"]), f_slot, is_inf))
            lens.append(len(q["games"]))
        gp = clf.predict_proba(np.stack(flat_x).astype(np.float32))
        out = np.empty((len(qs), 10), dtype=np.float64)
        off = 0
        for i, ln in enumerate(lens):
            out[i] = sum_log_pool(gp[off : off + ln])
            off += ln
        return out

    # Pre-index game rows per player + map episodes by player for OOB bag temp calibration
    uniq_p_sh = sorted({str(p) for p in g_sh.tolist()})
    by_p_sh = defaultdict(list)
    for i, p in enumerate(g_sh.tolist()):
        by_p_sh[str(p)].append(i)
    p_ix_sh = {p: np.asarray(l, dtype=np.int64) for p, l in by_p_sh.items()}
    ep_by_p = defaultdict(list)
    for q in ep_qs:
        ep_by_p[str(q["player_id"])].append(q)

    opl, oyl, p7l, p8l, ptl = [], [], [], [], []
    for s in SEEDS5:
        rng = np.random.default_rng(s + 202)
        boot = rng.choice(uniq_p_sh, size=len(uniq_p_sh), replace=True)
        inb = set(boot.tolist())
        b_ix = np.concatenate([p_ix_sh[str(p)] for p in boot])
        sw = compute_sample_weight("balanced", y_sh[b_ix])
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=10, subsample=0.8, subsample_freq=1,
            random_state=s, n_jobs=workers, verbosity=-1, **best_sh_par,
        )
        clf.fit(X_sh[b_ix], y_sh[b_ix], sample_weight=sw)
        oob_qs = [q for p in uniq_p_sh if p not in inb for q in ep_by_p.get(p, [])]
        if oob_qs:
            opl.append(predict_shift_bags(clf, oob_qs, False))
            oyl.append(np.asarray([RANKS.index(q["rank"]) for q in oob_qs], dtype=np.int32))
        p7l.append(predict_shift_bags(clf, inf_splits["fold7"], True))
        p8l.append(predict_shift_bags(clf, inf_splits["fold8"], True))
        ptl.append(predict_shift_bags(clf, inf_splits["test"], True))
    tau_sh = fit_scalar_temp(np.concatenate(opl), np.concatenate(oyl)) if opl else 1.0
    p7_sh = apply_temp(np.mean(p7l, axis=0), tau_sh).astype(np.float64)
    p8_sh = apply_temp(np.mean(p8l, axis=0), tau_sh).astype(np.float64)
    pt_sh = apply_temp(np.mean(ptl, axis=0), tau_sh).astype(np.float64)

    if not include_f07:
        emit_contract(
            OUT_ROOT, "SHIFT-ALL-Q13", p7_sh, p8_sh, pt_sh, ref_ids, y7,
            {"fit_folds": list(range(n_folds)), "inner_game_cv_reward": round(best_sh_cv, 6), "params": best_sh_par, "tau": round(tau_sh, 4)},
        )

    return {
        "OB2-XFIT-Q13": (p7_ob, p8_ob, pt_ob),
        "SHIFT-ALL-Q13": (p7_sh, p8_sh, pt_sh),
    }


def _top_k_probs(
    sims: np.ndarray,
    gallery_labels: np.ndarray,
    gallery_pids: Sequence[str],
    *,
    k: int,
    alpha: float,
    smoothing: float,
) -> np.ndarray:
    n, p = sims.shape
    k_eff = min(k, p)
    names = np.asarray(gallery_pids, dtype=object)
    evidence = np.zeros((n, 10), dtype=np.float64)
    for i, row in enumerate(sims):
        # argpartition fast path for unsorted candidates, stable tiebreak via negative row + name
        if k_eff < p:
            cand = np.argpartition(-row, k_eff - 1)[:k_eff]
            top_vals = row[cand]
            # Handle ties at cutoff cleanly if rare
            min_v = top_vals.min()
            if (row == min_v).sum() > 1:
                cand = np.flatnonzero(row >= min_v)
                ord_c = np.lexsort((names[cand], -row[cand]))[:k_eff]
                ix = cand[ord_c]
            else:
                ix = cand[np.lexsort((names[cand], -top_vals))]
        else:
            ix = np.lexsort((names, -row))[:k_eff]
        w = np.maximum(row[ix].astype(np.float64), 0.0) ** alpha
        np.add.at(evidence[i], gallery_labels[ix], w)
    if smoothing > 0:
        evidence += smoothing / 10.0
    totals = evidence.sum(axis=1, keepdims=True)
    empty = totals[:, 0] <= 0
    out = np.empty_like(evidence)
    out[~empty] = evidence[~empty] / totals[~empty]
    out[empty] = 0.1
    return out


def compute_cosine_sim_matrix(
    gallery: dict[tuple[str, str], dict[str, Any]],
    q_bags: dict[tuple[str, str], dict[str, Counter[str]]],
    questions: Sequence[dict[str, Any]],
    *,
    allowed_gallery_folds: set[int] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build player gallery cosine matrix one color at a time for minimal peak RAM."""
    if allowed_gallery_folds is None:
        sub_g = gallery
    else:
        sub_g = {k: v for k, v in gallery.items() if v["fold"] in allowed_gallery_folds}
    pids = sorted({pid for pid, _ in sub_g})
    p_ix = {pid: i for i, pid in enumerate(pids)}
    rank_by_p = {pid: v["rank"] for (pid, _), v in sub_g.items()}
    g_labels = np.asarray([RANKS.index(rank_by_p[p]) for p in pids], dtype=np.int64)

    qids = [str(q["question_id"]) for q in questions]
    q_ix = {qid: i for i, qid in enumerate(qids)}
    qsize = np.asarray([float(len(q["games"])) for q in questions], dtype=np.float64)
    col_counts = {str(q["question_id"]): Counter(str(g["color"]).upper() for g in q["games"]) for q in questions}
    sims = np.zeros((len(questions), len(pids)), dtype=np.float32)

    for color in ("B", "W"):
        profiles = sorted((pid, c) for pid, c in sub_g if c == color)
        if not profiles:
            continue
        prof_cols = [p_ix[pid] for pid, _ in profiles]
        qrows, qrow_i = [], []
        for qid in qids:
            bg = q_bags.get((qid, color))
            if bg:
                qrows.append(bg)
                qrow_i.append(q_ix[qid])
        if not qrows:
            continue
        sim_fam = []
        for fam in ("n2", "n3"):
            tr_dicts = [dict(sub_g[k][fam]) for k in profiles]
            qu_dicts = [dict(r[fam]) for r in qrows]
            vec = DictVectorizer(dtype=np.float32)
            cmat = vec.fit_transform(tr_dicts)
            qmat = vec.transform(qu_dicts)
            tf = TfidfTransformer(sublinear_tf=True, norm="l2")
            ctf = tf.fit_transform(cmat)
            qtf = tf.transform(qmat)
            sim_fam.append((qtf @ ctf.T).toarray().astype(np.float32, copy=False))
            del tr_dicts, qu_dicts, vec, cmat, qmat, tf, ctf, qtf
        csim = (sim_fam[0] + sim_fam[1]) * 0.5
        del sim_fam
        for lr, qi in enumerate(qrow_i):
            w_c = float(col_counts[qids[qi]][color]) / max(qsize[qi], 1.0)
            sims[qi, prof_cols] += w_c * csim[lr]
        del csim
        gc.collect()

    return sims, pids, g_labels


def run_knn_rep(
    by_fold: dict[int, dict[str, list[dict[str, Any]]]],
    knn_gallery: dict[tuple[str, str], dict[str, Any]],
    inf_splits: dict[str, list[dict[str, Any]]],
    ref_ids: dict[str, list[str]],
    y7: np.ndarray | None,
    *,
    max_train_fold: int,
    workers: int,
    include_f07: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    print("[KNN-REP-Q13 1/2] Parsing inference + Fold-6 calibration query bags...", flush=True)

    # Fold-6 query bags (matched against Fold 0-5 gallery) for ZERO-Fold-7 hyperparameter + temp tuning!
    cal_fold = 6 if 6 <= max_train_fold else max_train_fold
    cal_players = by_fold[cal_fold]
    cal_qs = build_ob_shift_episodes(cal_players, seed=SEED + 77)
    y_cal = np.asarray([RANKS.index(q["rank"]) for q in cal_qs], dtype=np.int32)

    all_qs_map = {"cal": cal_qs, **inf_splits}
    tasks = []
    seen_q_game: dict[tuple[str, str, int], tuple[str, str, int | None]] = {}
    for sp_name, qs in all_qs_map.items():
        for q in qs:
            for g in q["games"]:
                dig = g.get("sgf_sha256") or hashlib.sha256(g["sgf_content"].encode("utf-8")).hexdigest()
                hd_ov = int(g["hd"]) if sp_name != "cal" else None
                col = str(g["color"]).upper()
                gk = (dig, col, hd_ov if hd_ov is not None else -1)
                if gk not in seen_q_game:
                    seen_q_game[gk] = (f"{dig}|{col}|{gk[2]}", col, g["sgf_content"], hd_ov)
                    tasks.append(seen_q_game[gk])

    game_bags: dict[str, tuple[Counter[str], Counter[str]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k_str, _col, b2, b3 in pool.map(_worker_parse_knn_only, tasks, chunksize=64):
            game_bags[k_str] = (b2, b3)

    def assemble_q_bags(qs: list[dict[str, Any]], is_inf: bool) -> dict[tuple[str, str], dict[str, Counter[str]]]:
        qb: dict[tuple[str, str], dict[str, Counter[str]]] = {}
        for q in qs:
            qid = str(q["question_id"])
            for g in q["games"]:
                col = str(g["color"]).upper()
                dig = g.get("sgf_sha256") or hashlib.sha256(g["sgf_content"].encode("utf-8")).hexdigest()
                k_str = f"{dig}|{col}|{int(g['hd']) if is_inf else -1}"
                b2, b3 = game_bags[k_str]
                ent = qb.setdefault((qid, col), {"n2": Counter(), "n3": Counter()})
                ent["n2"].update(b2)
                ent["n3"].update(b3)
        return qb

    cal_qbags = assemble_q_bags(cal_qs, False)
    inf_q_all = inf_splits["fold7"] + inf_splits["fold8"] + inf_splits["test"]
    inf_qbags = assemble_q_bags(inf_q_all, True)
    del game_bags, tasks, seen_q_game
    gc.collect()

    print(f"[KNN-REP-Q13 2/2] Tuning (k, alpha, smoothing, tau) on internal Fold {cal_fold} vs F0..{cal_fold-1} (ZERO Fold 7 read)...", flush=True)
    ref_folds = {f for f in range(cal_fold)}
    sim_cal, pids_cal, glabels_cal = compute_cosine_sim_matrix(knn_gallery, cal_qbags, cal_qs, allowed_gallery_folds=ref_folds)

    best_par, best_cal_rew, best_cal_p = None, -1.0, None
    for k in (5, 10, 20, 35, 50, 80):
        for alpha in (0.5, 1.0, 2.0, 4.0):
            for sm in (0.05, 0.25, 1.0, 5.0):
                p_c = _top_k_probs(sim_cal, glabels_cal, pids_cal, k=k, alpha=alpha, smoothing=sm)
                r_c = float(score_reward(decode_expected_reward(p_c), y_cal).mean())
                if r_c > best_cal_rew:
                    best_cal_rew = r_c
                    best_par = {"k": k, "alpha": alpha, "smoothing": sm}
                    best_cal_p = p_c

    assert best_par is not None and best_cal_p is not None
    tau_knn = fit_scalar_temp(best_cal_p, y_cal)
    del sim_cal, cal_qbags, best_cal_p
    gc.collect()
    print(f"      Internal Fold {cal_fold} selected {best_par} (reward={best_cal_rew:.6f}, tau={tau_knn:.3f})", flush=True)

    # Now compute similarity against ALL allowed training folds (0..max_train_fold)
    sim_inf, pids_all, glabels_all = compute_cosine_sim_matrix(
        knn_gallery, inf_qbags, inf_q_all, allowed_gallery_folds=set(range(max_train_fold + 1)),
    )
    n7, n8 = len(inf_splits["fold7"]), len(inf_splits["fold8"])
    p7 = apply_temp(_top_k_probs(sim_inf[:n7], glabels_all, pids_all, **best_par), tau_knn).astype(np.float64)
    p8 = apply_temp(_top_k_probs(sim_inf[n7 : n7 + n8], glabels_all, pids_all, **best_par), tau_knn).astype(np.float64)
    pt = apply_temp(_top_k_probs(sim_inf[n7 + n8 :], glabels_all, pids_all, **best_par), tau_knn).astype(np.float64)

    if not include_f07:
        emit_contract(
            OUT_ROOT, "KNN-REP-Q13", p7, p8, pt, ref_ids, y7,
            {
                "fit_folds": list(range(max_train_fold + 1)),
                "internal_tune_fold": cal_fold,
                "internal_tune_reward": round(best_cal_rew, 6),
                "params": best_par,
                "tau": round(tau_knn, 4),
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
        )
    return p7, p8, pt


def smoke_cpu() -> None:
    t0 = time.perf_counter()
    # 1. Verify Q13 setup + move swap
    s2 = "(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd];B[pd];W[dp])"
    p2 = parse_sgf_q13(s2)
    assert p2["hd"] == 2 and p2["swapped"] and p2["komi"] == 0.5 and len(p2["setup_b"]) == 2
    assert [m[0] for m in p2["moves"]] == ["W", "B", "W", "B"]

    # 2. Verify Q13 token_bags assigns pp, pd -> W and dd, dp -> B after swap
    b2_w, _ = token_bags_q13(p2, "W")
    b2_b, _ = token_bags_q13(p2, "B")
    assert any("b=pp/pd" in k for k in b2_w), f"Expected W own sequence pp/pd, got {b2_w}"
    assert any("b=dd/dp" in k for k in b2_b), f"Expected B own sequence dd/dp, got {b2_b}"

    # 3. Verify EXACT egocentric invariance of extract_40dim_ego_q13 under B<->W flip + target color flip
    moves_a = ";B[pd];W[dd];B[pp];W[dp];B[cn];W[fq];B[dj];W[qf];B[nc];W[rd];B[qc];W[qi]"
    moves_b = moves_a.replace(";B[", ";X[").replace(";W[", ";B[").replace(";X[", ";W[")
    va = extract_40dim_ego_q13(parse_sgf_q13(f"(;SZ[19]{moves_a})"), "W")
    vb = extract_40dim_ego_q13(parse_sgf_q13(f"(;SZ[19]{moves_b})"), "B")
    max_diff = float(np.max(np.abs(va - vb)))
    assert max_diff < 1e-6, f"Egocentric invariance failed! max_diff={max_diff}"

    # 4. Verify HD=1 komi=0.5 & shift metadata
    p1 = parse_sgf_q13(f"(;SZ[19]HD[1]KM[6.5]{moves_a})")
    assert p1["komi"] == 0.5 and not p1["swapped"]
    _, sh1 = extract_response_and_shift_q13(p1, "W")
    assert sh1[1] == 1.0 and sh1[5] == 0.5 and sh1[13] == 1.0

    # 5. Verify ref IDs & inf_hd_lut load cleanly for all 2,348 inference questions
    ids = load_ref_ids()
    assert len(ids["fold7"]) == 1148 and len(ids["fold8"]) == 400 and len(ids["test"]) == 800
    inf_sp, _vh = load_inf_splits_and_hd(ids)
    assert sum(len(q["games"]) for q in inf_sp["fold7"]) == 14350
    assert sum(len(q["games"]) for q in inf_sp["fold8"]) == 5000
    assert sum(len(q["games"]) for q in inf_sp["test"]) == 10000
    print(f"OB_SHIFT_KNN_Q13 SMOKE-CPU PASS (Q13 HD=1/2 swap + KNN swap + Ego-40D invariance max_diff={max_diff:.1e} + 29,350 inf_hd aligned) [{time.perf_counter()-t0:.2f}s]", flush=True)


def run_all(workers: int = 3, include_f07: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    t0 = time.perf_counter()
    max_fold = 7 if include_f07 else 6
    ref_ids = load_ref_ids()
    inf_splits, val_hashes = load_inf_splits_and_hd(ref_ids)
    y7 = None
    if not include_f07:
        truth7 = json.loads(FOLD7_TRUTH.read_text(encoding="utf-8-sig"))
        y7 = np.asarray([RANKS.index(truth7[q]["rank"]) for q in ref_ids["fold7"]], dtype=np.int32)

    print(f"[Q13 Pipeline] Streaming v1.1 Folds 0..{max_fold} (workers={workers})...", flush=True)
    by_fold, knn_gallery, load_audit = stream_v11_rank_by_rank(
        max_train_fold=max_fold, val_hashes=val_hashes, workers=workers,
    )
    print(f"      Loader audit: {json.dumps({k: v for k, v in load_audit.items() if 'skipped' in k or 'parsed' in k})}", flush=True)

    res = run_ob2_and_shift(by_fold, inf_splits, ref_ids, y7, max_train_fold=max_fold, workers=workers, include_f07=include_f07)
    p7_k, p8_k, pt_k = run_knn_rep(by_fold, knn_gallery, inf_splits, ref_ids, y7, max_train_fold=max_fold, workers=workers, include_f07=include_f07)
    res["KNN-REP-Q13"] = (p7_k, p8_k, pt_k)
    print(f"DONE Q13 OB2/SHIFT/KNN in {time.perf_counter()-t0:.1f}s -> {OUT_ROOT}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    if args.smoke_cpu:
        smoke_cpu()
    if args.train:
        run_all(workers=args.workers, include_f07=False)


if __name__ == "__main__":
    main()
