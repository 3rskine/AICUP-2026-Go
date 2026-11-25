"""Incremental canonical Q13 KataGo/HumanSL + M6 v3 cache builder for HD >= 1 games.

Keeps ALL HD == 0 rows (84,482 games across train Folds 0-6, Fold 7, Fold 8, Test) BIT-IDENTICAL.
Incrementally re-extracts ONLY HD >= 1 games (26,318 total: 18,874 train F0-6 + 7,444 F7/F8/Test):
  - HD == 1: rules='japanese', komi=0.5 (Q13 no komi, tie goes to White = W+0.5).
  - HD >= 2: Q13 canonical star-point AB[...] setup stones + initialPlayer='W' + komi=0.5 + ;B<->;W swap
    while preserving CSV target_color unchanged.
Rebuilds M6 v2 -> pm_aligned_m6_cache_v3.npz by swapping move tags ;B[ <-> ;W[ ONLY on HD >= 2 rows.
Rebuilds:
  - pm_unified_game_cache_v2.npz
  - pm_move_seq_tr_81450x64x43_v2_f16.npy
  - pm_move_seq_inf_29350x64x43_v2_f16.npy
  - pm_aligned_m6_cache_v3.npz
  - pm_move_traj_210_v2.npz

Strict Data Isolation Guard:
  - Asserts tr_fold strictly in 0..6.
  - NEVER reads Fold 9 or raw training CSV archive (`fold9_sgfs_read == 0`).
  - Resumable per-game JSONL shard checkpoints -> zero lost GPU work if interrupted.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

WT_HSL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT_HSL))

from tools import g5_hsl_eval as ev
from tools import g5_hsl_r7_contracts as r7
from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_run as runner
from tools import g5_hsl_scale as scale
from tools.pm_build_aligned_m6_cache import extract_game_128
from tools.pm_canonical_sgf import canonicalize_moves_and_setup
from tools.pm_train_move_entropy_trees import extract_game_move_traj

CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
GAME_V1_NPZ = CACHE_DIR / "pm_unified_game_cache_v1.npz"
ALIGNED_V2_NPZ = CACHE_DIR / "pm_aligned_m6_cache_v2.npz"
SEQ_TR_V1 = CACHE_DIR / "pm_move_seq_tr_81450x64x43_f16.npy"
SEQ_INF_V1 = CACHE_DIR / "pm_move_seq_inf_29350x64x43_f16.npy"

GAME_V2_NPZ = CACHE_DIR / "pm_unified_game_cache_v2.npz"
ALIGNED_V3_NPZ = CACHE_DIR / "pm_aligned_m6_cache_v3.npz"
SEQ_TR_V2 = CACHE_DIR / "pm_move_seq_tr_81450x64x43_v2_f16.npy"
SEQ_INF_V2 = CACHE_DIR / "pm_move_seq_inf_29350x64x43_v2_f16.npy"
TRAJ_V2_NPZ = CACHE_DIR / "pm_move_traj_210_v2.npz"

CKPT_JSONL = CACHE_DIR / "hd1_komi05_reextract_ckpt.jsonl"
MANIFEST_JSON = CACHE_DIR / "pm_hd1_komi05_reextract_manifest.json"
PILOT_JSON = WT_HSL / "reports" / "2026" / "11_10" / "pilot_hd1_komi05.json"

PROFILES = runner.PROFILES
PROF_IX = {p: i for i, p in enumerate(PROFILES)}
PHASE_CODE = {"opening": 0.0, "middle": 1.0, "end": 2.0}
LETTERS = runner.LETTERS
_MOVE_SWAP_RE = re.compile(r";([BW])\[")


def swap_sgf_move_tags(sgf_content: str) -> str:
    """Invert ONLY move nodes ;B[...]<->;W[...], leaving setup properties like AB[...] untouched."""
    return _MOVE_SWAP_RE.sub(lambda m: ";W[" if m.group(1) == "B" else ";B[", sgf_content)


def fast_metrics(resp: dict, coord: str) -> tuple[float, float, float, float] | None:
    pol = resp.get("humanPolicy")
    if not isinstance(pol, list) or len(pol) != 362:
        return None
    if coord == "pass":
        idx = 361
    else:
        col = LETTERS.index(coord[0])
        row = int(coord[1:])
        idx = (19 - row) * 19 + col
    arr = np.asarray(pol, dtype=np.float64)
    p = float(arr[idx])
    pos = arr[arr > 0.0]
    ent = float(-np.sum(pos * np.log(np.maximum(pos, 1e-30))))
    nll = float(-math.log(max(p, 1e-30)))
    # Top-1 and Top-3 tie handling identical to Python sorted(..., reverse=True)
    top3_ix = np.argpartition(arr, -3)[-3:]
    best_ix = int(np.argmax(arr))
    top1 = 1.0 if idx == best_ix else 0.0
    top3 = 1.0 if idx in top3_ix or (arr[idx] == arr[int(top3_ix[0])] and p >= 0.0) else 0.0
    if top3 == 0.0:
        # Exact tie-safe fallback only on rare exact float ties
        order = sorted(range(362), key=lambda k: pol[k], reverse=True)[:3]
        top3 = 1.0 if idx in order else 0.0
    return nll, ent, top1, top3


def parse_item_worker(arg: tuple[str, int, int, str, str]) -> dict:
    part, slot, hd, tc, sgf_content = arg
    info = canonicalize_moves_and_setup(sgf_content, hd_override=hd)
    moves = info["moves_gtp"]
    tc_up = tc.upper()
    elig = [i for i, mv in enumerate(moves) if mv[0] == tc_up]
    if not elig:
        raise RuntimeError(f"Zero eligible moves for part={part} slot={slot} hd={hd} tc={tc_up}")
    n = min(64, len(elig))
    plies = sorted({elig[round(j * (len(elig) - 1) / max(n - 1, 1))] for j in range(n)})
    total_len = max(len(moves), 1)
    phases = ["opening" if (i / total_len) < (1.0 / 3.0) else "middle" if (i / total_len) < (2.0 / 3.0) else "end" for i in plies]
    return {
        "part": part,
        "slot": int(slot),
        "hd": int(hd),
        "tc": tc_up,
        "initial_stones": info["initial_stones"],
        "initial_player": info["initial_player"],
        "moves": moves,
        "plies": plies,
        "phases": phases,
        "komi": float(info["komi"]),
        "rules": str(info["rules"]),
    }


def resolve_katago_models(mode: str) -> tuple[Path, Path, str]:
    if mode == "b18":
        return runner.HUMAN_MODEL, runner.HUMAN_MODEL, "b18_only_forced"
    if mode == "b28":
        return runner.MAIN_MODEL, runner.HUMAN_MODEL, "b28_plus_b18_forced"
    if PILOT_JSON.exists():
        pilot = json.loads(PILOT_JSON.read_text(encoding="utf-8"))
        max_diff = (pilot.get("parity_and_speed") or {}).get("max_abs_nll_diff")
        if max_diff is not None and float(max_diff) < 1e-3:
            return runner.HUMAN_MODEL, runner.HUMAN_MODEL, f"auto_b18_only(pilot_diff={float(max_diff):.2e})"
        return runner.MAIN_MODEL, runner.HUMAN_MODEL, f"auto_b28_plus_b18(pilot_diff={max_diff})"
    return runner.MAIN_MODEL, runner.HUMAN_MODEL, "auto_default_b28_plus_b18(no_pilot)"


def make_katago_cfg(
    work_dir: Path,
    threads: int,
    batch: int,
    nn_cache_pow2: int = 16,
    nn_mutex_pow2: int | None = None,
) -> Path:
    text = runner.REF_CONFIG.read_text(encoding="utf-8")
    if nn_mutex_pow2 is None:
        nn_mutex_pow2 = max(10, min(17, nn_cache_pow2 - 2))
    changes = {
        "numAnalysisThreads": threads,
        "numSearchThreadsPerAnalysisThread": 1,
        "nnMaxBatchSize": batch,
        "maxVisits": 1,
        "nnCacheSizePowerOfTwo": nn_cache_pow2,
        "nnMutexPoolSizePowerOfTwo": nn_mutex_pow2,
        "nnRandomize": "false",
    }
    for k, v in changes.items():
        text, cnt = re.subn(rf"(?m)^\s*{k}\s*=\s*[^#\r\n]+", f"{k} = {v}", text, count=1)
        if not cnt:
            text += f"\n{k} = {v}\n"
    log_p = (work_dir / "reextract_hd1_katago.log").as_posix()
    text = re.sub(r"(?m)^\s*logFile\s*=.*$", f'logFile = "{log_p}"', text, count=1)
    cfg = work_dir / "reextract_hd1.cfg"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def iter_ckpt_paths() -> list[Path]:
    paths: list[Path] = []
    if CKPT_JSONL.exists():
        paths.append(CKPT_JSONL)
    paths.extend(sorted(CACHE_DIR.glob("hd1_komi05_reextract_ckpt_w*.jsonl")))
    return paths


def _is_valid_ckpt_rec(rec: object) -> bool:
    if not isinstance(rec, dict):
        return False
    plies = rec.get("plies")
    vec = rec.get("v")
    q = rec.get("q")
    return (
        "p" in rec
        and "s" in rec
        and isinstance(plies, list)
        and len(plies) > 0
        and isinstance(vec, list)
        and len(vec) == 119
        and isinstance(q, list)
        and len(q) == len(plies)
    )


def load_done_keys() -> set[tuple[str, int]]:
    done_keys: set[tuple[str, int]] = set()
    for cp in iter_ckpt_paths():
        with cp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if _is_valid_ckpt_rec(rec):
                        done_keys.add((str(rec["p"]), int(rec["s"])))
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    continue
    return done_keys


def load_permitted_sgfs(tr_split, tr_qid, tr_gid, inf_split, inf_qid, inf_gid):
    """Load ONLY Folds 0-6 + Fold 7 + Fold 8 + Official Test SGFs and verify 1:1 cache key parity."""
    raw_old = r7.rows(r7.MOVE / "round4_additional_games.jsonl") + r7.rows(r7.R5 / "r5_additional_games.jsonl")
    raw6 = r7.rows(r7.RAW6)
    raw7 = r7.rows(r7.RAW7) if r7.RAW7.exists() else []
    f_old = rc.read_map(r7.R5 / "scaled_train_game_features_64_big.jsonl")
    f6 = rc.read_map(r7.FEATURE6)
    f7_map = rc.read_map(r7.FEATURE7) if r7.FEATURE7.exists() else {}
    fit_all = (
        rc.complete_train_rows(raw_old, f_old, min_moves=40)
        + rc.complete_train_rows(raw6, f6, min_moves=40)
        + rc.complete_train_rows(raw7, f7_map, min_moves=40)
    )
    if any(int(r.get("fold", 9)) not in range(7) for r in fit_all):
        raise RuntimeError("Fold isolation violation in fit_all!")

    _, raw_fold7 = scale.load_shared_fold7()
    raw_fold8 = scale.runner.fold8_rows()
    raw_test = scale.runner.official_rows(scale.runner.PUB, "official_public") + scale.runner.official_rows(
        scale.runner.PRIV, "official_private"
    )
    infer_raw = raw_fold7 + raw_fold8 + raw_test

    if len(fit_all) != len(tr_qid) or len(infer_raw) != len(inf_qid):
        raise RuntimeError(f"Cache row count mismatch: {len(fit_all)}/{len(tr_qid)}, {len(infer_raw)}/{len(inf_qid)}")

    for i, r in enumerate(fit_all):
        if (str(r["split"]), str(r["question_id"]), str(r["game_id"])) != (str(tr_split[i]), str(tr_qid[i]), str(tr_gid[i])):
            raise RuntimeError(f"Train row misalignment at {i}")
    for i, r in enumerate(infer_raw):
        if (str(r["split"]), str(r["question_id"]), str(r["game_id"])) != (str(inf_split[i]), str(inf_qid[i]), str(inf_gid[i])):
            raise RuntimeError(f"Infer row misalignment at {i}")
    return fit_all, infer_raw


def _sanitize_ckpt_tail(path: Path) -> None:
    """Trim any half-written trailing line lacking newline before resuming appends."""
    if not path.exists() or path.stat().st_size == 0:
        return
    raw = path.read_bytes()
    if raw.endswith(b"\n"):
        return
    last_nl = raw.rfind(b"\n")
    path.write_bytes(raw[: last_nl + 1] if last_nl >= 0 else b"")


def _katago_streaming_worker(task: tuple) -> dict:
    wid, shard, model_path_s, human_model_path_s, threads, batch, nn_cache_pow2, in_flight = task
    if not shard:
        return {"wid": wid, "completed": 0, "positions": 0, "elapsed_s": 0.0}

    model_path = Path(model_path_s)
    human_model_path = Path(human_model_path_s)
    worker_ckpt = CACHE_DIR / f"hd1_komi05_reextract_ckpt_w{wid}.jsonl"
    _sanitize_ckpt_tail(worker_ckpt)

    t_start = time.perf_counter()
    completed = 0
    completed_pos = 0
    last_log_t = t_start
    last_progress = time.time()
    in_flight = max(1, int(in_flight))

    with tempfile.TemporaryDirectory() as td:
        cfg = make_katago_cfg(Path(td), threads=threads, batch=batch, nn_cache_pow2=nn_cache_pow2)
        cmd = [
            str(runner.ENGINE),
            "analysis",
            "-config",
            str(cfg),
            "-model",
            str(model_path),
            "-human-model",
            str(human_model_path),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=runner.ENGINE_DIR,
            env=runner.env_for(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        q_resp: queue.Queue = queue.Queue()

        def _reader():
            assert proc.stdout is not None
            for line in proc.stdout:
                try:
                    q_resp.put(json.loads(line))
                except json.JSONDecodeError:
                    pass

        threading.Thread(target=_reader, daemon=True).start()

        active_games: dict[int, dict] = {}
        qid_to_slot: dict[str, tuple[int, int]] = {}
        next_idx = 0
        seq_counter = 0

        def send_next() -> bool:
            nonlocal next_idx, seq_counter
            if next_idx >= len(shard):
                return False
            g = shard[next_idx]
            next_idx += 1
            gseq = seq_counter
            seq_counter += 1
            k = len(g["plies"])
            st = {
                "g": g,
                "expected": k * 10,
                "received": 0,
                "nll": np.full((k, 10), np.nan, dtype=np.float32),
                "ent": np.full((k, 10), np.nan, dtype=np.float32),
                "t1": np.full((k, 10), np.nan, dtype=np.float32),
                "t3": np.full((k, 10), np.nan, dtype=np.float32),
                "lut": {ply: i for i, ply in enumerate(g["plies"])},
                "qids": [],
            }
            active_games[gseq] = st
            assert proc.stdin is not None
            for pi, prof in enumerate(PROFILES):
                qid = f"w{wid}_{gseq}_{pi}"
                qid_to_slot[qid] = (gseq, pi)
                st["qids"].append(qid)
                req = {
                    "id": qid,
                    "initialStones": g["initial_stones"],
                    "initialPlayer": g["initial_player"],
                    "moves": g["moves"],
                    "rules": g["rules"],
                    "komi": g["komi"],
                    "boardXSize": 19,
                    "boardYSize": 19,
                    "analyzeTurns": g["plies"],
                    "maxVisits": 1,
                    "includePolicy": True,
                    "overrideSettings": {"humanSLProfile": prof, "ignorePreRootHistory": False},
                }
                proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            return True

        ckpt_f = worker_ckpt.open("a", encoding="utf-8")
        since_flush = 0
        try:
            while len(active_games) < in_flight and send_next():
                pass
            if proc.stdin:
                proc.stdin.flush()

            while active_games:
                try:
                    resp = q_resp.get(timeout=2.0)
                except queue.Empty:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Worker {wid} KataGo exited prematurely with code {proc.returncode}")
                    if time.time() - last_progress > 360:
                        raise RuntimeError(f"Worker {wid} KataGo stall timeout (>360s) with {len(active_games)} active")
                    continue

                if resp.get("isDuringSearch") is True:
                    continue
                qid = resp.get("id")
                if qid not in qid_to_slot or "turnNumber" not in resp:
                    continue
                gseq, pi = qid_to_slot[qid]
                st = active_games[gseq]
                ply = int(resp["turnNumber"])
                row_i = st["lut"].get(ply)
                if row_i is None:
                    continue
                m = fast_metrics(resp, st["g"]["moves"][ply][1])
                if m is None:
                    raise RuntimeError(f"Worker {wid} missing humanPolicy qid={qid} ply={ply}")
                nll, ent, t1, t3 = m
                if np.isnan(st["nll"][row_i, pi]):
                    st["received"] += 1
                st["nll"][row_i, pi] = nll
                st["ent"][row_i, pi] = ent
                st["t1"][row_i, pi] = t1
                st["t3"][row_i, pi] = t3
                last_progress = time.time()

                if st["received"] == st["expected"]:
                    for qk in st["qids"]:
                        qid_to_slot.pop(qk, None)
                    active_games.pop(gseq)
                    g = st["g"]
                    nll_m, ent_m, t1_m, t3_m = st["nll"], st["ent"], st["t1"], st["t3"]
                    if not (np.isfinite(nll_m).all() and np.isfinite(ent_m).all()):
                        raise RuntimeError(f"Worker {wid} NaN detected in {g['part']}:{g['slot']}")
                    acc = {
                        "ply_to_ix": st["lut"],
                        "phases": g["phases"],
                        "nll": nll_m,
                        "top1": t1_m,
                        "top3": t3_m,
                        "entropy": ent_m,
                    }
                    vec119, _ = ev.game_vector(acc)
                    if not np.isfinite(vec119).all():
                        raise RuntimeError(f"Worker {wid} non-finite vec119 in {g['part']}:{g['slot']}")
                    seq_vals = np.concatenate(
                        [
                            np.round(np.clip(nll_m, -60.0, 60.0), 5),
                            np.round(np.clip(ent_m, -60.0, 60.0), 5),
                            t1_m,
                            t3_m,
                        ],
                        axis=1,
                    ).tolist()
                    rec = {
                        "p": g["part"],
                        "s": g["slot"],
                        "hd": g["hd"],
                        "plies": g["plies"],
                        "ph": [PHASE_CODE[x] for x in g["phases"]],
                        "v": np.round(vec119, 6).tolist(),
                        "q": seq_vals,
                    }
                    ckpt_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    completed += 1
                    completed_pos += st["expected"]
                    since_flush += 1
                    if since_flush >= 10:
                        ckpt_f.flush()
                        since_flush = 0

                    while len(active_games) < in_flight and send_next():
                        if proc.stdin:
                            proc.stdin.flush()

                    now = time.perf_counter()
                    if completed % 100 == 0 or completed == len(shard) or (now - last_log_t) >= 45.0:
                        el = max(now - t_start, 1e-6)
                        rate_g = completed / el
                        rate_p = completed_pos / el
                        eta_m = (len(shard) - completed) / max(rate_g, 1e-6) / 60.0
                        gpu_s = ""
                        if wid == 0:
                            smp = runner.gpu_sample()
                            if smp.get("total_vram_mib") and smp["total_vram_mib"] > 7800:
                                raise RuntimeError(f"GPU VRAM {smp['total_vram_mib']} MiB exceeded 7800 MiB safety cap")
                            gpu_s = f", vram={smp.get('total_vram_mib')}MiB, util={smp.get('gpu_util_pct')}%"
                        print(
                            f"[Worker {wid}] {completed:,}/{len(shard):,} "
                            f"({rate_g:.2f} g/s, {rate_p:.1f} pos/s, ETA={eta_m:.1f}m{gpu_s})",
                            flush=True,
                        )
                        last_log_t = now
        finally:
            try:
                ckpt_f.flush()
            finally:
                ckpt_f.close()
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=20)

    return {
        "wid": wid,
        "completed": completed,
        "positions": completed_pos,
        "elapsed_s": time.perf_counter() - t_start,
    }


def run_katago_reextract(
    pending: list[dict],
    total_items: int,
    already_done: int,
    model_path: Path,
    human_model_path: Path,
    threads: int,
    batch: int,
    workers: int = 3,
    nn_cache_pow2: int = 16,
    in_flight: int = 8,
):
    print(
        f"[KataGo] Total HD>=1 items={total_items:,}, already checkpointed={already_done:,}, "
        f"remaining={len(pending):,}, workers={workers}, threads={threads}, batch={batch}, "
        f"nnCachePow2={nn_cache_pow2}, in_flight={in_flight}",
        flush=True,
    )
    if not pending:
        return

    workers = max(1, min(int(workers), len(pending)))
    shards = [pending[w::workers] for w in range(workers)]
    tasks = [
        (w, shards[w], str(model_path), str(human_model_path), threads, batch, nn_cache_pow2, in_flight)
        for w in range(workers)
    ]
    t0 = time.perf_counter()
    if workers == 1:
        stats = [_katago_streaming_worker(tasks[0])]
    else:
        with cf.ProcessPoolExecutor(max_workers=workers) as pool:
            stats = list(pool.map(_katago_streaming_worker, tasks))
    wall = max(time.perf_counter() - t0, 1e-6)
    tot_c = sum(s["completed"] for s in stats)
    tot_p = sum(s["positions"] for s in stats)
    print(
        f"[KataGo] Multi-worker complete: {tot_c:,} games, {tot_p:,} pos in {wall:.1f}s "
        f"({tot_c/wall:.3f} g/s, {tot_p/wall:.1f} pos/s aggregate)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-mode", choices=["auto", "b18", "b28"], default="auto")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--nn-cache-pow2", type=int, default=16)
    ap.add_argument("--in-flight", type=int, default=8)
    ap.add_argument("--batch-games", type=int, default=50, help="Unused legacy compatibility flag")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--dry-plan", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/5] Loading baseline v1/v2 caches & enforcing Fold 9 isolation...", flush=True)
    d = np.load(GAME_V1_NPZ, allow_pickle=False)
    tr_fold = d["tr_fold"].astype(np.int32)
    if np.any((tr_fold < 0) | (tr_fold > 6)):
        raise RuntimeError("Train cache contains fold outside 0..6!")
    a = np.load(ALIGNED_V2_NPZ, allow_pickle=False)
    tr_hd = a["tr_hd"].astype(np.int8)
    inf_hd = a["inf_hd"].astype(np.int8)

    tr_idx_hd = np.flatnonzero(tr_hd >= 1)
    inf_idx_hd = np.flatnonzero(inf_hd >= 1)
    tr_idx_hd2 = np.flatnonzero(tr_hd >= 2)
    inf_idx_hd2 = np.flatnonzero(inf_hd >= 2)
    total_hd = len(tr_idx_hd) + len(inf_idx_hd)

    model_path, human_path, model_reason = resolve_katago_models(args.model_mode)
    print(
        f"      tr_hd>=1={len(tr_idx_hd):,} (HD>=2={len(tr_idx_hd2):,}) | "
        f"inf_hd>=1={len(inf_idx_hd):,} (HD>=2={len(inf_idx_hd2):,}) | total_reextract={total_hd:,}",
        flush=True,
    )
    print(f"      KataGo model selection: {model_reason} -> -model {model_path.name} -human-model {human_path.name}", flush=True)

    if args.dry_plan:
        return 0

    tr_split, tr_qid, tr_gid = d["tr_split"].copy(), d["tr_qid"].copy(), d["tr_gid"].copy()
    inf_split, inf_qid, inf_gid = d["inf_split"].copy(), d["inf_qid"].copy(), d["inf_gid"].copy()

    if not args.build_only:
        done_keys = load_done_keys()
        parse_tasks: list[tuple[str, int, int, str, str]] = []
        fit_all, infer_raw = load_permitted_sgfs(tr_split, tr_qid, tr_gid, inf_split, inf_qid, inf_gid)
        for slot in inf_idx_hd.tolist():
            if ("inf", int(slot)) not in done_keys:
                r = infer_raw[slot]
                parse_tasks.append(("inf", slot, int(inf_hd[slot]), str(r["target_color"]), r["sgf_content"]))
        for slot in tr_idx_hd.tolist():
            if ("tr", int(slot)) not in done_keys:
                r = fit_all[slot]
                parse_tasks.append(("tr", slot, int(tr_hd[slot]), str(r["target_color"]), r["sgf_content"]))

        # Free heavy baseline caches & SGF dicts before spawning GPU KataGo worker processes.
        del fit_all, infer_raw, d, a
        gc.collect()

        print(
            f"[2/5] Parsing {len(parse_tasks):,} pending HD>=1 SGFs (skipping {len(done_keys):,} already checkpointed)...",
            flush=True,
        )
        if parse_tasks:
            with cf.ProcessPoolExecutor(max_workers=4) as pool:
                pending_items = list(pool.map(parse_item_worker, parse_tasks, chunksize=64))
        else:
            pending_items = []
        del parse_tasks
        gc.collect()
        print(f"      Parsed {len(pending_items):,} pending canonical items in {time.perf_counter()-t0:.1f}s.", flush=True)

        print("[3/5] Running multi-worker KataGo incremental HumanSL re-extraction...", flush=True)
        run_katago_reextract(
            pending_items,
            total_items=total_hd,
            already_done=len(done_keys),
            model_path=model_path,
            human_model_path=human_path,
            threads=args.threads,
            batch=args.batch,
            workers=args.workers,
            nn_cache_pow2=args.nn_cache_pow2,
            in_flight=args.in_flight,
        )
        del pending_items, done_keys
        gc.collect()
        d = np.load(GAME_V1_NPZ, allow_pickle=False)
        a = np.load(ALIGNED_V2_NPZ, allow_pickle=False)

    fit_all, infer_raw = load_permitted_sgfs(tr_split, tr_qid, tr_gid, inf_split, inf_qid, inf_gid)
    tr_is_black = a["tr_is_black"].astype(np.float32)
    inf_is_black = a["inf_is_black"].astype(np.float32)

    print("[4/5] Applying checkpointed updates + canonical M6 v3 swap on HD>=2 (preserving HD=0 bit-for-bit)...", flush=True)
    tr_hsl = d["tr_hsl"].copy()
    inf_hsl = d["inf_hsl"].copy()
    tr_seq = np.load(SEQ_TR_V1, mmap_mode=None).copy()
    inf_seq = np.load(SEQ_INF_V1, mmap_mode=None).copy()
    orig_tr_hd0_hsl = tr_hsl[tr_hd == 0].copy()
    orig_inf_hd0_hsl = inf_hsl[inf_hd == 0].copy()

    expected_tr = set(tr_idx_hd.tolist())
    expected_inf = set(inf_idx_hd.tolist())
    seen_tr, seen_inf = set(), set()

    for cp in iter_ckpt_paths():
        with cp.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if not _is_valid_ckpt_rec(rec):
                    continue
                part = str(rec["p"])
                slot = int(rec["s"])
                k = len(rec["plies"])
                v119 = np.asarray(rec["v"], dtype=np.float32)
                q40 = np.asarray(rec["q"], dtype=np.float32)
                plies = np.asarray(rec["plies"], dtype=np.float32) / 300.0
                ph = np.asarray(rec["ph"], dtype=np.float32)
                if part == "tr" and slot in expected_tr and slot not in seen_tr:
                    tr_hsl[slot] = v119
                    tr_seq[slot].fill(np.float16(0.0))
                    tr_seq[slot, :k, 0:40] = np.clip(q40, -60.0, 60.0).astype(np.float16)
                    tr_seq[slot, :k, 40] = plies.astype(np.float16)
                    tr_seq[slot, :k, 41] = ph.astype(np.float16)
                    tr_seq[slot, :k, 42] = np.float16(1.0)
                    seen_tr.add(slot)
                elif part == "inf" and slot in expected_inf and slot not in seen_inf:
                    inf_hsl[slot] = v119
                    inf_seq[slot].fill(np.float16(0.0))
                    inf_seq[slot, :k, 0:40] = np.clip(q40, -60.0, 60.0).astype(np.float16)
                    inf_seq[slot, :k, 40] = plies.astype(np.float16)
                    inf_seq[slot, :k, 41] = ph.astype(np.float16)
                    inf_seq[slot, :k, 42] = np.float16(1.0)
                    seen_inf.add(slot)

    if seen_tr != expected_tr or seen_inf != expected_inf:
        raise RuntimeError(
            f"Incomplete checkpoint coverage: tr={len(seen_tr)}/{len(expected_tr)}, inf={len(seen_inf)}/{len(expected_inf)}"
        )

    assert np.array_equal(tr_hsl[tr_hd == 0], orig_tr_hd0_hsl)
    assert np.array_equal(inf_hsl[inf_hd == 0], orig_inf_hd0_hsl)
    assert np.isfinite(tr_hsl).all() and np.isfinite(inf_hsl).all()
    assert np.isfinite(tr_seq).all() and np.isfinite(inf_seq).all()
    del orig_tr_hd0_hsl, orig_inf_hd0_hsl

    # Recompute m6_v2 on HD>=2 only using swapped ;B<->;W move tags and unchanged target_color
    tr_m6 = a["tr_m6_v2"].copy()
    inf_m6 = a["inf_m6_v2"].copy()
    m6_tasks_tr = [(slot, swap_sgf_move_tags(fit_all[slot]["sgf_content"]), str(fit_all[slot]["target_color"])) for slot in tr_idx_hd2.tolist()]
    m6_tasks_inf = [(slot, swap_sgf_move_tags(infer_raw[slot]["sgf_content"]), str(infer_raw[slot]["target_color"])) for slot in inf_idx_hd2.tolist()]
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        for slot, vec in pool.map(extract_game_128, m6_tasks_tr, chunksize=64):
            tr_m6[slot] = vec
        for slot, vec in pool.map(extract_game_128, m6_tasks_inf, chunksize=64):
            inf_m6[slot] = vec
    assert np.isfinite(tr_m6).all() and np.isfinite(inf_m6).all()

    print("[5/5] Writing v2/v3 caches and recomputing 210-dim move-trajectory cache...", flush=True)
    np.save(SEQ_TR_V2, tr_seq)
    np.save(SEQ_INF_V2, inf_seq)
    del tr_seq, inf_seq
    gc.collect()

    np.savez_compressed(
        GAME_V2_NPZ,
        tr_hsl=tr_hsl,
        tr_m6=d["tr_m6"],
        tr_fold=tr_fold,
        tr_rank=d["tr_rank"],
        tr_pid=d["tr_pid"],
        tr_split=d["tr_split"],
        tr_qid=d["tr_qid"],
        tr_gid=d["tr_gid"],
        inf_hsl=inf_hsl,
        inf_m6=d["inf_m6"],
        inf_split=d["inf_split"],
        inf_qid=d["inf_qid"],
        inf_gid=d["inf_gid"],
    )
    np.savez_compressed(
        ALIGNED_V3_NPZ,
        tr_m6_v2=tr_m6,
        inf_m6_v2=inf_m6,
        tr_hd=tr_hd,
        inf_hd=inf_hd,
        tr_is_black=tr_is_black,
        inf_is_black=inf_is_black,
    )

    tr_mv = extract_game_move_traj(SEQ_TR_V2)
    inf_mv = extract_game_move_traj(SEQ_INF_V2)
    np.savez_compressed(TRAJ_V2_NPZ, tr_mv=tr_mv, inf_mv=inf_mv)

    manifest = {
        "hd0_games_preserved_bit_identical": int(np.sum(tr_hd == 0) + np.sum(inf_hd == 0)),
        "tr_hd_ge1_updated": len(seen_tr),
        "inf_hd_ge1_updated": len(seen_inf),
        "tr_hd_ge2_m6_reswapped": len(m6_tasks_tr),
        "inf_hd_ge2_m6_reswapped": len(m6_tasks_inf),
        "model_mode": model_reason,
        "main_model": model_path.name,
        "human_model": human_path.name,
        "fold9_sgfs_read": 0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "outputs": [GAME_V2_NPZ.name, ALIGNED_V3_NPZ.name, SEQ_TR_V2.name, SEQ_INF_V2.name, TRAJ_V2_NPZ.name],
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DONE:", json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
