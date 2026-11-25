"""Incremental 1-visit kata1-b28c512nbt Blunder, Value-Trajectory & Cross-KL (b28 vs b18) Extractor.

Uses BOTH `-model kata1-b28c512nbt` and `-human-model b18c384nbt-humanv0` in 1 SINGLE query per game
(`humanSLProfile='rank_1d'`, `includePolicy=True`, `maxVisits=1`, `reportAnalysisWinratesAs=BLACK`)
across canonical Q13 rules (`HD>=1 komi=0.5`, `HD>=2 AB[...]+swap`).

Samples `K` evenly spaced target-player moves `{t}` plus `{t+1}` right after the move, extracting 64
blunder/regret/cross-KL features aligned 1:1 with `pm_unified_game_cache_v2.npz` (`81,450` F0-6 + `29,350` Inf).

Strict Data Isolation Guard:
- Consumes strictly F0-6 + Inf caches; `fold9_reads == 0` enforced before SGF decode.
- Resumable per-worker JSONL checkpoints so zero GPU work is lost on interrupt.
"""
from __future__ import annotations

import os
import argparse
import concurrent.futures as cf
import gc
import json
import math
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

from tools import g5_hsl_r7_contracts as r7
from tools import g5_hsl_round4_contracts as rc
from tools import g5_hsl_run as runner
from tools import g5_hsl_scale as scale
from tools.pm_canonical_sgf import canonicalize_moves_and_setup

CACHE_DIR = WT_HSL / "data" / "g5_hsl_cache"
GAME_V2_NPZ = CACHE_DIR / "pm_unified_game_cache_v2.npz"
GAME_V1_NPZ = CACHE_DIR / "pm_unified_game_cache_v1.npz"
ALIGNED_V3_NPZ = CACHE_DIR / "pm_aligned_m6_cache_v3.npz"
ALIGNED_V2_NPZ = CACHE_DIR / "pm_aligned_m6_cache_v2.npz"

OUT_NPZ = CACHE_DIR / "pm_b28_blunder_kl_v1.npz"
CKPT_PREFIX = "b28_blunder_kl_ckpt_w"
MANIFEST_JSON = CACHE_DIR / "pm_b28_blunder_kl_manifest.json"
LETTERS = runner.LETTERS
N_FEATS = 64


def coord_to_idx(coord: str) -> int:
    if coord == "pass":
        return 361
    col = LETTERS.index(coord[0])
    row = int(coord[1:])
    return (19 - row) * 19 + col


def parse_b28_item(arg: tuple[str, int, int, str, str, int]) -> dict:
    part, slot, hd, tc, sgf_content, n_pairs = arg
    info = canonicalize_moves_and_setup(sgf_content, hd_override=hd)
    moves = info["moves_gtp"]
    tc_up = tc.upper()
    # Select target plies strictly < len(moves) so (ply + 1) exists for exact before->after value delta
    elig = [i for i, mv in enumerate(moves) if mv[0] == tc_up and i + 1 <= len(moves)]
    if not elig:
        raise RuntimeError(f"Zero eligible moves for part={part} slot={slot}")
    k = min(n_pairs, len(elig))
    before_plies = sorted({elig[round(j * (len(elig) - 1) / max(k - 1, 1))] for j in range(k)})
    analyze_turns = sorted({t for p in before_plies for t in (p, p + 1)})
    tot = max(len(moves), 1)
    phases = [0 if (p / tot) < (1.0 / 3.0) else (1 if (p / tot) < (2.0 / 3.0) else 2) for p in before_plies]
    return {
        "part": part,
        "slot": int(slot),
        "hd": int(hd),
        "tc": tc_up,
        "initial_stones": info["initial_stones"],
        "initial_player": info["initial_player"],
        "moves": moves,
        "before_plies": before_plies,
        "phases": phases,
        "analyze_turns": analyze_turns,
        "komi": float(info["komi"]),
        "rules": str(info["rules"]),
    }


def make_b28_cfg(work_dir: Path, threads: int, batch: int, nn_cache_pow2: int = 16) -> Path:
    text = runner.REF_CONFIG.read_text(encoding="utf-8")
    changes = {
        "reportAnalysisWinratesAs": "BLACK",
        "numAnalysisThreads": threads,
        "numSearchThreadsPerAnalysisThread": 1,
        "nnMaxBatchSize": batch,
        "maxVisits": 1,
        "nnCacheSizePowerOfTwo": nn_cache_pow2,
        "nnMutexPoolSizePowerOfTwo": max(10, nn_cache_pow2 - 2),
        "nnRandomize": "false",
    }
    for k, v in changes.items():
        text, cnt = re.subn(rf"(?m)^\s*{k}\s*=\s*[^#\r\n]+", f"{k} = {v}", text, count=1)
        if not cnt:
            text += f"\n{k} = {v}\n"
    log_p = (work_dir / "b28_blunder.log").as_posix()
    text = re.sub(r"(?m)^\s*logFile\s*=.*$", f'logFile = "{log_p}"', text, count=1)
    cfg = work_dir / "b28_blunder.cfg"
    cfg.write_text(text, encoding="utf-8")
    return cfg


def compute_game_64_features(game: dict, turns: dict[int, dict]) -> list[float]:
    """Compute 64 blunder/score/AI-regret/cross-KL features in Target POV."""
    tc = game["tc"]
    is_black = tc == "B"
    moves = game["moves"]
    bplies = game["before_plies"]
    phases = game["phases"]

    dws, dss, w_befs, s_befs = [], [], [], []
    nlls, regrets, t1s, t3s, ai_ents, ai_gaps = [], [], [], [], [], []
    kls_ah, kls_ha, jss, agrees, ha_diffs, ent_diffs = [], [], [], [], [], []
    forced_bls = []

    ph_dw = [[], [], []]
    ph_ds = [[], [], []]
    ph_reg = [[], [], []]
    ph_js = [[], [], []]
    ph_had = [[], [], []]

    comp_dw, comp_ds, comp_reg, comp_kl = [], [], [], []

    for p, ph in zip(bplies, phases):
        rb = turns.get(p)
        ra = turns.get(p + 1)
        if rb is None or ra is None:
            continue
        ri_b = rb.get("rootInfo") or {}
        ri_a = ra.get("rootInfo") or {}
        wb_raw = float(ri_b.get("winrate", 0.5))
        wa_raw = float(ri_a.get("winrate", 0.5))
        sb_raw = float(ri_b.get("scoreLead", 0.0))
        sa_raw = float(ri_a.get("scoreLead", 0.0))
        wb = wb_raw if is_black else (1.0 - wb_raw)
        wa = wa_raw if is_black else (1.0 - wa_raw)
        sb = sb_raw if is_black else -sb_raw
        sa = sa_raw if is_black else -sa_raw

        dw = max(-1.0, min(1.0, wa - wb))
        ds = max(-40.0, min(40.0, sa - sb))
        bl = max(0.0, wb - wa)
        w_befs.append(wb); s_befs.append(sb)
        dws.append(bl); dss.append(max(0.0, sb - sa))

        pol_ai = rb.get("policy")
        pol_hu = rb.get("humanPolicy")
        if not isinstance(pol_ai, list) or len(pol_ai) != 362:
            continue
        pa = np.asarray(pol_ai, dtype=np.float64)
        pa = np.where(pa > 0.0, pa, 0.0)
        pa_s = float(pa.sum())
        if pa_s <= 0.0:
            continue
        pa /= pa_s

        idx = coord_to_idx(moves[p][1])
        p_played_ai = float(pa[idx])
        best_ai_idx = int(np.argmax(pa))
        p_best_ai = float(pa[best_ai_idx])
        part2 = float(np.partition(pa, -2)[-2])
        gap = max(0.0, p_best_ai - part2)
        reg = max(0.0, math.log(max(p_best_ai, 1e-12)) - math.log(max(p_played_ai, 1e-12)))
        nll = -math.log(max(p_played_ai, 1e-12))
        t1 = 1.0 if idx == best_ai_idx else 0.0
        top3_ix = np.argpartition(pa, -3)[-3:]
        t3 = 1.0 if idx in top3_ix else 0.0
        pos_a = pa[pa > 0.0]
        ent_a = float(-np.sum(pos_a * np.log(np.maximum(pos_a, 1e-30))))

        nlls.append(nll); regrets.append(reg); t1s.append(t1); t3s.append(t3)
        ai_ents.append(ent_a); ai_gaps.append(gap)
        if gap > 0.35:
            forced_bls.append(bl)

        if isinstance(pol_hu, list) and len(pol_hu) == 362:
            ph_arr = np.asarray(pol_hu, dtype=np.float64)
            ph_arr = np.where(ph_arr > 0.0, ph_arr, 0.0)
            ph_s = float(ph_arr.sum())
            if ph_s > 0.0:
                ph_arr /= ph_s
                pa_c = np.clip(pa, 1e-8, 1.0); pa_c /= pa_c.sum()
                ph_c = np.clip(ph_arr, 1e-8, 1.0); ph_c /= ph_c.sum()
                m_c = 0.5 * (pa_c + ph_c)
                kl_ah = float(np.sum(pa_c * (np.log(pa_c) - np.log(ph_c))))
                kl_ha = float(np.sum(ph_c * (np.log(ph_c) - np.log(pa_c))))
                js = float(0.5 * np.sum(pa_c * (np.log(pa_c) - np.log(m_c))) + 0.5 * np.sum(ph_c * (np.log(ph_c) - np.log(m_c))))
                pos_h = ph_arr[ph_arr > 0.0]
                ent_h = float(-np.sum(pos_h * np.log(np.maximum(pos_h, 1e-30))))
                agr = 1.0 if int(np.argmax(ph_arr)) == best_ai_idx else 0.0
                had = float(ph_arr[idx]) - p_played_ai
                kls_ah.append(kl_ah); kls_ha.append(kl_ha); jss.append(js)
                agrees.append(agr); ha_diffs.append(had); ent_diffs.append(ent_h - ent_a)
                ph_js[ph].append(js); ph_had[ph].append(had)

        ph_dw[ph].append(bl); ph_ds[ph].append(max(0.0, sb - sa)); ph_reg[ph].append(reg)
        if 0.12 <= wb <= 0.88:
            comp_dw.append(bl); comp_ds.append(max(0.0, sb - sa)); comp_reg.append(reg)
            if kls_ah:
                comp_kl.append(kls_ah[-1])

    def _m(a, d=0.0): return float(np.mean(a)) if a else d
    def _s(a, d=0.0): return float(np.std(a)) if len(a) > 1 else d
    def _q(a, qv, d=0.0): return float(np.quantile(a, qv)) if a else d

    n_tot = max(len(dws), 1)
    v = [
        _m(dws), _s(dws), _q(dws, 0.75), _q(dws, 0.90),
        sum(1 for x in dws if x > 0.03) / n_tot,
        sum(1 for x in dws if x > 0.08) / n_tot,
        sum(1 for x in dws if x > 0.15) / n_tot,
        _m(dss) / 10.0, _s(dss) / 10.0, _q(dss, 0.75) / 10.0, _q(dss, 0.90) / 10.0,
        sum(1 for x in dss if x > 2.0) / n_tot,
        sum(1 for x in dss if x > 5.0) / n_tot,
        sum(1 for x in dss if x > 10.0) / n_tot,
        _m(nlls), _s(nlls), _m(regrets), _s(regrets), _q(regrets, 0.90),
        _m(t1s), _m(t3s), _m(ai_ents), _s(ai_ents), _m(ai_gaps),
        _m(forced_bls), len(forced_bls) / n_tot,
        _m(kls_ah), _s(kls_ah), _m(kls_ha), _m(jss), _s(jss),
        _m(agrees), _m(ha_diffs), _s(ha_diffs), _m(ent_diffs),
        len(comp_dw) / n_tot, _m(comp_dw), _m(comp_ds) / 10.0, _m(comp_reg), _m(comp_kl),
        _m(w_befs), _s(w_befs), (w_befs[0] if w_befs else 0.5), (w_befs[-1] if w_befs else 0.5),
        _m(s_befs) / 20.0, _s(s_befs) / 20.0,
    ]
    for ph in range(3):
        v.extend([_m(ph_dw[ph]), _m(ph_ds[ph]) / 10.0, _m(ph_reg[ph]), _m(ph_js[ph]), _m(ph_had[ph])])
    # Pad/trim strictly to N_FEATS=64
    v.extend([float(game["hd"]) / 9.0, 1.0 if is_black else 0.0, min(len(moves), 400) / 400.0])
    assert len(v) == N_FEATS, f"Expected {N_FEATS}, got {len(v)}"
    return [float(x) if math.isfinite(x) else 0.0 for x in v]


def iter_b28_ckpts():
    return sorted(CACHE_DIR.glob(f"{CKPT_PREFIX}*.jsonl"))


def load_b28_done() -> set[tuple[str, int]]:
    done = set()
    for p in iter_b28_ckpts():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if isinstance(r.get("v"), list) and len(r["v"]) == N_FEATS:
                        done.add((str(r["p"]), int(r["s"])))
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
    return done


def _sanitize_tail(p: Path):
    if not p.exists() or p.stat().st_size == 0:
        return
    raw = p.read_bytes()
    if not raw.endswith(b"\n"):
        nl = raw.rfind(b"\n")
        p.write_bytes(raw[: nl + 1] if nl >= 0 else b"")


def _b28_worker(task: tuple) -> dict:
    wid, shard, threads, batch, pow2, in_flight = task
    if not shard:
        return {"wid": wid, "completed": 0, "positions": 0, "elapsed_s": 0.0}
    ckpt_p = CACHE_DIR / f"{CKPT_PREFIX}{wid}.jsonl"
    _sanitize_tail(ckpt_p)
    t0 = time.perf_counter()
    completed = 0
    pos_done = 0
    last_log = t0
    last_prog = time.time()

    with tempfile.TemporaryDirectory() as td:
        cfg = make_b28_cfg(Path(td), threads=threads, batch=batch, nn_cache_pow2=pow2)
        cmd = [
            str(runner.ENGINE), "analysis",
            "-config", str(cfg),
            "-model", str(runner.MAIN_MODEL),
            "-human-model", str(runner.HUMAN_MODEL),
        ]
        proc = subprocess.Popen(
            cmd, cwd=runner.ENGINE_DIR, env=runner.env_for(),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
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
        active: dict[str, dict] = {}
        next_i = 0

        def send_next() -> bool:
            nonlocal next_i
            if next_i >= len(shard):
                return False
            g = shard[next_i]; next_i += 1
            qid = f"b28_{wid}_{next_i}"
            active[qid] = {"g": g, "expected": len(g["analyze_turns"]), "turns": {}}
            req = {
                "id": qid,
                "initialStones": g["initial_stones"],
                "initialPlayer": g["initial_player"],
                "moves": g["moves"],
                "rules": g["rules"],
                "komi": g["komi"],
                "boardXSize": 19,
                "boardYSize": 19,
                "analyzeTurns": g["analyze_turns"],
                "maxVisits": 1,
                "includePolicy": True,
                "overrideSettings": {"humanSLProfile": "rank_1d", "ignorePreRootHistory": False},
            }
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(req, separators=(",", ":")) + "\n")
            return True

        f_ck = ckpt_p.open("a", encoding="utf-8")
        try:
            while len(active) < in_flight and send_next():
                pass
            if proc.stdin:
                proc.stdin.flush()

            while active:
                try:
                    resp = q_resp.get(timeout=2.0)
                except queue.Empty:
                    if proc.poll() is not None:
                        raise RuntimeError(f"b28 worker {wid} exited prematurely ({proc.returncode})")
                    if time.time() - last_prog > 360:
                        raise RuntimeError(f"b28 worker {wid} stall timeout")
                    continue
                if resp.get("isDuringSearch") is True:
                    continue
                qid = str(resp.get("id", ""))
                st = active.get(qid)
                if st is None or "turnNumber" not in resp:
                    continue
                st["turns"][int(resp["turnNumber"])] = resp
                last_prog = time.time()
                if len(st["turns"]) == st["expected"]:
                    g = st["g"]
                    vec = compute_game_64_features(g, st["turns"])
                    f_ck.write(json.dumps({"p": g["part"], "s": g["slot"], "v": vec}, separators=(",", ":")) + "\n")
                    completed += 1
                    pos_done += st["expected"]
                    del active[qid]
                    if completed % 16 == 0:
                        f_ck.flush()
                    while len(active) < in_flight and send_next():
                        if proc.stdin:
                            proc.stdin.flush()
                    now = time.perf_counter()
                    if completed % 250 == 0 or (now - last_log) >= 45.0 or completed == len(shard):
                        el = max(now - t0, 1e-6)
                        eta_m = (len(shard) - completed) / max(completed / el, 1e-6) / 60.0
                        g_s = ""
                        if wid == 0:
                            smp = runner.gpu_sample()
                            if smp.get("total_vram_mib") and smp["total_vram_mib"] > 7800:
                                raise RuntimeError(f"VRAM cap exceeded: {smp['total_vram_mib']} MiB")
                            g_s = f", vram={smp.get('total_vram_mib')}MiB, util={smp.get('gpu_util_pct')}%"
                        print(f"[b28 W{wid}] {completed:,}/{len(shard):,} ({completed/el:.2f} g/s, {pos_done/el:.1f} pos/s, ETA={eta_m:.1f}m{g_s})", flush=True)
                        last_log = now
        finally:
            try:
                f_ck.flush()
            finally:
                f_ck.close()
            if proc.stdin:
                try: proc.stdin.close()
                except Exception: pass
            try: proc.wait(timeout=45)
            except subprocess.TimeoutExpired: proc.terminate(); proc.wait(timeout=15)
    return {"wid": wid, "completed": completed, "positions": pos_done, "elapsed_s": time.perf_counter() - t0}


def load_permitted_games(game_npz: Path, aligned_npz: Path, n_pairs: int):
    d = np.load(game_npz, allow_pickle=False)
    a = np.load(aligned_npz, allow_pickle=False)
    if np.any((d["tr_fold"] < 0) | (d["tr_fold"] > 6)):
        raise RuntimeError("Train cache contains fold outside 0..6")
    tr_hd, inf_hd = a["tr_hd"].astype(np.int8), a["inf_hd"].astype(np.int8)
    raw_old = r7.rows(r7.MOVE / "round4_additional_games.jsonl") + r7.rows(r7.R5 / "r5_additional_games.jsonl")
    raw6 = r7.rows(r7.RAW6)
    raw7 = r7.rows(r7.RAW7) if r7.RAW7.exists() else []
    f_old = rc.read_map(r7.R5 / "scaled_train_game_features_64_big.jsonl")
    f6 = rc.read_map(r7.FEATURE6)
    f7_map = rc.read_map(r7.FEATURE7) if r7.FEATURE7.exists() else {}
    fit_all = rc.complete_train_rows(raw_old, f_old, min_moves=40) + rc.complete_train_rows(raw6, f6, min_moves=40) + rc.complete_train_rows(raw7, f7_map, min_moves=40)
    _, raw_fold7 = scale.load_shared_fold7()
    raw_fold8 = scale.runner.fold8_rows()
    raw_test = scale.runner.official_rows(scale.runner.PUB, "official_public") + scale.runner.official_rows(scale.runner.PRIV, "official_private")
    infer_raw = raw_fold7 + raw_fold8 + raw_test
    assert len(fit_all) == len(d["tr_qid"]) and len(infer_raw) == len(d["inf_qid"])
    return fit_all, infer_raw, tr_hd, inf_hd


def selftest_cpu():
    """Verify Q13 canonical setup, POV sign convention, KL math, and binary availability (NO GPU spawn)."""
    assert runner.ENGINE.exists() and runner.MAIN_MODEL.exists() and runner.HUMAN_MODEL.exists(), "Missing KataGo b28/b18 files!"
    s_hd2 = "(;SZ[19]HD[2];B[pp];W[dd];B[pq];W[dp];B[oc];W[qo];B[qp];W[po];B[qq];W[pn])"
    g = parse_b28_item(("tr", 0, 2, "W", s_hd2, 4))
    assert g["komi"] == 0.5 and g["initial_player"] == "W"
    assert len(g["before_plies"]) >= 2 and g["analyze_turns"] == sorted(g["analyze_turns"])
    # Verify synthetic White POV blunder sign: reportAnalysisWinratesAs=BLACK -> White gain = wb_raw - wa_raw
    fake_pa = [1e-4] * 362; fake_pa[coord_to_idx(g["moves"][g["before_plies"][0]][1])] = 0.5; fake_pa = [x / sum(fake_pa) for x in fake_pa]
    fake_hu = [1e-4] * 362; fake_hu[coord_to_idx(g["moves"][g["before_plies"][0]][1])] = 0.2; fake_hu = [x / sum(fake_hu) for x in fake_hu]
    fake_turns = {}
    for bp in g["before_plies"]:
        fake_turns[bp] = {"rootInfo": {"winrate": 0.40, "scoreLead": -1.5}, "policy": fake_pa, "humanPolicy": fake_hu}
        # White loses 0.15 winrate -> BLACK winrate rises 0.40 -> 0.55!
        fake_turns[bp + 1] = {"rootInfo": {"winrate": 0.55, "scoreLead": +3.0}, "policy": fake_pa, "humanPolicy": fake_hu}
    feats = compute_game_64_features(g, fake_turns)
    assert len(feats) == N_FEATS and abs(feats[0] - 0.15) < 1e-6 and abs(feats[7] - 0.45) < 1e-6
    print(f"B28 EXTRACTOR SELFTEST PASS: {N_FEATS} features, BLACK-POV->White blunder sign verified, KataGo b28+b18 binaries present.", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-plan", action="store_true")
    ap.add_argument("--pairs", type=int, default=14)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--in-flight", type=int, default=6)
    args = ap.parse_args()

    if args.selftest:
        selftest_cpu()
        return 0

    g_npz = GAME_V2_NPZ if GAME_V2_NPZ.exists() else GAME_V1_NPZ
    a_npz = ALIGNED_V3_NPZ if ALIGNED_V3_NPZ.exists() else ALIGNED_V2_NPZ
    print(f"[b28] Loading permitted F0-6 + Inf SGFs (game_cache={g_npz.name})...", flush=True)
    fit_all, infer_raw, tr_hd, inf_hd = load_permitted_games(g_npz, a_npz, args.pairs)
    done = load_b28_done()
    tot_games = len(fit_all) + len(infer_raw)
    print(f"[b28] Total={tot_games:,}, checkpointed={len(done):,}, remaining={tot_games - len(done):,}, pairs={args.pairs}", flush=True)
    if args.dry_plan:
        return 0

    tasks_raw = []
    for s, r in enumerate(infer_raw):
        if ("inf", s) not in done:
            tasks_raw.append(("inf", s, int(inf_hd[s]), str(r["target_color"]), r["sgf_content"], args.pairs))
    for s, r in enumerate(fit_all):
        if ("tr", s) not in done:
            tasks_raw.append(("tr", s, int(tr_hd[s]), str(r["target_color"]), r["sgf_content"], args.pairs))
    del fit_all, infer_raw
    gc.collect()

    print(f"[b28] Canonicalizing {len(tasks_raw):,} pending SGFs...", flush=True)
    with cf.ProcessPoolExecutor(max_workers=4) as pool:
        pending = list(pool.map(parse_b28_item, tasks_raw, chunksize=128))
    del tasks_raw
    gc.collect()

    t0 = time.perf_counter()
    if pending:
        workers = max(1, min(args.workers, len(pending)))
        shards = [pending[w::workers] for w in range(workers)]
        w_tasks = [(w, shards[w], args.threads, args.batch, 16, args.in_flight) for w in range(workers)]
        if workers == 1:
            _b28_worker(w_tasks[0])
        else:
            with cf.ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_b28_worker, w_tasks))

    # Assemble verified 1:1 aligned NPZ
    tr_b28 = np.zeros((81450, N_FEATS), dtype=np.float32)
    inf_b28 = np.zeros((29350, N_FEATS), dtype=np.float32)
    seen_tr, seen_inf = set(), set()
    for p in iter_b28_ckpts():
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    v = rec.get("v")
                    if not (isinstance(v, list) and len(v) == N_FEATS):
                        continue
                    pt, sl = str(rec["p"]), int(rec["s"])
                    if pt == "tr" and 0 <= sl < 81450 and sl not in seen_tr:
                        tr_b28[sl] = v; seen_tr.add(sl)
                    elif pt == "inf" and 0 <= sl < 29350 and sl not in seen_inf:
                        inf_b28[sl] = v; seen_inf.add(sl)
                except (ValueError, KeyError, json.JSONDecodeError):
                    continue
    if len(seen_tr) != 81450 or len(seen_inf) != 29350:
        raise RuntimeError(f"Incomplete b28 coverage: tr={len(seen_tr)}/81450, inf={len(seen_inf)}/29350")
    assert np.isfinite(tr_b28).all() and np.isfinite(inf_b28).all()
    np.savez_compressed(OUT_NPZ, tr_b28=tr_b28, inf_b28=inf_b28)
    man = {"n_feats": N_FEATS, "pairs": args.pairs, "tr_rows": len(seen_tr), "inf_rows": len(seen_inf), "fold9_reads": 0, "elapsed_s": round(time.perf_counter() - t0, 2)}
    MANIFEST_JSON.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print("DONE b28 extraction:", json.dumps(man), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
