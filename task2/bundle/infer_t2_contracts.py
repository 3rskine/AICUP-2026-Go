#!/usr/bin/env python3
"""Fast GPU inference & contract exporter for the 3 newly trained T2 models:
  - RESNET-E4        (precomputed uint8 shards + D4 TTA + entropy-weighted log-prob aggregation)
  - HSL-TRUNK-SETMIL (KataGo v14 features + multi-set TTA covering all K games per question)
  - E5-EGO-SERESNET  (Ego bitpack features + entropy-weighted log-prob aggregation)

Emits standard contract folders (fold7_probs.npy, fold7_ids.csv, test_probs.npy, test_ids.csv)
100% ID-aligned with shared/t2_pool, ready to plug straight into t2_final_ensemble.py!
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BUNDLE = Path(__file__).resolve().parent
REPO = Path(r"c:\Users\<USER>\Desktop\AICUP-2026-Go")
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))

from data_adapters import HSL_SET_SIZE, RANKS, sgf_to_e5_inputs, sgf_to_hsl_inputs
from models.registry import build_model

FOLD7_Q_JSON = Path(r"<WORKSPACE>\NOPE_AICUP\dispatch\_shared_t2_fold7_questions.json")
FOLD7_TRUTH_JSON = REPO / "shared" / "splits" / "t2_fold7_truth.json"
OFFICIAL_TEST_DIR = Path(r"<WORKSPACE>\NOPE_AICUP\data\official_tests\task2")
SHARD_CACHE_ROOT = Path(r"<DATA_ROOT>\cache\t2_uint8_shards_f89_v1")
REF_CONTRACT = REPO / "shared" / "t2_pool" / "B28-KATAGO-SETMIL"

ADJ = math.exp(-1.0)
PAYOFF = np.where(
    np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 0,
    1.0,
    np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) == 1, ADJ, 0.0),
)


def read_ids(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [r["question_id"].strip() for r in csv.DictReader(f)]


def load_model_ckpt(model_name: str, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    model = build_model(model_name)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def aggregate_games(probs_k: np.ndarray, mode: str = "ent_geom", gamma: float = 1.0) -> np.ndarray:
    """Aggregate K per-game (K, 10) prob distributions into a single (10,) question prob."""
    p = np.clip(probs_k.astype(np.float64), 1e-7, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    if mode == "arith":
        out = p.mean(axis=0)
        return out / out.sum()
    # Entropy-weighted geometric mean (in log-prob space)
    ent = -(p * np.log(p)).sum(axis=1)  # [0, log(10)]
    conf = np.clip(1.0 - ent / math.log(10.0), 0.05, 1.0)
    w = (conf ** gamma) if gamma > 0 else np.ones(len(p), dtype=np.float64)
    w /= w.sum()
    logp = (w[:, None] * np.log(p)).sum(axis=0)
    logp -= logp.max()
    out = np.exp(logp)
    return out / out.sum()


def score_fold7(probs: np.ndarray, qids: list[str]) -> tuple[float, float]:
    truth = json.loads(FOLD7_TRUTH_JSON.read_text(encoding="utf-8"))
    y = np.array([RANKS.index(truth[q]["rank"]) for q in qids], dtype=np.int64)
    pred = np.argmax(probs @ PAYOFF.T, axis=1)
    d = np.abs(pred - y)
    rew = float(np.where(d == 0, 1.0, np.where(d == 1, ADJ, 0.0)).mean())
    acc = float((pred == y).mean())
    return rew, acc


def write_contract(out_dir: Path, p7: np.ndarray, ids7: list[str], pt: np.ndarray, idst: list[str], meta: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    p7 = np.clip(p7, 1e-7, 1.0); p7 /= p7.sum(axis=1, keepdims=True)
    pt = np.clip(pt, 1e-7, 1.0); pt /= pt.sum(axis=1, keepdims=True)
    np.save(out_dir / "fold7_probs.npy", p7.astype(np.float32))
    np.save(out_dir / "test_probs.npy", pt.astype(np.float32))
    for fn, ids in [("fold7_ids.csv", ids7), ("test_ids.csv", idst)]:
        with (out_dir / fn).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["question_id"])
            for q in ids:
                w.writerow([q])
    (out_dir / "contract.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ RESNET-E4
@torch.no_grad()
def _infer_resnet_shard_dir(model, shard_dir: Path, device: torch.device,
                            batch_size: int = 128, tta_n: int = 4) -> tuple[np.ndarray, list[dict]]:
    """Run RESNET-E4 over all shards in shard_dir with D4 TTA (4 or 8 transforms)."""
    x_paths = sorted(shard_dir.glob("shard_*_x.npy"))
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    all_probs = []
    all_metas = []
    for xp in x_paths:
        stem = xp.name[:-len("_x.npy")]
        x = np.load(xp, mmap_mode="r", allow_pickle=False)
        with (shard_dir / f"{stem}_meta.jsonl").open("r", encoding="utf-8") as f:
            metas = [json.loads(ln) for ln in f if ln.strip()]
        n = x.shape[0]
        probs = np.zeros((n, 10), dtype=np.float64)
        for s in range(0, n, batch_size):
            xb = torch.as_tensor(np.array(x[s:s + batch_size]), dtype=torch.float32, device=device)
            # D4 transforms
            transforms = []
            flips = (False,) if tta_n <= 4 else (False, True)
            ks = range(tta_n) if tta_n <= 4 else range(4)
            for fl in flips:
                base = torch.flip(xb, dims=[-1]) if fl else xb
                for k in ks:
                    transforms.append(torch.rot90(base, k, dims=(-2, -1)) if k else base)
            tot = torch.zeros((xb.shape[0], 10), dtype=torch.float64, device=device)
            for t in transforms:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    logits = model(t.contiguous())
                tot += torch.softmax(logits.float(), dim=1).double()
            probs[s:s + xb.shape[0]] = (tot / len(transforms)).cpu().numpy()
        all_probs.append(probs)
        all_metas.extend(metas)
    return np.concatenate(all_probs, axis=0), all_metas


def infer_resnet_e4(ckpt: Path, out_dir: Path, device: torch.device, tta_n: int = 4, batch_size: int = 128):
    t0 = time.perf_counter()
    ref7 = read_ids(REF_CONTRACT / "fold7_ids.csv")
    reft = read_ids(REF_CONTRACT / "test_ids.csv")
    model = load_model_ckpt("RESNET-E4", ckpt, device)

    # Fold 7: map (player_id, game_id) -> shard row index
    print(f"[RESNET-E4] inferring tune_fold_7 (tta={tta_n})...", flush=True)
    f7_board_p, f7_metas = _infer_resnet_shard_dir(model, SHARD_CACHE_ROOT / "tune_fold_7", device, batch_size, tta_n)
    key_to_idx = {(str(m["player_id"]), str(m["game_id"])): i for i, m in enumerate(f7_metas)}

    q_list = json.loads(FOLD7_Q_JSON.read_text(encoding="utf-8"))
    truth = json.loads(FOLD7_TRUTH_JSON.read_text(encoding="utf-8"))
    q_map = {q["question_id"]: q for q in q_list}

    p7_geom = np.zeros((len(ref7), 10), dtype=np.float64)
    p7_arith = np.zeros((len(ref7), 10), dtype=np.float64)
    miss = 0
    for qi, qid in enumerate(ref7):
        pid = str(truth[qid]["player_id"])
        idxs = []
        for g in q_map[qid]["games"]:
            k = (pid, str(g["game_id"]))
            if k in key_to_idx:
                idxs.append(key_to_idx[k])
            else:
                miss += 1
        assert idxs, f"no shard match for {qid}"
        p7_geom[qi] = aggregate_games(f7_board_p[idxs], mode="ent_geom", gamma=1.0)
        p7_arith[qi] = aggregate_games(f7_board_p[idxs], mode="arith")
    if miss:
        print(f"[RESNET-E4] warning: {miss} Fold-7 game keys missed")

    rew_g, acc_g = score_fold7(p7_geom, ref7)
    rew_a, acc_a = score_fold7(p7_arith, ref7)
    print(f"[RESNET-E4] Fold-7 ent_geom: reward={rew_g:.5f} acc={acc_g:.4f} | arith: reward={rew_a:.5f} acc={acc_a:.4f}", flush=True)
    best_mode = "ent_geom" if rew_g >= rew_a else "arith"
    p7 = p7_geom if best_mode == "ent_geom" else p7_arith

    # Official Test
    print(f"[RESNET-E4] inferring official_test (tta={tta_n})...", flush=True)
    t_board_p, t_metas = _infer_resnet_shard_dir(model, SHARD_CACHE_ROOT / "official_test", device, batch_size, tta_n)
    by_q: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(t_metas):
        by_q[str(m["question_id"])].append(i)
    pt = np.zeros((len(reft), 10), dtype=np.float64)
    for qi, qid in enumerate(reft):
        pt[qi] = aggregate_games(t_board_p[by_q[qid]], mode=best_mode, gamma=1.0)

    write_contract(out_dir, p7, ref7, pt, reft, {
        "model_id": out_dir.name, "arch": "RESNET-E4", "ckpt": str(ckpt),
        "tta": tta_n, "agg": best_mode, "fold7_reward": max(rew_g, rew_a),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    })
    print(f"[RESNET-E4] wrote contract -> {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ------------------------------------------------------------------ SGF loaders
def load_fold7_questions_by_id():
    q_list = json.loads(FOLD7_Q_JSON.read_text(encoding="utf-8"))
    return {q["question_id"]: [(g["sgf_content"], g["color"]) for g in q["games"]] for q in q_list}


def load_test_questions_by_id():
    out = {}
    for split in ("public", "private"):
        p = OFFICIAL_TEST_DIR / f"rank_prediction_test_{split}.csv"
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                qid = row["question_id"].strip()
                k = int(row["num_games"])
                out[qid] = [(row[f"sgf_{i}"], row[f"color_{i}"]) for i in range(1, k + 1)]
    return out


# ------------------------------------------------------------------ HSL-TRUNK-SETMIL
@torch.no_grad()
def _infer_hsl_questions(model, q_dict: dict, qids: list[str], device: torch.device,
                         batch_sets: int = 8) -> np.ndarray:
    """For each question with K games, cover all K games with ceil(K/4)*2 sets of 4 games and avg logits."""
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rng = np.random.default_rng(20261124)
    out = np.zeros((len(qids), 10), dtype=np.float64)
    t0 = time.perf_counter()

    # Cache unique (sgf_hash, color) features within each question
    for qi, qid in enumerate(qids):
        games = q_dict[qid]
        k = len(games)
        feats = [sgf_to_hsl_inputs(s, c) for s, c in games]
        sp_all = torch.stack([f[0] for f in feats])  # (K, 22, 19, 19)
        gl_all = torch.stack([f[1] for f in feats])  # (K, 19)

        # Build sets of size 4 covering all K games twice (deterministic + 1 shuffled pass)
        set_indices = []
        for pass_i in range(2):
            order = np.arange(k) if pass_i == 0 else rng.permutation(k)
            for s in range(0, k, HSL_SET_SIZE):
                chunk = list(order[s:s + HSL_SET_SIZE])
                while len(chunk) < HSL_SET_SIZE:
                    chunk.append(int(order[len(chunk) % k]))
                set_indices.append(chunk)

        sp_sets = torch.stack([sp_all[idx] for idx in set_indices])  # (S, 4, 22, 19, 19)
        gl_sets = torch.stack([gl_all[idx] for idx in set_indices])  # (S, 4, 19)
        logits_sum = np.zeros(10, dtype=np.float64)
        for s in range(0, len(set_indices), batch_sets):
            sp_b = sp_sets[s:s + batch_sets].to(device=device, dtype=torch.float32)
            gl_b = gl_sets[s:s + batch_sets].to(device=device, dtype=torch.float32)
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                lg = model(sp_b, gl_b)
            logits_sum += lg.float().cpu().numpy().sum(axis=0)
        mean_lg = logits_sum / len(set_indices)
        mean_lg -= mean_lg.max()
        p = np.exp(mean_lg); p /= p.sum()
        out[qi] = p
        if (qi + 1) % 200 == 0 or qi + 1 == len(qids):
            print(f"  [HSL] {qi+1}/{len(qids)} questions ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def infer_hsl(ckpt: Path, out_dir: Path, device: torch.device):
    t0 = time.perf_counter()
    ref7 = read_ids(REF_CONTRACT / "fold7_ids.csv")
    reft = read_ids(REF_CONTRACT / "test_ids.csv")
    model = load_model_ckpt("HSL-TRUNK-SETMIL", ckpt, device)

    print("[HSL-TRUNK-SETMIL] inferring Fold 7 (1148 questions)...", flush=True)
    p7 = _infer_hsl_questions(model, load_fold7_questions_by_id(), ref7, device)
    rew, acc = score_fold7(p7, ref7)
    print(f"[HSL-TRUNK-SETMIL] Fold-7 reward={rew:.5f} acc={acc:.4f}", flush=True)

    print("[HSL-TRUNK-SETMIL] inferring Official Test (800 questions)...", flush=True)
    pt = _infer_hsl_questions(model, load_test_questions_by_id(), reft, device)

    write_contract(out_dir, p7, ref7, pt, reft, {
        "model_id": out_dir.name, "arch": "HSL-TRUNK-SETMIL", "ckpt": str(ckpt),
        "fold7_reward": rew, "elapsed_sec": round(time.perf_counter() - t0, 1),
    })
    print(f"[HSL-TRUNK-SETMIL] wrote contract -> {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ------------------------------------------------------------------ E5-EGO-SERESNET
@torch.no_grad()
def _infer_e5_questions(model, q_dict: dict, qids: list[str], device: torch.device,
                        batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    p_geom = np.zeros((len(qids), 10), dtype=np.float64)
    p_arith = np.zeros((len(qids), 10), dtype=np.float64)
    t0 = time.perf_counter()

    # Flatten all games for fast batched GPU inference
    flat_bits, flat_sc, q_spans = [], [], []
    pos = 0
    for qi, qid in enumerate(qids):
        games = q_dict[qid]
        for s, c in games:
            b, sc = sgf_to_e5_inputs(s, c)
            flat_bits.append(b); flat_sc.append(sc)
        q_spans.append((pos, pos + len(games)))
        pos += len(games)
        if (qi + 1) % 300 == 0 or qi + 1 == len(qids):
            print(f"  [E5] parsed {qi+1}/{len(qids)} questions ({pos} games, {time.perf_counter()-t0:.1f}s)", flush=True)

    bits_all = torch.stack(flat_bits)
    sc_all = torch.stack(flat_sc)
    game_p = np.zeros((pos, 10), dtype=np.float64)
    for s in range(0, pos, batch_size):
        bb = bits_all[s:s + batch_size].to(device=device, dtype=torch.float32)
        sb = sc_all[s:s + batch_size].to(device=device, dtype=torch.float32)
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            lg = model(bb, sb)
        game_p[s:s + bb.shape[0]] = torch.softmax(lg.float(), dim=1).double().cpu().numpy()

    for qi, (a, b_idx) in enumerate(q_spans):
        p_geom[qi] = aggregate_games(game_p[a:b_idx], mode="ent_geom", gamma=1.0)
        p_arith[qi] = aggregate_games(game_p[a:b_idx], mode="arith")
    return p_geom, p_arith


def infer_e5(ckpt: Path, out_dir: Path, device: torch.device):
    t0 = time.perf_counter()
    ref7 = read_ids(REF_CONTRACT / "fold7_ids.csv")
    reft = read_ids(REF_CONTRACT / "test_ids.csv")
    model = load_model_ckpt("E5-EGO-SERESNET", ckpt, device)

    print("[E5-EGO-SERESNET] inferring Fold 7 (1148 questions)...", flush=True)
    p7_g, p7_a = _infer_e5_questions(model, load_fold7_questions_by_id(), ref7, device)
    rew_g, acc_g = score_fold7(p7_g, ref7)
    rew_a, acc_a = score_fold7(p7_a, ref7)
    print(f"[E5-EGO-SERESNET] Fold-7 ent_geom: reward={rew_g:.5f} acc={acc_g:.4f} | arith: reward={rew_a:.5f} acc={acc_a:.4f}", flush=True)
    best_mode = "ent_geom" if rew_g >= rew_a else "arith"
    p7 = p7_g if best_mode == "ent_geom" else p7_a

    print("[E5-EGO-SERESNET] inferring Official Test (800 questions)...", flush=True)
    pt_g, pt_a = _infer_e5_questions(model, load_test_questions_by_id(), reft, device)
    pt = pt_g if best_mode == "ent_geom" else pt_a

    write_contract(out_dir, p7, ref7, pt, reft, {
        "model_id": out_dir.name, "arch": "E5-EGO-SERESNET", "ckpt": str(ckpt),
        "agg": best_mode, "fold7_reward": max(rew_g, rew_a),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    })
    print(f"[E5-EGO-SERESNET] wrote contract -> {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["RESNET-E4", "HSL-TRUNK-SETMIL", "E5-EGO-SERESNET"])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tta", type=int, default=4, help="RESNET-E4 D4 TTA transforms (4 or 8)")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Inference device: {device}", flush=True)
    if args.model == "RESNET-E4":
        infer_resnet_e4(args.ckpt, args.out_dir, device, tta_n=args.tta, batch_size=args.batch_size)
    elif args.model == "HSL-TRUNK-SETMIL":
        infer_hsl(args.ckpt, args.out_dir, device)
    elif args.model == "E5-EGO-SERESNET":
        infer_e5(args.ckpt, args.out_dir, device)


if __name__ == "__main__":
    main()
