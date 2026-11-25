"""T-110 / T1-27b: ext50 checkpoint with the NCD term stacked on the T1-27 blend. Tuning split only.

Inference and scoring only. No backward pass, no optimizer, no Confirm, Fold 8 or Fold 9 input.

Pipeline (blend copied from continue_emb384.py final scoring; NCD term copied from
T-065 refit_tuning.py, the T1-22 method):
  nn_mix = 0.70*(0.65*nn_cent + 0.35*nn_samec) + 0.30*(0.65*nn_g2g + 0.35*nn_g2g_col)   GoPlayerNet, TTA 8
  base_w = csls20(w_nn*nn_mix + (1-w_nn)*symb_unp)
  ncd    = row_z(csls20(qgame_gain over local_d4 K120 zlib))                              frozen T-016 config
  final  = base_w + 0.30*ncd                                                             NCD sweep
Baselines without NCD (w_nn 0.6 and 0.7) reproduce the T1-27 setting so the 0.5501 can be checked.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent  # bundle：原本 parents[4]，推論不使用 ROOT
BUNDLE = Path(r"<WORKSPACE>\NOPE_AICUP\__3090_bundle")
L1 = BUNDLE / "l1"
# l1_gpu_metric.py / l1_symbolic_solve.py read L1_DIR at import time to find their tools directory.
os.environ["L1_DIR"] = str(L1)

CKPT = Path(r"<WORKSPACE>\NOPE_AICUP\ckpt_3090\ext50_best_440896ea.pt")
CKPT_SHA_PREFIX = "440896eac653898cc8b9"
NCD_CACHE = Path(
    r"<WORKSPACE>\AICUP-2026-Go\.worktrees\t-75-l1-ncd-fusion"
    r"\members\3rskine\data\T-016-t1-ncd\tuning_len_local_d4_K120_zlib.npz"
)
NCD_SHA = "d2c2213dbcce601a52fa52e558736611149ec4a8b4b396bca700a329e7b3651b"
L1_FILES = [
    "l1/l1_gpu_metric.py",
    "l1/l1_symbolic_solve.py",
    "l1/nn_cache/train_compact.npz",
    "l1/nn_cache/sim2_tuning_compact.npz",
    "l1/sym_cache/sim2_tuning_scores.npz",
    "l1/sim2_cache/player_splits.json",
    "l1/tools/t1_repertoire_g3.py",
    "l1/tools/t1_v2_safe_sim2.py",
]
NCD_WEIGHT = 0.30
CSLS_K = 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bundle_sums() -> dict[str, str]:
    out = {}
    for line in (BUNDLE / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(" ", 1)
            out[name.strip().lstrip("*").removeprefix("./")] = digest
    return out


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def extract_embeddings_dim(model, compact_z: dict, device: torch.device, n_tta: int, emb_dim: int, batch_size: int = 384):
    """Verbatim copy of continue_emb384.extract_embeddings_dim (width-aware l1_gpu_metric.extract_embeddings)."""
    model.eval()

    def run_half(coords_np, side_np, s72_np, meta_np):
        n = len(coords_np)
        emb_b = np.zeros((n, emb_dim), dtype=np.float32)
        emb_c = np.zeros((n, emb_dim), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            c_t = torch.from_numpy(coords_np[s:e].astype(np.int64)).to(device)
            sd_t = torch.from_numpy(side_np[s:e]).to(device)
            st_t = torch.from_numpy(s72_np[s:e]).to(device)
            mt_t = torch.from_numpy(meta_np[s:e]).to(device)
            acc_b = torch.zeros((e - s, emb_dim), device=device, dtype=torch.float32)
            acc_c = torch.zeros((e - s, emb_dim), device=device, dtype=torch.float32)
            for t in range(n_tta):
                sym_ids = torch.full((e - s,), t, device=device, dtype=torch.long)
                zb, zc = model(c_t, sd_t, st_t, mt_t, sym_ids=sym_ids)
                acc_b += zb.float()
                acc_c += zc.float()
            acc_b = F.normalize(acc_b, dim=-1)
            acc_c = F.normalize(acc_c, dim=-1)
            emb_b[s:e] = acc_b.cpu().numpy()
            emb_c[s:e] = acc_c.cpu().numpy()
        return emb_b, emb_c

    c_zb, c_zc = run_half(compact_z["c_coords"], compact_z["c_side"], compact_z["c_s72"], compact_z["c_meta"])
    q_zb, q_zc = run_half(compact_z["q_coords"], compact_z["q_side"], compact_z["q_s72"], compact_z["q_meta"])
    return q_zb, c_zb, q_zc, c_zc


def write_preds(path: Path, qids, cids, mat: np.ndarray) -> None:
    order = np.argsort(-mat, axis=1, kind="stable")[:, :5]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for qid, ix in zip(qids, order):
            writer.writerow([qid, *(cids[int(j)] for j in ix)])


def official_score(path: Path) -> dict:
    out = subprocess.check_output(
        [sys.executable, str(ROOT / "tools" / "score_t1.py"), str(path), "--set", "tuning"], encoding="utf-8"
    )
    return json.loads(out)


def read_top5(path: Path) -> dict[str, list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {r["question_id"]: [r[f"top_{i}"] for i in range(1, 6)] for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--emb-dim", type=int, default=384)
    ap.add_argument("--n-tta", type=int, default=8)
    ap.add_argument("--ncd-cache", type=Path, default=NCD_CACHE)
    ap.add_argument("--sweep", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8])
    ap.add_argument("--baseline", type=float, nargs="+", default=[0.6, 0.7])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "members" / "3rskine" / "results" / "T-110-ext50-ncd")
    ap.add_argument(
        "--reference-preds", type=Path,
        default=ROOT / "members" / "3rskine" / "results" / "T-110-cont32-ext50" / "preds_tuning.csv",
    )
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but unavailable"
    torch.set_num_threads(3)

    # Provenance: frozen inputs must match the recorded hashes before anything is computed.
    sums = bundle_sums()
    for rel in L1_FILES:
        got = sha256(BUNDLE / rel)
        if got != sums[rel]:
            raise SystemExit(f"L1 input hash mismatch: {rel} {got} != {sums[rel]}")
    ckpt_sha = sha256(args.ckpt)
    if not ckpt_sha.startswith(CKPT_SHA_PREFIX):
        raise SystemExit(f"checkpoint hash mismatch: {ckpt_sha}")
    ncd_sha = sha256(args.ncd_cache)
    if ncd_sha != NCD_SHA:
        raise SystemExit(f"NCD cache hash mismatch: {ncd_sha}")

    sys.path[:0] = [str(L1), str(L1 / "tools")]
    metric = import_module("l1_gpu_metric_ext50", L1 / "l1_gpu_metric.py")
    sym = import_module("l1_symbolic_solve_ext50", L1 / "l1_symbolic_solve.py")

    compact = dict(np.load(L1 / "nn_cache" / "sim2_tuning_compact.npz", allow_pickle=False))
    scores = dict(np.load(L1 / "sym_cache" / "sim2_tuning_scores.npz", allow_pickle=False))
    with np.load(L1 / "nn_cache" / "train_compact.npz", allow_pickle=False) as tr:
        s72_mean, s72_std = tr["s72_mean"], tr["s72_std"]
    if not (np.array_equal(compact["qids"], scores["qids"]) and np.array_equal(compact["cids"], scores["cids"])):
        raise SystemExit("tuning feature alignment differs")
    with gzip.open(ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz", "rt", encoding="utf-8") as f:
        meta = json.load(f)
    if list(meta["questions"]) != scores["qids"].tolist() or list(meta["candidates"]) != scores["cids"].tolist():
        raise SystemExit("tuning truth file order differs from the feature cache")
    qids = [str(x) for x in scores["qids"].tolist()]
    cids = [str(x) for x in scores["cids"].tolist()]
    truth_idx, sizes = compact["truth_indices"], compact["query_sizes"]

    # Inference only: load weights strictly, switch to eval, extract embeddings under no_grad.
    model = metric.GoPlayerNet(s72_mean, s72_std, emb_dim=args.emb_dim).to(device)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    print(f"checkpoint {args.ckpt.name} sha256 {ckpt_sha}; stored tune_nn_solo={state.get('tune_nn_solo')}; device={device}", flush=True)

    qzb, czb, qzc, czc = extract_embeddings_dim(model, compact, device, n_tta=args.n_tta, emb_dim=args.emb_dim)
    nv = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
    nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
    symb = sym.compute_named_bundles(scores)["symb_unp"]

    # NCD term (frozen T-016 config: local_d4, K=120, zlib, qgame_gain, CSLS20), same as refit_tuning.py.
    with np.load(args.ncd_cache, allow_pickle=False) as L:
        lengths = dict(L)
    c_dc = lengths["c_dc"].astype(np.float64)
    c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1.0)
    owners = lengths["q_owner"]
    gain = -(lengths["c_dc_gq"].astype(np.float64) - c_dc) / c_gq
    nq, nc = symb.shape
    if gain.shape[1] != nc or len(lengths["c_xq"]) != nq or len(owners) != gain.shape[0]:
        raise SystemExit("NCD cache shape differs from the tuning split")
    ncd = np.zeros((nq, nc), dtype=np.float64)
    np.add.at(ncd, owners, gain)
    ncd /= np.maximum(np.bincount(owners, minlength=nq), 1)[:, None]
    ncd_z = sym.row_z(sym.csls(ncd, CSLS_K))

    ncd_alone = sym.eval_score_matrix(ncd_z, truth_idx, sizes)
    print(f"NCD standalone tuning reward {ncd_alone['reward']:.6f} (T-016 reports 0.1650)", flush=True)

    results = {"ncd_standalone_reward_internal": ncd_alone["reward"], "runs": []}
    sweep_dir = args.out_dir / "sweep"

    def record(name: str, path: Path, mat: np.ndarray, w_nn, ncd_on: bool):
        write_preds(path, qids, cids, mat)
        off = official_score(path)
        internal = sym.eval_score_matrix(mat, truth_idx, sizes)
        row = {"name": name, "w_nn": w_nn, "ncd": ncd_on, "reward": off["reward"], "top1": off["top1"],
               "by_k": off["by_k"], "internal_reward": internal["reward"], "preds": str(path.relative_to(args.out_dir))}
        results["runs"].append(row)
        print(f"{name}: w_nn={w_nn} ncd={ncd_on} reward={off['reward']:.6f} top1={off['top1']:.4f}", flush=True)
        return row

    for w in args.baseline:
        mat = sym.csls(w * nn_mix + (1.0 - w) * symb, CSLS_K)
        record(f"noncd_w{w:.1f}", sweep_dir / f"preds_tuning_noncd_w{w:.1f}.csv", mat, w, False)

    for w in args.sweep:
        mat = sym.csls(w * nn_mix + (1.0 - w) * symb, CSLS_K) + NCD_WEIGHT * ncd_z
        record(f"ncd_w{w:.1f}", sweep_dir / f"preds_tuning_ncd_w{w:.1f}.csv", mat, w, True)

    # Reproduction check: does the no-NCD w_nn 0.6 run equal the reference preds that scored 0.5501?
    ref = read_top5(args.reference_preds)
    for row in results["runs"]:
        if row["name"].startswith("noncd_"):
            mine = read_top5(args.out_dir / row["preds"])
            diff = sum(1 for q in ref if mine.get(q) != ref[q])
            row["rows_differing_from_T1_27_reference"] = diff
    ref_score = official_score(args.reference_preds)
    results["reference_T1_27"] = {"path": str(args.reference_preds.relative_to(ROOT)), "reward": ref_score["reward"], "top1": ref_score["top1"]}
    print(f"reference T1-27 preds rescored: reward={ref_score['reward']:.6f}", flush=True)

    ncd_runs = [r for r in results["runs"] if r["ncd"]]
    best = max(ncd_runs, key=lambda r: r["reward"])
    results["selected_by_tuning"] = best["name"]
    (args.out_dir / "preds_tuning.csv").write_bytes((args.out_dir / best["preds"]).read_bytes())
    (args.out_dir / "tuning_scores.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"selected by tuning: {best['name']} reward={best['reward']:.6f}", flush=True)


if __name__ == "__main__":
    main()
