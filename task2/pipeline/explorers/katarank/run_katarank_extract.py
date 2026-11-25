"""KataRank inference extraction (inference only, no backprop).

Runs KataRank's own InferenceWorkflow against the KataGo fork batch_analysis binary.
Per game it stores the raw 29-class rank distributions for both colours (rank_probs_b,
rank_probs_w). Output is chunked: each chunk is an .npz file written after the chunk
finishes, and existing chunks are skipped on re-run (resume).

Invoke with `python -I` and paths as arguments. Do not run from inside the KataRank tree.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--katarank-src", required=True)
ap.add_argument("--model", required=True, help="KataRank checkpoint (.pt)")
ap.add_argument("--mode", choices=["full", "lite"], required=True)
ap.add_argument("--katago", required=True)
ap.add_argument("--katago-model", required=True, help="b28 KataGo net (.bin.gz)")
ap.add_argument("--config", required=True)
ap.add_argument("--sgf-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--chunk", type=int, default=500)
ap.add_argument("--min-moves", type=int, default=10)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--stats", action="store_true", help="frame-level sanity stats (smoke)")
args = ap.parse_args()

sys.path.insert(0, args.katarank_src)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from katarank.model.multi_task import KataRankModel  # noqa: E402
from katarank.engine import KataGoEngine  # noqa: E402
from katarank.workflow import InferenceWorkflow  # noqa: E402


class FixedBatchEngine(KataGoEngine):
    def _base_cmd(self):
        return super()._base_cmd() + ["-batch-size", str(args.batch_size), "-threads", str(args.threads)]


def frame_stats(sgf_paths, engine):
    rows = {"games": 0, "scalars_nonfinite": 0, "pick_nonzero_frac": [], "avgtrunk_nonzero_frac": [],
            "dim": set(), "isWhite_values": set(), "winprob_rowsum_dev_max": 0.0, "moves": []}
    for x_b, x_w, info_b, info_w in engine.stream_to_tensors(sgf_paths=sgf_paths, mode=args.mode, min_moves=args.min_moves):
        for x in (x_b.numpy(), x_w.numpy()):
            rows["dim"].add(int(x.shape[1]))
            rows["moves"].append(int(x.shape[0]))
            if not np.isfinite(x).all():
                rows["scalars_nonfinite"] += 1
            rows["isWhite_values"].update(np.unique(x[:, 7]).round(3).tolist())
            rows["winprob_rowsum_dev_max"] = max(rows["winprob_rowsum_dev_max"],
                                                 float(np.abs(x[:, 0] + x[:, 1] + x[:, 2] - 1.0).max()))
            if x.shape[1] >= 1034:
                pick = x[:, 10:522]
                avg = x[:, 522:1034]
                rows["pick_nonzero_frac"].append(float((np.abs(pick).sum(1) > 0).mean()))
                rows["avgtrunk_nonzero_frac"].append(float((np.abs(avg).sum(1) > 0).mean()))
        rows["games"] += 1
    out = {
        "games_with_both_sides": rows["games"],
        "frame_dims": sorted(rows["dim"]),
        "scalars_nonfinite_frames": rows["scalars_nonfinite"],
        "isWhite_unique_values": sorted(rows["isWhite_values"]),
        "winprob_rowsum_max_abs_dev": rows["winprob_rowsum_dev_max"],
        "moves_min_max": [min(rows["moves"]), max(rows["moves"])] if rows["moves"] else None,
    }
    if rows["pick_nonzero_frac"]:
        out["pick_nonzero_frac_mean"] = float(np.mean(rows["pick_nonzero_frac"]))
        out["avgtrunk_nonzero_frac_mean"] = float(np.mean(rows["avgtrunk_nonzero_frac"]))
    return out


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    sgfs = sorted(glob.glob(os.path.join(args.sgf_dir, "*.sgf")))
    if args.limit:
        sgfs = sgfs[: args.limit]
    list_sha = hashlib.sha256("\n".join(os.path.basename(p) for p in sgfs).encode()).hexdigest()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("refusing to run KataRank inference on CPU; GPU required by AGENTS.md")
    model = KataRankModel.load(args.model, device)
    engine = FixedBatchEngine(model=args.katago_model, config=args.config, katago_bin=args.katago)
    wf = InferenceWorkflow(model, engine, device=device)

    summary = {"mode": args.mode, "model": args.model, "katago": args.katago, "katago_model": args.katago_model,
               "config": args.config, "n_sgf": len(sgfs), "sgf_list_sha256": list_sha,
               "min_moves": args.min_moves, "batch_size": args.batch_size, "threads": args.threads,
               "chunks": [], "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}

    if args.stats:
        t0 = time.time()
        summary["frame_stats"] = frame_stats(sgfs, engine)
        summary["frame_stats_s"] = round(time.time() - t0, 2)
        print(json.dumps(summary["frame_stats"], indent=2), flush=True)

    total_games = 0
    t_all = time.time()
    torch.cuda.reset_peak_memory_stats()
    for ci, start in enumerate(range(0, len(sgfs), args.chunk)):
        part = sgfs[start:start + args.chunk]
        out_path = os.path.join(args.out_dir, f"chunk_{ci:05d}_{args.mode}.npz")
        if os.path.exists(out_path):
            summary["chunks"].append({"chunk": ci, "status": "skipped_exists"})
            continue
        t0 = time.time()
        res = wf.rank_files(part, mode=args.mode, min_moves=args.min_moves)
        ids, bp, wp, br, wr = [], [], [], [], []
        for r in res:
            ids.append(r["game_id"])
            bp.append(r["b_rank_probs"].numpy().astype(np.float32))
            wp.append(r["w_rank_probs"].numpy().astype(np.float32))
            br.append(float(r["b_rating"]))
            wr.append(float(r["w_rating"]))
        bp = np.stack(bp) if bp else np.zeros((0, 29), np.float32)
        wp = np.stack(wp) if wp else np.zeros((0, 29), np.float32)
        tmp = out_path + ".tmp.npz"
        np.savez(tmp, game_ids=np.array(ids), b_probs=bp, w_probs=wp,
                 b_rating=np.array(br, np.float32), w_rating=np.array(wr, np.float32))
        os.replace(tmp, out_path)
        dt = time.time() - t0
        total_games += len(ids)
        summary["chunks"].append({"chunk": ci, "sgf_in": len(part), "games_out": len(ids),
                                  "seconds": round(dt, 2), "games_per_s": round(len(ids) / dt, 3) if dt else None,
                                  "rowsum_max_dev_b": float(np.abs(bp.sum(1) - 1).max()) if len(bp) else None,
                                  "rowsum_max_dev_w": float(np.abs(wp.sum(1) - 1).max()) if len(wp) else None})
        print(f"chunk {ci} games {len(ids)}/{len(part)} {dt:.1f}s", flush=True)

    summary["total_games_this_run"] = total_games
    summary["run_seconds"] = round(time.time() - t_all, 2)
    summary["peak_gpu_mem_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    with open(os.path.join(args.out_dir, f"run_summary_{args.mode}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "chunks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
