"""Continue GoPlayerNet training from a checkpoint; selection uses SIM2 tuning only."""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
L1 = Path(os.environ.get("L1_ROOT", r"C:\Users\user\Desktop\NOPE_AICUP\reports\local_20261112\L1_t1_v2_upgrade"))
NN = Path(os.environ.get("L1_NN_CACHE", str(L1 / "nn_cache")))
SYM = Path(os.environ.get("L1_SYM_CACHE", str(L1 / "sym_cache")))
METRIC_PATH = Path(os.environ.get("L1_METRIC_PATH", str(L1 / "l1_gpu_metric.py")))
SYM_PATH = Path(os.environ.get("L1_SYM_PATH", str(L1 / "l1_symbolic_solve.py")))
TOOLS = Path(os.environ.get("L1_TOOLS", r"C:\Users\user\Desktop\NOPE_AICUP\data\legacy\aicup-wt-t1rm\tools"))
SPLITS = Path(os.environ.get("L1_SPLITS", str(L1 / "sim2_cache" / "player_splits.json")))
TUNING = Path(os.environ.get("T1_TUNING", str(ROOT / "shared" / "t1_sim2" / "sim2_tuning.json.gz")))


def import_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, type=Path, help="initial model checkpoint")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--resume", action="store_true", help="resume latest checkpoint in out-dir")
    ap.add_argument("--steps-per-epoch", type=int, default=700)
    ap.add_argument("--batch-p", type=int, default=48)
    ap.add_argument("--batch-g", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--lr", type=float, default=2e-4, help="peak LR for the continuation (parent used 8e-4 from scratch)")
    ap.add_argument("--head-warmup-steps", type=int, default=700, help="train only the ArcFace heads first: the parent checkpoint has no head weights")
    args = ap.parse_args()
    if not str(args.device).startswith("cuda") or not torch.cuda.is_available():
        sys.exit("最高規範：禁止用純 CPU 訓練模型（AGENTS.md）。需要 CUDA GPU。")
    device = torch.device(args.device)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(L1))
    sys.path.insert(0, str(TOOLS))
    metric = import_module("l1_gpu_metric_continue", METRIC_PATH)
    sym = import_module("l1_symbolic_solve_continue", SYM_PATH)

    train = dict(np.load(NN / "train_compact.npz", allow_pickle=False))
    # The cache records the disjoint training player list; assert it remains disjoint
    # from tuning. No confirm IDs, Fold 8/9 content, or confirm inputs are opened.
    split = json.loads(SPLITS.read_text(encoding="utf-8"))
    train_players, tune_players = set(map(str, split["neural_train_players"])), set(map(str, split["tune_players"]))
    assert not (train_players & tune_players), "training players overlap SIM2 tuning"
    assert len(train_players) == int(train["n_players"])
    qz = dict(np.load(NN / "sim2_tuning_compact.npz", allow_pickle=False))
    sz = dict(np.load(SYM / "sim2_tuning_scores.npz", allow_pickle=False))
    with gzip.open(TUNING, "rt", encoding="utf-8") as f:
        tuning_meta = json.load(f)
    assert "truth" in tuning_meta
    assert list(tuning_meta["questions"]) == sz["qids"].tolist()
    assert list(tuning_meta["candidates"]) == sz["cids"].tolist()
    assert np.array_equal(qz["qids"], sz["qids"]) and np.array_equal(qz["cids"], sz["cids"])

    p_to_games: dict[int, list[int]] = defaultdict(list)
    for i, p in enumerate(train["pid_idx"].tolist()):
        p_to_games[p].append(i)
    valid = np.asarray([p for p, ix in p_to_games.items() if len(ix) >= args.batch_g], dtype=np.int32)
    if args.batch_p > len(valid):
        raise ValueError(f"batch-p {args.batch_p} exceeds eligible players {len(valid)}")
    p_arrays = {p: np.asarray(p_to_games[p], dtype=np.int32) for p in valid}

    model = metric.GoPlayerNet(train["s72_mean"], train["s72_std"], emb_dim=256).to(device)
    arc_base = metric.SubCenterArcFace(n_classes=int(train["n_players"]), emb_dim=256, k=3, s=24.0, m=0.22).to(device)
    arc_col = metric.SubCenterArcFace(n_classes=int(train["n_players"]), emb_dim=256, k=3, s=22.0, m=0.18).to(device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(arc_base.parameters()) + list(arc_col.parameters()), lr=args.lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * args.steps_per_epoch, eta_min=2e-5)
    start_epoch = 0
    rng = np.random.default_rng(args.seed)
    ckpt_path = args.out_dir / "latest.pt"
    best_path = args.out_dir / "best.pt"
    if args.resume:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"--resume requires {ckpt_path}")
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        arc_base.load_state_dict(state["arc_base"])
        arc_col.load_state_dict(state["arc_col"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"])
        rng.bit_generator.state = state["rng_state"]
    else:
        state = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
    best_reward = -1.0
    if best_path.exists():
        best_state = torch.load(best_path, map_location="cpu", weights_only=False)
        best_reward = float(best_state.get("tune_nn_solo", -1.0))

    history_path = args.out_dir / "history.jsonl"
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train(); arc_base.train(); arc_col.train()
        loss_sum = 0.0
        started = time.perf_counter()
        for _ in range(args.steps_per_epoch):
            players = rng.choice(valid, size=args.batch_p, replace=False)
            indices, labels = [], []
            for p in players:
                ids = p_arrays[int(p)]
                indices.extend(rng.choice(ids, size=args.batch_g, replace=len(ids) < args.batch_g).tolist())
                labels.extend([int(p)] * args.batch_g)
            gi = np.asarray(indices, dtype=np.int64)
            c = torch.from_numpy(train["coords"][gi].astype(np.int64)).to(device)
            side = torch.from_numpy(train["side"][gi]).to(device)
            s72 = torch.from_numpy(train["s72"][gi]).to(device)
            meta = torch.from_numpy(train["meta"][gi]).to(device)
            y = torch.tensor(labels, dtype=torch.long, device=device)
            aug = torch.from_numpy(rng.integers(0, 8, size=len(gi), dtype=np.int64)).to(device)
            step = int(sched.last_epoch)
            for prm in model.parameters():
                prm.requires_grad_(step >= args.head_warmup_steps)
            opt.zero_grad(set_to_none=True)
            zb, zc = model(c, side, s72, meta, sym_ids=aug)
            loss_arc = 0.70 * arc_base(zb, y) + 0.30 * arc_col(zc, y)
            loss_epi = metric.episodic_contrastive_loss(zb, zc, args.batch_p, args.batch_g, rng, device)
            loss = loss_arc + 0.65 * loss_epi
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step(); sched.step()
            loss_sum += float(loss.detach())
        result = {"epoch": epoch, "loss": loss_sum / args.steps_per_epoch,
                  "seconds": time.perf_counter() - started, "lr": opt.param_groups[0]["lr"]}
        if epoch % 2 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                qzb, czb, qzc, czc = metric.extract_embeddings(model, qz, device, n_tta=4)
                nnscore = metric.score_neural_pool(qzb, czb, qzc, czc, qz)
                nn_mix = 0.35 * nnscore["nn_cent"] + 0.15 * nnscore["nn_samec"] + 0.35 * nnscore["nn_g2g"] + 0.15 * nnscore["nn_g2g_col"]
                ev = sym.eval_score_matrix(nn_mix, qz["truth_indices"], qz["query_sizes"])
            result["tune_nn_solo"] = ev
            if ev["reward"] > best_reward:
                best_reward = float(ev["reward"])
                torch.save({"model": model.state_dict(), "arc_base": arc_base.state_dict(), "arc_col": arc_col.state_dict(),
                            "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "epoch": epoch,
                            "tune_nn_solo": best_reward}, best_path)
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        torch.save({"model": model.state_dict(), "arc_base": arc_base.state_dict(), "arc_col": arc_col.state_dict(),
                    "optimizer": opt.state_dict(), "scheduler": sched.state_dict(), "epoch": epoch,
                    "rng_state": rng.bit_generator.state, "tune_nn_solo_best": best_reward}, ckpt_path)
        print(json.dumps(result), flush=True)

    best = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"]); model.eval()
    with torch.no_grad():
        qzb, czb, qzc, czc = metric.extract_embeddings(model, qz, device, n_tta=8)
        nv = metric.score_neural_pool(qzb, czb, qzc, czc, qz)
    nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
    sb = sym.compute_named_bundles(sz)
    fused = sym.csls(0.60 * nn_mix + 0.40 * sb["symb_unp"], 20)
    order = np.argsort(-fused, axis=1, kind="stable")[:, :5]
    out = args.out_dir / "preds_tuning.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for qid, ix in zip(sz["qids"].tolist(), order):
            writer.writerow([qid, *(sz["cids"][int(j)] for j in ix)])
    print(f"wrote {out}; best tune nn_solo={best_reward:.6f}; fusion=NN .60 + symb_unp .40, g2g .30, CSLS20")


if __name__ == "__main__":
    main()
