import csv
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

dataset = Path(os.environ["AICUP_WORK_DIR"])
l1 = dataset / "l1"
sys.path[:0] = [str(l1), str(l1 / "tools")]
import l1_gpu_metric as metric
import l1_symbolic_solve as symbolic

root = Path.home() / "aicup/t112-fusion-pm"
checkpoint = Path.home() / "aicup/t109/runs/p64g8/best.pt"
expected = "6c7d9636a7553803bd1f86f89f68c63e57235baa19a5d64cc49e7b9272070e40"
digest = hashlib.sha256()
with checkpoint.open("rb") as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
if digest.hexdigest() != expected:
    raise ValueError("Frozen checkpoint changed")


def load_features(name):
    with np.load(name, allow_pickle=False) as archive:
        if any(term in key.lower() for key in archive.files for term in ("truth", "label", "answer")):
            raise ValueError("Reserved truth found in feature archive")
        return dict(archive)


threads = int(os.environ["NCPUS"])
torch.set_num_threads(threads)
compact = dict(np.load(l1 / "nn_cache/sim2_tuning_compact.npz", allow_pickle=False))
scores = dict(np.load(l1 / "sym_cache/sim2_tuning_scores.npz", allow_pickle=False))
if not all(np.array_equal(compact[k], scores[k]) for k in ("qids", "cids")):
    raise ValueError("Tuning feature alignment differs")
with np.load(l1 / "nn_cache/train_compact.npz", allow_pickle=False) as train:
    model = metric.GoPlayerNet(train["s72_mean"], train["s72_std"], emb_dim=256)
model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"], strict=True)
model.eval()
print(f"Frozen #109 checkpoint loaded; CPU threads={threads}; starting tuning embedding extraction", flush=True)
with torch.no_grad():
    qzb, czb, qzc, czc = metric.extract_embeddings(model, compact, torch.device("cpu"), n_tta=8)
    nn = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
mix = 0.70 * (0.65 * nn["nn_cent"] + 0.35 * nn["nn_samec"])
mix += 0.30 * (0.65 * nn["nn_g2g"] + 0.35 * nn["nn_g2g_col"])
symbolic_scores = symbolic.compute_named_bundles(scores)["symb_unp"]
with np.load(root / "tuning_len_local_d4_K120_zlib.npz", allow_pickle=False) as lengths:
    c_dc = lengths["c_dc"].astype(np.float64)
    c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1)
    owners = lengths["q_owner"]
    gain = -(lengths["c_dc_gq"].astype(np.float64) - c_dc) / c_gq
    ncd = np.zeros_like(symbolic_scores, dtype=np.float64)
    if gain.shape[1] != ncd.shape[1] or len(lengths["c_xq"]) != ncd.shape[0]:
        raise ValueError("Frozen NCD tuning cache shape differs")
    np.add.at(ncd, owners, gain)
    ncd /= np.maximum(np.bincount(owners, minlength=len(ncd)), 1)[:, None]
ncd = symbolic.row_z(symbolic.csls(ncd, 20))
for weight in (0.5, 0.6, 0.7, 0.8):
    fused = symbolic.csls(weight * mix + (1 - weight) * symbolic_scores, 20) + 0.30 * ncd
    top = np.argsort(-fused, axis=1, kind="stable")[:, :5]
    with Path(f"preds_tuning_w{weight:.1f}.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"])
        for qid, indexes in zip(scores["qids"], top, strict=True):
            writer.writerow([qid, *scores["cids"][indexes]])
    print(f"Completed {len(top)} tuning predictions for w_nn={weight}", flush=True)