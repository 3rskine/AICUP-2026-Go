"""T-final-hmoe step 1: question-level matrices from EXISTING caches (no new feature extraction).

Caches (read only; sha256 checked against docs/HANDOFF_3090.md section 8):
  pm_unified_game_cache_v2.npz  per-game HSL(119)+M6(40); train rows = Folds 0-6 only;
                                 inference rows = fold7_shared / official_public / official_private
  pm_aligned_m6_cache_v3.npz    M6 v3 (128) + handicap and black flags
  pm_b28_blunder_kl_v1.npz      per-game b28 (64)
Per-game features = enrich_per_game_v3(HSL, M6v2, hd, is_black) [373] + b28 [64] = 437
  (identical to the B28-KATAGO-FUSED feature matrix, pm_train_b28_models.py main()).
Question features = aggregate_q_clean (mean, sd, q25, q75 over hd<=1 games + 3 meta) = 1751 dims
  (copied verbatim from pm_train_b28_models.py lines 65-73).
Training questions use the B28 protocol: per (fold, rank, player) group, seeded permutation,
  qsize in (5, 10, 15, 20). Fold 8 and Fold 9 rows do not exist in these caches; this is asserted.
Output: scratchpad npz (not committed, > 50 MB).
"""
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
T2 = REPO / "task2_rank_prediction"
CACHE = Path(r"<WORKSPACE>\NOPE_AICUP\__3090_bundle\t2_g5_hsl_cache")
SHA = {
    "pm_aligned_m6_cache_v3.npz": "f69c2c4979a110ee765a3951d3bb06b01e354893183a620b79f90a9dc4db3e1d",
    "pm_b28_blunder_kl_v1.npz": "1e3b4d37fc676fa805683a574df5733c08ed34a71708ce8a03b061e998687d6d",
    "pm_unified_game_cache_v2.npz": "d693514835478210de0857c515e2dee653ebb6964b0410b61ef3a4abe398187c",
}
OUT = Path(sys.argv[1])  # scratchpad dir
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(T2))
from tools import pm_train_aligned_models as pm  # noqa: E402  (enrich_per_game_v3, RANKS)

RANKS = list(pm.RANKS)
enrich_per_game_v3 = pm.enrich_per_game_v3


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def aggregate_q_clean(g_feats: np.ndarray, hd_vec: np.ndarray) -> np.ndarray:
    clean = np.flatnonzero(hd_vec <= 1)
    use = g_feats[clean] if len(clean) else g_feats
    mu = np.mean(use, axis=0)
    sd = np.std(use, axis=0) if len(use) > 1 else np.zeros_like(mu)
    q25 = np.quantile(use, 0.25, axis=0)
    q75 = np.quantile(use, 0.75, axis=0)
    meta = np.asarray([len(g_feats) / 20.0, len(use) / 20.0, float(np.mean(hd_vec == 1))], dtype=np.float32)
    return np.concatenate([mu, sd, q25, q75, meta]).astype(np.float32)


def main():
    t0 = time.perf_counter()
    for name, want in SHA.items():
        got = sha256(CACHE / name)
        assert got == want, f"sha mismatch {name}"
    print("cache sha256 OK", flush=True)

    d = np.load(CACHE / "pm_unified_game_cache_v2.npz", allow_pickle=False)
    a = np.load(CACHE / "pm_aligned_m6_cache_v3.npz", allow_pickle=False)
    b = np.load(CACHE / "pm_b28_blunder_kl_v1.npz", allow_pickle=False)
    tr_fold, tr_rank, tr_pid, tr_gid = d["tr_fold"], d["tr_rank"], d["tr_pid"], d["tr_gid"]
    inf_split, inf_qid = d["inf_split"], d["inf_qid"]
    assert tr_fold.min() >= 0 and tr_fold.max() <= 6, "train rows outside folds 0-6"
    assert set(np.unique(inf_split).tolist()) <= {"fold7_shared", "official_public", "official_private"}
    tr_hd, inf_hd = a["tr_hd"].astype(np.int8), a["inf_hd"].astype(np.int8)
    tr_feat = np.concatenate(
        [enrich_per_game_v3(d["tr_hsl"], a["tr_m6_v2"], tr_hd, a["tr_is_black"]), b["tr_b28"].astype(np.float32)], axis=1
    ).astype(np.float32)
    inf_feat = np.concatenate(
        [enrich_per_game_v3(d["inf_hsl"], a["inf_m6_v2"], inf_hd, a["inf_is_black"]), b["inf_b28"].astype(np.float32)], axis=1
    ).astype(np.float32)
    print("per-game dims", tr_feat.shape, inf_feat.shape, flush=True)

    grouped = defaultdict(list)
    for i in range(len(tr_fold)):
        grouped[(int(tr_fold[i]), int(tr_rank[i]), str(tr_pid[i]))].append((str(tr_gid[i]), i))
    X, y, pid, fold, qsz = [], [], [], [], []
    for (fld, rk, pidv), items in sorted(grouped.items()):
        items.sort(key=lambda x: x[0])
        seed = 20261105 + fld * 1009 + rk * 97 + int(pidv[:6], 16)
        ord_ix = [items[int(ix)][1] for ix in np.random.default_rng(seed).permutation(len(items))]
        for qs in (5, 10, 15, 20):
            if len(ord_ix) < qs:
                continue
            sel = np.asarray(ord_ix[:qs], dtype=np.int64)
            X.append(aggregate_q_clean(tr_feat[sel], tr_hd[sel]))
            y.append(rk); pid.append(pidv); fold.append(fld); qsz.append(qs)
    Xtr = np.stack(X); ytr = np.asarray(y, np.int32); ptr = np.asarray(pid); ftr = np.asarray(fold, np.int32)
    qtr = np.asarray(qsz, np.int32)
    print("train questions", Xtr.shape, "players", len(set(pid)), "per fold", np.bincount(ftr).tolist(), flush=True)

    inf_grouped = defaultdict(list)
    for i in range(len(inf_split)):
        inf_grouped[(str(inf_split[i]), str(inf_qid[i]))].append(i)

    def ids_of(name):
        with (REPO / "shared" / "t2_pool" / "RESNET-D4" / f"{name}_ids.csv").open(encoding="utf-8-sig", newline="") as f:
            return [str(r["question_id"]) for r in csv.DictReader(f)]

    f7_ids, te_ids = ids_of("fold7"), ids_of("test")
    truth = json.loads((REPO / "shared" / "splits" / "t2_fold7_truth.json").read_text(encoding="utf-8-sig"))
    yf7 = np.asarray([RANKS.index(truth[q]["rank"]) for q in f7_ids], np.int32)

    def build_inf(qids, split_kind):
        rows, sizes = [], []
        for qid in qids:
            if split_kind == "test":
                act = next(s for s in ("official_public", "official_private") if (s, str(qid)) in inf_grouped)
            else:
                act = "fold7_shared"
            ix = np.asarray(inf_grouped[(act, str(qid))], dtype=np.int64)
            rows.append(aggregate_q_clean(inf_feat[ix], inf_hd[ix]))
            sizes.append(len(ix))
        return np.stack(rows), np.asarray(sizes, np.int32)

    Xf7, nf7 = build_inf(f7_ids, "fold7")
    Xte, nte = build_inf(te_ids, "test")
    np.savez(OUT / "questions_v1.npz", Xtr=Xtr, ytr=ytr, ptr=ptr, ftr=ftr, qtr=qtr,
             Xf7=Xf7, yf7=yf7, nf7=nf7, Xte=Xte, nte=nte,
             f7_ids=np.asarray(f7_ids), te_ids=np.asarray(te_ids))
    print("saved", OUT / "questions_v1.npz", "Xf7", Xf7.shape, "Xte", Xte.shape,
          "f7 truth dist", np.bincount(yf7, minlength=10).tolist(), f"[{time.perf_counter()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
