"""L1 Step 2: Fast Memory-Bounded Multi-View Symbolic + Exact Zhai-Lafferty LLR + Color-Aware + G2G Set Matching + Relaxed Sinkhorn.

Strictly reuses F0-7 disjoint `sim2_cache` (tune / confirm / bg_pool) and official `test2` (`pub2_` / `priv2_` strictly separate).
Never mixes public and private pools. Tunes only on `sim2_tuning`, freezes config, scores `sim2_confirm` ONCE.

Key algorithmic strengths:
  - Fixes G1 `_mean_doc` sublinear TF negative bug.
  - Fits vocab on Candidate pool `C` (`600 x 10` games) so rare idiosyncratic signature patterns in `C` & `Q` are NEVER dropped,
    while IDF and Dirichlet background priors `pi_bg` come strictly from the disjoint `600`-player F0-7 `bg_pool`!
  - Preserves exact full-document length normalization `- |q_full| * log(1 + |C_c|/mu)` in per-game LLR.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from sklearn.preprocessing import normalize

_WINDOWS_L1 = Path(r"<WORKSPACE>\NOPE_AICUP\reports\local_20261112\L1_t1_v2_upgrade")
_L1_DIR = Path(os.environ.get("L1_DIR", str(Path(__file__).resolve().parent)))
_WINDOWS_TOOLS = Path(r"<WORKSPACE>\NOPE_AICUP\data\legacy\aicup-wt-t1rm\tools")
_TOOLS = _L1_DIR / "tools"
sys.path.insert(0, str(_TOOLS))
import t1_repertoire_g3 as g3  # noqa: E402
import t1_v2_safe_sim2 as valmod  # noqa: E402

NOPE = Path(os.environ.get("NOPE_DIR", str(Path(__file__).resolve().parent)))
TESTS = NOPE / "dispatch" / "UPLOAD_ME" / "t1_v2_tests" / "tests"
UPLOAD = NOPE / "dispatch" / "UPLOAD_ME"
G2_OLD_SUB = Path(r"<WORKSPACE>\aicup-wt-t1rm\runs\full_candidate_round\task1_g2_shape_krecip_20261110\submission_player_G2_shape_krecip.csv")
L1_DIR = _L1_DIR
SIM2_CACHE = L1_DIR / "sim2_cache"
SYM_CACHE = L1_DIR / "sym_cache"

WORKERS = 3
REWARD = np.exp(-np.arange(5, dtype=np.float64))

FAMS = (
    "d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix",
    "r4_n2", "r4_n3", "r4_pair", "r4_prefix",
    "self_n1", "self_n2", "self_n3", "opp_n1", "context_n1",
    "move_order", "d4_self1",
)
G2G_FAMS = ("d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix", "r4_n2", "r4_pair", "self_n1", "self_n2", "context_n1", "d4_self1")
G2G_COLOR_FAMS = ("d4_prefix", "d4_joseki", "r4_pair", "self_n1", "context_n1")
LLR_FAMS = ("d4_shape2", "d4_shape3", "d4_joseki", "d4_prefix", "r4_n2", "r4_pair", "r4_prefix", "self_n1", "self_n2", "context_n1", "d4_self1")


def extract_game_extended(task):
    """Single-pass extraction per game -> (tag, color, hd, bags_dict, s72_vec)."""
    tag, color, sgf, hd = task
    tc = color.upper()
    bags_g3, s72, actual_hd = g3.extract_game_features_g3(sgf, tc, hd)
    _, _, _, moves = g3.parse_canonical_sgf_moves(sgf, actual_hd)

    bags = {f: bags_g3[f] for f in bags_g3 if f in FAMS}
    self_n1 = Counter()
    opp_n1 = Counter()
    move_order = Counter()
    d4_self1 = Counter()

    total = max(1, len(moves))
    for i, (c_up, xy_lo, _pt, idx361) in enumerate(moves):
        bucket = min(9, int(10 * i / total))
        phase3 = 0 if i < 40 else (1 if i < 120 else 2)
        if c_up == tc:
            self_n1[f"s1|{xy_lo}"] += 1
            move_order[f"mo|s|{bucket}|{xy_lo}"] += 1
            if idx361 >= 0:
                ax_t = g3.OCTANT_ANCHORS[idx361][0]
                cx, cy = g3.D4_COORDS[ax_t][idx361]
                d4_self1[f"d4s|{phase3}|{cx},{cy}"] += 1
        else:
            opp_n1[f"o1|{xy_lo}"] += 1
            move_order[f"mo|o|{bucket}|{xy_lo}"] += 1

    bags["self_n1"] = self_n1
    bags["opp_n1"] = opp_n1
    bags["move_order"] = move_order
    bags["d4_self1"] = d4_self1
    return tag, tc, actual_hd, bags, s72


def _g2g_counter(col: str, bgs: dict) -> Counter:
    tgt = Counter()
    for f in G2G_FAMS:
        b = bgs[f]
        if b:
            tgt.update(b)
            if f in G2G_COLOR_FAMS:
                for tk, val in b.items():
                    tgt[f"{col}|{tk}"] += val
    return tgt


def _docs_to_vocab_csr(docs: list[Counter], vocab: dict[str, int]) -> csr_matrix:
    V = len(vocab)
    indptr = np.empty(len(docs) + 1, dtype=np.int64)
    indptr[0] = 0
    ix_chunks, val_chunks = [], []
    cur = 0
    for i, d in enumerate(docs):
        if d:
            locs, vals = [], []
            for k, v in d.items():
                c = vocab.get(k)
                if c is not None:
                    locs.append(c)
                    vals.append(v)
            if locs:
                ix_chunks.append(np.asarray(locs, dtype=np.int32))
                val_chunks.append(np.asarray(vals, dtype=np.float64))
                cur += len(locs)
        indptr[i + 1] = cur
    if cur == 0:
        return csr_matrix((len(docs), V), dtype=np.float64)
    return csr_matrix((np.concatenate(val_chunks), np.concatenate(ix_chunks), indptr), shape=(len(docs), V), dtype=np.float64)


def _sublinear_idf_l2(X: csr_matrix, idf: np.ndarray) -> csr_matrix:
    X = X.tocsr(copy=True)
    if X.nnz == 0:
        return X
    d = X.data
    m = d >= 1.0
    d[m] = 1.0 + np.log(d[m])
    d *= idf[X.indices]
    return normalize(X, norm="l2", copy=False)


def zhai_lafferty_fast_llr(
    pi_bg: np.ndarray,
    C_csr: csr_matrix,
    Qg_csr: csr_matrix,
    q_full_len: np.ndarray,
    mu: float = 180.0,
    burst_log: bool = True,
) -> np.ndarray:
    """Exact Zhai-Lafferty Dirichlet LLR over vocab(C) with exact full-query length normalization."""
    nc, V = C_csr.shape
    ng = Qg_csr.shape[0]
    if V == 0 or nc == 0 or ng == 0:
        return np.zeros((ng, nc), dtype=np.float64)
    C = C_csr.tocsr(copy=True)
    C.data = np.log1p(C.data / (mu * pi_bg[C.indices]))
    c_len = np.asarray(C_csr.sum(axis=1)).ravel()
    len_pen = np.log1p(c_len / mu)

    Qg = Qg_csr.tocsr(copy=True)
    if burst_log and Qg.nnz > 0:
        Qg.data = 1.0 + np.log(np.maximum(Qg.data, 1.0))

    return (Qg @ C.T).toarray() - q_full_len[:, None] * len_pen[None, :]


def aggregate_per_game_to_query(
    game_scores: np.ndarray,
    q_game_slices: list[tuple[int, int]],
    length_norm: bool = False,
) -> np.ndarray:
    nq = len(q_game_slices)
    nc = game_scores.shape[1]
    out = np.zeros((nq, nc), dtype=np.float64)
    for i, (s, e) in enumerate(q_game_slices):
        if e > s:
            v = game_scores[s:e].sum(axis=0)
            if length_norm:
                v /= float(e - s)
            out[i] = v
    return out


def zca_game_vectors(B_s72: np.ndarray, X_s72: np.ndarray, lam: float = 0.15) -> np.ndarray:
    mu = B_s72.mean(axis=0, keepdims=True)
    sd = np.maximum(B_s72.std(axis=0, keepdims=True), 1e-6)
    Bz = (B_s72 - mu) / sd
    Xz = (X_s72 - mu) / sd
    cov = (Bz.T @ Bz) / max(float(len(Bz)), 1.0)
    eigvals, eigvecs = np.linalg.eigh(cov)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + float(lam))
    W = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
    Xw = Xz @ W
    return normalize(Xw, norm="l2")


def prepare_bg_state(bg_pool: dict[str, list[dict]]) -> dict:
    """Extract F0-7 background statistics in ONE streaming pass using compact scalar Counters."""
    t0 = time.perf_counter()
    bids = sorted(bg_pool.keys())
    tasks = []
    b_slices = []
    g_idx = 0
    for bi, bid in enumerate(bids):
        s = g_idx
        for g in bg_pool[bid]:
            tasks.append((("bg", g_idx, bi), g["color"], g["sgf_content"], int(g.get("hd", -1)) if "hd" in g else None))
            g_idx += 1
        b_slices.append((s, g_idx))

    nbg_g = g_idx
    b_s72 = np.zeros((nbg_g, 72), dtype=np.float32)

    bg_df = {f: Counter() for f in FAMS}
    bg_sum = {f: Counter() for f in FAMS}
    bg_tot = {f: 0.0 for f in FAMS}
    # For color-tagged, store ONLY `B|...` and `W|...` deltas; unprefixed part reuses bg_df/bg_sum!
    col_df = {f: Counter() for f in FAMS}
    col_sum = {f: Counter() for f in FAMS}
    g2g_game_df = Counter()

    cur_bi = -1
    cur_all = {f: Counter() for f in FAMS}
    cur_b = {f: Counter() for f in FAMS}
    cur_w = {f: Counter() for f in FAMS}

    def flush_player():
        for f in FAMS:
            da = cur_all[f]
            if da:
                df_f = bg_df[f]
                sm_f = bg_sum[f]
                tot_add = 0.0
                for k, v in da.items():
                    df_f[k] += 1
                    sm_f[k] += v
                    tot_add += v
                bg_tot[f] += tot_add
                da.clear()
            for pref, dcol in (("B|", cur_b[f]), ("W|", cur_w[f])):
                if dcol:
                    cdf = col_df[f]
                    csm = col_sum[f]
                    for k, v in dcol.items():
                        pk = pref + k
                        cdf[pk] += 1
                        csm[pk] += v
                    dcol.clear()

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for (_, gi, bi), col, _hd, bgs, v72 in pool.map(extract_game_extended, tasks, chunksize=64):
            if bi != cur_bi:
                if cur_bi >= 0:
                    flush_player()
                cur_bi = bi
            b_s72[gi] = v72
            tgt_col = cur_b if col == "B" else cur_w
            for f in FAMS:
                bgk = bgs[f]
                if bgk:
                    cur_all[f].update(bgk)
                    tgt_col[f].update(bgk)
            gc_tok = _g2g_counter(col, bgs)
            for k in gc_tok:
                g2g_game_df[k] += 1

    if cur_bi >= 0:
        flush_player()

    del tasks, cur_all, cur_b, cur_w
    # Prune rare df==1 keys in sparse n3/shape3 bg counters ONLY if needed for tiny RAM? Keep df>=1 for exactness (~600MB total)
    gc.collect()
    print(f"[bg_pool] Prepared stats over {len(bids)} players / {nbg_g} games in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "nb": len(bids),
        "nbg_g": nbg_g,
        "b_slices": b_slices,
        "b_s72": b_s72,
        "bg_df": bg_df,
        "bg_sum": bg_sum,
        "bg_tot": bg_tot,
        "col_df": col_df,
        "col_sum": col_sum,
        "g2g_game_df": g2g_game_df,
    }


def extract_and_score_pool(
    pool_name: str,
    candidates: dict[str, list[dict]],
    questions: dict[str, list[dict]],
    bg_state: dict,
    truth: dict[str, str] | None = None,
    sizes: dict[str, int] | None = None,
    overwrite: bool = False,
) -> Path:
    cache_path = SYM_CACHE / f"{pool_name}_scores.npz"
    if cache_path.exists() and not overwrite:
        return cache_path
    SYM_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cids = sorted(candidates.keys())
    qids = sorted(questions.keys())
    nc, nq = len(cids), len(qids)
    nb = bg_state["nb"]
    nbg_g = bg_state["nbg_g"]

    tasks = []
    c_slices = []
    c_colors = []
    gi = 0
    for ci, cid in enumerate(cids):
        s = gi
        for g in candidates[cid]:
            tasks.append((("c", gi, ci), g["color"], g["sgf_content"], int(g.get("hd", -1)) if "hd" in g else None))
            c_colors.append(0 if g["color"].upper() == "B" else 1)
            gi += 1
        c_slices.append((s, gi))
    nc_g = gi

    q_slices = []
    q_colors = []
    qi_g = 0
    for qi, qid in enumerate(qids):
        s = qi_g
        for g in questions[qid]:
            tasks.append((("q", qi_g, qi), g["color"], g["sgf_content"], int(g.get("hd", -1)) if "hd" in g else None))
            q_colors.append(0 if g["color"].upper() == "B" else 1)
            qi_g += 1
        q_slices.append((s, qi_g))
    nq_g = qi_g

    c_all = [{f: Counter() for f in FAMS} for _ in cids]
    c_b = [{f: Counter() for f in FAMS} for _ in cids]
    c_w = [{f: Counter() for f in FAMS} for _ in cids]
    q_all = [{f: Counter() for f in FAMS} for _ in qids]
    q_b = [{f: Counter() for f in FAMS} for _ in qids]
    q_w = [{f: Counter() for f in FAMS} for _ in qids]

    c_nb = np.zeros(nc, dtype=np.int32)
    c_nw = np.zeros(nc, dtype=np.int32)
    q_nb = np.zeros(nq, dtype=np.int32)
    q_nw = np.zeros(nq, dtype=np.int32)

    s72_c = np.zeros((nc_g, 72), dtype=np.float32)
    s72_q = np.zeros((nq_g, 72), dtype=np.float32)

    cg_sparse_docs: list[Counter] = [None] * nc_g
    qg_sparse_docs: list[Counter] = [None] * nq_g
    q_game_llr: list[tuple[str, dict]] = [None] * nq_g

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for (kind, gi_x, ei), col, _hd, bgs, v72 in pool.map(extract_game_extended, tasks, chunksize=64):
            g_cnt = _g2g_counter(col, bgs)
            if kind == "c":
                s72_c[gi_x] = v72
                cg_sparse_docs[gi_x] = g_cnt
                tgt_all = c_all[ei]
                tgt_col = c_b[ei] if col == "B" else c_w[ei]
                if col == "B":
                    c_nb[ei] += 1
                else:
                    c_nw[ei] += 1
                for f in FAMS:
                    bf = bgs[f]
                    if bf:
                        tgt_all[f].update(bf)
                        tgt_col[f].update(bf)
            else:
                s72_q[gi_x] = v72
                qg_sparse_docs[gi_x] = g_cnt
                q_game_llr[gi_x] = (col, {f: bgs[f] for f in LLR_FAMS})
                tgt_all = q_all[ei]
                tgt_col = q_b[ei] if col == "B" else q_w[ei]
                if col == "B":
                    q_nb[ei] += 1
                else:
                    q_nw[ei] += 1
                for f in FAMS:
                    bf = bgs[f]
                    if bf:
                        tgt_all[f].update(bf)
                        tgt_col[f].update(bf)

    del tasks
    print(f"[{pool_name}] Extracted {nc_g + nq_g} games in {time.perf_counter()-t0:.1f}s", flush=True)

    payload = {
        "cids": np.asarray(cids),
        "qids": np.asarray(qids),
        "c_nb": c_nb,
        "c_nw": c_nw,
        "q_nb": q_nb,
        "q_nw": q_nw,
        "c_colors": np.asarray(c_colors, dtype=np.int8),
        "q_colors": np.asarray(q_colors, dtype=np.int8),
        "c_slices": np.asarray(c_slices, dtype=np.int32),
        "q_slices": np.asarray(q_slices, dtype=np.int32),
    }
    if truth is not None:
        clut = {c: i for i, c in enumerate(cids)}
        payload["truth_indices"] = np.asarray([clut[truth[q]] for q in qids], dtype=np.int64)
    if sizes is not None:
        payload["query_sizes"] = np.asarray([int(sizes[q]) for q in qids], dtype=np.int64)

    # 1. G2G sparse cosine similarity using vocab from C (preserves rare candidate game keys!) + bg_game_df IDF
    g2g_keys = sorted({k for d in cg_sparse_docs for k in d})
    g2g_vocab = {k: i for i, k in enumerate(g2g_keys)}
    g2g_df_bg = bg_state["g2g_game_df"]
    g2g_idf = np.asarray([math.log((nbg_g + 1.0) / (g2g_df_bg.get(k, 0) + 1.0)) + 1.0 for k in g2g_keys], dtype=np.float64)
    Cg_sp = _docs_to_vocab_csr(cg_sparse_docs, g2g_vocab)
    Qg_sp = _docs_to_vocab_csr(qg_sparse_docs, g2g_vocab)
    del cg_sparse_docs, qg_sparse_docs, g2g_keys
    payload["g2g_sparse_sim"] = (_sublinear_idf_l2(Qg_sp, g2g_idf) @ _sublinear_idf_l2(Cg_sp, g2g_idf).T).toarray().astype(np.float32)
    del Cg_sp, Qg_sp, g2g_vocab, g2g_idf

    # 2. Style72 ZCA (per-game & per-entity)
    b_s72 = bg_state["b_s72"]
    b_slices = bg_state["b_slices"]
    C_z72 = zca_game_vectors(b_s72, s72_c, lam=0.15)
    Q_z72 = zca_game_vectors(b_s72, s72_q, lam=0.15)
    payload["g2g_s72_sim"] = (Q_z72 @ C_z72.T).astype(np.float32)
    for ftag, sl in (("style48", slice(0, 48)), ("tac24", slice(48, 72)), ("style72", slice(0, 72))):
        b_ent = np.vstack([b_s72[s:e, sl].mean(axis=0) for s, e in b_slices])
        c_ent = np.vstack([s72_c[s:e, sl].mean(axis=0) for s, e in c_slices])
        q_ent = np.vstack([s72_q[s:e, sl].mean(axis=0) for s, e in q_slices])
        payload[f"ent_{ftag}_qc"] = (zca_game_vectors(b_ent, q_ent, lam=0.15) @ zca_game_vectors(b_ent, c_ent, lam=0.15).T).astype(np.float32)

    cand_has_b = c_nb > 0
    cand_has_w = c_nw > 0
    tot_q = np.maximum(q_nb + q_nw, 1).astype(np.float64)
    wb = (q_nb / tot_q)[:, None]
    ww = (q_nw / tot_q)[:, None]

    def merge_color_docs(d_b, d_w, fam):
        out = []
        for db, dw in zip(d_b, d_w):
            c = Counter(db[fam])
            c.update(dw[fam])
            for k, v in db[fam].items():
                c[f"B|{k}"] += v
            for k, v in dw[fam].items():
                c[f"W|{k}"] += v
            out.append(c)
        return out

    alpha_floor = 0.25
    # 3. Per-family scoring (< 0.5s per family using Candidate vocab + disjoint bg stats!)
    for fam in FAMS:
        c_docs = [x[fam] for x in c_all]
        q_docs = [x[fam] for x in q_all]
        keys_u = sorted({k for d in c_docs for k in d})
        vocab_u = {k: i for i, k in enumerate(keys_u)}
        V = len(vocab_u)
        bg_df_f = bg_state["bg_df"][fam]
        bg_sm_f = bg_state["bg_sum"][fam]

        if V > 0:
            idf = np.asarray([math.log((nb + 1.0) / (bg_df_f.get(k, 0) + 1.0)) + 1.0 for k in keys_u], dtype=np.float64)
            C_csr = _docs_to_vocab_csr(c_docs, vocab_u)
            Q_csr = _docs_to_vocab_csr(q_docs, vocab_u)
            payload[f"tf_{fam}_qc"] = (_sublinear_idf_l2(Q_csr, idf) @ _sublinear_idf_l2(C_csr, idf).T).toarray().astype(np.float32)

            # Same-color separate B and W TF-IDF
            Cb_tf = _docs_to_vocab_csr([x[fam] for x in c_b], vocab_u)
            Qb_tf = _docs_to_vocab_csr([x[fam] for x in q_b], vocab_u)
            Cw_tf = _docs_to_vocab_csr([x[fam] for x in c_w], vocab_u)
            Qw_tf = _docs_to_vocab_csr([x[fam] for x in q_w], vocab_u)
            Sb = (_sublinear_idf_l2(Qb_tf, idf) @ _sublinear_idf_l2(Cb_tf, idf).T).toarray()
            Sw = (_sublinear_idf_l2(Qw_tf, idf) @ _sublinear_idf_l2(Cw_tf, idf).T).toarray()
            for S_col, chas in ((Sb, cand_has_b), (Sw, cand_has_w)):
                if not chas.all():
                    valid_mean = np.where(chas[None, :], S_col, np.nan)
                    rm = np.nan_to_num(np.nanmean(valid_mean, axis=1, keepdims=True), nan=0.0)
                    S_col[:, ~chas] = rm
            payload[f"tfcol_{fam}_qc"] = (wb * Sb + ww * Sw).astype(np.float32)
            del Cb_tf, Qb_tf, Cw_tf, Qw_tf, Sb, Sw, Q_csr

        ct = merge_color_docs(c_b, c_w, fam)
        qt = merge_color_docs(q_b, q_w, fam)
        keys_t = sorted({k for d in ct for k in d})
        vocab_t = {k: i for i, k in enumerate(keys_t)}
        Vt = len(vocab_t)
        col_df_f = bg_state["col_df"][fam]
        col_sm_f = bg_state["col_sum"][fam]

        if Vt > 0:
            idft = np.asarray(
                [math.log((nb + 1.0) / ((col_df_f.get(k, 0) if (k.startswith("B|") or k.startswith("W|")) else bg_df_f.get(k, 0)) + 1.0)) + 1.0 for k in keys_t],
                dtype=np.float64,
            )
            Ct_csr = _docs_to_vocab_csr(ct, vocab_t)
            Qt_csr = _docs_to_vocab_csr(qt, vocab_t)
            payload[f"tftag_{fam}_qc"] = (_sublinear_idf_l2(Qt_csr, idft) @ _sublinear_idf_l2(Ct_csr, idft).T).toarray().astype(np.float32)
            del Qt_csr

        if fam in LLR_FAMS:
            if V > 0:
                qg_unp = [q_game_llr[i][1][fam] for i in range(nq_g)]
                q_full_len = np.asarray([sum(1.0 + math.log(max(float(v), 1.0)) for v in d.values()) for d in qg_unp], dtype=np.float64)
                Qgl_csr = _docs_to_vocab_csr(qg_unp, vocab_u)
                denom_u = float(bg_state["bg_tot"][fam]) + alpha_floor * float(max(len(bg_sm_f), V))
                pi_u = np.asarray([(bg_sm_f.get(k, 0.0) + alpha_floor) / denom_u for k in keys_u], dtype=np.float64)
                g_llr = zhai_lafferty_fast_llr(pi_u, C_csr, Qgl_csr, q_full_len, mu=180.0, burst_log=True)
                payload[f"pgllr_{fam}_qc"] = aggregate_per_game_to_query(g_llr, q_slices, length_norm=False).astype(np.float32)
                del Qgl_csr, g_llr

            if Vt > 0:
                qg_tag = []
                for i in range(nq_g):
                    col_i, d_map = q_game_llr[i]
                    dc = Counter(d_map[fam])
                    for tk, val in d_map[fam].items():
                        dc[f"{col_i}|{tk}"] += val
                    qg_tag.append(dc)
                qt_full_len = np.asarray([sum(1.0 + math.log(max(float(v), 1.0)) for v in d.values()) for d in qg_tag], dtype=np.float64)
                Qglt_csr = _docs_to_vocab_csr(qg_tag, vocab_t)
                denom_t = 2.0 * float(bg_state["bg_tot"][fam]) + alpha_floor * float(max(len(bg_sm_f) + len(col_sm_f), Vt))
                pi_t = np.asarray(
                    [((col_sm_f.get(k, 0.0) if (k.startswith("B|") or k.startswith("W|")) else bg_sm_f.get(k, 0.0)) + alpha_floor) / denom_t for k in keys_t],
                    dtype=np.float64,
                )
                g_llrt = zhai_lafferty_fast_llr(pi_t, Ct_csr, Qglt_csr, qt_full_len, mu=180.0, burst_log=True)
                payload[f"pgllrt_{fam}_qc"] = aggregate_per_game_to_query(g_llrt, q_slices, length_norm=False).astype(np.float32)
                del qg_tag, Qglt_csr, g_llrt

        if V > 0:
            del C_csr
        if Vt > 0:
            del Ct_csr
        del ct, qt

    np.savez_compressed(cache_path, **payload)
    del c_all, c_b, c_w, q_all, q_b, q_w, q_game_llr, payload
    gc.collect()
    print(f"[{pool_name}] Saved view cache in {time.perf_counter()-t0:.1f}s -> {cache_path.name}", flush=True)
    return cache_path


def row_z(a: np.ndarray) -> np.ndarray:
    x = np.asarray(a, dtype=np.float64)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True)
    sd[sd < 1e-12] = 1.0
    return (x - mu) / sd


def col_z(a: np.ndarray) -> np.ndarray:
    return row_z(a.T).T


def sym_z(a: np.ndarray) -> np.ndarray:
    return 0.5 * (row_z(a) + col_z(a))


def csls(a: np.ndarray, k: int = 10) -> np.ndarray:
    b = sym_z(a)
    nq, nc = b.shape
    kq = min(k, nc)
    kc = min(k, nq)
    rq = np.partition(b, nc - kq, axis=1)[:, -kq:].mean(axis=1)
    cc = np.partition(b, nq - kc, axis=0)[-kc:, :].mean(axis=0)
    return 2.0 * b - rq[:, None] - cc[None, :]


def unbalanced_sinkhorn(score: np.ndarray, tau: float = 0.3, gamma: float = 0.5, iters: int = 120) -> np.ndarray:
    if gamma <= 0.0:
        return score
    x = row_z(score)
    z = x / max(tau, 1e-6)
    z -= z.max(axis=1, keepdims=True)
    P = np.exp(np.clip(z, -60.0, 0.0))
    nq, nc = P.shape
    target_col = float(nq) / float(nc)
    for _ in range(iters):
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
        cs = np.maximum(P.sum(axis=0, keepdims=True), 1e-300)
        P *= np.power(target_col / cs, gamma)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    return P


def eval_score_matrix(mat: np.ndarray, truth_idx: np.ndarray, sizes: np.ndarray) -> dict:
    ranks = np.argsort(-mat, axis=1, kind="stable")[:, :5]
    hits = ranks == truth_idx[:, None]
    rew = np.zeros(len(truth_idx), dtype=np.float64)
    for k in range(5):
        rew[hits[:, k]] = REWARD[k]
    t1 = hits[:, 0].mean()
    t5 = hits.any(axis=1).mean()
    by_q = {int(sz): float(rew[sizes == sz].mean()) for sz in (1, 2, 3, 5)}
    return {"reward": float(rew.mean()), "top1": float(t1), "top5": float(t5), "by_k": by_q}


def g2g_pool_matrix(z: dict, beta_col: float = 0.15, tau_g: float = 0.15, w_s72: float = 0.25) -> np.ndarray:
    g_sp = z["g2g_sparse_sim"].astype(np.float64)
    g_st = z["g2g_s72_sim"].astype(np.float64)
    same_c = (z["q_colors"][:, None] == z["c_colors"][None, :]).astype(np.float64)
    G = (1.0 - w_s72) * g_sp + w_s72 * g_st + beta_col * same_c
    c_slices = z["c_slices"]
    q_slices = z["q_slices"]
    nc, nq = len(c_slices), len(q_slices)
    qg_to_c = np.empty((G.shape[0], nc), dtype=np.float64)
    inv_t = 1.0 / max(tau_g, 1e-4)
    for c_i, (cs, ce) in enumerate(c_slices):
        block = G[:, cs:ce] * inv_t
        qg_to_c[:, c_i] = tau_g * (logsumexp(block, axis=1) - math.log(max(ce - cs, 1)))
    out = np.empty((nq, nc), dtype=np.float64)
    for q_i, (qs, qe) in enumerate(q_slices):
        out[q_i] = qg_to_c[qs:qe].sum(axis=0)
    return out


def compute_named_bundles(z: dict) -> dict[str, np.ndarray]:
    g_ngram = np.mean([row_z(z[f"tf_{f}_qc"]) for f in ("self_n1", "self_n2", "r4_n2", "r4_n3")], axis=0)
    g_pref = row_z(z["tf_r4_prefix_qc"])
    g_ctx = np.mean([row_z(z[f"tf_{f}_qc"]) for f in ("context_n1", "opp_n1")], axis=0)
    g_mo = row_z(z["tf_move_order_qc"])
    safe_fixed = 0.25 * (g_ngram + g_pref + g_ctx + g_mo)

    g3_fams = (
        ("d4_shape2", 1.5), ("d4_shape3", 1.3), ("d4_joseki", 1.3), ("d4_prefix", 1.1),
        ("r4_prefix", 0.9), ("r4_n2", 1.0), ("r4_n3", 0.7), ("r4_pair", 1.1),
        ("self_n1", 1.0), ("self_n2", 1.1), ("context_n1", 1.3), ("d4_self1", 1.1),
        ("move_order", 0.7),
    )
    symb_unp = np.zeros_like(safe_fixed)
    wsum = 0.0
    for f, w in g3_fams:
        k = f"tf_{f}_qc"
        if k in z:
            symb_unp += w * row_z(z[k])
            wsum += w
    symb_unp += 1.4 * row_z(z["ent_style72_qc"])
    symb_unp /= (wsum + 1.4)

    symb_colsplit = np.zeros_like(safe_fixed)
    symb_tag = np.zeros_like(safe_fixed)
    ws = wt = 0.0
    for f, w in g3_fams:
        if f"tfcol_{f}_qc" in z:
            symb_colsplit += w * row_z(z[f"tfcol_{f}_qc"])
            ws += w
        if f"tftag_{f}_qc" in z:
            symb_tag += w * row_z(z[f"tftag_{f}_qc"])
            wt += w
    symb_colsplit = (symb_colsplit / max(ws, 1e-9)) * 0.85 + 0.15 * row_z(z["ent_style72_qc"])
    symb_tag = (symb_tag / max(wt, 1e-9)) * 0.85 + 0.15 * row_z(z["ent_style72_qc"])

    llr_fams = (
        ("d4_shape2", 1.5), ("d4_shape3", 1.2), ("d4_joseki", 1.3), ("d4_prefix", 1.2),
        ("r4_prefix", 1.0), ("r4_n2", 1.0), ("r4_pair", 1.1),
        ("self_n1", 0.8), ("self_n2", 1.0), ("context_n1", 1.3), ("d4_self1", 1.0),
    )
    llr_unp = np.zeros_like(safe_fixed)
    llr_tag = np.zeros_like(safe_fixed)
    wu = wlt = 0.0
    for f, w in llr_fams:
        if f"pgllr_{f}_qc" in z:
            llr_unp += w * row_z(z[f"pgllr_{f}_qc"])
            wu += w
        if f"pgllrt_{f}_qc" in z:
            llr_tag += w * row_z(z[f"pgllrt_{f}_qc"])
            wlt += w
    llr_unp /= max(wu, 1e-9)
    llr_tag /= max(wlt, 1e-9)

    g2g_010 = g2g_pool_matrix(z, beta_col=0.10, tau_g=0.10, w_s72=0.25)
    g2g_020 = g2g_pool_matrix(z, beta_col=0.15, tau_g=0.20, w_s72=0.25)

    return {
        "safe_r8_fixed": safe_fixed,
        "symb_unp": symb_unp,
        "symb_colsplit": symb_colsplit,
        "symb_tag": symb_tag,
        "pg_llr_unp": llr_unp,
        "pg_llr_tag": llr_tag,
        "g2g_lse_t10": row_z(g2g_010),
        "g2g_lse_t20": row_z(g2g_020),
    }


def build_combo(bdict: dict, cname: str) -> np.ndarray:
    if cname == "safe_r8_fixed":
        return bdict["safe_r8_fixed"]
    if cname == "symb_unp":
        return bdict["symb_unp"]
    if cname == "symb_col":
        return 0.5 * bdict["symb_colsplit"] + 0.5 * bdict["symb_tag"]
    if cname == "llr_tag":
        return bdict["pg_llr_tag"]
    if cname == "g2g_lse":
        return 0.5 * bdict["g2g_lse_t10"] + 0.5 * bdict["g2g_lse_t20"]
    if cname == "mix_symb_llr":
        return 0.35 * bdict["symb_unp"] + 0.30 * bdict["symb_tag"] + 0.35 * bdict["pg_llr_tag"]
    if cname == "mix_all_eq":
        return 0.20 * bdict["symb_unp"] + 0.20 * bdict["symb_colsplit"] + 0.20 * bdict["symb_tag"] + 0.25 * bdict["pg_llr_tag"] + 0.15 * bdict["g2g_lse_t10"]
    if cname == "mix_llr_heavy":
        return 0.15 * bdict["symb_unp"] + 0.15 * bdict["symb_tag"] + 0.20 * bdict["pg_llr_unp"] + 0.30 * bdict["pg_llr_tag"] + 0.20 * bdict["g2g_lse_t10"]
    raise ValueError(cname)


def write_valid_1600(pub2_score: np.ndarray, priv2_score: np.ndarray, pub2_cids: list[str], pub2_qids: list[str], priv2_cids: list[str], priv2_qids: list[str], out_csv: Path, meta_info: dict):
    old_rows = list(csv.DictReader(G2_OLD_SUB.open("r", encoding="utf-8-sig", newline="")))
    assert len(old_rows) == 800
    rows = list(old_rows)
    for sc, cids, qids in ((pub2_score, pub2_cids, pub2_qids), (priv2_score, priv2_cids, priv2_qids)):
        order = np.argsort(-sc, axis=1, kind="stable")[:, :5]
        for qid, ix in zip(qids, order):
            rows.append({"question_id": qid, **{f"top_{k+1}": cids[int(ix[k])] for k in range(5)}})
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    new_pub = [r for r in rows if r["question_id"].startswith("pub2_")]
    new_priv = [r for r in rows if r["question_id"].startswith("priv2_")]
    v = valmod.validate_submission(out_csv, old_rows, {"pub2_": new_pub, "priv2_": new_priv})
    v.update(meta_info)
    out_csv.with_suffix(".validation.json").write_text(json.dumps(v, indent=2) + "\n", encoding="utf-8")
    return v


def read_official_pool(prefix: str):
    suff = "public" if prefix == "pub2_" else "private"
    cr = list(csv.DictReader((TESTS / f"player_identification_candidates2_{suff}.csv").open("r", encoding="utf-8-sig", newline="")))
    qr = list(csv.DictReader((TESTS / f"player_identification_test2_{suff}.csv").open("r", encoding="utf-8-sig", newline="")))
    c = defaultdict(list)
    for r in cr:
        c[r["player_id"]].append({"game_id": r["game_id"], "sgf_content": r["sgf_content"], "color": r["color"].upper()})
    q = {}
    for r in qr:
        n = int(r["num_games"])
        qid = r["question_id"]
        q[qid] = [{"game_id": f"{qid}_{i}", "sgf_content": r[f"sgf_{i}"], "color": r[f"color_{i}"].upper()} for i in range(1, n + 1)]
    return dict(c), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    L1_DIR.mkdir(parents=True, exist_ok=True)
    needed_names = ("sim2_tuning", "sim2_confirm", "official_pub2", "official_priv2")
    bg_state = None
    if args.overwrite or any(not (SYM_CACHE / f"{n}_scores.npz").exists() for n in needed_names):
        bg_pool = g3.json_load(SIM2_CACHE / "bg_pool.json.gz")
        bg_state = prepare_bg_state(bg_pool)
        del bg_pool
        gc.collect()

    if args.overwrite or not (SYM_CACHE / "sim2_tuning_scores.npz").exists():
        sim_t = g3.json_load(SIM2_CACHE / "sim2_tuning.json.gz")
        t_npz = extract_and_score_pool("sim2_tuning", sim_t["candidates"], sim_t["questions"], bg_state, sim_t["truth"], sim_t["sizes"], overwrite=args.overwrite)
        del sim_t
        gc.collect()
    else:
        t_npz = SYM_CACHE / "sim2_tuning_scores.npz"

    if args.overwrite or not (SYM_CACHE / "sim2_confirm_scores.npz").exists():
        sim_c = g3.json_load(SIM2_CACHE / "sim2_confirm.json.gz")
        c_npz = extract_and_score_pool("sim2_confirm", sim_c["candidates"], sim_c["questions"], bg_state, sim_c["truth"], sim_c["sizes"], overwrite=args.overwrite)
        del sim_c
        gc.collect()
    else:
        c_npz = SYM_CACHE / "sim2_confirm_scores.npz"

    if args.overwrite or not (SYM_CACHE / "official_pub2_scores.npz").exists():
        pub_c, pub_q = read_official_pool("pub2_")
        p2_npz = extract_and_score_pool("official_pub2", pub_c, pub_q, bg_state, overwrite=args.overwrite)
        del pub_c, pub_q
        gc.collect()
    else:
        p2_npz = SYM_CACHE / "official_pub2_scores.npz"

    if args.overwrite or not (SYM_CACHE / "official_priv2_scores.npz").exists():
        priv_c, priv_q = read_official_pool("priv2_")
        v2_npz = extract_and_score_pool("official_priv2", priv_c, priv_q, bg_state, overwrite=args.overwrite)
        del priv_c, priv_q
        gc.collect()
    else:
        v2_npz = SYM_CACHE / "official_priv2_scores.npz"

    del bg_state
    gc.collect()

    zt = dict(np.load(t_npz, allow_pickle=False))
    bt = compute_named_bundles(zt)
    truth_t, sz_t = zt["truth_indices"], zt["query_sizes"]

    print("\n=== L1 SIM2_TUNING Individual Bundles (Raw Argmax) ===", flush=True)
    tune_table = {}
    for name, mat in bt.items():
        m = eval_score_matrix(mat, truth_t, sz_t)
        tune_table[name] = m
        by_s = " ".join(f"q{k}={v:.4f}" for k, v in m["by_k"].items())
        print(f"  {name:18s}: reward={m['reward']:.6f} top1={m['top1']:.4f} top5={m['top5']:.4f} | {by_s}", flush=True)

    norm_fns = {"row_z": row_z, "sym_z": sym_z, "csls10": lambda m: csls(m, 10), "csls20": lambda m: csls(m, 20)}
    combo_names = ("safe_r8_fixed", "symb_unp", "symb_col", "llr_tag", "g2g_lse", "mix_symb_llr", "mix_all_eq", "mix_llr_heavy")

    best_cfg = None
    best_rew = -1.0
    print("\n=== L1 SIM2_TUNING Norm & Capacity-Relaxed Sinkhorn Sweep ===", flush=True)
    for cname in combo_names:
        mat = build_combo(bt, cname)
        sub_best = None
        for nname, nfn in norm_fns.items():
            nm = nfn(mat)
            for gamma in (0.0, 0.15, 0.30, 0.50, 0.75, 1.0):
                pm = unbalanced_sinkhorn(nm, tau=0.30, gamma=gamma) if gamma > 0 else nm
                ev = eval_score_matrix(pm, truth_t, sz_t)
                if ev["reward"] > best_rew:
                    best_rew = ev["reward"]
                    best_cfg = {"combo": cname, "norm": nname, "gamma": gamma, "tune_metrics": ev}
                if sub_best is None or ev["reward"] > sub_best[0]["reward"]:
                    sub_best = (ev, nname, gamma)
        m0 = eval_score_matrix(mat, truth_t, sz_t)
        by_s = " ".join(f"q{k}={v:.4f}" for k, v in sub_best[0]["by_k"].items())
        print(
            f"  {cname:16s}: raw={m0['reward']:.6f} -> best({sub_best[1]}, gamma={sub_best[2]:.2f})={sub_best[0]['reward']:.6f} "
            f"top1={sub_best[0]['top1']:.4f} top5={sub_best[0]['top5']:.4f} | {by_s}",
            flush=True,
        )

    del zt, bt
    gc.collect()

    (L1_DIR / "symbolic_frozen_decision.json").write_text(json.dumps(best_cfg, indent=2) + "\n", encoding="utf-8")

    zc = dict(np.load(c_npz, allow_pickle=False))
    bc = compute_named_bundles(zc)
    truth_c, sz_c = zc["truth_indices"], zc["query_sizes"]

    def apply_frozen(bdict, cfg):
        m = build_combo(bdict, cfg["combo"])
        m = norm_fns[cfg["norm"]](m)
        if cfg["gamma"] > 0:
            m = unbalanced_sinkhorn(m, tau=0.30, gamma=cfg["gamma"])
        return m

    safe_c_m = eval_score_matrix(bc["safe_r8_fixed"], truth_c, sz_c)
    best_c_m = eval_score_matrix(apply_frozen(bc, best_cfg), truth_c, sz_c)
    print("\n=== L1 SIM2_CONFIRM (ONE-SHOT FROZEN EVALUATION) ===", flush=True)
    print(f"  SAFE_R8_FIXED : reward={safe_c_m['reward']:.6f} top1={safe_c_m['top1']:.4f} top5={safe_c_m['top5']:.4f} by_k={safe_c_m['by_k']}", flush=True)
    print(f"  SYM_BEST ({best_cfg['combo']}+{best_cfg['norm']}+g={best_cfg['gamma']}): reward={best_c_m['reward']:.6f} top1={best_c_m['top1']:.4f} top5={best_c_m['top5']:.4f} by_k={best_c_m['by_k']}", flush=True)
    del zc, bc
    gc.collect()

    zp = dict(np.load(p2_npz, allow_pickle=False))
    zv = dict(np.load(v2_npz, allow_pickle=False))
    bp, bv = compute_named_bundles(zp), compute_named_bundles(zv)

    safe_val = write_valid_1600(
        bp["safe_r8_fixed"], bv["safe_r8_fixed"],
        zp["cids"].tolist(), zp["qids"].tolist(), zv["cids"].tolist(), zv["qids"].tolist(),
        UPLOAD / "submission_player_v2_SAFE.csv",
        {"method": "Bug-fixed R8 positive integer count TF-IDF nearest centroid", "sim2_confirm_reward": safe_c_m["reward"]},
    )
    best_sym_val = write_valid_1600(
        apply_frozen(bp, best_cfg), apply_frozen(bv, best_cfg),
        zp["cids"].tolist(), zp["qids"].tolist(), zv["cids"].tolist(), zv["qids"].tolist(),
        UPLOAD / "submission_player_v2_SYM_BEST.csv",
        {"method": f"Symbolic+LLR+G2G+Relaxed ({best_cfg['combo']}+{best_cfg['norm']}+g={best_cfg['gamma']})", "sim2_confirm_reward": best_c_m["reward"]},
    )

    out_summary = {
        "sim2_tuning_bundles": tune_table,
        "frozen_decision": best_cfg,
        "sim2_confirm_safe_fixed": safe_c_m,
        "sim2_confirm_sym_best": best_c_m,
        "safe_validation_sha256": safe_val["sha256"],
        "sym_best_validation_sha256": best_sym_val["sha256"],
    }
    (L1_DIR / "symbolic_results.json").write_text(json.dumps(out_summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
