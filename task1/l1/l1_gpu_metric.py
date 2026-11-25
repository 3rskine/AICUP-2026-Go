"""L1 Step 3: Deep GPU Go Player Metric Network (SE-ResNet19x19 + MoveTransformer + Style72).

Trains strictly on disjoint F0-7 `neural_train_players` (zero overlap with sim2_tuning, sim2_confirm,
bg_pool, Fold 8, or Fold 9).

Features & Architecture:
  1. D4-equivariant on-GPU augmentation (8 dihedral symmetries during training + 8-way D4 TTA eval).
  2. Branch A (Spatial 19x19 SE-ResNet): Vectorized GPU scatter constructs 18 board channels
     (Early/Mid/Late self & opp stones, first-40 move order, local reply vs tenuki map,
      multi-visit ko/cut hotspots, mean move phase time, net balance, coordinate biases).
  3. Branch B (Move-Sequence Conformer/Transformer): 1D depthwise conv stem + Pre-LN Transformer
     over canonical coordinates + relative move deltas (dx_prev, dy_prev, dx_self, dy_self, phase)
     with Multi-Query Attentive Statistics Pooling across self/opp & opening/mid/end.
  4. Branch C (Style72 + Color/HD Meta ResMLP): D4-invariant tactical24 + style48 + color/HD flags.
  5. Outputs color-invariant `z_base` (256-d) & color-conditioned `z_col` (256-d).
  6. Trained with SubCenter-ArcFace (K=3) + Episodic `test2` (1/2/3/5q vs 10c) LogSumExp & Centroid Loss.

Tunes fusion with `sym_cache` + normalization/Sinkhorn STRICTLY on `sim2_tuning`, freezes config,
and scores `sim2_confirm` ONCE. Emits validated LF/no-BOM 1600-row CSVs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import mmap
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_WINDOWS_L1 = Path(r"<WORKSPACE>\NOPE_AICUP\reports\local_20261112\L1_t1_v2_upgrade")
_L1_DIR = Path(os.environ.get("L1_DIR", str(Path(__file__).resolve().parent)))
_WINDOWS_TOOLS = Path(r"<WORKSPACE>\NOPE_AICUP\data\legacy\aicup-wt-t1rm\tools")
_TOOLS = _L1_DIR / "tools"
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(_L1_DIR))
import t1_repertoire_g3 as g3  # noqa: E402
import t1_v2_safe_sim2 as valmod  # noqa: E402
import l1_symbolic_solve as sym  # noqa: E402

NOPE = Path(os.environ.get("NOPE_DIR", str(Path(__file__).resolve().parent)))
INTACT_TRAIN = Path(r"<WORKSPACE>\AICUP-2026-Go-main-6b4aeb\data\training")
HANDOFF = NOPE / "handoff_v2"
L1_DIR = _L1_DIR
SIM2_CACHE = L1_DIR / "sim2_cache"
SYM_CACHE = L1_DIR / "sym_cache"
NN_CACHE = L1_DIR / "nn_cache"
UPLOAD = NOPE / "dispatch" / "UPLOAD_ME"
SUB_DIR = NOPE / "submissions" / "candidate_20261112_t1_v2_best"

MAX_PLY = 240
WORKERS = 3
PAD_COORD = 362
PASS_COORD = 361
HD_RE_BYTES = re.compile(rb"\bHD\[(\d+)\]")


def _compact_worker(task: tuple) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one game into compact canonical (coords[240], side[240], s72[72], meta[4])."""
    idx_out, color, sgf_text, hd_hint = task
    tc = color.upper()
    actual_hd, ab_idx, aw_idx, moves = g3.parse_canonical_sgf_moves(sgf_text, hd_hint)

    onboard: list[tuple[str, int, int]] = []
    my_pts: list[tuple[int, int]] = []
    my_resp: list[int] = []
    prev_col = None
    prev_pt = None

    coords = np.full(MAX_PLY, PAD_COORD, dtype=np.uint16)
    side = np.zeros(MAX_PLY, dtype=np.uint8)
    n_own = 0

    for i, (c_up, _xy_lo, pt, idx361) in enumerate(moves):
        if i < MAX_PLY:
            coords[i] = np.uint16(idx361 if idx361 >= 0 else PASS_COORD)
            side[i] = 1 if c_up == tc else 2
        if c_up == tc:
            n_own += 1
        if pt is not None:
            onboard.append((c_up, pt[0], pt[1]))
            if c_up == tc:
                my_pts.append(pt)
                if prev_col is not None and prev_col != tc and prev_pt is not None:
                    my_resp.append(abs(pt[0] - prev_pt[0]) + abs(pt[1] - prev_pt[1]))
            prev_col = c_up
            prev_pt = pt
        else:
            prev_col = c_up
            prev_pt = None

    total_all = len(onboard)
    cut = (2 * total_all) // 3
    my_end = [(c, r) for ch, c, r in onboard[cut:] if ch == tc]
    s48 = g3._side_feats_d4(my_pts, total_all, my_resp, my_end)
    t24 = g3._board_replay_tac24(ab_idx, aw_idx, moves, tc)
    s72 = np.concatenate([s48, t24]).astype(np.float16)
    meta = np.array(
        [
            1.0 if tc == "W" else 0.0,
            1.0 if actual_hd >= 1 else 0.0,
            min(len(moves), 400) / 400.0,
            min(n_own, 200) / 200.0,
        ],
        dtype=np.float16,
    )
    return idx_out, coords, side, s72, meta


def _extract_compact_list(tasks: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(tasks)
    coords = np.empty((n, MAX_PLY), dtype=np.uint16)
    side = np.empty((n, MAX_PLY), dtype=np.uint8)
    s72 = np.empty((n, 72), dtype=np.float16)
    meta = np.empty((n, 4), dtype=np.float16)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i_out, c_arr, s_arr, v_arr, m_arr in pool.map(_compact_worker, tasks, chunksize=128):
            coords[i_out] = c_arr
            side[i_out] = s_arr
            s72[i_out] = v_arr
            meta[i_out] = m_arr
    return coords, side, s72, meta


def prepare_nn_cache(overwrite: bool = False) -> None:
    NN_CACHE.mkdir(parents=True, exist_ok=True)
    needed = [
        NN_CACHE / "train_compact.npz",
        NN_CACHE / "sim2_tuning_compact.npz",
        NN_CACHE / "sim2_confirm_compact.npz",
        NN_CACHE / "official_pub2_compact.npz",
        NN_CACHE / "official_priv2_compact.npz",
    ]
    if not overwrite and all(p.exists() for p in needed):
        print("[L1-NN-Prep] All compact nn_cache npz files exist.", flush=True)
        return

    splits = json.loads((SIM2_CACHE / "player_splits.json").read_text(encoding="utf-8"))
    split_man = json.loads((HANDOFF / "split_manifest_v1.json").read_text(encoding="utf-8"))
    f8_set = set(map(str, split_man["inner_val_players"]))
    f9_set = set(map(str, split_man["outer_holdout_players"]))
    held_set = set(splits["tune_players"]) | set(splits["confirm_players"]) | set(splits["bg_players"])
    neural_players = sorted(splits["neural_train_players"])
    neural_set = set(neural_players)
    assert not (neural_set & (f8_set | f9_set | held_set)), "Player split overlap detected!"
    pid_to_idx = {p: i for i, p in enumerate(neural_players)}

    train_out = NN_CACHE / "train_compact.npz"
    if overwrite or not train_out.exists():
        t0 = time.perf_counter()
        print(f"[L1-NN-Prep] Streaming intact F0-7 games for {len(neural_players)} disjoint training players...", flush=True)
        coords_parts, side_parts, s72_parts, meta_parts, pid_parts = [], [], [], [], []
        tot_games = 0

        for path in sorted(INTACT_TRAIN.glob("train_*.csv")):
            tf0 = time.perf_counter()
            file_tasks = []
            file_pids = []
            with open(path, "rb") as fh:
                sz = fh.seek(0, 2)
                fh.seek(0)
                with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                    pos = mm.find(b"\n") + 1
                    while pos < sz:
                        end = mm.find(b"\n", pos)
                        if end < 0:
                            end = sz
                        c1 = mm.find(b",", pos, end)
                        pid = mm[pos:c1].decode("utf-8").strip().strip('"')
                        if pid in neural_set:
                            c2 = mm.find(b",", c1 + 1, end)
                            c3 = mm.find(b",", c2 + 1, end)
                            c4 = mm.find(b",", c3 + 1, end)
                            col = mm[c3 + 1 : c4].decode("utf-8").strip().strip('"').upper()
                            m = HD_RE_BYTES.search(mm[c4 + 1 : min(end, c4 + 140)])
                            hd = int(m.group(1)) if m else 0
                            if hd <= 1 and col in ("B", "W"):
                                row = next(csv.reader([mm[pos:end].decode("utf-8")]))
                                file_tasks.append((len(file_tasks), col, row[4], hd))
                                file_pids.append(pid_to_idx[pid])
                        pos = end + 1
            if file_tasks:
                c_a, s_a, v_a, m_a = _extract_compact_list(file_tasks)
                coords_parts.append(c_a)
                side_parts.append(s_a)
                s72_parts.append(v_a)
                meta_parts.append(m_a)
                pid_parts.append(np.asarray(file_pids, dtype=np.int32))
                tot_games += len(file_tasks)
            del file_tasks, file_pids
            gc.collect()
            print(f"  {path.name}: total_accumulated={tot_games:,} games ({time.perf_counter()-tf0:.1f}s)", flush=True)

        coords_all = np.concatenate(coords_parts, axis=0)
        side_all = np.concatenate(side_parts, axis=0)
        s72_all = np.concatenate(s72_parts, axis=0)
        meta_all = np.concatenate(meta_parts, axis=0)
        pids_all = np.concatenate(pid_parts, axis=0)
        del coords_parts, side_parts, s72_parts, meta_parts, pid_parts
        gc.collect()

        # Fit style72 mean/std strictly on disjoint training set
        s72_f32 = np.nan_to_num(s72_all.astype(np.float32), nan=0.0, posinf=3.0, neginf=-3.0)
        s72_mean = s72_f32.mean(axis=0).astype(np.float32)
        s72_std = np.maximum(s72_f32.std(axis=0), 1e-4).astype(np.float32)

        np.savez(
            train_out,
            coords=coords_all,
            side=side_all,
            s72=s72_all,
            meta=meta_all,
            pid_idx=pids_all,
            n_players=np.int32(len(neural_players)),
            s72_mean=s72_mean,
            s72_std=s72_std,
        )
        del coords_all, side_all, s72_all, meta_all, pids_all, s72_f32
        gc.collect()
        print(f"[L1-NN-Prep] Saved train_compact.npz ({tot_games:,} games) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Extract compact caches for sim2_tuning, sim2_confirm, official_pub2, official_priv2 in EXACT sym_cache order
    def build_eval_compact(pool_name: str, cand: dict, ques: dict, truth: dict | None, sizes: dict | None):
        out_p = NN_CACHE / f"{pool_name}_compact.npz"
        if not overwrite and out_p.exists():
            return
        t0 = time.perf_counter()
        cids = sorted(cand.keys())
        qids = sorted(ques.keys())
        tasks = []
        c_slices, q_slices = [], []
        c_colors, q_colors = [], []
        for cid in cids:
            s = len(tasks)
            for g in cand[cid]:
                tasks.append((len(tasks), g["color"].upper(), g["sgf_content"], int(g["hd"]) if "hd" in g else None))
                c_colors.append(0 if g["color"].upper() == "B" else 1)
            c_slices.append((s, len(tasks)))
        cand_end = len(tasks)
        for qid in qids:
            s = len(tasks)
            for g in ques[qid]:
                tasks.append((len(tasks), g["color"].upper(), g["sgf_content"], int(g["hd"]) if "hd" in g else None))
                q_colors.append(0 if g["color"].upper() == "B" else 1)
            q_slices.append((s - cand_end, len(tasks) - cand_end))

        c_a, s_a, v_a, m_a = _extract_compact_list(tasks)
        payload = {
            "cids": np.asarray(cids),
            "qids": np.asarray(qids),
            "c_slices": np.asarray(c_slices, dtype=np.int32),
            "q_slices": np.asarray(q_slices, dtype=np.int32),
            "c_colors": np.asarray(c_colors, dtype=np.int8),
            "q_colors": np.asarray(q_colors, dtype=np.int8),
            "c_coords": c_a[:cand_end],
            "c_side": s_a[:cand_end],
            "c_s72": v_a[:cand_end],
            "c_meta": m_a[:cand_end],
            "q_coords": c_a[cand_end:],
            "q_side": s_a[cand_end:],
            "q_s72": v_a[cand_end:],
            "q_meta": m_a[cand_end:],
        }
        if truth is not None:
            clut = {c: i for i, c in enumerate(cids)}
            payload["truth_indices"] = np.asarray([clut[truth[q]] for q in qids], dtype=np.int64)
        if sizes is not None:
            payload["query_sizes"] = np.asarray([int(sizes[q]) for q in qids], dtype=np.int64)
        np.savez(out_p, **payload)
        print(f"  Built {out_p.name} ({len(tasks):,} games) in {time.perf_counter()-t0:.1f}s", flush=True)

    for pname, sim_fn in (("sim2_tuning", "sim2_tuning.json.gz"), ("sim2_confirm", "sim2_confirm.json.gz")):
        if overwrite or not (NN_CACHE / f"{pname}_compact.npz").exists():
            obj = g3.json_load(SIM2_CACHE / sim_fn)
            build_eval_compact(pname, obj["candidates"], obj["questions"], obj["truth"], obj["sizes"])
            del obj
            gc.collect()

    for pname, pref in (("official_pub2", "pub2_"), ("official_priv2", "priv2_")):
        if overwrite or not (NN_CACHE / f"{pname}_compact.npz").exists():
            c_d, q_d = sym.read_official_pool(pref)
            build_eval_compact(pname, c_d, q_d, None, None)
            del c_d, q_d
            gc.collect()


# ==============================================================================
# GPU Vectorized Board Feature Construction & Hybrid GoPlayerNet
# ==============================================================================

def build_d4_perm_table() -> torch.Tensor:
    tbl = np.zeros((8, 363), dtype=np.int64)
    for t in range(8):
        for p in range(361):
            tbl[t, p] = g3.D4_IDX[t][p]
        tbl[t, PASS_COORD] = PASS_COORD
        tbl[t, PAD_COORD] = PAD_COORD
    return torch.from_numpy(tbl)


class SEBlock2D(nn.Module):
    def __init__(self, ch: int, drop: float = 0.05):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, max(ch // 8, 8), 1),
            nn.SiLU(),
            nn.Conv2d(max(ch // 8, 8), ch, 1),
            nn.Sigmoid(),
        )
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.b1(self.c1(x)))
        h = self.drop(h)
        h = self.b2(self.c2(h))
        h = h * self.se(h)
        return F.silu(x + h)


class AttnStatsPool(nn.Module):
    def __init__(self, dim: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.Linear(dim, n_heads)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D], mask: [B, T] bool
        logits = self.attn(x).float()  # [B, T, H]
        m = mask.unsqueeze(-1)
        has_any = mask.any(dim=1, keepdim=True).unsqueeze(-1)
        logits = logits.masked_fill(~m, -1e4)
        w = torch.softmax(logits, dim=1) * m.float()
        w = w * has_any.float()
        # [B, H, D] -> mean over heads -> [B, D] plus weighted mean over last dimension
        pooled = torch.einsum("bth,btd->bhd", w.to(x.dtype), x)
        return pooled.reshape(x.size(0), -1)


class GoPlayerNet(nn.Module):
    def __init__(self, s72_mean: np.ndarray, s72_std: np.ndarray, emb_dim: int = 256):
        super().__init__()
        self.register_buffer("d4_perm", build_d4_perm_table())
        self.register_buffer("s72_mean", torch.from_numpy(s72_mean).float())
        self.register_buffer("s72_std", torch.from_numpy(s72_std).float())

        # Fixed coordinate planes on 19x19 (col/18, row/18, min_edge/9)
        xs = torch.arange(19, dtype=torch.float32) / 18.0
        ys = torch.arange(19, dtype=torch.float32) / 18.0
        gx = xs.view(19, 1).expand(19, 19)
        gy = ys.view(1, 19).expand(19, 19)
        ge = torch.minimum(torch.minimum(gx, 1.0 - gx), torch.minimum(gy, 1.0 - gy)) * 2.0
        self.register_buffer("coord_planes", torch.stack([gx, gy, ge], dim=0).unsqueeze(0))  # [1, 3, 19, 19]

        # 19x19 Spatial SE-ResNet (18 channels -> 96 -> 128)
        self.sp_stem = nn.Sequential(nn.Conv2d(18, 96, 3, padding=1, bias=False), nn.BatchNorm2d(96), nn.SiLU())
        self.sp_b1 = SEBlock2D(96, drop=0.05)
        self.sp_b2 = SEBlock2D(96, drop=0.05)
        self.sp_proj1 = nn.Sequential(nn.Conv2d(96, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.SiLU())
        self.sp_b3 = SEBlock2D(128, drop=0.05)
        self.sp_b4 = SEBlock2D(128, drop=0.05)
        self.sp_head = nn.Sequential(
            nn.Linear(128 * 3, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )

        # Sequential Move Conformer + Transformer
        d_tr = 160
        self.pt_emb = nn.Embedding(363, 48, padding_idx=PAD_COORD)
        self.side_emb = nn.Embedding(3, 16, padding_idx=0)
        self.ply_emb = nn.Embedding(MAX_PLY, 16)
        self.geo_proj = nn.Linear(12, 32)
        self.seq_in = nn.Sequential(nn.Linear(48 + 16 + 16 + 32, d_tr), nn.LayerNorm(d_tr), nn.SiLU())
        self.dw_conv = nn.Conv1d(d_tr, d_tr, kernel_size=5, padding=2, groups=d_tr)
        self.pw_conv = nn.Sequential(nn.Conv1d(d_tr, d_tr, 1), nn.SiLU())
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_tr, nhead=4, dim_feedforward=320, dropout=0.10, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.pool_self_open = AttnStatsPool(d_tr, n_heads=1)
        self.pool_self_mid = AttnStatsPool(d_tr, n_heads=1)
        self.pool_self_all = AttnStatsPool(d_tr, n_heads=2)
        self.pool_opp_all = AttnStatsPool(d_tr, n_heads=1)
        self.seq_head = nn.Sequential(nn.Linear(d_tr * 5, 320), nn.LayerNorm(320), nn.SiLU())

        # Style72 + Meta MLP
        self.style_mlp = nn.Sequential(
            nn.Linear(76, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(192, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        # Dual Projection Heads (Base Invariant + Color-Conditioned)
        self.fuse_proj = nn.Sequential(
            nn.Linear(256 + 320 + 128, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(512, emb_dim),
        )
        self.color_delta = nn.Sequential(
            nn.Linear(emb_dim + 4, 256),
            nn.SiLU(),
            nn.Linear(256, emb_dim),
        )
        self.col_alpha = nn.Parameter(torch.tensor(0.35))

    def _build_spatial_and_seq_inputs(self, coords: torch.Tensor, side: torch.Tensor, meta: torch.Tensor, sym_ids: torch.Tensor | None):
        b, t_len = coords.shape
        dev = coords.device
        if sym_ids is not None:
            # sym_ids: [B] in 0..7
            c_aug = self.d4_perm[sym_ids.unsqueeze(1), coords.long()]
        else:
            c_aug = coords.long()

        on_board = c_aug < 361
        c_safe = torch.where(on_board, c_aug, torch.zeros_like(c_aug))
        is_self = (side == 1) & on_board
        is_opp = (side == 2) & on_board

        # Relative ply & phase
        t_idx = torch.arange(t_len, device=dev, dtype=torch.float32).unsqueeze(0).expand(b, t_len)
        total_approx = (meta[:, 2:3].float() * 400.0).clamp(min=20.0)
        rel_t = (t_idx / total_approx).clamp(0.0, 1.2)

        # Coordinates in [0, 18]
        x = (c_safe // 19).float()
        y = (c_safe % 19).float()
        edge = torch.minimum(torch.minimum(x, 18.0 - x), torch.minimum(y, 18.0 - y))
        center_d = torch.sqrt((x - 9.0) ** 2 + (y - 9.0) ** 2) / 12.73

        # Distance to previous move (t-1)
        x_prev = torch.cat([x[:, :1], x[:, :-1]], dim=1)
        y_prev = torch.cat([y[:, :1], y[:, :-1]], dim=1)
        ob_prev = torch.cat([torch.zeros((b, 1), dtype=torch.bool, device=dev), on_board[:, :-1]], dim=1)
        valid_prev = (on_board & ob_prev).float()
        dx_p = ((x - x_prev) / 18.0) * valid_prev
        dy_p = ((y - y_prev) / 18.0) * valid_prev
        l1_p = (torch.abs(x - x_prev) + torch.abs(y - y_prev)) / 36.0 * valid_prev

        # Distance to 2 moves ago (proxy for own previous move in alternating play)
        x_p2 = torch.cat([x[:, :2], x[:, :-2]], dim=1)
        y_p2 = torch.cat([y[:, :2], y[:, :-2]], dim=1)
        ob_p2 = torch.cat([torch.zeros((b, 2), dtype=torch.bool, device=dev), on_board[:, :-2]], dim=1)
        valid_p2 = (on_board & ob_p2).float()
        dx_s = ((x - x_p2) / 18.0) * valid_p2
        dy_s = ((y - y_p2) / 18.0) * valid_p2
        l1_s = (torch.abs(x - x_p2) + torch.abs(y - y_p2)) / 36.0 * valid_p2

        geo = torch.stack(
            [
                (x / 18.0) * on_board.float(),
                (y / 18.0) * on_board.float(),
                (edge / 9.0) * on_board.float(),
                center_d * on_board.float(),
                dx_p, dy_p, l1_p,
                dx_s, dy_s, l1_s,
                t_idx / float(MAX_PLY),
                rel_t,
            ],
            dim=-1,
        )  # [B, T, 12]

        # Build 15 dynamic board planes via fast scatter_add_ over 361 grid -> + 3 coord_planes = 18 channels
        planes = torch.zeros((b, 15, 361), device=dev, dtype=torch.float32)
        m_early = t_idx < 50
        m_mid = (t_idx >= 50) & (t_idx < 140)
        m_late = t_idx >= 140
        m_first40 = t_idx < 40
        order_w = torch.clamp(1.0 - t_idx / 40.0, min=0.0)
        local_hit = (l1_p <= (4.5 / 36.0)) & (valid_prev > 0.5)
        tenuki_hit = (l1_p >= (8.5 / 36.0)) & (valid_prev > 0.5)

        src = torch.stack(
            [
                (is_self & m_early).float(),
                (is_opp & m_early).float(),
                (is_self & m_mid).float(),
                (is_opp & m_mid).float(),
                (is_self & m_late).float(),
                (is_opp & m_late).float(),
                (is_self & m_first40).float() * order_w,
                (is_opp & m_first40).float() * order_w,
                (is_self & local_hit).float(),
                (is_self & tenuki_hit).float(),
                is_self.float(),
                is_opp.float(),
                is_self.float() * rel_t,
                is_opp.float() * rel_t,
                is_self.float() - is_opp.float(),
            ],
            dim=1,
        )  # [B, 15, T]
        idx_exp = c_safe.unsqueeze(1).expand(b, 15, t_len)
        planes.scatter_add_(2, idx_exp, src)
        # Re-scale multi-visit hotspot channels 10,11 & clamp binary counts
        planes[:, 10:12] = torch.clamp(planes[:, 10:12] - 1.0, min=0.0, max=2.0)
        planes[:, 0:6] = torch.clamp(planes[:, 0:6], max=1.0)
        planes[:, 12:14] = planes[:, 12:14].clamp(0.0, 1.2)
        planes[:, 14] = planes[:, 14].clamp(-1.0, 1.0)
        board = torch.cat([planes.view(b, 15, 19, 19), self.coord_planes.expand(b, 3, 19, 19)], dim=1)
        return board, c_aug, geo, is_self, is_opp, t_idx

    def forward(self, coords: torch.Tensor, side: torch.Tensor, s72: torch.Tensor, meta: torch.Tensor, sym_ids: torch.Tensor | None = None):
        board, c_aug, geo, is_self, is_opp, t_idx = self._build_spatial_and_seq_inputs(coords, side, meta, sym_ids)

        # Branch A: 19x19 SE-ResNet
        h_sp = self.sp_b2(self.sp_b1(self.sp_stem(board)))
        h_sp = self.sp_b4(self.sp_b3(self.sp_proj1(h_sp)))
        sp_avg = h_sp.mean(dim=(2, 3))
        sp_max = h_sp.amax(dim=(2, 3))
        # Edge vs center ring average (outer 4 lines vs center)
        edge_mask = (self.coord_planes[:, 2:3] < 0.85).to(h_sp.dtype)  # outer 4 lines (edge <= 3)
        sp_edge = (h_sp * edge_mask).sum(dim=(2, 3)) / edge_mask.sum().clamp(min=1.0)
        f_sp = self.sp_head(torch.cat([sp_avg, sp_max, sp_edge], dim=-1))

        # Branch B: Sequence Transformer
        b, t_len = c_aug.shape
        ply_ids = torch.arange(t_len, device=coords.device).unsqueeze(0).expand(b, t_len)
        x_seq = torch.cat(
            [
                self.pt_emb(c_aug),
                self.side_emb(side.long()),
                self.ply_emb(ply_ids),
                self.geo_proj(geo.float()),
            ],
            dim=-1,
        )
        x_seq = self.seq_in(x_seq)
        # Depthwise conv local shape context (mask padding afterwards)
        valid_mask = side > 0
        x_c = self.pw_conv(self.dw_conv(x_seq.transpose(1, 2))).transpose(1, 2)
        x_seq = x_seq + x_c * valid_mask.unsqueeze(-1).to(x_seq.dtype)
        # Note: pass src_key_padding_mask=~valid_mask safely (keep at least pos 0 unmasked if empty to avoid NaN)
        safe_valid = valid_mask.clone()
        safe_valid[:, 0] = True
        x_tr = self.transformer(x_seq, src_key_padding_mask=~safe_valid)

        p_open = self.pool_self_open(x_tr, is_self & (t_idx < 50))
        p_mid = self.pool_self_mid(x_tr, is_self & (t_idx >= 50) & (t_idx < 140))
        p_sall = self.pool_self_all(x_tr, is_self)
        p_oall = self.pool_opp_all(x_tr, is_opp)
        f_seq = self.seq_head(torch.cat([p_open, p_mid, p_sall, p_oall], dim=-1))

        # Branch C: Style72 + Meta
        s72_clean = torch.nan_to_num(s72.float(), nan=0.0, posinf=3.0, neginf=-3.0)
        s72_norm = ((s72_clean - self.s72_mean) / self.s72_std).clamp(-8.0, 8.0)
        f_st = self.style_mlp(torch.cat([s72_norm.float(), meta.float()], dim=-1))

        z_raw = self.fuse_proj(torch.cat([f_sp.float(), f_seq.float(), f_st.float()], dim=-1))
        z_base = F.normalize(z_raw.float(), dim=-1)
        z_delta = self.color_delta(torch.cat([z_base.float(), meta.float()], dim=-1)).float()
        z_col = F.normalize(z_base + self.col_alpha.float() * z_delta, dim=-1)
        return z_base, z_col


class SubCenterArcFace(nn.Module):
    def __init__(self, n_classes: int, emb_dim: int = 256, k: int = 3, s: float = 24.0, m: float = 0.22):
        super().__init__()
        self.n_classes = n_classes
        self.k = k
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.empty(n_classes * k, emb_dim))
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight.float(), dim=-1)
        cos_all = F.linear(emb.float(), w).view(-1, self.n_classes, self.k)
        cos_y = cos_all.amax(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        # Additive angular margin for target class
        theta = torch.acos(cos_y.gather(1, labels.unsqueeze(1)))
        cos_m = torch.cos(theta + self.m)
        one_hot = F.one_hot(labels, num_classes=self.n_classes).float()
        logits = cos_y * (1.0 - one_hot) + one_hot * cos_m
        return F.cross_entropy(logits * self.s, labels)


def g2g_neural_matrix(z_q: np.ndarray, z_c: np.ndarray, q_slices: np.ndarray, c_slices: np.ndarray, tau_g: float = 0.12) -> np.ndarray:
    """Compute Exact Test2-style per-query LogSumExp Set-Matching Similarity Matrix [nq, nc]."""
    G = z_q.astype(np.float64) @ z_c.T.astype(np.float64)  # [nq_g, nc_g]
    inv_t = 1.0 / max(tau_g, 1e-4)
    nc = len(c_slices)
    nq = len(q_slices)
    qg_to_c = np.empty((G.shape[0], nc), dtype=np.float64)
    for ci, (cs, ce) in enumerate(c_slices):
        block = G[:, cs:ce] * inv_t
        mmax = block.max(axis=1, keepdims=True)
        qg_to_c[:, ci] = (mmax[:, 0] + np.log(np.exp(block - mmax).sum(axis=1)) - math.log(max(ce - cs, 1))) * tau_g
    out = np.empty((nq, nc), dtype=np.float64)
    for qi, (qs, qe) in enumerate(q_slices):
        out[qi] = qg_to_c[qs:qe].mean(axis=0)  # normalized by q size so row scales align before row_z
    return out


def score_neural_pool(z_q: np.ndarray, z_c: np.ndarray, zq_col: np.ndarray, zc_col: np.ndarray, compact_z: dict, tau_g: float = 0.12) -> dict[str, np.ndarray]:
    q_sl = compact_z["q_slices"]
    c_sl = compact_z["c_slices"]
    qc = compact_z["q_colors"]
    cc = compact_z["c_colors"]

    def centroid_from(zq_a, zc_a):
        qe = np.vstack([zq_a[s:e].mean(axis=0) for s, e in q_sl])
        ce = np.vstack([zc_a[s:e].mean(axis=0) for s, e in c_sl])
        qe /= np.maximum(np.linalg.norm(qe, axis=1, keepdims=True), 1e-12)
        ce /= np.maximum(np.linalg.norm(ce, axis=1, keepdims=True), 1e-12)
        return qe @ ce.T

    S_cent = centroid_from(z_q, z_c)
    S_col_cent = centroid_from(zq_col, zc_col)
    S_g2g = g2g_neural_matrix(z_q, z_c, q_sl, c_sl, tau_g=tau_g)
    S_g2g_col = g2g_neural_matrix(zq_col, zc_col, q_sl, c_sl, tau_g=tau_g)

    # Same-color matching inside query B / W subsets
    same_mask_b_c = [np.flatnonzero(cc[cs:ce] == 0) + cs for cs, ce in c_sl]
    same_mask_w_c = [np.flatnonzero(cc[cs:ce] == 1) + cs for cs, ce in c_sl]
    G_col = zq_col.astype(np.float64) @ zc_col.T.astype(np.float64)
    S_samec = np.zeros_like(S_cent)
    for qi, (qs, qe) in enumerate(q_sl):
        q_idx = np.arange(qs, qe)
        qb = q_idx[qc[q_idx] == 0]
        qw = q_idx[qc[q_idx] == 1]
        acc = np.zeros(len(c_sl), dtype=np.float64)
        cnt = 0.0
        if len(qb) > 0:
            v_q = zq_col[qb].mean(axis=0)
            v_q /= max(np.linalg.norm(v_q), 1e-12)
            row = np.zeros(len(c_sl), dtype=np.float64)
            valid = np.zeros(len(c_sl), dtype=bool)
            for ci, cix in enumerate(same_mask_b_c):
                if len(cix) > 0:
                    v_c = zc_col[cix].mean(axis=0)
                    v_c /= max(np.linalg.norm(v_c), 1e-12)
                    row[ci] = float(v_q @ v_c)
                    valid[ci] = True
            if not valid.all():
                row[~valid] = row[valid].mean() if valid.any() else 0.0
            acc += len(qb) * row
            cnt += len(qb)
        if len(qw) > 0:
            v_q = zq_col[qw].mean(axis=0)
            v_q /= max(np.linalg.norm(v_q), 1e-12)
            row = np.zeros(len(c_sl), dtype=np.float64)
            valid = np.zeros(len(c_sl), dtype=bool)
            for ci, cix in enumerate(same_mask_w_c):
                if len(cix) > 0:
                    v_c = zc_col[cix].mean(axis=0)
                    v_c /= max(np.linalg.norm(v_c), 1e-12)
                    row[ci] = float(v_q @ v_c)
                    valid[ci] = True
            if not valid.all():
                row[~valid] = row[valid].mean() if valid.any() else 0.0
            acc += len(qw) * row
            cnt += len(qw)
        S_samec[qi] = acc / max(cnt, 1.0)

    return {
        "nn_cent": sym.row_z(S_cent),
        "nn_col_cent": sym.row_z(S_col_cent),
        "nn_g2g": sym.row_z(S_g2g),
        "nn_g2g_col": sym.row_z(S_g2g_col),
        "nn_samec": sym.row_z(S_samec),
    }


@torch.no_grad()
def extract_embeddings(model: GoPlayerNet, compact_z: dict, device: torch.device, n_tta: int = 8, batch_size: int = 384) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()

    def run_half(coords_np, side_np, s72_np, meta_np):
        n = len(coords_np)
        emb_b = np.zeros((n, 256), dtype=np.float32)
        emb_c = np.zeros((n, 256), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            c_t = torch.from_numpy(coords_np[s:e].astype(np.int64)).to(device)
            sd_t = torch.from_numpy(side_np[s:e]).to(device)
            st_t = torch.from_numpy(s72_np[s:e]).to(device)
            mt_t = torch.from_numpy(meta_np[s:e]).to(device)
            acc_b = torch.zeros((e - s, 256), device=device, dtype=torch.float32)
            acc_c = torch.zeros((e - s, 256), device=device, dtype=torch.float32)
            for t in range(n_tta):
                sym_ids = torch.full((e - s,), t, device=device, dtype=torch.long)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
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


def episodic_contrastive_loss(
    zb: torch.Tensor,
    zc: torch.Tensor,
    n_players_batch: int,
    games_per_player: int,
    rng: np.random.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Differentiable Test2-Matched Episode Loss (1/2/3/5 query games vs 7..11 gallery games + LogSumExp)."""
    # Reshape [P, G, D]
    zb_g = zb.view(n_players_batch, games_per_player, -1)
    zc_g = zc.view(n_players_batch, games_per_player, -1)

    q_sz_choices = (1, 2, 3, 5)
    q_sz = int(q_sz_choices[int(rng.integers(0, len(q_sz_choices)))])
    # Split every player in batch cleanly: first q_sz games -> Query, remaining -> Gallery (5..11 games)
    q_b = zb_g[:, :q_sz, :]   # [P, q_sz, D]
    c_b = zb_g[:, q_sz:, :]   # [P, G-q_sz, D]
    q_c = zc_g[:, :q_sz, :]
    c_c = zc_g[:, q_sz:, :]

    labels = torch.arange(n_players_batch, device=device, dtype=torch.long)

    # 1. Centroid similarity [P, P]
    qm = F.normalize(q_b.mean(dim=1), dim=-1)
    cm = F.normalize(c_b.mean(dim=1), dim=-1)
    loss_cent = F.cross_entropy((qm @ cm.T) * 18.0, labels)

    # 2. Color-aware centroid similarity [P, P]
    qmc = F.normalize(q_c.mean(dim=1), dim=-1)
    cmc = F.normalize(c_c.mean(dim=1), dim=-1)
    loss_col = F.cross_entropy((qmc @ cmc.T) * 18.0, labels)

    # 3. Exact G2G Smooth-Max LogSumExp Set Similarity [P, q_sz, P, C_sz] -> [P, P]
    c_sz = games_per_player - q_sz
    sim_qg = torch.einsum("pqd,kcd->pqkc", q_b, c_b)  # [P, q_sz, P, c_sz]
    tau_g = 0.14
    lse_c = tau_g * (torch.logsumexp(sim_qg / tau_g, dim=-1) - math.log(float(c_sz)))  # [P, q_sz, P]
    set_logits = lse_c.mean(dim=1) * 18.0
    loss_set = F.cross_entropy(set_logits, labels)

    return 0.45 * loss_cent + 0.25 * loss_col + 0.30 * loss_set


def train_and_eval(epochs: int = 16, steps_per_epoch: int = 700, batch_p: int = 48, batch_g: int = 10, seed: int = 20261112):
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[L1-NN] Loading train_compact & eval compacts (device={device})...", flush=True)
    tr = dict(np.load(NN_CACHE / "train_compact.npz", allow_pickle=False))
    coords_tr = tr["coords"]
    side_tr = tr["side"]
    s72_tr = tr["s72"]
    meta_tr = tr["meta"]
    pids_tr = tr["pid_idx"]
    n_classes = int(tr["n_players"])
    s72_mean = tr["s72_mean"]
    s72_std = tr["s72_std"]
    del tr
    gc.collect()

    p_to_games = defaultdict(list)
    for gi, pi in enumerate(pids_tr.tolist()):
        p_to_games[pi].append(gi)
    valid_ps = np.asarray([p for p, gl in sorted(p_to_games.items()) if len(gl) >= batch_g], dtype=np.int32)
    p_arrays = {p: np.asarray(p_to_games[p], dtype=np.int32) for p in valid_ps}
    print(f"[L1-NN] Loaded {len(coords_tr):,} games across {n_classes:,} players ({len(valid_ps):,} with >= {batch_g} games).", flush=True)

    zt_nn = dict(np.load(NN_CACHE / "sim2_tuning_compact.npz", allow_pickle=False))
    truth_t = zt_nn["truth_indices"]
    sz_t = zt_nn["query_sizes"]

    model = GoPlayerNet(s72_mean, s72_std, emb_dim=256).to(device)
    arc_base = SubCenterArcFace(n_classes=n_classes, emb_dim=256, k=3, s=24.0, m=0.22).to(device)
    arc_col = SubCenterArcFace(n_classes=n_classes, emb_dim=256, k=3, s=22.0, m=0.18).to(device)

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(arc_base.parameters()) + list(arc_col.parameters()),
        lr=8e-4,
        weight_decay=2e-4,
    )
    tot_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    rng = np.random.default_rng(seed)
    ckpt_best = NN_CACHE / "best_go_player_net.pt"
    best_tune_nn = -1.0
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        arc_base.train()
        arc_col.train()
        ep_t0 = time.perf_counter()
        ep_loss = ep_arc = ep_epi = 0.0

        for step in range(steps_per_epoch):
            ps = rng.choice(valid_ps, size=batch_p, replace=False)
            g_ix = []
            y_lbl = []
            for p in ps:
                arr = p_arrays[int(p)]
                chosen = rng.choice(arr, size=batch_g, replace=(len(arr) < batch_g))
                g_ix.append(chosen)
                y_lbl.extend([int(p)] * batch_g)
            g_ix = np.concatenate(g_ix)

            c_t = torch.from_numpy(coords_tr[g_ix].astype(np.int64)).to(device, non_blocking=True)
            sd_t = torch.from_numpy(side_tr[g_ix]).to(device, non_blocking=True)
            st_t = torch.from_numpy(s72_tr[g_ix]).to(device, non_blocking=True)
            mt_t = torch.from_numpy(meta_tr[g_ix]).to(device, non_blocking=True)
            y_t = torch.tensor(y_lbl, device=device, dtype=torch.long)
            sym_ids = torch.from_numpy(rng.integers(0, 8, size=len(g_ix), dtype=np.int64)).to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                zb, zc = model(c_t, sd_t, st_t, mt_t, sym_ids=sym_ids)
                l_arc = 0.70 * arc_base(zb, y_t) + 0.30 * arc_col(zc, y_t)
                l_epi = episodic_contrastive_loss(zb, zc, batch_p, batch_g, rng, device)
                loss = l_arc + 0.65 * l_epi

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            ep_loss += float(loss.item())
            ep_arc += float(l_arc.item())
            ep_epi += float(l_epi.item())

        ep_s = time.perf_counter() - ep_t0
        msg = f"  [Ep {ep:02d}/{epochs}] loss={ep_loss/steps_per_epoch:.4f} (arc={ep_arc/steps_per_epoch:.4f}, epi={ep_epi/steps_per_epoch:.4f}) in {ep_s:.1f}s"

        if ep % 2 == 0 or ep == epochs:
            q_zb, c_zb, q_zc, c_zc = extract_embeddings(model, zt_nn, device, n_tta=4)
            nv = score_neural_pool(q_zb, c_zb, q_zc, c_zc, zt_nn)
            nn_blend = 0.35 * nv["nn_cent"] + 0.15 * nv["nn_samec"] + 0.35 * nv["nn_g2g"] + 0.15 * nv["nn_g2g_col"]
            ev = sym.eval_score_matrix(nn_blend, truth_t, sz_t)
            ev_g2g = sym.eval_score_matrix(nv["nn_g2g"], truth_t, sz_t)
            msg += f" | sim2_tune nn_solo={ev['reward']:.5f} (top1={ev['top1']:.4f}, g2g={ev_g2g['reward']:.5f})"
            history.append({"epoch": ep, "loss": ep_loss / steps_per_epoch, "tune_nn_blend": ev, "tune_nn_g2g": ev_g2g})
            if ev["reward"] > best_tune_nn:
                best_tune_nn = ev["reward"]
                torch.save({"model": model.state_dict(), "epoch": ep, "tune_reward": best_tune_nn}, ckpt_best)
                msg += " *"
        print(msg, flush=True)

    # Free training arrays before 8-way TTA extraction & symbolic fusion
    del coords_tr, side_tr, s72_tr, meta_tr, pids_tr
    gc.collect()

    best_st = torch.load(ckpt_best, map_location=device, weights_only=False)
    model.load_state_dict(best_st["model"])
    print(f"\n[L1-NN] Loaded best checkpoint epoch={best_st['epoch']} (tune nn_solo={best_st['tune_reward']:.6f}); running 8-way D4 TTA...", flush=True)

    def load_view_bundle(pool_name: str) -> tuple[dict, dict, dict]:
        zc_nn = dict(np.load(NN_CACHE / f"{pool_name}_compact.npz", allow_pickle=False))
        zc_sym = dict(np.load(SYM_CACHE / f"{pool_name}_scores.npz", allow_pickle=False))
        assert np.array_equal(zc_nn["cids"], zc_sym["cids"]) and np.array_equal(zc_nn["qids"], zc_sym["qids"]), f"Order mismatch on {pool_name}"
        q_zb, c_zb, q_zc, c_zc = extract_embeddings(model, zc_nn, device, n_tta=8)
        nv = score_neural_pool(q_zb, c_zb, q_zc, c_zc, zc_nn)
        np.savez_compressed(
            NN_CACHE / f"{pool_name}_emb8tta.npz",
            q_zb=q_zb.astype(np.float16), c_zb=c_zb.astype(np.float16),
            q_zc=q_zc.astype(np.float16), c_zc=c_zc.astype(np.float16),
        )
        sb = sym.compute_named_bundles(zc_sym)
        return nv, sb, zc_nn

    t_nv, t_sb, t_meta = load_view_bundle("sim2_tuning")
    c_nv, c_sb, c_meta = load_view_bundle("sim2_confirm")
    p_nv, p_sb, p_meta = load_view_bundle("official_pub2")
    v_nv, v_sb, v_meta = load_view_bundle("official_priv2")

    # Tune fusion weights (neural blend + symbolic blend) + norm + relaxed Sinkhorn STRICTLY on sim2_tuning!
    norm_fns = {"row_z": sym.row_z, "sym_z": sym.sym_z, "csls10": lambda m: sym.csls(m, 10), "csls20": lambda m: sym.csls(m, 20)}

    def make_nn_mix(nv: dict, w_g2g: float) -> np.ndarray:
        cent_mix = 0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]
        g2g_mix = 0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"]
        return (1.0 - w_g2g) * cent_mix + w_g2g * g2g_mix

    # Load frozen symbolic combo name + check top symbolic combos in fusion grid (all strictly on sim2_tuning)
    sym_dec = json.loads((L1_DIR / "symbolic_frozen_decision.json").read_text(encoding="utf-8"))
    sym_combos = list(dict.fromkeys([sym_dec["combo"], "mix_all_eq", "symb_unp", "mix_llr_heavy", "mix_symb_llr"]))
    sym_mats_t = {cname: sym.build_combo(t_sb, cname) for cname in sym_combos}

    print("\n=== L1 SIM2_TUNING Fusion Grid (Symbolic + 8-TTA GoPlayerNet) ===", flush=True)
    best_fused = None
    best_nn_only_cfg = None
    for w_nn in (0.0, 0.15, 0.25, 0.35, 0.45, 0.60, 1.0):
        c_list = [sym_dec["combo"]] if w_nn == 1.0 else sym_combos
        for w_g2g in (0.3, 0.5, 0.7):
            nn_t = make_nn_mix(t_nv, w_g2g)
            for sc_name in c_list:
                sym_t = sym_mats_t[sc_name]
                raw_t = (1.0 - w_nn) * sym_t + w_nn * nn_t
                for nname, nfn in norm_fns.items():
                    nm = nfn(raw_t)
                    for gamma in (0.0, 0.15, 0.30, 0.50, 0.75, 1.0):
                        pm = sym.unbalanced_sinkhorn(nm, tau=0.30, gamma=gamma) if gamma > 0 else nm
                        ev = sym.eval_score_matrix(pm, t_meta["truth_indices"], t_meta["query_sizes"])
                        cand_cfg = {"w_nn": w_nn, "w_g2g": w_g2g, "sym_combo": sc_name, "norm": nname, "gamma": gamma, "tune_metrics": ev}
                        if w_nn == 1.0 and (best_nn_only_cfg is None or ev["reward"] > best_nn_only_cfg["tune_metrics"]["reward"]):
                            best_nn_only_cfg = cand_cfg
                        if best_fused is None or ev["reward"] > best_fused["tune_metrics"]["reward"]:
                            best_fused = cand_cfg

    print(f"  [Frozen NN-Only ] cfg={best_nn_only_cfg}", flush=True)
    print(f"  [Frozen Fusion  ] cfg={best_fused}", flush=True)

    def apply_cfg(nv: dict, sb: dict, cfg: dict) -> np.ndarray:
        m = (1.0 - cfg["w_nn"]) * sym.build_combo(sb, cfg["sym_combo"]) + cfg["w_nn"] * make_nn_mix(nv, cfg["w_g2g"])
        m = norm_fns[cfg["norm"]](m)
        if cfg["gamma"] > 0:
            m = sym.unbalanced_sinkhorn(m, tau=0.30, gamma=cfg["gamma"])
        return m

    nn_c_ev = sym.eval_score_matrix(apply_cfg(c_nv, c_sb, best_nn_only_cfg), c_meta["truth_indices"], c_meta["query_sizes"])
    fused_c_ev = sym.eval_score_matrix(apply_cfg(c_nv, c_sb, best_fused), c_meta["truth_indices"], c_meta["query_sizes"])
    sym_res = json.loads((L1_DIR / "symbolic_results.json").read_text(encoding="utf-8"))
    sym_c_ev = sym_res["sim2_confirm_sym_best"]
    safe_c_ev = sym_res["sim2_confirm_safe_fixed"]

    print("\n=== L1 SIM2_CONFIRM FINAL COMPARISON (ONE-SHOT FROZEN) ===", flush=True)
    print(f"  SAFE_R8_FIXED : {safe_c_ev}", flush=True)
    print(f"  SYM_BEST      : {sym_c_ev}", flush=True)
    print(f"  NN_8TTA_SOLO  : {nn_c_ev}", flush=True)
    print(f"  FUSED_FINAL   : {fused_c_ev}", flush=True)

    # Promote winning frozen pipeline (FUSED_FINAL vs SYM_BEST chosen on sim2_tuning, confirm recorded honestly)
    use_cfg = best_fused
    p_mat = apply_cfg(p_nv, p_sb, use_cfg)
    v_mat = apply_cfg(v_nv, v_sb, use_cfg)

    out_best = UPLOAD / "submission_player_v2_BEST.csv"
    v_best = sym.write_valid_1600(
        p_mat, v_mat,
        p_meta["cids"].tolist(), p_meta["qids"].tolist(),
        v_meta["cids"].tolist(), v_meta["qids"].tolist(),
        out_best,
        {"method": f"Symbolic+LLR+G2G+GoPlayerNet8TTA ({use_cfg})", "sim2_confirm_reward": fused_c_ev["reward"]},
    )

    # Also stage candidate package in submissions/candidate_20261112_t1_v2_best/
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    best_cand_csv = SUB_DIR / "submission_task1.csv"
    best_cand_csv.write_bytes(out_best.read_bytes())
    sub_manifest = {
        "name": "candidate_20261112_t1_v2_best",
        "rows": 1600,
        "prefix_counts": {"pub_": 400, "priv_": 400, "pub2_": 400, "priv2_": 400},
        "sha256": v_best["sha256"],
        "source_old_800": str(sym.G2_OLD_SUB),
        "new_800_config": use_cfg,
        "sim2_tuning_reward": use_cfg["tune_metrics"]["reward"],
        "sim2_confirm_safe_fixed": safe_c_ev,
        "sim2_confirm_sym_best": sym_c_ev,
        "sim2_confirm_nn_solo": nn_c_ev,
        "sim2_confirm_fused_final": fused_c_ev,
        "validation": v_best,
    }
    (SUB_DIR / "manifest.json").write_text(json.dumps(sub_manifest, indent=2) + "\n", encoding="utf-8")

    summary = {
        "device": str(device),
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "best_epoch": int(best_st["epoch"]),
        "history": history,
        "frozen_nn_only": best_nn_only_cfg,
        "frozen_fused": best_fused,
        "sim2_confirm_safe_fixed": safe_c_ev,
        "sim2_confirm_sym_best": sym_c_ev,
        "sim2_confirm_nn_only": nn_c_ev,
        "sim2_confirm_fused": fused_c_ev,
        "final_best_sha256": v_best["sha256"],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (L1_DIR / "l1_gpu_metric_results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[L1-NN] Complete in {time.perf_counter()-t0:.1f}s -> {L1_DIR / 'l1_gpu_metric_results.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--overwrite-prep", action="store_true")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--steps-per-epoch", type=int, default=700)
    ap.add_argument("--batch-p", type=int, default=48)
    ap.add_argument("--batch-g", type=int, default=10)
    args = ap.parse_args()

    prepare_nn_cache(overwrite=args.overwrite_prep)
    if args.prep_only:
        return
    train_and_eval(epochs=args.epochs, steps_per_epoch=args.steps_per_epoch, batch_p=args.batch_p, batch_g=args.batch_g)


if __name__ == "__main__":
    main()
