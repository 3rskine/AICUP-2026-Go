"""T-final-refit T1: query/gallery episodes aligned to FINAL_CONFIG.md C0-T1 (PM 11-23).

What FINAL_CONFIG says (and only that is implemented as a rule):
  - 抽樣比例已取消：no K-ratio sampling (FC C0-T1, 11-23).
  - Episode = 一位棋手 + K 盤（FC 第 62 行）。One episode per eligible (player, K) is an
    implementation choice, not FC text.
  - K=1 損失權重 = 10，不受 ×5 上限約束（user 11-23：「K = 1 就是10 不用管上線了」，定案）。
  - 其他 K 權重 1.0（FC 未規定；×5 上限對其無作用）。
  - 整個訓練週期丟棄損失最高的 1% 關卡 (user 11-23，取代「每批丟 1%」): epoch_keep_masks().
  - 棋手選法：盤數門檻only (no score-based selection).

Not in FC (kept as explicit, flagged constants, NOT decisions):
  - gallery size g_min=5, g_max=10 (test reference size is 10 games).
  - test K set {1,2,3,5,10,15,20} (from user 11-23 message).

Query and gallery come from the SAME player and are disjoint, so K=1 has positives
(gallery = the player's other games). The old in-batch split (T-006) could not do that.
"""
from __future__ import annotations

import math

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None
    F = None

TEST_KS = (1, 2, 3, 5)               # C1（11-23）：對齊官方新題 pub2／priv2，K=1/2/3/5 各 100 題；原為 (1,2,3,5,10,15,20)
G_MAX = 10                            # 官方每位候選人 10 盤參考（pub2／priv2 實測 600 人皆 10 盤）
G_MIN = 5                             # not in FC: minimum usable gallery
# C2（使用者 11-23）：K=1 -> 10, K=2 -> 7, K=3 -> 5, K=5 -> 3。無實驗依據，以驗證集分 K 檢查。
K_WEIGHT = {1: 10.0, 2: 7.0, 3: 5.0, 5: 3.0}
DROP_FRAC = 0.0                       # ADR-022：取消 1% 丟棄（原為 0.01，FC: 每批丟棄損失最高的 1%）


def episode_weight(k: int) -> float:
    """Loss weight for an episode with K query games (table K_WEIGHT)."""
    return K_WEIGHT[k]


def enumerate_episodes(player_games: dict, rng: np.random.Generator,
                       ks=TEST_KS, g_max: int = G_MAX, g_min: int = G_MIN) -> list:
    """One episode per (player, K) where the player has >= K + g_min games.

    query = K random games; gallery = min(g_max, M - K) other random games (disjoint).
    """
    out = []
    for p, ids in player_games.items():
        ids = np.asarray(ids)
        m = len(ids)
        for k in ks:
            g = min(g_max, m - k)
            if g < g_min:
                continue
            perm = rng.permutation(m)
            out.append({"K": k, "pid": p, "query": ids[perm[:k]], "gallery": ids[perm[k:k + g]],
                        "weight": episode_weight(k)})
    return out


def pack_batches(episodes: list, batch_p: int, rng: np.random.Generator):
    """Group by (K, gallery size) so each batch has one shape.

    enumerate_episodes gives at most one episode per (player, K), so a group never holds the
    same player twice and every batch has distinct players. Remainders that do not fill a
    batch are dropped and counted.
    Returns (batches, dropped); batches is a list of ((K, g), [episode, ...]).
    """
    groups: dict = {}
    for e in episodes:
        groups.setdefault((e["K"], len(e["gallery"])), []).append(e)
    batches, dropped = [], 0
    for key, items in groups.items():
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        n_full = len(items) // batch_p
        dropped += len(items) - n_full * batch_p
        for b in range(n_full):
            batches.append((key, items[b * batch_p:(b + 1) * batch_p]))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order], dropped


def top_drop_mask(losses, frac: float = DROP_FRAC):
    """Boolean mask that drops the top `frac` fraction of per-episode losses (suspected noise)."""
    arr = np.asarray(losses, dtype=np.float64)
    n = len(arr)
    k = int(math.floor(n * frac))
    keep = np.ones(n, dtype=bool)
    if k > 0:
        keep[np.argsort(-arr)[:k]] = False
    return keep


def episodic_rows_qg(zq_b, zg_b, zq_c, zg_c):
    """Per-episode losses, shape [P]. zq_* [P, q, D], zg_* [P, g, D]. Positives: query p vs gallery p.

    Same terms and weights as T-006 episodic_contrastive_loss (0.45 / 0.25 / 0.30); the gallery is
    passed in explicitly. Row p belongs to episode p, so per-episode drops can use these values.
    """
    if torch is None:
        raise RuntimeError("torch is required for episodic_rows_qg")
    P = zq_b.shape[0]
    g = zg_b.shape[1]
    labels = torch.arange(P, device=zq_b.device, dtype=torch.long)
    qm = F.normalize(zq_b.mean(dim=1), dim=-1)
    cm = F.normalize(zg_b.mean(dim=1), dim=-1)
    l_cent = F.cross_entropy((qm @ cm.T) * 18.0, labels, reduction="none")
    qmc = F.normalize(zq_c.mean(dim=1), dim=-1)
    cmc = F.normalize(zg_c.mean(dim=1), dim=-1)
    l_col = F.cross_entropy((qmc @ cmc.T) * 18.0, labels, reduction="none")
    tau = 0.14
    sim = torch.einsum("pqd,kcd->pqkc", zq_b, zg_b)
    lse = tau * (torch.logsumexp(sim / tau, dim=-1) - math.log(float(g)))
    l_set = F.cross_entropy(lse.mean(dim=1) * 18.0, labels, reduction="none")
    return 0.45 * l_cent + 0.25 * l_col + 0.30 * l_set


def episodic_loss_qg(zq_b, zg_b, zq_c, zg_c):
    """Batch mean of episodic_rows_qg."""
    return episodic_rows_qg(zq_b, zg_b, zq_c, zg_c).mean()


def epoch_keep_masks(per_batch_losses, frac: float = DROP_FRAC):
    """Epoch-level drop (user 11-23: 整個訓練週期算一次).

    per_batch_losses: list of 1-D arrays, one per batch, one value per episode.
    Ranks ALL episodes of the epoch together and drops the top floor(N * frac).
    Returns a list of boolean arrays (True = keep) with the same shapes as the input.
    """
    sizes = [len(a) for a in per_batch_losses]
    if not sizes or sum(sizes) == 0:
        return [np.ones(n, dtype=bool) for n in sizes]
    flat = np.concatenate([np.asarray(a, dtype=np.float64).reshape(-1) for a in per_batch_losses])
    keep_flat = top_drop_mask(flat, frac)
    out, pos = [], 0
    for n in sizes:
        out.append(keep_flat[pos:pos + n])
        pos += n
    return out


def weighted_mean_keep(rows, keep_np, weight: float):
    """weight * mean of the rows where keep_np is True. Returns (loss, n_dropped).

    keep_np comes from epoch_keep_masks(); the drop decision is not made here.
    """
    keep_np = np.asarray(keep_np, dtype=bool)
    keep = torch.from_numpy(keep_np).to(rows.device, dtype=rows.dtype)
    n_keep = int(keep_np.sum())
    loss = weight * (rows * keep).sum() / max(n_keep, 1)
    return loss, int(len(keep_np) - n_keep)


def hard_multiplier(items, hard_set, hard_weight: float) -> np.ndarray:
    """Per-episode loss multiplier (float32, len(items)).

    hard_set: set of (str(pid), int(K)) from make_hard_list.py. Episodes in the set get hard_weight,
    the rest get 1.0. hard_weight == 1.0 gives all ones, so the loss is unchanged (default).
    """
    return np.array([hard_weight if (str(e["pid"]), int(e["K"])) in hard_set else 1.0
                     for e in items], dtype=np.float32)


# ---------------------------------------------------------------------------
# C5（11-23）：同段位分批。依段位排序後切批，同一批的棋手段位相近（困難負例）。
# 段位只用來分組，不刪資料。沒有段位的棋手（rank_of 缺）歸在 -1 組。
# ---------------------------------------------------------------------------
def pack_batches_by_rank(episodes: list, batch_p: int, rng: np.random.Generator, rank_of: dict):
    """Like pack_batches, but within each (K, g) group the episodes are ordered by player rank
    (random order inside a rank) before cutting into batches, so each batch holds similar ranks.
    Each (player, K) appears once, so a batch never repeats a player. Remainders are dropped and counted."""
    groups: dict = {}
    for e in episodes:
        groups.setdefault((e["K"], len(e["gallery"])), []).append(e)
    batches, dropped = [], 0
    for key, items in groups.items():
        tie = rng.random(len(items))
        order = sorted(range(len(items)), key=lambda i: (rank_of.get(int(items[i]["pid"]), -1), tie[i]))
        items = [items[i] for i in order]
        n_full = len(items) // batch_p
        dropped += len(items) - n_full * batch_p
        for b in range(n_full):
            batches.append((key, items[b * batch_p:(b + 1) * batch_p]))
    order = rng.permutation(len(batches))
    return [batches[i] for i in order], dropped


# ---------------------------------------------------------------------------
# C4（11-23）：跨批次記憶庫（XBM 的做法，Wang et al. 2020，未核對原文）。
# 保留最近幾批的候選 centroid（detach，不回傳梯度）當額外負例，讓每題的負例數接近測試的 600 位候選。
# 只加到 centroid 兩項（l_cent、l_col）；l_set 不變。與查詢同一位棋手的記憶項會被遮掉（不當負例）。
# ---------------------------------------------------------------------------
class CentroidMemory:
    """FIFO queue of gallery centroids (base and colour spaces) with their player ids."""

    def __init__(self, size: int):
        self.size = int(size)
        self.cm = None    # [M, D] base-space centroids (normalized, detached)
        self.cmc = None   # [M, D] colour-space centroids
        self.pid = None   # [M] long

    def __len__(self):
        return 0 if self.pid is None else int(self.pid.shape[0])

    def get(self):
        return self.cm, self.cmc, self.pid

    def enqueue(self, cm, cmc, pid):
        cm, cmc, pid = cm.detach().float(), cmc.detach().float(), pid.detach().long()
        if self.pid is None:
            self.cm, self.cmc, self.pid = cm, cmc, pid
        else:
            self.cm = torch.cat([cm, self.cm])[: self.size]
            self.cmc = torch.cat([cmc, self.cmc])[: self.size]
            self.pid = torch.cat([pid, self.pid])[: self.size]
        if self.pid.shape[0] > self.size:
            self.cm, self.cmc, self.pid = self.cm[: self.size], self.cmc[: self.size], self.pid[: self.size]


def episodic_rows_qg_mem(zq_b, zg_b, zq_c, zg_c, pids, memory: "CentroidMemory | None"):
    """Same as episodic_rows_qg, plus memory centroids as extra negatives in l_cent and l_col.

    pids: LongTensor [P] of player ids for the batch (used to mask same-player memory entries).
    Returns (rows [P], cm [P, D], cmc [P, D]) so the caller can enqueue this batch's centroids
    AFTER the optimizer step. With memory None or empty, rows equal episodic_rows_qg exactly.
    """
    if torch is None:
        raise RuntimeError("torch is required for episodic_rows_qg_mem")
    P = zq_b.shape[0]
    g = zg_b.shape[1]
    labels = torch.arange(P, device=zq_b.device, dtype=torch.long)
    qm = F.normalize(zq_b.mean(dim=1), dim=-1)
    cm = F.normalize(zg_b.mean(dim=1), dim=-1)
    qmc = F.normalize(zq_c.mean(dim=1), dim=-1)
    cmc = F.normalize(zg_c.mean(dim=1), dim=-1)
    lg_b = qm @ cm.T
    lg_c = qmc @ cmc.T
    if memory is not None and len(memory) > 0:
        m_cm, m_cmc, m_pid = memory.get()
        same = pids.view(-1, 1).to(m_pid.device) == m_pid.view(1, -1)          # [P, M]
        mb = (qm.float() @ m_cm.T).masked_fill(same, float("-inf")).to(lg_b.dtype)
        mc = (qmc.float() @ m_cmc.T).masked_fill(same, float("-inf")).to(lg_c.dtype)
        lg_b = torch.cat([lg_b, mb], dim=1)
        lg_c = torch.cat([lg_c, mc], dim=1)
    l_cent = F.cross_entropy(lg_b * 18.0, labels, reduction="none")
    l_col = F.cross_entropy(lg_c * 18.0, labels, reduction="none")
    tau = 0.14
    sim = torch.einsum("pqd,kcd->pqkc", zq_b, zg_b)
    lse = tau * (torch.logsumexp(sim / tau, dim=-1) - math.log(float(g)))
    l_set = F.cross_entropy(lse.mean(dim=1) * 18.0, labels, reduction="none")
    return 0.45 * l_cent + 0.25 * l_col + 0.30 * l_set, cm, cmc
