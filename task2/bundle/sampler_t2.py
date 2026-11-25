"""Question-level sampler for the T2 trainer (10-class rank prediction, D..6D).

A question is K games from one player (K in {5,10,15,20}). K is drawn with
weights {5:6, 10:4, 15:2, 20:3}. Each question carries a per-question weight
equal to K_weight * rank_weight, where rank_weight depends on the player's rank:
A, 1D, 2D, 3D -> 3; 6D -> 2; all others (D, C, B, 4D, 5D) -> 1.

Pure Python + numpy, no torch.
"""

import re
import numpy as np

RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
DEFAULT_EXT_RANKS = ("B", "A", "1D", "2D", "3D", "5D", "6D")
_RANK_ALIASES = {f"D{i}": f"{i}D" for i in range(1, 7)}
K_CHOICES = (5, 10, 15, 20)
K_WEIGHTS = {5: 6, 10: 4, 15: 2, 20: 3}
RANK_WEIGHTS = {"A": 3, "1D": 3, "2D": 3, "3D": 3, "6D": 2}
DEFAULT_RANK_WEIGHT = 1


def normalize_ranks(ranks) -> tuple[str, ...]:
    """Normalize rank names (accepts 'B,A,D1,D2,D3,D5,D6' or iterables) into canonical RANKS order."""
    if isinstance(ranks, str):
        tokens = [t.strip() for t in re.split(r"[,\s]+", ranks) if t.strip()]
    else:
        tokens = [str(t).strip() for t in ranks if str(t).strip()]
    if not tokens:
        raise ValueError("allowed ranks must not be empty")
    parsed = set()
    for tok in tokens:
        up = tok.upper()
        canon = _RANK_ALIASES.get(up, up)
        if canon not in RANKS:
            raise ValueError(f"unknown rank {tok!r}; valid ranks are {RANKS} (or D1..D6)")
        parsed.add(canon)
    return tuple(r for r in RANKS if r in parsed)


def rank_weight(rank):
    return RANK_WEIGHTS.get(str(rank), DEFAULT_RANK_WEIGHT)


def build_player_index(meta_rows, keep_ids):
    """Map player_id -> list of global row ids (kept rows only, in keep_ids order)."""
    index = {}
    for rid in keep_ids:
        rid = int(rid)
        index.setdefault(meta_rows[rid]["player_id"], []).append(rid)
    return index


class T2QuestionSampler:
    def __init__(self, meta_rows, keep_ids, seed=0):
        self.meta_rows = meta_rows
        self.index = build_player_index(meta_rows, keep_ids)
        self.rng = np.random.default_rng(seed)

        # Each player's rank; all kept rows of one player must share a rank.
        self.player_rank = {}
        for pid, rows in self.index.items():
            ranks = {meta_rows[r]["rank"] for r in rows}
            if len(ranks) != 1:
                raise ValueError(f"player {pid!r} has inconsistent ranks: {sorted(map(str, ranks))}")
            self.player_rank[pid] = ranks.pop()

        # Players eligible for each K (need at least K kept rows).
        self.eligible = {
            k: [pid for pid, rows in self.index.items() if len(rows) >= k]
            for k in K_CHOICES
        }
        # Assumption: K values with no eligible player are dropped and the
        # remaining K weights are renormalized.
        self.active_ks = [k for k in K_CHOICES if self.eligible[k]]
        if not self.active_ks:
            raise ValueError("no player has enough kept rows for any K in K_CHOICES")
        w = np.array([K_WEIGHTS[k] for k in self.active_ks], dtype=float)
        self.k_probs = w / w.sum()
        self.last_ks = np.zeros(0, dtype=int)

    def sample_batch(self, batch_size):
        """Return (row_ids, question_ids, per_question_weight).

        row_ids: flat list, length sum of K over questions (K games per question,
                 distinct, all from the question's player).
        question_ids: list of length batch_size, the player_id of each question.
        per_question_weight: float array of length batch_size = K_weight * rank_weight.
        The K of each question is stored in self.last_ks.
        """
        ks = self.rng.choice(self.active_ks, size=batch_size, p=self.k_probs).astype(int)
        row_ids = []
        question_ids = []
        weights = np.empty(batch_size, dtype=float)
        for i, k in enumerate(ks):
            k = int(k)
            pool = self.eligible[k]
            pid = pool[int(self.rng.integers(len(pool)))]
            rows = self.index[pid]
            picked = self.rng.choice(len(rows), size=k, replace=False)
            row_ids.extend(int(rows[j]) for j in picked)
            question_ids.append(pid)
            weights[i] = K_WEIGHTS[k] * rank_weight(self.player_rank[pid])
        self.last_ks = ks
        return row_ids, question_ids, weights


class ExtRankFilteredQuestionSampler(T2QuestionSampler):
    """Question sampler that includes external players ONLY if their rank is in allowed_ext_ranks.

    Default allowed_ext_ranks: B, A, 1D, 2D, 3D, 5D, 6D (also accepts D1..D6 aliases).
    - When ext_only=True (default, union of 'off:' and 'ext:' players): official players
      (player_id not starting with ext_prefix) are NEVER filtered; only 'ext:' players are filtered.
    - When ext_only=False (standalone external-only meta_rows without 'ext:' prefix): all players
      are filtered by allowed_ext_ranks.
    """

    def __init__(self, meta_rows, keep_ids, allowed_ext_ranks=DEFAULT_EXT_RANKS,
                 seed=0, ext_prefix="ext:", ext_only=True):
        self.allowed_ext_ranks = normalize_ranks(allowed_ext_ranks)
        allowed_set = set(self.allowed_ext_ranks)
        self.ext_prefix = str(ext_prefix)
        self.ext_only = bool(ext_only)

        filtered_keep = []
        included_ext = set()
        excluded_ext = set()
        for rid in keep_ids:
            rid = int(rid)
            rec = meta_rows[rid]
            pid = str(rec["player_id"])
            rank = _RANK_ALIASES.get(str(rec["rank"]).upper(), str(rec["rank"]).upper())
            is_ext = (not self.ext_only) or pid.startswith(self.ext_prefix)
            if is_ext:
                if rank in allowed_set:
                    filtered_keep.append(rid)
                    included_ext.add(pid)
                else:
                    excluded_ext.add(pid)
            else:
                filtered_keep.append(rid)

        self.included_ext_players = included_ext
        self.excluded_ext_players = excluded_ext
        super().__init__(meta_rows, np.asarray(filtered_keep, dtype=np.int64), seed=seed)


def _synthetic_meta(rng, n_players, min_rows, max_rows):
    ranks = ["A", "1D", "2D", "3D", "4D", "5D", "6D", "D", "C", "B"]
    meta = []
    for pid in range(n_players):
        n = int(rng.integers(min_rows, max_rows + 1))
        rank = ranks[pid % len(ranks)]
        for g in range(n):
            meta.append({"player_id": pid, "game_id": f"{pid}-{g}", "rank": rank, "fold": 0})
    return meta


def _self_test():
    rng = np.random.default_rng(12345)

    # Rank weight table.
    expected_rank_w = {"A": 3, "1D": 3, "2D": 3, "3D": 3, "6D": 2,
                       "D": 1, "C": 1, "B": 1, "4D": 1, "5D": 1}
    for r, w in expected_rank_w.items():
        assert rank_weight(r) == w, (r, rank_weight(r), w)

    # Test 1: K distribution and weight product, all players can supply K=20.
    meta = _synthetic_meta(rng, n_players=300, min_rows=20, max_rows=40)
    keep = np.arange(len(meta))
    sampler = T2QuestionSampler(meta, keep, seed=7)
    n_draw = 20000
    row_ids, qids, w = sampler.sample_batch(n_draw)
    ks = sampler.last_ks
    assert len(qids) == n_draw and len(w) == n_draw
    assert len(row_ids) == int(ks.sum())

    total_w = sum(K_WEIGHTS.values())
    for k in K_CHOICES:
        emp = float(np.mean(ks == k))
        exp = K_WEIGHTS[k] / total_w
        assert abs(emp - exp) <= 0.03, f"K={k}: empirical {emp:.4f} vs expected {exp:.4f}"
    print("K distribution:", {k: round(float(np.mean(ks == k)), 4) for k in K_CHOICES},
          "expected:", {k: round(K_WEIGHTS[k] / total_w, 4) for k in K_CHOICES})

    # Verify each question: distinct rows of its player, count K, weight product.
    pos = 0
    for i in range(n_draw):
        k = int(ks[i])
        block = row_ids[pos:pos + k]
        pos += k
        assert len(block) == k and len(set(block)) == k
        pid = qids[i]
        assert all(meta[r]["player_id"] == pid for r in block)
        assert w[i] == K_WEIGHTS[k] * rank_weight(meta[block[0]]["rank"]), i
    print(f"weight product check passed on {n_draw} questions")

    # Test 2: players with fewer rows must never be sampled at a K above their size.
    meta2 = _synthetic_meta(rng, n_players=200, min_rows=3, max_rows=25)
    keep2 = np.arange(len(meta2))
    sampler2 = T2QuestionSampler(meta2, keep2, seed=99)
    row_ids2, qids2, w2 = sampler2.sample_batch(5000)
    sizes = {pid: len(rows) for pid, rows in sampler2.index.items()}
    pos = 0
    for i, pid in enumerate(qids2):
        k = int(sampler2.last_ks[i])
        assert sizes[pid] >= k, f"player {pid} has {sizes[pid]} rows but sampled at K={k}"
        pos += k
    assert pos == len(row_ids2)
    print("no under-sized player sampled check passed on 5000 questions")

    # Test 3: keep_ids subset is respected.
    keep3 = keep2[keep2 % 2 == 0]
    sampler3 = T2QuestionSampler(meta2, keep3, seed=3)
    row_ids3, _, _ = sampler3.sample_batch(500)
    keep3_set = set(int(x) for x in keep3)
    assert all(r in keep3_set for r in row_ids3)
    print("keep_ids filtering check passed")

    # Test 4: ExtRankFilteredQuestionSampler keeps all official ranks and only allowed ext ranks.
    assert normalize_ranks("B,A,D1,D2,D3,D5,D6") == DEFAULT_EXT_RANKS
    union_meta = []
    for idx, r in enumerate(RANKS):
        for g in range(25):
            union_meta.append({"player_id": f"off:p{idx}", "game_id": f"o-{idx}-{g}", "rank": r})
            union_meta.append({"player_id": f"ext:p{idx}", "game_id": f"e-{idx}-{g}", "rank": r})
    ext_sampler = ExtRankFilteredQuestionSampler(
        union_meta, np.arange(len(union_meta)),
        allowed_ext_ranks="B,A,D1,D2,D3,D5,D6", seed=11,
    )
    _, qids4, _ = ext_sampler.sample_batch(2000)
    sampled_off_ranks = {ext_sampler.player_rank[p] for p in qids4 if p.startswith("off:")}
    sampled_ext_ranks = {ext_sampler.player_rank[p] for p in qids4 if p.startswith("ext:")}
    assert sampled_off_ranks == set(RANKS), f"official ranks missing: {set(RANKS) - sampled_off_ranks}"
    assert sampled_ext_ranks <= set(DEFAULT_EXT_RANKS), f"disallowed ext rank sampled: {sampled_ext_ranks}"
    assert sampled_ext_ranks == set(DEFAULT_EXT_RANKS), f"expected all allowed ext ranks, got {sampled_ext_ranks}"
    assert len(ext_sampler.excluded_ext_players) == 3  # D, C, 4D
    assert len(ext_sampler.included_ext_players) == 7  # B, A, 1D, 2D, 3D, 5D, 6D
    print("ExtRankFilteredQuestionSampler check passed")

    print("SELF-TEST PASSED")


if __name__ == "__main__":
    _self_test()
