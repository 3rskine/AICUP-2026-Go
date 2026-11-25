"""Forward-only checks for episodic_qg.py (no training, no backward; tiny CPU tensors only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "task1" / "train"))
import episodic_qg as eq  # noqa: E402


def make_players(sizes):
    games, nxt = {}, 0
    for p, m in enumerate(sizes):
        games[p] = np.arange(nxt, nxt + m)
        nxt += m
    return games


def test_episodes_disjoint_same_player_and_sizes():
    rng = np.random.default_rng(0)
    games = make_players([30, 25, 12, 7, 60, 22])
    eps = eq.enumerate_episodes(games, rng)
    assert eps
    for e in eps:
        own = set(games[e["pid"]].tolist())
        q, g = set(e["query"].tolist()), set(e["gallery"].tolist())
        assert q <= own and g <= own
        assert not (q & g)
        assert len(e["query"]) == e["K"]
        assert eq.G_MIN <= len(e["gallery"]) <= eq.G_MAX


def test_one_episode_per_player_and_k():
    rng = np.random.default_rng(4)
    games = make_players([40] * 9 + [11, 26])
    eps = eq.enumerate_episodes(games, rng)
    keys = [(e["pid"], e["K"]) for e in eps]
    assert len(keys) == len(set(keys))


def test_no_k_ratio_every_eligible_player_counted():
    rng = np.random.default_rng(5)
    games = make_players([30, 30, 30, 9])  # 9 games >= K(1) + G_MIN(5), so player 3 is eligible
    eps = eq.enumerate_episodes(games, rng, ks=(1,))
    assert sum(1 for e in eps if e["K"] == 1) == 4


def test_ineligible_k_not_sampled():
    rng = np.random.default_rng(2)
    games = make_players([6, 6, 6])  # K=20 needs 25 games (20 query + G_MIN gallery)
    assert eq.enumerate_episodes(games, rng, ks=(20,)) == []


def test_k1_has_gallery_and_weight_10():
    rng = np.random.default_rng(1)
    games = make_players([10, 10, 10])
    eps = eq.enumerate_episodes(games, rng, ks=(1,))
    assert eps
    assert all(len(e["query"]) == 1 and len(e["gallery"]) >= eq.G_MIN for e in eps)
    assert all(e["weight"] == 10.0 for e in eps)


def test_k_weight_table():
    expected = {1: 10.0, 2: 7.0, 3: 5.0, 5: 3.0}  # C1／C2
    assert {k: eq.episode_weight(k) for k in eq.TEST_KS} == expected


def test_batches_distinct_players_one_shape():
    rng = np.random.default_rng(3)
    games = make_players([40] * 12 + [22] * 5)
    eps = eq.enumerate_episodes(games, rng)
    batches, dropped = eq.pack_batches(eps, batch_p=4, rng=rng)
    assert batches
    assert dropped >= 0
    total = 0
    for (k, g), items in batches:
        assert len(items) == 4
        assert len({e["pid"] for e in items}) == 4
        assert all(e["K"] == k and len(e["gallery"]) == g for e in items)
        total += len(items)
    assert total + dropped == len(eps)


def test_top_drop_mask_drops_top_fraction():
    losses = np.arange(200, dtype=np.float64)
    keep = eq.top_drop_mask(losses, frac=0.01)  # floor(200 * 0.01) = 2
    assert keep.sum() == 198
    assert not keep[199] and not keep[198] and keep[197]
    assert eq.top_drop_mask(np.arange(50.0), frac=0.01).all()  # floor(0.5) = 0 dropped


def test_loss_finite_forward_only():
    import torch
    torch.manual_seed(0)
    for q, g in [(1, 5), (2, 9), (5, 10), (20, 10)]:
        zq = torch.randn(4, q, 16)
        zg = torch.randn(4, g, 16)
        zqc = torch.randn(4, q, 16)
        zgc = torch.randn(4, g, 16)
        with torch.no_grad():
            loss = eq.episodic_loss_qg(zq, zg, zqc, zgc)
        assert torch.isfinite(loss).item(), (q, g)


def test_rows_mean_equals_batch_loss():
    import torch
    torch.manual_seed(1)
    zq = torch.randn(6, 3, 16)
    zg = torch.randn(6, 7, 16)
    zqc = torch.randn(6, 3, 16)
    zgc = torch.randn(6, 7, 16)
    with torch.no_grad():
        rows = eq.episodic_rows_qg(zq, zg, zqc, zgc)
        assert rows.shape == (6,)
        assert torch.allclose(rows.mean(), eq.episodic_loss_qg(zq, zg, zqc, zgc), atol=1e-6)


def test_epoch_keep_masks_drops_global_top_across_batches():
    # two batches of 50 episodes, losses 0..99: floor(100 * 0.01) = 1 dropped, and it is the global max (99)
    a = np.arange(50.0); b = np.arange(50.0, 100.0)
    masks = eq.epoch_keep_masks([a, b], frac=0.01)
    assert sum(int((~m).sum()) for m in masks) == 1
    assert not masks[1][-1] and masks[1][-2] and masks[0].all()


def test_epoch_keep_masks_no_drop_when_epoch_small():
    masks = eq.epoch_keep_masks([np.arange(20.0), np.arange(28.0)], frac=0.01)  # N=48: floor(0.48) = 0
    assert all(m.all() for m in masks)


def test_weighted_mean_keep_weights_kept_rows_only():
    import torch
    rows = torch.arange(1.0, 101.0)
    keep = np.ones(100, dtype=bool); keep[-1] = False
    loss, n_drop = eq.weighted_mean_keep(rows, keep, weight=10.0)
    assert n_drop == 1
    assert torch.allclose(loss, torch.tensor(10.0) * rows[:-1].mean())


def test_drop_frac_is_zero_adr022():
    assert eq.DROP_FRAC == 0.0
    assert all(m.all() for m in eq.epoch_keep_masks([np.arange(500.0)], frac=eq.DROP_FRAC))


def test_hard_multiplier_default_is_identity():
    items = [{"pid": 3, "K": 1}, {"pid": "7", "K": 5}]
    m = eq.hard_multiplier(items, set(), 1.0)
    assert m.dtype == np.float32 and (m == 1.0).all()
    m2 = eq.hard_multiplier(items, {("3", 1)}, 1.0)
    assert (m2 == 1.0).all()  # weight 1.0 changes nothing even for a listed episode


def test_hard_multiplier_marks_listed_episodes():
    items = [{"pid": 3, "K": 1}, {"pid": "7", "K": 5}, {"pid": 7, "K": 1}]
    m = eq.hard_multiplier(items, {("3", 1), ("7", 5)}, 2.5)
    assert np.allclose(m, [2.5, 2.5, 1.0])


def test_select_hard_episodes_persistence_threshold():
    import make_hard_list as mhl
    # 10 episodes, frac 0.2 -> top 2 per epoch. ("a",1) is top in both epochs, ("b",2) only in one.
    pids = np.array(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"])
    ks = np.array([1, 2, 3, 5, 10, 15, 20, 1, 2, 3], dtype=np.int64)
    l1 = np.arange(10, dtype=np.float64)                 # top: index 9, 8 -> ("j",3), ("i",2)
    l2 = np.arange(10, dtype=np.float64)[::-1].copy()    # top: index 0, 1 -> ("a",1), ("b",2)
    l2[0] = 100.0                                         # ("a",1) top again
    hard, counts, flagged = mhl.select_hard_episodes([(pids, ks, l1), (pids, ks, l2)], frac=0.2, min_count=2)
    assert flagged == [2, 2]
    assert hard == []                                     # each key is top in only one epoch, so min_count=2 gives none
    assert counts[("a", 1)] == 1 and counts[("j", 3)] == 1
    hard1, _, _ = mhl.select_hard_episodes([(pids, ks, l1), (pids, ks, l2)], frac=0.2, min_count=1)
    assert ("a", 1) in hard1 and ("b", 2) in hard1 and ("j", 3) in hard1
    # a key in the top of both epochs passes min_count=2
    l3 = l1.copy(); l3[0] = 100.0                         # ("a",1) top in epoch 1 too
    hard2, _, _ = mhl.select_hard_episodes([(pids, ks, l3), (pids, ks, l2)], frac=0.2, min_count=2)
    assert ("a", 1) in hard2


def test_top_keys_respects_frac_floor():
    import make_hard_list as mhl
    pids = np.array(["x", "y", "z"]); ks = np.array([1, 1, 2])
    assert mhl.top_keys(pids, ks, np.array([3.0, 1.0, 2.0]), frac=0.01) == []  # floor(0.03) = 0
    assert mhl.top_keys(pids, ks, np.array([3.0, 1.0, 2.0]), frac=0.34) == [("x", 1)]  # floor(1.02) = 1


def test_episode_log_roundtrip_and_hard_list_input():
    import tempfile
    import make_hard_list as mhl
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "epoch_001.npz"
        np.savez(p, pid=np.array(["3", "7"], dtype=str), K=np.array([1, 5], dtype=np.int16),
                 loss=np.array([0.5, 2.0], dtype=np.float32))
        pids, ks, losses = mhl.load_epoch(p)
        assert list(pids) == ["3", "7"] and list(ks) == [1, 5] and np.allclose(losses, [0.5, 2.0])
        hard, _, _ = mhl.select_hard_episodes([(pids, ks, losses)], frac=0.5, min_count=1)
        assert hard == [("7", 5)]


def test_c1_only_test_ks():
    rng = np.random.default_rng(0)
    eps = eq.enumerate_episodes(make_players([40, 40]), rng)
    assert sorted({e["K"] for e in eps}) == [1, 2, 3, 5]


def test_c5_rank_batches_are_rank_homogeneous_and_distinct():
    rng = np.random.default_rng(1)
    games = make_players([15] * 40)
    rank_of = {p: (0 if i < 20 else 9) for i, p in enumerate(sorted(games))}
    eps = eq.enumerate_episodes(games, rng)
    batches, dropped = eq.pack_batches_by_rank(eps, 10, rng, rank_of)
    assert dropped == 0 and len(batches) == 16
    for (_, items) in batches:
        pids = [e["pid"] for e in items]
        assert len(set(pids)) == len(pids)
        assert len({rank_of[p] for p in pids}) == 1


def test_c4_memory_empty_equals_plain_and_masks_same_player():
    import torch
    torch.manual_seed(0)
    P, q, g, D = 6, 2, 5, 16
    zq, zg = torch.randn(P, q, D), torch.randn(P, g, D)
    zqc, zgc = torch.randn(P, q, D), torch.randn(P, g, D)
    pids = torch.arange(P)
    plain = eq.episodic_rows_qg(zq, zg, zqc, zgc)
    mem = eq.CentroidMemory(8)
    rows0, cm, cmc = eq.episodic_rows_qg_mem(zq, zg, zqc, zgc, pids, mem)
    assert torch.allclose(plain, rows0)
    # one-player batch: its own memory entry is masked -> loss unchanged
    one = [t[:1] for t in (zq, zg, zqc, zgc)]
    m1 = eq.CentroidMemory(4)
    _, c1, cc1 = eq.episodic_rows_qg_mem(*one, pids[:1], None)
    m1.enqueue(c1, cc1, pids[:1])
    assert torch.allclose(eq.episodic_rows_qg(*one), eq.episodic_rows_qg_mem(*one, pids[:1], m1)[0])
    # memory of OTHER players adds negatives -> loss can only grow
    mem2 = eq.CentroidMemory(8)
    mem2.enqueue(cm, cmc, pids + 100)
    rows_other, _, _ = eq.episodic_rows_qg_mem(zq, zg, zqc, zgc, pids, mem2)
    assert bool((rows_other >= plain - 1e-6).all()) and bool((rows_other > plain).any())


def test_c4_memory_fifo_size():
    import torch
    mem = eq.CentroidMemory(5)
    for i in range(3):
        mem.enqueue(torch.randn(3, 4), torch.randn(3, 4), torch.arange(3) + 10 * i)
    assert len(mem) == 5
    assert mem.pid[:3].tolist() == [20, 21, 22]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
