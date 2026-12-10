"""Synthetic-data tests for T2 index logic. Never reads the 183 GB cache.

Run with:  C:\\Python314\\python -m pytest tests/test_t2_index.py
or:        C:\\Python314\\python tests/test_t2_index.py
"""
import os
import sys
import importlib.util
from itertools import accumulate

BUNDLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLER_PATH = os.path.join(BUNDLE_DIR, "sampler_t2.py")


# 1. Keep-index logic ---------------------------------------------------------
def keep_index(hd, labels):
    """Rows with hd < 2 are kept. Returns kept indices and their labels."""
    assert len(hd) == len(labels)
    kept = [i for i, h in enumerate(hd) if h < 2]
    return kept, [labels[i] for i in kept]


def test_keep_index_excludes_hd_ge_2():
    hd = [0, 1, 2, 3, 1, 5, 0, 2]
    labels = [1, 0, 1, 0, 1, 0, 1, 0]
    kept, kept_labels = keep_index(hd, labels)
    expected = [i for i, h in enumerate(hd) if h < 2]
    assert kept == expected, f"kept {kept} != expected {expected}"
    assert kept == [0, 1, 4, 6]
    assert all(hd[i] < 2 for i in kept)
    assert kept_labels == [labels[i] for i in expected]


def test_keep_index_all_kept_when_none_hd_ge_2():
    hd = [0, 1, 0]
    kept, _ = keep_index(hd, [1, 0, 1])
    assert kept == [0, 1, 2]


# 2. Key mapping --------------------------------------------------------------
def build_key_map(records):
    """records: iterable of dicts with 'rank', 'game_id', 'payload'.
    Key is (rank, game_id). Duplicate keys raise ValueError."""
    table = {}
    for rec in records:
        key = (rec["rank"], rec["game_id"])
        if key in table:
            raise ValueError(f"duplicate key {key}")
        table[key] = rec
    return table


def test_key_mapping_unique_per_rank():
    records = [
        {"rank": 1, "game_id": "g1", "payload": "a"},
        {"rank": 2, "game_id": "g1", "payload": "b"},
        {"rank": 1, "game_id": "g2", "payload": "c"},
    ]
    table = build_key_map(records)
    assert len(table) == 3
    assert table[(1, "g1")]["payload"] == "a"
    assert table[(2, "g1")]["payload"] == "b"
    assert table[(1, "g2")]["payload"] == "c"


def test_same_game_id_two_ranks_maps_to_two_records():
    records = [
        {"rank": 3, "game_id": "shared", "payload": "x"},
        {"rank": 4, "game_id": "shared", "payload": "y"},
    ]
    table = build_key_map(records)
    r3 = table[(3, "shared")]
    r4 = table[(4, "shared")]
    assert r3 is not r4
    assert r3["payload"] == "x" and r4["payload"] == "y"


def test_duplicate_rank_game_key_rejected():
    records = [
        {"rank": 1, "game_id": "g", "payload": "a"},
        {"rank": 1, "game_id": "g", "payload": "b"},
    ]
    try:
        build_key_map(records)
    except ValueError:
        return
    raise AssertionError("duplicate (rank, game_id) was not rejected")


# 3. Shard order mapping ------------------------------------------------------
def shard_offsets(counts):
    """Offset of shard s is the sum of counts of shards before s."""
    return [0] + list(accumulate(counts))[:-1]


def global_id(offsets, shard, row):
    return offsets[shard] + row


def test_shard_global_ids_match_cumulative_offsets():
    counts = [4, 0, 3, 5]
    offsets = shard_offsets(counts)
    assert offsets == [0, 4, 4, 7]
    seen = []
    for s, n in enumerate(counts):
        for i in range(n):
            gid = global_id(offsets, s, i)
            assert gid == offsets[s] + i
            seen.append(gid)
    # Ids are contiguous 0..total-1 with no gaps or collisions.
    assert seen == list(range(sum(counts)))


def test_shard_offset_single_shard():
    assert global_id(shard_offsets([7]), 0, 6) == 6


# 4. Sampler self-test --------------------------------------------------------
def _load_sampler():
    spec = importlib.util.spec_from_file_location("sampler_t2", SAMPLER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sampler_self_test():
    if not os.path.exists(SAMPLER_PATH):
        import pytest
        pytest.skip(f"sampler_t2.py not found at {SAMPLER_PATH}; skipping sampler self-test")
    mod = _load_sampler()
    if not hasattr(mod, "self_test"):
        import pytest
        pytest.skip("sampler_t2.py has no self_test() function")
    result = mod.self_test()
    assert result is None or result is True, f"sampler self_test failed: {result!r}"


# Plain-python runner (used when pytest is not invoked) -----------------------
if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_") and callable(f)]
    passed = failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
            passed += 1
            print(f"PASS {name}")
        except Exception as exc:  # pytest.skip raises Skipped (an Exception subclass in pytest)
            if type(exc).__name__ == "Skipped":
                skipped += 1
                print(f"SKIP {name}: {exc}")
            else:
                failed += 1
                print(f"FAIL {name}: {exc}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)
