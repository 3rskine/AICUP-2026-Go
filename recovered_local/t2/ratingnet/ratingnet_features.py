"""Canonical ego-centric SGF sequence features for RatingNet.

Each game is encoded as a float32 tensor with shape ``(16, 19, 19)``:
eight chronological board snapshots, each with one ego-stone plane followed
by one opponent-stone plane. The sequence is replayed after Q13 canonical
setup handling and capped at 80 moves. Snapshot positions are sampled evenly
from the retained sequence (and duplicate when there are fewer than eight
moves), so both short and long games have a fixed feature shape.

Smoke verification (synthetic SGFs only): run
``python task2_rank_prediction/tools/ratingnet_features.py --smoke``.
Recorded result on 2026-11-14: PASS; samples=3, shape=(16, 19, 19),
dtype=float32, HD=0/1/2 setup+replay=PASS, deterministic=PASS,
1499.1 synthetic encodes/s, workers=1, CPU, BelowNormal. No dataset paths
were read.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sgfmill import boards

from pm_canonical_sgf import canonicalize_moves_and_setup


FEATURE_SHAPE = (16, 19, 19)
MAX_MOVES = 80
SNAPSHOTS = 8


def encode_sgf(sgf_content: str, ego_color: str, max_moves: int = MAX_MOVES) -> np.ndarray:
    """Return canonical ego/opponent board snapshots as ``(16,19,19)``.

    ``ego_color`` is the target player's actual color from metadata and is not
    altered by SGF handicap normalization (Q13). Invalid colors and illegal
    canonical replays fail explicitly rather than yielding partial features.
    """
    ego = str(ego_color).upper()
    if ego not in ("B", "W"):
        raise ValueError("ego_color must be 'B' or 'W'")
    if not 0 <= int(max_moves) <= MAX_MOVES:
        raise ValueError(f"max_moves must be between 0 and {MAX_MOVES}")

    canonical = canonicalize_moves_and_setup(sgf_content)
    board = boards.Board(19)
    if canonical["setup_b_rc"] or canonical["setup_w_rc"]:
        if not board.apply_setup(canonical["setup_b_rc"], canonical["setup_w_rc"], ()):
            raise ValueError("illegal canonical setup stones")

    retained = canonical["moves_sgf_rc"][: int(max_moves)]
    states: list[tuple[set[tuple[int, int]], set[tuple[int, int]]]] = []
    for color, point in retained:
        if point is not None:
            board.play(point[0], point[1], color)
        occupied = board.list_occupied_points()
        states.append((
            {point for color, point in occupied if color == "b"},
            {point for color, point in occupied if color == "w"},
        ))

    out = np.zeros(FEATURE_SHAPE, dtype=np.float32)
    if not states:
        states = [(set(canonical["setup_b_rc"]), set(canonical["setup_w_rc"]))]
    # Select monotonically increasing, evenly spaced prefix states. The
    # duplicate snapshots for short sequences intentionally preserve shape.
    n = len(states)
    for frame in range(SNAPSHOTS):
        state_index = min(n - 1, ((frame + 1) * n + SNAPSHOTS - 1) // SNAPSHOTS - 1)
        black, white = states[state_index]
        ego_stones, opp_stones = (black, white) if ego == "B" else (white, black)
        for row, col in ego_stones:
            out[frame, row, col] = 1.0
        for row, col in opp_stones:
            out[frame + SNAPSHOTS, row, col] = 1.0
    return out


def _smoke() -> None:
    """Exercise shape, Q13 setup legality, canonical colors, and determinism."""
    samples = (
        ("(;SZ[19]HD[0]KM[6.5];B[pd];W[dp];B[qp];W[dd])", "B"),
        # Q13 handicap example: implicit AB[pd][dp], then canonical W/B turns.
        ("(;SZ[19]HD[2];B[pp];W[dd];B[qq];W[cc])", "W"),
        ("(;SZ[19]HD[1];B[ee];W[ff])", "W"),
    )
    started = time.perf_counter()
    encoded = []
    for sgf_text, ego in samples:
        feat = encode_sgf(sgf_text, ego)
        assert feat.shape == FEATURE_SHAPE and feat.dtype == np.float32
        assert np.isfinite(feat).all()
        assert np.array_equal(feat, encode_sgf(sgf_text, ego))
        encoded.append(feat)

    # HD=0 keeps the original setup/turns; HD>=2 applies the official stars
    # and canonical move-color inversion, which must replay legally.
    hd0 = encode_sgf(samples[0][0], "B")
    hd2 = encode_sgf(samples[1][0], "W")
    assert hd0[0].sum() == 1 and hd0[8].sum() == 0
    assert hd2[0].sum() == 1
    assert hd2[SNAPSHOTS].sum() >= 2  # opponent's canonical black setup stones
    assert np.array_equal(encoded[1], encode_sgf(samples[1][0], "W"))
    elapsed = time.perf_counter() - started
    rate = len(samples) * 2 / elapsed if elapsed else float("inf")
    print(
        "ratingnet_features smoke PASS: "
        f"samples={len(samples)}, shape={FEATURE_SHAPE}, dtype=float32, "
        "HD=0/1/2 setup+replay=PASS, deterministic=PASS, "
        f"synthetic_encodes_per_s={rate:.1f}, workers=1, device=cpu"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run dataset-free synthetic checks")
    args = parser.parse_args()
    if args.smoke:
        _smoke()
    else:
        parser.error("select --smoke; this module does not read dataset files")


if __name__ == "__main__":
    main()
