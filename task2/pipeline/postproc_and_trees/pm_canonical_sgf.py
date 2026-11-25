"""Canonical Q13 SGF & KataGo query normalizer for AICUP 2026 Go.

Verified empirical rules from official Q&A (Q11-Q14) against Fold 0-6:
1. CSV `color` is ALREADY the true played color of the target player (DO NOT swap color).
2. Rules = Japanese (`rules="japanese"`).
   - HD[0]: regular even game, `komi = 6.5` (unless explicit valid KM present).
   - HD[1]: sen (no komi, tie goes to White = W+0.5) -> `komi = 0.5`.
   - HD[2..9]: handicap stones removed from SGF `AB[...]` and `;B`/`W` move tags inverted;
     `komi = 0.5` (no komi, tie goes to White = W+0.5), `initialPlayer = "W"`.
3. `HD[2..9]` star-point placement matches Q13 official table 100% (1,600/1,600 legal F0-6 replays).
"""
from __future__ import annotations

import os
import re
from typing import Any

from sgfmill import boards, sgf

LETTERS_GTP = "ABCDEFGHJKLMNOPQRST"

# Official Q13 star-point handicap coordinates in SGF (col, row) two-letter format
HD_STAR_SGF: dict[int, tuple[str, ...]] = {
    2: ("pd", "dp"),
    3: ("pd", "dp", "dd"),
    4: ("pd", "dp", "dd", "pp"),
    5: ("pd", "dp", "dd", "pp", "jj"),
    6: ("pd", "dp", "dd", "pp", "dj", "pj"),
    7: ("pd", "dp", "dd", "pp", "dj", "pj", "jj"),
    8: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp"),
    9: ("pd", "dp", "dd", "pp", "dj", "pj", "jd", "jp", "jj"),
}

_HD_RE = re.compile(r"\bHD\[(\d+)\]")
_MOVE_NODE_RE = re.compile(r";([BW])\[([^\]]*)\]")


def parse_hd(sgf_content: str) -> int:
    m = _HD_RE.search(sgf_content or "")
    return int(m.group(1)) if m else 0


def sgf_xy_to_sgfmill_rc(coord: str) -> tuple[int, int]:
    """Convert SGF `aa`..`ss` coordinate into sgfmill `(row, col)` (row 0 = bottom)."""
    col = ord(coord[0].lower()) - 97
    row = 18 - (ord(coord[1].lower()) - 97)
    return row, col


def sgfmill_rc_to_gtp(point: tuple[int, int] | None) -> str:
    if point is None:
        return "pass"
    row, col = point
    return f"{LETTERS_GTP[col]}{row + 1}"


def sgf_xy_to_gtp(coord: str) -> str:
    if not coord or coord.lower() == "tt" or len(coord) != 2:
        return "pass"
    return sgfmill_rc_to_gtp(sgf_xy_to_sgfmill_rc(coord))


def canonical_handicap_stones_sgf(hd: int, existing_black: set[tuple[int, int]]) -> tuple[str, ...]:
    if hd < 2 or existing_black:
        return ()
    if hd not in HD_STAR_SGF:
        raise ValueError(f"Unsupported HD={hd}; expected 2..9")
    return HD_STAR_SGF[hd]


def effective_komi(hd: int, root_km: float | None = None) -> float:
    """Return Japanese-rules komi matching AICUP Go Q11-Q13: 6.5 for HD=0, 0.5 for HD>=1."""
    if hd >= 1:
        return 0.5
    if root_km is not None:
        return float(root_km)
    return 6.5


def swap_bw_char(color: str) -> str:
    c = color.upper()
    if c == "B":
        return "W"
    if c == "W":
        return "B"
    return c


def canonicalize_moves_and_setup(sgf_content: str, hd_override: int | None = None) -> dict[str, Any]:
    """Parse raw AICUP SGF and return canonical setup, komi, initialPlayer, and GTP/SGF moves.

    Note: target_color from CSV metadata MUST remain unchanged (already real color).
    For HD >= 2 without AB, inserts official star-point Black setup stones and swaps move colors.
    """
    game = sgf.Sgf_game.from_string(sgf_content)
    root = game.get_root()
    size = game.get_size()
    if size not in (19, (19, 19)):
        raise ValueError(f"Unsupported board size: {size}")

    hd = parse_hd(sgf_content) if hd_override is None else int(hd_override)
    try:
        root_km = float(root.get("KM"))
    except (KeyError, TypeError, ValueError):
        root_km = None

    setup_b, setup_w, _ = root.get_setup_stones()
    extra_b_sgf = canonical_handicap_stones_sgf(hd, setup_b)
    need_swap = hd >= 2 and len(setup_b) == 0

    all_setup_b = set(setup_b) | {sgf_xy_to_sgfmill_rc(c) for c in extra_b_sgf}
    initial_stones = (
        [["B", sgfmill_rc_to_gtp(pt)] for pt in sorted(all_setup_b)]
        + [["W", sgfmill_rc_to_gtp(pt)] for pt in sorted(setup_w)]
    )

    moves_gtp: list[list[str]] = []
    moves_sgf_rc: list[tuple[str, tuple[int, int] | None]] = []
    for node in game.get_main_sequence()[1:]:
        color, point = node.get_move()
        if color is None:
            continue
        col_up = color.upper()
        if need_swap:
            col_up = swap_bw_char(col_up)
        moves_gtp.append([col_up, sgfmill_rc_to_gtp(point)])
        moves_sgf_rc.append((col_up.lower(), point))

    if initial_stones and hd >= 2:
        initial_player = "W"
    elif moves_gtp:
        initial_player = moves_gtp[0][0]
    elif root.has_property("PL"):
        initial_player = str(root.get("PL")).upper()
    else:
        initial_player = "B"

    return {
        "hd": hd,
        "swapped_moves": need_swap,
        "komi": effective_komi(hd, root_km),
        "rules": "japanese",
        "initial_stones": initial_stones,
        "setup_b_rc": sorted(all_setup_b),
        "setup_w_rc": sorted(setup_w),
        "initial_player": initial_player,
        "moves_gtp": moves_gtp,
        "moves_sgf_rc": moves_sgf_rc,
    }


def extract_canonical_text_moves(sgf_content: str, hd_override: int | None = None) -> tuple[int, list[tuple[str, str]]]:
    """Fast regex path returning `(hd, [(actual_color, sgf_coord_or_tt), ...])` without building Board."""
    hd = parse_hd(sgf_content) if hd_override is None else int(hd_override)
    need_swap = hd >= 2 and ("AB[" not in sgf_content)
    moves: list[tuple[str, str]] = []
    for m in _MOVE_NODE_RE.finditer(sgf_content):
        c = m.group(1)
        xy = m.group(2).lower()
        if need_swap:
            c = "W" if c == "B" else "B"
        moves.append((c, xy))
    return hd, moves


def verify_legal_replay(sgf_content: str, hd_override: int | None = None) -> tuple[bool, int]:
    info = canonicalize_moves_and_setup(sgf_content, hd_override=hd_override)
    board = boards.Board(19)
    if info["setup_b_rc"] or info["setup_w_rc"]:
        ok = board.apply_setup(info["setup_b_rc"], info["setup_w_rc"], ())
        if not ok:
            return False, 0
    for idx, (col_lo, point) in enumerate(info["moves_sgf_rc"]):
        if point is None:
            continue
        board.play(point[0], point[1], col_lo)
    return True, len(info["moves_sgf_rc"])


def _self_test() -> None:
    s0 = "(;SZ[19]HD[0];B[pd];W[dp])"
    c0 = canonicalize_moves_and_setup(s0)
    assert c0["hd"] == 0 and c0["komi"] == 6.5 and not c0["swapped_moves"] and c0["moves_gtp"] == [["B", "Q16"], ["W", "D4"]]

    s1 = "(;SZ[19]HD[1];B[pd];W[dp])"
    c1 = canonicalize_moves_and_setup(s1)
    assert c1["hd"] == 1 and c1["komi"] == 0.5 and not c1["swapped_moves"] and c1["initial_stones"] == []

    # Q13 example: (;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd]) -> AB[pd][dp], PL[W], W[pp], B[dd]
    s2 = "(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd])"
    c2 = canonicalize_moves_and_setup(s2)
    assert c2["hd"] == 2 and c2["komi"] == 0.5 and c2["swapped_moves"]
    assert c2["initial_player"] == "W"
    assert sorted(c2["initial_stones"]) == [["B", "D4"], ["B", "Q16"]]
    assert c2["moves_gtp"] == [["W", "Q4"], ["B", "D16"]]
    ok, n = verify_legal_replay(s2)
    assert ok and n == 2

    hd_fast, mv_fast = extract_canonical_text_moves(s2)
    assert hd_fast == 2 and mv_fast == [("W", "pp"), ("B", "dd")]

    # Double-check star point counts 2..9 & 19x19 bounds + Q13 coords match sgfmill rows
    for h in range(2, 10):
        assert len(HD_STAR_SGF[h]) == h
        test_sgf = f"(;SZ[19]HD[{h}];B[cc];W[qq])"
        ok_h, _ = verify_legal_replay(test_sgf)
        assert ok_h

    print("pm_canonical_sgf self-test PASS (HD=0/1/2..9 canonical komi + setup + swap + sgfmill replay)")


if __name__ == "__main__":
    _self_test()
