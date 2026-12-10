"""SGF -> model input adapters for E5-EGO-SERESNET, HSL-TRUNK-SETMIL and CNN-BILSTM.

Each adapter takes an SGF string (plus the target player's colour, which is a CSV column
and not part of the SGF text) and returns the tensors that the registry forward() expects.
No Go rules are re-implemented here:
- E5 uses extract_ego_game_bitpack from src_trainers/train_t2_ego_seresnet.py (loaded from file).
- HSL uses the KataGo Board/Features classes in katago_src/python, with _features copied from
  src_trainers/hsl_trunk_setmil/train.py (the original file cannot be imported: its ROOT search fails).

Official rows: read_official_sgf_rows() reads train_<RANK>.csv files. See SIDECAR.md.
"""
from __future__ import annotations

import collections
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

BUNDLE = Path(__file__).resolve().parent
KATAGO_PY = BUNDLE / "katago_src" / "python"
CHECKPOINT = BUNDLE / "checkpoints" / "b18c384nbt-humanv0.ckpt"
CHECKPOINT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
E5_SOURCE = BUNDLE / "src_trainers" / "train_t2_ego_seresnet.py"
RANKS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
K_VALUES = (5, 10, 15, 20)
HSL_SET_SIZE = 4  # games per SetMIL player set (from hsl_trunk_setmil/train.py make_batches)

_MOVE_RE = re.compile(r";([BW])\[([^\]]*)\]")
_e5_mod = None
_hsl_features = None


# ---------------------------------------------------------------- shared
def parse_moves(sgf: str) -> list[tuple[str, int, int]]:
    """Return [(colour, x, y)] with x = column, y = row (0-based); pass -> (colour, -1, -1).

    Only move tokens are read. Setup stones (AB/AW) are ignored here, as in the HSL source.
    """
    moves = []
    for m in _MOVE_RE.finditer(sgf):
        col, xy = m.group(1), m.group(2).lower()
        if len(xy) != 2 or xy == "tt":
            moves.append((col, -1, -1))
            continue
        x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
        if not (0 <= x < 19 and 0 <= y < 19):
            raise ValueError(f"move coordinate out of range: {xy!r}")
        moves.append((col, x, y))
    return moves


def _check_color(color: str) -> str:
    c = str(color).strip().upper()
    if c not in ("B", "W"):
        raise ValueError(f"colour must be B or W, got {color!r}")
    return c


# ---------------------------------------------------------------- E5
def _load_e5_module():
    global _e5_mod
    if _e5_mod is None:
        spec = importlib.util.spec_from_file_location("e5_ego_seresnet", E5_SOURCE)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _e5_mod = mod
    return _e5_mod


def sgf_to_e5_inputs(sgf: str, color: str) -> tuple[torch.Tensor, torch.Tensor]:
    """SGF -> (bits float32 [6, 19, 19] holding uint16 bit patterns, scalars float32 [6, 3]).

    Bit patterns are kept as float32 so every adapter output is float32 (exact for values
    below 2**24). The E5 wrapper in models/registry.py unpacks them to 18 planes.
    """
    mod = _load_e5_module()
    planes, scalars, _hd = mod.extract_ego_game_bitpack(sgf, _check_color(color))
    return (torch.from_numpy(planes.astype(np.float32)),
            torch.from_numpy(scalars.astype(np.float32)))


# ---------------------------------------------------------------- HSL
def _load_hsl_features():
    """Lazy-load KataGo Features for the bundle checkpoint (same as hsl_trunk_setmil/train.py)."""
    global _hsl_features
    if _hsl_features is None:
        katago = str(KATAGO_PY)
        if katago not in sys.path:
            sys.path.insert(0, katago)
        import hashlib
        from features import Features  # katago_src/python/features.py
        if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise RuntimeError(f"checkpoint SHA-256 mismatch: {CHECKPOINT}")
        # weights_only=False: see models/registry.py build_hsl_trunk_setmil (SHA-pinned local file).
        config = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["config"]
        _hsl_features = Features(config, 19)
    return _hsl_features


def sgf_to_hsl_inputs(sgf: str, color: str) -> tuple[torch.Tensor, torch.Tensor]:
    """SGF -> (spatial float32 [22, 19, 19], global float32 [G]) for one game, perspective = color.

    Copied from src_trainers/hsl_trunk_setmil/train.py _features: first 64 plies, KataGo v14 features.
    TODO: the board is always Board(size=19), as in the original _features (train.py L36-69). The SZ[]
    property of the SGF is ignored, so a 9x9 SGF is fed as a 19x19 board with its coordinates.
    Confirm that the training data is all 19x19 before relying on this.
    """
    perspective = _check_color(color)
    katago = str(KATAGO_PY)
    if katago not in sys.path:
        sys.path.insert(0, katago)
    from board import Board, IllegalMoveError  # katago_src/python/board.py
    import modelconfigs  # noqa: F401  (imported by the original _features)

    feat = _load_hsl_features()
    moves = []
    boards = [Board(size=19)]
    board = boards[0]
    for col, x, y in parse_moves(sgf)[:64]:
        pla = Board.BLACK if col == "B" else Board.WHITE
        loc = Board.PASS_LOC if x < 0 or y < 0 else board.loc(int(x), int(y))
        try:
            board.play(pla, loc)
        except IllegalMoveError:
            break
        moves.append((pla, loc))
        boards.append(board.copy())
    pla = Board.BLACK if perspective == "B" else Board.WHITE
    opp = Board.get_opp(pla)
    rules = {"koRule": "KO_SIMPLE", "scoringRule": "SCORING_TERRITORY",
             "multiStoneSuicideLegal": False, "encorePhase": 0, "taxRule": "TAX_NONE",
             "passWouldEndPhase": False, "asymPowersOfTwo": 0, "whiteKomi": 7.5}
    b = np.zeros((1, 361, 22), np.float32)
    g = np.zeros((1, feat.global_input_shape[0]), np.float32)
    feat.fill_row_features(board, pla, opp, boards, moves, len(moves), rules, b, g, 0)
    spatial = b[0].reshape(19, 19, 22).transpose(2, 0, 1).copy()
    return torch.from_numpy(spatial.astype(np.float32)), torch.from_numpy(g[0].astype(np.float32))


def sgf_to_hsl_set(games: list[tuple[str, str]]) -> tuple[torch.Tensor, torch.Tensor]:
    """[(sgf, colour)] * HSL_SET_SIZE -> (spatial [4, 22, 19, 19], glob [4, G]) for one player set."""
    if len(games) != HSL_SET_SIZE:
        raise ValueError(f"an HSL set holds {HSL_SET_SIZE} games, got {len(games)}")
    outs = [sgf_to_hsl_inputs(s, c) for s, c in games]
    return torch.stack([o[0] for o in outs]), torch.stack([o[1] for o in outs])


def sgf_to_hsl_model_input(player_sets: list[list[tuple[str, str]]]) -> tuple[torch.Tensor, torch.Tensor]:
    """P player sets of HSL_SET_SIZE games each -> the registry HSLTrunkSetMIL.forward() input.

    Returns (spatial [P, 4, 22, 19, 19], glob [P, 4, G]) float32, the shapes stated in models/registry.py.
    Each player set is one list of 4 (sgf, colour) pairs, built by sgf_to_hsl_set.
    """
    if len(player_sets) == 0:
        raise ValueError("at least one player set is required")
    outs = [sgf_to_hsl_set(s) for s in player_sets]
    return torch.stack([o[0] for o in outs]), torch.stack([o[1] for o in outs])


# ---------------------------------------------------------------- CNN-BILSTM
def sgf_to_cnn_bilstm_inputs(sgf: str, color: str):
    """TODO: not implemented. models/ratingnet_bilstm.py takes (bag, time, 6, 19, 19) frames, but no
    file in this bundle defines how the 6 channels per move are built from SGF (the
    smoke_ratingnet.py it was meant to come from is not present). Refusing to guess."""
    raise NotImplementedError(
        "CNN-BILSTM SGF adapter TODO: the 6-channel per-move plane definition is not in this bundle "
        "(src_trainers/smoke_ratingnet.py missing). Do not guess the channels.")


# ---------------------------------------------------------------- official rows
def read_official_sgf_rows(train_dir: Path, fold_assignment: Path | None, split_manifest: Path | None,
                           folds: set[int]) -> list[dict]:
    """Read official train_<RANK>.csv rows (columns: player_id, game_id, color, sgf_content).

    rank comes from the file name, as in train_t2_ego_seresnet.py build_cache.
    fold comes from fold_assignment['train_player_fold']; inner_val / outer_holdout players are
    excluded via split_manifest (same rule as build_cache). K is NOT a column in these CSVs, so
    k is None here and the caller must supply K (see SIDECAR.md).
    """
    if fold_assignment is None or split_manifest is None:
        raise FileNotFoundError("TODO: fold_assignment_v1.json and split_manifest_v1.json are not in "
                                "this bundle; pass their paths (see SIDECAR.md)")
    assign = json.loads(Path(fold_assignment).read_text(encoding="utf-8"))
    split = json.loads(Path(split_manifest).read_text(encoding="utf-8"))
    fold_of = {str(k): int(v) for k, v in assign["train_player_fold"].items()}
    for pid in split["inner_val_players"]:
        fold_of[str(pid)] = 8
    for pid in split["outer_holdout_players"]:
        fold_of[str(pid)] = 9
    csv_files = sorted(Path(train_dir).glob("train_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"TODO: no train_<RANK>.csv under {train_dir}")
    rows = []
    for path in csv_files:
        rank = path.stem.replace("train_", "")
        if rank not in RANKS:
            raise ValueError(f"unexpected rank file {path.name}")
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pid = str(r["player_id"]).strip()
                fold = fold_of.get(pid, 99)
                if fold not in folds:
                    continue
                rows.append({"player_id": pid, "game_id": str(r["game_id"]).strip(),
                             "color": str(r["color"]).strip().upper(), "sgf": r["sgf_content"],
                             "rank": rank, "fold": fold, "k": None})
    return rows
