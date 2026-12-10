"""Data-free RatingNet encoder/model/loss smoke entry point.

Only ``--smoke`` is supported. The synthetic SGFs below are in-memory string
literals; this module has no dataset, cache, split, or pool discovery code.
"""
from __future__ import annotations

import argparse
import ctypes
import multiprocessing
import os
import sys
import time
from pathlib import Path

# Set native worker limits before importing NumPy or PyTorch.
for _name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_DYNAMIC"] = "FALSE"


def _set_below_normal() -> str:
    """Lower this process priority on Windows or POSIX; fail if unavailable."""
    if os.name == "nt":
        below_normal = 0x00004000
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
        kernel32.SetPriorityClass.restype = ctypes.c_int
        kernel32.GetPriorityClass.argtypes = (ctypes.c_void_p,)
        kernel32.GetPriorityClass.restype = ctypes.c_uint32
        if not kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), below_normal):
            raise OSError(ctypes.get_last_error(), "SetPriorityClass(BELOW_NORMAL) failed")
        if kernel32.GetPriorityClass(kernel32.GetCurrentProcess()) != below_normal:
            raise RuntimeError("process priority did not remain BelowNormal")
        return "BelowNormal"
    if hasattr(os, "nice"):
        os.nice(10)
        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
            raise RuntimeError("process priority did not reach POSIX nice >= 10")
        return "BelowNormal(nice=10)"
    raise RuntimeError("cannot enforce BelowNormal process priority on this platform")


# Runtime priority is applied before importing torch or the project modules.
_PRIORITY = _set_below_normal()

import numpy as np
import torch

# Resolve only the repository's source-code root; no data paths are enumerated.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from task2_rank_prediction.losses.ratingnet_bt import ratingnet_bt_loss
from task2_rank_prediction.models.ratingnet_bilstm import RatingNetBiLSTM
from task2_rank_prediction.tools.ratingnet_features import encode_sgf


def _set_single_thread_cpu() -> None:
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1:
        raise RuntimeError("PyTorch must use exactly one intra-op and inter-op thread")
    if multiprocessing.active_children():
        raise RuntimeError("smoke path must not start worker processes")
    if torch.cuda.is_initialized() or torch.cuda.device_count() != 0:
        raise RuntimeError("smoke path must be CPU-only with CUDA disabled")


def _encode_four_frames(sgf_text: str, ego_color: str) -> np.ndarray:
    """Encode one synthetic game as (T=4,C=6,H=19,W=19) float32 frames."""
    snapshots = encode_sgf(sgf_text, ego_color)
    # Existing encoder emits eight chronological ego planes then eight
    # opponent planes. Select four evenly-spaced snapshots and derive two
    # newly-added-stone planes, plus normalized time and color indicators.
    own = snapshots[[1, 3, 5, 7]]
    opp = snapshots[[9, 11, 13, 15]]
    prev_own = np.concatenate((np.zeros_like(own[:1]), own[:-1]), axis=0)
    prev_opp = np.concatenate((np.zeros_like(opp[:1]), opp[:-1]), axis=0)
    own_delta = np.clip(own - prev_own, 0.0, 1.0)
    opp_delta = np.clip(opp - prev_opp, 0.0, 1.0)
    t = np.linspace(0.25, 1.0, 4, dtype=np.float32)[:, None, None]
    time_plane = np.broadcast_to(t, own.shape)
    color_value = 1.0 if ego_color.upper() == "B" else -1.0
    color_plane = np.full(own.shape, color_value, dtype=np.float32)
    return np.stack((own, opp, own_delta, opp_delta, time_plane, color_plane), axis=1)


def _synthetic_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Make two in-memory games, T=4, two players, and deterministic targets."""
    game_sgfs = (
        "(;SZ[19]KM[6.5];B[pd];W[dd];B[qp];W[dp];B[pp];W[fc])",
        "(;SZ[19]KM[6.5];B[dc];W[qq];B[cp];W[pc];B[ce];W[qe])",
    )
    # player-major: each of two players has a two-game bag; each game is T=4.
    batch = np.empty((2, 2, 4, 6, 19, 19), dtype=np.float32)
    for player_index, ego in enumerate(("B", "W")):
        for game_index, sgf_text in enumerate(game_sgfs):
            batch[player_index, game_index] = _encode_four_frames(sgf_text, ego)
    features = torch.from_numpy(batch)
    ranks = torch.tensor([2, 6], dtype=torch.long)
    rank_mask = torch.tensor([True, True])
    # Each synthetic game has opposite results, with the player order swapped.
    y_win = torch.tensor([1.0, 0.0], dtype=torch.float32)
    return features, ranks, rank_mask, y_win, torch.tensor([0, 1], dtype=torch.long)


def run_smoke() -> None:
    _set_single_thread_cpu()
    torch.manual_seed(42042)
    np.random.seed(42042)
    started = time.perf_counter()
    features, ranks, rank_mask, y_win, _game_ids = _synthetic_batch()
    model = RatingNetBiLSTM(
        in_channels=6,
        num_classes=10,
        width=4,
        num_blocks=1,
        lstm_hidden=4,
        lstm_layers=1,
        dropout=0.0,
    ).cpu()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    model.train()
    output = model(features)

    # Two games pair the two player rows in opposite order.
    rating_a = torch.stack((output["game_strength"][0, 0, 0], output["game_strength"][1, 1, 0]))
    rating_b = torch.stack((output["game_strength"][1, 0, 0], output["game_strength"][0, 1, 0]))
    total, parts = ratingnet_bt_loss(
        output["bag_logits"],
        ranks,
        rank_mask,
        rating_a,
        rating_b,
        y_win,
        lambda_bt=0.2,
        ordinal_kind="emd",
    )
    if not torch.isfinite(total).item():
        raise AssertionError("loss is non-finite")
    # The production objective supervises bag rank and game outcomes. Touch
    # the per-step auxiliary heads with a tiny finite regularizer so this
    # wiring smoke also verifies gradient flow through every model parameter.
    training_loss = total + 1e-3 * (
        output["per_step_logits"].square().mean()
        + output["per_step_strength"].square().mean()
        + output["game_logits"].square().mean()
        + output["bag_strength"].square().mean()
    )
    optimizer.zero_grad(set_to_none=True)
    training_loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if not gradients or not all(g is not None and torch.isfinite(g).all().item() for g in gradients):
        raise AssertionError("backprop did not produce finite gradients for every parameter")
    optimizer.step()

    expected_shapes = {
        "input": (2, 2, 4, 6, 19, 19),
        "game_logits": (2, 2, 10),
        "game_strength": (2, 2, 1),
        "bag_logits": (2, 10),
        "bag_strength": (2, 1),
        "bag_attention": (2, 2),
        "ranks": (2,),
        "rating_a": (2,),
        "rating_b": (2,),
        "y_win": (2,),
    }
    actual_shapes = {
        "input": tuple(features.shape),
        **{name: tuple(output[name].shape) for name in ("game_logits", "game_strength", "bag_logits", "bag_strength", "bag_attention")},
        "ranks": tuple(ranks.shape),
        "rating_a": tuple(rating_a.shape),
        "rating_b": tuple(rating_b.shape),
        "y_win": tuple(y_win.shape),
    }
    assert actual_shapes == expected_shapes, (actual_shapes, expected_shapes)
    elapsed = time.perf_counter() - started
    print(
        "ratingnet trainer smoke PASS: "
        f"games=2, T=4, players=2, device=cpu, processes=1, threads={torch.get_num_threads()}, "
        f"priority={_PRIORITY}, loss={total.item():.6f}, "
        f"ordinal={parts['ordinal'].item():.6f}, bt={parts['bt'].item():.6f}, "
        f"elapsed_s={elapsed:.3f}, synthetic_games_per_s={2 / elapsed:.3f}"
    )
    for name, shape in actual_shapes.items():
        print(f"shape {name}={shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run deterministic synthetic forward/backward only")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("only --smoke is supported; this entry point does not load data or train")
    run_smoke()


if __name__ == "__main__":
    main()

