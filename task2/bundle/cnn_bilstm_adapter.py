"""SGF -> CNN-BiLSTM input adapter (RatingNetBiLSTM, models/ratingnet_bilstm.py).

Input contract (from models/ratingnet_bilstm.py forward, line 104-118):
    (batch, bag, time, channels=6, height, width), floating point.
    Channel count is fixed at in_channels=6 (line 66, 113-114).

The six channel definitions are NOT derivable inside this bundle. The reference
source (src_trainers/smoke_ratingnet.py, lines 79-95) builds them from
task2_rank_prediction.tools.ratingnet_features.encode_sgf, and that module is not
present in this bundle or in the main repo. Only the time and colour planes are
visible in smoke_ratingnet.py; the stone planes are not.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation only; keeps the module importable without torch
    import torch


def sgf_to_cnn_bilstm_input(sgf_text: str) -> torch.Tensor:
    """Convert one SGF game into the RatingNetBiLSTM per-game input layout.

    Intended output: float32 tensor of shape (T, 6, H, W) for one game, to be
    batched by the caller to (batch, bag, T, 6, H, W).

    NOT IMPLEMENTED. The following is unknown and must be resolved before this
    can be written without guessing:
      1. Source of the encoder. smoke_ratingnet.py line 65 imports
         task2_rank_prediction.tools.ratingnet_features.encode_sgf; that file is
         missing from this bundle and from the main repo.
      2. Stone planes. smoke_ratingnet.py line 85-86 uses encode_sgf snapshot
         indices [1,3,5,7] as "own" and [9,11,13,15] as "opp" (16 snapshots in
         total). It is not defined what each snapshot index means, whether
         index 0 is the empty board, or how own/opp are assigned.
      3. Frame sampling. The smoke path selects 4 frames (T=4) from the move
         list, but the rule for choosing frames from a game of arbitrary length
         is not defined.
      4. Colour argument. smoke_ratingnet.py encodes per ego colour (ego_color
         "B" or "W"). This function's signature takes only sgf_text, so it is
         unknown which player the planes are relative to.
      5. Time and colour planes. These are visible (smoke_ratingnet.py lines 91-94:
         linspace(0.25, 1.0, T) for time, +1/-1 for colour) but depend on the
         unknown T rule in item 3 and the colour in item 4.
      6. Board size. The smoke path uses 19x19. The 9x9 SGF named in the
         verification request is not defined by any code here.
      7. Delta planes. own_delta and opp_delta are clip(current - previous, 0, 1)
         (smoke_ratingnet.py lines 87-90), which depends on item 2.

    Raises:
        NotImplementedError: always, until the items above are resolved.
    """
    raise NotImplementedError(
        "CNN-BiLSTM 6-channel SGF encoder is not derivable from this bundle: "
        "encode_sgf (task2_rank_prediction/tools/ratingnet_features.py) is missing, "
        "so the stone-plane definition, frame sampling, colour argument and board "
        "size are unknown. See the docstring for the full list."
    )
