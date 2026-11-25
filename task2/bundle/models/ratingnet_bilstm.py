"""Per-move and bag-level CNN-BiLSTM model for Go rank prediction.

Inputs are bags of games with shape ``(batch, bag, time, channels, height,
width)``. A six-block SE-ResNet encodes each position, a two-layer
bidirectional LSTM models each game's move sequence, and temporal attention
creates game representations. A second attention layer pools games into a
bag representation.

Run ``python ratingnet_bilstm.py --smoke`` for a synthetic, data-free shape
and finite-value check.
"""

from __future__ import annotations

import argparse
from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SEResidualBlock(nn.Module):
    """Residual 3x3 convolutions with a squeeze-and-excitation gate."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        squeeze = max(channels // reduction, 4)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, squeeze, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(squeeze, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        x = self.bn2(self.conv2(x))
        return F.relu(residual + x * self.se(x), inplace=True)


class RatingNetBiLSTM(nn.Module):
    """Shape-checked per-move and bag-level rank model.

    The default is a 64-channel, six-block SE-ResNet and a two-layer
    bidirectional LSTM with hidden size 128 per direction. ``width`` and
    ``lstm_hidden`` can be lowered for quick smoke checks.

    Returned tensors are:
      * ``per_step_logits``: (B, S, T, classes)
      * ``per_step_strength``: (B, S, T, 1)
      * ``temporal_attention``: (B, S, T)
      * ``game_logits`` / ``game_strength``: (B, S, classes) / (B, S, 1)
      * ``bag_logits`` / ``bag_strength``: (B, classes) / (B, 1)
      * ``bag_attention``: (B, S)
    """

    def __init__(
        self,
        in_channels: int = 6,
        num_classes: int = 10,
        width: int = 64,
        num_blocks: int = 6,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if min(in_channels, num_classes, width, num_blocks, lstm_hidden, lstm_layers) <= 0:
            raise ValueError("channel, class, width, block, and LSTM dimensions must be positive")
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.backbone = nn.Sequential(*(SEResidualBlock(width) for _ in range(num_blocks)))
        self.spatial_pool = nn.AdaptiveAvgPool2d(1)
        self.sequence = nn.LSTM(
            input_size=width,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        sequence_dim = lstm_hidden * 2
        self.temporal_score = nn.Linear(sequence_dim, 1)
        self.per_step_classifier = nn.Linear(sequence_dim, num_classes)
        self.per_step_strength_head = nn.Linear(sequence_dim, 1)
        self.game_classifier = nn.Linear(sequence_dim, num_classes)
        self.game_strength_head = nn.Linear(sequence_dim, 1)
        self.bag_score = nn.Linear(sequence_dim, 1)
        self.bag_classifier = nn.Linear(sequence_dim, num_classes)
        self.bag_strength_head = nn.Linear(sequence_dim, 1)

    def forward(self, x: Tensor) -> Dict[str, Tensor]:
        if x.ndim != 6:
            raise ValueError(
                "expected input (batch, bag, time, channels, height, width); "
                f"received {tuple(x.shape)}"
            )
        batch, bag_size, time_steps, channels, height, board_width = x.shape
        if min(batch, bag_size, time_steps, height, board_width) <= 0:
            raise ValueError("batch, bag, time, and spatial dimensions must be non-empty")
        if channels != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, received {channels}")
        if not x.is_floating_point():
            raise TypeError("input tensor must have a floating-point dtype")

        positions = x.reshape(batch * bag_size * time_steps, channels, height, board_width)
        encoded = self.spatial_pool(self.backbone(self.stem(positions))).flatten(1)
        encoded = encoded.reshape(batch * bag_size, time_steps, -1)
        sequence_features, _ = self.sequence(encoded)

        temporal_attention = torch.softmax(self.temporal_score(sequence_features).squeeze(-1), dim=-1)
        game_features = torch.sum(sequence_features * temporal_attention.unsqueeze(-1), dim=1)
        game_features = game_features.reshape(batch, bag_size, -1)
        bag_attention = torch.softmax(self.bag_score(game_features).squeeze(-1), dim=-1)
        bag_features = torch.sum(game_features * bag_attention.unsqueeze(-1), dim=1)

        return {
            "per_step_logits": self.per_step_classifier(sequence_features).reshape(
                batch, bag_size, time_steps, self.num_classes
            ),
            "per_step_strength": self.per_step_strength_head(sequence_features).reshape(
                batch, bag_size, time_steps, 1
            ),
            "temporal_attention": temporal_attention.reshape(batch, bag_size, time_steps),
            "game_logits": self.game_classifier(game_features),
            "game_strength": self.game_strength_head(game_features),
            "bag_logits": self.bag_classifier(bag_features),
            "bag_strength": self.bag_strength_head(bag_features),
            "bag_attention": bag_attention,
        }


def smoke_check() -> None:
    """Run a tiny synthetic forward pass without touching any dataset files."""
    torch.manual_seed(0)
    model = RatingNetBiLSTM(width=8, num_blocks=6, lstm_hidden=8, dropout=0.0)
    model.eval()
    synthetic = torch.randn(1, 2, 4, 6, 9, 9)
    with torch.inference_mode():
        output = model(synthetic)

    expected = {
        "per_step_logits": (1, 2, 4, 10),
        "per_step_strength": (1, 2, 4, 1),
        "temporal_attention": (1, 2, 4),
        "game_logits": (1, 2, 10),
        "game_strength": (1, 2, 1),
        "bag_logits": (1, 10),
        "bag_strength": (1, 1),
        "bag_attention": (1, 2),
    }
    assert output.keys() == expected.keys()
    for name, shape in expected.items():
        assert tuple(output[name].shape) == shape, (name, tuple(output[name].shape), shape)
        assert torch.isfinite(output[name]).all(), f"{name} contains a non-finite value"
    assert torch.allclose(output["temporal_attention"].sum(-1), torch.ones(1, 2))
    assert torch.allclose(output["bag_attention"].sum(-1), torch.ones(1))
    print("smoke PASS: T=4, bag_size=2; output shapes and finite values verified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run the synthetic shape/finite check")
    args = parser.parse_args()
    if not args.smoke:
        parser.error("only --smoke is supported; this module does not load data or train")
    smoke_check()


if __name__ == "__main__":
    main()
