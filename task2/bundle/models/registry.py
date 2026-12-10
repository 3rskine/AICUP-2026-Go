"""Model registry for train_t2.py.

MODELS maps a model name to a factory that builds a fresh nn.Module.
All paths are relative to the bundle root (the parent of this models/ folder).

Input formats (forward() signature each model takes; every tensor is float32 at the
train_t2 batch boundary):
- RESNET-E4:          forward(x)                 x (B, 500, 19, 19)          from uint8 shard cache
- E5-EGO-SERESNET:    forward(bits, sc)          bits (B, 6, 19, 19) uint16 bit patterns,
                                                  sc (B, 6, 3) scalars        from SGF (data_adapters)
- HSL-TRUNK-SETMIL:   forward(spatial, glob)     spatial (P, 4, 22, 19, 19), glob (P, 4, G)
                                                  P player sets of 4 games    from SGF (data_adapters)
- CNN-BILSTM:         forward(x)                 x (B, S, T, 6, 19, 19)      adapter is TODO
All return 10-class logits (B, 10).

SHARD_CACHE_COMPATIBLE lists the models fed from the uint8 shard cache.
SGF_MODELS lists the models fed from SGF text via data_adapters.py.
"""
from __future__ import annotations

import collections
import hashlib
import importlib.util
import sys
from pathlib import Path

import torch
from torch import nn

BUNDLE = Path(__file__).resolve().parent.parent
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))


def _load_file_module(name: str, rel_path: str):
    """Load a module from a bundle-relative .py file without running its __main__ block."""
    spec = importlib.util.spec_from_file_location(name, BUNDLE / rel_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {rel_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- RESNET-E4
def build_resnet_e4() -> nn.Module:
    # models/network.py: GoRankResNet, input (B, 500, 19, 19), output (B, 10).
    from models.network import GoRankResNet
    return GoRankResNet(in_channels=500, num_channels=256, num_blocks=20, num_classes=10)


# ------------------------------------------------------------ E5-EGO-SERESNET
class E5Stage1(nn.Module):
    """Stage-1 EgoSEResNetGame with the ego bit-unpacking of train_t2_ego_seresnet.py in front.

    forward(bits, sc): bits (B, T, 19, 19) uint16 bit patterns (15 planes), sc (B, T, 3) scalars.
    Unpacking is unpack_ego_planes() from the E5 source; the game net takes the 18-plane tensor
    (15 bit planes + 3 broadcast scalar planes) and the scalars again for its turn projection.

    TODO: the E5 two-stage model also has EgoSetAttentionMIL over game embeddings (stage 2). It
    is not wired here; this trains stage 1 only (10-class head on EgoSEResNetGame).
    """

    def __init__(self, e5_mod, game: nn.Module):
        super().__init__()
        self._unpack = e5_mod.unpack_ego_planes  # plain function, not a submodule
        self.game = game

    def forward(self, bits: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        x = self._unpack(bits, sc)  # (B, T, 18, 19, 19)
        return self.game(x, sc)


def build_e5_ego_seresnet() -> nn.Module:
    # src_trainers/train_t2_ego_seresnet.py: EgoSEResNetGame (stage-1 game CNN, 10-class head).
    mod = _load_file_module("e5_ego_seresnet", "src_trainers/train_t2_ego_seresnet.py")
    return E5Stage1(mod, mod.EgoSEResNetGame(in_ch=18))


# --------------------------------------------------------- HSL-TRUNK-SETMIL
CHECKPOINT_REL = "checkpoints/b18c384nbt-humanv0.ckpt"
KATAGO_PY_REL = "katago_src/python"
CHECKPOINT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
HSL_INPUT_META_DIM = 192  # zeros passed as input_meta, copied from hsl_trunk_setmil/train.py make_batches


class SetMIL(nn.Module):
    """Copied from src_trainers/hsl_trunk_setmil/train.py (that file resolves its ROOT
    by searching for a path that does not exist in this bundle, so it cannot be imported)."""

    def __init__(self, dim: int = 384):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.rank = nn.Linear(dim, 10)

    def forward(self, x):  # players x games x channels
        w = self.attention(x).squeeze(-1).softmax(dim=1)
        return self.rank((x * w.unsqueeze(-1)).sum(dim=1))


class HSLTrunkSetMIL(nn.Module):
    """KataGo trunk (b18c384nbt-humanv0) plus SetMIL head over sets of 4 games per player.

    forward(spatial, glob): spatial (P, 4, 22, 19, 19), glob (P, 4, G) -> logits (P, 10).
    Same computation as make_batches in hsl_trunk_setmil/train.py: trunk per game, mean over the
    final-trunk activation (act_trunkfinal) spatial dims, reshape to (P, 4, 384), SetMIL.
    """

    def __init__(self, trunk: nn.Module, head: nn.Module):
        super().__init__()
        self.trunk = trunk
        self.head = head

    def forward(self, spatial: torch.Tensor, glob: torch.Tensor) -> torch.Tensor:
        p, k = spatial.shape[0], spatial.shape[1]
        x = spatial.reshape(p * k, *spatial.shape[2:])
        g = glob.reshape(p * k, glob.shape[-1])
        captured: list[torch.Tensor] = []
        hook = self.trunk.act_trunkfinal.register_forward_hook(lambda _m, _i, o: captured.append(o))
        try:
            self.trunk(x, g, input_meta=torch.zeros((p * k, HSL_INPUT_META_DIM), device=x.device),
                       extra_outputs=None)
        finally:
            hook.remove()
        emb = captured[0].float().mean(dim=(2, 3)).reshape(p, k, -1)
        return self.head(emb)


def build_hsl_trunk_setmil() -> nn.Module:
    ckpt = BUNDLE / CHECKPOINT_REL
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise RuntimeError(f"checkpoint SHA-256 mismatch: {ckpt}")
    katago = str(BUNDLE / KATAGO_PY_REL)
    if katago not in sys.path:
        sys.path.insert(0, katago)
    from model_pytorch import Model
    from load_model import load_model_state_dict

    torch.serialization.add_safe_globals([collections.defaultdict, float, set])
    # weights_only=False: torch 2.15 weights_only rejects the defaultdict in this checkpoint's config
    # (SETITEMS). The file is SHA-256 pinned above, so it is a trusted local file.
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    trunk = Model(raw["config"], 19)
    trunk.initialize()
    missing, unexpected = trunk.load_state_dict(load_model_state_dict(raw), strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch missing={missing} unexpected={unexpected}")
    del raw
    # Same freezing as the original hsl_trunk_setmil load_model: lower half of blocks, stem, global.
    for block in trunk.blocks[: len(trunk.blocks) // 2]:
        for p in block.parameters():
            p.requires_grad_(False)
    for p in trunk.conv_spatial.parameters():
        p.requires_grad_(False)
    for p in trunk.linear_global.parameters():
        p.requires_grad_(False)
    return HSLTrunkSetMIL(trunk, SetMIL(trunk.c_trunk))


# ----------------------------------------------------------------- CNN-BILSTM
class CNNBiLSTMBag(nn.Module):
    """RatingNetBiLSTM returning only the bag-level 10-class logits.

    forward(x): x (B, S, T, C, H, W) float -> (B, 10).
    """

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)["bag_logits"]


def build_cnn_bilstm() -> nn.Module:
    # models/ratingnet_bilstm.py: RatingNetBiLSTM.
    # TODO: the SGF -> (bag, time, 6, 19, 19) adapter is not written (see data_adapters.py).
    from models.ratingnet_bilstm import RatingNetBiLSTM
    return CNNBiLSTMBag(RatingNetBiLSTM(in_channels=6, num_classes=10))


MODELS = {
    "RESNET-E4": build_resnet_e4,
    "E5-EGO-SERESNET": build_e5_ego_seresnet,
    "HSL-TRUNK-SETMIL": build_hsl_trunk_setmil,
    "CNN-BILSTM": build_cnn_bilstm,
}

SHARD_CACHE_COMPATIBLE = {"RESNET-E4"}
SGF_MODELS = {"E5-EGO-SERESNET", "HSL-TRUNK-SETMIL", "CNN-BILSTM"}


def build_model(name: str) -> nn.Module:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]()
