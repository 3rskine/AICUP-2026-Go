"""Verify the supplied KataGo training checkpoint before safe loading."""
from __future__ import annotations

import argparse
import collections
import hashlib
from pathlib import Path

import torch

EXPECTED_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
DEFAULT_CHECKPOINT = Path(
    r"C:\Users\user\Desktop\NOPE_AICUP\data\katago\b18c384nbt-humanv0.ckpt"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    path = args.checkpoint
    if not path.is_file():
        raise SystemExit(f"checkpoint_missing={path}")

    actual = sha256(path)
    print(f"checkpoint={path}")
    print(f"size_bytes={path.stat().st_size}")
    print(f"sha256={actual}")
    if actual != EXPECTED_SHA256:
        raise SystemExit("checkpoint_sha256_mismatch; refusing to load")

    # These are plain container/scalar types identified by the weights-only
    # unpickler. Never disable weights_only or allowlist project code.
    torch.serialization.add_safe_globals([collections.defaultdict, float, set])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model"), dict):
        raise SystemExit("unexpected_checkpoint_structure")
    config = checkpoint.get("config", {})
    print(f"safe_load=PASS weights_only=True map_location=cpu")
    print(f"top_level_keys={','.join(checkpoint.keys())}")
    print(f"model_tensor_entries={len(checkpoint['model'])}")
    print(f"config_version={config.get('version', 'unknown')}")
    print(f"config_trunk_num_channels={config.get('trunk_num_channels', 'unknown')}")


if __name__ == "__main__":
    main()
