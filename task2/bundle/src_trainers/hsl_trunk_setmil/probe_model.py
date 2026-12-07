from __future__ import annotations

import collections
import hashlib
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / "members/3rskine/data/T-010-t2-hsl-finetune/katago_src/python"
CHECKPOINT = Path(r"C:\Users\user\Desktop\NOPE_AICUP\data\katago\b18c384nbt-humanv0.ckpt")
EXPECTED = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"

torch.set_num_threads(4)
sys.path.insert(0, str(SOURCE))
from model_pytorch import Model  # noqa: E402
from load_model import load_model_state_dict  # noqa: E402

def main():
    h = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    print(f"checkpoint_sha256={h}", flush=True)
    if h != EXPECTED:
        raise RuntimeError("checkpoint hash mismatch")
    torch.serialization.add_safe_globals([collections.defaultdict, float, set])
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = Model(ckpt["config"], 19)
    model.initialize()
    missing, unexpected = model.load_state_dict(load_model_state_dict(ckpt), strict=False)
    print(f"load_missing={len(missing)} load_unexpected={len(unexpected)}", flush=True)
    if missing or unexpected:
        raise RuntimeError("checkpoint model state does not match source")
    del ckpt
    device = torch.device("cuda")
    model.to(device).eval()
    spatial = torch.zeros((1, 22, 19, 19), device=device, dtype=torch.float32)
    spatial[:, 0] = 1
    global_input = torch.zeros((1, 19), device=device, dtype=torch.float32)
    meta_input = torch.zeros((1, 192), device=device, dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        extra = __import__("model_pytorch").ExtraOutputs(["trunkfinal"])
        model(spatial, global_input, input_meta=meta_input, extra_outputs=extra)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(f"forward_seconds={elapsed:.3f}")
    print(f"trunk_shape={tuple(extra.returned['trunkfinal'].shape)}")
    print(f"peak_allocated_mib={torch.cuda.max_memory_allocated()/2**20:.1f}")
    print(f"peak_reserved_mib={torch.cuda.max_memory_reserved()/2**20:.1f}")
    print(f"gpu_total_mib={torch.cuda.get_device_properties(0).total_memory/2**20:.0f}")

if __name__ == "__main__":
    main()
