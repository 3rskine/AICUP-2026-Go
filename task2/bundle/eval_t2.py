"""T2 fold-7 evaluation: D4 test-time augmentation, temperature scaling, stage-2 ensemble
weights and Bayes decoding over 10 ranks (0..9 = D,C,B,A,1D,2D,3D,4D,5D,6D).

CLI (fold 7 only; the model must already be trained, this script never trains):
    python eval_t2.py --model-name RESNET-E4 --ckpt PATH --data-dir DIR --holdout-fold 7 --out-dir DIR

--data-dir is the official shard root that contains cache_manifest.json; fold 7 is the
manifest part "tune_fold_7". Writes fold7_probs.npz and metrics.json into --out-dir.

Self-test (no disk, tiny random model):
    python eval_t2.py --selftest

Temperature: the CLI calls fit_temperature on log(TTA-averaged probabilities). Because the
TTA output is an average of softmaxes, log of it is a valid logit vector for scaling.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

NUM_CLASSES = 10
BOARD_SHAPE = (500, 19, 19)
HOLDOUT_PART = "tune_fold_7"
ADJ_REWARD = math.exp(-1.0)


# ---------------------------------------------------------------- D4 TTA
def d4_transforms(x: torch.Tensor) -> list[torch.Tensor]:
    """The 8 dihedral transforms of the last two (board) axes: rot90 k=0..3, with and without hflip."""
    outs = []
    for flip in (False, True):
        base = torch.flip(x, dims=[-1]) if flip else x
        for k in range(4):
            outs.append(torch.rot90(base, k, dims=(-2, -1)))
    return outs


@torch.no_grad()
def predict_proba_tta(model: nn.Module, x_batch, device, batch_size: int = 64) -> np.ndarray:
    """Average softmax over the 8 D4 transforms. x_batch: (N, 500, 19, 19) array-like. Returns (N, 10) float64."""
    was_training = model.training
    model.eval()
    n = len(x_batch)
    out = np.zeros((n, NUM_CLASSES), dtype=np.float64)
    for start in range(0, n, batch_size):
        xb = torch.as_tensor(np.asarray(x_batch[start:start + batch_size]), dtype=torch.float32, device=device)
        total = torch.zeros((xb.shape[0], NUM_CLASSES), dtype=torch.float64, device=device)
        for t in d4_transforms(xb):
            logits = model(t.contiguous())
            total += torch.softmax(logits.float(), dim=1).double()
        out[start:start + xb.shape[0]] = (total / 8.0).cpu().numpy()
    model.train(was_training)
    return out


# ---------------------------------------------------------------- temperature
def fit_temperature(logits, labels) -> float:
    """Single T > 0 minimising NLL of softmax(logits / T). Parametrised as T = exp(s) so T stays positive."""
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    s = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([s], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(s), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(s.detach()).item())


def apply_temperature(logits, T: float) -> np.ndarray:
    z = torch.as_tensor(np.asarray(logits), dtype=torch.float64)
    return torch.softmax(z / T, dim=1).numpy()


# ---------------------------------------------------------------- stage-2 ensemble
def fit_ensemble_weights(prob_list, labels) -> np.ndarray:
    """Non-negative weights summing to 1 minimising NLL of sum_m w_m p_m. w = softmax(theta)."""
    P = torch.stack([torch.as_tensor(np.asarray(p), dtype=torch.float64) for p in prob_list], dim=0)  # M,N,C
    y = torch.as_tensor(np.asarray(labels), dtype=torch.long)
    theta = torch.zeros(P.shape[0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
    rows = torch.arange(P.shape[1])

    def closure():
        opt.zero_grad()
        w = torch.softmax(theta, dim=0)
        mix = (w[:, None, None] * P).sum(dim=0)
        p_true = mix[rows, y].clamp_min(1e-12)
        loss = -torch.log(p_true).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return torch.softmax(theta.detach(), dim=0).numpy()


def ensemble_probs(prob_list, weights) -> np.ndarray:
    return sum(float(w) * np.asarray(p) for w, p in zip(weights, prob_list))


# ---------------------------------------------------------------- Bayes decoding
def reward(c: int, r: int) -> float:
    if c == r:
        return 1.0
    if abs(c - r) == 1:
        return ADJ_REWARD
    return 0.0


def reward_matrix() -> np.ndarray:
    """R[c, r] = reward(c, r)."""
    return np.array([[reward(c, r) for r in range(NUM_CLASSES)] for c in range(NUM_CLASSES)], dtype=np.float64)


def decode_bayes(probs) -> np.ndarray:
    """pred = argmax_c sum_r p_r * reward(c, r). probs (N, 10) -> (N,) int."""
    p = np.asarray(probs, dtype=np.float64)
    expected = p @ reward_matrix().T  # expected[n, c] = sum_r p[n, r] * R[c, r]
    return np.argmax(expected, axis=1).astype(np.int64)


# ---------------------------------------------------------------- metrics
def compute_metrics(probs, labels) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    bayes = decode_bayes(probs)
    exact = np.argmax(probs, axis=1)
    R = reward_matrix()
    return {
        "n": int(y.size),
        "accuracy_bayes": float(np.mean(bayes == y)),
        "accuracy_exact": float(np.mean(exact == y)),
        "mean_reward": float(np.mean(R[bayes, y])),
        "nll": float(-np.mean(np.log(np.clip(probs[np.arange(y.size), y], 1e-12, None)))),
    }


# ---------------------------------------------------------------- data (fold 7)
class _ShardView:
    """Lazy view over uint8 (count, 500, 19, 19) .npy shards; supports len() and slice indexing."""

    def __init__(self, paths: list[Path]):
        self.arrs = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
        for a in self.arrs:
            if a.dtype != np.uint8 or a.shape[1:] != BOARD_SHAPE:
                raise ValueError(f"unexpected shard dtype/shape {a.dtype} {a.shape}")
        self.ends = np.cumsum([a.shape[0] for a in self.arrs]).astype(np.int64)
        self.n = int(self.ends[-1]) if self.arrs else 0

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, sl: slice) -> np.ndarray:
        idx = range(*sl.indices(self.n))
        out = np.empty((len(idx),) + BOARD_SHAPE, dtype=np.uint8)
        for j, i in enumerate(idx):
            s = int(np.searchsorted(self.ends, i, side="right"))
            base = 0 if s == 0 else int(self.ends[s - 1])
            out[j] = self.arrs[s][i - base]
        return out


def _meta_labels(meta_path: Path) -> np.ndarray:
    with meta_path.open("r", encoding="utf-8") as f:
        return np.asarray([int(json.loads(line)["label"]) for line in f if line.strip()], dtype=np.int64)


def load_fold7(data_dir: Path):
    """Fold-7 boards (lazy uint8 view) and int labels from the official shard cache.

    Reuses train_t2.read_meta_labels / meta_name_for when train_t2 is importable; otherwise
    falls back to the same logic inline. Needs cache_manifest.json with manifest["shards"]["tune_fold_7"].
    """
    try:
        from train_t2 import meta_name_for, read_meta_labels  # noqa: F401
    except Exception:
        meta_name_for = None
        read_meta_labels = _meta_labels

    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "cache_manifest.json").read_text(encoding="utf-8"))
    shards = manifest["shards"][HOLDOUT_PART]["shards"]
    x_paths, labels = [], []
    for sh in shards:
        feat = sh["features"]
        x_paths.append(data_dir / HOLDOUT_PART / feat)
        meta = data_dir / HOLDOUT_PART / (meta_name_for(sh) if meta_name_for else feat[:-len("_x.npy")] + "_meta.jsonl")
        labels.append(read_meta_labels(meta))
    X = _ShardView(x_paths)
    y = np.concatenate(labels) if labels else np.zeros(0, dtype=np.int64)
    if y.shape[0] != len(X):
        raise AssertionError(f"fold 7 labels {y.shape[0]} != boards {len(X)}")
    return X, y


# ---------------------------------------------------------------- CLI
def load_model(name: str, ckpt: Path, device) -> nn.Module:
    from models.registry import build_model
    model = build_model(name)
    obj = torch.load(ckpt, map_location="cpu", weights_only=True)
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    model.load_state_dict(state)
    return model.to(device)


def run_cli(args) -> int:
    if args.holdout_fold != 7:
        raise SystemExit("eval_t2.py evaluates fold 7 only (--holdout-fold 7)")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.model_name, Path(args.ckpt), device)
    X, y = load_fold7(Path(args.data_dir))
    print(f"fold 7: {len(X)} boards on {device}", flush=True)

    probs_raw = predict_proba_tta(model, X, device, batch_size=args.batch_size)
    logits = np.log(np.clip(probs_raw, 1e-12, None))
    T = fit_temperature(logits, y)
    probs = apply_temperature(logits, T)

    metrics_raw = compute_metrics(probs_raw, y)
    metrics = compute_metrics(probs, y)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "fold7_probs.npz", probs=probs, logits=logits, labels=y,
             temperature=np.float64(T), probs_uncalibrated=probs_raw)
    result = {
        "model_name": args.model_name,
        "holdout_fold": 7,
        "temperature": T,
        "tta": "D4 x8 (rot90 k=0..3, with/without hflip), softmax averaged",
        "uncalibrated": metrics_raw,
        "calibrated": metrics,
        "accuracy_bayes": metrics["accuracy_bayes"],
        "accuracy_exact": metrics["accuracy_exact"],
        "mean_reward": metrics["mean_reward"],
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return 0


# ---------------------------------------------------------------- self-test
class _TinyNet(nn.Module):
    """Non-D4-invariant toy model: (B, 500, 19, 19) -> (B, 10) logits."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(500, 8, kernel_size=3, padding=1)
        self.fc = nn.Linear(8 * 19 * 19, NUM_CLASSES)

    def forward(self, x):
        h = torch.relu(self.conv(x))
        return self.fc(h.flatten(1))


def selftest() -> int:
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    model = _TinyNet().eval()
    X = (rng.random((6, *BOARD_SHAPE)) < 0.3).astype(np.uint8)
    probs = predict_proba_tta(model, X, torch.device("cpu"), batch_size=4)
    check("TTA rows sum to 1", np.allclose(probs.sum(axis=1), 1.0, atol=1e-6),
          f"max|sum-1|={np.abs(probs.sum(axis=1) - 1).max():.2e}")
    check("TTA shape (N,10)", probs.shape == (6, NUM_CLASSES), str(probs.shape))

    board = (rng.random(BOARD_SHAPE) < 0.4).astype(np.float32)
    outs = [t.numpy() for t in d4_transforms(torch.from_numpy(board))]
    distinct = all(not np.array_equal(outs[i], outs[j]) for i in range(8) for j in range(i + 1, 8))
    check("D4 gives 8 distinct orientations", distinct and len(outs) == 8)
    rot4 = torch.rot90(torch.from_numpy(board), 4, dims=(-2, -1)).numpy()
    check("rot90 k=4 is identity", np.array_equal(rot4, board))

    N, T0 = 20000, 1.7
    L = rng.normal(size=(N, NUM_CLASSES)) * 3.0
    p_true = apply_temperature(L, T0)
    cum = np.cumsum(p_true, axis=1)
    y = np.minimum((cum < rng.random((N, 1))).sum(axis=1), NUM_CLASSES - 1)
    T_fit = fit_temperature(L, y)
    check("temperature recovers known scale", abs(T_fit - T0) / T0 < 0.05,
          f"true={T0} fit={T_fit:.4f}")

    R = 100
    P = rng.dirichlet(np.ones(NUM_CLASSES) * 0.5, size=R)
    fast = decode_bayes(P)
    slow = []
    for row in P:
        scores = [sum(row[r] * reward(c, r) for r in range(NUM_CLASSES)) for c in range(NUM_CLASSES)]
        slow.append(int(np.argmax(scores)))
    check("decode_bayes matches brute force (100 rows)", np.array_equal(fast, np.array(slow)),
          f"mismatches={int(np.sum(fast != np.array(slow)))}")

    w = fit_ensemble_weights([p_true, apply_temperature(L, 1.0)], y)
    check("ensemble weights >=0 and sum to 1", np.all(w >= 0) and abs(w.sum() - 1) < 1e-9, str(np.round(w, 4)))

    print("SELFTEST", "PASSED" if ok else "FAILED")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model-name", default="RESNET-E4")
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--holdout-fold", type=int, default=7)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    missing = [k for k in ("ckpt", "data_dir", "out_dir") if getattr(args, k) is None]
    if missing:
        ap.error("missing required: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
