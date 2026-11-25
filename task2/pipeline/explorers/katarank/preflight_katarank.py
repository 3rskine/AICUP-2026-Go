"""T-final-katarank preflight (inference only, no training, no backprop).

    python -I members/3rskine/code/T-final-katarank/preflight_katarank.py \
        --katarank-dir <clone>/KataRank --results-dir <results dir> --device cuda \
        --katago-candidates <katago.exe> [<katago.exe> ...]

What it does, in order:
  1. Pins the KataRank clone: git commit, license, README and checkpoint sha256.
  2. Checks whether any candidate KataGo binary supports the custom `batch_analysis`
     subcommand. KataRank's engine (src/katarank/engine.py, katago_setup.py) needs it to
     produce KAB2 features; every inference path (CLI, REST, Python API) goes through it.
  3. Loads the Full and Lite checkpoints with torch.load(weights_only=True), checks the
     config, the 29-class output shape and the row sums on a tiny synthetic input.
  4. Benchmarks model-only forward passes on synthetic packed games (random features).
     These numbers are NOT rank accuracy and do not include KataGo analysis time.
  5. Writes RUN_MANIFEST.json and RESULT.json. The verdict is BLOCKED when no candidate
     binary has batch_analysis, which is the case for this run.

It never opens an official T2 game, label or split file, and never touches Fold 8 or Fold 9.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

TICKET = "T-final-katarank"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], timeout: float = 30.0) -> tuple[int | None, str]:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.returncode, (r.stdout + r.stderr)
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, repr(e)


def probe_binary(path: Path) -> dict:
    info: dict = {"path": str(path), "exists": path.exists()}
    if not path.exists():
        return info
    data = path.read_bytes()
    info["size_bytes"] = len(data)
    info["sha256"] = hashlib.sha256(data).hexdigest()
    info["contains_string_batch_analysis"] = b"batch_analysis" in data
    # Same probe as katarank.katago_setup.has_batch_analysis: stock KataGo answers
    # "Unknown subcommand". The output is read as text; nothing else is run.
    rc, out = run([str(path), "batch_analysis", "-help"], timeout=20)
    first = (out.strip().splitlines() or [""])[0][:200]
    info["probe_returncode"] = rc
    info["probe_first_line"] = first
    info["supports_batch_analysis"] = rc is not None and "unknown subcommand" not in out.lower() and bool(out.strip())
    return info


def git(repo: Path, *args: str) -> str:
    rc, out = run(["git", "-C", str(repo), *args], timeout=30)
    return out.strip() if rc == 0 else f"ERROR({rc})"


def nvidia_smi() -> str:
    rc, out = run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                   "--format=csv,noheader"], timeout=30)
    return out.strip() if rc == 0 else f"ERROR({rc})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--katarank-dir", type=Path, required=True)
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--games", type=int, default=64)
    ap.add_argument("--moves-per-game", type=int, default=200)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--katago-candidates", nargs="*", type=Path, default=[])
    a = ap.parse_args()
    t_start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    a.results_dir.mkdir(parents=True, exist_ok=True)
    kr = a.katarank_dir.resolve()

    # 1. Pin the clone and the published checkpoints.
    files = ["LICENSE", "README.md", "pyproject.toml", "nets/katarank/best.pt",
             "nets/katarank/training_report.json", "nets/katarank_lite/best_lite.pt",
             "nets/katarank_lite/training_report.json", "nets/katarank_mobile/best_lite.pt",
             "nets/katarank_mobile/training_report.json"]
    pins = {}
    for rel in files:
        p = kr / rel
        pins[rel] = {"bytes": p.stat().st_size, "sha256": sha256(p)} if p.exists() else "MISSING"
    license_head = (kr / "LICENSE").read_text(encoding="utf-8", errors="replace").splitlines()[0]
    repo_pin = {
        "origin": git(kr, "remote", "get-url", "origin"),
        "commit": git(kr, "rev-parse", "HEAD"),
        "commit_date": git(kr, "log", "-1", "--format=%cI"),
        "status_porcelain": git(kr, "status", "--porcelain") or "(clean)",
        "license_first_line": license_head,
    }
    print("[1] repo pin", json.dumps(repo_pin, ensure_ascii=False), flush=True)
    for rel, v in pins.items():
        print("[1] file", rel, v, flush=True)

    # 2. Is a KataGo binary with batch_analysis available?
    cands = list(a.katago_candidates)
    which = shutil.which("katago")
    if which:
        cands.append(Path(which))
    probes = [probe_binary(c) for c in cands]
    for pr in probes:
        print("[2] binary", json.dumps(pr, ensure_ascii=False), flush=True)
    fork_found = any(pr.get("supports_batch_analysis") for pr in probes)
    print(f"[2] any candidate supports batch_analysis: {fork_found}", flush=True)

    # 3. Load checkpoints (weights_only) and run a tiny CPU shape check.
    src = kr / "src"
    sys.path.insert(0, str(src))
    import torch
    from katarank.model import KataRankModel

    ckpts = {"full": kr / "nets/katarank/best.pt", "lite": kr / "nets/katarank_lite/best_lite.pt"}
    models: dict = {}
    model_info: dict = {}
    for name, path in ckpts.items():
        blob = torch.load(str(path), map_location="cpu", weights_only=True)
        cfg = blob["config"]
        n_params = int(sum(t.numel() for t in blob["model_state"].values()))
        m = KataRankModel.load(str(path), device="cpu").eval()
        models[name] = m
        g = torch.Generator().manual_seed(0)
        L = 40
        x = torch.rand(2 * L, cfg["input_dim"], generator=g)
        x[:, 7] = (torch.arange(2 * L) % 2).float()
        x[:, 8] = torch.cat([torch.arange(L), torch.arange(L)]).float()
        with torch.no_grad():
            out = m(x, [L, L])
        pb = out["rank_probs_b"]
        model_info[name] = {
            "file": str(path.relative_to(kr)).replace("\\", "/"),
            "top_keys": sorted(blob.keys()),
            "version": blob.get("version"),
            "type": blob.get("type"),
            "config": cfg,
            "n_params": n_params,
            "rank_label_anchor": blob.get("rank_label_anchor"),
            "output_rank_probs_shape_cpu_check": list(pb.shape),
            "output_rank_probs_rowsum_max_abs_err": float((pb.sum(-1) - 1).abs().max()),
            "output_b_rating_shape": list(out["b_rating"].shape),
        }
        print(f"[3] {name} {json.dumps(model_info[name], ensure_ascii=False)}", flush=True)

    # 4. Model-only, inference-only benchmark on synthetic packed games.
    dev_name = "cpu"
    bench: dict = {}
    if a.device.startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(a.device)
        dev_name = torch.cuda.get_device_name(dev)
    else:
        dev = torch.device("cpu")
    print(f"[4] bench device {dev} {dev_name}; smi before: {nvidia_smi()}", flush=True)
    for name, m in models.items():
        cfg = model_info[name]["config"]
        G, L = a.games, a.moves_per_game
        gen = torch.Generator().manual_seed(1)
        xs = []
        for _ in range(G):
            x = torch.rand(L, cfg["input_dim"], generator=gen)
            x[:, 7] = (torch.arange(L) % 2).float()
            x[:, 8] = torch.arange(L).float()
            xs.append(x)
        X = torch.cat(xs).to(dev)
        xlens = [L] * G
        mm = m.to(dev).eval()
        with torch.no_grad():
            for _ in range(2):
                mm(X, xlens)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            t0 = time.perf_counter()
            for _ in range(a.iters):
                out = mm(X, xlens)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = (time.perf_counter() - t0) / a.iters
        rec = {"games_per_batch": G, "moves_per_game": L, "iters": a.iters,
               "ms_per_batch": round(dt * 1000, 3), "games_per_s": round(G / dt, 1),
               "rank_probs_shape": list(out["rank_probs_b"].shape)}
        if dev.type == "cuda":
            rec["peak_allocated_MiB"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 1)
            rec["peak_reserved_MiB"] = round(torch.cuda.max_memory_reserved(dev) / 2**20, 1)
        bench[name] = rec
        print(f"[4] bench {name} {json.dumps(rec)}", flush=True)
        m.to("cpu")
        del X, out
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print(f"[4] smi after: {nvidia_smi()}", flush=True)

    # 5. Verdict and outputs.
    if not fork_found:
        verdict = "BLOCKED"
        reason = ("No candidate KataGo binary supports the custom `batch_analysis` subcommand. "
                  "KataRank's engine (src/katarank/engine.py, katago_setup.py) needs it to produce KAB2 "
                  "features for every inference path. The clone has no binary (src/katarank/bin/ holds only "
                  ".gitkeep). The fork binary is at ahillzhao-msn/KataGo releases and was NOT downloaded: "
                  "the user approved the clone and the published weights only.")
    else:
        verdict = "NOT_RUN"
        reason = "A batch_analysis binary exists, but this preflight does not run the KAB2 pipeline."

    result = {
        "ticket": TICKET,
        "verdict": verdict,
        "blocked_reason": reason if verdict == "BLOCKED" else None,
        "baseline": {"source": "shared/T2_BASELINE.json", "mean": 0.6715918212059344,
                     "sd": 0.014311619885111586, "rerun_in_this_session": False},
        "candidate": None,
        "single_model_reward": None,
        "ensemble_delta": None,
        "paired_se": None,
        "paired_ci95": None,
        "fold7_questions": 1148,
        "fold8_or_fold9_read": False,
        "runtime_s": round(time.perf_counter() - t_start, 2),
    }
    manifest = {
        "ticket": TICKET,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "script": {"path": str(Path(__file__).resolve()), "sha256": sha256(Path(__file__).resolve())},
        "python": {"executable": sys.executable, "version": platform.python_version(),
                   "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
                   "cuda_available": torch.cuda.is_available(), "bench_device": str(dev),
                   "bench_device_name": dev_name, "flags": "python -I"},
        "katarank_repo": repo_pin,
        "katarank_files": pins,
        "katago_binary_probes": probes,
        "models": model_info,
        "bench_model_only_synthetic": bench,
        "bench_note": ("Synthetic random features. Model forward time only. Excludes KataGo analysis, "
                       "which is the pipeline bottleneck and cannot run without the fork binary."),
        "external_downloads": [{"what": "KataRank git clone (depth 1)",
                                "url": "https://github.com/ahillzhao-msn/KataRank",
                                "commit": repo_pin["commit"], "license": "MIT"}],
        "not_downloaded": ["ahillzhao-msn/KataGo fork binary (batch_analysis); needs explicit user approval"],
        "data_read": [],
        "fold8_or_fold9_read": False,
        "verdict": verdict,
    }
    a.results_dir.mkdir(parents=True, exist_ok=True)
    (a.results_dir / "RESULT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (a.results_dir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[5] verdict {verdict}", flush=True)
    print(f"[5] wrote {a.results_dir / 'RESULT.json'}", flush=True)
    print(f"[5] wrote {a.results_dir / 'RUN_MANIFEST.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
