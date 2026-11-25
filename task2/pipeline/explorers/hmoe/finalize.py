"""T-final-hmoe step 4: collect results into RESULT.json and RUN_MANIFEST.json.

    python finalize.py <results_dir>

Reads: phaseA_results.json, phase_results.json (train_hmoe.py), judge/<name>/ (score_t2.py outputs),
and writes RESULT.json and RUN_MANIFEST.json. Every number is copied from a file that exists in
results_dir; nothing is typed by hand. Judge CIs are paired bootstrap over the 1148 Fold 7 questions,
using each run's fold7_oof_probs.npy (out-of-fold ensemble probabilities written by the judge).
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"<WORKSPACE>\AICUP-2026-Go")
CACHE = Path(r"<WORKSPACE>\NOPE_AICUP\__3090_bundle\t2_g5_hsl_cache")
EXP_NEG_1 = float(np.exp(-1.0))
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]


def sha256(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def reward_of(probs, y):
    PAY = np.array([[1.0 if i == j else (EXP_NEG_1 if abs(i - j) == 1 else 0.0) for j in range(10)] for i in range(10)])
    pred = np.argmax(probs @ PAY.T, axis=1)
    d = np.abs(pred - y)
    return np.where(d == 0, 1.0, np.where(d == 1, EXP_NEG_1, 0.0))


def paired_ci(a, b, n=2000, seed=11):
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    R = Path(sys.argv[1])
    out = {}
    man = {"ticket": "T-final-hmoe", "machine": platform.platform(), "python": sys.version.split()[0]}
    man["inputs_sha256"] = {
        "pm_unified_game_cache_v2.npz": sha256(CACHE / "pm_unified_game_cache_v2.npz"),
        "pm_aligned_m6_cache_v3.npz": sha256(CACHE / "pm_aligned_m6_cache_v3.npz"),
        "pm_b28_blunder_kl_v1.npz": sha256(CACHE / "pm_b28_blunder_kl_v1.npz"),
        "shared/splits/t2_fold7_truth.json": sha256(REPO / "shared" / "splits" / "t2_fold7_truth.json"),
        "shared/t2_pool/RESNET-D4/fold7_ids.csv": sha256(REPO / "shared" / "t2_pool" / "RESNET-D4" / "fold7_ids.csv"),
        "shared/t2_pool/RESNET-D4/test_ids.csv": sha256(REPO / "shared" / "t2_pool" / "RESNET-D4" / "test_ids.csv"),
        "shared/T2_BASELINE.json": sha256(REPO / "shared" / "T2_BASELINE.json"),
    }
    A = json.loads((R / "phaseA_results.json").read_text(encoding="utf-8"))
    B = json.loads((R / "phase_results.json").read_text(encoding="utf-8"))
    out["phaseA_inner_val"] = A["phaseA_inner_val"]
    out["phaseB_fold7"] = B["phaseB_fold7"]
    chosen = A["phaseA_inner_val"]["chosen_method"]
    out["chosen_method"] = chosen
    out["selection_rule"] = "argmax inner-val (Fold 6 questions) official reward; Fold 7 not used for the choice"

    # judge runs (score_t2.py outputs)
    jd = R / "judge"
    judge = {}
    base_runs, plus_runs = {}, {}
    for d in sorted(jd.glob("*")):
        if not d.is_dir():
            continue
        rep = d / "ensemble_report.json"
        if not rep.exists():
            judge[d.name] = {"status": "missing ensemble_report.json (run incomplete or failed)"}
            continue
        r = json.loads(rep.read_text(encoding="utf-8"))
        row = next(m for m in r["methods"] if m["method"] == "caruana_geom_logpool")
        entry = {"mean": row["mean"], "sd": row["sd"], "fold_rewards": row["fold_rewards"], "n_contracts": r["n_contracts"]}
        sc = d / "score_t2.json"
        if sc.exists():
            s = json.loads(sc.read_text(encoding="utf-8"))
            entry.update(verdict=s.get("verdict"), delta_vs_shared_baseline=s.get("delta"), rule=s.get("rule"),
                         baseline_mean_shared=s.get("baseline_mean"), baseline_sd_shared=s.get("baseline_sd"))
            plus_runs[d.name] = d
        else:
            base_runs[d.name] = d
        if (d / "fold7_oof_probs.npy").exists():
            entry["fold7_oof_probs_sha256"] = sha256(d / "fold7_oof_probs.npy")
        judge[d.name] = entry
    out["judge"] = judge

    # within-pair paired comparison on Fold 7 questions (ensemble OOF probabilities of each run)
    truth = json.loads((REPO / "shared" / "splits" / "t2_fold7_truth.json").read_text(encoding="utf-8-sig"))
    ids = [r.strip() for r in (REPO / "shared" / "t2_pool" / "RESNET-D4" / "fold7_ids.csv").read_text(encoding="utf-8-sig").splitlines()[1:] if r.strip()]
    y = np.asarray([RANKS.index(truth[q]["rank"]) for q in ids])
    comps = {}
    for bname, bdir in base_runs.items():
        for pname, pdir in plus_runs.items():
            if not ((bdir / "fold7_oof_probs.npy").exists() and (pdir / "fold7_oof_probs.npy").exists()):
                continue
            rb = reward_of(np.load(bdir / "fold7_oof_probs.npy").astype(np.float64), y)
            rp = reward_of(np.load(pdir / "fold7_oof_probs.npy").astype(np.float64), y)
            md, ci = paired_ci(rp, rb)
            comps[f"{pname}_minus_{bname}"] = {"n_questions": int(len(y)), "mean_reward_base": float(rb.mean()),
                                              "mean_reward_plus1": float(rp.mean()), "delta": md, "ci95_bootstrap_questions": ci}
    out["ensemble_fold7_paired"] = comps
    out["fold_level_delta_per_run_pair"] = {}
    for pname in plus_runs:
        for bname in base_runs:
            if "fold_rewards" in judge.get(pname, {}) and "fold_rewards" in judge.get(bname, {}):
                fd = np.asarray(judge[pname]["fold_rewards"]) - np.asarray(judge[bname]["fold_rewards"])
                out["fold_level_delta_per_run_pair"][f"{pname}_minus_{bname}"] = {
                    "per_fold": fd.tolist(), "mean": float(fd.mean()), "sd": float(fd.std(ddof=1)) if len(fd) > 1 else None}

    (R / "RESULT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    man["contract_sha256"] = {p.name: sha256(p) for p in sorted((R / "contract").glob("*")) if p.is_file()} if (R / "contract").exists() else {}
    man["judge_runs"] = sorted(judge.keys())
    (R / "RUN_MANIFEST.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"chosen": chosen, "judge": {k: {kk: vv for kk, vv in v.items() if kk != "fold_rewards"} for k, v in judge.items()}, "comps": comps}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
