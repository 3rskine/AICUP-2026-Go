"""Score T2 contract(s) against the shared 81-contract master pool. This is the T2 judge for tickets.

    python tools/score_t2.py members/<ID>/results/T-012-perk-temp/contract            # add one contract
    python tools/score_t2.py dirA/contract dirB/contract --out members/<ID>/results/T-012-perk-temp/judge
    python tools/score_t2.py --baseline                                      # pool only (reproduce the baseline)

It runs the nested 5-fold GroupKFold Caruana judge (task2_rank_prediction/tools/pm_nested_ensemble_judge_v2.py)
on Fold 7 out-of-fold probabilities only, reads the fixed method `caruana_geom_logpool`, and compares
it with shared/T2_BASELINE.json.

Default PASS rule (a ticket may set a stricter one): delta >= +0.003 AND delta > baseline fold SD.
Takes about 10-40 minutes on CPU. Never reads Fold 8 or Fold 9.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGE = ROOT / "task2_rank_prediction" / "tools" / "pm_nested_ensemble_judge_v2.py"
METHOD = "caruana_geom_logpool"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("contracts", nargs="*", type=Path)
    ap.add_argument("--baseline", action="store_true", help="score the shared pool alone")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    a = ap.parse_args()
    if not a.contracts and not a.baseline:
        sys.exit("give contract folder(s), or --baseline")

    sys.path.insert(0, str(ROOT / "tools"))
    from check_contract import check
    for c in a.contracts:
        errs = check(c)
        if errs:
            sys.exit(f"{c}: " + "; ".join(errs) + "\nfix it first (python tools/check_contract.py)")

    tmp = Path(tempfile.mkdtemp(prefix="goteam_judge_"))
    extra = tmp / "new"
    extra.mkdir()
    for c in a.contracts:
        meta = json.loads((c / "contract.json").read_text(encoding="utf-8"))
        name = str(meta.get("model_id") or c.parent.name).upper()
        if (ROOT / "shared" / "t2_pool" / name).exists():
            sys.exit(f"model_id {name} already exists in the pool: pick a new model_id")
        shutil.copytree(c, extra / name)

    out = a.out or (tmp / "judge")
    # The Caruana bootstrap depends on contract order, so the pool is always loaded in the frozen master
    # order (shared/t2_pool/POOL_ORDER.json) and new contracts are appended after it, sorted by name.
    pool = ROOT / "shared" / "t2_pool"
    order = [str(pool / n) for n in json.loads((pool / "POOL_ORDER.json").read_text(encoding="utf-8"))]
    order += [str(p) for p in sorted(extra.iterdir())]
    runner = tmp / "run_judge.py"
    runner.write_text(
        "import sys, json\nfrom pathlib import Path\n"
        f"sys.path.insert(0, {str(JUDGE.parent)!r})\n"
        "import pm_nested_ensemble_judge_v2 as jv\n"
        f"sys.path.insert(0, {str(ROOT / 'tools')!r})\n"
        "from stable_groupkfold import StableGroupKFold\n"
        "jv.GroupKFold = StableGroupKFold  # identical folds on any scikit-learn version\n"
        f"ORDER = [Path(p) for p in {order!r}]\n"
        "jv.collect_contract_dirs = lambda roots, without_katago=False: "
        "[p for p in ORDER if not (without_katago and jv._is_katago_contract(p))]\n"
        f"sys.argv = ['judge', '--out', {str(out)!r}, '--workers', {str(a.workers)!r}]\n"
        "jv.main()\n", encoding="utf-8")
    env = dict(os.environ,
               AICUP_HSL_DIR=str(tmp / "_none"),
               AICUP_FOLD7_Q=str(ROOT / "shared" / "splits" / "t2_fold7_questions_slim.json"),
               AICUP_FOLD7_TRUTH=str(ROOT / "shared" / "splits" / "t2_fold7_truth.json"),
               AICUP_T2_OFFICIAL_DIR=str(ROOT / "shared" / "splits" / "t2_test"))
    print(f"judging {len(order)} contracts ({len(order) - 81} new); 10-40 min on CPU", flush=True)
    r = subprocess.run([sys.executable, str(runner)], env=env)
    if r.returncode != 0:
        sys.exit(f"judge failed (exit {r.returncode})")

    rep = json.loads((out / "ensemble_report.json").read_text(encoding="utf-8"))
    row = next(m for m in rep["methods"] if m["method"] == METHOD)
    res = {"n_contracts": rep["n_contracts"], "method": METHOD, "mean": row["mean"], "sd": row["sd"],
           "fold_rewards": row["fold_rewards"], "added": [p.name for p in extra.iterdir()]}
    base_f = ROOT / "shared" / "T2_BASELINE.json"
    if a.baseline:
        print(json.dumps(res, indent=2))
        return
    base = json.loads(base_f.read_text(encoding="utf-8"))
    d = res["mean"] - base["mean"]
    res.update(baseline_mean=base["mean"], baseline_sd=base["sd"], delta=d,
               verdict="PASS" if (d >= 0.003 and d > base["sd"]) else "NEGATIVE",
               rule="delta >= +0.003 AND delta > baseline fold SD")
    print(json.dumps(res, indent=2))
    if a.out:
        (a.out / "score_t2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
