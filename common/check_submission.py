#!/usr/bin/env python3
"""Validation utility for Task 1 and Task 2 competition submission CSVs.

Supports two modes:
  --mode smoke (default): Historical/smoke validation. Permits 800 or 1600 rows for T1,
                          and skips strict reference checks if official IDs are not present.
  --mode delivery: Strict final delivery verification. Requires exact 1600 rows for T1 (v2),
                   exact 800 rows for T2, verifies against official test/candidate IDs,
                   diagnoses missing/extra/swapped IDs, and outputs SHA-256 and digest info.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

T1_HEADERS = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]
T2_HEADERS = ["question_id", "pred_rank"]

VALID_RANKS = {"D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"}

# Regex for invalid repeated prefixes such as 'pub_pub_q_' or 'priv_priv_q_'
REPEATED_PREFIX_PAT = re.compile(r"^(pub_|priv_|pub2_|priv2_){2,}")


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_official_t2_ids(ref_dir: Path | None = None) -> list[str]:
    """Read the 800 official T2 test question IDs from shared/splits/t2_test or custom ref_dir."""
    t2_test_dir = ref_dir or (ROOT / "shared" / "splits" / "t2_test")
    ids = []
    for name in ("rank_prediction_test_public.csv", "rank_prediction_test_private.csv"):
        path = t2_test_dir / name
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            ids.extend(row["question_id"].strip() for row in csv.DictReader(f) if row.get("question_id"))
    return ids


def get_official_t1_reference(ref_dir: Path | None = None) -> tuple[set[str], dict[str, set[str]]] | None:
    """Read official T1 test question IDs and candidate pools if available.
    
    Returns (expected_qids, candidates_by_split) or None if reference files not found.
    """
    search_dirs = []
    if ref_dir:
        search_dirs.append(ref_dir)
    env_dir = os.environ.get("AICUP_T1_OFFICIAL_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    data_env = os.environ.get("AICUP_DATA_DIR")
    if data_env:
        search_dirs.append(Path(data_env) / "official_tests" / "task1")
        search_dirs.append(Path(data_env) / "official_tests" / "task1_v2" / "tests")

    splits_info = (
        ("pub_q_", "player_identification_test_public.csv", "player_identification_candidates_public.csv"),
        ("priv_q_", "player_identification_test_private.csv", "player_identification_candidates_private.csv"),
        ("pub2_q_", "player_identification_test2_public.csv", "player_identification_candidates2_public.csv"),
        ("priv2_q_", "player_identification_test2_private.csv", "player_identification_candidates2_private.csv"),
    )

    for base in search_dirs:
        if not base.is_dir():
            continue
        all_present = True
        for _, test_name, cand_name in splits_info:
            if not (base / test_name).is_file() or not (base / cand_name).is_file():
                all_present = False
                break
        if all_present:
            qids: set[str] = set()
            cands_by_prefix: dict[str, set[str]] = {}
            for prefix, test_name, cand_name in splits_info:
                with (base / test_name).open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("question_id"):
                            qids.add(row["question_id"].strip())
                cand_set: set[str] = set()
                with (base / cand_name).open("r", encoding="utf-8-sig", newline="") as f:
                    for row in csv.DictReader(f):
                        if row.get("candidate_id"):
                            cand_set.add(row["candidate_id"].strip())
                cands_by_prefix[prefix] = cand_set
            return qids, cands_by_prefix

    return None


def check_submission(
    csv_path: Path,
    task: str,
    *,
    mode: str = "smoke",
    ref_dir: Path | None = None,
    with_summary: bool = False,
) -> list[str] | tuple[list[str], dict]:
    """Validate a submission CSV.
    
    If with_summary is True, returns (errors_list, summary_dict).
    Otherwise returns errors_list for backward compatibility.
    """
    errors: list[str] = []
    summary: dict = {
        "file": str(csv_path),
        "task": task.lower(),
        "mode": mode,
        "row_count": 0,
        "sha256": None,
        "status": "FAIL",
    }

    if not csv_path.is_file():
        errs = [f"File not found: {csv_path}"]
        return (errs, summary) if with_summary else errs

    summary["sha256"] = sha256_file(csv_path)

    raw = csv_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("File contains UTF-8 BOM; must be plain UTF-8 without BOM")
    if b"\r" in raw:
        errors.append("File contains CRLF or CR line endings; must be LF only")

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        errs = [f"Invalid UTF-8 encoding: {exc}"]
        return (errs, summary) if with_summary else errs

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        errs = ["File is empty"]
        return (errs, summary) if with_summary else errs

    reader = csv.reader(lines)
    header = next(reader, None)

    task = task.lower()
    if task == "t1":
        if header != T1_HEADERS:
            errors.append(f"Invalid header for T1: expected {T1_HEADERS}, got {header}")
        if mode == "delivery":
            expected_rows = 1600
        else:
            expected_rows = 1600 if len(lines) - 1 > 800 else 800
    elif task == "t2":
        if header != T2_HEADERS:
            errors.append(f"Invalid header for T2: expected {T2_HEADERS}, got {header}")
        expected_rows = 800
    else:
        errs = [f"Unknown task: {task}. Expected 't1' or 't2'."]
        return (errs, summary) if with_summary else errs

    actual_row_count = len(lines) - 1
    summary["row_count"] = actual_row_count

    if mode == "delivery":
        if actual_row_count != expected_rows:
            errors.append(
                f"[delivery mode] Exact {expected_rows} rows required for {task.upper()} final delivery, got {actual_row_count}"
            )
    else:
        if task == "t1" and actual_row_count not in (800, 1600):
            errors.append(f"Invalid row count: got {actual_row_count}, expected {expected_rows}")
        elif task == "t2" and actual_row_count != 800:
            errors.append(f"Invalid row count: got {actual_row_count}, expected {expected_rows}")

    seen_ids = set()
    qid_list = []
    rows_data = []

    for row_idx, row in enumerate(reader, start=2):
        if not row:
            continue
        qid = row[0].strip() if row else ""
        qid_list.append(qid)

        if task == "t1":
            if len(row) != 6:
                errors.append(f"Line {row_idx}: expected 6 columns, got {len(row)}")
                continue
            qid, *cands = [col.strip() for col in row]
            rows_data.append((qid, cands))
            if REPEATED_PREFIX_PAT.match(qid):
                errors.append(f"Line {row_idx}: detected duplicated prefix in question_id: '{qid}'")
            if qid in seen_ids:
                errors.append(f"Line {row_idx}: duplicate question_id: '{qid}'")
            seen_ids.add(qid)

            if len(set(cands)) != 5:
                errors.append(f"Line {row_idx}: duplicate candidates in top-5 for question_id '{qid}': {cands}")
            for cid in cands:
                if REPEATED_PREFIX_PAT.match(cid):
                    errors.append(f"Line {row_idx}: detected duplicated prefix in candidate_id: '{cid}'")

        elif task == "t2":
            if len(row) != 2:
                errors.append(f"Line {row_idx}: expected 2 columns, got {len(row)}")
                continue
            qid, pred_rank = [col.strip() for col in row]
            rows_data.append((qid, pred_rank))
            if REPEATED_PREFIX_PAT.match(qid):
                errors.append(f"Line {row_idx}: detected duplicated prefix in question_id: '{qid}'")
            if qid in seen_ids:
                errors.append(f"Line {row_idx}: duplicate question_id: '{qid}'")
            seen_ids.add(qid)

            if pred_rank not in VALID_RANKS:
                errors.append(f"Line {row_idx}: invalid rank '{pred_rank}' for question_id '{qid}'. Valid ranks: {sorted(VALID_RANKS)}")

    # Reference check for T2
    if task == "t2":
        official_ids = get_official_t2_ids(ref_dir)
        if official_ids:
            expected_set = set(official_ids)
            if expected_set != seen_ids:
                missing = expected_set - seen_ids
                extra = seen_ids - expected_set
                if missing:
                    errors.append(f"Missing {len(missing)} official question IDs (e.g. {sorted(missing)[:3]})")
                if extra:
                    errors.append(f"Extra unknown question IDs (e.g. {sorted(extra)[:3]})")
                if len(missing) == len(extra) and missing and extra:
                    errors.append(f"Detected {len(missing)} swapped/altered question IDs")
        else:
            if mode == "delivery":
                errors.append("[delivery mode] Official T2 question reference IDs not found; verification pending reference data.")

    # Reference check for T1
    if task == "t1":
        t1_ref = get_official_t1_reference(ref_dir)
        if t1_ref:
            expected_qids, cands_map = t1_ref
            if expected_qids != seen_ids:
                missing = expected_qids - seen_ids
                extra = seen_ids - expected_qids
                if missing:
                    errors.append(f"Missing {len(missing)} official T1 question IDs (e.g. {sorted(missing)[:3]})")
                if extra:
                    errors.append(f"Extra unknown T1 question IDs (e.g. {sorted(extra)[:3]})")
            # Candidate pool pool-mixing verification
            for qid, cands in rows_data:
                matched_prefix = next((pfx for pfx in cands_map if qid.startswith(pfx)), None)
                if matched_prefix:
                    allowed_pool = cands_map[matched_prefix]
                    invalid_cands = set(cands) - allowed_pool
                    if invalid_cands:
                        errors.append(f"Question '{qid}' top-5 contains candidates outside permitted pool: {sorted(invalid_cands)}")
        else:
            if mode == "delivery":
                errors.append("[delivery mode] Official T1 reference dataset not found; verification pending reference data.")

    summary["status"] = "PASS" if not errors else "FAIL"
    return (errors, summary) if with_summary else errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="Path to submission CSV")
    parser.add_argument("--task", required=True, choices=["t1", "t2"], help="Task name ('t1' or 't2')")
    parser.add_argument(
        "--mode",
        choices=["smoke", "delivery"],
        default="smoke",
        help="Validation mode: 'smoke' (historical format check) or 'delivery' (strict final delivery verification)",
    )
    parser.add_argument("--ref-dir", type=Path, default=None, help="Optional directory containing reference test/split files")
    parser.add_argument("--json", action="store_true", help="Print summary JSON on completion")
    args = parser.parse_args(argv)

    errors, summary = check_submission(
        args.csv_path,
        args.task,
        mode=args.mode,
        ref_dir=args.ref_dir,
        with_summary=True,
    )

    if args.json:
        summary["errors"] = errors
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        if errors:
            print(f"FAIL [{args.mode}]: {args.csv_path} ({len(errors)} error(s)):")
            for err in errors:
                print(f"  - {err}")
        else:
            print(f"PASS [{args.mode}]: {args.csv_path} is valid.")
            print(f"  Task: {args.task.upper()} | Rows: {summary['row_count']} | SHA-256: {summary['sha256']}")

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
