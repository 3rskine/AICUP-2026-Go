#!/usr/bin/env python3
"""Index official test-game hashes and remove matching Fox conversion rows.

Only SGF input columns are read from official test CSVs. Labels and answer
columns are deliberately ignored. The script uses one sequential worker.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DB_PATH = HERE / "official_hashes.sqlite"
T1_DIR = ROOT / "dispatch" / "UPLOAD_ME" / "t1_v2_tests" / "tests"
T2_DIRS = (
    ROOT / "data" / "official_tests" / "task2",
    Path(r"C:\Users\user\Desktop\AICUP-2026-Go\shared\splits\t2_test"),
)
CONV_DIR = HERE / "conv"
REPORT_PATH = ROOT / "dispatch" / "20261114_1609_X61_t53-fa1-test-hashes" / "REPORT.md"

sys.path.insert(0, str(HERE))
import fox_convert  # noqa: E402
import hash_index  # noqa: E402


def sgf_hash(raw: str) -> str:
    parsed = fox_convert.parse_sgf(raw.encode("utf-8"))
    moves = [
        (
            color,
            point,
            "pass" if point is None else f"{point[0]},{point[1]}",
        )
        for color, point in parsed["moves"]
    ]
    return hash_index.move_hash(moves)


def discover_test_files() -> list[Path]:
    files: list[Path] = []
    if T1_DIR.is_dir():
        files.extend(sorted(T1_DIR.glob("*.csv")))
    # Prefer the official T2 payload, which contains SGF inputs. The shared
    # split copies contain question IDs only and cannot provide game hashes.
    t2_dir = next(
        (folder for folder in T2_DIRS if any(folder.glob("rank_prediction_test_*.csv"))
         and any(_has_sgf_columns(p) for p in folder.glob("rank_prediction_test_*.csv"))),
        None,
    )
    if t2_dir is not None:
        files.extend(sorted(t2_dir.glob("rank_prediction_test_*.csv")))
    return [path for path in files if _has_sgf_columns(path)]


def _has_sgf_columns(path: Path) -> bool:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream), [])
        return any(name == "sgf_content" or name.startswith("sgf_") for name in header)
    except (OSError, UnicodeError, csv.Error):
        return False


def sgf_columns(fieldnames: Iterable[str]) -> list[str]:
    return [name for name in fieldnames if name == "sgf_content" or name.startswith("sgf_")]


def collect_hashes(files: list[Path]) -> tuple[set[str], list[dict[str, object]], int, float]:
    all_hashes: set[str] = set()
    reports: list[dict[str, object]] = []
    bad = 0
    games = 0
    started = time.perf_counter()
    for path in files:
        per_file: set[str] = set()
        count = 0
        failures = 0
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            fieldnames = next(reader, [])
            columns = [
                index for index, name in enumerate(fieldnames)
                if name == "sgf_content" or name.startswith("sgf_")
            ]
            for row in reader:
                for index in columns:
                    raw = row[index] if index < len(row) else ""
                    if not raw:
                        continue
                    count += 1
                    try:
                        per_file.add(sgf_hash(raw))
                    except Exception:
                        failures += 1
        games += count
        bad += failures
        all_hashes.update(per_file)
        reports.append({
            "path": str(path),
            "games_hashed": count - failures,
            "unique_hashes": len(per_file),
            "_hashes": per_file,
            "parse_failures": failures,
        })
    elapsed = time.perf_counter() - started
    return all_hashes, reports, bad, elapsed


def upsert_test_hashes(hashes: set[str]) -> tuple[int, int]:
    if not DB_PATH.is_file():
        raise FileNotFoundError(DB_PATH)
    with sqlite3.connect(str(DB_PATH)) as db:
        before = db.total_changes
        db.executemany(
            "INSERT INTO hashes(hash, source) VALUES (?, 'test') "
            "ON CONFLICT(hash) DO UPDATE SET source='test' "
            "WHERE hashes.source <> 'test'",
            ((digest,) for digest in hashes),
        )
        changed = db.total_changes - before
        db.commit()
        test_count = db.execute("SELECT COUNT(*) FROM hashes WHERE source='test'").fetchone()[0]
    return changed, test_count


def clean_conversions(test_hashes: set[str]) -> list[dict[str, object]]:
    reports: list[dict[str, object]] = []
    for path in sorted(CONV_DIR.glob("*.csv")):
        if path.name.startswith("clean_"):
            continue
        output = path.with_name(f"clean_{path.name}")
        rows = total = overlap = 0
        with path.open("r", encoding="utf-8-sig", newline="") as source, \
                output.open("w", encoding="utf-8", newline="") as target:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                continue
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                total += 1
                try:
                    digest = sgf_hash(row.get("sgf_content") or "")
                except Exception:
                    # Preserve unparseable source rows; they cannot be proven
                    # to match the official test set.
                    rows += 1
                    writer.writerow(row)
                    continue
                if digest in test_hashes:
                    overlap += 1
                    continue
                rows += 1
                writer.writerow(row)
        reports.append({
            "source": str(path),
            "clean": str(output),
            "fox_rows": total,
            "test_matches_dropped": overlap,
            "clean_rows": rows,
        })
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args()
    files = discover_test_files()
    if not files:
        raise RuntimeError("No official test CSVs with SGF input columns were found")

    hashes, file_reports, parse_failures, elapsed = collect_hashes(files)
    changed, indexed_test_hashes = upsert_test_hashes(hashes)
    # Every per-file digest has now been inserted or promoted into the test
    # source namespace. Keep the count explicit in the report (duplicates
    # across files are still reported as per-file inputs).
    for item in file_reports:
        item["indexed_as_test"] = len(item.pop("_hashes"))
    fox_reports = clean_conversions(hashes)
    throughput = sum(int(item["games_hashed"]) for item in file_reports) / elapsed if elapsed else 0.0

    status = "PASS" if not parse_failures else "PARTIAL"
    lines = [
        status,
        "# Fox official-test hash guard - Ticket #53",
        "",
        "## Official test SGF inputs",
        "",
        "Only SGF input fields were parsed; answer/label fields were not accessed. "
        "All parsing ran sequentially (one worker), with no CUDA or external lookups.",
        "",
        "| File | SGFs hashed | Unique hashes | Added/promoted as test | Parse failures |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in file_reports:
        lines.append(
            f"| `{item['path']}` | {item['games_hashed']} | {item['unique_hashes']} | "
            f"{item['indexed_as_test']} | {item['parse_failures']} |"
        )
    lines.extend([
        "",
        f"Total unique official test hashes: **{len(hashes)}**. Database rows inserted or promoted to `source='test'`: **{changed}**. "
        f"Total indexed `source='test'` hashes after update: **{indexed_test_hashes}**.",
        f"SGF parse throughput: **{throughput:.1f} games/s** over {elapsed:.2f} s; parse failures: **{parse_failures}**.",
        "",
        "## Fox conversion audit and clean copies",
        "",
        "| Source CSV | Fox rows | Test-hash rows dropped | Clean rows | Clean copy |",
        "|---|---:|---:|---:|---|",
    ])
    for item in fox_reports:
        lines.append(
            f"| `{item['source']}` | {item['fox_rows']} | {item['test_matches_dropped']} | "
            f"{item['clean_rows']} | `{item['clean']}` |"
        )
    lines.extend([
        "",
        "## Verification and limitations",
        "",
        f"- SQLite: `{DB_PATH}`; all collected test hashes were checked into the index with source `test`.",
        f"- T1 inputs: `{T1_DIR}`. T2 SGF payload selected from `{next((p.parent for p in files if p.name.startswith('rank_prediction_test_')), 'not found')}`.",
        "- `sample_submission_player_v2.csv` and shared T2 question-ID-only CSVs were not parsed because they contain no SGF inputs.",
        "- No `sim2_confirm*`, Fold 8/9 game data, external test-answer sources, uploads, or pushes were used.",
        "- The process ran at BelowNormal priority; CPU worker count: 1.",
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0 if status == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
