"""Filter an NNGS CSV by original platform rank (SGF BR/WR), streaming.

Rule
----
The official ``rank`` column is NOT used for filtering. The platform rank is
read from ``sgf_content``: ``WR[...]`` when ``color`` is ``W``, ``BR[...]`` when
``color`` is ``B``. The raw value (stripped of surrounding whitespace, otherwise
unchanged, e.g. ``10k``, ``1d``) must be exactly one of:

    12k, 11k, 10k, 5k, 4k, 3k, 1k, 1d

Every other value is dropped, including 9k-6k, 2k, 2d, 3d and above, and any
row whose color is not B/W, whose SGF lacks the needed tag, or whose tag value
is empty.

Source of the 0.25 table: T-450 ``offset_table.txt`` (the tolerance/offset
table this filter output is meant to reproduce).

Outputs
-------
* ``nngs_tol025.csv``: kept rows, all original columns unchanged, with header.
* ``nngs_tol025_counts.json``: row/reason/rank counts, distinct kept players,
  and the sha256 of the output CSV.

Deterministic: single sequential pass, no randomness, no sampling.
"""

import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter

INPUT_CSV = r"<DATA_ROOT>\ext_t2\nngs_t450_full.csv"
OUTPUT_CSV = r"<WORKSPACE>\t1_work\t2_filter\nngs_tol025.csv"
OUTPUT_COUNTS = r"<WORKSPACE>\t1_work\t2_filter\nngs_tol025_counts.json"

KEEP_RANKS = frozenset({"12k", "11k", "10k", "5k", "4k", "3k", "1k", "1d"})

REASON_MISSING = "missing_or_unparseable_rank"
REASON_NOT_KEPT = "rank_not_kept"

TAG_RE = {
    "B": re.compile(r"BR\[([^\]]*)\]"),
    "W": re.compile(r"WR\[([^\]]*)\]"),
}


def _raise_field_limit() -> None:
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit = limit // 2


def platform_rank(color, sgf_content):
    """Return the raw platform rank string for the row, or None if unparseable."""
    if color is None or sgf_content is None:
        return None
    key = color.strip().upper()
    pattern = TAG_RE.get(key)
    if pattern is None:
        return None
    match = pattern.search(sgf_content)
    if match is None:
        return None
    value = match.group(1).strip()
    return value or None


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    _raise_field_limit()
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    input_rows = 0
    kept_rows = 0
    dropped_by_reason = Counter({REASON_MISSING: 0, REASON_NOT_KEPT: 0})
    kept_by_platform_rank = Counter()
    kept_by_official_rank = Counter()
    kept_players = set()

    with open(INPUT_CSV, "r", encoding="utf-8", newline="") as fin, \
         open(OUTPUT_CSV, "w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise SystemExit("input CSV has no header")
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            input_rows += 1
            rank = platform_rank(row.get("color"), row.get("sgf_content"))
            if rank is None:
                dropped_by_reason[REASON_MISSING] += 1
                continue
            if rank not in KEEP_RANKS:
                dropped_by_reason[REASON_NOT_KEPT] += 1
                continue

            writer.writerow(row)
            kept_rows += 1
            kept_by_platform_rank[rank] += 1
            kept_by_official_rank[(row.get("rank") or "").strip()] += 1
            kept_players.add(row.get("player_id"))

    counts = {
        "input_rows": input_rows,
        "kept_rows": kept_rows,
        "dropped_rows": input_rows - kept_rows,
        "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
        "kept_by_platform_rank": dict(sorted(kept_by_platform_rank.items())),
        "kept_by_official_rank": dict(sorted(kept_by_official_rank.items())),
        "kept_distinct_players": len(kept_players),
        "sha256_output_csv": sha256_of(OUTPUT_CSV),
    }

    with open(OUTPUT_COUNTS, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(counts, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
