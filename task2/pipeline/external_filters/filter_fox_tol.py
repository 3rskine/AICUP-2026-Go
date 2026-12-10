#!/usr/bin/env python3
"""Filter Fox Go SGF files by original platform rank (tolerance 0.25 set).

Input : D:\\AICUP_FINAL\\fox_sgf_4060  (read-only; never written)
Layout: <root>/<folder_rank>/<subfolder_rank>/<game>.sgf  (folder names are
        only grouping labels; the rank used for filtering is read from the file).
Rank   : SGF header tag BR[...] (black). Each file holds one game and has no
         color column, so BR is used as the rank (assumption, see report).
Raw BR values seen in real files use Chinese suffixes, e.g. "5段", "1段",
"1级", "18级", "P3段". These are normalized to the keep-list format:
    N段 -> Nd    N级/N級 -> Nk    anything else (e.g. "P3段", empty) -> unparseable
Keep set (normalized, exact match): 6k 5k 4k 3k 2k 1d 2d 3d 5d.

Outputs (C:, not D:):
    C:\\Users\\<USER>\\Desktop\\t1_work\\t2_filter\\fox_kept_paths.txt
    C:\\Users\\<USER>\\Desktop\\t1_work\\t2_filter\\fox_tol025_counts.json

Streaming, deterministic (sorted walk), no sampling.
"""

import hashlib
import json
import os
import re
import sys

INPUT_ROOT = r"<DATA_ROOT>\fox_sgf_4060"
OUT_DIR = r"<WORKSPACE>\t1_work\t2_filter"
KEPT_PATHS_FILE = os.path.join(OUT_DIR, "fox_kept_paths.txt")
COUNTS_JSON = os.path.join(OUT_DIR, "fox_tol025_counts.json")

KEEP_RANKS = ["6k", "5k", "4k", "3k", "2k", "1d", "2d", "3d", "5d"]
KEEP_SET = set(KEEP_RANKS)

BR_RE = re.compile(r"\bBR\[([^\]]*)\]")
DAN_RE = re.compile(r"^(\d{1,2})段$")
KYU_RE = re.compile(r"^(\d{1,2})[级級]$")
ASCII_DAN_RE = re.compile(r"^(\d{1,2})[dD]$")
ASCII_KYU_RE = re.compile(r"^(\d{1,2})[kK]$")

# Read only the header region; SGF game info sits before the first move.
HEADER_BYTES = 64 * 1024


def normalize_rank(raw):
    """Return normalized rank like '5k' / '1d', or None if unparseable."""
    s = raw.strip()
    if not s:
        return None
    m = DAN_RE.match(s)
    if m:
        return m.group(1) + "d"
    m = KYU_RE.match(s)
    if m:
        return m.group(1) + "k"
    m = ASCII_DAN_RE.match(s)
    if m:
        return m.group(1) + "d"
    m = ASCII_KYU_RE.match(s)
    if m:
        return m.group(1) + "k"
    return None


def read_br(path):
    """Return (status, raw_value). status: ok | missing | unreadable."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(HEADER_BYTES)
    except OSError:
        return "unreadable", None
    text = head.decode("utf-8", errors="replace")
    m = BR_RE.search(text)
    if not m:
        return "missing", None
    return "ok", m.group(1)


def iter_sgf_files(root):
    """Deterministic streaming walk: sorted directories and file names."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if name.lower().endswith(".sgf"):
                yield os.path.join(dirpath, name)


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not os.path.isdir(INPUT_ROOT):
        print("input root not found: " + INPUT_ROOT, file=sys.stderr)
        return 1
    os.makedirs(OUT_DIR, exist_ok=True)

    input_files = 0
    kept_files = 0
    dropped_by_reason = {
        "rank_missing_BR": 0,
        "rank_unreadable_file": 0,
        "rank_unparseable": 0,
        "rank_not_in_keep_list": 0,
    }
    kept_by_platform_rank = {r: 0 for r in KEEP_RANKS}
    dropped_by_platform_rank = {}
    raw_value_counts = {}

    # Stream kept paths straight to disk; one path per line, LF endings.
    with open(KEPT_PATHS_FILE, "w", encoding="utf-8", newline="\n") as out:
        for path in iter_sgf_files(INPUT_ROOT):
            input_files += 1
            status, raw = read_br(path)
            if status == "unreadable":
                dropped_by_reason["rank_unreadable_file"] += 1
                continue
            if status == "missing":
                dropped_by_reason["rank_missing_BR"] += 1
                continue

            raw_key = raw.strip()
            raw_value_counts[raw_key] = raw_value_counts.get(raw_key, 0) + 1
            rank = normalize_rank(raw_key)
            if rank is None:
                dropped_by_reason["rank_unparseable"] += 1
                continue
            if rank not in KEEP_SET:
                dropped_by_reason["rank_not_in_keep_list"] += 1
                dropped_by_platform_rank[rank] = dropped_by_platform_rank.get(rank, 0) + 1
                continue

            out.write(path + "\n")
            kept_files += 1
            kept_by_platform_rank[rank] += 1

    kept_sha256 = sha256_of_file(KEPT_PATHS_FILE)

    counts = {
        "input_root": INPUT_ROOT,
        "rank_source": "SGF BR[...] (black); no color column in one-game-per-file SGF",
        "keep_ranks": KEEP_RANKS,
        "input_files": input_files,
        "kept_files": kept_files,
        "dropped_by_reason": dropped_by_reason,
        "kept_by_platform_rank": kept_by_platform_rank,
        "dropped_by_platform_rank": dict(sorted(dropped_by_platform_rank.items())),
        "raw_BR_value_counts": dict(sorted(raw_value_counts.items())),
        "kept_paths_file": KEPT_PATHS_FILE,
        "kept_paths_sha256": kept_sha256,
    }
    with open(COUNTS_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(counts, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    print("input_files=%d kept_files=%d sha256=%s" % (input_files, kept_files, kept_sha256))
    return 0


if __name__ == "__main__":
    sys.exit(main())
