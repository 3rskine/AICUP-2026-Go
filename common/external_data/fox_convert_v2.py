#!/usr/bin/env python3
"""Convert a uniformly sampled set of Fox SGFs to the AICUP training CSV shape."""

from __future__ import annotations

import argparse
import csv
import gzip
import glob
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    from sgfmill import sgf as _sgfmill
except ImportError:  # pragma: no cover - exercised only where sgfmill is absent
    _sgfmill = None


CSV_COLUMNS = ["player_id", "game_id", "rank", "color", "sgf_content", "source", "fox_rank"]
HASH_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
RANK_ARG_RE = re.compile(r"^(?:[1-9][0-9]?[dk]|pro)$", re.IGNORECASE)
CHINESE_NUMERALS = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return _text(value[0])
        return " ".join(_text(part) for part in value)
    return str(value)


def _as_values(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, set)):
        return list(value)
    # An SGF point from sgfmill may itself be a pair of integers.
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, int) for v in value):
        return [value]
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _int_value(value: Any) -> int:
    match = re.search(r"-?\d+", _text(value))
    return max(0, int(match.group(0))) if match else 0


def _coord(value: str) -> tuple[int, int] | None:
    if value == "":
        return None
    if len(value) != 2:
        raise ValueError(f"bad SGF coordinate: {value!r}")
    return ord(value[0].lower()) - ord("a"), ord(value[1].lower()) - ord("a")


def _fallback_tree(text: str) -> tuple[list[dict[str, list[str]]], list[Any]]:
    """Parse a minimal SGF game tree; the first child at each branch is main line."""

    def parse_node(start: int) -> tuple[dict[str, list[str]], int]:
        props: dict[str, list[str]] = {}
        i = start + 1
        while i < len(text) and text[i] not in ";()":
            if text[i].isspace():
                i += 1
                continue
            name_match = re.match(r"[A-Za-z]+", text[i:])
            if not name_match:
                i += 1
                continue
            name = name_match.group(0).upper()
            i += len(name_match.group(0))
            values: list[str] = []
            while i < len(text) and text[i] == "[":
                i += 1
                value_chars: list[str] = []
                while i < len(text):
                    ch = text[i]
                    if ch == "\\" and i + 1 < len(text):
                        value_chars.append(text[i + 1])
                        i += 2
                    elif ch == "]":
                        i += 1
                        break
                    else:
                        value_chars.append(ch)
                        i += 1
                values.append("".join(value_chars))
            if values:
                props.setdefault(name, []).extend(values)
        return props, i

    def parse_tree(i: int) -> tuple[tuple[list[dict[str, list[str]]], list[Any]], int]:
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != "(":
            raise ValueError("SGF game tree expected")
        i += 1
        sequence: list[dict[str, list[str]]] = []
        children: list[Any] = []
        while i < len(text):
            while i < len(text) and text[i].isspace():
                i += 1
            if i >= len(text):
                break
            if text[i] == ";":
                node, i = parse_node(i)
                sequence.append(node)
            elif text[i] == "(":
                child, i = parse_tree(i)
                children.append(child)
            elif text[i] == ")":
                return (sequence, children), i + 1
            else:
                i += 1
        raise ValueError("unterminated SGF game tree")

    start = text.find("(")
    if start < 0:
        raise ValueError("SGF game tree not found")
    tree, _ = parse_tree(start)

    def mainline(current: tuple[list[dict[str, list[str]]], list[Any]]) -> list[dict[str, list[str]]]:
        sequence, children = current
        result = list(sequence)
        if children:
            result.extend(mainline(children[0]))
        return result

    return mainline(tree), []


def _fallback_setup_count(root: dict[str, list[str]]) -> int:
    count = 0
    for key in ("AB", "AW"):
        for value in root.get(key, []):
            ends = value.split(":", 1)
            try:
                first = _coord(ends[0])
                last = _coord(ends[-1])
                if first is None or last is None:
                    continue
                count += (abs(last[0] - first[0]) + 1) * (abs(last[1] - first[1]) + 1)
            except ValueError:
                count += 1
    return count


def _parse_fallback(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8-sig", "replace")
    nodes, _ = _fallback_tree(text)
    if not nodes:
        raise ValueError("SGF has no nodes")
    root = nodes[0]
    size = _int_value((root.get("SZ") or ["19"])[0])
    handicap = max(
        _int_value((root.get("HA") or ["0"])[0]),
        _int_value((root.get("HD") or ["0"])[0]),
        _fallback_setup_count(root),
    )
    moves: list[tuple[str, tuple[int, int] | None]] = []
    for node in nodes:
        for color in ("B", "W"):
            values = node.get(color)
            if values is not None:
                moves.append((color, _coord(values[0])))
                break
    props = {key: (values[0] if values else "") for key, values in root.items()}
    return _pack_parsed(size, handicap, moves, props)


def _pack_parsed(
    size: int, handicap: int, moves: list[tuple[str, tuple[int, int] | None]], root_props: dict[str, Any]
) -> dict[str, Any]:
    # This is the exact #55 audit definition: only main-line colors and coordinates,
    # in node order, with passes represented as "pass" and headers excluded.
    sequence = ";".join(
        f"{color}:{'pass' if point is None else f'{point[0]},{point[1]}'}"
        for color, point in moves
    )
    return {
        "size": size,
        "handicap": handicap,
        "moves": moves,
        "move_count": len(moves),
        "move_hash": hashlib.sha1(sequence.encode("ascii")).hexdigest(),
        "root_props": root_props,
    }


def parse_sgf(raw: bytes) -> dict[str, Any]:
    """Parse board/setup metadata and main-line moves from SGF bytes."""
    if _sgfmill is None:
        return _parse_fallback(raw)
    game = _sgfmill.Sgf_game.from_bytes(raw)
    root = game.get_root()
    props: dict[str, Any] = {}
    for key in ("SZ", "HA", "HD", "AB", "AW", "BR", "WR", "PB", "PW"):
        try:
            props[key] = root.get(key)
        except Exception:
            props[key] = None
    setup_count = len(_as_values(props.get("AB"))) + len(_as_values(props.get("AW")))
    handicap = max(_int_value(props.get("HA")), _int_value(props.get("HD")), setup_count)
    moves: list[tuple[str, tuple[int, int] | None]] = []
    for node in game.get_main_sequence():
        move = node.get_move()
        if move is None or move[0] is None:
            continue
        color, point = move
        moves.append((color.upper(), point))
    size = game.get_size()
    return _pack_parsed(size, handicap, moves, props)


def skip_reason(parsed: dict[str, Any], keep_handicap: bool = False) -> str | None:
    if parsed["size"] != 19:
        return "non_19x19"
    if parsed["handicap"] >= 2 and not keep_handicap:
        return "handicap_ge_2"
    if parsed["move_count"] < 50:
        return "shorter_than_50_moves"
    return None


def normalize_rank(value: str) -> str:
    original = value.strip().lower()
    candidates = [original]
    # FF[4] SGFs without CA[UTF-8] are exposed by sgfmill as Latin-1 text;
    # repair UTF-8 bytes that were decoded as Latin-1 (e.g. 5çº§ -> 5级).
    try:
        repaired = value.encode("latin-1").decode("utf-8").strip().lower()
        if repaired != original:
            candidates.insert(0, repaired)
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    for candidate in candidates:
        if candidate == "pro":
            return "PRO"
        match = re.search(r"(\d+|[一二三四五六七八九])\s*(段|級|级|dan|kyu|kyū|d|k)", candidate, re.IGNORECASE)
        if not match:
            continue
        raw_number, unit = match.groups()
        number = CHINESE_NUMERALS.get(raw_number, None) if not raw_number.isdigit() else int(raw_number)
        if number is not None:
            suffix = "D" if unit.lower() in ("段", "dan", "d") else "K"
            return f"{number}{suffix}"
    return ""


def _root_prop_text(props: dict[str, Any], name: str) -> str:
    return _text(props.get(name)).strip()


def target_color(parsed: dict[str, Any], requested_rank: str) -> str:
    props = parsed["root_props"]
    target = normalize_rank(requested_rank)
    black = normalize_rank(_root_prop_text(props, "BR"))
    white = normalize_rank(_root_prop_text(props, "WR"))
    if black == target and white != target:
        return "B"
    if white == target and black != target:
        return "W"
    # Folder rank is the source label. When metadata is ambiguous/stale, choose B
    # deterministically, keeping one row per selected game.
    return "B"


def _parse_path(path: str) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes()
        parsed = parse_sgf(raw)
        parsed["sgf_content"] = raw.decode("utf-8-sig", "replace")
        parsed["path"] = path
        parsed["read_error"] = ""
        return parsed
    except Exception as exc:  # A corrupt SGF should not stop a rank scan.
        return {"path": path, "read_error": f"{type(exc).__name__}: {exc}"}


def _set_below_normal() -> bool:
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            kernel32.SetPriorityClass.restype = wintypes.BOOL
            kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
            kernel32.GetPriorityClass.restype = wintypes.DWORD
            handle = kernel32.GetCurrentProcess()
            if kernel32.SetPriorityClass(handle, 0x00004000):
                return True
            return kernel32.GetPriorityClass(handle) == 0x00004000
        os.nice(10)
        return True
    except Exception:
        return False


def _iter_sgf_paths(rank_dir: Path, progress_every: int = 100_000) -> Iterator[str]:
    """Yield SGF paths via scandir and report progress by directory entries."""
    stack = [rank_dir]
    scanned_entries = 0
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    scanned_entries += 1
                    if progress_every > 0 and scanned_entries % progress_every == 0:
                        print(f"scanned {scanned_entries:,} entries under {rank_dir}", file=sys.stderr, flush=True)
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".sgf"):
                            yield entry.path
                    except OSError:
                        continue
        except OSError:
            continue


def _reservoir_paths(rank_dir: Path, limit: int, rng: random.Random) -> tuple[list[str], int]:
    """Uniformly choose at most ``limit`` paths (Algorithm R)."""
    sample: list[str] = []
    total = 0
    for path in _iter_sgf_paths(rank_dir):
        total += 1
        if len(sample) < limit:
            sample.append(path)
        else:
            replace_at = rng.randrange(total)
            if replace_at < limit:
                sample[replace_at] = path
    return sample, total


def _resolve_src(src: str) -> Path:
    raw = Path(src).expanduser()
    candidates = [raw]
    if not raw.is_absolute():
        script_root = Path(__file__).resolve().parents[2]
        candidates.extend([Path.cwd() / raw, script_root / raw, script_root.parent / raw])
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Fox source directory not found; checked: {searched}")


def load_dedup_hashes(pattern: str) -> tuple[set[str], list[str], int]:
    paths = sorted(set(glob.glob(pattern, recursive=True)))
    if not paths:
        raise FileNotFoundError(f"No dedup hash files matched: {pattern}")
    hashes: set[str] = set()
    rows = 0
    for filename in paths:
        opener = gzip.open if filename.lower().endswith(".gz") else open
        with opener(filename, "rt", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                value = line.split(None, 1)[0].strip().lower() if line.strip() else ""
                if HASH_RE.fullmatch(value):
                    hashes.add(value)
                    rows += 1
    if not hashes:
        raise ValueError(f"Matched hash files contained no SHA-1 values: {paths}")
    return hashes, paths, rows


def _player_id(parsed: dict[str, Any], color: str, rank: str, game_id: str) -> str:
    name_prop = "PB" if color == "B" else "PW"
    name = _root_prop_text(parsed["root_props"], name_prop)
    identity = name or game_id
    return hashlib.sha256(f"fox\0{rank}\0{identity}".encode("utf-8")).hexdigest()[:16]


def _game_id(path: str, rank: str, source_root: Path) -> str:
    relative = Path(path).resolve().relative_to(source_root.resolve()).as_posix()
    suffix = hashlib.sha1(relative.encode("utf-8")).hexdigest()[:16]
    return f"fox_{rank.lower()}_{suffix}"


def convert(args: argparse.Namespace) -> dict[str, Any]:
    source_root = _resolve_src(args.src)
    dedup_hashes, hash_paths, hash_rows = load_dedup_hashes(args.dedup_hashes)
    ranks = [part.strip().lower() for part in args.ranks.split(",") if part.strip()]
    if not ranks or any(not RANK_ARG_RE.fullmatch(rank) for rank in ranks):
        raise ValueError("--ranks must be a comma-separated list such as 1d,2d,5k")
    if args.per_rank < 1:
        raise ValueError("--per-rank must be at least 1")

    priority_ok = _set_below_normal()
    ctx = mp.get_context("spawn")
    rank_reports: list[dict[str, Any]] = []
    all_rows: list[dict[str, str]] = []
    total_files = 0
    total_dedup_drops = 0
    started = __import__("time").perf_counter()
    for rank_index, rank in enumerate(ranks):
        rank_dir = source_root / rank
        if not rank_dir.is_dir():
            raise FileNotFoundError(f"Rank directory not found: {rank_dir}")
        rng = random.Random(args.seed + rank_index)
        candidate_limit = args.per_rank * 3
        candidate_paths, seen_files = _reservoir_paths(rank_dir, candidate_limit, rng)
        seen_eligible = 0
        candidates_parsed = 0
        dedup_drops = 0
        skips = {"read_or_parse_error": 0, "non_19x19": 0, "handicap_ge_2": 0, "shorter_than_50_moves": 0}
        rows: list[dict[str, str]] = []
        with ctx.Pool(processes=1, initializer=_set_below_normal) as pool:
            for parsed in pool.imap(_parse_path, candidate_paths, chunksize=1):
                candidates_parsed += 1
                if parsed.get("read_error"):
                    skips["read_or_parse_error"] += 1
                    continue
                reason = skip_reason(parsed, args.keep_handicap)
                if reason:
                    skips[reason] += 1
                    continue
                if parsed["move_hash"] in dedup_hashes:
                    dedup_drops += 1
                    total_dedup_drops += 1
                    continue
                seen_eligible += 1
                color = target_color(parsed, rank)
                game_id = _game_id(parsed["path"], rank, source_root)
                rows.append({
                    "player_id": _player_id(parsed, color, rank, game_id),
                    "game_id": game_id,
                    "rank": normalize_rank(rank) or rank.upper(),
                    "color": color,
                    "sgf_content": parsed["sgf_content"],
                    "source": "fox",
                    "fox_rank": rank,
                })
                if len(rows) >= args.per_rank:
                    pool.terminate()
                    break
        total_files += seen_files
        all_rows.extend(rows)
        rank_reports.append({
            "rank": rank,
            "files_scanned": seen_files,
            "candidate_paths_sampled": len(candidate_paths),
            "candidates_parsed": candidates_parsed,
            "skip_counts": skips,
            "official_dedup_drops": dedup_drops,
            "eligible_after_filters_and_dedup": seen_eligible,
            "sampled": len(rows),
            "requested": args.per_rank,
            "shortfall": max(0, args.per_rank - len(rows)),
        })

    output_path = Path(args.out).expanduser()
    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(all_rows)
    elapsed = __import__("time").perf_counter() - started
    return {
        "output": str(output_path.resolve()),
        "rows_written": len(all_rows),
        "ranks": rank_reports,
        "files_scanned": total_files,
        "candidates_parsed": sum(item["candidates_parsed"] for item in rank_reports),
        "official_dedup_drops": total_dedup_drops,
        "dedup_hash_rows_read": hash_rows,
        "unique_dedup_hashes": len(dedup_hashes),
        "dedup_hash_files": hash_paths,
        "elapsed_seconds": round(elapsed, 3),
        "files_per_second": round(total_files / elapsed, 3) if elapsed else None,
        "candidate_parses_per_second": round(sum(item["candidates_parsed"] for item in rank_reports) / elapsed, 3) if elapsed else None,
        "workers": 1,
        "priority_below_normal_set": priority_ok,
        "parser": "sgfmill" if _sgfmill is not None else "regex-fallback",
        "seed": args.seed,
        "keep_handicap": args.keep_handicap,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="Fox SGF root (contains one directory per rank)")
    parser.add_argument("--ranks", required=True, help="comma-separated ranks, e.g. 1d,2d")
    parser.add_argument("--per-rank", type=int, required=True, help="uniform eligible games sampled per rank")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dedup-hashes", required=True, help="glob for #55 SHA-1 move hash lists (.txt or .gz)")
    parser.add_argument("--out", required=True, help="output CSV path")
    parser.add_argument("--keep-handicap", action="store_true", help="keep games with handicap >= 2")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = convert(args)
    except Exception as exc:
        print(f"fox_convert: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
