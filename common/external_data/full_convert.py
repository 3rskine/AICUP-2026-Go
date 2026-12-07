#!/usr/bin/env python3
"""Full-pool conversion (no sampling, CPU only) of Fox / OGS / NNGS with T-450 rank labels.

Output per raw rank: OUT/<prefix>_<rawkey>_full.csv   (rank column = T-450 label)
Excluded: ranks outside the T-450 table, provisional/blank ranks, games failing the source's
game filter, and games whose move hash is in the official test set (dedup).
Resumable: a finished output (its .summary.json exists) is skipped; partial output stays *.part.
"""
from __future__ import annotations

import os
import argparse
import csv
import hashlib
import importlib.util
import json
import re
import tarfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("EXT_DATA_ROOT", "./ext_data"))
FOX_SGF = Path(os.environ.get("FOX_SGF_DIR", "./fox_go_dataset/sgf"))
FOX_MOD = ROOT / "fox_code" / "fox_convert_v2.py"
OGS_TAR = ROOT / "ogs2021" / "sgfs-by-date.tar.gz"
NNGS_7Z = ROOT / "nngs" / "NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z"
NNGS_TMP = ROOT / "full" / "_nngs_src"
HASH = str(ROOT / "official_test_overlap" / "official_test_move_hashes.txt.gz")
OUT = ROOT / "full"

CSV_COLUMNS = ["player_id", "game_id", "rank", "color", "sgf_content", "source", "fox_rank"]
PROP_RE = {k: re.compile(rb"\b" + k + rb"\[([^\]]*)\]") for k in (b"BR", b"WR", b"PB", b"PW")}
SZ_RE = re.compile(rb"SZ\[(\d+)\]")
HA_RE = re.compile(rb"HA\[(\d+)\]")
GC_RE = re.compile(rb"GC\[([^\]]*)\]")
MOVE_RE = re.compile(rb";[BW]\[")
RANK_RE = re.compile(r"^(\d{1,2})([kKdD])$")

# T-450 tables (PM). Fox: apply_map.py FOX_MAP. OGS: includes 1k->4D. NNGS: T-450 NNGS table.
FOX_MAP = {"12k": "D", "11k": "D", "10k": "D", "9k": "D", "8k": "D", "7k": "D", "6k": "C", "5k": "C",
           "4k": "C", "3k": "B", "2k": "B", "1k": "A", "1d": "A", "2d": "1D", "3d": "3D", "4d": "4D",
           "5d": "6D", "6d": "6D"}
OGS_MAP = {"12k": "C", "11k": "B", "10k": "B", "9k": "B", "8k": "A", "7k": "A", "6k": "A", "5k": "A",
           "4k": "1D", "3k": "2D", "2k": "3D", "1k": "4D", "1d": "5D", "2d": "6D", "3d": "6D",
           "4d": "6D", "5d": "6D", "6d": "6D"}
NNGS_MAP = {"12k": "C", "11k": "C", "10k": "B", "9k": "B", "8k": "A", "7k": "A", "6k": "A", "5k": "1D",
            "4k": "2D", "3k": "3D", "2k": "4D", "1k": "5D", "1d": "6D", "2d": "6D", "3d": "6D",
            "4d": "6D", "5d": "6D", "6d": "6D"}


def load_fox():
    spec = importlib.util.spec_from_file_location("foxconv_v2", FOX_MOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def game_id_of(source: str, name: str) -> str:
    return f"{source}_{hashlib.sha1(name.encode('utf-8')).hexdigest()[:16]}"


def parse_rank_text(raw: str, source: str):
    t = raw.strip()
    if not t or "*" in t or "?" in t:
        return None
    m = RANK_RE.match(t)
    if m:
        n = int(m.group(1))
        return ("k" if m.group(2).lower() == "k" else "d", n)
    if source == "ogs" and t.isdigit():
        v = int(t)
        if v >= 30:
            return ("d", v - 29)
        if 0 <= v <= 29:
            return ("k", 30 - v)
    return None


def game_filter(raw: bytes, source: str):
    head = raw[:4096]
    sz = SZ_RE.search(head)
    if not sz or sz.group(1) != b"19":
        return "non_19x19_or_missing_sz", None
    ha = HA_RE.search(head)
    if ha and int(ha.group(1)) > 1:
        return "handicap_gt_1", None
    if len(MOVE_RE.findall(raw)) < 40:
        return "shorter_than_40_moves", None
    if source == "ogs":
        gc = GC_RE.search(head)
        if gc is not None and b"ranked" not in gc.group(1).lower():
            return "ogs_unranked", None
    props = {}
    for k, rx in PROP_RE.items():
        m = rx.search(head)
        props[k.decode()] = m.group(1).decode("utf-8", "replace") if m else None
    return None, props


class Sink:
    def __init__(self, prefix: str):
        self.prefix = prefix
        self.files = {}
        self.rows = Counter()
        self.labels = Counter()

    def write(self, key: str, label: str, row: dict):
        entry = self.files.get(key)
        if entry is None:
            part = OUT / f"{self.prefix}_{key}_full.csv.part"
            fh = open(part, "w", encoding="utf-8", newline="")
            w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="raise")
            w.writeheader()
            entry = (fh, w, part)
            self.files[key] = entry
        entry[1].writerow(row)
        self.rows[key] += 1
        self.labels[label] += 1

    def close(self) -> dict:
        out = {}
        for key, (fh, _w, part) in self.files.items():
            fh.close()
            final = part.with_name(part.name[: -len(".part")])
            part.replace(final)
            out[key] = {"rows": self.rows[key], "file": str(final), "sha256_16": sha16(final)}
        return out


def process_game(raw: bytes, name: str, source: str, label_map: dict, sink: Sink, dedup: set, fox, stats: Counter):
    stats["games_read"] += 1
    reason, props = game_filter(raw, source)
    if reason:
        stats["game_excl_" + reason] += 1
        return
    sides = []
    for color, rk, pk in (("B", "BR", "PB"), ("W", "WR", "PW")):
        rr = props.get(rk)
        if rr is None:
            stats["side_rank_missing"] += 1
            continue
        if "*" in rr or "?" in rr or not rr.strip():
            stats["side_rank_provisional_or_blank"] += 1
            continue
        pr = parse_rank_text(rr, source)
        if pr is None:
            stats["side_rank_unparsable"] += 1
            continue
        key = f"{pr[1]}{pr[0]}"
        label = label_map.get(key)
        if label is None:
            stats["side_rank_outside_table"] += 1
            continue
        player = (props.get(pk) or "").strip()
        if not player:
            stats["side_player_missing"] += 1
            continue
        sides.append((color, key, label, rr.strip(), player))
    if not sides:
        stats["game_no_valid_side"] += 1
        return
    try:
        parsed = fox.parse_sgf(raw)
    except Exception:
        stats["parse_error"] += 1
        return
    if parsed["move_hash"] in dedup:
        stats["dedup_hits"] += 1
        return
    stats["games_kept"] += 1
    sgf = raw.decode("utf-8-sig", "replace").replace("\x00", "")
    gid = game_id_of(source, name)
    for color, key, label, fr, player in sides:
        sink.write(key, label, {"player_id": f"{source}_{player}", "game_id": gid, "rank": label,
                                "color": color, "sgf_content": sgf, "source": source, "fox_rank": fr})
        stats["rows"] += 1


def write_summary(path: Path, obj: dict):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def run_fox(ranks, fox, dedup):
    for r in ranks:
        summary_path = OUT / f"fox_{r}_full.summary.json"
        if summary_path.exists():
            print("skip (done)", r, flush=True)
            continue
        label = FOX_MAP.get(r)
        if label is None:
            raise SystemExit(f"rank {r} not in FOX_MAP")
        t0 = time.perf_counter()
        paths = list(fox._iter_sgf_paths(FOX_SGF / r))
        t_scan = time.perf_counter() - t0
        stats = Counter()
        sink = Sink("fox")
        t1 = time.perf_counter()
        for i, path in enumerate(paths, 1):
            stats["files"] += 1
            p = fox._parse_path(path)
            if p.get("read_error"):
                stats["read_or_parse_error"] += 1
                continue
            reason = fox.skip_reason(p, False)
            if reason:
                stats["skip_" + reason] += 1
                continue
            if p["move_hash"] in dedup:
                stats["dedup_hits"] += 1
                continue
            color = fox.target_color(p, r)
            gid = fox._game_id(path, r, FOX_SGF)
            sink.write(r, label, {"player_id": fox._player_id(p, color, r, gid), "game_id": gid,
                                  "rank": label, "color": color,
                                  "sgf_content": p["sgf_content"].replace("\x00", ""),
                                  "source": "fox", "fox_rank": r})
            stats["rows"] += 1
            if i % 100000 == 0:
                print("fox", r, "progress", i, "/", len(paths), flush=True)
        t_parse = time.perf_counter() - t1
        outs = sink.close()
        write_summary(summary_path, {"source": "fox", "raw_rank": r, "label": label,
                                     "files_scanned": len(paths), "scan_seconds": round(t_scan, 1),
                                     "parse_seconds": round(t_parse, 1), "stats": dict(stats), "outputs": outs,
                                     "labels": dict(sink.labels)})
        print("DONE fox", r, dict(stats), flush=True)


def run_tar_source(source, label_map, fox, dedup, summary_name):
    summary_path = OUT / summary_name
    if summary_path.exists():
        print("skip (done)", source, flush=True)
        return
    t0 = time.perf_counter()
    sink = Sink(source)
    stats = Counter()
    with tarfile.open(OGS_TAR, "r|gz") as t:
        for m in t:
            if not (m.isfile() and m.name.endswith(".sgf")):
                continue
            raw = t.extractfile(m).read()
            process_game(raw, m.name, source, label_map, sink, dedup, fox, stats)
            if stats["games_read"] % 500000 == 0:
                print(source, "progress games", stats["games_read"], flush=True)
    outs = sink.close()
    write_summary(summary_path, {"source": source, "seconds": round(time.perf_counter() - t0, 1),
                                 "stats": dict(stats), "outputs": outs, "labels": dict(sink.labels)})
    print("DONE", source, dict(stats), flush=True)


def run_nngs(fox, dedup):
    import py7zr

    summary_path = OUT / "nngs_full.summary.json"
    if summary_path.exists():
        print("skip (done) nngs", flush=True)
        return
    t0 = time.perf_counter()
    NNGS_TMP.mkdir(parents=True, exist_ok=True)
    if not any(NNGS_TMP.rglob("*")):
        with py7zr.SevenZipFile(NNGS_7Z, "r") as z:
            z.extractall(path=str(NNGS_TMP))
    t_extract = time.perf_counter() - t0
    sink = Sink("nngs")
    stats = Counter()
    files = sorted(p for p in NNGS_TMP.rglob("*") if p.is_file())
    for p in files:
        raw = p.read_bytes()
        process_game(raw, p.relative_to(NNGS_TMP).as_posix(), "nngs", NNGS_MAP, sink, dedup, fox, stats)
    outs = sink.close()
    write_summary(summary_path, {"source": "nngs", "files_extracted": len(files),
                                 "extract_seconds": round(t_extract, 1),
                                 "seconds": round(time.perf_counter() - t0, 1), "stats": dict(stats),
                                 "outputs": outs, "labels": dict(sink.labels)})
    print("DONE nngs", dict(stats), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["fox", "ogs", "nngs"])
    ap.add_argument("--ranks", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fox = load_fox()
    dedup, _paths, rows = fox.load_dedup_hashes(HASH)
    print("dedup hashes", len(dedup), "rows", rows, flush=True)
    if args.job == "fox":
        run_fox([r.strip() for r in args.ranks.split(",") if r.strip()], fox, dedup)
    elif args.job == "ogs":
        run_tar_source("ogs", OGS_MAP, fox, dedup, "ogs_full.summary.json")
    else:
        run_nngs(fox, dedup)


if __name__ == "__main__":
    main()
