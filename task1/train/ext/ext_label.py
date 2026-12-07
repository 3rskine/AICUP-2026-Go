import csv, glob, os, sys, json, re, hashlib, datetime, collections, io, time
from multiprocessing import Pool
csv.field_size_limit(10**9)

T = "/data/t1_resume/filter/"
OUT = "/data/t1_resume/ext_out/"
OGS_RAW = "/data/ext_data/full/"
NW = 16
STAGE = sys.argv[1]  # label | csv | npz

SRC = {
    "fox": dict(pfx="fox", dir=T + "fox_v2/", final="fox_rule_acct.csv", rows=T + "fox_v2/win180/fox_win180_rows.csv"),
    "ogs": dict(pfx="ogs", dir=T + "ogs_v2/", final="ogs_csv_rule_acct.csv", rows=T + "ogs_v2/win180/ogs_win180_rows.csv"),
    "nngs": dict(pfx="nngs", dir=T + "nngs_v2/", final="nngs_rule_acct.csv", rows=T + "nngs_v2/win180/nngs_win180_rows.csv"),
}

KM_RE = re.compile(rb"KM\[([^\]]*)\]")
HA_RE = re.compile(rb"HA\[([^\]]*)\]")

def parse_km_ha(sgf_bytes):
    km = None; ha = None
    m = KM_RE.search(sgf_bytes)
    if m:
        try:
            km = round(float(m.group(1).decode("ascii", "replace").strip()), 2)
        except ValueError:
            km = "BAD"
    m = HA_RE.search(sgf_bytes)
    if m:
        try:
            ha = int(m.group(1).decode("ascii", "replace").strip())
        except ValueError:
            ha = -1
    return km, ha

def read_raw_file(path):
    try:
        with open(path, "rb") as fh:
            return path, parse_km_ha(fh.read())
    except OSError:
        return path, ("MISSING", None)

def read_ogs_file(args):
    sub, idxs = args
    want = set(idxs)
    out = {}
    path = os.path.join(OGS_RAW, sub)
    with open(path, encoding="utf-8", errors="replace", newline="") as fh:
        rd = csv.reader(fh)
        h = next(rd)
        isg = h.index("sgf_content")
        for i, row in enumerate(rd):
            if i in want and len(row) > isg:
                out[i] = parse_km_ha(row[isg].encode("utf-8", "replace"))
    return sub, out

def decide(src, km, ha):
    """return HD value (0/1) or None to delete"""
    if src == "fox":
        if ha is None or ha == 0:
            return 0
        return None  # HA1 (or any HA>=1) deleted
    if src == "ogs":
        no_ha = ha in (None, 0)
        if no_ha and km in (5.5, 6.5, 7.0, 7.5, 8.0):
            return 0
        if (ha == 1 and km == 0.5) or (no_ha and km in (0.5, 0.0)):
            return 1
        return None
    if src == "nngs":
        if ha not in (None, 0):
            return None
        if km == 5.5:
            return 0
        if km == 0.5:
            return 1
        return None
    return None

def gid_of(pfx, rank, mh, color):
    return "%s_%s_%s" % (pfx, rank, hashlib.sha1((mh + color).encode()).hexdigest()[:16])

def stage_label():
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    for src, cfg in SRC.items():
        t0 = time.time()
        rows = []
        with open(cfg["rows"], encoding="utf-8", newline="") as fh:
            rd = csv.reader(fh); next(rd)
            for r in rd:
                rows.append(r)  # player_id,date,game_hash,path,platform_rank,kind,color
        paths = sorted(set(r[3] for r in rows))
        info = {}
        if src == "ogs":
            by_sub = collections.defaultdict(set)
            for p in paths:
                sub, i = p.rsplit("#", 1)
                by_sub[sub].add(int(i))
            jobs = [(s, sorted(v)) for s, v in by_sub.items()]
            with Pool(NW) as pool:
                for sub, out in pool.imap_unordered(read_ogs_file, jobs):
                    for i, kh in out.items():
                        info[sub + "#%d" % i] = kh
        else:
            with Pool(NW) as pool:
                for p, kh in pool.imap_unordered(read_raw_file, paths, chunksize=256):
                    info[p] = kh
        kept = []
        counts = collections.Counter()
        for r in rows:
            player, date, mh, path, prank, kind, color = r
            km, ha = info.get(path, (None, None))
            if km == "MISSING" or km == "BAD":
                counts["unreadable_or_bad_km"] += 1
                continue
            hd = decide(src, km, ha)
            if hd is None:
                counts["deleted_" + ("HA>=1" if (src == "fox" or ha not in (None, 0)) else "KM_rule")] += 1
                continue
            counts["kept_HD%d" % hd] += 1
            kept.append((player, gid_of(cfg["pfx"], prank, mh, color), color, prank, date, kind,
                         "" if ha is None else ha, "" if km is None else km, hd))
        out_key = OUT + "%s_labeled_keys.csv" % src
        with open(out_key, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["player_id", "game_id", "color", "platform_rank", "date", "kind", "HA", "KM", "HD"])
            w.writerows(kept)
        summary[src] = {"win180_rows_in": len(rows), "unique_paths_read": len(paths), "rules_counts": dict(counts),
                        "kept_rows": len(kept), "keys_csv": out_key, "seconds": round(time.time() - t0)}
        print(src, json.dumps(summary[src], ensure_ascii=False), flush=True)
    json.dump(summary, open(OUT + "label_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---- csv stage: join official sgf from the filtered CSV, write labeled CSV (HD set in sgf)
KEYS = None
def load_keys(src):
    d = {}
    with open(OUT + "%s_labeled_keys.csv" % src, encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh); next(rd)
        for r in rd:
            d[(r[0], r[1])] = r
    return d

def scan_final(args):
    src, final_path, start, end, part_out = args
    cfg = SRC[src]
    with open(final_path, "rb") as fh:
        fh.seek(start)
        if start > 0:
            fh.readline()
        n = 0; hit = 0
        with open(part_out, "w", encoding="utf-8", newline="") as out:
            w = csv.writer(out)
            while fh.tell() <= end:
                line = fh.readline()
                if not line or not line.endswith(b"\n"):
                    break
                n += 1
                row = next(csv.reader(io.StringIO(line.decode("utf-8", "replace"))))
                k = (row[0], row[1])
                if k in KEYS:
                    kr = KEYS[k]
                    sgf = row[4]
                    hd = int(kr[8])
                    if hd == 1:
                        sgf = sgf.replace("HD[0]", "HD[1]", 1)
                    w.writerow([row[0], row[1], row[3], row[2], kr[3], kr[4], kr[5], kr[6], kr[7], hd, sgf])
                    hit += 1
    return part_out, n, hit

HEAD = ["player_id", "game_id", "color", "official_rank", "platform_rank", "date", "kind", "HA", "KM", "HD", "sgf_content"]

def stage_csv(src):
    global KEYS
    KEYS = load_keys(src)
    final_path = SRC[src]["dir"] + SRC[src]["final"]
    size = os.path.getsize(final_path)
    with open(final_path, "rb") as fh:
        header = fh.readline()
    body = len(header)
    step = (size - body) // NW
    parts = []
    args = []
    for i in range(NW):
        s = body + i * step
        e = body + (i + 1) * step if i < NW - 1 else size
        p = OUT + "%s_part_%02d.csv" % (src, i)
        parts.append(p)
        args.append((src, final_path, s, e, p))
    total = 0; hits = 0
    with Pool(NW) as pool:
        for p, n, h in pool.imap(scan_final, args):
            total += n; hits += h
    out_csv = OUT + "%s_labeled.csv" % src
    with open(out_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh); w.writerow(HEAD)
        for p in parts:
            with open(p, encoding="utf-8", newline="") as pf:
                for line in pf:
                    fh.write(line)
            os.remove(p)
    print(src, "final rows scanned", total, "labeled written", hits, "expected", len(KEYS), flush=True)
    return out_csv

if __name__ == "__main__":
    if STAGE == "label":
        stage_label()
    elif STAGE == "csv":
        for s in sys.argv[2:]:
            stage_csv(s)
