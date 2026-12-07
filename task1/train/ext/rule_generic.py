import os, re, sys, csv, json, hashlib, collections, glob, time, tarfile
from multiprocessing import Pool

# usage: SRC=fox|nngs|ogs  ROOT=<dir or tar>  WORK=<out dir>
SRC = os.environ["SRC"]
ROOT = os.environ["ROOT"]
WORK = os.environ["WORK"]
TDIR = os.environ.get("T1_TEST_DIR", "./t1_ref")  # 官方 T1 測試集 CSV，用於去重
os.makedirs(WORK, exist_ok=True)
csv.field_size_limit(2**31 - 1)  # Windows 上 sys.maxsize 會溢位

SZ = re.compile(rb"SZ\[(\d+)\]")
HA = re.compile(rb"HA\[(\d+)\]")
KMX = re.compile(rb"KM\[([^\]]*)\]")
REX = re.compile(rb"RE\[([^\]]*)\]")
PBX = re.compile(rb"PB\[([^\]]*)\]")
PWX = re.compile(rb"PW\[([^\]]*)\]")
BRX = re.compile(rb"BR\[([^\]]*)\]")
WRX = re.compile(rb"WR\[([^\]]*)\]")
DTX = re.compile(rb"DT\[([0-9-]{4,10})")
MOVE = re.compile(rb";\s*([BW])\[([a-z]{0,2})\]")
RANK = re.compile(r"(\d+)\s*(k|d|K|D|级|級|段)")
SCORE = re.compile(r"^[BW]\+\d+(\.\d+)?$")
BAD = ("�", "?")

# official index: 0=D 1=C 2=B 3=A 4=1D 5=2D 6=3D 7=4D 8=5D 9=6D
IDX = {"D": 0, "C": 1, "B": 2, "A": 3, "1D": 4, "2D": 5, "3D": 6, "4D": 7, "5D": 8, "6D": 9}

def fox_label(r):
    # __dataset 1.1 + PM: 12k–7k→D, 6k–4k→C, 3k–2k→B, 1k→A, 1d→A, 2d→1D, 3d→3D, 4d→4D, 5d→6D, 6d→6D
    if r.endswith("k"):
        n = int(r[:-1])
        if 7 <= n <= 12: return "D"
        if 4 <= n <= 6: return "C"
        if 2 <= n <= 3: return "B"
        if n == 1: return "A"
        return None
    n = int(r[:-1])
    return {1: "A", 2: "1D", 3: "3D", 4: "4D", 5: "6D", 6: "6D"}.get(n)

def ogs_label(r):
    # __dataset 1.2 OGS_MAP: 12k→C, 11k–9k→B, 8k–5k→A, 4k→1D, 3k→2D, 2k→3D, 1k→4D, 1d→5D, 2d以上→6D
    if r.endswith("k"):
        n = int(r[:-1])
        if n == 12: return "C"
        if 9 <= n <= 11: return "B"
        if 5 <= n <= 8: return "A"
        if n == 4: return "1D"
        if n == 3: return "2D"
        if n == 2: return "3D"
        if n == 1: return "4D"
        return None
    n = int(r[:-1])
    if n == 1: return "5D"
    if n >= 2: return "6D"
    return None

def nngs_label(r):
    # __dataset 1.3 NNGS_MAP: 12k–11k→C, 10k–9k→B, 8k–6k→A, 5k→1D, 4k→2D, 3k→3D, 2k→4D, 1k→5D, 1d→6D, 2d以上→6D
    if r.endswith("k"):
        n = int(r[:-1])
        if n in (11, 12): return "C"
        if n in (9, 10): return "B"
        if 6 <= n <= 8: return "A"
        if n == 5: return "1D"
        if n == 4: return "2D"
        if n == 3: return "3D"
        if n == 2: return "4D"
        if n == 1: return "5D"
        return None
    n = int(r[:-1])
    if n >= 1: return "6D"
    return None

LABEL_FN = {"fox": fox_label, "ogs": ogs_label, "ogs_csv": ogs_label, "nngs": nngs_label}[SRC]
PFX = "ogs" if SRC.startswith("ogs") else SRC

G_TEST = set(); G_FIRST = {}; G_SEL = {}

def lvl_rank(b):
    if b is None:
        return None
    m = RANK.search(b.decode("utf-8", "replace").strip())
    if not m:
        return None
    n = int(m.group(1))
    return "%dk" % n if m.group(2) in ("k", "K", "级", "級") else "%dd" % n

def name_of(b):
    return b.decode("utf-8", "replace").strip() if b is not None else ""

def moves_hash(mv):
    return hashlib.sha1(b"".join(b";" + c + b"[" + m + b"]" for c, m in mv)).hexdigest()

# BOT: name contains 'bot' → deleted, except the PM keep list (Fox). Applied to all sources.
BOT_KEEP = {"abott", "botanical", "botch", "kubotenn", "turbotax", "robotnik"}

def analyze(data):
    """Return (reason, info). reason None = game passes game-level rules."""
    sz = SZ.search(data)
    if not sz or sz.group(1) != b"19":
        return "not19", None
    ha = HA.search(data)
    if ha:
        hv = int(ha.group(1))
        if hv >= 2:
            return "handicap_HA_ge2", None
        if hv == 1:
            return "HA1_deleted", None
    km_m = KMX.search(data)
    km = km_m.group(1).decode("utf-8", "replace").strip() if km_m else "NA"
    mv = MOVE.findall(data)
    if len(mv) < 50:
        return "short_lt50", None
    rem = REX.search(data)
    rv = rem.group(1).decode("utf-8", "replace").strip() if rem else ""
    if not rv:
        return "re_missing", None
    if "+R" in rv.upper():
        kind = "resign"
    elif SCORE.match(rv):
        kind = "score"
    else:
        return "re_excluded_draw_or_other", rv
    pbm = PBX.search(data); pwm = PWX.search(data)
    if not pbm or not pwm or not name_of(pbm.group(1)) or not name_of(pwm.group(1)):
        return "name_missing", None
    brm = BRX.search(data); wrm = WRX.search(data)
    lb = lvl_rank(brm.group(1) if brm else None)
    lw = lvl_rank(wrm.group(1) if wrm else None)
    if lb is None or lw is None or lb != lw:
        return "rank_not_equal_or_missing", None
    if LABEL_FN(lb) is None:
        return "rank_unmapped", None
    dm = DTX.search(data)
    info = {"mh": moves_hash(mv), "date": dm.group(1).decode() if dm else "",
            "pb": name_of(pbm.group(1)), "pw": name_of(pwm.group(1)), "rank": lb, "kind": kind,
            "km": km, "ha": ha.group(1).decode() if ha else "absent",
            "winner": rv[0] if kind == "score" else ("B" if rv.upper().startswith("B+") else "W"),
            "moves": b"".join(b";" + c + b"[" + m + b"]" for c, m in mv)}
    return None, info

def is_garbled(n):
    return any(c in BAD for c in n)

def is_bot(n):
    return ("bot" in n.lower()) and (n.lower() not in BOT_KEEP)

def clean(s):
    return s.replace("\t", " ").replace("\n", " ").replace("\r", " ")

def load_test_hashes():
    s = set()
    for p in sorted(glob.glob(os.path.join(TDIR, "*.csv"))):
        with open(p, encoding="utf-8", errors="replace", newline="") as fh:
            r = csv.reader(fh); h = next(r)
            cols = [i for i, c in enumerate(h) if c == "sgf_content" or re.fullmatch(r"sgf_\d+", c)]
            for row in r:
                for i in cols:
                    if i < len(row) and row[i]:
                        mv = MOVE.findall(row[i].encode("utf-8", "replace"))
                        if mv:
                            s.add(moves_hash(mv))
    return s

# ---- stats for HA<2 & KM0 same-rank games (all sources), computed in pass A on every SGF
def quick_stat(data):
    """(key, kind, winner) for same-rank 19x19 games with HA<2 (HA 0/1/absent), score or resign result; else None."""
    sz = SZ.search(data)
    if not sz or sz.group(1) != b"19":
        return None
    ha = HA.search(data)
    if ha and int(ha.group(1)) >= 2:
        return None
    hv = ha.group(1).decode() if ha else "absent"
    km_m = KMX.search(data)
    km = km_m.group(1).decode("utf-8", "replace").strip() if km_m else "NA"
    brm = BRX.search(data); wrm = WRX.search(data)
    lb = lvl_rank(brm.group(1) if brm else None); lw = lvl_rank(wrm.group(1) if wrm else None)
    if lb is None or lw is None or lb != lw:
        return None
    rem = REX.search(data)
    rv = rem.group(1).decode("utf-8", "replace").strip() if rem else ""
    if SCORE.match(rv):
        kind = "score"
    elif "+R" in rv.upper():
        kind = "resign"
    else:
        return None
    winner = rv[0] if kind == "score" else ("B" if rv.upper().startswith("B+") else "W")
    return ("HA%s|KM%s" % (hv, km), kind, winner)

def pass_a_items(sub):
    """Yield (name_key, data_bytes) for one work unit."""
    if SRC == "ogs_csv":
        import csv as _csv
        path = os.path.join(ROOT, sub)
        with open(path, encoding="utf-8", errors="replace", newline="") as fh:
            rd = _csv.reader(fh)
            h = next(rd)
            isg = h.index("sgf_content")
            for i, row in enumerate(rd):
                if len(row) > isg:
                    yield ("%s#%d" % (sub, i), row[isg].encode("utf-8", "replace"))
        return
    if SRC == "ogs":
        with tarfile.open(ROOT, "r:gz") as tf:
            for m in tf:
                if m.isfile() and m.name.lower().endswith(".sgf"):
                    f = tf.extractfile(m)
                    if f is not None:
                        yield (m.name, f.read())
    else:
        base = os.path.join(ROOT, sub)
        for dp, dn, fn in os.walk(base):
            dn.sort()
            for f in sorted(fn):
                if SRC == "fox" and not f.endswith(".sgf"):
                    continue
                p = os.path.join(dp, f)
                try:
                    yield (p, open(p, "rb").read())
                except Exception:
                    yield (p, None)

def passA(sub):
    idx_path = os.path.join(WORK, "idx_%s.tsv" % sub.replace("/", "_"))
    reasons = collections.Counter(); re_raw = collections.Counter(); stat = collections.defaultdict(collections.Counter)
    passing = 0; files = 0
    with open(idx_path, "w", encoding="utf-8", newline="") as ix:
        for name, data in pass_a_items(sub):
            files += 1
            if data is None:
                reasons["read_error"] += 1; continue
            qs = quick_stat(data)
            if qs:
                key, kind, winner = qs
                stat[key]["games"] += 1
                if kind == "score":
                    stat[key]["score_games"] += 1
                    stat[key]["score_black_wins"] += int(winner == "B")
                else:
                    stat[key]["resign_games"] += 1
                    stat[key]["resign_black_wins"] += int(winner == "B")
            reason, info = analyze(data)
            if reason:
                reasons[reason] += 1
                if reason == "re_excluded_draw_or_other":
                    re_raw[info] += 1
                continue
            if info["mh"] in G_TEST:
                reasons["test_overlap_games"] += 1; continue
            passing += 1
            ix.write("\t".join([info["mh"], name, info["date"], clean(info["pb"]), clean(info["pw"]),
                                info["rank"], info["kind"], info["moves"].decode("ascii", "replace")]) + "\n")
    return {"idx": idx_path, "reasons": reasons, "re_raw": re_raw, "stat": {k: dict(v) for k, v in stat.items()},
            "passing": passing, "files": files}

def read_index(path):
    with open(path, encoding="utf-8", newline="") as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) == 8:
                yield f

def passB(idx_path):
    counts = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, "9999"]))
    garbled = set(); bots = set(); garbled_side = 0; side_rows = 0
    for mh, p, date, pb, pw, rank, kind, moves in read_index(idx_path):
        if G_FIRST.get(mh) != p:
            continue
        for name in (pb, pw):
            if is_garbled(name):
                garbled.add(name); garbled_side += 1; continue
            if is_bot(name):
                bots.add(name); continue
            side_rows += 1
            c = counts[name][rank]
            c[0] += 1
            if date and date < c[1]:
                c[1] = date
    return {"counts": {n: dict(v) for n, v in counts.items()}, "garbled": garbled, "bots": bots,
            "garbled_side": garbled_side, "side_rows": side_rows}

def passC(idx_path):
    part = os.path.join(WORK, "part_%s.csv" % os.path.basename(idx_path)[4:-4])
    n = 0
    with open(part, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        for mh, p, date, pb, pw, rank, kind, moves in read_index(idx_path):
            if G_FIRST.get(mh) != p:
                continue
            wanted = [(nm, col) for nm, col in ((pb, "B"), (pw, "W")) if G_SEL.get(nm) == rank]
            if not wanted:
                continue
            sgf = "(;SZ[19]HD[0]" + moves + ")"
            lab = LABEL_FN(rank)
            for nm, color in wanted:
                gid = "%s_%s_%s" % (PFX, rank, hashlib.sha1((mh + color).encode()).hexdigest()[:16])
                w.writerow([PFX + "_" + nm, gid, lab, color, sgf, PFX, rank])
                n += 1
    return part, n

def main():
    t0 = time.time()
    global G_TEST, G_FIRST, G_SEL
    if SRC == "ogs_csv":
        subs = sorted(f for f in os.listdir(ROOT) if re.fullmatch(r"ogs_\d+[kd]_full\.csv", f))
    elif SRC == "ogs":
        subs = ["ogs"]
    elif SRC == "nngs":
        subs = sorted(d for d in os.listdir(ROOT) if d.isdigit())
    else:
        subs = [d for d in sorted(os.listdir(ROOT)) if re.fullmatch(r"(1|2|3|4|5|6|7|8|9|10|11|12)[kd]", d)]
    G_TEST = load_test_hashes()
    print("SRC", SRC, "subs", subs, "test", len(G_TEST), round(time.time() - t0), "s", flush=True)

    with Pool(min(len(subs), 16)) as pool:
        resA = pool.map(passA, subs)
    reasons = collections.Counter(); re_raw = collections.Counter(); stat = collections.defaultdict(collections.Counter)
    passing = 0; files = 0
    for r in resA:
        reasons.update(r["reasons"]); re_raw.update(r["re_raw"]); passing += r["passing"]; files += r["files"]
        for k, v in r["stat"].items():
            stat[k].update(v)
    idx_files = [r["idx"] for r in resA]
    print("pass A", files, "files", passing, "passing", round(time.time() - t0), "s", flush=True)

    for pth in idx_files:
        for row in read_index(pth):
            mh, p = row[0], row[1]
            if mh not in G_FIRST or p < G_FIRST[mh]:
                G_FIRST[mh] = p
    print("unique", len(G_FIRST), round(time.time() - t0), "s", flush=True)

    with Pool(min(len(idx_files), 16)) as pool:
        resB = pool.map(passB, idx_files)
    counts = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, "9999"]))
    garbled = set(); bots = set(); garbled_side = 0; side_rows = 0
    for r in resB:
        garbled |= r["garbled"]; bots |= r["bots"]; garbled_side += r["garbled_side"]; side_rows += r["side_rows"]
        for name, rk in r["counts"].items():
            for rank, (n, d) in rk.items():
                c = counts[name][rank]; c[0] += n
                if d < c[1]: c[1] = d
    with open(os.path.join(WORK, "bot_removed.txt"), "w", encoding="utf-8") as fh:
        for nm in sorted(bots):
            fh.write(nm + "\n")

    sel = {}; under30 = 0; rows_all = 0; rows_sel = 0
    by_rank = collections.Counter(); by_label = collections.Counter(); rank_map = {}
    for name, rk in counts.items():
        rows_all += sum(v[0] for v in rk.values())
        rank, (n, d) = min(rk.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
        if n < 30:
            under30 += 1; continue
        sel[name] = rank; rows_sel += n
        by_rank[rank] += 1
        lab = LABEL_FN(rank)
        by_label[lab] += 1
        rank_map[PFX + "_" + name] = IDX[lab]
    G_SEL = sel
    with open(os.path.join(WORK, "rank_map.json"), "w", encoding="utf-8") as fh:
        json.dump(rank_map, fh, ensure_ascii=False)
    print("selected", len(sel), "under30", under30, round(time.time() - t0), "s", flush=True)

    with Pool(min(len(idx_files), 16)) as pool:
        parts = pool.map(passC, idx_files)
    final = os.path.join(WORK, "%s_rule_acct.csv" % SRC)
    written = 0
    with open(final, "w", encoding="utf-8", newline="") as out:
        w = csv.writer(out)
        w.writerow(["player_id", "game_id", "rank", "color", "sgf_content", "source", "fox_rank"])
        for pth, n in parts:
            written += n
            with open(pth, encoding="utf-8", newline="") as fh:
                for row in csv.reader(fh):
                    w.writerow(row)
            os.remove(pth)

    stat_out = {k: {**v, "score_black_win_rate": round(v.get("score_black_wins", 0) / v["score_games"], 4) if v.get("score_games") else None,
                    "resign_black_win_rate": round(v.get("resign_black_wins", 0) / v["resign_games"], 4) if v.get("resign_games") else None}
                for k, v in stat.items()}
    summary = {
        "source": SRC,
        "files_scanned": files,
        "reasons_excluded": dict(reasons),
        "re_excluded_top": re_raw.most_common(40),
        "games_passing_game_rules": passing,
        "games_unique_after_dedupe": len(G_FIRST),
        "duplicate_games_removed": passing - len(G_FIRST),
        "garbled_names_distinct": len(garbled),
        "garbled_side_rows_removed": garbled_side,
        "bot_names_removed": len(bots),
        "bot_removed_list_file": os.path.join(WORK, "bot_removed.txt"),
        "bot_keep_list": sorted(BOT_KEEP),
        "side_rows_after_garbled_bot_removed": side_rows,
        "accounts_before_rule5": len(counts),
        "accounts_under30_dropped": under30,
        "accounts_selected": len(sel),
        "rows_dropped_rule5": rows_all - rows_sel,
        "accounts_by_rank_selected": dict(by_rank),
        "accounts_by_official_label": dict(by_label),
        "output_csv": final,
        "output_rows": written,
        "rank_map_file": os.path.join(WORK, "rank_map.json"),
        "same_rank_HA_KM_stats": stat_out,
        "seconds": round(time.time() - t0),
    }
    json.dump(summary, open(os.path.join(WORK, "%s_summary.json" % SRC), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ("accounts_selected", "output_rows", "seconds")}), flush=True)

if __name__ == "__main__":
    main()
