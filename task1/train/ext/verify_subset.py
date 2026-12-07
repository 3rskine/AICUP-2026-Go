"""抽樣驗證：公開原始棋譜經 T1 外部過濾規則後，是否為正式訓練資料 ext_clean.npz 的子集。

單局規則（rule_generic.analyze、亂碼名／BOT、ext_label.decide 讓子貼目）在抽樣上可完整判斷；
帳號層規則（每帳號一段位、180 天視窗 ≥30 局）需帳號全部棋譜，抽樣上無法判斷。

檢查：
  P1 通過單局規則、且該帳號在 ext_clean 中的局 → 列出在 / 不在 ext_clean（不在的可能被帳號層規則刪掉）
  P2 被單局規則刪掉、且該帳號在 ext_clean 中的局 → 必須全部不在 ext_clean（出現一局就是規則不一致）
  P3 在 ext_clean 中找到的局 → 必須全部通過單局規則（等同 P2）
"""
import collections
import glob
import importlib.util
import json
import os
import sys
import tarfile
import zlib

import numpy as np

REPO = sys.argv[1]  # AICUP-2026-Go-Engineering
RAW = sys.argv[2]   # D:\ext_verify\raw
NPZ_DIR = sys.argv[3]  # D:\AICUP_FINAL\t1_ext_clean
EXT = os.path.join(REPO, "task1", "train", "ext")
sys.path[:0] = [os.path.join(REPO, "task1", "l1"), os.path.join(REPO, "task1", "l1", "tools")]
os.environ.setdefault("NOPE_DIR", os.path.join(REPO, "task1"))
import l1_gpu_metric as g  # noqa: E402

g.WORKERS = 4


def load_rule(src):
    os.environ.update(SRC=src, ROOT=RAW, WORK=os.path.join(RAW, "_work"))
    spec = importlib.util.spec_from_file_location("rule_" + src, os.path.join(EXT, "rule_generic.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def decide(src, km, ha):
    """與 ext_label.decide 相同（km、ha 由 SGF 取得）。"""
    if src == "fox":
        return 0 if ha in (None, 0) else None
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
        return {5.5: 0, 0.5: 1}.get(km)
    return None


def km_ha(rule, data):
    m = rule.KMX.search(data)
    km = None
    if m:
        try:
            km = round(float(m.group(1).decode("ascii", "replace").strip()), 2)
        except ValueError:
            km = "BAD"
    m = rule.HA.search(data)
    ha = int(m.group(1)) if m else None
    return km, ha


def iter_sgf(src, limit):
    n = 0
    if src == "ogs":
        try:
            with tarfile.open(os.path.join(RAW, "ogs_head.tar.gz"), "r|gz") as tf:
                for m in tf:
                    if m.isfile() and m.name.lower().endswith(".sgf"):
                        yield m.name, tf.extractfile(m).read()
                        n += 1
                        if n >= limit:
                            return
        except (EOFError, tarfile.ReadError, zlib.error, OSError):
            return  # 只下載了前段，讀到截斷處為止
    else:
        import random
        root = os.path.join(RAW, src + "_x")
        pat = "*.sgf" if src == "fox" else "*"
        files = sorted(p for p in glob.glob(os.path.join(root, "**", pat), recursive=True) if os.path.isfile(p))
        random.Random(20261208).shuffle(files)
        for p in files[:limit]:
            with open(p, "rb") as fh:
                yield p, fh.read()


def main():
    limit = int(os.environ.get("LIMIT_PER_SOURCE", "5000"))
    pid_list = json.load(open(os.path.join(NPZ_DIR, "pid_players_ext.json"), encoding="utf-8"))
    pid_of = {p: i for i, p in enumerate(pid_list)}

    cand = []  # (src, pid, color, sgf, passed, reason)
    report = {}
    for src in ("fox", "ogs", "nngs"):
        rule = load_rule(src)
        c = collections.Counter()
        for name, data in iter_sgf(src, limit):
            c["games_read"] += 1
            reason, info = rule.analyze(data)
            km, ha = km_ha(rule, data)
            if reason is None:
                hd = decide(src, km, ha)
                if hd is None:
                    reason = "hd_rule_deleted"
            sides = []
            pb = rule.PBX.search(data)
            pw = rule.PWX.search(data)
            for m, col in ((pb, "B"), (pw, "W")):
                nm = rule.name_of(m.group(1)) if m else ""
                if not nm:
                    continue
                side_reason = reason
                if side_reason is None and (rule.is_garbled(nm) or rule.is_bot(nm)):
                    side_reason = "garbled_or_bot"
                sides.append((rule.PFX + "_" + rule.clean(nm), col, side_reason))
            mv = rule.MOVE.findall(data)
            moves = b"".join(b";" + col + b"[" + xy + b"]" for col, xy in mv).decode("ascii", "replace")
            hd_val = decide(src, km, ha) if km not in (None, "BAD") or src == "fox" else None
            sgf = "(;SZ[19]HD[%d]%s)" % (hd_val if hd_val in (0, 1) else 0, moves)
            dm = rule.DTX.search(data); brm = rule.BRX.search(data)
            gdate = dm.group(1).decode() if dm else ""; grank = rule.lvl_rank(brm.group(1) if brm else None) or ""
            for pid, col, side_reason in sides:
                if pid in pid_of and len(mv) > 0:
                    cand.append((src, pid, col, sgf, side_reason is None, side_reason or "pass", gdate, grank))
                    c["sides_pid_in_ext_" + ("pass" if side_reason is None else "reject")] += 1
        report[src] = dict(c)
        print(src, json.dumps(report[src], ensure_ascii=False), flush=True)

    # 只載入候選帳號的列
    want = {pid_of[x[1]] for x in cand}
    with np.load(os.path.join(NPZ_DIR, "ext_clean.npz")) as z:
        pidx = z["pid_idx"]
        rows = np.nonzero(np.isin(pidx, np.fromiter(want, dtype=np.int32)))[0]
        coords = z["coords"][rows]
        side = z["side"][rows]
    have = collections.defaultdict(set)
    for r, c_, s_ in zip(rows, coords, side):
        have[int(pidx[r])].add(c_.tobytes() + s_.tobytes())

    tasks = [(i, col, sgf, int(sgf[11])) for i, (_, _, col, sgf, _, _, _, _) in enumerate(cand)]
    cc, ss, _, _ = g._extract_compact_list(tasks)

    res = collections.defaultdict(collections.Counter)
    bad = []
    dump = []
    for i, (src, pid, col, sgf, passed, why, gdate, grank) in enumerate(cand):
        found = (cc[i].tobytes() + ss[i].tobytes()) in have[pid_of[pid]]
        dump.append([src, pid, gdate, grank, int(passed), int(found)])
        key = ("P1_pass_" if passed else "P2_reject_") + ("found" if found else "absent")
        res[src][key] += 1
        if not passed and found:
            res[src]["P2_reject_found_reason_" + why] += 1
            if len(bad) < 20:
                bad.append({"src": src, "pid": pid, "reason": why})
    json.dump(dump, open(os.path.join(RAW, "..", "cand_dump.json"), "w", encoding="utf-8"), ensure_ascii=False)
    out = {"per_source_scan": report, "match": {k: dict(v) for k, v in res.items()}, "violations_sample": bad}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    json.dump(out, open(os.path.join(RAW, "..", "verify_result.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
