"""T1 外部資料第二步：每個帳號 180 天滑動視窗。

原始程式未留存，依 169 備份中 `<src>_win180_summary.json` 記錄的規則重寫：
    "per account sliding 180 days by DT; max games; tie -> earliest start; keep >=30"

輸入（`rule_generic.py` 的輸出，放在 WORK 目錄）：
    idx_*.tsv              mh, path, date, pb, pw, rank, kind, moves
    <src>_rule_acct.csv    player_id, game_id, rank, color, sgf_content, source, fox_rank
輸出（`ext_label.py` 的輸入）：
    win180/<src>_win180_rows.csv      player_id, date, game_hash, path, platform_rank, kind, color
    win180/<src>_win180_summary.json

用法：SRC=fox|ogs|nngs WORK=<rule_generic 的輸出目錄> python window180.py
"""
import collections
import csv
import datetime
import glob
import hashlib
import json
import os
import sys

csv.field_size_limit(sys.maxsize)

SRC = os.environ["SRC"]
WORK = os.environ["WORK"]
PFX = "ogs" if SRC.startswith("ogs") else SRC
DAYS = 180
MIN_GAMES = 30


def clean(s):
    return s.replace("\t", " ").replace("\n", " ").strip()


def parse_date(s):
    try:
        return datetime.date.fromisoformat(s[:10])
    except ValueError:
        return None


def best_window(dates):
    """回傳 (起始日, 局數)：180 天內局數最多的視窗，同分取最早起始。"""
    ds = sorted(dates)
    best_start, best_n = ds[0], 0
    j = 0
    for i, start in enumerate(ds):
        end = start + datetime.timedelta(days=DAYS - 1)
        if j < i:
            j = i
        while j < len(ds) and ds[j] <= end:
            j += 1
        if j - i > best_n:
            best_start, best_n = start, j - i
    return best_start, best_n


def main():
    # rule_acct 已套用：同 movehash 只留第一次出現、刪亂碼名與 BOT、每帳號只留選定段位。
    # 以 (player_id, game_id) 對照，視窗只計入 rule_acct 裡真的保留的那幾局。
    accounts = {}
    kept_games = set()
    with open(os.path.join(WORK, "%s_rule_acct.csv" % SRC), encoding="utf-8", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for r in rd:
            accounts.setdefault(r[0], r[2])
            kept_games.add((r[0], r[1]))

    games = collections.defaultdict(list)
    missing_dt = 0
    for idx in sorted(glob.glob(os.path.join(WORK, "idx_*.tsv"))):
        with open(idx, encoding="utf-8", newline="") as fh:
            for line in fh:
                mh, path, date, pb, pw, rank, kind, _moves = line.rstrip("\n").split("\t")
                for name, color in ((pb, "B"), (pw, "W")):
                    pid = "%s_%s" % (PFX, clean(name))
                    gid = "%s_%s_%s" % (PFX, rank, hashlib.sha1((mh + color).encode()).hexdigest()[:16])
                    if (pid, gid) not in kept_games:
                        continue
                    d = parse_date(date)
                    if d is None:
                        missing_dt += 1
                        continue
                    games[pid].append((d, mh, path, rank, kind, color))

    out_dir = os.path.join(WORK, "win180")
    os.makedirs(out_dir, exist_ok=True)
    rows_csv = os.path.join(out_dir, "%s_win180_rows.csv" % SRC)
    kept_acc = 0
    rows_kept = 0
    label_counts = collections.Counter()
    start_years = collections.Counter()
    with open(rows_csv, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["player_id", "date", "game_hash", "path", "platform_rank", "kind", "color"])
        for pid in sorted(games):
            g = games[pid]
            start, n = best_window([x[0] for x in g])
            if n < MIN_GAMES:
                continue
            end = start + datetime.timedelta(days=DAYS - 1)
            kept_acc += 1
            label_counts[accounts[pid]] += 1
            start_years[str(start.year)] += 1
            for d, mh, path, rank, kind, color in sorted(g):
                if start <= d <= end:
                    w.writerow([pid, d.isoformat(), mh, path, rank, kind, color])
                    rows_kept += 1

    summary = {
        "source_prefix": SRC,
        "selected_accounts_before_window": len(accounts),
        "accounts_kept": kept_acc,
        "accounts_dropped_under30_in_window": len(accounts) - kept_acc,
        "rows_kept": rows_kept,
        "missing_DT_deleted": missing_dt,
        "official_label_counts_kept": dict(label_counts),
        "window_start_year_accounts": dict(sorted(start_years.items())),
        "rows_csv": rows_csv,
        "window_rule": "per account sliding 180 days by DT; max games; tie -> earliest start; keep >=30",
    }
    with open(os.path.join(out_dir, "%s_win180_summary.json" % SRC), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
