import collections
import json

d = json.load(open(r"D:\ext_verify\cand_dump.json", encoding="utf-8"))
by = collections.defaultdict(list)
for src, pid, date, rank, passed, found in d:
    if passed:
        by[(src, pid)].append((date[:10], rank, found))
res = collections.defaultdict(collections.Counter)
ex = []
for (src, pid), g in by.items():
    f = [x for x in g if x[2]]
    if not f:
        res[src]["absent_account_has_no_found_game_in_sample"] += sum(1 for x in g if not x[2])
        continue
    ranks = {x[1] for x in f}
    lo = min(x[0] for x in f)
    hi = max(x[0] for x in f)
    res[src]["found"] += len(f)
    for date, rank, found in g:
        if found:
            continue
        if rank not in ranks:
            res[src]["absent_other_rank"] += 1
        elif not (lo <= date <= hi):
            res[src]["absent_outside_found_date_span"] += 1
        else:
            res[src]["VIOLATION_absent_inside_span_same_rank"] += 1
            if len(ex) < 10:
                ex.append((src, pid, date, rank, lo, hi))
print(json.dumps({k: dict(v) for k, v in res.items()}, indent=1))
print(ex)

import datetime
span = collections.Counter()
for (src, pid), g in by.items():
    f = sorted(datetime.date.fromisoformat(x[0]) for x in g if x[2] and len(x[0]) == 10)
    if len(f) >= 2:
        days = (f[-1] - f[0]).days
        span[src + ("_le179" if days <= 179 else "_GT179")] += 1
print(dict(span))
