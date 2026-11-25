"""T2 似然新成員：HumanSL 逐手 NLL 抽取（只做推論，不訓練）。

設定（2026-11-23 討論定案，見 members/3rskine/results/T-final-config/T2_OPEN_ISSUES.md D10–D13、N8、N11）：
- 範圍：每盤前 128 手（plies）中目標方的手，均勻抽 CAP 手（預設 24）。
- 剖面：rank_6k, rank_4k, rank_3k, rank_2k, rank_1k, rank_1d, rank_3d（補 3k、1k 提高 A–3D 解析度）。
- KataGo：主模型 b28 + humanv0，maxVisits=1，includePolicy。

輸入：官方 T2 題目 CSV（question_id,num_games,sgf_1..20,color_1..20），可多個。
輸出：<out>/rows.jsonl（每盤一列：split、question_id、game_idx、plies、nll[profile][ply]），可續跑。

用法：
  python extract_hsl_ll.py --out <DATA_ROOT>/hsl_ll/test --csv public=<path> --csv private=<path>
"""
from __future__ import annotations

import argparse, csv, json, math, os, re, subprocess, threading, time
from pathlib import Path

D = Path(os.environ.get("KATAGO_DATA", r"<WORKSPACE>\NOPE_AICUP\data"))
ENGINE = D / "katago_cuda121" / "katago.exe"
MAIN = D / "katago" / "kata1-b28c512nbt-s7382862592-d4374571218.bin.gz"
HUMAN = D / "katago" / "b18c384nbt-humanv0.bin.gz"
PROFILES = ("rank_6k", "rank_4k", "rank_3k", "rank_2k", "rank_1k", "rank_1d", "rank_3d")
MAX_PLY = 128
L = "ABCDEFGHJKLMNOPQRST"


def to_gtp(xy):
    if not xy or xy == "tt":
        return "pass"
    return f"{L[ord(xy[0]) - 97]}{19 - (ord(xy[1]) - 97)}"


def pol_index(gtp):
    if gtp == "pass":
        return 361
    return (19 - int(gtp[1:])) * 19 + L.index(gtp[0])


def parse(sgf, color, cap):
    mv = [(m.group(1), to_gtp(m.group(2))) for m in re.finditer(r";([BW])\[([a-s]{2}|tt|)\]", sgf)]
    ab = [to_gtp(x) for x in re.findall(r"AB((?:\[[a-s]{2}\])+)", sgf) for x in re.findall(r"\[([a-s]{2})\]", x)]
    km = re.search(r"KM\[([-0-9.]+)\]", sgf)
    own = [k for k in range(min(len(mv), MAX_PLY)) if mv[k][0] == color]
    if cap and len(own) > cap:
        own = sorted({own[round(j * (len(own) - 1) / (cap - 1))] for j in range(cap)})
    return {"moves": [list(x) for x in mv[:MAX_PLY]], "plies": own, "komi": float(km.group(1)) if km else 6.5,
            "initialStones": [["B", p] for p in ab]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", action="append", required=True, help="split=path")
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--dll-dir", type=Path, required=True, help="資料夾含 cudart/cublas/cudnn/nvrtc DLL")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.open(encoding="utf-8"):
            try:
                r = json.loads(line); done.add((r["split"], r["question_id"], r["game_idx"]))
            except Exception:
                pass
    csv.field_size_limit(10**9)
    games = []
    for spec in a.csv:
        split, path = spec.split("=", 1)
        with open(path, encoding="utf-8-sig", newline="") as f:
            for q in csv.DictReader(f):
                for i in range(1, int(q["num_games"]) + 1):
                    key = (split, q["question_id"], i)
                    if key in done or not q.get(f"sgf_{i}"):
                        continue
                    g = parse(q[f"sgf_{i}"], q[f"color_{i}"].upper(), a.cap)
                    if g["plies"]:
                        g["key"] = key; games.append(g)
    print(f"待抽 {len(games)} 盤（已完成 {len(done)}）", flush=True)
    if not games:
        return
    cfg_text = (D / "katago_cuda121" / "analysis_example.cfg").read_text(encoding="utf-8")
    for k, v in {"numAnalysisThreads": a.threads, "numSearchThreadsPerAnalysisThread": 1,
                 "nnMaxBatchSize": a.batch, "maxVisits": 1}.items():
        cfg_text, n = re.subn(rf"(?m)^\s*#?\s*{k}\s*=.*$", f"{k} = {v}", cfg_text, count=1)
        if not n:
            cfg_text += f"\n{k} = {v}\n"
    cfg_text = re.sub(r"(?m)^\s*(logFile|logDir|logDirDated)\s*=.*$", "", cfg_text)
    cfg_text += f'\nlogFile = {(a.out / "katago.log").as_posix()}\n'
    cfg = a.out / "extract.cfg"; cfg.write_text(cfg_text, encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = os.pathsep.join([str(a.dll_dir), str(D / "katago_cuda121"), env["PATH"]])
    p = subprocess.Popen([str(ENGINE), "analysis", "-config", str(cfg), "-model", str(MAIN), "-human-model", str(HUMAN)],
                         cwd=str(D / "katago_cuda121"), env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
    by_id = {f"{gi}": g for gi, g in enumerate(games)}
    pending = {gid: {"left": len(g["plies"]) * len(PROFILES), "nll": {pr: {} for pr in PROFILES}} for gid, g in by_id.items()}
    out_f = rows_path.open("a", encoding="utf-8")
    lock = threading.Lock(); finished = [0]; all_done = threading.Event()
    t0 = time.time()

    def reader():
        for line in p.stdout:
            r = json.loads(line)
            if "error" in r:
                print("KataGo error:", r, flush=True); all_done.set(); return
            gid, pr = r["id"].rsplit("|", 1)
            g = by_id[gid]; turn = int(r["turnNumber"])
            pol = r.get("humanPolicy")
            mv = g["moves"][turn][1]
            prob = float(pol[pol_index(mv)]) if isinstance(pol, list) and len(pol) == 362 else float("nan")
            st = pending[gid]
            st["nll"][pr][turn] = -math.log(max(prob, 1e-30))
            st["left"] -= 1
            if st["left"] == 0:
                split, qid, gi = g["key"]
                with lock:
                    out_f.write(json.dumps({"split": split, "question_id": qid, "game_idx": gi, "plies": g["plies"],
                                            "nll": {k: [v[t] for t in g["plies"]] for k, v in st["nll"].items()}}) + "\n")
                    out_f.flush(); finished[0] += 1
                    if finished[0] % 500 == 0:
                        el = time.time() - t0
                        print(f"{finished[0]}/{len(games)} 盤，{finished[0]/el:.2f} 盤/秒", flush=True)
                del pending[gid]
                if not pending:
                    all_done.set(); return

    threading.Thread(target=reader, daemon=True).start()
    for gid, g in by_id.items():
        for pr in PROFILES:
            p.stdin.write(json.dumps({"id": f"{gid}|{pr}", "moves": g["moves"], "initialStones": g["initialStones"],
                                      "rules": "japanese", "komi": g["komi"], "boardXSize": 19, "boardYSize": 19,
                                      "analyzeTurns": g["plies"], "maxVisits": 1, "includePolicy": True,
                                      "overrideSettings": {"humanSLProfile": pr}}) + "\n")
    p.stdin.flush()
    all_done.wait()
    p.kill(); out_f.close()
    print(f"完成 {finished[0]} 盤，{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
