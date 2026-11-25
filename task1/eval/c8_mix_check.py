"""C8：用 T1 模型估計外部帳號的混人比例（只推論，不訓練）。

做法：每個帳號取最多 --cap 盤，算 base embedding（L2 正規化），做 2-means（cosine），
用 silhouette 當「分成兩群」的分數。
- 陰性對照：官方棋手（player_id 可信，一人一個 ID）。
- 陽性對照：兩位同段位官方棋手各取 cap/2 盤，人工合成「混人帳號」。
- 門檻：陰性對照分數的 95 百分位。陽性對照高於門檻的比例 = 偵測率。
- 估計：Fox 帳號高於門檻的比例，扣掉陰性對照 5% 的誤報，再除以偵測率。

用法：
  python c8_mix_check.py --ckpt <epoch_xxx.pt> --npz <train_compact_merged.npz> --pids <pid_players_merged.json>
      --rank-map <rank_map_official.json> --out <dir>
"""
from __future__ import annotations

import argparse, importlib.util, json, os, sys
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

L1 = Path(os.environ.get("L1_DIR", r"<WORKSPACE>\NOPE_AICUP\__3090_bundle\l1"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


def score_account(z: np.ndarray, seed: int) -> float:
    if len(z) < 6:
        return float("nan")
    lab = KMeans(n_clusters=2, n_init=4, random_state=seed).fit_predict(z)
    if len(set(lab)) < 2 or min(np.bincount(lab)) < 2:
        return 0.0
    return float(silhouette_score(z, lab, metric="cosine"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--pids", type=Path, required=True)
    ap.add_argument("--rank-map", type=Path, required=True, help="官方棋手段位（合成陽性對照用同段位配對）")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=200, help="每組帳號數")
    ap.add_argument("--cap", type=int, default=40, help="每帳號最多幾盤")
    ap.add_argument("--min-games", type=int, default=30)
    ap.add_argument("--prefix", default="fox_", help="要檢查的外部來源前綴")
    ap.add_argument("--seed", type=int, default=20261124)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    os.environ["L1_DIR"] = str(L1)
    sys.path[:0] = [str(L1), str(L1 / "tools")]
    metric = load("l1_gpu_metric_c8", L1 / "l1_gpu_metric.py")
    zf = np.load(a.npz)
    z = {k: zf[k] for k in ("coords", "side", "s72", "meta", "pid_idx", "s72_mean", "s72_std")}  # npz 每次取 key 都會重讀，先載入一次
    pids = json.load(open(a.pids, encoding="utf-8"))
    rmap = json.load(open(a.rank_map, encoding="utf-8"))
    pid_idx = np.asarray(z["pid_idx"])
    order = np.argsort(pid_idx, kind="stable")
    bounds = np.searchsorted(pid_idx[order], np.arange(len(pids) + 1))
    rows_of = lambda p: order[bounds[p]:bounds[p + 1]]

    def bad_name(s):
        return "\ufffd" in s or "?" in s

    official = [i for i, p in enumerate(pids) if p in rmap and len(rows_of(i)) >= a.min_games]
    ext = [i for i, p in enumerate(pids) if p.startswith(a.prefix) and not bad_name(p) and len(rows_of(i)) >= a.min_games]
    print(f"官方可用 {len(official)}；{a.prefix} 乾淨名字可用 {len(ext)}", flush=True)

    neg = rng.choice(official, size=min(a.n, len(official)), replace=False).tolist()
    pos = []
    by_rank = {}
    for i in official:
        by_rank.setdefault(rmap[pids[i]], []).append(i)
    ranks = [r for r, v in by_rank.items() if len(v) >= 2]
    while len(pos) < a.n:
        r = ranks[rng.integers(len(ranks))]
        p1, p2 = rng.choice(by_rank[r], size=2, replace=False)
        pos.append((int(p1), int(p2)))
    test = rng.choice(ext, size=min(a.n, len(ext)), replace=False).tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = metric.GoPlayerNet(np.asarray(z["s72_mean"]), np.asarray(z["s72_std"]), emb_dim=384).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"], strict=True)
    model.eval()

    def embed(rows):
        rows = np.sort(np.asarray(rows))
        out = []
        with torch.no_grad():
            for s in range(0, len(rows), 256):
                r = rows[s:s + 256]
                c = torch.from_numpy(np.asarray(z["coords"][r]).astype(np.int64)).to(device)
                side = torch.from_numpy(np.asarray(z["side"][r])).to(device)
                s72 = torch.from_numpy(np.asarray(z["s72"][r])).to(device)
                meta = torch.from_numpy(np.asarray(z["meta"][r])).to(device)
                sym = torch.zeros(len(r), dtype=torch.long, device=device)
                zb, _ = model(c, side, s72, meta, sym_ids=sym)
                out.append(torch.nn.functional.normalize(zb.float(), dim=-1).cpu().numpy())
        return np.concatenate(out)

    def pick(i, k):
        r = rows_of(i)
        return rng.choice(r, size=min(k, len(r)), replace=False)

    res = {"neg": [], "pos": [], "test": []}
    for i in neg:
        res["neg"].append(score_account(embed(pick(i, a.cap)), a.seed))
    for p1, p2 in pos:
        res["pos"].append(score_account(embed(np.concatenate([pick(p1, a.cap // 2), pick(p2, a.cap // 2)])), a.seed))
    for i in test:
        res["test"].append(score_account(embed(pick(i, a.cap)), a.seed))
    print("分數計算完成", flush=True)

    neg_s = np.array(res["neg"]); pos_s = np.array(res["pos"]); tst = np.array(res["test"])
    thr = float(np.nanpercentile(neg_s, 95))
    fpr = float(np.nanmean(neg_s > thr))
    tpr = float(np.nanmean(pos_s > thr))
    flag = float(np.nanmean(tst > thr))
    est = (flag - fpr) / max(tpr - fpr, 1e-9)
    summary = {
        "ckpt": str(a.ckpt), "prefix": a.prefix, "n_neg": len(neg_s), "n_pos": len(pos_s), "n_test": len(tst),
        "cap": a.cap, "threshold_neg_p95": thr,
        "neg_silhouette_median": float(np.nanmedian(neg_s)), "pos_silhouette_median": float(np.nanmedian(pos_s)),
        "test_silhouette_median": float(np.nanmedian(tst)),
        "false_positive_rate": fpr, "detection_rate_synthetic_mix": tpr, "test_flag_rate": flag,
        "estimated_mixed_fraction": float(min(max(est, 0.0), 1.0)),
        "note": "估計值 = (Fox 標記率 - 誤報率) / (偵測率 - 誤報率)；合成混人是兩位同段位官方棋手各半，真實混人比例若不是各半，偵測率會不同。",
    }
    flagged = [pids[i] for i, s in zip(test, tst) if s > thr]
    (a.out / "c8_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.out / "c8_flagged.json").write_text(json.dumps(flagged, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(a.out / "c8_scores.npz", neg=neg_s, pos=pos_s, test=tst)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
