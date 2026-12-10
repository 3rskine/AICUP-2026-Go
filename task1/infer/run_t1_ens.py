"""T1 多 checkpoint 集成推論（延伸 run_t1_infer.py，本檔不修改原檔）。

組合（與 run_t1_infer 的 T1-29 相同，但 NN 部分可多 ckpt 集成，且不做 DSL）：
  nn_ens = 依 mode 決定（見下）
  base   = CSLS20(W_NN * nn_ens + (1 - W_NN) * symb)
  final  = base + 0.30 * row_z(CSLS20(NCD local_d4 K120 zlib))
  final += LR_W * base.std() * lr_z

模式（--mode）：
  score      ：nn = Σ w_i row_z(nn_i)；LR 每個 ckpt 各自訓練後加權（舊名 score，即 ens_score_z）
  score_raw  ：nn = Σ w_i nn_i（原始 NN 矩陣加權，不 row_z）；LR 同 score
  concat     ：nn 同 score；LR 只訓練一次，特徵 = 各 ckpt 的 [qzb_i, qzc_i] 乘 sqrt(w_i) 後串接（舊 concat）
  concat_cos ：nn = 各 ckpt 的 L2 正規化 [qzb,qzc] 乘 sqrt(w_i) 後串接，直接算 cosine（= Σ w_i cos_i）；LR 同 concat
單一 ckpt 時四種模式的 nn 都等於 nn_mix（concat_cos 例外：為單模 cosine）。

快取分離（--cache-dir）：
  推論時把每個 ckpt、每個 set 的 qzb/czb/qzc/czc（L2 正規化 float32）、nn_mix、qids、cids 存成
  <cache-dir>/<ckpt_stem>_<set>.npz。之後用 --from-cache --cache-names 讀快取，不載入模型、不做 TTA，
  只做融合；讀取時會 assert 池名、query_ids、cand_ids 與官方符號分數的 ID 順序完全一致，不一致就中止。

單一 ckpt、score 模式、--lr-w X 時，delivery_1600.csv 與 run_t1_infer.py --ckpt X --lr-w X --post-t 0 位元一致
（前提：該 ckpt 的 embedding 本來就已是單位長度，L2 正規化不改變數值；result.json 的 norm_dev 會記錄偏差）。
只做推論，不做反向傳播；模型計算全部在 GPU（若有）。

用法：
  推論並快取：
    python run_t1_ens.py --ckpts a.pt b.pt [c.pt] --weights ... --mode score --lr-w 0.7 --out <輸出資料夾> --cache-dir <快取資料夾>
  只從快取融合（不載模型）：
    python run_t1_ens.py --from-cache --cache-dir <快取資料夾> --cache-names a b c --weights ... --mode concat_cos --lr-w 0.7 --out <輸出資料夾>
輸出：preds_pub2_t1_29.csv、preds_priv2_t1_29.csv、delivery_1600.csv、result.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

B = Path(__file__).resolve().parent
MODES = ("score", "score_raw", "concat", "concat_cos")
LR_CONCAT_MODES = ("concat", "concat_cos")


def _load_base():
    """以檔案路徑匯入 run_t1_infer.py（只執行模組頂層，不執行其 main）。"""
    spec = importlib.util.spec_from_file_location("run_t1_infer_base", B / "run_t1_infer.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


ri = _load_base()  # 重用常數、sha256()、load()、pool_logreg()
W_NN, NCD_WEIGHT, CSLS_K, EMB = ri.W_NN, ri.NCD_WEIGHT, ri.CSLS_K, ri.EMB
SETS = ("pub2", "priv2")


def load_set(which: str):
    """與 run_t1_infer.score_set 相同：載入 NN 特徵與符號分數，並檢查 ID 順序。"""
    compact = dict(np.load(ri.OFF / "nn_cache" / f"official_{which}_compact.npz", allow_pickle=False))
    scores = dict(np.load(ri.OFF / "sym_cache" / f"official_{which}_scores.npz", allow_pickle=False))
    if not (np.array_equal(compact["qids"], scores["qids"]) and np.array_equal(compact["cids"], scores["cids"])):
        raise SystemExit(f"{which}: NN／符號的 ID 順序不同")
    qids = [str(x) for x in scores["qids"].tolist()]
    cids = [str(x) for x in scores["cids"].tolist()]
    return compact, scores, qids, cids


def ncd_matrix(which: str, nq: int, nc: int) -> np.ndarray:
    """與 run_t1_infer.score_set 相同的 NCD 矩陣（CSLS 與 row_z 在組合時才套用）。"""
    with np.load(ri.NCD / f"{which}_len_local_d4_K120_zlib.npz", allow_pickle=False) as L:
        lengths = dict(L)
    c_dc = lengths["c_dc"].astype(np.float64)
    c_gq = np.maximum(lengths["c_gq"].astype(np.float64)[:, None], 1.0)
    owners = lengths["q_owner"]
    gain = -(lengths["c_dc_gq"].astype(np.float64) - c_dc) / c_gq
    if gain.shape[1] != nc or len(lengths["c_xq"]) != nq or len(owners) != gain.shape[0]:
        raise SystemExit(f"{which}: NCD 快取形狀不符")
    ncd = np.zeros((nq, nc), dtype=np.float64)
    np.add.at(ncd, owners, gain)
    ncd /= np.maximum(np.bincount(owners, minlength=nq), 1)[:, None]
    return ncd


def l2n(x: np.ndarray) -> np.ndarray:
    """逐列 L2 正規化，輸出 float32。"""
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cos_concat(nn_list: list[dict], w: list[float], q_sl, c_sl) -> np.ndarray:
    """concat_cos：各 ckpt 的 [qzb,qzc] 先 L2 正規化再乘 sqrt(w_i) 串接，內積即 Σ w_i cos_i。
    快取的 embedding 是逐列（compact 列），先依 q_slices／c_slices 對每題取平均，再正規化後算 cosine。"""
    def agg(x, sl):
        return np.stack([x[s:e].mean(0) for s, e in sl])
    qx = np.concatenate([math.sqrt(wi) * l2n(agg(np.concatenate([e["qzb"], e["qzc"]], 1), q_sl)) for wi, e in zip(w, nn_list)], 1)
    cx = np.concatenate([math.sqrt(wi) * l2n(agg(np.concatenate([e["czb"], e["czc"]], 1), c_sl)) for wi, e in zip(w, nn_list)], 1)
    return qx.astype(np.float64) @ cx.astype(np.float64).T


def combine(which, sd, per, w, mode, lr_w, sym, device):
    """把多個 ckpt 的 NN 結果、符號分數、NCD、邏輯迴歸組成最終分數矩陣（未做 DSL）。"""
    compact = sd["compact"]
    nn_list = [p["emb"][which] for p in per]
    single = len(per) == 1

    if mode == "concat_cos":
        nn_ens = nn_list[0]["nn_mix"] if single else cos_concat(nn_list, w, compact["q_slices"], compact["c_slices"])
    elif mode == "score_raw":
        nn_ens = nn_list[0]["nn_mix"] if single else sum(wi * e["nn_mix"] for wi, e in zip(w, nn_list))
    else:  # score / concat：多 ckpt 時各 nn_mix 先 row_z 再加權
        if single:
            nn_ens = nn_list[0]["nn_mix"]
        else:
            nn_ens = None
            for wi, e in zip(w, nn_list):
                term = wi * sym.row_z(e["nn_mix"])
                nn_ens = term if nn_ens is None else nn_ens + term

    base = sym.csls(W_NN * nn_ens + (1.0 - W_NN) * sd["symb"], CSLS_K)
    final = base + NCD_WEIGHT * sym.row_z(sym.csls(sd["ncd"], CSLS_K))

    if lr_w > 0:
        if mode not in LR_CONCAT_MODES:
            # score / score_raw：每個 ckpt 各自的邏輯迴歸，先 row_z(CSLS) 再依權重加總
            lr_z = None
            for wi, e in zip(w, nn_list):
                lp = ri.pool_logreg(np.concatenate([e["qzb"], e["qzc"]], 1),
                                    np.concatenate([e["czb"], e["czc"]], 1),
                                    compact["q_slices"], compact["c_slices"], device)
                term = wi * sym.row_z(sym.csls(lp, CSLS_K))
                lr_z = term if lr_z is None else lr_z + term
        else:
            # concat / concat_cos：各 ckpt 的 [qzb_i, qzc_i] 乘 sqrt(w_i) 後串接，只訓練一次
            qx = np.concatenate([math.sqrt(wi) * np.concatenate([e["qzb"], e["qzc"]], 1)
                                 for wi, e in zip(w, nn_list)], 1)
            cx = np.concatenate([math.sqrt(wi) * np.concatenate([e["czb"], e["czc"]], 1)
                                 for wi, e in zip(w, nn_list)], 1)
            lp = ri.pool_logreg(qx, cx, compact["q_slices"], compact["c_slices"], device)
            lr_z = sym.row_z(sym.csls(lp, CSLS_K))
        final = final + lr_w * base.std() * lr_z
    return final


def save_cache(cache_dir: Path, stem: str, which: str, e: dict, qids, cids, ck_sha: str) -> None:
    """寫入單一 ckpt、單一 set 的快取（embedding 已 L2 正規化；nn_mix 為原始 float64 矩陣）。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache_dir / f"{stem}_{which}.npz",
             qzb=e["qzb"].astype(np.float32), czb=e["czb"].astype(np.float32),
             qzc=e["qzc"].astype(np.float32), czc=e["czc"].astype(np.float32),
             nn_mix=np.asarray(e["nn_mix"], dtype=np.float64),
             qids=np.array(qids), cids=np.array(cids),
             pool=np.array(which), ckpt=np.array(stem), ckpt_sha256=np.array(ck_sha),
             epoch=np.array(-1 if e.get("epoch") is None else int(e["epoch"])))


def load_cache(cache_dir: Path, stem: str, which: str, qids, cids) -> dict:
    """讀取單一快取並檢查池名與 ID 順序；不一致就中止。"""
    f = cache_dir / f"{stem}_{which}.npz"
    if not f.is_file():
        raise SystemExit(f"找不到快取：{f}")
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if str(d["pool"]) != which:
        raise SystemExit(f"快取池名不符：{f} 為 {d['pool']}，應為 {which}")
    if not (list(map(str, d["qids"])) == qids and list(map(str, d["cids"])) == cids):
        raise SystemExit(f"快取 ID 順序與官方符號分數不一致：{f}")
    return {"qzb": d["qzb"], "czb": d["czb"], "qzc": d["qzc"], "czc": d["czc"],
            "nn_mix": d["nn_mix"], "epoch": int(d["epoch"]) if int(d["epoch"]) >= 0 else None,
            "ckpt_sha256": str(d["ckpt_sha256"])}


def check_preds(path: Path, qids: list[str], cids: list[str]) -> dict:
    """預測檔檢查：列數、ID 順序與 qids 完全一致、無空值、無重複 ID、top_1..5 為互異的候選。"""
    import csv
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if rows[0] != ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]:
        raise SystemExit(f"{path}：表頭不符")
    body = rows[1:]
    if len(body) != len(qids):
        raise SystemExit(f"{path}：列數 {len(body)} 與題數 {len(qids)} 不符")
    if [r[0] for r in body] != qids:
        raise SystemExit(f"{path}：question_id 順序或內容與官方題目不符")
    cset = set(cids)
    for r in body:
        if any(x == "" for x in r) or len(set(r[1:])) != 5 or not set(r[1:]) <= cset:
            raise SystemExit(f"{path}：列內容不合法：{r}")
    return {"rows": len(body), "ok": True}


def main():
    t0 = time.perf_counter()
    ap = argparse.ArgumentParser(description="T1 多 checkpoint 集成推論（支援快取分離與四種融合）")
    ap.add_argument("--ckpts", type=Path, nargs="+", default=None, help="推論模式：一個以上的 ckpt（.pt）")
    ap.add_argument("--from-cache", action="store_true", help="只從 --cache-dir 讀快取融合，不載入模型")
    ap.add_argument("--cache-dir", type=Path, default=None, help="寫入（推論時）或讀取（--from-cache）快取的資料夾")
    ap.add_argument("--cache-names", nargs="+", default=None, help="--from-cache 時的快取名稱（即 ckpt 檔名主幹），順序即權重順序")
    ap.add_argument("--weights", type=float, nargs="+", default=None,
                    help="每個 ckpt 的權重；預設等權，會自動正規化成和為 1")
    ap.add_argument("--mode", choices=list(MODES), default="score",
                    help="score：nn 先 row_z 再加權；score_raw：nn 原值加權；concat：LR 合併訓練；concat_cos：cosine 串接")
    ap.add_argument("--lr-w", type=float, default=0.5,
                    help="每池邏輯迴歸權重；0 = 關閉")
    ap.add_argument("--out", type=Path, required=True, help="輸出資料夾")
    a = ap.parse_args()

    if a.from_cache:
        if a.cache_dir is None or not a.cache_names:
            raise SystemExit("--from-cache 需要 --cache-dir 與 --cache-names")
        names = list(a.cache_names)
        ckpts = None
    else:
        if not a.ckpts:
            raise SystemExit("推論模式需要 --ckpts")
        ckpts = list(a.ckpts)
        for c in ckpts:
            if not c.is_file():
                raise SystemExit(f"找不到 ckpt：{c}")
        names = [c.stem for c in ckpts]
    if len(set(names)) != len(names):
        raise SystemExit(f"ckpt 名稱重複，快取會互相覆蓋：{names}")
    k = len(names)
    if a.weights is None:
        raw = [1.0] * k
    else:
        raw = list(a.weights)
        if len(raw) != k:
            raise SystemExit(f"--weights 數量 {len(raw)} 與模型數 {k} 不符")
        if any(not (x > 0) for x in raw):
            raise SystemExit(f"--weights 必須全為正數：{raw}")
    total = sum(raw)
    w = [x / total for x in raw]  # 單一 ckpt 時為 1.0
    a.out.mkdir(parents=True, exist_ok=True)

    # 與 run_t1_infer.main 相同的載入順序：scorer → 還原 L1_DIR → metric／sym
    scorer = ri.load("ext50_scorer_328", B / "score_ext50_ncd_tuning.py")
    os.environ["L1_DIR"] = str(ri.L1)
    sys.path[:0] = [str(ri.L1), str(ri.L1 / "tools")]
    metric = ri.load("l1_gpu_metric_328", ri.L1 / "l1_gpu_metric.py")
    sym = ri.load("l1_symbolic_328", ri.L1 / "l1_symbolic_solve.py")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"推論裝置：{device}；模型數：{k}；模式：{a.mode}；權重：{[round(x, 6) for x in w]}；lr-w：{a.lr_w}；來源：{'快取' if a.from_cache else '推論'}", flush=True)

    with np.load(ri.L1 / "nn_cache" / "train_compact.npz", allow_pickle=False) as tr:
        s72_mean, s72_std = tr["s72_mean"], tr["s72_std"]

    # 每個 set 的 compact、符號分數、NCD（與 ckpt 無關，只算一次）
    sets = {}
    for which in SETS:
        compact, scores, qids, cids = load_set(which)
        symb = sym.compute_named_bundles(scores)["symb_unp"]
        ncd = ncd_matrix(which, *symb.shape)
        sets[which] = {"compact": compact, "qids": qids, "cids": cids, "symb": symb, "ncd": ncd}

    cache_dir = a.cache_dir
    norm_dev = 0.0
    per = []
    if a.from_cache:
        # B：每個快取都要與官方 ID 順序一致（load_cache 內檢查），池名也一致
        for nm in names:
            emb = {}
            for which in SETS:
                sd = sets[which]
                d = load_cache(cache_dir, nm, which, sd["qids"], sd["cids"])
                emb[which] = d
            per.append({"ckpt": nm, "epoch": emb["pub2"]["epoch"], "emb": emb, "ckpt_sha256": emb["pub2"]["ckpt_sha256"]})
        print(f"快取讀取完成：{names}（ID 順序與池名皆一致）", flush=True)
    else:
        # 每個 ckpt 載入一次，算兩個 set 的 embedding 與 nn_mix，並快取在記憶體中
        for i, ck in enumerate(ckpts):
            tc = time.perf_counter()
            model = metric.GoPlayerNet(s72_mean, s72_std, emb_dim=EMB).to(device)
            state = torch.load(ck, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"], strict=True)
            model.eval()
            epoch = state.get("epoch")
            del state
            ck_sha = ri.sha256(ck)
            emb = {}
            for which in SETS:
                compact = sets[which]["compact"]
                qzb, czb, qzc, czc = scorer.extract_embeddings_dim(model, compact, device, n_tta=8, emb_dim=EMB)
                qzb, czb, qzc, czc = (np.asarray(x) for x in (qzb, czb, qzc, czc))
                # 記錄原始範數偏差，再做 L2 正規化（已是單位長度時數值不變）
                for x in (qzb, czb, qzc, czc):
                    norm_dev = max(norm_dev, float(np.abs(np.linalg.norm(x.astype(np.float64), axis=1) - 1.0).max()))
                qzb, czb, qzc, czc = l2n(qzb), l2n(czb), l2n(qzc), l2n(czc)
                nv = metric.score_neural_pool(qzb, czb, qzc, czc, compact)
                nn_mix = 0.70 * (0.65 * nv["nn_cent"] + 0.35 * nv["nn_samec"]) + 0.30 * (0.65 * nv["nn_g2g"] + 0.35 * nv["nn_g2g_col"])
                e = {"qzb": qzb, "czb": czb, "qzc": qzc, "czc": czc, "nn_mix": nn_mix, "epoch": epoch}
                emb[which] = e
                if cache_dir is not None:
                    save_cache(cache_dir, names[i], which, e, sets[which]["qids"], sets[which]["cids"], ck_sha)
            per.append({"ckpt": ck, "epoch": epoch, "emb": emb, "ckpt_sha256": ck_sha})
            print(f"[{i + 1}/{k}] {ck.name} epoch={epoch} 完成（{time.perf_counter() - tc:.1f}s）", flush=True)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if cache_dir is not None:
            print(f"快取已寫入：{cache_dir}", flush=True)

    # 組合、寫預測檔、檢查
    preds, rep_sets = {}, {}
    for which in SETS:
        sd = sets[which]
        final = combine(which, sd, per, w, a.mode, a.lr_w, sym, device)
        p = a.out / f"preds_{which}_t1_29.csv"
        scorer.write_preds(p, sd["qids"], sd["cids"], final)
        chk = check_preds(p, sd["qids"], sd["cids"])
        preds[which] = p
        rep_sets[which] = {"rows": chk["rows"], "sha256": ri.sha256(p)}
        print(f"{which}: rows={chk['rows']} sha256={rep_sets[which]['sha256']}（檢查通過）", flush=True)

    # 與 run_t1_infer.main 相同：呼叫 make_delivery.py 併成 1600 列（它本身也會檢查）
    dl = a.out / "delivery_1600.csv"
    subprocess.check_call([sys.executable, str(B / "make_delivery.py"), "--v1", str(B / "submission_task1_v1.csv"),
                           "--pub2", str(preds["pub2"]), "--priv2", str(preds["priv2"]), "--out", str(dl)])
    with dl.open(encoding="utf-8") as f:
        dl_lines = f.read().splitlines()
    if len(dl_lines) != 1601 or any(("" in ln.split(",")) for ln in dl_lines):
        raise SystemExit(f"delivery_1600.csv 列數或空值檢查失敗：{len(dl_lines) - 1} 列")
    dl_ids = [ln.split(",")[0] for ln in dl_lines[1:]]
    if len(set(dl_ids)) != len(dl_ids):
        raise SystemExit("delivery_1600.csv question_id 重複")

    rep = {
        "mode": a.mode,
        "lr_w": a.lr_w,
        "post_t": 0.0,
        "dsl": False,
        "source": "cache" if a.from_cache else "infer",
        "cache_dir": str(cache_dir) if cache_dir else None,
        "names": names,
        "weights": w,
        "weights_raw": raw,
        "ckpts": [str(c) for c in ckpts] if ckpts else None,
        "ckpt_sha256": [p["ckpt_sha256"] for p in per],
        "ckpt_epoch": [p["epoch"] for p in per],
        "norm_dev_max": norm_dev,
        "nn_mix_combine": {"score": "row_z_weighted", "score_raw": "raw_weighted", "concat": "row_z_weighted",
                           "concat_cos": "cos_concat"}[a.mode] if k > 1 else "raw",
        "device": str(device),
        "sets": rep_sets,
        "delivery_rows": len(dl_ids),
        "delivery_sha256": ri.sha256(dl),
        "runtime_sec": round(time.perf_counter() - t0, 1),
    }
    (a.out / "result.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"delivery_1600.csv sha256={rep['delivery_sha256']}（總耗時 {rep['runtime_sec']}s）", flush=True)


if __name__ == "__main__":
    main()
