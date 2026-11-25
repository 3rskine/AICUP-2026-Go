"""SWA 權重平均匯出工具。

功能：
1. 讀取多個訓練 checkpoint（dict，含 "model" 鍵），對浮點張量做算術平均；
   非浮點張量（如 num_batches_tracked、d4_perm）直接取最後一個 checkpoint 的值。
2. 可選：以 --bn-npz 做 BN 重校準（重置 BN 統計量後，用訓練資料的隨機批次以累積平均重新估計）。
3. 只把 model 權重與少量中繼資訊存成小檔，供後續推論使用。

用法範例：
  python swa_export.py --ckpts a.pt b.pt c.pt --out swa.pt
  python swa_export.py --ckpts a.pt b.pt c.pt --out swa.pt --bn-npz train_compact_clean.npz --bn-batches 200 --bn-batch-size 256 --l1-dir <含 l1_gpu_metric.py 的資料夾>
  python swa_export.py --selftest
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import NoReturn

import numpy as np
import torch

# BN 重校準需要的 npz 鍵
NPZ_KEYS = ("s72_mean", "s72_std", "coords", "side", "s72", "meta")
# GoPlayerNet 的 embedding 維度，與 T-435 訓練設定一致
EMB_DIM = 384
# BN 重校準的隨機種子，固定以利重現
BN_SEED = 0


def die(msg: str) -> NoReturn:
    """印出中文錯誤訊息並以非零代碼結束。"""
    sys.exit(f"錯誤：{msg}")


def load_model_state(path: str) -> tuple[dict, dict]:
    """讀取一個 checkpoint，只取出 "model" 的 state_dict 與中繼資訊 meta。

    meta 含 epoch、best_loss、arc_base_m、arc_col_m（後兩者取自 config 的 final_arc_*_m）。
    checkpoint 內的 optimizer、scheduler 等狀態不保留，以免記憶體與輸出檔過大。
    """
    if not Path(path).is_file():
        die(f"找不到 checkpoint 檔案：{path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        die(f"checkpoint 格式不符（缺少 'model' 鍵）：{path}")
    state = ckpt["model"]
    if not isinstance(state, dict):
        die(f"checkpoint 的 'model' 不是 state_dict（dict）：{path}")
    cfg = ckpt.get("config") if isinstance(ckpt.get("config"), dict) else {}
    meta = {
        "epoch": ckpt.get("epoch"),
        "best_loss": ckpt.get("best_loss"),
        "arc_base_m": cfg.get("final_arc_base_m"),
        "arc_col_m": cfg.get("final_arc_col_m"),
    }
    return state, meta


def check_meta(metas: list[dict], paths: list[str]) -> None:
    """確認各 checkpoint 的 arc margin 一致（不一致代表不是同一組訓練設定，直接中止）。

    epoch 與 best_loss 允許不同（各 ckpt 本來就是不同時點），只印出供人工檢視。
    """
    for key in ("arc_base_m", "arc_col_m"):
        vals = [m[key] for m in metas]
        if any(v is None for v in vals):
            print(f"警告：{key} 在部分 checkpoint 的 config 中不存在，略過此項檢查")
            continue
        if len(set(vals)) != 1:
            die(f"{key} 不一致，拒絕平均：{list(zip(paths, vals))}")
    for m, p in zip(metas, paths):
        if m["best_loss"] is None:
            print(f"警告：{p} 沒有 best_loss 欄位")


def check_compatible(states: list[dict], paths: list[str]) -> None:
    """確認所有 checkpoint 的鍵、形狀、dtype 完全一致，不一致就以清楚的錯誤結束。"""
    ref = states[0]
    for path, st in zip(paths[1:], states[1:]):
        if set(st.keys()) != set(ref.keys()):
            missing = sorted(set(ref.keys()) - set(st.keys()))
            extra = sorted(set(st.keys()) - set(ref.keys()))
            die(f"model 鍵與第一個 checkpoint 不一致：{path}（缺少 {missing[:5]}，多出 {extra[:5]}）")
        for k, ref_t in ref.items():
            t = st[k]
            if not isinstance(ref_t, torch.Tensor) or not isinstance(t, torch.Tensor):
                die(f"鍵 '{k}' 不是張量：{paths[0]} 或 {path}")
            if ref_t.shape != t.shape:
                die(f"鍵 '{k}' 的形狀不一致：{tuple(ref_t.shape)}（{paths[0]}）與 {tuple(t.shape)}（{path}）")
            if ref_t.dtype != t.dtype:
                die(f"鍵 '{k}' 的 dtype 不一致：{ref_t.dtype}（{paths[0]}）與 {t.dtype}（{path}）")


def average_state_dicts(states: list[dict]) -> tuple[dict, int, int]:
    """對多個 state_dict 做 SWA 平均。

    - 浮點張量：以 float32 累加求算術平均，最後轉回原本的 dtype。
    - 非浮點張量（如 num_batches_tracked、d4_perm）：複製最後一個 checkpoint 的值。
    回傳 (平均後的 state_dict, 平均的張量數, 複製的張量數)。
    """
    n = len(states)
    last = states[-1]
    out: dict = {}
    n_avg = 0
    n_copy = 0
    for k, ref_t in states[0].items():
        if ref_t.is_floating_point():
            acc = torch.zeros(ref_t.shape, dtype=torch.float32)
            for st in states:
                acc += st[k].to(torch.float32)
            acc /= n
            out[k] = acc.to(ref_t.dtype)
            n_avg += 1
        else:
            out[k] = last[k].clone()
            n_copy += 1
    return out, n_avg, n_copy


def load_metric_module(l1_dir: Path):
    """依檔案路徑載入 l1_gpu_metric.py，並把 l1_dir 與 l1_dir/tools 放到 sys.path 最前面。"""
    metric_file = l1_dir / "l1_gpu_metric.py"
    if not metric_file.is_file():
        die(f"--l1-dir 底下找不到 l1_gpu_metric.py：{metric_file}")
    os.environ["L1_DIR"] = str(l1_dir)
    # 逐一插到最前面，所以 l1_dir 最後會位於 sys.path[0]，tools 緊接在後
    for p in (str(l1_dir / "tools"), str(l1_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("l1m", metric_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules["l1m"] = module
    spec.loader.exec_module(module)
    return module


def recalibrate_bn(avg_state: dict, l1_dir: Path, npz_path: Path, n_batches: int, batch_size: int) -> dict:
    """用訓練 npz 的隨機批次重新估計 BN 統計量，回傳重校準後的 state_dict（CPU 張量）。"""
    metric = load_metric_module(l1_dir)

    # 每個鍵只從 npz 讀一次到記憶體（z[k] 每次存取都會重新讀檔）
    with np.load(npz_path) as z:
        missing = [k for k in NPZ_KEYS if k not in z.files]
        if missing:
            die(f"npz 缺少必要的鍵：{missing}")
        s72_mean = z["s72_mean"]
        s72_std = z["s72_std"]
        coords = z["coords"]
        side = z["side"]
        s72 = z["s72"]
        meta = z["meta"]

    model = metric.GoPlayerNet(s72_mean, s72_std, emb_dim=EMB_DIM).cuda()
    model.load_state_dict(avg_state, strict=True)

    # 重置所有 BN 的 running 統計量，改用累積平均（momentum=None）
    n_bn = 0
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None
            n_bn += 1
    print(f"BN 重校準：重置 {n_bn} 個 BN 層，批次數 {n_batches}，每批 {batch_size} 筆")

    n_rows = coords.shape[0]
    bs = min(batch_size, n_rows)
    rng = np.random.default_rng(BN_SEED)
    torch.manual_seed(BN_SEED)

    model.train()
    with torch.no_grad():
        for _ in range(n_batches):
            rows = np.sort(rng.choice(n_rows, size=bs, replace=False))
            c = torch.from_numpy(coords[rows].astype(np.int64)).cuda()
            sd = torch.from_numpy(side[rows]).cuda()
            st = torch.from_numpy(s72[rows]).cuda()
            mt = torch.from_numpy(meta[rows]).cuda()
            sym = torch.randint(0, 8, (len(rows),)).cuda()
            model(c, sd, st, mt, sym_ids=sym)
    model.eval()

    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def verify_readback(path: Path, expected: dict) -> None:
    """存檔後重新讀回，檢查鍵與形狀一致、浮點張量無 NaN／Inf；任一失敗即中止（檔案保留供檢查）。"""
    z = torch.load(path, map_location="cpu", weights_only=False)
    st = z["model"]
    if set(st.keys()) != set(expected.keys()):
        die(f"讀回檢查失敗：鍵不一致（{path}）")
    bad = []
    for k, ref in expected.items():
        t = st[k]
        if t.shape != ref.shape or t.dtype != ref.dtype:
            die(f"讀回檢查失敗：鍵 '{k}' 的形狀或 dtype 與輸入不同（{path}）")
        if t.is_floating_point() and not torch.isfinite(t).all():
            bad.append(k)
    if bad:
        die(f"讀回檢查失敗：下列張量含 NaN／Inf：{bad[:5]}（共 {len(bad)} 個，{path}）")
    print(f"讀回檢查通過：{len(st)} 個張量，浮點張量皆為有限值")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SWA：平均多個 checkpoint 的 model 權重，可選 BN 重校準，匯出只含 model 權重的小檔。")
    p.add_argument("--ckpts", nargs="+", metavar="CKPT", help="要平均的 checkpoint 路徑（至少一個）")
    p.add_argument("--out", help="輸出檔路徑（不可與輸入 checkpoint 相同）")
    p.add_argument("--bn-npz", help="提供時會做 BN 重校準，所用的 npz 需含 coords、side、s72、meta、s72_mean、s72_std")
    p.add_argument("--bn-batches", type=int, default=200, help="BN 重校準的批次數（預設 200）")
    p.add_argument("--bn-batch-size", type=int, default=256, help="BN 重校準每批的樣本數（預設 256）")
    p.add_argument("--l1-dir", help="含 l1_gpu_metric.py 的資料夾；使用 --bn-npz 時必填，其下的 tools 資料夾也會加入 sys.path")
    p.add_argument("--selftest", action="store_true", help="執行內建自我測試後結束（不需要 GPU）")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.selftest:
        _selftest()
        return 0

    if not args.ckpts:
        die("需要 --ckpts（至少一個 checkpoint）")
    if not args.out:
        die("需要 --out（輸出檔路徑）")
    if args.bn_batches < 1 or args.bn_batch_size < 1:
        die("--bn-batches 與 --bn-batch-size 必須大於等於 1")

    out_path = Path(args.out)
    if any(Path(p).resolve() == out_path.resolve() for p in args.ckpts):
        die("--out 不可與輸入的 checkpoint 相同，以免覆蓋原檔")

    if args.bn_npz:
        if not args.l1_dir:
            die("使用 --bn-npz 時必須同時提供 --l1-dir")
        if not Path(args.bn_npz).is_file():
            die(f"找不到 npz 檔案：{args.bn_npz}")
        # 先檢查 GPU，避免平均完才發現無法做 BN 重校準
        if not torch.cuda.is_available():
            die("BN 重校準需要 CUDA GPU，但目前 cuda 不可用（未產生任何輸出）")

    states: list[dict] = []
    metas: list[dict] = []
    for p in args.ckpts:
        st, meta = load_model_state(p)
        states.append(st)
        metas.append(meta)
        print(f"已讀取：{p}（epoch={meta['epoch']} best_loss={meta['best_loss']} "
              f"arc_base_m={meta['arc_base_m']} arc_col_m={meta['arc_col_m']}）")

    check_meta(metas, args.ckpts)
    check_compatible(states, args.ckpts)
    avg, n_avg, n_copy = average_state_dicts(states)
    states = None  # 釋放各 checkpoint 的 model 權重

    bn_done = False
    if args.bn_npz:
        avg = recalibrate_bn(avg, Path(args.l1_dir), Path(args.bn_npz), args.bn_batches, args.bn_batch_size)
        bn_done = True

    payload = {
        "model": avg,
        "epoch": metas[-1]["epoch"],  # 最後一個 checkpoint 的 epoch
        "swa_from": list(args.ckpts),
        "swa_meta": metas,
        "bn_recalibrated": bn_done,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    verify_readback(out_path, avg)

    print(f"完成：平均 {n_avg} 個浮點張量，複製 {n_copy} 個非浮點張量")
    print(f"BN 重校準：{'是' if bn_done else '否'}")
    print(f"輸出：{out_path}（{size_mb:.2f} MB）")
    return 0


def _check(cond: bool, msg: str) -> None:
    """自我測試用的檢查（不用 assert，以免 -O 時被略過）。"""
    if not cond:
        raise AssertionError(f"selftest 失敗：{msg}")


def _expect_exit(fn, keyword: str) -> None:
    """確認 fn 會以 SystemExit 結束，且錯誤訊息含有 keyword。"""
    try:
        fn()
    except SystemExit as e:
        _check(keyword in str(e.code), f"錯誤訊息應含 '{keyword}'，實際為 {e.code}")
        return
    raise AssertionError(f"selftest 失敗：預期結束但沒有結束（{keyword}）")


def _selftest() -> None:
    """內建自我測試：用假 checkpoint 驗證平均、dtype 還原、非浮點複製、錯誤偵測，
    並跑一次完整的 main 流程（不含 BN 重校準，不需 GPU）。"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        float_vals = [[1.0, 2.0, 3.0], [3.0, 4.0, 9.0], [5.0, 0.0, 6.0]]
        half_vals = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
        int_vals = [5, 7, 11]
        epochs = [10, 11, 12]
        paths: list[str] = []
        for i in range(3):
            state = {
                "w": torch.tensor(float_vals[i], dtype=torch.float32),
                "h": torch.tensor(half_vals[i], dtype=torch.float16),
                "nbt": torch.tensor(int_vals[i], dtype=torch.int64),
            }
            p = tmp_dir / f"fake_{i}.pt"
            torch.save({"model": state, "arc_base": {"dummy": torch.zeros(2)}, "epoch": epochs[i]}, p)
            paths.append(str(p))

        # 1. 直接測試平均函式
        states = [load_model_state(p)[0] for p in paths]
        check_compatible(states, paths)
        avg, n_avg, n_copy = average_state_dicts(states)
        _check(n_avg == 2 and n_copy == 1, f"平均/複製張量數應為 2/1，實際為 {n_avg}/{n_copy}")
        _check(avg["w"].dtype == torch.float32, "float32 張量的 dtype 應保持 float32")
        _check(torch.allclose(avg["w"], torch.tensor([3.0, 2.0, 6.0])), f"float32 平均錯誤：{avg['w']}")
        _check(avg["h"].dtype == torch.float16, "float16 張量應轉回 float16")
        _check(torch.allclose(avg["h"].float(), torch.tensor([3.0, 4.0])), f"float16 平均錯誤：{avg['h']}")
        _check(avg["nbt"].dtype == torch.int64 and int(avg["nbt"]) == 11, f"非浮點張量應取最後一個值 11，實際為 {avg['nbt']}")

        # 1b. arc margin 不一致時應拒絕；一致時通過
        m_ok = [{"epoch": 1, "best_loss": 1.0, "arc_base_m": 0.3, "arc_col_m": 0.25}] * 2
        check_meta(m_ok, ["a", "b"])
        m_bad = [dict(m_ok[0]), dict(m_ok[0], arc_base_m=0.2)]
        _expect_exit(lambda: check_meta(m_bad, ["a", "b"]), "arc_base_m")

        # 1c. 讀回檢查應抓到 NaN
        nan_state = {"w": torch.tensor([1.0, float("nan")])}
        torch.save({"model": nan_state}, tmp_dir / "nan.pt")
        _expect_exit(lambda: verify_readback(tmp_dir / "nan.pt", nan_state), "NaN")
        torch.save({"model": {"w": torch.tensor([1.0, 2.0])}}, tmp_dir / "ok.pt")
        verify_readback(tmp_dir / "ok.pt", {"w": torch.tensor([1.0, 2.0])})

        # 2. 形狀、鍵、dtype 不一致時應以錯誤結束
        bad_shape = {"w": torch.zeros(4), "h": states[0]["h"], "nbt": states[0]["nbt"]}
        _expect_exit(lambda: check_compatible([states[0], bad_shape], [paths[0], "bad_shape.pt"]), "形狀")
        missing_key = {"w": states[0]["w"]}
        _expect_exit(lambda: check_compatible([states[0], missing_key], [paths[0], "missing_key.pt"]), "缺少")
        bad_dtype = {"w": states[0]["w"].to(torch.float64), "h": states[0]["h"], "nbt": states[0]["nbt"]}
        _expect_exit(lambda: check_compatible([states[0], bad_dtype], [paths[0], "bad_dtype.pt"]), "dtype")

        # 3. 完整 main 流程（含輸出目錄自動建立）
        out = tmp_dir / "sub" / "swa.pt"
        rc = main(["--ckpts", *paths, "--out", str(out)])
        _check(rc == 0, f"main 應回傳 0，實際為 {rc}")
        exported = torch.load(out, map_location="cpu", weights_only=False)
        _check(set(exported.keys()) == {"model", "epoch", "swa_from", "swa_meta", "bn_recalibrated"}, f"輸出鍵不正確：{sorted(exported.keys())}")
        _check(len(exported["swa_meta"]) == 3 and exported["swa_meta"][0]["epoch"] == 10, "swa_meta 應記錄 3 個 ckpt 的 meta")
        _check(exported["epoch"] == 12, f"epoch 應為最後一個 ckpt 的 12，實際為 {exported['epoch']}")
        _check(exported["swa_from"] == paths, "swa_from 應記錄所有輸入 checkpoint 路徑")
        _check(exported["bn_recalibrated"] is False, "未提供 --bn-npz 時 bn_recalibrated 應為 False")
        _check(torch.allclose(exported["model"]["w"], torch.tensor([3.0, 2.0, 6.0])), "輸出檔的 float 平均錯誤")
        _check(exported["model"]["nbt"].dtype == torch.int64 and int(exported["model"]["nbt"]) == 11, "輸出檔的非浮點張量錯誤")

    print("selftest 通過：平均、dtype 還原、非浮點複製、鍵/形狀/dtype 檢查、完整 CLI 輸出皆正確")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    sys.exit(main())
