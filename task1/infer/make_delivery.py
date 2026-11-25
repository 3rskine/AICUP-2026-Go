"""組出 T1 v2 交付檔（1600 列）：舊題 800 列（v1 提交檔）＋ 新題 800 列（pub2 + priv2 推論結果）。

用法（在 repo 根目錄）：
    python members/3rskine/code/T-435-t1-full-refit/eval/make_delivery.py \
        --v1 task1_player_id/submission_task1.csv \
        --pub2 <out>/preds_pub2_t1_29.csv --priv2 <out>/preds_priv2_t1_29.csv \
        --out <out>/delivery_1600.csv

檢查（不通過就不寫檔）：
  - v1 恰 800 列；pub2 + priv2 合計恰 800 題，且兩池題目不重疊、與 v1 不重疊
  - 合計 1600 列，question_id 不重複
  - 每列 top_1..top_5 為 5 個不同候選
  - 輸出 UTF-8 無 BOM、LF 換行
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

HEADER = ["question_id", "top_1", "top_2", "top_3", "top_4", "top_5"]


def read_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if header != HEADER:
            raise SystemExit(f"{path}：表頭不符 {header}")
        rows = [r for r in reader if r]
    for r in rows:
        if len(r) != 6:
            raise SystemExit(f"{path}：列欄位數不是 6：{r}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", type=Path, required=True)
    ap.add_argument("--pub2", type=Path, required=True)
    ap.add_argument("--priv2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    v1 = read_rows(a.v1)
    pub2 = read_rows(a.pub2)
    priv2 = read_rows(a.priv2)
    print(f"v1 {len(v1)} 列；pub2 {len(pub2)} 列；priv2 {len(priv2)} 列")

    if len(v1) != 800:
        raise SystemExit(f"v1 應為 800 列，實際 {len(v1)}")
    if len(pub2) + len(priv2) != 800:
        raise SystemExit(f"新題應合計 800 題，實際 {len(pub2) + len(priv2)}")

    all_q = [r[0] for r in v1] + [r[0] for r in pub2] + [r[0] for r in priv2]
    if len(set(all_q)) != len(all_q):
        raise SystemExit("question_id 有重複（v1、pub2、priv2 之間或內部）")

    for name, rows in (("v1", v1), ("pub2", pub2), ("priv2", priv2)):
        for r in rows:
            cands = r[1:]
            if len(set(cands)) != 5:
                raise SystemExit(f"{name} 題 {r[0]} 的 5 個候選不是 5 個不同值：{cands}")

    combined = v1 + pub2 + priv2
    if len(combined) != 1600:
        raise SystemExit(f"合計應為 1600 列，實際 {len(combined)}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(combined)

    raw = a.out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "不應有 BOM"
    assert b"\r\n" not in raw, "不應有 CRLF"
    print(f"已寫出 {a.out}：1600 列，UTF-8 無 BOM，LF")
    print(f"sha256 {hashlib.sha256(raw).hexdigest()}")


if __name__ == "__main__":
    main()
