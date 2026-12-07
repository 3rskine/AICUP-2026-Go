# T1 外部資料過濾（Fox／OGS／NNGS → `ext_clean.npz`）

原始棋譜的下載連結見根目錄 README。依下列順序執行，每步都輸出 summary.json，可和 `expected/` 中 169 原始執行的計數對照。

| 步驟 | 程式 | 內容 | 來源 |
|---|---|---|---|
| 1 | `rule_generic.py` | 19 路、≥50 手、只留中盤勝或數子結束、雙方同段、刪亂碼名與 BOT、刪 2–9 子讓子棋、與官方測試集去重；每帳號只留局數最多的段位 | 169 原始程式 |
| 2 | `window180.py` | 每帳號 180 天滑動視窗，取局數最多的視窗（同分取最早），保留 ≥30 局的帳號 | 原程式未留存，依 summary 記錄的規則重寫 |
| 3 | `ext_label.py label` → `csv` | 讓子／貼目規則：Fox HA≥1 刪除、其餘 HD0；OGS 無讓子且 KM∈{5.5,6.5,7,7.5,8} → HD0，(HA1 且 KM0.5) 或 (無讓子且 KM∈{0,0.5}) → HD1，其餘刪除；NNGS 只留無讓子，KM5.5 → HD0、KM0.5 → HD1，其餘刪除 | 169 原始程式 |
| 4 | `ext_npz.py` | 合併成 `ext_clean.npz` | 169 原始程式 |

```bash
export T1_TEST_DIR=<官方 T1 測試集 CSV 目錄>
SRC=fox  ROOT=<Fox sgf 目錄>          WORK=filter/fox_v2  python rule_generic.py
SRC=ogs  ROOT=<sgfs-by-date.tar.gz>   WORK=filter/ogs_v2  python rule_generic.py
SRC=nngs ROOT=<NNGS 解壓目錄>          WORK=filter/nngs_v2 python rule_generic.py
for s in fox ogs nngs; do SRC=$s WORK=filter/${s}_v2 python window180.py; done
python ext_label.py label && python ext_label.py csv && python ext_npz.py
```

`ext_label.py`、`ext_npz.py` 內的路徑（`/data/t1_resume/...`）請改成上面的 `filter/` 與輸出目錄。

## 169 原始執行的計數（`expected/`）

| 來源 | 視窗前帳號 | 保留帳號 | 保留局數 |
|---|---:|---:|---:|
| Fox | 68,091 | 55,632 | 4,263,421 |
| OGS | 5,417 | 4,317 | 336,643 |
| NNGS | 見 `expected/nngs_win180_summary.json` | | |

最終 `ext_clean.npz` 的 SHA-256 為 `2dbdab41…a68a8`（4,626,238 列、60,346 位棋手）。

第 2 步是依規則重寫，未在原始資料上重跑比對；重跑後若帳號數或局數和 `expected/` 不同，以 `expected/` 為準並回報差異。

## 抽樣驗證（2026-12-08）

從公開連結下載 Fox `5d/5d2.7z`、NNGS 全檔、OGS `sgfs-by-date.tar.gz` 前 300 MB，各隨機抽 5,000 局（`verify_subset.py`），與正式訓練資料 `ext_clean.npz`（sha256 `2dbdab41…`）比對：

| 檢查 | Fox | NNGS | OGS |
|---|---:|---:|---:|
| 被單局規則刪掉、卻出現在訓練資料（應為 0） | 0 / 500 | 0 / 3,886 | 0 / 73 |
| 通過單局規則且在訓練資料中 | 738 | 288 | 0 |
| 通過但不在：段位非帳號主段位 | 0 | 166 | — |
| 通過但不在：落在帳號視窗外 | 121 | 158 | — |
| 通過但不在：帳號在樣本中沒有被保留的局 | 2,503 | 237 | — |
| 通過、同段位、在視窗內卻不在（違規） | 0 | 0 | — |
| 帳號內被保留的局日期跨度 ≤179 天 | 151 / 151 | 59 / 59 | — |

結論：抽樣結果是正式訓練資料的子集，規則與訓練資料一致。OGS 樣本中沒有通過單局規則的局，只驗證了刪除方向。
