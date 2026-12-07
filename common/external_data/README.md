# 外部資料前處理（Fox／OGS／NNGS）

T1 最終提交用到外部棋譜；T2 最終提交只用官方資料，下面的 T2 程式屬於未採用的實驗。本資料夾放「原始棋譜 → AICUP 格式 CSV」這一段的程式。

## 資料來源

| 來源 | 原始檔 | 授權 |
|---|---|---|
| Fox | `featurecat/go-dataset`（7z 分卷，依段位） | GPL-3.0 |
| OGS | OGS 2021 `sgfs-by-date.tar.gz` | 依 OGS 釋出條款 |
| NNGS | `NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z` | 依原釋出條款 |

原始檔不放在 repo 內，請自行下載。

## 程式

| 檔案 | 用途 |
|---|---|
| `full_convert.py` | 全量轉換：`--job fox|ogs|nngs`，輸出 `<來源>_<段位>_full.csv` 與 summary.json |
| `fox_convert_v2.py` | Fox SGF 解析與移動雜湊（`full_convert.py` 會載入它） |
| `convert_ogs_nngs.py` | OGS／NNGS 依官方段位分箱抽樣（每段位上限 `--per-rank`、每人上限 `--per-player`） |

輸出 CSV 欄位：`player_id, game_id, rank, color, sgf_content, source, fox_rank`。

## 環境變數

- `EXT_DATA_ROOT`：外部資料根目錄（預設 `./ext_data`），底下放 `ogs2021/`、`nngs/`、`official_test_overlap/official_test_move_hashes.txt.gz`、`fox_code/fox_convert_v2.py`。
- `FOX_SGF_DIR`：Fox 解壓後的 `sgf/<段位>/` 目錄。

## 執行

```
python -I full_convert.py --job fox --ranks 1d
python -I full_convert.py --job ogs
python -I full_convert.py --job nngs
python -I convert_ogs_nngs.py --sources ogs nngs --out-dir <輸出資料夾>
```

## 共同過濾

- 19 路、主線手數下限、讓子規則依來源而定（見程式內 `game_filter`）。
- 與官方測試集移動雜湊重疊的棋局一律刪除（去重）。
- 段位對應：T-450 標籤（見程式內 `FOX_MAP`、`OGS_MAP`、`NNGS_MAP`）。

## 下游

- T2（實驗，未用於最終提交）：`task2/pipeline/external_filters/filter_fox_tol.py`、`filter_nngs_tol.py` → `task2/pipeline/postproc_and_trees/e4/build_ext_shards.py`。
- T1：外部 CSV → `ext_clean.npz`（套用 T1 外部資料規則）→ `task1/train/build_clean_npz.py` 併入官方資料。

## 已知缺口

- **T1 的 CSV → `ext_clean.npz` 建置程式（含 T1 外部過濾規則）不在本 repo。** 原本在遠端主機上執行，本機找不到原始碼。目前只保留輸出檔的雜湊：
  `ext_clean.npz` sha256 `2dbdab41d7f560c534672a8edfb66472f2feb0420028f95b3a484f8464fa68a8`，4,626,238 列、60,346 位棋手。
- OGS 沒有獨立的 T2 容忍度過濾程式（Fox、NNGS 有）。
