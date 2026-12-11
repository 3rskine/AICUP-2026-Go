<h1 align="center">AI CUP 2026 秋季賽<br>圍棋棋力與風格預測競賽</h1>

<p align="center">兩個競賽的完整程式碼：資料處理、模型訓練、推論，以及最終提交檔的重現檢查。</p>

## 競賽與成績

| | 競賽 | Public Leaderboard | Private Leaderboard | 程式碼 |
|:---:|---|:---:|:---:|:---:|
| 一 | 從圍棋棋譜集辨識玩家（T1） | 0.848484 | **0.850899**（第 33 名／136） | [`task1/`](task1/) |
| 二 | 從圍棋棋譜預測玩家棋力等級（T2） | 0.6608562 | **0.626634**（第 82 名／175） | [`task2/`](task2/) |

各任務資料夾有自己的 README，說明訓練、推論與重現步驟。

## 其他隊伍的程式碼（競賽一）

| 名次 | 隊伍 | Private | 程式碼 |
|:---:|---|:---:|---|
| 1 | TEAM_11820 | 0.9341 | [bkttt0429/AI_CUP_2026-2](https://github.com/bkttt0429/AI_CUP_2026-2) |
| 2 | TEAM_11966 | 0.9256 | [fivefive55/aicup2026-go1](https://github.com/fivefive55/aicup2026-go1) |
| 4 | TEAM_11307 | 0.9234 | [AuricTW/aicup2026-go](https://github.com/AuricTW/aicup2026-go) |
| 6 | TEAM_10957 | 0.9180 | [ShawnChiu/ai-cup-gowho](https://github.com/ShawnChiu/ai-cup-gowho) |
| 21 | TEAM_10990 | 0.8855 | [goog-msft-fb-nflx-nvda-aapl/aicup2026-go-task1](https://github.com/goog-msft-fb-nflx-nvda-aapl/aicup2026-go-task1) |
| 33 | **本隊 TEAM_11659** | **0.8509** | 本 repo |

各隊做法與我們的逐項比較，見 [docs/T1_COMPARISON.md](docs/T1_COMPARISON.md)。

## Repo 結構

```text
AICUP-2026-Go/
├── task1/            T1 棋手辨識：train/（含 ext/ 外部資料過濾）、l1/、infer/、eval/
├── task2/            T2 段位預測：bundle/（重訓）、pipeline/（81 模型集成與兩路線混合）、shared/（模型機率檔）
├── common/           共用工具：評分器、機率檔格式檢查、切分；external_data/ 外部棋譜轉換
├── configs/          最終設定
├── tests/            單元測試
└── LICENSE           MIT
```

## 快速開始

**1. 取得程式碼**

```bash
git clone https://github.com/3rskine/AICUP-2026-Go.git
cd AICUP-2026-Go
pip install -r requirements.txt
```

**2. 下載權重**：到 [Release t1-final-v1](https://github.com/3rskine/AICUP-2026-Go/releases/tag/t1-final-v1) 下載附件，放在 `t1_work/`。

| 附件 | 大小 | 用途 |
|---|---:|---|
| `epoch_100.pt` | 540 MB | T1 模型 1（權重 0.50） |
| `A100_C6_SWA.pt`、`A100_preC6_SWA.pt` | 各 12 MB | T1 模型 2、3（權重 0.35、0.15），放到 `t1_work/swa/` |
| `t1-final-inference-inputs.zip` | 358 MB | T1 推論快取，解開到 `t1_work/` |
| `train_compact.npz` | 323 MB | 官方訓練資料快取，放到 `task1/l1/nn_cache/` |
| `SHA256SUMS.txt` | — | 各附件的 SHA-256 |

T2 不需下載：兩條路線的測試機率在 `task2/shared/final_blend/`，81 個模型的機率檔在 `task2/shared/t2_pool/`。

**3. 重現最終提交檔**

| 競賽 | 指令 | 環境 | 預期 SHA-256 |
|---|---|---|---|
| 一 | `T1_WORK_DIR=t1_work python task1/infer/run_t1_final_3m_duallr_ttt.py --ttt-weight 0.50 --lr-w 0.75 --out out_t1` | CUDA GPU，約 100 秒 | `b2ae93e7…f849` |
| 二 | `python task2/pipeline/blend_final_t2.py --probs-a task2/shared/final_blend/route_a_test_probs.csv --probs-b task2/shared/final_blend/route_b_test_probs.csv --ids task2/shared/final_blend/test_ids.csv --out-csv out_t2/submission_task2.csv` | CPU，數秒 | `f4912401…bbca` |

2026-12-08 從乾淨 clone 加 Release 重跑，兩份都和實際上傳的檔案逐位元組相同。T1 須在 GPU 上跑：CPU 上的 TTT 會讓 1600 列中 6 列的第 3–5 名順序不同。細節見 [task1/infer/README_final.md](task1/infer/README_final.md)、[task2/README.md](task2/README.md)。

## 資料與權重

- **官方資料**：請從主辦單位的 [aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset) 下載，本 repo 不附原始資料。
- **外部棋譜（只用於 T1）**：原始檔請自行下載，本 repo 只放轉換與過濾程式。

  | 來源 | 下載 | 授權 |
  |---|---|---|
  | Fox | [featurecat/go-dataset](https://github.com/featurecat/go-dataset) | GPL-3.0 |
  | OGS 2021 | [archive.org/details/ogs2021](https://archive.org/details/ogs2021)（`sgfs-by-date.tar.gz`） | 依原釋出條款 |
  | NNGS | [zenon/NNGS_SGF_Archive](https://github.com/zenon/NNGS_SGF_Archive)（`NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z`） | 依原釋出條款 |

  轉換程式在 [`common/external_data/`](common/external_data/)，過濾規則與抽樣驗證在 [`task1/train/ext/`](task1/train/ext/)。
- **過濾後的外部訓練資料** `ext_clean.npz`（4 GB，4,626,238 局、60,346 位棋手）放在 Hugging Face：[3rskine/AICUP-2026-Go-T1-ext-clean](https://huggingface.co/datasets/3rskine/AICUP-2026-Go-T1-ext-clean)。
- **T2 只用官方資料。**
- **模型權重**放在 GitHub Releases，不進 git。

## 授權

本隊程式碼採 [MIT 授權](LICENSE)。外部棋譜及其衍生資料依各來源授權（Fox 為 GPL-3.0）。
