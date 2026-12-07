# AICUP 2026 Go — Methods & Engineering Repository

本倉庫收錄 **AI CUP 2026 圍棋（Go）雙任務** 的完整可重現工程程式碼、資料前處理、訓練與推論管線、驗證工具與單元測試。

> **研究紀錄與完整實驗檢討**：請參閱姊妹倉庫 `AICUP-2026-Go-Research`（包含 `FINAL_CONFIG.md`、完整消融實驗帳本、負面結果清單與技術債檢討）。

---

## 任務與最終成績

| 任務 | 目標 | 最終 Public LB | 關鍵最終管線 |
| :--- | :--- | :---: | :--- |
| **Task 1 (T1)** | 棋手辨識（從 600 位候選中找出同一棋手，Top-5 指數衰減計分） | **`0.84848484`** (Rank 31/136) | `GoPlayerNet` (3-model `0.50/0.35/0.15`) + 8-TTA + 50% 對稱 L2-SP TTT + Dual-Head 2304-dim Concat LR + `symb_unp` + NCD + CSLS20 |
| **Task 2 (T2)** | 段位預測（10 類 `D..6D`，容忍 ±1 段指數衰減計分） | **`0.6609`** | 81 合約 `caruana_geom_logpool` 集成，只用官方資料（`task2/pipeline/make_submission.py`） |

---

## 目錄結構

```text
AICUP-2026-Go-Engineering/
├── configs/                 # FINAL_CONFIG.md 與 T2 bundle 設定檔
├── common/                  # 共用驗證與切分工具 (check_submission, score_t2, stable_groupkfold)
├── task1/
│   ├── README.md            # T1 訓練與推論操作手冊
│   ├── train/               # GoPlayerNet 訓練、episodic_qg、資料清洗與快取建置
│   ├── l1/                  # L1 符號特徵提取與 GPU metric
│   ├── infer/               # 官方推論、NCD、多模型集成、Dual-Head Concat LR 與 TTT
│   └── eval/                # SWA 匯出、本地官方/外部驗證池建置與離線消融腳本
├── task2/
│   ├── README.md            # T2 訓練、合約推論與集成操作手冊
│   ├── bundle/              # T2 F0-6,8,9 全量重訓套件 (HSL-SetMIL, E5-SEResNet, ResNet-E4)
│   └── pipeline/            # 81 合約集成分支、外部過濾、後處理與最終混合解碼器
└── tests/                   # 合成單元測試與倉庫衛生檢查 (pytest)
```

---

## 資料來源（不附原始資料，請自行下載）

| 資料 | 用在 | 來源 |
|---|---|---|
| 官方資料 | T1、T2 | [AILAB-NDHU/aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset) |
| Fox 棋譜 | 只有 T1 | [featurecat/go-dataset](https://github.com/featurecat/go-dataset)（GPL-3.0） |
| OGS 2021 棋譜 | 只有 T1 | [archive.org/details/ogs2021](https://archive.org/details/ogs2021)（`sgfs-by-date.tar.gz`） |
| NNGS 棋譜 | 只有 T1 | 公開檔 `NNGS_all_SGF_files_packed_with_PPMd_in7zip.7z` |

外部棋譜轉換程式與過濾規則在 [common/external_data/](common/external_data/)。模型權重與推論所需快取放在 [Release t1-final-v1](https://github.com/3rskine/AICUP-2026-Go-Engineering/releases/tag/t1-final-v1)。

## 重現最終提交檔

| 任務 | 指令 | 預期 SHA-256 |
|---|---|---|
| T1 | 見 [task1/infer/README_final.md](task1/infer/README_final.md)（需 CUDA GPU） | `b2ae93e7…f849` |
| T2 | `python task2/pipeline/make_submission.py --out out/submission_task2.csv --final-json out/FINAL.json` | `65efa17d…66eb` |

2026-12-08 從乾淨 clone 重跑，兩份都逐位元相同。

---

## 快速開始

```bash
pip install -r requirements.txt
pytest -v
```

- 詳細 Task 1 操作流程請見 [task1/README.md](task1/README.md)。
- 詳細 Task 2 操作流程請見 [task2/README.md](task2/README.md)。
- 最終實際採用的資料集、10-Fold 切分與超參數請見 [configs/FINAL_CONFIG.md](configs/FINAL_CONFIG.md)。

---

## 授權

本專案以 [MIT License](LICENSE) 釋出（不含任何比賽原始資料集與模型權重檔）。
