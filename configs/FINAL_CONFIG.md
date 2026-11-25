# FINAL_CONFIG — 最終實驗架構紀錄（T1 & T2）

> 本文件僅記錄實際執行的資料集、切分方式、訓練設定、推論流程與最終交付配置。

---

## 1. 共用官方資料集與切分方式

- **切分來源**：`split_manifest_v1.json`、`fold_assignment_v1.json`（`seed = 20261029`）
- **官方總棋手數**：`8,007` 位，依棋手 ID 互斥切分為 10 個 Fold（`0–9`）：
  - `Fold 0–6`：各 `801` 位棋手（合計 `5,607` 位；`train_player_fold` 表中 `0–6` 共 `5,610` 位）
  - `Fold 7`：`800` 位棋手（`train_player_fold` 表中 `797` 位）
  - `Fold 8`（`inner_val_fold`）：`800` 位棋手
  - `Fold 9`（`outer_holdout_fold`）：`800` 位棋手

---

## 2. Task 1（T1 — 棋手辨識）

### 2.1 資料集與切分
- **訓練集來源**：`t1_bundle_new/data/train_compact_clean.npz`、`pid_players_clean.json`
- **總局數**：`5,626,238` 局（`coords[5626238, 240]`、`side[5626238, 240]`、`s72[5626238, 72]`、`meta[5626238, 4]`、`pid_idx[5626238]`）
- **使用 Fold**：`--folds 0-9`（官方全量棋手，含 `Fold 8` 與 `Fold 9`）
- **總類別數**：`68,353` 位棋手
  - 官方棋手：`8,007` 位（無前綴）
  - 外部棋手：`60,346` 位（`fox_`: `55,632`、`ogs_`: `4,317`、`nngs_`: `397`）
- **Parent 模型類別表**：`pid_players_parent.json`（`18,259` 位）；`--parent-copy-rows 8007`（僅沿用前 `8,007` 位官方棋手的 ArcFace 權重列）
- **本地驗證池**：
  - `t1_val_official/val_pool{0,1,2}.npz`：官方候選池（每池 `600` 位候選 × `10` 盤 = `6,000` 盤參考、`400` 題、`K ∈ {1,2,3,5}` 各 `100` 題；無 `symb`/`NCD`）
  - `t1_val_unseen/val_pool{0,1,2}.npz`：外部 Fox/OGS 未見棋手池（同上規格；無 `symb`/`NCD`）

### 2.2 模型與訓練配置（`t1_bundle_new`）
- **主幹架構**：`GoPlayerNet`（`emb_dim = 384`、`MAX_PLY = 240`，輸出 `z_base` 與 `z_col`）
- **分類頭**：雙 `SubCenterArcFace`（`k = 3`、`arc_w_base = 0.70`、`arc_w_col = 0.30`）
  - 一般階段 `arc_m`：`0.22`（base）/ `0.18`（col）
  - C6 大 margin 階段（`--force-final-margin`）：`0.30`（base）/ `0.25`（col）
- **Episode 取樣與權重（`episodic_qg.py`）**：
  - `TEST_KS = (1, 2, 3, 5)`、`G_MIN = 5`、`G_MAX = 10`
  - `K_WEIGHT = {1: 10.0, 2: 7.0, 3: 5.0, 5: 3.0}`
  - `DROP_FRAC = 0.0`（ADR-022）
- **訓練策略（C3–C6, C10）**：
  - `--batch-p 128`（C3）
  - `--xbm-size 512 --xbm-start 2`（C4 跨批次 centroid 記憶庫）
  - `--rank-map rank_map.json`（C5 同段位排序切批）
  - `--official-weight 2.0 --hd1-weight 1.2`（C10，乘於 `loss_epi`）
  - 優化器與精度：`AdamW`，`--lr 2e-4 --eta-min 2e-4`、`--epi-weight 0.65`、`bf16`

### 2.3 最終參與推論之 Checkpoint
1. `epoch_100.pt`（權重 `0.50`）：mixed-K parent checkpoint（epoch 100）
2. `A100_C6_SWA.pt`（權重 `0.35`）：A100 C6 階段 epoch `75, 80, 81` 權重等權平均（`arc_m = 0.30 / 0.25`）
3. `A100_preC6_SWA.pt`（權重 `0.15`）：A100 pre-C6 階段 epoch `60, 65, 70` 權重等權平均（`arc_m = 0.22 / 0.18`）

### 2.4 最終推論與交付配置（Public LB `0.84848484`）
- **交付檔案**：`t1_work/t1_final_3m_duallr_ttt/delivery_1600.csv`（SHA-256 `b2ae93e7bbf8463b079690662b9d5b4e2f3800dc056eaed77e5f45f4efbdf849`）
- **組成結構**：`1,600` 列（`submission_task1_v1.csv` 舊題 `800` 列 + `pub2` `400` 列 + `priv2` `400` 列；`pub2`/`priv2` 各 `600` 候選、`K ∈ {1,2,3,5}` 各 `100` 題），UTF-8 無 BOM、LF 換行
- **打分管線（每池獨立計算）**：
  1. **Embedding 提取**：`8`-way D4 TTA，`emb_dim = 384`
  2. **NN 分數**：`nn_mix = 0.70 * (0.65 * nn_cent + 0.35 * nn_samec) + 0.30 * (0.65 * nn_g2g + 0.35 * nn_g2g_col)`
  3. **對稱 TTT（僅用於 `nn_ens`）**：對 `epoch_100.pt` 與 `A100_C6_SWA.pt` 各自使用該池 `6,000` 盤有標籤候選盤，僅解凍 `fuse_proj.4` 與 `color_delta.2` 訓練 `50` 步（`lr = 3e-4`、餘弦頭 `s = 16.0`、`L2-SP = 1e-2`）；以 `0.50 * nn_raw + 0.50 * nn_ttt` 混合（各模型先 `row_z` 再依 `0.50 / 0.35 / 0.15` 加權）
  4. **基底與符號特徵**：`base = CSLS20(0.8 * nn_ens + 0.2 * symb_unp)`
  5. **NCD 項**：`0.30 * row_z(CSLS20(ncd))`（`local_d4_K120_zlib`）
  6. **雙頭 Concat LR（`lr_w = 0.75`）**：依模型權重平方根串接原始 `[qzb, qzc]`（共 `2,304` 維），同時訓練：
     - 標準線性 LR（`wd = 1e-2`、`ls = 0.0`、`300` 步 AdamW）
     - Cosine 分類器 LR（`temp = 22.0`、`ls = 0.05`、`300` 步 AdamW）
     - 取 `0.5 * row_z(CSLS20(std_lr)) + 0.5 * row_z(CSLS20(cos_lr))`，乘以 `0.75 * base.std()` 加入總分
  7. **後處理**：`post_t = 0`（關閉 Dual Softmax）

---

## 3. Task 2（T2 — 段位預測）

### 3.1 任務與資料切分
- **類別與評分**：`10` 類段位（`D, C, B, A, 1D, 2D, 3D, 4D, 5D, 6D`）；完全命中 = `1.0`、差 `1` 段 = `e^-1`、其餘 = `0`
- **官方訓練切分（`train_folds = 0,1,2,3,4,5,6,8,9`）**：
  - 總列數 `908,781` 列；套用 `keep_rows_v2.npy` 排除 `HD >= 2` 讓子局（`31,472` 列）後保留 **`877,309` 列**
- **Holdout 驗證集**：`Fold 7`（`1,148` 題，排除於全量重訓之外，僅用於校準與集成驗證）
- **外部抽樣資料（`sample_ext_shards.py`）**：
  - 串流抽樣 `174,461` 列（`682` shards），保留段位 `B, A, 1D, 2D, 3D, 6D`（每段位上限 `1,000` 位棋手、優先 `11–51` 局，剔除跨段位棋手）

### 3.2 重訓配置（`./task2/bundle`）
- **取樣與損失（`config.json` / `sampler_t2.py`）**：
  - 題目層級取樣：`K ∈ {5, 10, 15, 20}`，`k_weight = {5: 6, 10: 4, 15: 2, 20: 3}`
  - 損失段位權重：`A, 1D, 2D, 3D = 3`、`6D = 2`、其餘（`D, C, B, 4D, 5D`）= `1`
- **實際完成重訓之 3 支模型（Folds 0–6, 8, 9）**：
  1. `HSL-TRUNK-SETMIL`（RTX 4060）：純官方資料，`batch_size = 8`、`lr = 1e-4`、`16` epochs + SWA（`swa.pth`）；Fold 7 均勻先驗修正 `0.4983`
  2. `E5-EGO-SERESNET`（Colab L4）：純官方資料，`batch_size = 128`、`lr = 1e-3`、Epoch `5`（step `33,352`）；Fold 7 均勻先驗修正 `0.5275`
  3. `RESNET-E4`（Colab L4）：官方 + `174,461` 外部資料，`batch_size = 24`、Epoch `3`（step `8,650`，`--tta 4`）；Fold 7 均勻先驗修正 `0.4162`

### 3.3 最終鎖定交付配置（Public LB `0.6608562`）
- **交付檔案**：`./task2/bundle\champ_anchored\T2_FINAL_06609_plus_06593_blend.csv`（SHA-256 `f49124016ad02bb396ddb38a5ce0797c47c508f6f010516405ba773e443bbbca`）
- **組成方式**：
  - `0.55` × `task2_rank_prediction/FINAL.json`（81 合約 `caruana_geom_logpool`，F0–6 訓練，Public `0.6608562`）log-prob
  - `+ 0.45` × `T2_submission_2026-11-22_E4refit.csv`（`e4refit_f7/judge_run1/test_probs.npy`，F0–6,8,9 `E4refit`，Public `0.6592759`）log-prob
  - 不使用 `B3_row` 高斯平滑，採貝氏期望獎勵解碼（`argmax_c Σ_r p_r · R(c, r)`）
- **交付格式**：`800` 列（Public `400` + Private `400`），UTF-8 無 BOM、LF 換行
