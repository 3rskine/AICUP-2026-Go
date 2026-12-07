# 補回的端到端程式（2026-12-07）

原本程式有引用、但 repo 裡沒有的檔案，從備份找回後放進對應位置。路徑中的帳號已改成 `/data`、`~`、`user`，執行前請依自己的環境修改。

| 檔案 | 用途 | 來源 |
|---|---|---|
| `task1/train/ext/ext_label.py`、`ext_npz.py` | 外部 CSV → `ext_clean.npz`（套 T1 過濾規則） | 169 備份 `t1_resume/` |
| `task1/ncd/ncd_t1.py`、`frozen_config.json` | NCD 壓縮距離（`make_val_official_ncd.py` 會 import） | AICUP-2026-Go `T-016-t1-ncd` |
| `task1/train/legacy/build_full_cache.py`、`continue_emb384.py`、`continue_l1.py` | `continue_emb384_headinit.py` 等引用的前一代訓練程式 | 169 備份 `T-435`、AICUP-2026-Go `T-031` |
| `task1/train/colab_t1_mixedk.ipynb` | T-435 的 Colab 訓練 notebook | 169 備份 |
| `task1/infer/refit_tuning.py` | `score_ext50_ncd_tuning.py` 引用 | AICUP-2026-Go `T-065` |
| `common/score_t1.py`、`common/check_contract.py` | T1 評分器、T2 合約檢查 | AICUP-2026-Go `tools/` |
| `task2/bundle/katago_src/python/` | KataGo 官方 python（`data_adapters.py`、`models/registry.py` 用） | T2 bundle 本機副本 |
| `task2/bundle/src_trainers/` | E4、E5、HSL SetMIL 原始訓練程式（`data_adapters.py` 用） | T2 bundle 本機副本 |
| `task2/pipeline/postproc_and_trees/trees/train_ng2_fox_v117.py` | `train_ng2_full.py` 引用 | 169 備份 `t437_v117cd` |
| `task2/pipeline/postproc_and_trees/e4/test_hashes.py` | `build_ext_shards.py` 引用 | 169 備份 `t2_handoff_v3` |
| `task2/pipeline/postproc_and_trees/g5_hsl_eval.py` | `run_simplified.py` 引用 | AICUP-2026-Go `task2_rank_prediction/tools` |

## 所有備份都找不到的檔案

搜尋範圍：AICUP-2026-Go 的 main、final-repo-layout、archive/169-md0-20261129、archive/169-home-20261127 分支，169 主機，以及上傳者筆電上的 T1/T2 資料夾。

| 檔案 | 被誰引用 |
|---|---|
| `build_all_cache.py` | `task1/train/build_full8007_cache.py` |
| `run_t435_submit.py` | `task1/infer/run_t1_infer.py`（只出現在說明文字） |
| `swa_export.py` 的 epoch 範圍設定、epoch_100 的訓練設定 | T1 最終 3 個模型 |
| `run_judge.py` | `common/score_t2.py` |
| `score_shared_t2.py` | `r2_gpu/train_t2_resnet_v2.py`、`v3.py` |
| `finetune_e4_v118.py`、`infer_contract_v118.py`、`infer_t2_contract_splits_v3.py` | `e4/train_e4_full.py`、`e4/infer_contract.py` |
| `test_hash_guard_v117.py` | `e4/build_ext_shards.py` |
| `ratingnet_features.py` | `bundle/cnn_bilstm_adapter.py` |
| `evaluator_my_method.py` | `explorers/kuboki/run_simplified.py` |
| `katago_setup.py`、`engine.py` | `explorers/katarank/preflight_katarank.py` |
| OGS 容忍度過濾程式 | T2 外部資料實驗（未用於最終提交，不影響重現） |

## T2 最終提交只用官方資料

T2 最終提交（`FINAL.json`，Public 0.6609）只用官方資料，沒有用 Fox、OGS、NNGS。`task2/` 下與外部資料有關的程式（`external_filters/`、`build_ext_shards.py`、`train_ng2_fox_v117.py` 等）屬於做過但未採用的實驗，重現 T2 提交不需要它們。外部資料只用在 T1。
