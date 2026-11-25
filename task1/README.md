# Task 1 — 棋手辨識工程管線 (Player Identification)

## 目錄說明

- [train/](train/continue_emb384_headinit.py): `GoPlayerNet`（SE-ResNet + Transformer + Style72 + Meta，384-dim `z_base` / `z_col`）與雙 `SubCenterArcFace` + `episodic_qg.py` 混合 K 訓練。
- [l1/](l1/l1_gpu_metric.py): L1 符號與定石/手筋特徵提取。
- [infer/](infer/run_t1_final_3m_duallr_ttt.py): 最終 Public `0.84848484` 推論腳本（3-Model `0.50 ep100 + 0.35 A100_C6_SWA + 0.15 A100_preC6_SWA`、8-TTA、對稱 L2-SP TTT、2304-dim Dual-Head Concat LR、NCD + CSLS20）。
- [eval/](eval/swa_export.py): SWA 權重平均匯出、本地官方池 (`t1_val_official`) 與外部未見池 (`t1_val_unseen`) 建置與評估。

## 推論重現指令範例

```bash
# 使用環境變數指定資料與推論套件路徑
export T1_WORK_DIR=/path/to/t1_work
export T1_INFER_BUNDLE=/path/to/t1_infer_bundle

python task1/infer/run_t1_final_3m_duallr_ttt.py --ttt-weight 0.50 --lr-w 0.75
```
