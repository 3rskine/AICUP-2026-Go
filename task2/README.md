# Task 2 — 段位預測工程管線 (Rank Prediction)

## 目錄說明

- [bundle/](bundle/train_t2.py): `F0–6, 8, 9` 重訓套件，支援 `HSL-TRUNK-SETMIL`、`E5-EGO-SERESNET`、`RESNET-E4` 與 `sample_ext_shards.py` 外部抽樣。
- [pipeline/](pipeline/blend_final_t2.py): 最終 `0.6608562` 交付腳本（`0.55 × FINAL_06609` + `0.45 × E4refit_06593` log-prob 混合 + 貝氏期望獎勵解碼）與歷史 81 合約管線。

## 最終混合解碼範例

```bash
python task2/pipeline/blend_final_t2.py \
  --probs-a /path/to/final_06609_probs.npy \
  --probs-b /path/to/e4refit_06593_probs.npy \
  --weight-a 0.55 --weight-b 0.45 \
  --out-probs ./blended_probs.npy \
  --out-preds ./blended_preds.npy
```
