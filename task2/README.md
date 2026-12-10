# Task 2 — 段位預測工程管線 (Rank Prediction)

## 最終提交

最終提交為兩條路線的對數機率混合（Public 0.6608562，Private 0.626634），檔案 `T2_FINAL_06609_plus_06593_blend.csv`，SHA-256 `f49124016ad02bb396ddb38a5ce0797c47c508f6f010516405ba773e443bbbca`。兩條路線都只用官方資料。

- 路線 A（權重 0.55）：81 個模型以 Fold 0–6 訓練，Caruana 幾何集成（Public 0.6608562）。
- 路線 B（權重 0.45）：把 `RESNET-E4-MEAN` 換成以官方 Fold 0–6、8、9（908,781 盤）重訓的版本（RTX 4060，取第 4 個 epoch，checkpoint SHA-256 `5e719177…`），其餘 80 個不變，重新集成（Public 0.6592759）。
- 兩路線機率取對數後以 0.55／0.45 加權，再依期望得分選段位。

### 重現

```bash
D=task2/shared/final_blend
python task2/pipeline/blend_final_t2.py --probs-a $D/route_a_test_probs.csv --probs-b $D/route_b_test_probs.csv --ids $D/test_ids.csv --out-csv out/submission_task2.csv
sha256sum out/submission_task2.csv   # f49124016ad02bb3…bbca
```

- `task2/shared/final_blend/`：路線 A、B 的 800 題測試機率與題號順序。
- 路線 A 的機率可從 81 個模型重新計算：`python task2/pipeline/make_submission.py --out out/route_a.csv --final-json out/FINAL.json`（CPU 單執行緒，約 47 分鐘；輸入為 `task2/shared/t2_pool/` 與 `task2/shared/splits/`）。

## 目錄說明

- [pipeline/make_submission.py](pipeline/make_submission.py)：路線 A。
- [pipeline/blend_final_t2.py](pipeline/blend_final_t2.py)：路線 A、B 混合與期望得分解碼（最終提交）。
- [bundle/](bundle/train_t2.py)：模型重訓套件（路線 B 的 `RESNET-E4` 重訓：`--folds 0,1,2,3,4,5,6,8,9`，取第 4 個 epoch）。
