# Task 2 — 段位預測工程管線 (Rank Prediction)

## 最終提交

最終提交為 `submission_task2.csv`（Public 0.6609，SHA-256 `65efa17d7c32…`），由 81 個合約的 Caruana geometric 集成產生。**只用官方資料，未用 Fox、OGS、NNGS。**

### 重現

```bash
python task2/pipeline/make_submission.py --out out/submission_task2.csv --final-json out/FINAL.json
sha256sum out/submission_task2.csv   # 應為 65efa17d7c32…
```

- 輸入：`task2/shared/t2_pool/`（81 個合約的機率檔與 `POOL_ORDER.json`）、`task2/shared/splits/`。
- 只用 CPU（集成權重搜尋，不做訓練），單執行緒。

## 目錄說明

- [pipeline/make_submission.py](pipeline/make_submission.py)：最終提交。
- [bundle/](bundle/train_t2.py)：各合約模型的重訓套件（`HSL-TRUNK-SETMIL`、`E5-EGO-SERESNET`、`RESNET-E4`）。
- 未採用的實驗：`pipeline/blend_final_t2.py`（0.55 × FINAL + 0.45 × E4refit，Public 0.6608562，低於最終提交）、`external_filters/`、`sample_ext_shards.py`、`build_ext_shards.py` 等外部資料程式。這些都沒有用在最終提交。

- 2026-12-08 從乾淨 clone 重跑，逐位元得到 `65efa17d…`，約 47 分鐘（單執行緒）。
