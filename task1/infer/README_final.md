# T1 最終提交重現（delivery_1600.csv）

目標輸出：`delivery_1600.csv`，SHA-256 `b2ae93e7bbf8463b079690662b9d5b4e2f3800dc056eaed77e5f45f4efbdf849`（Public 0.848484）。
已在本機冷啟動重跑兩次，輸出與上傳檔逐位元相同。

## 1. 下載

Release `t1-final-v1`：

| 檔案 | 用途 |
|---|---|
| `epoch_100.pt` | 模型 1（權重 0.50） |
| `A100_C6_SWA.pt` | 模型 2（權重 0.35） |
| `A100_preC6_SWA.pt` | 模型 3（權重 0.15） |
| `t1-final-inference-inputs.zip` | 官方題快取：`off/`（compact、統計分數）、`ncd/`、`pair_concat_055/cache/` |
| `train_compact.npz` | 官方訓練資料 compact 快取 |
| `SHA256SUMS.txt` | 雜湊 |

```
gh release download t1-final-v1 -R 3rskine/AICUP-2026-Go-Engineering -D t1_work
cd t1_work && sha256sum -c SHA256SUMS.txt --ignore-missing
unzip t1-final-inference-inputs.zip
mkdir -p swa ../task1/l1/nn_cache
mv A100_C6_SWA.pt A100_preC6_SWA.pt swa/
mv train_compact.npz ../task1/l1/nn_cache/
```

## 2. 執行

```
export T1_WORK_DIR=$PWD/t1_work    # 內含 epoch_100.pt、t1_infer_bundle/、pair_concat_055/、swa/
python task1/infer/run_t1_final_3m_duallr_ttt.py --ttt-weight 0.50 --lr-w 0.75 --out out_final
sha256sum out_final/delivery_1600.csv   # 應為 b2ae93e7…
```

- `--ttt-weight 0.50` 必須給，預設 0 會關掉 TTT，結果不同。
- 必須在 CUDA GPU 上跑。已驗證環境：RTX 4060、Python 3.10、torch 2.5.1+cu121、numpy 2.2.6，約 100 秒。
- 在 CPU 上跑 TTT，1600 列中有 6 列的第 3–5 名順序不同（第 1 名全部相同），SHA 會對不上。
- 2026-12-08 從乾淨 clone 加上 Release 重跑，逐位元得到 `b2ae93e7…`。

## 3. 設定

- 三模型嵌入加權：0.50／0.35／0.15
- 雙頭 LR（lr_w 0.75）：一半標準線性 LR、一半餘弦分類器
- 統計特徵 0.2、NCD local_d4 K120 zlib 0.30、CSLS-20、post_t 0
- TTT 見腳本 `--ttt-weight`

## 4. 上游（未端到端重跑）

- 快取由 `task1/l1/l1_gpu_metric.py`、`l1_symbolic_solve.py`、`task1/eval/make_val_official_ncd.py` 產生。
- 外部資料：`common/external_data/`；T1 外部過濾（CSV → `ext_clean.npz`）程式尚未放入本 repo。
- 三個模型的訓練在 Colab 進行；對應的訓練設定與 notebook 目前找不到。
