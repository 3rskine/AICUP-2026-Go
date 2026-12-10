# T1 最終三模型的訓練來歷

以下設定直接讀自 checkpoint 內的 `config`、`scheduler`、`swa_from`、`swa_meta` 欄位（`torch.load(..., weights_only=False)`），不是事後回憶。

## 家譜

```
ext50_best_440896ea.pt  (sha256 440896ea…)
  └─ epoch_100.pt        (sha256 a5e6ca4f…)  ← 最終模型 1，權重 0.50
       ├─ big_margin   epoch_075 / 080 / latest(81) ─ SWA → A100_C6_SWA.pt     (sha256 dbca5420…) 權重 0.35
       └─ small_margin epoch_060 / 065 / 070       ─ SWA → A100_preC6_SWA.pt  (sha256 e825fcd1…) 權重 0.15
```

## epoch_100.pt（Colab，ADR-021 全量 refit）

| 欄位 | 值 |
|---|---|
| parent | `ext50_best_440896ea.pt`（sha256 `440896eac653898cc8b90e3f1852dbea493a04e4485c24a74331081a5e88e90d`） |
| folds | 0–9（full_refit） |
| emb_dim | 384 |
| precision | bf16 |
| lr | 2e-4（CosineAnnealing T_max 210000，eta_min 2e-4） |
| schedule_epochs × steps_per_epoch | 300 × 700（實際停在 epoch 100） |
| batch_p × batch_g | 64 × 10 |
| seed | 20261115 |
| mixed_k | True |

## 第二階段（big_margin／small_margin，parent = epoch_100.pt）

| 欄位 | 值 |
|---|---|
| bundle | `t1_bundle_new`（訓練資料 `train_compact_clean.npz`，含 Fox／OGS／NNGS） |
| folds | 0–9 |
| batch_p × batch_g | 128 × 10 |
| lr | 2e-4（T_max 210000） |
| seed | 20261115 |
| mixed_k | True；test_ks [1,2,3,5]；k_weight {1:10, 2:7, 3:5, 5:3} |
| rank_grouped | True |
| XBM | size 512，自 epoch 2 起 |
| ArcFace margin（final） | base 0.3、col 0.25 |

## SWA

- `A100_C6_SWA.pt`：平均 big_margin 的 epoch 75、80、81（`bn_recalibrated=False`）。
- `A100_preC6_SWA.pt`：平均 small_margin 的 epoch 60、65、70（`bn_recalibrated=False`）。
- 匯出程式：`task1/eval/swa_export.py`。

## 訓練程式

- Colab notebook：`task1/train/colab_t1_mixedk.ipynb`
- 第二階段：`task1/train/continue_emb384_headinit.py`、`episodic_qg.py`（mixed-K episode）

尚未核對：notebook 內的預設參數是否與上表逐項相同；兩組 margin 的實際差異欄位（兩者 final margin 相同，差異可能在訓練中段設定）。
