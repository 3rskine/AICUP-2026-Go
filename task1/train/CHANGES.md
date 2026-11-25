# T1 重訓：訓練程式改動紀錄（2026-11-23）

計畫：`<USER_HOME>\.claude\plans\moonlit-spinning-ripple.md`。截止：2026-11-24 23:59:59（官方）。

## 目標對齊
- 官方新題（本機 `NOPE_AICUP/reports/local_20261112/L1_t1_v2_upgrade/nn_cache/official_{pub2,priv2}_compact.npz` 實測）：各 400 題，K=1/2/3/5 各 100 題；候選池 600 人，每人 10 盤參考。舊題 800 題已是 1.0。
- 目標：private 新題的穩定分數，不追 public。
- 原則：資料多樣但乾淨；一個標籤 = 一位真人。

## 本資料夾檔案
| 檔案 | 來源 | 改動 |
|---|---|---|
| `episodic_qg.py` | repo `members/3rskine/code/T-final-refit/t1/` | C1、C2 |
| `continue_emb384_headinit.py` | 使用者 11-23 上傳的 Colab 版 | `MIXED_K_DIR` 改指向本資料夾 |
| `test_episodic_qg.py`、`make_hard_list.py` | repo 同上 | 測試期望值改為 C2；19/19 通過 |

## 改動清單
| # | 改動 | 原值 → 新值 | 理由 | 狀態 |
|---|---|---|---|---|
| C1 | `TEST_KS` | (1,2,3,5,10,15,20) → (1,2,3,5) | 測試沒有 K=10/15/20；這些 episode 最大，拿掉可縮短每個 epoch | ✅ 已改 |
| C2 | `K_WEIGHT` | {1:10,2:5,3:5,5:3,10:2,15:1,20:1} → {1:10,2:7,3:5,5:3} | 使用者提出；無實驗依據，用驗證集分 K 檢查 | ✅ 已改 |
| C3 | `--batch-p` | 64 → 128 | 測試從 600 人中挑，訓練負例只有 63 位；K≤5 後每題 ≤15 盤 | 啟動參數；待小跑確認不 OOM |
| C4 | 跨批次記憶庫（XBM，Wang et al. 2020，未核對） | 無 → 保留最近幾批候選 centroid 當負例，目標負例 ≈600 | 同 C3 | 未實作 |
| C5 | 同段位分批 | 隨機打包 → 依段位分組打包 | 困難負例；T-450 只用來分組，不刪資料 | 未實作 |
| C6 | 最後幾個 epoch 加大 ArcFace margin | 無 → 新參數 | 語者辨識的 large-margin fine-tuning（未核對） | 未實作；需驗證集確認 |
| C7 | T1 外部資料過濾 | 待上等馬回報 | 不用 T-450 刪段位；每人至少 10 盤（K=5 + 5 候選）；刪 BOT；與測試集雜湊去重；Fox 亂碼帳號刪除或拆分 | 等上等馬驗證 |
| C8 | 帳號混人偵測 | 新腳本（推論） | 每帳號 embedding 分群，≥2 群者標記；用人工合成混人帳號測偵測率 | 未實作 |
| C9 | 驗證集 | 新腳本（推論） | 留出約 200 位乾淨外部棋手，官方格式出題；不靠官方 fold 的裁判 | 未實作 |

維持：ADR-022 `DROP_FRAC = 0`。

## 試跑（11-24，4060，t435-t1-merged-v2 快取，batch-p 32，每 epoch 20 步）
- epoch 1：一般模式，C5 同段位分批生效（8,007 位官方棋手有段位），ArcFace 頭初始化正常。
- epoch 2：C4 記憶庫生效（xbm_len 128）。
- epoch 3：C6 生效（arc_m 0.30／0.25）。
- 正常結束，寫出 last.pt、best.pt。loss 16.5 → 18.2 → 19.3：每個 epoch 的設定不同（加入負例、加大 margin），loss 不能互相比較。
- 新增：`--smoke-steps`（只試跑用）、fold 檔改讀 `splits/`、啟動器 `t1_new.py`。

## 注意
- C1 後每位棋手至少 6 盤才有 K=1 題，10 盤才有 K=5 題，15 盤以上候選盤滿 10 盤。
- 從舊 checkpoint 續訓時，ArcFace 頭的棋手列需與新的外部棋手名單一致；換資料後建議從 parent 重新開始。
