# 從本機補回的程式

上等馬在 GitHub 備份與 169 找不到、但在本機找到的檔案。路徑中的帳號已換成 `<DESKTOP>`、`<DATA_ROOT>`、`<HOME>`。只確認可編譯，未重跑。

| 檔案 | 本機來源 |
|---|---|
| t1/build_all_cache.py | 主 repo members/3rskine/code/T-435-t1-full-refit/ |
| t2/v118/finetune_e4_v118.py、infer_contract_v118.py | 主 repo T-437-fox-official-map/v118/RESNET-E4-MEAN/ |
| t2/v117/test_hash_guard_v117.py | 主 repo T-437-fox-official-map/v117/ |
| t2/legacy_r2_gpu/score_shared_t2.py、infer_t2_contract_splits_v3.py | NOPE_AICUP/data/legacy/aicup-wt-gpu/scripts/r2_gpu/ |
| t2/ratingnet/ratingnet_features.py | NOPE_AICUP/dispatch/…t42-trainer/bundle/task2_rank_prediction/tools/ |
| t2/ext_kuboki/evaluator_my_method.py | 主 repo members/3rskine/data/T-final-kuboki/ext/（外部專案，無 LICENSE 檔） |
| t2/ext_katarank/katago_setup.py、engine.py、LICENSE | 主 repo members/3rskine/data/T-final-katarank/ext/KataRank/（外部專案） |

本機也找不到：`run_judge.py`、OGS 容忍度過濾。

T1 三個最終模型的訓練設定已從 checkpoint 讀出，見 `task1/train/T1_TRAINING_LINEAGE.md`。
