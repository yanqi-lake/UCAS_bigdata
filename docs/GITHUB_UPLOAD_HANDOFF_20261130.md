# GitHub 上传交接：建模与评估补充实验

本清单以本地 `LoanDefaultPrediction` 文件夹为来源，上传目标为 `yanqi-lake/UCAS_bigdata`。已核对当前 `main`：仓库使用 `reports/`，所以本地 `report/` 下的五份新说明应上传到仓库 `reports/`。准备的是**代码、汇总结果、逐条预测、图表和说明**，不包含原始训练/测试 CSV 或官方压缩包。同名文件若已存在，先比较内容，避免直接覆盖。

## 本轮上传文件（共 35 个）

### `scripts/`（4 个）

- `scripts/11_time_validation.py`：三个扩展时间窗口；三种课程模型。
- `scripts/12_compare_lightgbm.py`：四模型同口径的分层五折及时间窗口对照，CPU LightGBM。
- `scripts/13_risk_ks_bins.py`：读取已有预测，计算 KS 与风险十等分；不重新训练。
- `scripts/14_feature_importance_stability.py`：五折与时间窗口的随机森林重要性排名稳定性。

### `results/`（20 个）

| 实验 | 应上传的文件 |
|---|---|
| 时间验证 | `time_validation_folds_20261129T161632Z.csv`、`time_validation_summary_20261129T161632Z.csv`、`time_validation_predictions_20261129T161632Z.csv`、`time_validation_metadata_20261129T161632Z.json` |
| LightGBM 对照 | `lightgbm_matched_folds_20261129T162226Z.csv`、`lightgbm_matched_summary_20261129T162226Z.csv`、`lightgbm_matched_paired_20261129T162226Z.csv`、`lightgbm_matched_predictions_20261129T162226Z.csv.gz`、`lightgbm_matched_metadata_20261129T162226Z.json` |
| KS 与分箱 | `risk_ks_summary_20261129T162710Z.csv`、`risk_ks_oof_folds_20261129T162710Z.csv`、`risk_deciles_20261129T162710Z.csv`、`risk_ks_metadata_20261129T162710Z.json` |
| 重要性稳定性 | `feature_stability_folds_20261129T163307Z.csv`、`feature_stability_summary_20261129T163307Z.csv`、`feature_stability_rank_pairs_20261129T163307Z.csv`、`feature_stability_scores_20261129T163307Z.csv`、`feature_stability_metadata_20261129T163307Z.json` |
| 既有预测依赖 | `pca_cv_oof_20261126T184807Z.csv`、`final_holdout_predictions_20261126T185621Z.csv`（当前 `main` 缺少；本轮补齐后 KS 分箱脚本可读取） |

### `figures/`（5 个）

- `time_validation_auc_20261129T161632Z.png`
- `lightgbm_matched_auc_20261129T162226Z.png`
- `risk_decile_default_rate_20261129T162710Z.png`
- `risk_ks_final_holdout_20261129T162710Z.png`
- `feature_stability_top10_20261129T163307Z.png`

### 仓库 `reports/`（5 个；来源为本地 `report/`）

- `time_validation_notes_20261129T161632Z.md`
- `lightgbm_matched_notes_20261129T162226Z.md`
- `risk_ks_notes_20261129T162710Z.md`
- `feature_stability_notes_20261129T163307Z.md`
- `modeling_evaluation_consolidated_20261130.md`：本轮统一说明，建议作为汇报文字依据。

### `docs/`（1 个）

- `GITHUB_UPLOAD_HANDOFF_20261130.md`：本清单。

## 上传前的依赖核对

这四个新脚本引用前期已经建立的切分和预测文件。当前 `main` 已有 `scripts/02_make_splits.py`、`results/pca_cv_folds_20261126T184807Z.csv`、`results/final_holdout_metrics_20261126T185621Z.json` 和 `results/final_holdout_feature_importance_20261126T185621Z.csv`。本轮补齐两份缺少的预测文件：

- `results/pca_cv_oof_20261126T184807Z.csv`
- `results/final_holdout_predictions_20261126T185621Z.csv`

仓库 `.gitignore` 明确忽略 `data/splits/`，因此**不上传** `split_indices.json`。他人复现时应从 DataFountain 获取原始 `train_public.csv`，按仓库 `data/README.md` 放到 `data/raw/`，再运行 `python scripts/02_make_splits.py` 生成同一固定切分；新脚本会校验数据 SHA256。不要上传原始 CSV。

本轮实验实际运行在 Windows Python 3.13.2，使用 pandas 3.1.1、NumPy 2.2.3、scikit-learn 1.9.1、LightGBM 4.7.0。仓库 `requirements.txt` 锁定的是另一套 WSL/Python 3.12 依赖；**尚未在那套环境重跑本轮脚本**。不要把 Windows 运行结果写成 WSL 已验证。

## 网页上传建议

1. 打开仓库，检查 `main` 中的 `scripts/`、`results/`、`figures/`、`reports/`、`docs/`。以**仓库根目录**为准，不额外创建一个 `LoanDefaultPrediction/` 外层目录。
2. 建议新建工作分支，例如 `modeling-evaluation-20261130`。分别进入上述五个目录，使用 **Add file → Upload files** 上传本清单对应目录中的文件。网页提交时选择提交到该工作分支。
3. 创建指向 `main` 的 Pull Request；在 **Files changed** 中核对 35 个新增文件的路径，尤其确认没有 `data/train_public.csv`、`data/train_internet.csv`、`test_public.csv`、压缩包或 `__pycache__`。
4. PR 说明可写：新增按时间验证、LightGBM 同口径对照、KS 与风险分箱、特征重要性稳定性分析；仅使用目标域开发集完成模型比较，最终留出集只作既有预测的描述性分析，未重新选型。
5. 核对代码、结果和说明后再合并。合并前如其他组员修改了同一路径，先比较内容并处理冲突。

## 已验证的本地事实

- 时间验证预测 15,948 行、LightGBM 对照预测 53,264 行，均与保存的开发集索引一致，和 2,000 条留出索引无交集。
- 重要性稳定性实验的八次 AUC 均与此前保存的同切分结果一致。
- KS 和十等分脚本仅读取既有预测；最终留出集的 AUC 与此前保存的 0.6794306525 一致，阈值 0.19 的既有分类结果未被更改。
- 本轮仍仅是申请书中的目标域基线与建模评估部分；跨域迁移 E2—E4 需要其他实验的实际结果支持。
