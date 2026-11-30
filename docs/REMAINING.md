# 距离完成竞赛还差什么（差距分析）

> 状态：P0/P1 完成、P2 已合入本地 main（未推送）、课程实验分支已合并。
> 本文件用于回答一个问题：**要交卷，还剩哪些工作**。更新于 2026-11-28。

## 1. 已完成

| 申请书成果 | 现状 | 证据 |
|---|---|---|
| ① 可复现代码 | 约 70% | `src/` 12 个模块、`scripts/` 12 个脚本、28 个单测、`make verify/eda/test` |
| ② 分布与相关性图表 | 完成（27 张） | `reports/figs/` 15 张 + `figures/` 12 张 |
| ③ E1—E4 对照 | **未开始** | `results/` 32 个文件均为课程实验（目标域），无 E1—E4 |
| ④ 提交文件 | **缺失** | 仓库内无 `submission.csv`，无生成脚本 |
| ⑤ 报告与 PPT | **缺失** | 仅有 `R1_data.md`、`R2_features.md`、`experiment_notes_*.md` |

已有数字的定位（**都不能直接当 E1**）：

- P2 `AUC 0.8742±0.0097`：LR 数据接口冒烟，非正式模型比较；
- 课程实验 `AUC 0.8588/0.8423/0.8757`（全特征五折）与 `0.6794`（留出集）：自成一套切分与口径。

## 2. 已定决策（2026-11-28，全组按此执行）

| 决策 | 结论 | 理由 |
|---|---|---|
| 是否使用 `early_return*` | **主表保留**，另出一行「排除后」敏感性 | 官方 baseline 亦使用；课程实验因预测时点不确定而排除，两种口径都写进报告 |
| 用哪套切分 | **P2 的 `src/prepare.make_splits`** 产出的 `data/splits/{folds.json,time_split.json}` 为唯一口径 | 带 fingerprint 校验、可拒绝冲突文件；课程实验留出集作独立复核 |
| 模型口径 | **LightGBM 为主、LR 为基线**，DT/RF 补齐 | 计划要求四模型；课程实验缺 LGBM |

## 3. 剩余任务（按依赖排序）

### P3 建模与评估（E1）

| 任务 | 文件 | 验收 |
|---|---|---|
| 模型工厂 | `src/models.py`：LR / DT / RF / LightGBM 统一 `fit/predict_proba` | 单测：四模型在合成数据上可训练、输出概率 |
| 指标 | `src/metrics.py`：AUC、KS、Recall@10%、Brier、AP | 单测覆盖 KS 与 Recall@k |
| E1 入口 | `scripts/15_run_e1.py`：四模型 × 5 折 + 时间切分，支持 `--exclude-early` | `results/e1_runs.csv` 与 `reports/tables/E1_baseline.csv` 齐全 |
| 图 | `reports/figs/roc_e1.png`、`importance_lgbm.png` | OOF ROC 叠加图 + Top20 重要性 |
| 敏感性 | `--exclude-early` 一行 | E1 与 E1-no-early 同表可比 |

DoD：`make e1` 一条命令产出上述文件；五折 AUC 波动（std）如实报告。

### P4 跨域迁移（E2—E4）

| 任务 | 文件 | 验收 |
|---|---|---|
| 迁移策略 | `src/transfer.py`：`merge_all()`（E2）、`weight_by_domain()`（E3）、`pretrain_finetune()`（E4 前置） | 单测：权重非负、归一化、不触碰验证集 |
| 实验入口 | `scripts/16_run_transfer.py` | E2/E3 各一行结果，含训练耗时 |
| 消融 | `scripts/18_ablation.py` | 去掉 派生/去重/降维/加权 四行可归因 |
| 汇总 | `reports/tables/E1_E4.csv`、`reports/R3_transfer.md` | 明确回答「迁移是否有效」，含负迁移证据 |

DoD：所有对比复用第 2 节同一份 splits；E1_E4 表可直接进报告。

### 提交链路

| 任务 | 文件 | 验收 |
|---|---|---|
| 生成 | `scripts/19_submission.py`：最优配置重训 → 预测 `test_public` → `submission.csv` | 5000 行、`id` 与 `test.loan_id` 同序、`isDefault∈[0,1]` |
| 校验 | 复用 `src.validation.check_submission` | 校验失败即非零退出 |
| 记录 | `results/submission_meta.json`（模型、特征数、AUC、时间） | 可追溯 |

### P5 报告与答辩

| 任务 | 文件 | 验收 |
|---|---|---|
| 终期报告 | `reports/final_report.docx` | 四环节 + E1—E4 + 结论 + 局限 |
| 答辩 PPT | `reports/slides.pptx` | 12—15 页，含 E1—E4 主表 |
| 复现说明 | `REPRODUCE.md` | 从原始 csv 到提交文件一条链 |

### 收尾

1. `reports/R2_features.md` 两处真实姓名 → 角色代称；
2. p2 文档对 `scripts/p2_validate.py`、`requirements-p2.txt`、`reports/p2_validation/`、P2 各表的引用改为「待补」说明；
3. `docs/HANDOFF.md` 推进到 P2、补链 `HANDOFF_COURSE_BASELINES.md` 与 `HANDOFF_P2.md`；
4. 两套字段层统一（`src/schema.py` 与 `src/feature_map.py` 二选一）；
5. `scripts/02_make_splits.py` 与 `scripts/02_prepare.py` 编号冲突，改名。

## 4. 工期

| 阶段 | 人日 |
|---|---|
| P3（含 E1 敏感性） | 3 |
| P4（E2/E3/E4） | 4 |
| 提交链路 | 0.5 |
| P5 报告 + PPT + 复现说明 | 3 |
| 收尾 | 0.5 |
| **合计** | **11**（三人并行约 1.5 周） |

最小可交付（时间紧时）：统一切分 → LR+LGBM 的 E1 → 仅 E2 → 一个 submission → E1/E2 表 + 报告，约 4—5 天；E3/E4 写入「后续工作」。

## 5. 风险

1. 750k 源域训练耗时：E2 先用 `--source-limit 200000` 预实验，再决定全量。
2. 两套切分/命名并存：本轮起以 P2 的 splits 为准，旧脚本结果只作复核，不再混用。
3. pandas 版本：课程实验按 3.x 写，仓库固定 2.2.3，合并后需逐脚本核对。
4. 提交次数限制：每日 3 次，B 榜只取最后一次，测试提交要节制。

## 6. 进度更新（2026-11-30）

- **P3/E1 已完成**：四模型 × 5 折 + 时间切分，含 `early_return` 与排除两版；
  AUC（含/不含）：RF 0.8832/0.6871、LR 0.8742/0.6855、LGBM 0.8727/0.6588、DT 0.8683/0.6422。
  产物：`results/e1_runs.csv`、`results/e1_no_early_runs.csv`、`reports/tables/E1_baseline*.csv`、`reports/figs/roc_e1*.png`、`importance_lgbm*.png`。
- **PSI 提速落地**：`src/prepare.py` 的数值 PSI 改为 `searchsorted + bincount`，与旧实现逐值一致；
  单跑 26.6s→2.3s，单折特征准备 30.8s→3.2s，全量 E1 214s→75s。新增 `tests/test_psi.py`（7 用例）。
- **合并**：`main` 已合入 PR #2（组员 C 的时间验证/LightGBM 对照/KS 分箱/重要性稳定性）与 p2 最终版（补齐 `p2_validation`、重命名 `HANDOFF_P2.md`/`R2_features.md`）。
- **脚本编号**：组员 C 占用 11–14，本仓库 E1 改为 15，P4 顺延为 16/17/18。

- **P4/E2 已完成（2026-11-30）**：`src/transfer.py` + `scripts/16_run_transfer.py`，源域 200k 抽样与全量 750k 各跑一遍（5 折 + 时间切分，LGBM/LR）：

  | 源域规模 | 模型 | 五折 AUC（Δ vs E1） | 时间切分 |
  |---|---|---|---|
  | 200k | LGBM | 0.8762（+0.0035） | 0.8513（E1 0.8596） |
  | 200k | LR | 0.8644（−0.0098） | 0.8402（E1 0.8493） |
  | 750k | LGBM | 0.8769（+0.0042） | 0.8529（E1 0.8596） |
  | 750k | LR | 0.8613（−0.0129） | 0.8386（E1 0.8493） |

  初步结论：直接融合对 LGBM 只有 +0.004 量级的增益，且时间切分上反而下降；LR 明确负迁移。E2 的"负迁移"结论基本成立，E3 加权是否值得，取决于能否把时间切分的差距拉回来。
- **P4/E3 已完成（2026-11-30）**：`scripts/17_run_e3.py`，域分类器给源域样本算 `p/(1-p)` 相似度权重，3 档上限（1/3/5），源域 200k：

  | 模型 | clip | 五折 AUC（Δ vs E2） | 时间切分 | 源域有效样本 |
  |---|---|---|---|---|
  | LGBM | 1 | 0.8758（−0.0004） | 0.8497 | 31,354 |
  | LGBM | 3 | 0.8752（−0.0010） | 0.8519 | 9,468 |
  | LGBM | 5 | 0.8751（−0.0011） | 0.8539 | 5,128 |
  | LR | 1 | 0.8639（−0.0005） | 0.8391 | 31,354 |
  | LR | 5 | 0.8604（−0.0040） | 0.8397 | 5,128 |

  关键发现：在**全部 68 个编码特征**上做域判别 AUC≈1.000（目标编码/秩/独热本身带域指纹，权重会饱和成常数）；改用**原始数值列**后 AUC=0.984、权重才有区分度。但即便把源域压到 2.6% 有效样本，AUC 仍不升反降，时间切分也只从 0.8513 回到 0.8539，低于 E1 的 0.8596。
  → **E3 结论：相似度加权无效，负迁移结论成立**；E2/E3 共同回答申请书「迁移是否有效」——否。
- **P4/E4 已完成（2026-11-30）**：`scripts/18_ablation.py`，单因子消融（LightGBM，5 折 + 时间切分）：

  | 配置 | 五折 AUC | Δ vs base | 时间切分 | 特征数 |
  |---|---|---|---|---|
  | base（派生+去重） | 0.8727 | — | 0.8596 | 86 |
  | 去掉派生特征 | 0.8714 | −0.0013 | 0.8619 | 73 |
  | 去掉去重 | 0.8727 | 0.0000 | 0.8596 | 86 |
  | 加 PCA 降维 | 0.8611 | **−0.0116** | 0.8447 | 31 |
  | E2 直接融合（200k） | 0.8762 | +0.0035* | 0.8513 | 69 |
  | E3 融合+加权 clip=5 | 0.8751 | +0.0024* | 0.8539 | 69 |

  \* 相对 base 的差值，但时间切分低于 base。
  结论：派生特征有微小正贡献（+0.0013），去重在目标域无效果（本身无重复），**PCA 降维明显有害（−0.0116）**；迁移两行在五折上略高、时间切分上更低，与 E2/E3 的负迁移结论一致。
> 变更记录：2026-11-28 初版；2026-11-30 补进度、编号调整、E2/E3/E4 结果。