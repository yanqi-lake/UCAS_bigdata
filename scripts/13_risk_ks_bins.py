"""Compute KS and risk deciles from saved predictions; never refit a model.

Run after placing in project/scripts:
    python scripts/13_risk_ks_bins.py

Development uses out-of-fold predictions for no-PCA random forest.
Holdout uses the one-time final random-forest predictions. Decile boundaries
are descriptive and are not reused as a decision threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score, roc_curve


OOF_NAME = "pca_cv_oof_20261126T184807Z.csv"
HOLDOUT_NAME = "final_holdout_predictions_20261126T185621Z.csv"
METRICS_NAME = "final_holdout_metrics_20261126T185621Z.json"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ks_stats(frame, dataset, fold="pooled"):
    y = frame["isDefault"].to_numpy(dtype=int)
    p = frame["probability"].to_numpy(dtype=float)
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    gap = tpr - fpr
    peak = int(np.argmax(gap))
    return {
        "dataset": dataset, "fold": fold, "n": len(frame), "defaults": int(y.sum()),
        "default_rate": float(y.mean()), "roc_auc": float(roc_auc_score(y, p)),
        "ks": float(gap[peak]), "ks_score_cutoff_diagnostic": float(thresholds[peak]),
        "tpr_at_ks": float(tpr[peak]), "fpr_at_ks": float(fpr[peak]),
    }


def risk_deciles(frame, dataset):
    work = frame[["row_index", "isDefault", "probability"]].copy()
    # Both source prediction sets have unique probabilities, so qcut yields
    # exactly ten equal-frequency score groups. Decile 1 is highest risk.
    low_to_high = pd.qcut(work["probability"], q=10, labels=False, duplicates="raise")
    work["risk_decile"] = 10 - low_to_high.astype(int)
    base_rate = float(work["isDefault"].mean())
    total_defaults = int(work["isDefault"].sum())
    result = work.groupby("risk_decile", as_index=False).agg(
        n=("isDefault", "size"), defaults=("isDefault", "sum"),
        score_min=("probability", "min"), score_max=("probability", "max"),
        score_mean=("probability", "mean"),
    ).sort_values("risk_decile")
    if len(result) != 10 or result["n"].sum() != len(work):
        raise AssertionError("风险分箱数量异常")
    result.insert(0, "dataset", dataset)
    result["observed_default_rate"] = result["defaults"] / result["n"]
    result["baseline_default_rate"] = base_rate
    result["lift_vs_baseline"] = result["observed_default_rate"] / base_rate
    result["share_of_all_defaults"] = result["defaults"] / total_defaults
    result["cumulative_default_capture"] = result["defaults"].cumsum() / total_defaults
    return result


def chart_deciles(bins, path):
    image = Image.new("RGB", (1120, 650), "white")
    d = ImageDraw.Draw(image)
    f = ImageFont.load_default()
    d.text((45, 25), "Observed default rate by risk decile (1 = highest predicted risk)", fill="black", font=f)
    d.text((45, 52), "Equal-count bins are formed separately in development OOF and final holdout; descriptive only", fill="#444444", font=f)
    left, right, top, bottom = 100, 1050, 105, 545
    highest = max(.4, float(bins["observed_default_rate"].max()) * 1.15)
    ceiling = np.ceil(highest * 10) / 10
    for tick in np.linspace(0, ceiling, 6):
        y = bottom - tick / ceiling * (bottom - top)
        d.line((left, y, right, y), fill="#dddddd", width=1)
        d.text((40, y - 8), f"{tick:.0%}", fill="black", font=f)
    for i in range(1, 11):
        x = left + (i - .5) * (right - left) / 10
        d.text((x - 5, bottom + 15), str(i), fill="black", font=f)
        for dataset, shift, color in (("development_oof", -18, "#4C78A8"), ("final_holdout", 6, "#F58518")):
            row = bins[(bins.dataset == dataset) & (bins.risk_decile == i)].iloc[0]
            height = float(row.observed_default_rate) / ceiling * (bottom - top)
            d.rectangle((x + shift, bottom - height, x + shift + 22, bottom), fill=color)
    d.rectangle((255, 595, 272, 609), fill="#4C78A8")
    d.text((280, 595), "Development out-of-fold", fill="black", font=f)
    d.rectangle((610, 595, 627, 609), fill="#F58518")
    d.text((635, 595), "Final holdout", fill="black", font=f)
    image.save(path)


def chart_ks(frame, ks_record, path):
    sorted_frame = frame.sort_values(["probability", "row_index"], ascending=[False, True])
    y = sorted_frame["isDefault"].to_numpy(dtype=int)
    positives = np.cumsum(y) / y.sum()
    negatives = np.cumsum(1 - y) / (len(y) - y.sum())
    xs = np.arange(1, len(y) + 1) / len(y)
    gap = positives - negatives
    peak = int(np.argmax(gap))
    if not np.isclose(gap[peak], ks_record["ks"]):
        raise AssertionError("按风险排序的累计差值与 ROC KS 不一致")
    image = Image.new("RGB", (1040, 640), "white")
    d = ImageDraw.Draw(image)
    f = ImageFont.load_default()
    d.text((45, 25), f"Final holdout KS = {ks_record['ks']:.4f} (diagnostic, not threshold selection)", fill="black", font=f)
    left, right, top, bottom = 105, 965, 85, 555
    for tick in np.linspace(0, 1, 6):
        x = left + tick * (right - left)
        yy = bottom - tick * (bottom - top)
        d.line((x, top, x, bottom), fill="#eeeeee", width=1)
        d.line((left, yy, right, yy), fill="#eeeeee", width=1)
        d.text((x - 10, bottom + 10), f"{tick:.1f}", fill="#333333", font=f)
        d.text((55, yy - 8), f"{tick:.1f}", fill="#333333", font=f)
    d.line((left, top, left, bottom, right, bottom), fill="black", width=2)
    def points(values):
        return [(left + float(x) * (right - left), bottom - float(v) * (bottom - top)) for x, v in zip(xs, values)]
    d.line(points(positives), fill="#B04B4B", width=3)
    d.line(points(negatives), fill="#4C78A8", width=3)
    x_peak = left + xs[peak] * (right - left)
    y_pos = bottom - positives[peak] * (bottom - top)
    y_neg = bottom - negatives[peak] * (bottom - top)
    d.line((x_peak, y_pos, x_peak, y_neg), fill="#111111", width=3)
    d.text((x_peak + 8, (y_pos + y_neg) / 2), f"KS {ks_record['ks']:.3f}", fill="black", font=f)
    d.text((240, 602), "Red: cumulative share of defaults", fill="#B04B4B", font=f)
    d.text((565, 602), "Blue: cumulative share of non-defaults", fill="#4C78A8", font=f)
    image.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output-root", type=Path, default=None)
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = args.output_root.resolve() if args.output_root else root
    result_source = root / "results"
    paths_in = {"oof": result_source / OOF_NAME, "holdout": result_source / HOLDOUT_NAME,
                "metrics": result_source / METRICS_NAME, "split": root / "data/splits/split_indices.json"}
    for path in paths_in.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    split = json.loads(paths_in["split"].read_text(encoding="utf-8"))
    existing = json.loads(paths_in["metrics"].read_text(encoding="utf-8"))
    if split["source_sha256"] != existing["source_sha256"] or existing["model"] != "random_forest" or existing["scenario"] != "no_pca":
        raise ValueError("结果文件与原有固定方案不符")
    raw_oof = pd.read_csv(paths_in["oof"])
    oof = raw_oof[(raw_oof["scenario"] == "no_pca") & (raw_oof["model"] == "random_forest")].copy()
    holdout = pd.read_csv(paths_in["holdout"])
    if len(oof) != len(split["train_indices"]) or len(holdout) != len(split["holdout_indices"]):
        raise ValueError("预测行数与保存切分不符")
    if set(oof.row_index) != set(split["train_indices"]) or set(holdout.row_index) != set(split["holdout_indices"]):
        raise ValueError("预测行索引与保存切分不符")
    if oof.row_index.duplicated().any() or holdout.row_index.duplicated().any():
        raise ValueError("预测文件中有重复行索引")
    fold_map = {i: number for number, fold in enumerate(split["cv_validation_indices"], 1) for i in fold}
    if any(fold_map[int(i)] != int(fold) for i, fold in zip(oof.row_index, oof.fold)):
        raise ValueError("折外预测的折号与固定切分不符")
    for frame in (oof, holdout):
        if set(frame.isDefault.unique()) != {0, 1} or frame.probability.isna().any() or not frame.probability.between(0, 1).all():
            raise ValueError("标签或预测概率无效")
        if frame.probability.nunique() != len(frame):
            raise ValueError("当前数据有相同分数，需先定义并列分箱规则")
    if int(holdout.isDefault.sum()) != existing["holdout_positive"]:
        raise ValueError("留出集违约数与原评价不符")
    if not np.isclose(roc_auc_score(holdout.isDefault, holdout.probability), existing["roc_auc"]):
        raise ValueError("留出集 AUC 与原评价不符")
    if not np.array_equal((holdout.probability >= existing["threshold"]).astype(int), holdout.predicted_at_frozen_threshold.to_numpy()):
        raise ValueError("原留出集固定阈值预测不一致")

    ks_rows = [ks_stats(oof, "development_oof"), ks_stats(holdout, "final_holdout")]
    fold_rows = [ks_stats(group, "development_oof", f"fold_{int(fold)}") for fold, group in oof.groupby("fold")]
    bins = pd.concat([risk_deciles(oof, "development_oof"), risk_deciles(holdout, "final_holdout")], ignore_index=True)
    assert len(bins) == 20 and sum(bins.loc[bins.dataset == "final_holdout", "defaults"]) == existing["holdout_positive"]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_dir, figure_dir, report_dir = out / "results", out / "figures", out / "report"
    for folder in (result_dir, figure_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    paths_out = {
        "summary": result_dir / f"risk_ks_summary_{stamp}.csv",
        "folds": result_dir / f"risk_ks_oof_folds_{stamp}.csv",
        "deciles": result_dir / f"risk_deciles_{stamp}.csv",
        "metadata": result_dir / f"risk_ks_metadata_{stamp}.json",
        "decile_figure": figure_dir / f"risk_decile_default_rate_{stamp}.png",
        "ks_figure": figure_dir / f"risk_ks_final_holdout_{stamp}.png",
        "report": report_dir / f"risk_ks_notes_{stamp}.md",
    }
    pd.DataFrame(ks_rows).to_csv(paths_out["summary"], index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(paths_out["folds"], index=False, encoding="utf-8-sig")
    bins.to_csv(paths_out["deciles"], index=False, encoding="utf-8-sig")
    metadata = {
        "input_files": {key: {"path": str(value), "sha256": sha256(value)} for key, value in paths_in.items()},
        "selection": "no_pca random_forest for development OOF; frozen final_holdout predictions for holdout",
        "ks_definition": "max(TPR-FPR) from probabilities via sklearn roc_curve(drop_intermediate=False)",
        "risk_deciles": "Separate equal-frequency qcut per dataset; decile 1 is highest predicted risk; 10 groups because all probabilities are unique in these files.",
        "threshold_policy": "The score at maximum KS is diagnostic only. The previously frozen classification threshold remains 0.19; no model or threshold is refitted or selected.",
        "interpretation_limit": "Development OOF is pooled from five models fitted on different folds. Final holdout has already been inspected once; these post-hoc descriptive figures must not be used for further model selection.",
        "versions": {"pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    paths_out["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    chart_deciles(bins, paths_out["decile_figure"])
    chart_ks(holdout, ks_rows[1], paths_out["ks_figure"])

    top_dev = bins[(bins.dataset == "development_oof") & (bins.risk_decile == 1)].iloc[0]
    top_hold = bins[(bins.dataset == "final_holdout") & (bins.risk_decile == 1)].iloc[0]
    top20_hold = bins[(bins.dataset == "final_holdout") & (bins.risk_decile <= 2)]
    lines = [
        "# KS 与风险分箱：固定随机森林方案的描述性分析", "",
        "使用已有开发集五折折外预测与已完成的一次性留出集预测；不重新训练、不选择阈值。两组均为排除三个提前还款字段、无 PCA 的随机森林。", "",
        "## KS 与 AUC", "", "| 数据 | 样本数 | 违约数 | 违约率 | AUC | KS |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in ks_rows:
        lines.append(f"| {r['dataset']} | {r['n']} | {r['defaults']} | {r['default_rate']:.2%} | {r['roc_auc']:.4f} | {r['ks']:.4f} |")
    lines += ["", "KS 定义为所有分数截点上 `TPR−FPR` 的最大值。对应的分数截点只用于解释 KS，**不替代已固定的分类阈值 0.19**。", "", "## 风险十等分", "", "每个数据集按预测概率独立排序并等人数分成十组；第 1 组风险最高。`lift` = 该组实际违约率 ÷ 该数据集总体违约率。", "", "| 数据 | 最高风险组人数 | 该组违约人数 | 该组违约率 | Lift | 捕获全部违约占比 |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in (("development_oof", top_dev), ("final_holdout", top_hold)):
        lines.append(f"| {name} | {int(r.n)} | {int(r.defaults)} | {r.observed_default_rate:.2%} | {r.lift_vs_baseline:.2f} | {r.share_of_all_defaults:.2%} |")
    lines += ["", f"留出集前两个高风险组共 {int(top20_hold['n'].sum())} 人，包含 {int(top20_hold['defaults'].sum())} 名违约者，占留出集全部违约者的 {top20_hold['defaults'].sum()/existing['holdout_positive']:.2%}。", "", "完整十组的概率范围、平均概率、实际违约率、Lift 和累计捕获率见 `results/risk_deciles_*.csv`。", "", "## 解释边界", "", "- 开发集折外预测由五个不同拟合模型产生；汇总 KS 属于折外预测整体的描述，另保存各折 KS 以显示波动。", "- 留出集已经用于原方案的一次评价。本次只做事后描述，不根据分箱或 KS 截点改特征、模型、阈值。", "- 十等分是各数据集单独按概率排序形成的描述性组，不是预先冻结的业务评分区间；比较组间趋势时注意这个区别。", "- 风险组违约率反映排序，不足以单独证明概率校准良好。", ""]
    paths_out["report"].write_text("\n".join(lines), encoding="utf-8")
    print(pd.DataFrame(ks_rows).to_string(index=False))
    print("\nTop risk groups:")
    print(bins[bins.risk_decile <= 2][["dataset", "risk_decile", "n", "defaults", "observed_default_rate", "lift_vs_baseline", "cumulative_default_capture"]].to_string(index=False))
    print("\nSaved:")
    for path in paths_out.values():
        print(path)


if __name__ == "__main__":
    main()
