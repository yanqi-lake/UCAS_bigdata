"""Check random-forest impurity-importance rank stability on development splits.

Run after placing in project/scripts:
    python scripts/14_feature_importance_stability.py

The fixed no-PCA random forest is refit on five saved training folds and
three expanding chronological windows. No holdout outcomes are used.
One-hot importances are summed into their original categorical variable.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score


def helpers_module():
    path = Path(__file__).with_name("11_time_validation.py")
    spec = importlib.util.spec_from_file_location("time_validation_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def raw_feature(transformed, numeric, categorical):
    if transformed.startswith("numeric__"):
        name = transformed[len("numeric__"):]
        if name.startswith("missingindicator_"):
            name = name[len("missingindicator_"):]
        if name in numeric:
            return name
    if transformed.startswith("categorical__"):
        name = transformed[len("categorical__"):]
        for column in sorted(categorical, key=len, reverse=True):
            if name.startswith(column + "_"):
                return column
    raise ValueError(f"无法将转换后特征映射回原始字段: {transformed}")


def grouped_importance(names, values, numeric, categorical):
    if len(names) != len(values):
        raise ValueError("特征名数量与重要性数量不符")
    result = {name: 0.0 for name in numeric + categorical}
    for name, value in zip(names, values):
        result[raw_feature(str(name), numeric, categorical)] += float(value)
    if not np.isclose(sum(result.values()), 1.0, atol=1e-8):
        raise AssertionError("聚合的重要性不为 1")
    return result


def make_plot(summary, output):
    top = summary.sort_values("cv_importance_mean", ascending=False).head(10).iloc[::-1]
    image = Image.new("RGB", (1150, 700), "white")
    d = ImageDraw.Draw(image)
    f = ImageFont.load_default()
    d.text((35, 22), "Random-forest importance across five stratified folds", fill="black", font=f)
    d.text((35, 48), "One-hot categories and missing indicators are grouped by original feature; bars show mean, line shows +/- SD", fill="#444444", font=f)
    left, right, top_y, row_h = 305, 1045, 110, 52
    maximum = float((top.cv_importance_mean + top.cv_importance_std).max()) * 1.12
    for i, (_, row) in enumerate(top.iterrows()):
        y = top_y + i * row_h
        d.text((35, y + 12), str(row.feature), fill="black", font=f)
        mean = float(row.cv_importance_mean)
        std = float(row.cv_importance_std)
        width = mean / maximum * (right - left)
        d.rectangle((left, y + 8, left + width, y + 31), fill="#4C78A8")
        x0 = left + max(0, mean - std) / maximum * (right - left)
        x1 = left + (mean + std) / maximum * (right - left)
        d.line((x0, y + 20, x1, y + 20), fill="#222222", width=3)
        d.line((x0, y + 15, x0, y + 25), fill="#222222", width=2)
        d.line((x1, y + 15, x1, y + 25), fill="#222222", width=2)
        d.text((min(right + 8, left + width + 8), y + 12), f"{mean:.3f}", fill="#333333", font=f)
    d.text((35, 654), "Impurity importance is descriptive, can favor high-cardinality features, and is not a causal effect.", fill="#994433", font=f)
    image.save(output)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output-root", type=Path, default=None)
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = args.output_root.resolve() if args.output_root else root
    h = helpers_module()
    data = next((p for p in (root / "data/raw/train_public.csv", root / "data/train_public.csv") if p.is_file()), None)
    if data is None:
        raise FileNotFoundError("找不到 train_public.csv")
    split_path = root / "data/splits/split_indices.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    with data.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != split["source_sha256"]:
        raise ValueError("数据哈希与固定切分不符")
    dev = set(split["train_indices"])
    holdout = set(split["holdout_indices"])
    if dev & holdout or len(dev) != 8000 or len(split["cv_validation_indices"]) != 5:
        raise ValueError("开发集/留出集或五折切分不符合预期")
    df = pd.read_csv(data, encoding="utf-8-sig")
    dates = pd.to_datetime(df["issue_date"], format="%Y/%m/%d", errors="raise")
    x = df[h.NUMERIC + h.CATEGORICAL].copy()
    for column in h.NUMERIC:
        x[column] = pd.to_numeric(x[column], errors="coerce")
    for column in h.CATEGORICAL:
        x[column] = x[column].astype("string").fillna("MISSING").astype(str)
    y = df["isDefault"].astype(int)

    windows = []
    for number, valid in enumerate(split["cv_validation_indices"], 1):
        valid_ids = sorted(valid)
        train_ids = sorted(dev - set(valid_ids))
        windows.append(("stratified_5fold", f"fold_{number}", train_ids, valid_ids))
    for window, start_str, end_str in h.WINDOWS:
        start, end = pd.Timestamp(start_str), pd.Timestamp(end_str)
        train_ids = sorted(i for i in dev if dates.iloc[i] < start)
        valid_ids = sorted(i for i in dev if start <= dates.iloc[i] < end)
        if dates.iloc[train_ids].max() >= dates.iloc[valid_ids].min():
            raise ValueError("时间窗口存在训练与验证日期交叉")
        windows.append(("expanding_time", window, train_ids, valid_ids))

    rows, score_rows = [], []
    for scheme, window, train_ids, valid_ids in windows:
        if set(train_ids + valid_ids) & holdout or set(train_ids) & set(valid_ids):
            raise AssertionError("验证触及留出集或训练验证重叠")
        model = RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            n_jobs=4, random_state=h.SEED,
        )
        pipe = h.pipeline(model)
        pipe.fit(x.iloc[train_ids], y.iloc[train_ids])
        probability = pipe.predict_proba(x.iloc[valid_ids])[:, 1]
        auc = float(roc_auc_score(y.iloc[valid_ids], probability))
        names = pipe.named_steps["preprocess"].get_feature_names_out()
        values = pipe.named_steps["model"].feature_importances_
        importance = grouped_importance(names, values, h.NUMERIC, h.CATEGORICAL)
        ordered = sorted(importance, key=lambda feature: (-importance[feature], feature))
        ranks = {feature: rank for rank, feature in enumerate(ordered, 1)}
        for feature, value in importance.items():
            rows.append({"scheme": scheme, "window": window, "feature": feature,
                         "importance": value, "rank": ranks[feature],
                         "in_top_5": int(ranks[feature] <= 5),
                         "in_top_10": int(ranks[feature] <= 10)})
        score_rows.append({"scheme": scheme, "window": window, "n_train": len(train_ids),
                           "n_valid": len(valid_ids), "auc": auc})
        print(f"{scheme:16s} {window:9s} AUC={auc:.4f} top5={ordered[:5]}", flush=True)

    scores = pd.DataFrame(score_rows)
    prior_cv = pd.read_csv(root / "results/pca_cv_folds_20261126T184807Z.csv")
    prior_time = pd.read_csv(root / "results/time_validation_folds_20261129T161632Z.csv")
    for _, row in scores.iterrows():
        if row.scheme == "stratified_5fold":
            previous = prior_cv[(prior_cv.scenario == "no_pca") &
                                (prior_cv.model == "random_forest") &
                                (prior_cv.fold == int(row.window.split("_")[1]))]
            reference = float(previous.roc_auc.iloc[0])
        else:
            previous = prior_time[(prior_time.model == "random_forest") &
                                  (prior_time.window == row.window)]
            reference = float(previous.roc_auc.iloc[0])
        if not np.isclose(row.auc, reference, atol=1e-10):
            raise AssertionError(f"{row.scheme}/{row.window} 与既有 AUC 不一致")

    detail = pd.DataFrame(rows)
    n_features = len(h.NUMERIC + h.CATEGORICAL)
    if len(detail) != len(windows) * n_features:
        raise AssertionError("重要性结果行数异常")
    cv = detail[detail.scheme == "stratified_5fold"]
    temporal = detail[detail.scheme == "expanding_time"]
    cv_summary = cv.groupby("feature", as_index=False).agg(
        cv_importance_mean=("importance", "mean"),
        cv_importance_std=("importance", "std"),
        cv_rank_mean=("rank", "mean"), cv_rank_min=("rank", "min"),
        cv_rank_max=("rank", "max"), cv_top_5_count=("in_top_5", "sum"),
        cv_top_10_count=("in_top_10", "sum"),
    )
    time_summary = temporal.groupby("feature", as_index=False).agg(
        time_importance_mean=("importance", "mean"),
        time_rank_mean=("rank", "mean"), time_rank_min=("rank", "min"),
        time_rank_max=("rank", "max"), time_top_5_count=("in_top_5", "sum"),
        time_top_10_count=("in_top_10", "sum"),
    )
    final_file = root / "results/final_holdout_feature_importance_20261126T185621Z.csv"
    final_transformed = pd.read_csv(final_file)
    final_importance = grouped_importance(final_transformed.transformed_feature,
                                           final_transformed.impurity_importance,
                                           h.NUMERIC, h.CATEGORICAL)
    final_ranked = sorted(final_importance, key=lambda feature: (-final_importance[feature], feature))
    final_table = pd.DataFrame({"feature": final_ranked,
                                "final_full_dev_importance": [final_importance[f] for f in final_ranked],
                                "final_full_dev_rank": list(range(1, n_features + 1))})
    summary = cv_summary.merge(time_summary, on="feature").merge(final_table, on="feature")
    summary = summary.sort_values(["cv_rank_mean", "feature"])

    pairs = []
    for scheme, part in (("stratified_5fold", cv), ("expanding_time", temporal)):
        by_window = {name: frame.set_index("feature")["rank"] for name, frame in part.groupby("window")}
        for (a, ra), (b, rb) in combinations(by_window.items(), 2):
            features = sorted(set(ra.index) & set(rb.index))
            rho = float(np.corrcoef(ra.loc[features], rb.loc[features])[0, 1])
            top10_a = {f for f in features if ra[f] <= 10}
            top10_b = {f for f in features if rb[f] <= 10}
            pairs.append({"scheme": scheme, "window_a": a, "window_b": b,
                          "spearman_rank_correlation": rho,
                          "top_10_overlap_count": len(top10_a & top10_b)})
    pair_table = pd.DataFrame(pairs)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_dir, figure_dir, report_dir = out / "results", out / "figures", out / "report"
    for folder in (result_dir, figure_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "folds": result_dir / f"feature_stability_folds_{stamp}.csv",
        "summary": result_dir / f"feature_stability_summary_{stamp}.csv",
        "rank_pairs": result_dir / f"feature_stability_rank_pairs_{stamp}.csv",
        "scores": result_dir / f"feature_stability_scores_{stamp}.csv",
        "metadata": result_dir / f"feature_stability_metadata_{stamp}.json",
        "figure": figure_dir / f"feature_stability_top10_{stamp}.png",
        "report": report_dir / f"feature_stability_notes_{stamp}.md",
    }
    detail.to_csv(paths["folds"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    pair_table.to_csv(paths["rank_pairs"], index=False, encoding="utf-8-sig")
    scores.to_csv(paths["scores"], index=False, encoding="utf-8-sig")
    metadata = {
        "source_data": str(data), "source_sha256": digest,
        "split_file": str(split_path), "final_importance_file": str(final_file),
        "model": "no-PCA random forest, n_estimators=200, max_depth=12, min_samples_leaf=10, random_state=2026, n_jobs=4",
        "features": {"numeric": h.NUMERIC, "categorical": h.CATEGORICAL,
                      "excluded": h.EXCLUDED},
        "importance": "scikit-learn impurity-based feature_importances_; one-hot columns and numeric missing indicators summed into their original input feature.",
        "ranking": "Rank 1 = highest grouped impurity importance; pairwise Pearson correlation of rank vectors is Spearman rank correlation; top-10 overlap also saved.",
        "validation": "All eight fold/window AUC values match previously saved results; reserved holdout outcomes are not read or refitted. Full-development importance file is used only for descriptive comparison.",
        "limitations": "Impurity importance can favor high-cardinality variables; grouping one-hot levels also affects ranks. Stable importance is neither a causal effect nor a guarantee of predictive utility under distribution shift.",
        "versions": {"pandas": pd.__version__, "numpy": np.__version__,
                     "sklearn": sklearn.__version__},
    }
    paths["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    make_plot(summary, paths["figure"])

    cv_pairs = pair_table[pair_table.scheme == "stratified_5fold"]
    time_pairs = pair_table[pair_table.scheme == "expanding_time"]
    lines = [
        "# 随机森林特征重要性排序稳定性", "",
        "沿用既定的无 PCA 随机森林，在开发集五折和三个扩展时间窗分别拟合。数值缺失指示与类别独热列按原始字段合并，共比较 28 个原始字段。全部八次 AUC 与已有实验结果一致；原留出集没有重新使用。", "",
        f"五折两两排名相关系数（Spearman）中位数为 **{cv_pairs.spearman_rank_correlation.median():.3f}**，范围 **{cv_pairs.spearman_rank_correlation.min():.3f}—{cv_pairs.spearman_rank_correlation.max():.3f}**；前十名交集的中位数为 **{cv_pairs.top_10_overlap_count.median():.0f}/10**。", "",
        f"三个时间窗两两排名相关系数中位数为 **{time_pairs.spearman_rank_correlation.median():.3f}**，范围 **{time_pairs.spearman_rank_correlation.min():.3f}—{time_pairs.spearman_rank_correlation.max():.3f}**。", "",
        "## 五折平均重要性排名（前十）", "",
        "| 字段 | 平均重要性 ± 标准差 | 五折排名范围 | 五折进入前十次数 | 时间窗进入前十次数 | 最终全开发集排名 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in summary.sort_values("cv_importance_mean", ascending=False).head(10).iterrows():
        lines.append(f"| {r.feature} | {r.cv_importance_mean:.4f} ± {r.cv_importance_std:.4f} | {int(r.cv_rank_min)}–{int(r.cv_rank_max)} | {int(r.cv_top_10_count)}/5 | {int(r.time_top_10_count)}/3 | {int(r.final_full_dev_rank)} |")
    lines += ["", "## 解读边界", "", "- 随机森林不纯度重要性只描述模型在训练中使用某字段分裂的程度；**不能解释为该字段导致违约**。", "- 高基数类别字段可能因候选切分较多而获得偏高的重要性；独热列合并后的数值也与单一数值列不完全同口径。", "- 排名相关性高仅说明这组切分下模型使用字段较一致，不能证明变量效应稳定或模型在新客群中仍有效。", "- 若需更稳健的解释，可另做验证集置换重要性；本文件没有将其结果冒充已完成实验。", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    print("\n", summary.head(12).to_string(index=False))
    print("\nCV rank-pair median", cv_pairs.spearman_rank_correlation.median(),
          "temporal median", time_pairs.spearman_rank_correlation.median())
    print("\nSaved:")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
