"""Chronological backtest on the saved 8,000-row development set.

Run after placing in project/scripts:
    python scripts/11_time_validation.py

Or run from another directory:
    python 11_time_validation.py --project-root C:/.../LoanDefaultPrediction \
        --output-root C:/.../staging

This is a robustness analysis of fixed feature and model choices. It never
uses the reserved 2,000-row holdout for training, validation, or selection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from PIL import Image, ImageDraw, ImageFont
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


NUMERIC = [
    "total_loan", "year_of_loan", "interest", "monthly_payment",
    "debt_loan_ratio", "del_in_18month", "scoring_low", "scoring_high",
    "known_outstanding_loan", "known_dero", "pub_dero_bankrup",
    "recircle_b", "recircle_u", "f0", "f1", "f2", "f3", "f4",
]
CATEGORICAL = [
    "class", "employer_type", "industry", "work_year", "house_exist",
    "censor_status", "use", "region", "initial_list_status", "app_type",
]
EXCLUDED = ["early_return", "early_return_amount", "early_return_amount_3mon"]
SEED = 2026
WINDOWS = [
    ("2015", "2015-01-01", "2016-01-01"),
    ("2016", "2016-01-01", "2017-01-01"),
    ("2017-2018", "2017-01-01", "2019-01-01"),
]


def pipeline(estimator):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def metrics(actual, probability, threshold):
    predicted = (probability >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(actual, probability)
    return {
        "roc_auc": float(roc_auc_score(actual, probability)),
        "ks": float(np.max(tpr - fpr)),
        "average_precision": float(average_precision_score(actual, probability)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
    }


def save_figure(summary, target):
    im = Image.new("RGB", (1100, 610), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    colors = {"logistic_regression": "#4C78A8", "decision_tree": "#F58518", "random_forest": "#54A24B"}
    d.text((42, 25), "Chronological backtest: ROC-AUC by validation period", fill="black", font=font)
    d.text((42, 52), "Train on earlier issue dates; fixed features and hyperparameters; development set only", fill="#444444", font=font)
    left, right, top, bottom = 110, 1030, 110, 520
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9):
        y = bottom - (tick - 0.5) / 0.4 * (bottom - top)
        d.line((left, y, right, y), fill="#dddddd", width=1)
        d.text((55, y - 8), f"{tick:.1f}", fill="#333333", font=font)
    groups = ["2015", "2016", "2017-2018"]
    for i, window in enumerate(groups):
        center = left + (i + 0.5) * (right - left) / len(groups)
        d.text((center - 35, bottom + 18), window, fill="black", font=font)
        for j, model in enumerate(colors):
            value = float(summary.loc[(summary.model == model) & (summary.window == window), "roc_auc"].iloc[0])
            x0 = center - 88 + j * 58
            y0 = bottom - max(0, value - 0.5) / 0.4 * (bottom - top)
            d.rectangle((x0, y0, x0 + 45, bottom), fill=colors[model])
            d.text((x0 - 2, y0 - 20), f"{value:.3f}", fill="#222222", font=font)
    for j, (model, color) in enumerate(colors.items()):
        x = 115 + j * 270
        d.rectangle((x, 566, x + 18, 580), fill=color)
        d.text((x + 26, 566), model, fill="black", font=font)
    im.save(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output-root", type=Path, default=None)
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = args.output_root.resolve() if args.output_root else root
    data = next((p for p in (root / "data/raw/train_public.csv", root / "data/train_public.csv") if p.is_file()), None)
    if data is None:
        raise FileNotFoundError("找不到 train_public.csv")
    split_path = root / "data/splits/split_indices.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    with data.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != split["source_sha256"]:
        raise ValueError("数据哈希与固定切分文件不一致")
    df = pd.read_csv(data, encoding="utf-8-sig")
    if not set(NUMERIC + CATEGORICAL + ["issue_date", "isDefault"]) <= set(df.columns):
        raise ValueError("训练集缺少必要字段")
    dev = set(split["train_indices"])
    holdout = set(split["holdout_indices"])
    if len(df) != len(dev) + len(holdout) or dev & holdout or len(dev) != 8000:
        raise ValueError("固定开发集与留出集不符合预期")
    dates = pd.to_datetime(df["issue_date"], format="%Y/%m/%d", errors="raise")
    x = df[NUMERIC + CATEGORICAL].copy()
    for col in NUMERIC:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in CATEGORICAL:
        x[col] = x[col].astype("string").fillna("MISSING").astype(str)
    y = df["isDefault"].astype(int)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "decision_tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=10, n_jobs=4, random_state=SEED),
    }
    rows, predictions, windows_meta = [], [], []
    all_valid = set()
    for name, start_str, end_str in WINDOWS:
        start, end = pd.Timestamp(start_str), pd.Timestamp(end_str)
        fit_ids = sorted(i for i in dev if dates.iloc[i] < start)
        valid_ids = sorted(i for i in dev if start <= dates.iloc[i] < end)
        if not fit_ids or not valid_ids or all_valid.intersection(valid_ids):
            raise ValueError(f"时间窗 {name} 为空或验证样本重复")
        all_valid.update(valid_ids)
        if set(fit_ids) & holdout or set(valid_ids) & holdout:
            raise AssertionError("时间验证触及原留出集")
        if dates.iloc[fit_ids].max() >= dates.iloc[valid_ids].min():
            raise AssertionError("训练时间与验证时间交叉")
        actual = y.iloc[valid_ids].to_numpy()
        if len(np.unique(actual)) != 2:
            raise ValueError(f"时间窗 {name} 未同时包含两类")
        windows_meta.append({"window": name, "train_rows": len(fit_ids), "valid_rows": len(valid_ids), "valid_positive": int(actual.sum()), "train_date_max": dates.iloc[fit_ids].max().date().isoformat(), "valid_date_min": dates.iloc[valid_ids].min().date().isoformat(), "valid_date_max": dates.iloc[valid_ids].max().date().isoformat()})
        for model_name, estimator in models.items():
            pipe = pipeline(estimator)
            start_time = time.perf_counter()
            pipe.fit(x.iloc[fit_ids], y.iloc[fit_ids])
            seconds = time.perf_counter() - start_time
            probability = pipe.predict_proba(x.iloc[valid_ids])[:, 1]
            fixed = metrics(actual, probability, .5)
            selected = metrics(actual, probability, .19) if model_name == "random_forest" else None
            rows.append({
                "window": name, "model": model_name, "train_rows": len(fit_ids),
                "valid_rows": len(valid_ids), "valid_positive": int(actual.sum()),
                "valid_default_rate": float(actual.mean()), "train_date_max": windows_meta[-1]["train_date_max"],
                "valid_date_min": windows_meta[-1]["valid_date_min"], "valid_date_max": windows_meta[-1]["valid_date_max"],
                "roc_auc": fixed["roc_auc"], "ks": fixed["ks"], "average_precision": fixed["average_precision"],
                "f1_at_0_5": fixed["f1"], "precision_at_0_5": fixed["precision"], "recall_at_0_5": fixed["recall"],
                "f1_at_0_19": selected["f1"] if selected else np.nan,
                "precision_at_0_19": selected["precision"] if selected else np.nan,
                "recall_at_0_19": selected["recall"] if selected else np.nan,
                "train_seconds": seconds,
            })
            predictions.extend({"row_index": i, "issue_date": dates.iloc[i].date().isoformat(), "window": name, "model": model_name, "isDefault": int(label), "probability": float(prob)} for i, label, prob in zip(valid_ids, actual, probability))
            print(f"{name:9s} {model_name:20s} n={len(valid_ids):4d} AUC={fixed['roc_auc']:.4f} KS={fixed['ks']:.4f}", flush=True)
    folds = pd.DataFrame(rows)
    prediction_table = pd.DataFrame(predictions)
    if len(prediction_table) != len(all_valid) * len(models):
        raise AssertionError("预测行数不符合预期")
    summary = folds.groupby("model", as_index=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        ks_mean=("ks", "mean"), ks_std=("ks", "std"),
        average_precision_mean=("average_precision", "mean"),
        recall_at_0_5_mean=("recall_at_0_5", "mean"),
        recall_at_0_19_mean=("recall_at_0_19", "mean"),
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_dir, figure_dir, report_dir = out / "results", out / "figures", out / "report"
    for folder in (result_dir, figure_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "folds": result_dir / f"time_validation_folds_{stamp}.csv",
        "summary": result_dir / f"time_validation_summary_{stamp}.csv",
        "predictions": result_dir / f"time_validation_predictions_{stamp}.csv",
        "metadata": result_dir / f"time_validation_metadata_{stamp}.json",
        "figure": figure_dir / f"time_validation_auc_{stamp}.png",
        "report": report_dir / f"time_validation_notes_{stamp}.md",
    }
    folds.to_csv(paths["folds"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    prediction_table.to_csv(paths["predictions"], index=False, encoding="utf-8-sig")
    metadata = {
        "data": str(data), "data_sha256": digest, "split_file": str(split_path),
        "method": "Expanding-window chronological backtest by issue_date, using only saved train_indices. Validation: 2015, 2016, 2017-2018; training: all earlier dates within development set.",
        "windows": windows_meta, "development_rows": len(dev), "reserved_holdout_rows_not_used": len(holdout),
        "excluded_features": EXCLUDED, "numeric_features": NUMERIC, "categorical_features": CATEGORICAL,
        "preprocessing": "Numeric median imputation with missingness indicators, standard scaling; categorical mode imputation and one-hot encoding. Fit only on each earlier-date training window.",
        "models": {name: model.get_params() for name, model in models.items()},
        "metric_policy": "ROC-AUC, KS=max(TPR-FPR), and AP from probabilities; F1/precision/recall at fixed 0.5 for all models. For random forest, also report fixed prior threshold 0.19. No threshold tuning here.",
        "interpretation_limit": "Retrospective robustness check: model settings and 0.19 threshold were previously selected on the full development set. These time windows are not an independent external test. Different validation periods and training sizes also prevent direct causal attribution of differences from random CV.",
        "versions": {"python": __import__("sys").version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__},
    }
    paths["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    save_figure(folds, paths["figure"])
    lines = [
        "# 按时间切分验证：目标域开发集", "",
        "使用固定 8,000 条开发样本，按 `issue_date` 构造扩展窗口。2015、2016、2017—2018 年分别为验证期；每期仅使用更早日期训练。原 2,000 条留出集和 `test_public.csv` 未参与。", "",
        "| 验证期 | 训练数 | 验证数 | 违约数 | 模型 | AUC | KS | AP | Recall@0.5 |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['window']} | {r['train_rows']} | {r['valid_rows']} | {r['valid_positive']} | {r['model']} | {r['roc_auc']:.4f} | {r['ks']:.4f} | {r['average_precision']:.4f} | {r['recall_at_0_5']:.4f} |")
    lines += ["", "## 三个时间窗的算术均值与波动", "", "| 模型 | AUC 均值 ± 标准差 | KS 均值 ± 标准差 |", "|---|---:|---:|"]
    for _, r in summary.iterrows():
        lines.append(f"| {r['model']} | {r['roc_auc_mean']:.4f} ± {r['roc_auc_std']:.4f} | {r['ks_mean']:.4f} ± {r['ks_std']:.4f} |")
    lines += ["", "## 已选随机森林阈值 0.19 的时间窗表现", "", "| 验证期 | Precision | Recall | F1 |", "|---|---:|---:|---:|"]
    for r in rows:
        if r["model"] == "random_forest":
            lines.append(f"| {r['window']} | {r['precision_at_0_19']:.4f} | {r['recall_at_0_19']:.4f} | {r['f1_at_0_19']:.4f} |")
    lines += ["", "## 解释边界", "", "- 这是一项时间稳健性检查。模型参数、特征方案及随机森林 0.19 阈值此前已在整个开发集上选定，因此不能称这些时间窗口为完全独立的测试集。", "- 各验证期的训练样本量和违约率不同，时间验证与先前随机五折均值不可当作同条件的模型改进幅度。", "- KS 按 `max(TPR−FPR)` 计算；AUC、KS、AP 均使用概率，不依赖分类阈值。", "- 若正式重做模型选择，应另建完整的时间顺序训练、调参和最终测试方案，并保留原有结果作为旧实验。", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved:")
    for p in paths.values():
        print(p)
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
