"""CPU LightGBM comparison on the saved target-domain development set.

Uses the same feature policy, preprocessing, stratified five folds and
chronological windows as the three course models. Never reads the reserved
holdout's outcomes or test_public. No hyperparameter or threshold search.

Run after placing in project/scripts:
    python scripts/12_compare_lightgbm.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


def load_time_helpers():
    path = Path(__file__).with_name("11_time_validation.py")
    spec = importlib.util.spec_from_file_location("time_validation_helpers", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_models(seed):
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "decision_tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=seed),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=10,
            n_jobs=4, random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            boosting_type="gbdt", n_estimators=200, learning_rate=0.05,
            num_leaves=31, min_child_samples=20, reg_lambda=1.0,
            random_state=seed, n_jobs=4, verbosity=-1,
        ),
    }


def draw_comparison(summary, folds, path):
    image = Image.new("RGB", (1100, 620), "white")
    d = ImageDraw.Draw(image)
    f = ImageFont.load_default()
    colors = {"logistic_regression": "#4C78A8", "decision_tree": "#F58518", "random_forest": "#54A24B", "lightgbm": "#B279A2"}
    d.text((40, 25), "Matched development-set comparison: mean ROC-AUC", fill="black", font=f)
    d.text((40, 50), "Bars start at chance AUC=0.5; same features/splits; fixed LightGBM parameters; no holdout", fill="#444444", font=f)
    left, right, top, bottom = 130, 1040, 110, 500
    for tick in (0.5, 0.6, 0.7, 0.8):
        y = bottom - (tick - 0.5) / 0.3 * (bottom - top)
        d.line((left, y, right, y), fill="#dddddd", width=1)
        d.text((78, y - 8), f"{tick:.1f}", fill="black", font=f)
    schemes = [("stratified_5fold", "Stratified 5-fold"), ("expanding_time", "Expanding time")]
    models = list(colors)
    for i, (scheme, label) in enumerate(schemes):
        center = left + (i + .5) * (right - left) / 2
        d.text((center - 58, bottom + 18), label, fill="black", font=f)
        for j, model in enumerate(models):
            row = summary[(summary.scheme == scheme) & (summary.model == model)].iloc[0]
            auc = float(row.roc_auc_mean)
            x0 = center - 132 + 66 * j
            y0 = bottom - max(0, auc - .5) / .3 * (bottom - top)
            d.rectangle((x0, y0, x0 + 50, bottom), fill=colors[model])
            d.text((x0 - 1, y0 - 20), f"{auc:.3f}", fill="#222222", font=f)
    for j, (model, color) in enumerate(colors.items()):
        x = 55 + j * 270
        d.rectangle((x, 566, x + 17, 580), fill=color)
        d.text((x + 25, 566), model, fill="black", font=f)
    image.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--output-root", type=Path, default=None)
    args = ap.parse_args()
    root = args.project_root.resolve()
    out = args.output_root.resolve() if args.output_root else root
    helpers = load_time_helpers()
    data = next((p for p in (root / "data/raw/train_public.csv", root / "data/train_public.csv") if p.is_file()), None)
    if data is None:
        raise FileNotFoundError("找不到 train_public.csv")
    split_path = root / "data/splits/split_indices.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    with data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != split["source_sha256"]:
        raise ValueError("数据与固定切分的 SHA256 不一致")
    df = pd.read_csv(data, encoding="utf-8-sig")
    dev = set(split["train_indices"])
    holdout = set(split["holdout_indices"])
    if len(df) != len(dev) + len(holdout) or len(dev) != 8000 or dev & holdout:
        raise ValueError("固定开发集或留出集不符合预期")
    if not set(helpers.NUMERIC + helpers.CATEGORICAL + ["issue_date", "isDefault"]) <= set(df.columns):
        raise ValueError("训练集缺少必要字段")
    x = df[helpers.NUMERIC + helpers.CATEGORICAL].copy()
    for col in helpers.NUMERIC:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    for col in helpers.CATEGORICAL:
        x[col] = x[col].astype("string").fillna("MISSING").astype(str)
    y = df["isDefault"].astype(int)
    dates = pd.to_datetime(df["issue_date"], format="%Y/%m/%d", errors="raise")
    models = make_models(helpers.SEED)

    windows = []
    cv_folds = split["cv_validation_indices"]
    if len(cv_folds) != 5 or set().union(*(set(v) for v in cv_folds)) != dev:
        raise ValueError("分层五折文件不符合预期")
    for j, valid in enumerate(cv_folds, 1):
        valid_set = set(valid)
        if not valid_set <= dev:
            raise ValueError("交叉验证样本超出开发集")
        windows.append(("stratified_5fold", f"fold_{j}", sorted(dev - valid_set), sorted(valid_set)))
    for window, start_str, end_str in helpers.WINDOWS:
        start, end = pd.Timestamp(start_str), pd.Timestamp(end_str)
        train_ids = sorted(i for i in dev if dates.iloc[i] < start)
        valid_ids = sorted(i for i in dev if start <= dates.iloc[i] < end)
        if not train_ids or not valid_ids or dates.iloc[train_ids].max() >= dates.iloc[valid_ids].min():
            raise ValueError(f"时间窗 {window} 无效")
        windows.append(("expanding_time", window, train_ids, valid_ids))

    rows, prediction_rows = [], []
    for scheme, window, train_ids, valid_ids in windows:
        if set(train_ids) & set(valid_ids) or set(train_ids + valid_ids) & holdout:
            raise AssertionError("数据划分出现交叉或触及留出集")
        actual = y.iloc[valid_ids].to_numpy()
        if len(np.unique(actual)) != 2:
            raise ValueError(f"{scheme}/{window} 只有一个标签类别")
        for model_name, estimator in models.items():
            pipe = helpers.pipeline(estimator)
            tic = time.perf_counter()
            pipe.fit(x.iloc[train_ids], y.iloc[train_ids])
            seconds = time.perf_counter() - tic
            probability = pipe.predict_proba(x.iloc[valid_ids])[:, 1]
            scores = helpers.metrics(actual, probability, .5)
            rows.append({
                "scheme": scheme, "window": window, "model": model_name,
                "n_train": len(train_ids), "n_valid": len(valid_ids),
                "n_valid_positive": int(actual.sum()), "valid_default_rate": float(actual.mean()),
                "roc_auc": scores["roc_auc"], "ks": scores["ks"],
                "average_precision": scores["average_precision"],
                "f1_at_0_5": scores["f1"], "precision_at_0_5": scores["precision"],
                "recall_at_0_5": scores["recall"], "train_seconds": seconds,
            })
            prediction_rows.extend({
                "scheme": scheme, "window": window, "model": model_name,
                "row_index": idx, "isDefault": int(label), "probability": float(prob),
            } for idx, label, prob in zip(valid_ids, actual, probability))
            print(f"{scheme:16s} {window:9s} {model_name:20s} AUC={scores['roc_auc']:.4f} KS={scores['ks']:.4f}", flush=True)

    folds = pd.DataFrame(rows)
    predictions = pd.DataFrame(prediction_rows)
    if len(folds) != 32 or len(predictions) != (8000 + sum(len(v[3]) for v in windows[5:])) * len(models):
        raise AssertionError("结果数量不符合预期")
    if predictions.duplicated(["scheme", "model", "row_index"]).any():
        raise AssertionError("同方案模型出现重复预测")
    summary = folds.groupby(["scheme", "model"], as_index=False).agg(
        n_windows=("roc_auc", "size"), roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"), ks_mean=("ks", "mean"),
        ks_std=("ks", "std"), average_precision_mean=("average_precision", "mean"),
        f1_at_0_5_mean=("f1_at_0_5", "mean"),
        precision_at_0_5_mean=("precision_at_0_5", "mean"),
        recall_at_0_5_mean=("recall_at_0_5", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
    )
    paired = []
    for scheme in ("stratified_5fold", "expanding_time"):
        for window in folds.loc[folds.scheme == scheme, "window"].unique():
            part = folds[(folds.scheme == scheme) & (folds.window == window)]
            lgbm = part.loc[part.model == "lightgbm"].iloc[0]
            rf = part.loc[part.model == "random_forest"].iloc[0]
            paired.append({"scheme": scheme, "window": window,
                           "auc_lightgbm": lgbm.roc_auc, "auc_random_forest": rf.roc_auc,
                           "delta_auc_lightgbm_minus_rf": lgbm.roc_auc - rf.roc_auc,
                           "ks_lightgbm": lgbm.ks, "ks_random_forest": rf.ks,
                           "delta_ks_lightgbm_minus_rf": lgbm.ks - rf.ks})
    paired = pd.DataFrame(paired)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result_dir, figure_dir, report_dir = out / "results", out / "figures", out / "report"
    for folder in (result_dir, figure_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)
    paths = {
        "folds": result_dir / f"lightgbm_matched_folds_{stamp}.csv",
        "summary": result_dir / f"lightgbm_matched_summary_{stamp}.csv",
        "paired": result_dir / f"lightgbm_matched_paired_{stamp}.csv",
        "predictions": result_dir / f"lightgbm_matched_predictions_{stamp}.csv.gz",
        "metadata": result_dir / f"lightgbm_matched_metadata_{stamp}.json",
        "figure": figure_dir / f"lightgbm_matched_auc_{stamp}.png",
        "report": report_dir / f"lightgbm_matched_notes_{stamp}.md",
    }
    folds.to_csv(paths["folds"], index=False, encoding="utf-8-sig")
    summary.to_csv(paths["summary"], index=False, encoding="utf-8-sig")
    paired.to_csv(paths["paired"], index=False, encoding="utf-8-sig")
    predictions.to_csv(paths["predictions"], index=False, compression="gzip")
    metadata = {
        "data": str(data), "data_sha256": digest, "split_file": str(split_path),
        "development_rows": len(dev), "reserved_holdout_rows_not_used": len(holdout),
        "methods": "Saved stratified fivefold plus three expanding chronological windows from script 11; all four models rerun with the same no-PCA pipeline and fixed parameters.",
        "features": {"numeric": helpers.NUMERIC, "categorical": helpers.CATEGORICAL, "excluded": helpers.EXCLUDED},
        "preprocessing": "Numeric median imputation with missingness indicators and standardization; categorical mode imputation and one-hot encoding; train-fold fitting only.",
        "models": {name: estimator.get_params() for name, estimator in models.items()},
        "threshold": 0.5,
        "selection_policy": "No hyperparameter or threshold search. Compare ROC-AUC and KS as threshold-independent metrics. Do not replace the previously frozen random-forest final decision using the already-seen holdout.",
        "interpretation_limit": "The earlier three model settings were selected during prior development, and temporal windows lie inside that same development set. This is a matched retrospective comparison, not independent confirmation. LightGBM parameters were fixed before inspecting this run's scores.",
        "versions": {"python": __import__("sys").version.split()[0], "pandas": pd.__version__, "numpy": np.__version__, "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__},
    }
    paths["metadata"].write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    draw_comparison(summary, folds, paths["figure"])

    lines = [
        "# LightGBM 同口径对照：目标域开发集", "",
        "四种模型全部重跑，使用同一份 8,000 条开发集、相同的 18 个数值和 10 个类别字段、相同折内预处理、固定分层五折与扩展时间窗。排除三个提前还款字段，不使用 PCA；原 2,000 条留出集及 `test_public.csv` 未参与。", "",
        "LightGBM 为 CPU GBDT，预设 200 轮、学习率 0.05、31 个叶节点、叶节点至少 20 个样本、L2 正则 1.0，未根据本轮成绩搜索参数。", "",
        "## 汇总（各验证窗口的算术均值）", "",
        "| 验证方案 | 模型 | 窗口数 | AUC 均值 ± 标准差 | KS 均值 ± 标准差 | AP 均值 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, r in summary.iterrows():
        lines.append(f"| {r.scheme} | {r.model} | {int(r.n_windows)} | {r.roc_auc_mean:.4f} ± {r.roc_auc_std:.4f} | {r.ks_mean:.4f} ± {r.ks_std:.4f} | {r.average_precision_mean:.4f} |")
    lines += ["", "## LightGBM 与随机森林的配对窗口差值", "", "| 验证方案 | 窗口 | LightGBM AUC | 随机森林 AUC | 差值 |", "|---|---|---:|---:|---:|"]
    for _, r in paired.iterrows():
        lines.append(f"| {r.scheme} | {r.window} | {r.auc_lightgbm:.4f} | {r.auc_random_forest:.4f} | {r.delta_auc_lightgbm_minus_rf:+.4f} |")
    cv_delta = float(paired.loc[paired.scheme == "stratified_5fold", "delta_auc_lightgbm_minus_rf"].mean())
    time_delta = float(paired.loc[paired.scheme == "expanding_time", "delta_auc_lightgbm_minus_rf"].mean())
    lines += ["", f"在这组预先固定的参数下，LightGBM 的 AUC 相对随机森林：分层五折平均差值 {cv_delta:+.4f}，三个时间窗平均差值 {time_delta:+.4f}。这只说明本次设定的表现，不能推断 LightGBM 算法普遍较弱。"]
    lines += ["", "## 解读限制", "", "- AUC、KS、AP 由预测概率计算；F1、Precision、Recall 则统一使用固定阈值 0.5，类别不平衡使这些阈值指标不宜直接当作最终业务阈值表现。", "- 时间窗训练样本量与分层五折不同，两类均值不应相减解释为验证方法带来的模型增益。", "- 现有最终随机森林和阈值已在原留出集评价过一次；不要用该留出集为 LightGBM 调参或在两者间重新选型。", "- 本实验是固定参数的课程对照；未对 LightGBM 做超参数搜索，也未采用原生类别处理，因此不声称它已达到最优。", ""]
    paths["report"].write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved:")
    for value in paths.values():
        print(value)
    print("\n", summary.to_string(index=False))


if __name__ == "__main__":
    main()
