#!/usr/bin/env python
"""P3 / E1：目标域四模型基线（LR / DT / RF / LightGBM）。

口径（docs/REMAINING.md 第 2 节）：
* 切分：`src.prepare.make_splits` 产出的 `data/splits/{folds.json,time_split.json}`，种子 2026；
* 特征：P2 的 `prepare_fold`（折内目标编码、派生特征、去重），不做降维；
* 标签：目标域 `isDefault`；源域不参与（E2 起才用）；
* 默认保留 `early_return*`；`--exclude-early` 输出敏感性对照。

用法：
    .venv/bin/python scripts/15_run_e1.py            # 四模型 × 5 折 + 时间切分
    .venv/bin/python scripts/15_run_e1.py --fast     # 只跑 2 折，冒烟用
    .venv/bin/python scripts/15_run_e1.py --exclude-early
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import config, plotting  # noqa: E402
from src.feature_map import LABEL, field_map  # noqa: E402
from src.metrics import roc_points, score_predictions  # noqa: E402
from src.models import DISPLAY_NAMES, MODEL_NAMES, build_model, feature_importance  # noqa: E402
from src.prepare import build, make_splits, prepare_fold  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E1: 目标域四模型基线")
    p.add_argument("--models", default=",".join(MODEL_NAMES), help="逗号分隔，默认 lr,dt,rf,lgbm")
    p.add_argument("--exclude-early", action="store_true", help="排除 early_return* 三项（敏感性）")
    p.add_argument("--fast", action="store_true", help="只跑前 2 折，冒烟用")
    p.add_argument("--run-name", default="e1")
    return p.parse_args()


def summarize(runs: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    fold_rows = runs[runs["fold"] != "time"]
    time_rows = runs[runs["fold"] == "time"]
    out = []
    for name in models:
        sub = fold_rows[fold_rows["model"] == name]
        time_sub = time_rows[time_rows["model"] == name]
        out.append(
            {
                "group": sub["group"].iloc[0],
                "model": name,
                "display": DISPLAY_NAMES[name],
                "n_folds": len(sub),
                "auc_mean": round(float(sub["auc"].mean()), 4),
                "auc_std": round(float(sub["auc"].std(ddof=1)), 4),
                "ks_mean": round(float(sub["ks"].mean()), 4),
                "recall_at_10pct_mean": round(float(sub["recall_at_k"].mean()), 4),
                "brier_mean": round(float(sub["brier"].mean()), 4),
                "auc_time_split": round(float(time_sub["auc"].iloc[0]), 4) if len(time_sub) else np.nan,
                "n_features_mean": int(round(float(sub["n_features"].mean()))),
                "fit_seconds_mean": round(float(sub["fit_seconds"].mean()), 2),
            }
        )
    return pd.DataFrame(out).sort_values("auc_mean", ascending=False).reset_index(drop=True)


def plot_roc(oof: dict, y: np.ndarray, path) -> None:
    fig, ax = plotting.new_fig(width=6.5, height=5.5)
    for name, preds in oof.items():
        mask = ~np.isnan(preds)
        fpr, tpr = roc_points(y[mask], preds[mask])
        from sklearn.metrics import roc_auc_score

        auc_oof = roc_auc_score(y[mask], preds[mask])
        ax.plot(fpr, tpr, linewidth=1.8, label=f"{DISPLAY_NAMES[name]} (OOF AUC={auc_oof:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="随机")
    ax.set_xlabel("假正率 FPR")
    ax.set_ylabel("真正率 TPR")
    ax.set_title("E1 五折 OOF ROC（目标域）")
    ax.legend(loc="lower right", fontsize=9)
    plotting.save(fig, path)


def main() -> int:
    args = parse_args()
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODEL_NAMES]
    if unknown:
        raise SystemExit(f"未知模型: {unknown}，可选 {MODEL_NAMES}")

    group = "E1_no_early" if args.exclude_early else "E1"
    print(f"[{group}] 模型={models} exclude_early={args.exclude_early}")

    t0 = time.perf_counter()
    target, source, test = build(config.RAW_DIR, config.PROCESSED_DIR, "csv")
    folds, time_split = make_splits(target, config.SPLITS_DIR)
    mapping = field_map()
    splits = folds[:2] if args.fast else folds
    if not args.fast:
        splits = splits + [time_split]
    print(f"对齐完成: target={target.shape} source={source.shape} test={test.shape} 用时 {time.perf_counter()-t0:.1f}s")

    rows: list[dict] = []
    oof = {name: np.full(len(target), np.nan) for name in models}
    importances: list[pd.Series] = []

    for split in splits:
        t1 = time.perf_counter()
        result = prepare_fold(
            target, source, test, split, mapping,
            scope="target", use_source=False, dedup=True, derived=True,
            reduction="none", exclude_early=args.exclude_early,
        )
        X_train, X_val = result["matrices"]["train"], result["matrices"]["val"]
        y_train = result["meta"]["train"][LABEL].to_numpy()
        y_val = result["meta"]["val"][LABEL].to_numpy()
        print(f"  fold={split['fold']} 特征={X_train.shape[1]} 训练={len(X_train)} 验证={len(X_val)} 准备={time.perf_counter()-t1:.1f}s", flush=True)

        for name in models:
            model = build_model(name)
            t2 = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - t2
            proba = model.predict_proba(X_val)[:, 1]
            metrics = score_predictions(y_val, proba)
            rows.append(
                {
                    "group": group,
                    "model": name,
                    "fold": split["fold"],
                    "n_train": int(len(X_train)),
                    "n_val": int(len(X_val)),
                    "n_features": int(X_train.shape[1]),
                    "fit_seconds": round(fit_seconds, 2),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                }
            )
            if split["fold"] != "time":
                oof[name][split["val_idx"]] = proba
            if name == "lgbm":
                importances.append(feature_importance(model, X_train.columns))
            print(f"    {name}: AUC={metrics['auc']:.4f} KS={metrics['ks']:.4f} REC@10%={metrics['recall_at_k']:.4f}", flush=True)

    runs = pd.DataFrame(rows)
    runs_path = config.RESULTS_DIR / f"{args.run_name}_runs.csv"
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(runs_path, index=False)

    summary = summarize(runs, models)
    suffix = "_no_early" if args.exclude_early else ""
    summary_path = config.TABLES_DIR / f"E1_baseline{suffix}.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))

    y_all = target[LABEL].to_numpy().astype(int)
    suffix = "_no_early" if args.exclude_early else ""
    np.savez_compressed(config.RESULTS_DIR / f"{args.run_name}_oof.npz", y=y_all, **oof)
    if any(np.isfinite(v).any() for v in oof.values()):
        plot_roc(oof, y_all, config.FIGS_DIR / f"roc_e1{suffix}.png")
    if importances:
        mean_imp = pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False).head(20)
        fig, ax = plotting.new_fig(width=7.5, height=6)
        ax.barh(mean_imp.index[::-1], mean_imp.values[::-1], color="#4C78A8")
        ax.set_xlabel("平均重要性（各折均值）")
        ax.set_title("LightGBM Top20 特征重要性（E1）")
        plotting.save(fig, config.FIGS_DIR / f"importance_lgbm{suffix}.png")

    print(f"\n已写出: {runs_path.relative_to(ROOT)}、{summary_path.relative_to(ROOT)}")
    print(f"总用时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())