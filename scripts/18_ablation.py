#!/usr/bin/env python
"""P4 / E4：消融验证（派生特征 / 去重 / 降维）。

口径：目标域 10k、统一 5 折 + 时间切分、LightGBM 为主（可加 LR）；
每次只改一个开关，其余与 base 完全一致。加权因子不在这里重跑——E3 的 clip=5
与 E2 同源同切分，直接并入汇总表，避免重复训练。

用法：
    .venv/bin/python scripts/18_ablation.py
    .venv/bin/python scripts/18_ablation.py --models lgbm,lr --fast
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
from src.metrics import score_predictions  # noqa: E402
from src.models import DISPLAY_NAMES, MODEL_NAMES, build_model  # noqa: E402
from src.prepare import build, make_splits, prepare_fold  # noqa: E402

# 单因子消融：base 为 E1 的默认配置
ABLATIONS = [
    {"name": "base", "derived": True, "dedup": True, "reduction": "none", "note": "派生+去重，不降维"},
    {"name": "no_derived", "derived": False, "dedup": True, "reduction": "none", "note": "去掉派生特征"},
    {"name": "no_dedup", "derived": True, "dedup": False, "reduction": "none", "note": "去掉近重复去重"},
    {"name": "pca", "derived": True, "dedup": True, "reduction": "pca", "note": "加 90% 方差 PCA 降维"},
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E4: 消融验证")
    p.add_argument("--models", default="lgbm")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--run-name", default="e4")
    return p.parse_args()


def summarize(runs: pd.DataFrame, ablations: list[dict], models: list[str]) -> pd.DataFrame:
    out = []
    for cfg in ablations:
        for name in models:
            sub = runs[(runs["config"] == cfg["name"]) & (runs["model"] == name) & (runs["fold"] != "time")]
            tsub = runs[(runs["config"] == cfg["name"]) & (runs["model"] == name) & (runs["fold"] == "time")]
            if sub.empty:
                continue
            base = runs[(runs["config"] == "base") & (runs["model"] == name) & (runs["fold"] != "time")]
            out.append({
                "config": cfg["name"],
                "note": cfg["note"],
                "model": name,
                "n_folds": len(sub),
                "auc_mean": round(float(sub["auc"].mean()), 4),
                "auc_std": round(float(sub["auc"].std(ddof=1)), 4),
                "auc_delta_vs_base": round(float(sub["auc"].mean() - base["auc"].mean()), 4),
                "ks_mean": round(float(sub["ks"].mean()), 4),
                "auc_time_split": round(float(tsub["auc"].iloc[0]), 4) if len(tsub) else np.nan,
                "n_features_mean": int(round(float(sub["n_features"].mean()))),
                "prep_seconds_mean": round(float(sub["prep_seconds"].mean()), 1),
            })
    return pd.DataFrame(out)


def append_weighting_rows(summary: pd.DataFrame) -> pd.DataFrame:
    """把 E2（直接融合）与 E3（clip=5 加权）的 LGBM 结果并入汇总，作为「加权」因子。"""
    e2 = config.TABLES_DIR / "E2_transfer.csv"
    e3 = config.TABLES_DIR / "E3_weighted.csv"
    extra = []
    if e2.exists():
        row = pd.read_csv(e2).query("model == 'lgbm'").iloc[0]
        extra.append({"config": "source_merge", "note": "E2 目标域+源域200k（无加权）", "model": "lgbm",
                      "n_folds": int(row["n_folds"]), "auc_mean": row["auc_mean"], "auc_std": row["auc_std"],
                      "auc_delta_vs_base": np.nan, "ks_mean": row["ks_mean"],
                      "auc_time_split": row.get("auc_time_split"), "n_features_mean": (int(row["n_features_mean"]) if "n_features_mean" in row.index else np.nan),
                      "prep_seconds_mean": np.nan})
    if e3.exists():
        row = pd.read_csv(e3).query("model == 'lgbm' and clip == 5.0").iloc[0]
        extra.append({"config": "source_weighted", "note": "E3 同上 + 相似度加权 clip=5", "model": "lgbm",
                      "n_folds": int(row["n_folds"]), "auc_mean": row["auc_mean"], "auc_std": row["auc_std"],
                      "auc_delta_vs_base": np.nan, "ks_mean": row["ks_mean"],
                      "auc_time_split": row.get("auc_time_split"), "n_features_mean": (int(row["n_features_mean"]) if "n_features_mean" in row.index else np.nan),
                      "prep_seconds_mean": np.nan})
    return pd.concat([summary, pd.DataFrame(extra)], ignore_index=True) if extra else summary


def plot(summary: pd.DataFrame, path) -> None:
    data = summary[summary["model"] == "lgbm"].copy()
    if data.empty:
        return
    base_auc = float(data.loc[data["config"] == "base", "auc_mean"].iloc[0])
    fig, ax = plotting.new_fig(width=8, height=3.8)
    bars = ax.bar(data["config"], data["auc_mean"], yerr=data["auc_std"], capsize=4, color="#4C78A8")
    ax.bar_label(bars, labels=[f"{v:.4f}" for v in data["auc_mean"]], padding=3, fontsize=9)
    ax.axhline(base_auc, color="#E45756", linestyle="--", linewidth=1, label=f"base {base_auc:.4f}")
    ax.set_ylim(max(0.5, base_auc - 0.05), base_auc + 0.02)
    ax.set_ylabel("五折 AUC")
    ax.set_title("E4 消融：派生 / 去重 / 降维 / 加权")
    ax.legend(loc="lower right")
    plotting.save(fig, path)


def main() -> int:
    args = parse_args()
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    if any(m not in MODEL_NAMES for m in models):
        raise SystemExit(f"未知模型，可选 {MODEL_NAMES}")

    t0 = time.perf_counter()
    target, source, test = build(config.RAW_DIR, config.PROCESSED_DIR, "csv")
    folds, time_split = make_splits(target, config.SPLITS_DIR)
    mapping = field_map()
    splits = folds[:2] if args.fast else folds + [time_split]
    print(f"对齐完成 {time.perf_counter()-t0:.1f}s；消融配置 {[c['name'] for c in ABLATIONS]}")

    rows: list[dict] = []
    for cfg in ABLATIONS:
        for split in splits:
            t1 = time.perf_counter()
            result = prepare_fold(
                target, source, test, split, mapping,
                scope="target", use_source=False,
                dedup=cfg["dedup"], derived=cfg["derived"], reduction=cfg["reduction"],
            )
            prep_seconds = time.perf_counter() - t1
            if cfg["reduction"] == "none":
                X_train, X_val = result["matrices"]["train"], result["matrices"]["val"]
            else:
                X_train, X_val = result["reduced"]["train"], result["reduced"]["val"]
            y_train = result["meta"]["train"][LABEL].to_numpy()
            y_val = result["meta"]["val"][LABEL].to_numpy()

            for name in models:
                model = build_model(name)
                t2 = time.perf_counter()
                model.fit(X_train, y_train)
                fit_seconds = time.perf_counter() - t2
                metrics = score_predictions(y_val, model.predict_proba(X_val)[:, 1])
                rows.append({
                    "config": cfg["name"],
                    "model": name,
                    "fold": split["fold"],
                    "n_features": int(X_train.shape[1]),
                    "prep_seconds": round(prep_seconds, 2),
                    "fit_seconds": round(fit_seconds, 2),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                })
            print(f"  {cfg['name']} fold={split['fold']} 特征={X_train.shape[1]} 准备={prep_seconds:.1f}s", flush=True)

    runs = pd.DataFrame(rows)
    runs_path = config.RESULTS_DIR / f"{args.run_name}_runs.csv"
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(runs_path, index=False)

    summary = append_weighting_rows(summarize(runs, ABLATIONS, models))
    summary_path = config.TABLES_DIR / "E4_ablation.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    plot(summary, config.FIGS_DIR / "ablation_e4.png")
    print(f"\n已写出 {runs_path.relative_to(ROOT)}、{summary_path.relative_to(ROOT)}、reports/figs/ablation_e4.png；总用时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())