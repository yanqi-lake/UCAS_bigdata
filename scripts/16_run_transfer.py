#!/usr/bin/env python
"""P4 / E2：目标域 + 源域直接融合。

与 E1 的区别只在训练数据：E1 仅目标域 10k；E2 用两域共有的可迁移字段，
把源域样本（默认 200k 抽样）并入训练集，验证集始终是目标域折。

用法：
    .venv/bin/python scripts/16_run_transfer.py                       # 200k 源域抽样，5 折 + 时间切分
    .venv/bin/python scripts/16_run_transfer.py --source-limit 0      # 750k 全量
    .venv/bin/python scripts/16_run_transfer.py --fast                # 2 折冒烟
    .venv/bin/python scripts/16_run_transfer.py --exclude-early       # 排除 early_return*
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

from src import config  # noqa: E402
from src.feature_map import LABEL, field_map  # noqa: E402
from src.metrics import score_predictions  # noqa: E402
from src.models import DISPLAY_NAMES, MODEL_NAMES, build_model  # noqa: E402
from src.prepare import build, make_splits  # noqa: E402
from src.transfer import common_fields, merge_all  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E2: 目标域 + 源域直接融合")
    p.add_argument("--models", default="lgbm,lr", help="逗号分隔，默认 lgbm,lr")
    p.add_argument("--source-limit", type=int, default=200000, help="源域抽样行数，0 表示全量")
    p.add_argument("--exclude-early", action="store_true")
    p.add_argument("--no-domain", action="store_true", help="不加入 is_source 域指示列")
    p.add_argument("--fast", action="store_true", help="只跑前 2 折")
    p.add_argument("--run-name", default="e2")
    return p.parse_args()


def summarize(runs: pd.DataFrame, models: list[str], e1_table: Path) -> pd.DataFrame:
    fold_rows = runs[runs["fold"] != "time"]
    time_rows = runs[runs["fold"] == "time"]
    e1 = pd.read_csv(e1_table).set_index("model") if e1_table.exists() else None
    out = []
    for name in models:
        sub = fold_rows[fold_rows["model"] == name]
        tsub = time_rows[time_rows["model"] == name]
        row = {
            "group": sub["group"].iloc[0],
            "model": name,
            "display": DISPLAY_NAMES[name],
            "n_folds": len(sub),
            "auc_mean": round(float(sub["auc"].mean()), 4),
            "auc_std": round(float(sub["auc"].std(ddof=1)), 4),
            "ks_mean": round(float(sub["ks"].mean()), 4),
            "recall_at_10pct_mean": round(float(sub["recall_at_k"].mean()), 4),
            "brier_mean": round(float(sub["brier"].mean()), 4),
            "auc_time_split": round(float(tsub["auc"].iloc[0]), 4) if len(tsub) else np.nan,
            "n_features_mean": int(round(float(sub["n_features"].mean()))),
            "n_source_mean": int(round(float(sub["n_source"].mean()))),
            "prep_seconds_mean": round(float(sub["prep_seconds"].mean()), 1),
            "fit_seconds_mean": round(float(sub["fit_seconds"].mean()), 2),
        }
        if e1 is not None and name in e1.index:
            row["auc_delta_vs_e1"] = round(row["auc_mean"] - float(e1.loc[name, "auc_mean"]), 4)
        out.append(row)
    return pd.DataFrame(out).sort_values("auc_mean", ascending=False).reset_index(drop=True)


def main() -> int:
    args = parse_args()
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODEL_NAMES]
    if unknown:
        raise SystemExit(f"未知模型: {unknown}，可选 {MODEL_NAMES}")

    group = "E2_no_early" if args.exclude_early else "E2"
    limit = None if args.source_limit == 0 else args.source_limit
    print(f"[{group}] 模型={models} source_limit={limit or 'full'} include_domain={not args.no_domain}")

    t0 = time.perf_counter()
    target, source, test = build(config.RAW_DIR, config.PROCESSED_DIR, "csv")
    folds, time_split = make_splits(target, config.SPLITS_DIR)
    mapping = field_map()
    fields = common_fields(mapping)
    splits = folds[:2] if args.fast else folds + [time_split]
    print(f"对齐完成 {time.perf_counter()-t0:.1f}s；可迁移共有字段 {len(fields)} 个；源域 {len(source)} 行")

    rows: list[dict] = []
    for split in splits:
        t1 = time.perf_counter()
        result = merge_all(
            target, source, test, split, mapping=mapping,
            source_limit=limit, include_domain=not args.no_domain,
            exclude_early=args.exclude_early,
        )
        prep_seconds = time.perf_counter() - t1
        X_train, X_val = result["matrices"]["train"], result["matrices"]["val"]
        y_train = result["meta"]["train"][LABEL].to_numpy()
        y_val = result["meta"]["val"][LABEL].to_numpy()
        print(
            f"  fold={split['fold']} 特征={X_train.shape[1]} 训练={len(X_train)}"
            f"(目标{result['n_target_train']}+源{result['n_source_train']}) 验证={len(X_val)}"
            f" 准备={prep_seconds:.1f}s", flush=True,
        )
        for name in models:
            model = build_model(name)
            t2 = time.perf_counter()
            model.fit(X_train, y_train)
            fit_seconds = time.perf_counter() - t2
            proba = model.predict_proba(X_val)[:, 1]
            metrics = score_predictions(y_val, proba)
            rows.append({
                "group": group,
                "model": name,
                "fold": split["fold"],
                "n_train": int(len(X_train)),
                "n_target_train": result["n_target_train"],
                "n_source": result["n_source_train"],
                "n_val": int(len(X_val)),
                "n_features": int(X_train.shape[1]),
                "prep_seconds": round(prep_seconds, 1),
                "fit_seconds": round(fit_seconds, 2),
                **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
            })
            print(f"    {name}: AUC={metrics['auc']:.4f} KS={metrics['ks']:.4f}", flush=True)

    runs = pd.DataFrame(rows)
    runs_path = config.RESULTS_DIR / f"{args.run_name}_runs.csv"
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(runs_path, index=False)

    e1_table = config.TABLES_DIR / ("E1_baseline_no_early.csv" if args.exclude_early else "E1_baseline.csv")
    summary = summarize(runs, models, e1_table)
    suffix = "_no_early" if args.exclude_early else ""
    tag = "" if args.run_name == "e2" else f"_{args.run_name}"
    summary_path = config.TABLES_DIR / f"E2_transfer{tag}{suffix}.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"\n已写出 {runs_path.relative_to(ROOT)}、{summary_path.relative_to(ROOT)}；总用时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())