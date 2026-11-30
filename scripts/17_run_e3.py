#!/usr/bin/env python
"""P4 / E3：按「与目标域的相似度」给源域样本加权。

思路：在训练折上拟合目标域/源域判别器，用 ``p_target/(1-p_target)`` 作为源域样本权重，
裁剪到 ``--clips`` 指定的上限后归一化（源域均值 1），目标域权重恒为 1。
与 E2 的唯一差别就是这组权重，验证集始终是目标域折。

用法：
    .venv/bin/python scripts/17_run_e3.py                        # 200k 源域，clip 1/3/5
    .venv/bin/python scripts/17_run_e3.py --source-limit 0       # 全量 750k
    .venv/bin/python scripts/17_run_e3.py --clips 1,3            # 自定义裁剪档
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
from src.models import DISPLAY_NAMES, MODEL_NAMES, build_model, fit_with_weights  # noqa: E402
from src.prepare import build, make_splits  # noqa: E402
from src.transfer import (  # noqa: E402
    common_fields,
    domain_auc,
    effective_sample_size,
    fit_domain_classifier,
    merge_all,
    similarity_features,
    similarity_weights,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="E3: 源域相似度加权")
    p.add_argument("--models", default="lgbm,lr")
    p.add_argument("--source-limit", type=int, default=200000, help="0 表示全量")
    p.add_argument("--clips", default="1,3,5", help="权重上限档位，逗号分隔")
    p.add_argument("--exclude-early", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--run-name", default="e3")
    return p.parse_args()


def e2_table_for(limit: int | None) -> Path:
    return config.TABLES_DIR / ("E2_transfer.csv" if limit == 200000 else "E2_transfer_full.csv")


def summarize(runs: pd.DataFrame, models: list[str], clips: list[float], e2_table: Path) -> pd.DataFrame:
    e2 = pd.read_csv(e2_table).set_index("model") if e2_table.exists() else None
    out = []
    for name in models:
        for clip in clips:
            sub = runs[(runs["model"] == name) & (runs["clip"] == clip) & (runs["fold"] != "time")]
            tsub = runs[(runs["model"] == name) & (runs["clip"] == clip) & (runs["fold"] == "time")]
            row = {
                "group": sub["group"].iloc[0],
                "model": name,
                "display": DISPLAY_NAMES[name],
                "clip": clip,
                "n_folds": len(sub),
                "auc_mean": round(float(sub["auc"].mean()), 4),
                "auc_std": round(float(sub["auc"].std(ddof=1)), 4),
                "ks_mean": round(float(sub["ks"].mean()), 4),
                "recall_at_10pct_mean": round(float(sub["recall_at_k"].mean()), 4),
                "auc_time_split": round(float(tsub["auc"].iloc[0]), 4) if len(tsub) else np.nan,
                "n_source_mean": int(round(float(sub["n_source"].mean()))),
                "ess_source_mean": int(round(float(sub["ess_source"].mean()))),
                "domain_auc_mean": round(float(sub["domain_auc"].mean()), 4),
                "fit_seconds_mean": round(float(sub["fit_seconds"].mean()), 2),
            }
            if e2 is not None and name in e2.index and "auc_mean" in e2.columns:
                row["auc_delta_vs_e2"] = round(row["auc_mean"] - float(e2.loc[name, "auc_mean"]), 4)
            out.append(row)
    return pd.DataFrame(out).sort_values(["model", "clip"]).reset_index(drop=True)


def main() -> int:
    args = parse_args()
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    if any(m not in MODEL_NAMES for m in models):
        raise SystemExit(f"未知模型，可选 {MODEL_NAMES}")
    clips = [float(c) for c in args.clips.split(",") if c.strip()]
    limit = None if args.source_limit == 0 else args.source_limit
    group = "E3_no_early" if args.exclude_early else "E3"
    print(f"[{group}] 模型={models} 源域={'full' if limit is None else limit} clips={clips}")

    t0 = time.perf_counter()
    target, source, test = build(config.RAW_DIR, config.PROCESSED_DIR, "csv")
    folds, time_split = make_splits(target, config.SPLITS_DIR)
    mapping = field_map()
    splits = folds[:2] if args.fast else folds + [time_split]
    print(f"对齐完成 {time.perf_counter()-t0:.1f}s；可迁移字段 {len(common_fields(mapping))} 个")

    rows: list[dict] = []
    for split in splits:
        t1 = time.perf_counter()
        result = merge_all(
            target, source, test, split, mapping=mapping,
            source_limit=limit, include_domain=True, exclude_early=args.exclude_early,
        )
        X_train, X_val = result["matrices"]["train"], result["matrices"]["val"]
        y_train = result["meta"]["train"][LABEL].to_numpy()
        y_val = result["meta"]["val"][LABEL].to_numpy()
        is_source = result["meta"]["train"]["is_source"].to_numpy()

        t2 = time.perf_counter()
        # 相似度只在原始数值/序数列上估计：全编码空间的域判别 AUC≈1.0，权重会完全饱和
        sim_cols = similarity_features(X_train)
        domain_X = X_train[sim_cols]
        clf = fit_domain_classifier(domain_X, is_source)
        p_target = clf.predict_proba(domain_X)[:, 1]
        d_auc = domain_auc(is_source, p_target)
        domain_seconds = time.perf_counter() - t2
        prep_seconds = time.perf_counter() - t1
        src = is_source == 1
        print(
            f"  fold={split['fold']} 训练={len(X_train)} 源域={int(src.sum())} 特征={X_train.shape[1]}"
            f" 准备={prep_seconds:.1f}s 判别器={domain_seconds:.1f}s"
            f" 域AUC={d_auc:.3f} p_target(源域)中位数={np.median(p_target[src]):.4f}", flush=True,
        )

        for clip in clips:
            w = similarity_weights(p_target, is_source, clip=clip)
            ess = effective_sample_size(w[src])
            for name in models:
                model = build_model(name)
                t3 = time.perf_counter()
                fit_with_weights(model, X_train, y_train, w)
                fit_seconds = time.perf_counter() - t3
                proba = model.predict_proba(X_val)[:, 1]
                metrics = score_predictions(y_val, proba)
                rows.append({
                    "group": group,
                    "model": name,
                    "clip": clip,
                    "fold": split["fold"],
                    "n_train": int(len(X_train)),
                    "n_source": int(src.sum()),
                    "n_features": int(X_train.shape[1]),
                    "ess_source": round(ess, 1),
                    "domain_auc": round(d_auc, 4),
                    "w_src_mean": round(float(w[src].mean()), 4),
                    "w_src_max": round(float(w[src].max()), 4),
                    "prep_seconds": round(prep_seconds, 1),
                    "domain_seconds": round(domain_seconds, 1),
                    "fit_seconds": round(fit_seconds, 2),
                    **{k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()},
                })
                print(f"    clip={clip} {name}: AUC={metrics['auc']:.4f} ESS={ess/len(w[src]):.2%} of source", flush=True)

    runs = pd.DataFrame(rows)
    runs_path = config.RESULTS_DIR / f"{args.run_name}_runs.csv"
    runs_path.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(runs_path, index=False)

    summary = summarize(runs, models, clips, e2_table_for(limit))
    suffix = "_no_early" if args.exclude_early else ""
    tag = "" if args.run_name == "e3" else f"_{args.run_name}"
    summary_path = config.TABLES_DIR / f"E3_weighted{tag}{suffix}.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"\n已写出 {runs_path.relative_to(ROOT)}、{summary_path.relative_to(ROOT)}；总用时 {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())