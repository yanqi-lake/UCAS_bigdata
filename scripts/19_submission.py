#!/usr/bin/env python
"""生成提交文件：全量目标域重训 → 预测 test_public → 三项校验 → submission.csv。

模型默认随机森林（E1 五折 0.8832、时间切分 0.8688，均为四模型最佳）；
`--exclude-early` 可生成排除 early_return* 的保守版本。

用法：
    .venv/bin/python scripts/19_submission.py
    .venv/bin/python scripts/19_submission.py --model lgbm --out submission_lgbm.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src.io import make_submission, read_csv  # noqa: E402
from src.models import MODEL_NAMES  # noqa: E402
from src.prepare import build  # noqa: E402
from src.submission import build_meta, fit_full_predict  # noqa: E402
from src.validation import check_submission  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="生成 submission.csv")
    p.add_argument("--model", default="rf", choices=list(MODEL_NAMES))
    p.add_argument("--exclude-early", action="store_true")
    p.add_argument("--out", default="submission.csv")
    p.add_argument("--meta", default="results/submission_meta.json")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    target, source, test = build(config.RAW_DIR, config.PROCESSED_DIR, "csv")
    print(f"目标域训练 {target.shape}，测试 {test.shape}；模型={args.model} exclude_early={args.exclude_early}")

    proba, info = fit_full_predict(
        target, test, model_name=args.model, exclude_early=args.exclude_early
    )
    print(f"特征 {info['n_features']} 维；训练 {info['n_train']} 行（正例 {info['train_positive_rate']:.2%}）")
    print(f"预测分布 min={info['pred_min']:.4f} 中位={info['pred_median']:.4f} max={info['pred_max']:.4f}")

    out_path = ROOT / args.out
    sub = make_submission(test, proba, out_path)
    result = check_submission(sub, test)
    print(result)
    for failure in result.failures:
        print("  -", failure)
    if not result.ok:
        return 1

    example = read_csv(config.TABLES.submit_example)
    same_order = example["id"].tolist() == sub["id"].tolist()
    print(f"与官网样例 id 同序: {same_order}")

    meta = build_meta(info, config.TABLES_DIR / "E1_baseline.csv")
    meta["submission_file"] = out_path.name
    meta["id_order_matches_example"] = bool(same_order)
    meta_path = ROOT / args.meta
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n已写出 {out_path.name}（{len(sub)} 行）与 {args.meta}")
    print(sub.head(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())