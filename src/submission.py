"""终版提交链路：全量目标域重训 → 预测 test → 组装提交文件。

与 E1 的区别只在训练数据：E1 用 8,000 行训练、2,000 行验证；这里用全部 10,000 行训练，
不做模型选择（模型与超参由 E1/E4 的结果事先确定）。
"""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.feature_map import LABEL, field_map
from src.features import FeaturePipeline
from src.models import build_model


def fit_full_predict(
    target: pd.DataFrame,
    test: pd.DataFrame,
    *,
    model_name: str = "rf",
    seed: int = config.SEED,
    exclude_early: bool = False,
    mapping: dict | None = None,
):
    """在全部目标域样本上拟合特征流水线与模型，返回 (测试集违约概率, 元信息)。"""
    mapping = field_map() if mapping is None else mapping
    if LABEL not in target:
        raise ValueError("目标域训练集缺少标签列")
    pipe = FeaturePipeline(
        mapping,
        scope="target",
        derived=True,
        seed=seed,
        early_policy="rank",
        include_domain=False,
        exclude_early=exclude_early,
    )
    X = pipe.fit_transform(target)
    X_test = pipe.transform(test)
    y = target[LABEL].to_numpy().astype("int8")

    model = build_model(model_name, seed=seed)
    model.fit(X, y)
    proba = model.predict_proba(X_test)[:, 1]
    if not np.isfinite(proba).all():
        raise ValueError("预测概率存在非有限值")

    info = {
        "model": model_name,
        "exclude_early": bool(exclude_early),
        "n_features": int(X.shape[1]),
        "n_train": int(len(X)),
        "n_test": int(len(X_test)),
        "train_positive_rate": round(float(y.mean()), 6),
        "pred_min": round(float(proba.min()), 6),
        "pred_max": round(float(proba.max()), 6),
        "pred_mean": round(float(proba.mean()), 6),
        "pred_median": round(float(np.median(proba)), 6),
    }
    return proba, info


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def build_meta(info: dict, e1_table: Path | None = None) -> dict:
    meta = dict(info)
    meta["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    meta["git_commit"] = git_commit()
    if e1_table is not None and e1_table.exists():
        e1 = pd.read_csv(e1_table)
        row = e1.query("model == @info['model']")
        if len(row):
            meta["e1_reference"] = {
                "auc_mean": float(row["auc_mean"].iloc[0]),
                "auc_std": float(row["auc_std"].iloc[0]),
                "auc_time_split": float(row["auc_time_split"].iloc[0]),
            }
    return meta