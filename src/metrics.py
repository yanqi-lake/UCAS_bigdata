"""P3 评价指标：AUC / KS / Recall@k / Brier / AP。

与 P2 的 ``src.experiment.evaluate_fold`` 的区别：本模块只做"给标签和分数算指标"，
不负责训练，便于在同一份预测上算多个口径、也便于单测。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def score_predictions(y_true, y_score, recall_fraction: float = 0.10) -> dict:
    """返回 auc / ks / recall_at_k / brier / ap。"""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_score, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true 与 y_score 长度不一致")
    if not 0 < recall_fraction <= 1:
        raise ValueError("recall_fraction 必须在 (0,1]")
    if len(np.unique(y)) != 2:
        raise ValueError("需要两类标签才能算指标")
    if not np.isfinite(p).all():
        raise ValueError("预测分数存在非有限值")

    fpr, tpr, _ = roc_curve(y, p)
    k = max(1, int(np.ceil(len(y) * recall_fraction)))
    top = np.argsort(-p, kind="stable")[:k]
    positives = max(int(y.sum()), 1)
    return {
        "auc": float(roc_auc_score(y, p)),
        "ks": float(np.max(tpr - fpr)),
        "recall_at_k": float(y[top].sum() / positives),
        "brier": float(brier_score_loss(y, p)),
        "ap": float(average_precision_score(y, p)),
        "recall_fraction": float(recall_fraction),
    }


def roc_points(y_true, y_score):
    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_score, dtype=float))
    return fpr, tpr