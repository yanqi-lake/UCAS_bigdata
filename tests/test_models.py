"""P3 模型工厂与指标的冒烟测试（合成数据，秒级）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import score_predictions
from src.models import MODEL_NAMES, build_model, feature_importance


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n),
            "d": rng.normal(size=n),
        }
    )
    logit = 1.2 * X["a"] - 0.8 * X["b"] + 0.5 * X["c"]
    y = (logit + rng.normal(scale=0.5, size=n) > 0).astype(int)
    return X, y


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_each_model_trains_and_scores(toy, name):
    X, y = toy
    model = build_model(name, n_estimators=50) if name == "lgbm" else build_model(name)
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert score_predictions(y, proba)["auc"] > 0.7


def test_feature_importance_sorted(toy):
    X, y = toy
    model = build_model("lgbm", n_estimators=50).fit(X, y)
    imp = feature_importance(model, X.columns)
    assert list(imp.index)[0] == "a"  # a 是最强信号
    assert imp.is_monotonic_decreasing


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        build_model("xgb")


def test_metrics_perfect_separation():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.05, 0.1, 0.9, 0.95])
    m = score_predictions(y, p)
    assert m["auc"] == 1.0 and m["ks"] == 1.0
    # top-10% 只取 1 条（共 4 条），恰好命中一个正样本 -> recall=0.5
    assert m["recall_at_k"] == 0.5