"""P3 模型工厂：LR / 决策树 / 随机森林 / LightGBM，统一 sklearn 接口。

口径（见 docs/REMAINING.md 第 2 节）：
* LightGBM 为主，LR 为基线，DT/RF 补齐四模型；
* 不在这里做任何特征选择、重采样或样本加权——这些属于 P4 的对照实验；
* 所有模型都吃 ``FeaturePipeline`` 产出的有限值 float32 矩阵。
"""
from __future__ import annotations

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src import config

ALIASES = {"lgb": "lgbm", "lightgbm": "lgbm", "logistic": "lr"}
MODEL_NAMES = ("lr", "dt", "rf", "lgbm")

DISPLAY_NAMES = {"lr": "LogisticRegression", "dt": "DecisionTree", "rf": "RandomForest", "lgbm": "LightGBM"}


def build_model(name: str, seed: int = config.SEED, **overrides):
    """按名字构造未训练的模型；overrides 覆盖默认超参数。"""
    key = ALIASES.get(name.lower(), name.lower())
    if key == "lr":
        params = dict(C=1.0, max_iter=2000, solver="lbfgs")
        params.update(overrides)
        return Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=seed, **params))])
    if key == "dt":
        params = dict(max_depth=6, min_samples_leaf=50, random_state=seed)
        params.update(overrides)
        return DecisionTreeClassifier(**params)
    if key == "rf":
        params = dict(n_estimators=500, max_depth=12, min_samples_leaf=20, n_jobs=-1, random_state=seed)
        params.update(overrides)
        return RandomForestClassifier(**params)
    if key == "lgbm":
        params = dict(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
        params.update(overrides)
        return LGBMClassifier(**params)
    raise ValueError(f"未知模型: {name}（可选 {MODEL_NAMES}）")


def fit_with_weights(model, X, y, sample_weight=None):
    """统一处理样本权重：Pipeline 需要 ``clf__sample_weight``，其余模型直接 ``sample_weight``。"""
    if sample_weight is None:
        model.fit(X, y)
    elif isinstance(model, Pipeline):
        model.fit(X, y, clf__sample_weight=sample_weight)
    else:
        model.fit(X, y, sample_weight=sample_weight)
    return model


def feature_importance(model, columns) -> pd.Series:
    """取特征重要性：树模型用 feature_importances_，LR 用 |coef|；统一按降序返回。"""
    estimator = model[-1] if isinstance(model, Pipeline) else model
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = abs(estimator.coef_).ravel()
    else:
        return pd.Series(dtype="float64")
    return pd.Series(values, index=list(columns), dtype="float64").sort_values(ascending=False)