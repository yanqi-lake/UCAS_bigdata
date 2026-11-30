"""P4 跨域迁移：E2 直接融合（本期），E3 加权 / 预训练微调（后续）。

设计：
* E2 不重复造流水线，直接复用 P2 的 ``prepare_fold``：``scope='common'`` 只保留两域
  共有且标记可迁移的字段，``use_source=True`` 把源域样本并入训练集；
* 验证集/测试集始终是目标域行，源域样本只进训练，不存在跨域标签泄漏；
* 源域抽样由 ``source_limit`` 控制（None = 全量 750k），先小后大做耗时预实验。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.feature_map import field_map


def common_fields(mapping: dict | None = None) -> list[str]:
    """两域共有、标记可迁移、且不是 id 的字段。"""
    mapping = field_map() if mapping is None else mapping
    return [
        name
        for name, meta in mapping.items()
        if meta.get("scope") == "common" and meta.get("transferable") and meta.get("type") != "id"
    ]


def merge_all(
    target: pd.DataFrame,
    source: pd.DataFrame,
    test: pd.DataFrame,
    split: dict,
    *,
    mapping: dict | None = None,
    source_limit: int | None = None,
    include_domain: bool = True,
    dedup: bool = True,
    derived: bool = True,
    exclude_early: bool = False,
    seed: int = 2026,
) -> dict:
    """E2：目标域训练行 + 源域样本直接合并训练（不做加权）。

    返回 ``prepare_fold`` 的结果字典，额外附带 ``n_target_train`` / ``n_source_train``。
    """
    from src.prepare import prepare_fold

    if source_limit is not None and source_limit < 1:
        raise ValueError("source_limit 必须为正整数或 None（全量）")

    result = prepare_fold(
        target, source, test, split, mapping,
        scope="common",
        use_source=True,
        dedup=dedup,
        derived=derived,
        reduction="none",
        include_domain=include_domain,
        exclude_early=exclude_early,
        source_limit=source_limit,
        seed=seed,
    )
    meta_train = result["meta"]["train"]
    n_source = int(meta_train["is_source"].sum()) if "is_source" in meta_train else 0
    result["n_source_train"] = n_source
    result["n_target_train"] = int(len(meta_train) - n_source)
    return result
def fit_domain_classifier(
    X: pd.DataFrame,
    is_source,
    *,
    seed: int = 2026,
    n_estimators: int = 200,
    learning_rate: float = 0.1,
    num_leaves: int = 15,
):
    """在**训练折**上拟合「目标域 vs 源域」判别器；只用于给源域样本算相似度，不参与验证。"""
    from lightgbm import LGBMClassifier

    labels = 1 - pd.Series(is_source).astype("int8").to_numpy()  # 1 = 目标域
    if len(np.unique(labels)) != 2:
        raise ValueError("训练折必须同时包含目标域与源域样本")
    clf = LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=-1,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(X, labels)
    return clf


def similarity_features(X: pd.DataFrame) -> list[str]:
    """相似度判别只用「原始数值/序数」列，不含目标编码、频次、秩、独热与缺失指示。

    实测：全部 68 列做域判别 AUC≈1.000（编码本身带域指纹，权重会完全饱和），
    只用原始数值列时 AUC≈0.90，权重才有区分度。
    """
    return [c for c in X.columns if "__" not in c and c != "is_source"]


def domain_auc(is_source, p_target) -> float:
    from sklearn.metrics import roc_auc_score

    labels = 1 - pd.Series(is_source).astype("int8").to_numpy()
    return float(roc_auc_score(labels, np.asarray(p_target, dtype=float)))


def similarity_weights(p_target, is_source, clip: float = 5.0) -> np.ndarray:
    """E3：按「像目标域」的程度给源域样本加权。

    w_src = min(p/(1-p), clip)，再缩放到源域均值 1（保持源域总权重与 E2 相同，只改变分布）；
    目标域样本权重恒为 1。
    """
    if clip <= 0:
        raise ValueError("clip 必须为正数")
    p = np.clip(np.asarray(p_target, dtype=float), 1e-6, 1 - 1e-6)
    src = np.asarray(is_source).astype(bool)
    w = np.ones(len(p), dtype=float)
    ratio = np.minimum(p[src] / (1 - p[src]), clip)
    if len(ratio) and ratio.mean() > 0:
        w[src] = ratio / ratio.mean()
    return w


def effective_sample_size(weights) -> float:
    """权重有效样本量 (Σw)² / Σw²。"""
    w = np.asarray(weights, dtype=float)
    denom = float(np.sum(w * w))
    return float(w.sum() ** 2 / denom) if denom > 0 else 0.0