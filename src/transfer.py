"""P4 跨域迁移：E2 直接融合（本期），E3 加权 / 预训练微调（后续）。

设计：
* E2 不重复造流水线，直接复用 P2 的 ``prepare_fold``：``scope='common'`` 只保留两域
  共有且标记可迁移的字段，``use_source=True`` 把源域样本并入训练集；
* 验证集/测试集始终是目标域行，源域样本只进训练，不存在跨域标签泄漏；
* 源域抽样由 ``source_limit`` 控制（None = 全量 750k），先小后大做耗时预实验。
"""
from __future__ import annotations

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