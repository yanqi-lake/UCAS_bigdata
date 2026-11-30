"""E2 直接融合的最小用例：源域只进训练、验证只用目标域、域指示列可控。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.feature_map import LABEL
from src.transfer import common_fields, merge_all


def _mapping():
    def m(t="numeric", scope="common", transferable=True):
        return dict(type=t, encoding="none", scope=scope, transferable=transferable, missing="median")

    return {
        "loan_id": m("id", transferable=False),
        "user_id": m("id", transferable=False),
        "total_loan": m(),
        "interest": m(),
        "issue_date": m("datetime"),
        "earlies_credit_mon": m("datetime", transferable=False),
    }


def _frame(n, base_id, source=False):
    rng = np.random.default_rng(base_id)
    df = pd.DataFrame(
        {
            "loan_id": np.arange(n) + base_id,
            "user_id": np.arange(n) + base_id,
            "total_loan": rng.uniform(1000, 20000, n),
            "interest": rng.uniform(5, 20, n),
            "issue_date": pd.to_datetime(pd.date_range("2015-01-01", periods=n, freq="D")),
            "earlies_credit_mon": pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns]"),
            "is_source": np.int8(source),
        }
    )
    if not source:
        df[LABEL] = np.arange(n) % 2
    return df


def _data():
    target = _frame(60, 1000)
    source = _frame(80, 5000, source=True)
    test = _frame(20, 9000).drop(columns=[LABEL])
    return target, source, test


def _split():
    return {"fold": 0, "train_idx": list(range(40)), "val_idx": list(range(40, 60))}


def test_common_fields_excludes_ids_and_non_transferable():
    fields = common_fields(_mapping())
    assert "loan_id" not in fields and "user_id" not in fields
    assert "earlies_credit_mon" not in fields
    assert {"total_loan", "interest"} <= set(fields)


def test_merge_all_adds_source_rows_only_to_train():
    target, source, test = _data()
    result = merge_all(target, source, test, _split(), mapping=_mapping(), include_domain=True, dedup=False)
    assert result["n_source_train"] == len(source)
    assert result["n_target_train"] == 40
    assert len(result["matrices"]["train"]) == 40 + len(source)
    assert len(result["matrices"]["val"]) == 20
    assert len(result["meta"]["val"]) == 20
    # 验证集标签必须来自目标域对应行
    assert result["meta"]["val"][LABEL].tolist() == target.iloc[40:60][LABEL].tolist()
    assert "is_source" in result["matrices"]["train"].columns


def test_merge_all_without_domain_column():
    target, source, test = _data()
    result = merge_all(target, source, test, _split(), mapping=_mapping(), include_domain=False, dedup=False)
    assert "is_source" not in result["matrices"]["train"].columns
    assert result["n_source_train"] == len(source)


def test_merge_all_source_limit():
    target, source, test = _data()
    result = merge_all(target, source, test, _split(), mapping=_mapping(), source_limit=25, dedup=False)
    assert result["n_source_train"] == 25
    assert len(result["matrices"]["train"]) == 40 + 25


def test_invalid_source_limit():
    target, source, test = _data()
    with pytest.raises(ValueError):
        merge_all(target, source, test, _split(), mapping=_mapping(), source_limit=0)