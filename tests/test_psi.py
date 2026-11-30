"""PSI 快速实现与原实现的等价性测试（P2 报告里"searchsorted + bincount"修复的验收）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.prepare import _psi_numeric
from src.features import num


def reference_psi(target, source, bins: int = 10) -> float:
    """旧实现：pd.cut(include_lowest=True) + 字符串对齐 + value_counts。"""
    a, b = num(target), num(source)
    edges = np.unique(a.dropna().quantile(np.linspace(0, 1, bins + 1)).to_numpy())
    edges = np.r_[-np.inf, edges[1:-1], np.inf] if len(edges) > 1 else np.array([-np.inf, np.inf])
    ca = pd.cut(a, edges, include_lowest=True).astype("string").fillna("__MISSING__").value_counts()
    cb = pd.cut(b, edges, include_lowest=True).astype("string").fillna("__MISSING__").value_counts()
    keys = ca.index.union(cb.index)
    p = ca.reindex(keys, fill_value=0).to_numpy(dtype=float)
    q = cb.reindex(keys, fill_value=0).to_numpy(dtype=float)
    p = np.maximum(p / p.sum(), 1e-6)
    q = np.maximum(q / q.sum(), 1e-6)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def _rand(seed=0, n=400, loc=0.0, scale=1.0, missing=0.0):
    rng = np.random.default_rng(seed)
    s = pd.Series(rng.normal(loc=loc, scale=scale, size=n))
    if missing:
        s.iloc[: int(n * missing)] = np.nan
    return s


@pytest.mark.parametrize(
    "target,source",
    [
        (_rand(1, 500), _rand(2, 300, loc=0.5)),
        (_rand(3, 500, missing=0.2), _rand(4, 300, loc=0.3, missing=0.1)),
        (pd.Series([0.0] * 100), pd.Series([0.0] * 50 + [1.0] * 50)),  # 期望分布为常量
        (pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([4.0, 3.0, 2.0, 1.0])),  # 完全相同分布
        (pd.Series([0.0] * 90 + [0.5] * 5 + [1.0] * 5), pd.Series([0.0] * 20 + [1.0] * 80)),  # 大量并列值
        (pd.Series([np.nan] * 20 + [1.0] * 20), pd.Series([2.0] * 20)),  # 单侧全缺失
    ],
)
def test_fast_psi_matches_reference(target, source):
    assert np.isclose(_psi_numeric(target, source), reference_psi(target, source), rtol=1e-12, atol=1e-12)


def test_fast_psi_symmetric_zero():
    a = _rand(5, 300)
    assert _psi_numeric(a, a) == pytest.approx(0.0, abs=1e-12)