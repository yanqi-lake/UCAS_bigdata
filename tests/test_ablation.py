"""E4 消融配置与汇总函数的轻量测试。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("ablation_mod", ROOT / "scripts" / "18_ablation.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_ablations_are_single_factor_changes():
    names = [c["name"] for c in mod.ABLATIONS]
    assert names[0] == "base" and len(names) == len(set(names))
    base = mod.ABLATIONS[0]
    for cfg in mod.ABLATIONS[1:]:
        changed = [k for k in ("derived", "dedup", "reduction") if cfg[k] != base[k]]
        assert len(changed) == 1, f"{cfg['name']} 同时改了 {changed}"


def test_summarize_computes_delta_and_time_split():
    rows = []
    for cfg, auc in [("base", 0.80), ("no_derived", 0.78)]:
        for fold in (0, 1, "time"):
            rows.append(
                {
                    "config": cfg, "model": "lgbm", "fold": fold, "n_features": 10,
                    "prep_seconds": 1.0, "fit_seconds": 1.0,
                    "auc": auc, "ks": 0.5, "recall_at_k": 0.3, "brier": 0.1, "ap": 0.3,
                }
            )
    summary = mod.summarize(pd.DataFrame(rows), mod.ABLATIONS[:2], ["lgbm"])
    assert summary["config"].tolist() == ["base", "no_derived"]
    assert summary.loc[summary.config == "base", "auc_time_split"].iloc[0] == pytest.approx(0.80)
    assert summary.loc[summary.config == "no_derived", "auc_delta_vs_base"].iloc[0] == pytest.approx(-0.02)