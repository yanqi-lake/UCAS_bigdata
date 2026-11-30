"""提交文件校验：正常与四类异常。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.validation import check_submission


def _fixture():
    test = pd.DataFrame({config.ID_COL: [11, 22, 33]})
    good = pd.DataFrame({"id": [11, 22, 33], "isDefault": [0.2, 0.7, 0.4]})
    return test, good


def test_valid_submission_passes():
    test, good = _fixture()
    r = check_submission(good, test)
    assert r.ok, r.failures


def test_wrong_columns_fail():
    test, good = _fixture()
    bad = good.rename(columns={"isDefault": "pred"})
    assert not check_submission(bad, test).ok


def test_wrong_row_count_fails():
    test, good = _fixture()
    assert not check_submission(good.iloc[:2], test).ok


def test_id_order_mismatch_fails():
    test, good = _fixture()
    bad = good.copy()
    bad["id"] = [22, 11, 33]
    assert not check_submission(bad, test).ok


def test_out_of_range_probability_fails():
    test, good = _fixture()
    bad = good.copy()
    bad.loc[0, "isDefault"] = 1.7
    assert not check_submission(bad, test).ok

def _mapping():
    def m(t="numeric", scope="common", transferable=True, enc="none"):
        return dict(type=t, scope=scope, transferable=transferable, missing="median", encoding=enc)

    return {
        "loan_id": m("id", transferable=False),
        "user_id": m("id", transferable=False),
        "total_loan": m(),
        "interest": m(),
        "industry": m("categorical", enc="target"),
        "house_exist": m("categorical", enc="onehot"),
        "issue_date": m("datetime", enc="datetime_parts"),
        "earlies_credit_mon": m("datetime", transferable=False, enc="datetime_parts"),
    }


def _frames(n=80, m=20):
    rng = np.random.default_rng(0)
    def frame(k, base, with_label):
        df = pd.DataFrame({
            "loan_id": np.arange(k) + base,
            "user_id": np.arange(k) + base,
            "total_loan": rng.uniform(1000, 20000, k),
            "interest": rng.uniform(5, 20, k),
            "industry": rng.choice(list("ABCDE"), k),
            "house_exist": rng.choice([0, 1], k),
            "issue_date": pd.to_datetime(pd.date_range("2015-01-01", periods=k, freq="D")),
            "earlies_credit_mon": pd.Series(pd.to_datetime(["1990-04-01"] * k), dtype="datetime64[ns]"),
            "is_source": np.int8(0),
        })
        if with_label:
            df[config.TARGET_COL] = (np.arange(k) % 3 == 0).astype(int)
        return df
    return frame(n, 1000, True), frame(m, 5000, False)


def test_fit_full_predict_and_submission_roundtrip(tmp_path):
    from src.io import make_submission
    from src.submission import fit_full_predict

    target, test = _frames()
    proba, info = fit_full_predict(target, test, model_name="lr", mapping=_mapping())
    assert proba.shape == (len(test),)
    assert np.isfinite(proba).all() and ((proba >= 0) & (proba <= 1)).all()
    assert info["n_train"] == len(target) and info["n_test"] == len(test)

    sub = make_submission(test, proba, tmp_path / "sub.csv")
    assert check_submission(sub, test).ok


def test_build_meta_contains_trace():
    from src.submission import build_meta

    meta = build_meta({"model": "rf", "n_features": 86})
    assert meta["model"] == "rf" and "git_commit" in meta and "created_at" in meta