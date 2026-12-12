#!/usr/bin/env python3 -u
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Test for SeasonalDummiesOneHot transformer."""

__author__ = ["ericjb"]
__all__ = []

import calendar

import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.dummies import SeasonalDummiesOneHot


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot])
    or _check_soft_dependencies("pandas<2.1.0", severity="none"),
    # pandas 2.0.0 does not accept ME freq
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_seasonal_dummies():
    date_range = pd.date_range(start="2022-01-01", periods=4, freq="ME")
    y = pd.Series([1, 2, 3, 4], index=date_range)
    transformer = SeasonalDummiesOneHot()
    X = transformer.fit_transform(y=y, X=None)
    expected_columns = list(calendar.month_abbr)[1:]
    X_expected = pd.DataFrame(
        [[int(i == j) for j in range(12)] for i in range(4)],
        columns=expected_columns,
        index=date_range,
    )
    X_expected = X_expected.astype(int)
    X_expected = X_expected.iloc[:, 1:]  # drop the first dummy
    assert X.equals(X_expected), "Test failed: X does not match X_expected."


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_seasonal_dummies_month_start():
    """Test month start frequency, to_period with MonthBegin fails on pandas 3."""
    date_range = pd.date_range(start="2022-01-01", periods=4, freq="MS")
    y = pd.Series([1, 2, 3, 4], index=date_range)
    X = SeasonalDummiesOneHot().fit_transform(y=y, X=None)
    assert list(X.columns) == list(calendar.month_abbr)[2:]
    assert (
        X[["Feb", "Mar", "Apr"]].values == [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
    ).all()


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot])
    or _check_soft_dependencies("pandas<2.1.0", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("freq", ["h", "H"])
def test_seasonal_dummies_hourly(freq):
    """Test hourly frequency, see issue #8840.

    ``PeriodIndex.freqstr`` is ``"h"`` rather than ``"H"`` from pandas 2.2 on, so
    matching it against ``"H"`` raised ``ValueError: Unsupported frequency: h``.
    The legacy ``"H"`` is rejected by pandas 3, and mapped to ``"h"``.
    """
    date_range = pd.date_range(start="2023-01-01", periods=24, freq="h")
    X = pd.DataFrame({"values": range(24)}, index=date_range)

    Xt = SeasonalDummiesOneHot(freq=freq).fit_transform(X)

    # one dummy per hour, less the dropped first one, plus the original column
    assert list(Xt.columns) == ["values"] + [f"H{i}" for i in range(1, 24)]


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot])
    or _check_soft_dependencies("pandas<2.1.0", severity="none"),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "freq,sp,expected_prefix",
    [
        ("h", 8760, "H"),
        ("D", 365, "D"),
        ("W", 52, "W"),
        ("M", 12, None),  # month dummies are named Jan, Feb, ...
        ("Q", 4, "Q"),
    ],
)
def test_seasonal_dummies_all_documented_freqs(freq, sp, expected_prefix):
    """Test every frequency the docstring documents, via both freq and sp.

    Anchored frequencies report ``freqstr`` with a suffix (``"W-SUN"``,
    ``"Q-DEC"``), so weekly and quarterly were rejected the same way hourly was.
    Both the ``freq`` and the ``sp`` route reach the same dispatch.
    """
    periods = 24 if freq == "h" else 800
    index_freq = "h" if freq == "h" else "D"
    date_range = pd.date_range(start="2023-01-01", periods=periods, freq=index_freq)
    X = pd.DataFrame({"values": range(periods)}, index=date_range)

    Xt_freq = SeasonalDummiesOneHot(freq=freq).fit_transform(X)
    Xt_sp = SeasonalDummiesOneHot(sp=sp).fit_transform(X)

    # the two routes must agree
    pd.testing.assert_frame_equal(Xt_freq, Xt_sp)

    # and dummies must actually have been added
    assert Xt_freq.shape[1] > 1
    if expected_prefix is not None:
        dummy_cols = [c for c in Xt_freq.columns if c != "values"]
        assert all(c.startswith(expected_prefix) for c in dummy_cols)


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("freq", ["QS", "QS-APR"])
def test_seasonal_dummies_quarter_start(freq):
    """Test quarter start frequency, to_period with QuarterBegin fails on pandas 3.

    Dummies are for the calendar quarter, for any anchor, as on pandas 2.
    """
    date_range = pd.date_range(start="2022-01-01", periods=8, freq=freq)
    y = pd.Series(range(8), index=date_range)
    X = SeasonalDummiesOneHot().fit_transform(y=y, X=None)
    assert list(X.columns) == ["Q2", "Q3", "Q4"]
    for quarter in [2, 3, 4]:
        assert (X[f"Q{quarter}"] == (date_range.quarter == quarter)).all()


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("drop", [True, False])
def test_seasonal_dummies_columns_do_not_depend_on_seasons_in_data(drop):
    """Test that columns are the same for data covering only some seasons.

    Dummies were only made for seasons present in X, so transforming future X
    for a few months gave fewer columns than at fit, and ``drop`` dropped the first
    month present rather than January.
    """
    index_fit = pd.period_range("2000-01", periods=24, freq="M")
    index_new = pd.period_range("2002-03", periods=3, freq="M")
    X_fit = pd.DataFrame({"t": range(24)}, index=index_fit)
    X_new = pd.DataFrame({"t": range(24, 27)}, index=index_new)

    transformer = SeasonalDummiesOneHot(drop=drop)
    Xt_fit = transformer.fit_transform(X_fit)
    Xt_new = transformer.transform(X_new)

    assert list(Xt_new.columns) == list(Xt_fit.columns)
    months = list(calendar.month_abbr)[1:]
    expected_dummies = months[1:] if drop else months
    assert list(Xt_new.columns) == ["t"] + expected_dummies
    for month_ix, period in zip([3, 4, 5], index_new):
        row = Xt_new.loc[period, expected_dummies]
        assert row.sum() == 1
        assert row[months[month_ix - 1]] == 1


@pytest.mark.skipif(
    not run_test_for_class([SeasonalDummiesOneHot]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_seasonal_dummies_in_pipeline_predict():
    """Test seasonal dummies as exogenous features in a forecasting pipeline.

    predict used to fail since the future X had fewer dummy columns than at fit.
    """
    from sklearn.linear_model import LinearRegression

    from sktime.forecasting.compose import ForecastingPipeline, YfromX

    index = pd.period_range("2000-01", periods=24, freq="M")
    y = pd.Series([10.0 * (i % 12) + i for i in range(24)], index=index)
    X = pd.DataFrame({"t": [float(i) for i in range(24)]}, index=index)
    X_new = pd.DataFrame(
        {"t": [24.0, 25.0, 26.0]},
        index=pd.period_range("2002-01", periods=3, freq="M"),
    )

    forecaster = ForecastingPipeline(
        [SeasonalDummiesOneHot(), YfromX(LinearRegression())]
    )
    forecaster.fit(y, X=X, fh=[1, 2, 3])
    y_pred = forecaster.predict(X=X_new)

    pd.testing.assert_index_equal(y_pred.index, X_new.index)
    assert y_pred.values == pytest.approx([24.0, 35.0, 46.0])
