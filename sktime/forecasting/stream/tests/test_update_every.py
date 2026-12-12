"""Tests for the UpdateEvery stream compositor."""

__author__ = ["mekala27-45"]

import numpy as np
import pandas as pd
import pytest

from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.stream import UpdateEvery
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(UpdateEvery),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.RangeIndex(12),
        pd.date_range("2000-01-01", periods=12, freq="D"),
        pd.period_range("2000-01", periods=12, freq="M"),
    ],
)
def test_update_every_int_interval_same_for_all_index_types(index):
    """Integer update_interval counts time steps for any index type.

    With update_interval=3, a fit up to the 5th point and one-step updates,
    true updates must happen at the 8th and 11th point, for integer index
    as well as for DatetimeIndex and PeriodIndex.
    """
    y = pd.Series(np.arange(len(index), dtype=float), index=index)

    forecaster = UpdateEvery(NaiveForecaster(), update_interval=3)
    forecaster.fit(y.iloc[:5], fh=1)

    inner = forecaster.forecaster_
    inner_update = inner.update
    update_params_log = []

    def logged_update(y=None, X=None, update_params=True):
        update_params_log.append(update_params)
        return inner_update(y=y, X=X, update_params=update_params)

    inner.update = logged_update

    for i in range(5, 12):
        forecaster.update(y.iloc[i : i + 1])

    expected = [False, False, True, False, False, True, False]
    assert update_params_log == expected
