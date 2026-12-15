#!/usr/bin/env python3 -u
"""Tests for ClearSky transformer."""
# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["ciaran-g"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_solar
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.clear_sky import ClearSky

output_chk = [0.0, 0.0, 0.901, 0.739, 0.618, 0.0]


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_vals():
    """Tests clear sky trafo with and without missing values and period index."""
    y = load_solar(api_version=None)
    # only take every 4H for quickness
    y = y.asfreq("4h")
    cs_model = ClearSky()
    y_trafo = cs_model.fit_transform(y)

    msg = "ClearSky not transforming values consistently with stored values."
    assert np.all(output_chk == y_trafo[0:6].round(3).tolist()), msg

    y_missing = y.copy()
    y_missing.iloc[6:12] = np.nan
    cs_model_missing = ClearSky()
    y_trafo_missing = cs_model_missing.fit_transform(y_missing)

    msg = "ClearSky transformer not returning correct number of values."
    assert y.count() == y_trafo.count(), msg
    assert y_missing.count() == y_trafo_missing.count(), msg

    y_period = y.copy()
    y_period.index = y_period.index.to_period()
    cs_model_period = ClearSky()
    y_trafo_period = cs_model_period.fit_transform(y_period)

    msg = "PeriodIndex and DatetimeIndex returning different values"
    assert np.all(y_trafo_period.values == y_trafo.values), msg


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_range_exception():
    """Tests clear sky trafo exception with range index."""
    y = load_solar(api_version=None)

    # range index should not work
    y = y.reset_index(drop=True)
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_nofreq_exception():
    """Tests clear sky trafo exception with no set/inferable freq in index."""
    y = load_solar(api_version=None)

    # no set or inferable frequency should not work
    y = y.drop(pd.to_datetime("2021-05-01 00:30:00", utc=True))
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_clearsky_trafo_grdaily_exception():
    """Tests clear sky trafo exception with greater than daily freq in index."""
    y = load_solar(api_version=None)

    # gr daily frequency should not work
    y = y.asfreq("2D")
    cs_model = ClearSky()
    with pytest.raises(ValueError):
        cs_model.fit_transform(y)


@pytest.mark.skipif(
    not run_test_for_class(ClearSky),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "freq, start",
    [
        # sub-minute frequency, seconds must count as 1/3600 hours
        ("1350s", "2021-06-01 00:00"),
        # minute frequency, 05:52 used to miss the fitted grid by rounding
        ("32min", "2021-06-01 05:20"),
    ],
)
def test_clearsky_time_of_day_lookup(monkeypatch, freq, start):
    """Time of day must match the fitted grid in fit, transform, inverse_transform.

    Uses frequencies that divide a day and a cheap stand-in for the clear sky
    power, equal to the time of day in hours plus one.
    """
    import sktime.transformations.clear_sky as clear_sky_module

    seen_tod = []

    def _fake_clearskypower(y, q, tod_i, doy_i, tod_vec, doy_vec, bw_tod, bw_doy):
        if not seen_tod:
            seen_tod.append(np.asarray(tod_vec))
        return tod_i + 1.0

    monkeypatch.setattr(clear_sky_module, "_clearskypower", _fake_clearskypower)

    index = pd.date_range(start, periods=8, freq=freq)
    X = pd.Series(np.arange(1.0, 9.0), index=index)
    tod_hours = (index - index.normalize()).total_seconds().to_numpy() / 3600

    cs_model = ClearSky(n_jobs=1, min_thresh=0)
    cs_model.fit(X)
    np.testing.assert_allclose(seen_tod[0], tod_hours)

    X_trafo = cs_model.transform(X)
    np.testing.assert_allclose(X_trafo.values, X.values / (tod_hours + 1.0))

    X_inv = cs_model.inverse_transform(X)
    np.testing.assert_allclose(X_inv.values, X.values * (tod_hours + 1.0))
