"""Tests for ThetaForecaster."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)

__author__ = ["big-o", "kejsitake", "ciaran-g"]

import numpy as np
import pandas as pd
import pytest

from sktime.datasets import load_airline
from sktime.forecasting.tests._config import TEST_OOS_FHS
from sktime.forecasting.theta import ThetaForecaster, ThetaModularForecaster
from sktime.split import temporal_train_test_split
from sktime.tests.test_switch import run_test_for_class
from sktime.utils.validation.forecasting import check_fh


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_predictive_performance_on_airline():
    """Check prediction performance on airline dataset.

    Performance on this dataset should be reasonably good.

    Raises
    ------
    AssertionError - if point forecasts do not lie close to the test data
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(sp=12)
    f.fit(y_train)
    y_pred = f.predict(fh=fh)

    np.testing.assert_allclose(y_pred, y_test, rtol=0.05)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("fh", TEST_OOS_FHS)
def test_pred_errors_against_y_test(fh):
    """Check prediction performance on airline dataset.

    Y_test must lie in the prediction interval with coverage=0.9.

    Arguments
    ---------
    fh: ForecastingHorizon, fh at which to test prediction

    Raises
    ------
    AssertionError - if point forecasts do not lie within the prediction intervals
    """
    y = load_airline()
    y_train, y_test = temporal_train_test_split(y)

    f = ThetaForecaster()
    f.fit(y_train, fh=fh)

    intervals = f.predict_interval(fh=fh, coverage=0.9)

    y_test = y_test.iloc[check_fh(fh) - 1]

    # Performance should be good enough that all point forecasts lie within the
    # prediction intervals.
    assert np.all(y_test > intervals[(y.name, 0.9, "lower")].values)
    assert np.all(y_test < intervals[(y.name, 0.9, "upper")].values)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_forecaster_with_initial_level():
    """Check prediction performance on airline dataset.

    Performance on this dataset should be reasonably good.

    Raises
    ------
    AssertionError - if point forecasts do not lie close to the test data
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(initial_level=0.1, sp=12)
    f.fit(y_train)
    y_pred = f.predict(fh=fh)

    np.testing.assert_allclose(y_pred, y_test, rtol=0.05)


@pytest.mark.skipif(
    not run_test_for_class([ThetaForecaster, ThetaModularForecaster]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_theta_and_thetamodular():
    """Check predictions ThetaForecaster and ThetaModularForecaster align.

    Raises
    ------
    AssertionError - if point forecasts of Theta and ThetaModular do not lie
    close to each other.
    """
    y = np.log1p(load_airline())
    y_train, y_test = temporal_train_test_split(y)
    fh = np.arange(len(y_test)) + 1

    f = ThetaForecaster(sp=12)
    f.fit(y_train)
    y_pred_theta = f.predict(fh=fh)

    f1 = ThetaModularForecaster(theta_values=(0, 2))
    f1.fit(y_train)
    y_pred_thetamodular = f1.predict(fh=fh)

    np.testing.assert_allclose(y_pred_theta, y_pred_thetamodular, rtol=0.06)


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def check_panel_theta_quantiles():
    """Test predict quantiles with theta on panel data with datetime index."""
    # make panel with hour of day panel and datetime index
    y = load_airline()
    y.index = pd.date_range(start="1960-01-01", periods=len(y.index), freq="h")
    y.index.names = ["datetime"]
    y.name = "passengers"
    y = y.to_frame()
    y["hour_of_day"] = y.index.hour
    y = y.reset_index().set_index(["hour_of_day", "datetime"]).sort_index()

    forecaster = ThetaForecaster(sp=1)
    forecaster.fit(y)
    forecaster.predict(fh=[1, 3])
    forecaster.predict_quantiles(fh=[1, 3], alpha=[0.1, 0.5, 0.9])


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("deseasonalize", [True, False])
def test_theta_update_matches_refit(deseasonalize):
    """Test that update with update_params=True gives the same model as a refit.

    Before the fix, ``update`` did not refit the SES level, and for
    ``deseasonalize=False`` the trend was computed on the new data only.
    """
    y = load_airline()
    fh = [1, 2, 3]

    f_update = ThetaForecaster(sp=12, deseasonalize=deseasonalize)
    f_update.fit(y.iloc[:120])
    f_update.update(y.iloc[120:132], update_params=True)
    f_update.update(y.iloc[132:], update_params=True)

    f_refit = ThetaForecaster(sp=12, deseasonalize=deseasonalize)
    f_refit.fit(y)

    assert f_update.cutoff == f_refit.cutoff
    np.testing.assert_allclose(f_update.trend_, f_refit.trend_)
    np.testing.assert_allclose(f_update.initial_level_, f_refit.initial_level_)
    np.testing.assert_allclose(f_update.sigma_, f_refit.sigma_)
    pd.testing.assert_frame_equal(
        pd.DataFrame(f_update.predict(fh=fh)), pd.DataFrame(f_refit.predict(fh=fh))
    )
    pd.testing.assert_frame_equal(
        f_update.predict_quantiles(fh=fh, alpha=[0.1, 0.9]),
        f_refit.predict_quantiles(fh=fh, alpha=[0.1, 0.9]),
    )


@pytest.mark.skipif(
    not run_test_for_class(ThetaForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_theta_update_params_true_does_not_warn():
    """Test that update with update_params=True does not raise a warning.

    Before the fix, the warning asked to call update with update_params=True,
    which was what the user had already done.
    """
    import warnings

    y = load_airline()
    f = ThetaForecaster(deseasonalize=False)
    f.fit(y.iloc[:120])

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*can not accept new data.*")
        f.update(y.iloc[120:], update_params=True)
