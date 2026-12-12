"""Tests for BoxCoxBiasAdjustedForecaster."""

__author__ = ["mekala27-45"]

import pytest

from sktime.datasets import load_airline
from sktime.forecasting.boxcox_biasadj import BoxCoxBiasAdjustedForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(BoxCoxBiasAdjustedForecaster),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_boxcox_biasadj_delegates_requires_fh_in_fit():
    """Tags of the wrapped forecaster are delegated, fh is not needed in fit.

    Failure case: the delegated tags were set before ``super().__init__``,
    which resets dynamic tags, so ``requires-fh-in-fit`` was always ``True``.
    """
    inner = NaiveForecaster(strategy="mean")
    forecaster = BoxCoxBiasAdjustedForecaster(inner)

    assert not inner.get_tag("requires-fh-in-fit")
    assert not forecaster.get_tag("requires-fh-in-fit")

    y = load_airline()
    forecaster.fit(y)
    y_pred = forecaster.predict(fh=[1, 2, 3])

    expected = (
        BoxCoxBiasAdjustedForecaster(NaiveForecaster(strategy="mean"))
        .fit(y, fh=[1, 2, 3])
        .predict()
    )
    assert len(y_pred) == 3
    assert y_pred.index.equals(expected.index)
    assert (y_pred == expected).all()
