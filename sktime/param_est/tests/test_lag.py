"""Tests for lag parameter estimators."""

__author__ = ["satvshr"]

import pytest
from numpy.testing import assert_allclose
from skbase.utils.dependencies import _check_estimator_deps

from sktime.datasets import load_airline
from sktime.param_est.lag import ARLagOrderSelector


@pytest.mark.skipif(
    not _check_estimator_deps(ARLagOrderSelector, severity="none"),
    reason="skip test if required soft dependencies not available",
)
@pytest.mark.parametrize("glob", [False, True])
def test_against_statsmodels(glob):
    """Compare sktime's ARLagOrderSelector with statsmodels ar_select_order.

    Covers both search strategies, ``glob=False`` (sequential)
    and ``glob=True`` (global), which give different lags on this data.
    """
    from statsmodels.tsa.ar_model import ar_select_order

    y = load_airline()
    sm_result = ar_select_order(
        endog=y,
        maxlag=5,
        ic="bic",
        glob=glob,
        trend="c",
        seasonal=False,
    )

    selector = ARLagOrderSelector(
        maxlag=5,
        ic="bic",
        glob=glob,
        trend="c",
        seasonal=False,
    )
    selector.fit(y)

    assert sm_result.ar_lags == selector.selected_model_
    assert_allclose(min(sm_result.bic.values()), selector.ic_value_, rtol=1e-5)
