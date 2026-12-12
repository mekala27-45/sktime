# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Tests for HurstExponentTransformer."""

import numpy as np
import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.hurst import HurstExponentTransformer


@pytest.mark.skipif(
    not run_test_for_class(HurstExponentTransformer),
    reason="run_test_for_class marks if the test should be run for this class",
)
@pytest.mark.parametrize("method", ["rs", "dfa"])
def test_transform_uses_input_not_fit_data(method):
    """Test that transform estimates the Hurst exponent of the series it is given.

    Fitting on one series and transforming another must give the same result
    as fit_transform on the second series, and must not change fitted state.
    """
    rng = np.random.default_rng(42)
    X_fit = pd.Series(rng.normal(size=200))
    X_new = pd.Series(rng.normal(size=150).cumsum())

    trafo = HurstExponentTransformer(method=method).fit(X_fit)
    fitted_estimate = trafo.hurst_estimate_
    fitted_interval = trafo.confidence_interval_

    Xt = trafo.transform(X_new)
    expected = HurstExponentTransformer(method=method).fit_transform(X_new)

    pd.testing.assert_frame_equal(Xt, expected)
    assert Xt["hurst_exponent"].iloc[0] != pytest.approx(fitted_estimate)

    # transform must not overwrite the estimate obtained in fit
    assert trafo.hurst_estimate_ == fitted_estimate
    assert trafo.confidence_interval_ == fitted_interval
