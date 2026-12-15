"""Tests for the subsetting transformers."""

# copyright: sktime developers, BSD-3-Clause License (see LICENSE file).

__author__ = ["fkiraly"]

import pandas as pd
import pytest

from sktime.datasets import load_airline, load_longley
from sktime.tests.test_switch import run_test_for_class
from sktime.transformations.subset import ColumnSelect, IndexSubset


@pytest.mark.skipif(
    not run_test_for_class(IndexSubset),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("index_treatment", ["keep", "remove"])
def test_indexsubset_indextreatment(index_treatment):
    """Test that index_treatment behaviour in IndexSubsetworks as intended."""
    X = load_airline()[0:32]
    y = load_airline()[24:42]
    transformer = IndexSubset(index_treatment=index_treatment)
    X_subset = transformer.fit_transform(X=X, y=y)
    if index_treatment == "remove":
        assert X_subset.index.equals(X.index.intersection(y.index))
    elif index_treatment == "keep":
        assert X_subset.index.equals(y.index)


@pytest.mark.skipif(
    not run_test_for_class(IndexSubset),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("index_treatment", ["keep", "remove"])
def test_indexsubset_uses_data_passed_to_transform(index_treatment):
    """Test that IndexSubset.transform subsets the X passed to transform.

    Failure case: transform subset only the data seen in fit, so rows of X
    that were passed to transform but not to fit were dropped or filled with NaN,
    and values passed to transform were replaced by values seen in fit.
    """
    X = pd.DataFrame({"a": [float(i) for i in range(10)]})
    X_new = X.iloc[5:] * 100
    y = pd.DataFrame({"b": [0.0] * 4}, index=[6, 7, 8, 9])

    transformer = IndexSubset(index_treatment=index_treatment)
    transformer.fit(X.iloc[:5])
    X_subset = transformer.transform(X_new, y=y)

    expected = X_new.loc[[6, 7, 8, 9]]
    pd.testing.assert_frame_equal(X_subset, expected)

    # values passed to transform take precedence over values seen in fit,
    # indices of y not in X passed to transform are taken from data seen in fit
    transformer = IndexSubset(index_treatment=index_treatment)
    transformer.fit(X.iloc[:8])
    y_overlap = pd.DataFrame({"b": [0.0] * 5}, index=[3, 6, 7, 8, 9])
    X_subset = transformer.transform(X_new.iloc[1:], y=y_overlap)

    expected = pd.DataFrame(
        {"a": [3.0, 600.0, 700.0, 800.0, 900.0]}, index=[3, 6, 7, 8, 9]
    )
    pd.testing.assert_frame_equal(X_subset, expected)


@pytest.mark.skipif(
    not run_test_for_class(ColumnSelect),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("index_treatment", ["keep", "remove"])
def test_columnselect_indextreatment(index_treatment):
    """Test that index_treatment behaviour in ColumnSelect works as intended."""
    X = load_longley()[1]
    columns = ["GNPDEFL", "POP", "FOO"]
    transformer = ColumnSelect(columns=columns, index_treatment=index_treatment)
    X_subset = transformer.fit_transform(X=X)

    columns_idx = pd.Index(columns)
    in_cols = columns_idx.isin(X.columns)
    col_X_and_cols = columns_idx[in_cols]

    if index_treatment == "remove":
        assert X_subset.columns.equals(col_X_and_cols)
    elif index_treatment == "keep":
        assert X_subset.columns.equals(columns_idx)


@pytest.mark.skipif(
    not run_test_for_class(ColumnSelect),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_columnselect_int():
    """Test that integer/iloc subsetting in ColumnSelect works as intended."""
    X = load_longley()[1]
    columns = [0, 2, 4, 10]
    transformer = ColumnSelect(columns=columns)
    X_subset = transformer.fit_transform(X=X)

    assert X_subset.columns.equals(X.columns[[0, 2, 4]])


@pytest.mark.skipif(
    not run_test_for_class(ColumnSelect),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_columnselect_as_first_step_in_transformedtargetforecaster():
    """Test that ColumnSelect works as the first step in TransformedTargetForecaster."""
    from sktime.forecasting.naive import NaiveForecaster

    y = load_longley()[1][["GNP", "UNEMP"]]
    fc = ColumnSelect(["GNP"]) * NaiveForecaster()
    fc.fit(y)
    fc.predict(fh=[1])
