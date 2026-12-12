import functools
import warnings

import pandas as pd
import pytest

from sktime.tests.test_switch import run_test_for_class, run_test_module_changed
from sktime.transformations.hierarchical.aggregate import Aggregator
from sktime.transformations.hierarchical.reconcile import (
    MiddleOutReconciler,
    TopdownReconciler,
)
from sktime.transformations.hierarchical.reconcile._utils import (
    _get_series_for_each_hierarchical_level,
)
from sktime.utils._testing.hierarchical import _make_hierarchical


@pytest.mark.skipif(
    not run_test_module_changed("sktime.transformations.hierarchical.reconcile"),
    reason="run test only if module has changed",
)
@pytest.mark.parametrize(
    "hierarchical_level_nodes",
    [
        (
            pd.MultiIndex.from_tuples([("__total", "__total")]),
            pd.MultiIndex.from_tuples([("l1", "__total"), ("l2", "__total")]),
            pd.MultiIndex.from_tuples(
                [("l1", "l1_2"), ("l1", "l1_1"), ("l2", "l2_1"), ("l2", "l2_4")]
            ),
        ),
        (
            pd.Index(["__total"]),
            pd.Index(["l1", "l2"]),
        ),
        (
            pd.MultiIndex.from_tuples([("__total", "__total", "__total")]),
            pd.MultiIndex.from_tuples([("l1", "__total", "__total")]),
            pd.MultiIndex.from_tuples(
                [("l1", "l1_2", "__total"), ("l1", "l1_1", "__total")]
            ),
            pd.MultiIndex.from_tuples(
                [
                    ("l1", "l1_2", "l1_2_1"),
                    ("l1", "l1_2", "l1_2_2"),
                    ("l1", "l1_1", "l1_1_1"),
                    ("l1", "l1_1", "l1_1_2"),
                ]
            ),
        ),
    ],
)
def test_get_series_for_each_hierarchical_level(hierarchical_level_nodes):
    full_index = functools.reduce(lambda a, b: a.union(b), hierarchical_level_nodes)
    out = _get_series_for_each_hierarchical_level(full_index)

    for i, level in enumerate(hierarchical_level_nodes):
        assert set(level) == set(out[i])


@pytest.mark.skipif(
    not run_test_for_class(MiddleOutReconciler),
    reason="run test only if class has changed and softdeps are present",
)
@pytest.mark.parametrize("middle_level", [0, -3])
def test_middle_out_first_level_default_reconciler(middle_level):
    """Test middle_level at the root with the default middle_bottom_reconciler.

    With middle_bottom_reconciler=None, a TopdownReconciler should be used,
    so the result must match passing TopdownReconciler() explicitly.
    """
    X = _make_hierarchical(
        hierarchy_levels=(2, 2), min_timepoints=6, max_timepoints=6, random_state=0
    )
    X = Aggregator().fit_transform(X)

    default = MiddleOutReconciler(middle_level=middle_level)
    explicit = MiddleOutReconciler(
        middle_level=middle_level, middle_bottom_reconciler=TopdownReconciler()
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        Xt_default = default.fit_transform(X)
        Xt_explicit = explicit.fit_transform(X)
        X_inv_default = default.inverse_transform(Xt_default * 2)
        X_inv_explicit = explicit.inverse_transform(Xt_explicit * 2)

    pd.testing.assert_frame_equal(Xt_default, Xt_explicit)
    pd.testing.assert_frame_equal(X_inv_default, X_inv_explicit)
