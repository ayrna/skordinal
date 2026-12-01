"""Tests for the validation utilities."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from skordinal.utils.validation import (
    check_ordinal_targets,
    check_thresholds,
)

_ALL_HELPERS = [
    check_ordinal_targets,
    check_thresholds,
]
_HELPER_NAMES = [f.__name__ for f in _ALL_HELPERS]


@pytest.mark.parametrize("func", _ALL_HELPERS, ids=_HELPER_NAMES)
def test_api_no_mutable_defaults(func):
    """No helper has a mutable default argument."""
    for default in func.__defaults__ or ():
        assert not isinstance(default, (list, dict, np.ndarray)), (
            f"{func.__name__} has a mutable default: {default!r}"
        )


def test_cot_known_encoding():
    """Exact encoding, class order, dtype, round-trip, and contiguity."""
    y = [3, 1, 2, 1, 3]
    classes, y_encoded = check_ordinal_targets(y)
    assert_array_equal(classes, [1, 2, 3])
    assert_array_equal(y_encoded, [2, 0, 1, 0, 2])
    assert y_encoded.dtype == np.intp
    assert_array_equal(classes[y_encoded], y)
    assert set(y_encoded.tolist()) == set(range(len(classes)))
    assert np.all(np.diff(classes) > 0)


def test_cot_integer_valued_floats_accepted():
    """Float labels with integer values are accepted; classes dtype stays float."""
    classes, y_encoded = check_ordinal_targets(np.array([1.0, 2.0, 3.0]))
    assert classes.dtype.kind == "f"
    assert y_encoded.dtype == np.intp


def test_cot_non_contiguous_labels():
    """Gap labels are allowed; encoding is still 0-based."""
    classes, y_encoded = check_ordinal_targets([10, 20, 30])
    assert_array_equal(y_encoded, [0, 1, 2])
    assert_array_equal(classes, [10, 20, 30])


@pytest.mark.parametrize(
    "y, match",
    [
        (None, r"requires y to be passed"),
        ([], None),
        (np.array([[1, 2], [3, 4]]), r"y must be a 1D array"),
        # "1 class" singular, not "1 classes"
        ([1, 1, 1], r"y must contain at least 2 unique classes, got 1 class\.$"),
        (np.array(["a", "b"], dtype=object), None),
        ([np.nan, 1.0, 2.0], None),
    ],
    ids=["none", "empty", "2d", "single-class", "object-dtype", "nan"],
)
def test_cot_invalid_input_raises(y, match):
    """Each invalid-input shape / dtype / cardinality raises ValueError."""
    expected = ValueError if match is not None else (ValueError, TypeError)
    with pytest.raises(expected, match=match):
        check_ordinal_targets(y)


@pytest.mark.parametrize(
    "thresholds",
    [
        pytest.param([-1.0, 0.0, 1.0, 2.0], id="generic"),
        pytest.param([0.0], id="one_threshold"),
        pytest.param([0.0, np.nextafter(0.0, 1.0)], id="smallest_gap"),
        pytest.param([0.0, 0.0, 1.0], id="equal"),
        pytest.param(
            [-np.finfo(np.float64).max, np.finfo(np.float64).max], id="extremes"
        ),
    ],
)
def test_check_thresholds_accepts(thresholds):
    """Finite non-decreasing thresholds pass silently, the largest floats included."""
    assert check_thresholds(thresholds) is None


@pytest.mark.parametrize(
    "thresholds, match",
    [
        pytest.param([1.0, 0.0], "non-decreasing", id="decreasing"),
        pytest.param(
            [np.finfo(np.float64).max, -np.finfo(np.float64).max],
            "non-decreasing",
            id="extremes",
        ),
        pytest.param([0.0, np.inf], "finite", id="inf"),
        pytest.param([np.nan, 1.0], "finite", id="nan"),
        pytest.param([], r"length >= 1", id="empty"),
        pytest.param([[0.0, 1.0]], "1-D array", id="2d"),
    ],
)
def test_check_thresholds_rejects(thresholds, match):
    """Each invalid threshold vector raises ValueError with a specific message."""
    with pytest.raises(ValueError, match=match):
        check_thresholds(thresholds)
