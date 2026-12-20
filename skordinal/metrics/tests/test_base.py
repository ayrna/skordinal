"""Tests for the checks of the inputs of the ordinal metrics."""

from contextlib import nullcontext
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.metrics import confusion_matrix

from skordinal.metrics._base import (
    _check_numeric_targets,
    _check_ordinal_labels,
    _check_targets,
    _confusion_matrix,
    _unique_labels,
    _validate_multiclass_probabilistic_prediction,
)


@pytest.fixture
def y_proba():
    """Return three rows of three-class probabilities."""
    return np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])


@pytest.mark.parametrize(
    "y_true, y_pred, expected_true, expected_pred",
    [
        pytest.param([0, 1, 2], [0, 2, 2], [0, 1, 2], [0, 2, 2], id="integers"),
        pytest.param(
            [[0], [1], [2]], [[0], [2], [2]], [0, 1, 2], [0, 2, 2], id="columns"
        ),
        pytest.param(
            ["a", "b", "c"],
            ["a", "c", "c"],
            ["a", "b", "c"],
            ["a", "c", "c"],
            id="strings",
        ),
        pytest.param(
            np.array([0, 1, 10**400], dtype=object),
            [0, 1, 1],
            [0, 1, 10**400],
            [0, 1, 1],
            id="huge_object_integers",
        ),
        pytest.param(
            [0.0, 1.0, 2.0], [0.0, 2.0, 2.0], [0, 1, 2], [0, 2, 2], id="integral_floats"
        ),
    ],
)
def test_check_targets(y_true, y_pred, expected_true, expected_pred):
    """Class labels pass as 1-D arrays, a column raveled."""
    out_true, out_pred, sample_weight = _check_targets(y_true, y_pred)
    assert_array_equal(out_true, expected_true)
    assert_array_equal(out_pred, expected_pred)
    assert sample_weight is None


@pytest.mark.parametrize(
    "y_true, y_pred, match",
    [
        pytest.param(np.eye(3), np.eye(3), "should be a 1d array", id="2d"),
        pytest.param(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), "dim 3", id="3d"),
        pytest.param([], [], "0 sample", id="empty"),
        pytest.param([0, 1, 2], [0, 1], "inconsistent numbers", id="lengths"),
        pytest.param([np.nan, 1.0, 2.0], [0, 1, 1], "NaN", id="nan"),
        pytest.param([0.0, 1.0, 2.0], [np.inf, 1.0, 1.0], "infinity", id="inf"),
        pytest.param(
            np.array([0, 1, np.nan], dtype=object), [0, 1, 1], "NaN", id="object_nan"
        ),
        pytest.param([0j, 1 + 0j, 2 + 0j], [0, 1, 1], "Complex", id="complex"),
        pytest.param([0.5, 1.0, 2.0], [0, 1, 1], "continuous", id="continuous"),
        pytest.param(
            np.array([0.5, 1, 2], dtype=object),
            [0, 1, 1],
            "continuous",
            id="object_continuous",
        ),
        pytest.param(
            np.array([np.float32(0.5), 1, 2], dtype=object),
            [0, 1, 1],
            "continuous",
            id="object_float32_continuous",
        ),
    ],
)
def test_check_targets_rejects(y_true, y_pred, match):
    """Targets that are not 1-D finite class labels of equal length raise ValueError."""
    with pytest.raises(ValueError, match=match):
        _check_targets(y_true, y_pred)


def test_check_targets_rejects_bytes():
    """Bytes labels raise TypeError, as in scikit-learn."""
    with pytest.raises(TypeError, match="labels represented as bytes"):
        _check_targets(np.array([b"0", b"1"]), [0, 1])


@pytest.mark.parametrize(
    "check, prediction",
    [
        pytest.param(_check_targets, [0, 1, 1], id="labels"),
        pytest.param(
            partial(_validate_multiclass_probabilistic_prediction, labels=None),
            [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]],
            id="probabilities",
        ),
    ],
)
@pytest.mark.parametrize(
    "sample_weight, match",
    [
        pytest.param([1.0, -1.0, 1.0], "Negative", id="negative"),
        pytest.param([1.0, np.inf, 1.0], "infinity", id="inf"),
        pytest.param([1.0, np.nan, 1.0], "NaN", id="nan"),
        pytest.param([0.0, 0.0, 0.0], "non-zero", id="all_zero"),
        pytest.param([[1.0], [1.0], [1.0]], "1D array", id="column"),
        pytest.param([1.0, 1.0], "expected", id="length"),
    ],
)
def test_input_checks_reject_invalid_weights(check, prediction, sample_weight, match):
    """Both input checks reject negative, non-finite, all-zero or misshaped weights."""
    with pytest.raises(ValueError, match=match):
        check([0, 1, 2], prediction, sample_weight)


@pytest.mark.parametrize(
    "labels, expected",
    [
        pytest.param(None, [0, 1, 2], id="inferred"),
        pytest.param([2, 0, 1], [2, 0, 1], id="given"),
    ],
)
def test_check_ordinal_labels(labels, expected):
    """The classes are labels as given, else the sorted labels of the data."""
    y_true, y_pred = np.array([0, 0, 1]), np.array([0, 1, 2])
    assert_array_equal(_check_ordinal_labels(y_true, y_pred, labels), expected)


@pytest.mark.parametrize(
    "y_true, labels, match",
    [
        pytest.param(["a", "b"], None, "must be numeric unless labels", id="strings"),
        pytest.param([0, 1], [0, 1, 1], "must not repeat", id="duplicate"),
    ],
)
def test_check_ordinal_labels_rejects(y_true, labels, match):
    """Strings without labels, or labels that repeat a class, raise."""
    with pytest.raises(ValueError, match=match):
        _check_ordinal_labels(np.array(y_true), np.array(y_true), labels)


def test_confusion_matrix_matches_sklearn():
    """The weighted matrix of the given labels is scikit-learn's, to the last bit."""
    y_true = np.array(["mid", "low", "high", "mid", "low", "high"])
    y_pred = np.array(["mid", "mid", "high", "low", "low", "low"])
    labels = np.array(["low", "mid", "high"])
    sample_weight = np.array([0.1, 0.7, 1.3, 0.2, 2.9, 0.4])
    assert_array_equal(
        _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight),
        confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight),
    )


@pytest.mark.parametrize(
    "y_true, y_pred, match",
    [
        pytest.param([0, 1, 5], [0, 1, 2], "y_true contains values", id="y_true"),
        pytest.param([0, 1, 2], [0, 1, 5], "y_pred contains values", id="y_pred"),
    ],
)
def test_confusion_matrix_rejects_unknown(y_true, y_pred, match):
    """A label that labels lacks raises instead of dropping its sample."""
    with pytest.raises(ValueError, match=match):
        _confusion_matrix(np.array(y_true), np.array(y_pred), labels=[0, 1, 2])


def test_unique_labels_rejects_mixed_types():
    """A mix of string and numeric labels raises instead of comparing them as text."""
    with pytest.raises(ValueError, match="Mix of label input types"):
        _unique_labels(np.array(["a", "b"]), np.array([0, 1]))


@pytest.mark.parametrize(
    "y_true, y_pred",
    [
        pytest.param([0, 1, 2], [0.0, 2.0, 2.0], id="int_float"),
        pytest.param(
            [Fraction(2, 2), Fraction(4, 2), Fraction(6, 2)],
            [Fraction(2, 2), Fraction(6, 2), Fraction(6, 2)],
            id="fraction",
        ),
        pytest.param(
            [2**70, 2**70 + 1, 2**70 + 2], [2**70, 2**70 + 2, 2**70 + 2], id="huge_int"
        ),
    ],
)
def test_check_numeric_targets_ranks_object_numbers(y_true, y_pred):
    """Object arrays of numbers become ranks that keep their order and ties."""
    y_true, y_pred = _check_numeric_targets(
        np.array(y_true, dtype=object), np.array(y_pred, dtype=object)
    )
    assert_array_equal(y_true, [0, 1, 2])
    assert_array_equal(y_pred, [0, 1, 1])


def test_check_numeric_targets_rejects_strings():
    """String labels raise, since their ordinal order cannot be inferred."""
    with pytest.raises(ValueError, match="must hold numeric labels"):
        _check_numeric_targets(np.array(["low", "high"]), np.array(["low", "low"]))


@pytest.mark.parametrize(
    "y_true, labels, expected",
    [
        pytest.param([1, 3, 2], None, [0, 2, 1], id="inferred"),
        pytest.param([[1], [3], [2]], None, [0, 2, 1], id="column"),
        pytest.param(np.eye(3)[[0, 2, 1]], None, [0, 2, 1], id="one_hot"),
        pytest.param(np.eye(3)[[0, 2, 1]], [7, 8, 9], [0, 2, 1], id="one_hot_labels"),
        pytest.param(["b", "a", "c"], ["a", "b", "c"], [1, 0, 2], id="strings"),
        pytest.param([3, 1, 2], [3, 1, 2], [0, 1, 2], id="unsorted"),
    ],
)
def test_validate_proba(y_proba, y_true, labels, expected):
    """Each sample of y_true gives the column of y_proba of its class."""
    out_true, out_proba, sample_weight = _validate_multiclass_probabilistic_prediction(
        y_true, y_proba, None, labels
    )
    assert_array_equal(out_true, expected)
    assert_array_equal(out_proba, y_proba)
    assert sample_weight is None


@pytest.mark.parametrize(
    "positive_proba",
    [
        pytest.param([0.7, 0.2], id="1d"),
        pytest.param([[0.7], [0.2]], id="column"),
    ],
)
def test_validate_proba_lone_column(positive_proba):
    """A 1-D or single-column y_proba is the probability of the positive class."""
    _, out_proba, _ = _validate_multiclass_probabilistic_prediction(
        [0, 1], np.array(positive_proba), None, None
    )
    assert_allclose(out_proba, [[0.3, 0.7], [0.8, 0.2]])


@pytest.mark.parametrize(
    "y_true, labels, match",
    [
        pytest.param([0.5, 1.0, 2.0], None, "continuous", id="continuous"),
        pytest.param(
            [1, 2, 2], None, "different number of classes: 2 vs 3", id="lacks"
        ),
        pytest.param(["a", "b", "c"], None, "must be numeric unless", id="strings"),
        pytest.param(
            ["1", "2", "3"], None, "must be numeric unless", id="digit_strings"
        ),
        pytest.param([1, 2, 9], [1, 2, 3], "not belonging", id="outside_labels"),
        pytest.param([1, 2, 1], [1, 2, 1], "must not repeat", id="repeated_labels"),
        pytest.param([1, 2, 1], [1, 2], "classes in labels", id="too_few_labels"),
        pytest.param(np.eye(4)[[0, 3, 1]], None, "different number", id="one_hot"),
        pytest.param(
            [[1, 0, 0], [1, 1, 0], [0, 0, 1]], None, "single 1", id="multi_hot"
        ),
        pytest.param(
            [[1, 0, 0], [0, 0, 0], [0, 0, 1]], None, "single 1", id="zero_row"
        ),
        pytest.param(
            [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]],
            None,
            "single 1",
            id="probabilities",
        ),
    ],
)
def test_validate_proba_rejects_y_true(y_proba, y_true, labels, match):
    """An invalid y_true or labels, or one not matching y_proba's columns, raises."""
    with pytest.raises(ValueError, match=match):
        _validate_multiclass_probabilistic_prediction(y_true, y_proba, None, labels)


@pytest.mark.parametrize(
    "y_true, proba, labels, match",
    [
        pytest.param(
            [0, 1],
            [[1.4, -0.4, 0.0], [0.1, 0.6, 0.3]],
            None,
            "greater than 1",
            id="above",
        ),
        pytest.param(
            [0, 1],
            [[0.6, -0.1, 0.5], [0.1, 0.6, 0.3]],
            None,
            "lower than 0",
            id="below",
        ),
        pytest.param([1, 2], [0.8, 0.3], [1, 2, 3], "classes in labels", id="binary"),
        pytest.param([7, 7], [0.8, 0.3], [7], "at least two labels", id="one_label"),
    ],
)
def test_validate_proba_rejects_y_proba(y_true, proba, labels, match):
    """A y_proba outside [0, 1], or with other columns than labels, raises."""
    with pytest.raises(ValueError, match=match):
        _validate_multiclass_probabilistic_prediction(
            y_true, np.array(proba), None, labels
        )


@pytest.mark.parametrize(
    "dtype, delta, warns",
    [
        pytest.param(np.float64, 1e-9, False, id="float64_within"),
        pytest.param(np.float64, 1e-6, True, id="float64_beyond"),
        pytest.param(np.float32, 1e-5, False, id="float32_within"),
        pytest.param(np.float32, 1e-2, True, id="float32_beyond"),
    ],
)
def test_validate_proba_warns_row_sums(y_proba, dtype, delta, warns):
    """Rows off one beyond scikit-learn's tolerance for their dtype warn, others not."""
    y_proba = y_proba.astype(dtype)
    y_proba[0, 0] += delta

    # Expect the warning beyond the tolerance, the error filter rejecting any other
    expectation = (
        pytest.warns(UserWarning, match="do not sum to one") if warns else nullcontext()
    )
    with expectation:
        _validate_multiclass_probabilistic_prediction([0, 1, 2], y_proba, None, None)
