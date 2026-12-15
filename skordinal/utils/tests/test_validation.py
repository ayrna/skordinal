"""Tests for the validation utilities."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import DataConversionWarning

from skordinal.utils.validation import (
    _check_classes,
    _check_sample_weight,
    _compute_class_sample_weight,
    _encode,
    _is_numeric,
    _weight_by_class,
    check_ordinal_targets,
    check_thresholds,
)


@pytest.mark.parametrize(
    "y, classes, kind",
    [
        pytest.param([3, 1, 2, 1, 3], [1, 2, 3], "i", id="integers"),
        pytest.param([3.0, 1.0, 2.0, 1.0, 3.0], [1.0, 2.0, 3.0], "f", id="floats"),
        pytest.param([30, 10, 20, 10, 30], [10, 20, 30], "i", id="gapped"),
        pytest.param(
            np.array([3, 1, 2, 1, 3], dtype=object), [1, 2, 3], "i", id="object"
        ),
        pytest.param(
            np.array([2**53 + 2, 2**53, 2**53 + 1, 2**53, 2**53 + 2], dtype=object),
            [2**53, 2**53 + 1, 2**53 + 2],
            "i",
            id="object_large",
        ),
    ],
)
def test_check_ordinal_targets_sorts_numeric_labels(y, classes, kind):
    """Numeric labels give their sorted classes and the position of each label."""
    classes_out, y_encoded = check_ordinal_targets(y)
    assert_array_equal(classes_out, classes)
    assert classes_out.dtype.kind == kind
    assert_array_equal(y_encoded, [2, 0, 1, 0, 2])
    assert y_encoded.dtype == np.intp


@pytest.mark.parametrize(
    "y, classes",
    [
        pytest.param(np.array([3, 1, 2, 1, 3])[:, None], [1, 2, 3], id="array"),
        pytest.param(
            pd.DataFrame(
                {
                    "y": pd.Categorical(
                        ["high", "low", "mid", "low", "high"],
                        categories=["low", "mid", "high"],
                        ordered=True,
                    )
                }
            ),
            ["low", "mid", "high"],
            id="ordered_categorical_frame",
        ),
    ],
)
def test_check_ordinal_targets_column_warns(y, classes):
    """A column vector y is raveled with a DataConversionWarning, keeping its order."""
    with pytest.warns(DataConversionWarning, match="column-vector y"):
        classes_out, y_encoded = check_ordinal_targets(y)
    assert_array_equal(classes_out, classes)
    assert_array_equal(y_encoded, [2, 0, 1, 0, 2])


@pytest.mark.parametrize(
    "y, classes",
    [
        pytest.param(["mid", "low", "high"], ["low", "mid", "high"], id="classes"),
        pytest.param(
            pd.Categorical(
                ["mid", "low", "high"], categories=["low", "mid", "high"], ordered=True
            ),
            None,
            id="categorical",
        ),
        pytest.param(
            pd.Series(["mid", "low", "high"]).astype(
                pd.CategoricalDtype(["high", "low", "mid"], ordered=True)
            ),
            ["low", "mid", "high"],
            id="classes_over_categorical",
        ),
        pytest.param([20, 30, 10], [30, 20, 10], id="numeric_classes"),
        pytest.param([1.5, 0.5, 2.5], [0.5, 1.5, 2.5], id="float_classes"),
        pytest.param(
            np.array(["b", 1, "c"], dtype=object),
            np.array([1, "b", "c"], dtype=object),
            id="mixed_classes",
        ),
        pytest.param(
            pd.cut([1.5, 0.5, 2.5], bins=[0, 1, 2, 3]), None, id="interval_categorical"
        ),
    ],
)
def test_check_ordinal_targets_given_order(y, classes):
    """The classes argument, else an ordered categorical, orders the encoding."""
    classes_out, y_encoded = check_ordinal_targets(y, classes=classes)
    assert_array_equal(y_encoded, [1, 0, 2])
    assert_array_equal(classes_out[y_encoded], np.asarray(y))


@pytest.mark.parametrize(
    "y, classes",
    [
        pytest.param(["c", "a", "c"], ["a", "b", "c"], id="classes"),
        pytest.param(
            pd.Categorical(["c", "a", "c"], categories=["a", "b", "c"], ordered=True),
            None,
            id="categorical",
        ),
    ],
)
def test_check_ordinal_targets_drops_absent_classes(y, classes):
    """Only the classes present in y are returned, in the order given."""
    classes_out, y_encoded = check_ordinal_targets(y, classes=classes)
    assert_array_equal(classes_out, ["a", "c"])
    assert_array_equal(y_encoded, [1, 0, 1])


@pytest.mark.parametrize(
    "y, classes, match",
    [
        pytest.param(None, None, "requires y to be passed", id="none"),
        pytest.param([], None, "minimum of 1 is required", id="empty"),
        pytest.param([[1, 2], [3, 4]], None, "y should be a 1d array", id="2d"),
        pytest.param([1, 1, 1], None, r"greater than one; got 1 class$", id="one"),
        pytest.param([np.nan, 1.0, 2.0], None, "contains NaN", id="nan"),
        pytest.param(
            ["a", "b"],
            None,
            r"must be numeric or an ordered .* got \['a', 'b'\]\.$",
            id="strings",
        ),
        pytest.param(
            pd.Categorical(["a", "b"]),
            None,
            r"must be numeric or an ordered .* got \['a', 'b'\]\.$",
            id="unordered_categorical",
        ),
        pytest.param(
            ["a", "d"], ["a", "b"], r"values \['d'\] not belonging", id="outside"
        ),
        pytest.param(["a", "b"], ["a", "b", "a"], "must not repeat", id="repeated"),
    ],
)
def test_check_ordinal_targets_rejects(y, classes, match):
    """Invalid targets, unordered labels, unknown labels or repeated classes raise."""
    with pytest.raises(ValueError, match=match):
        check_ordinal_targets(y, classes=classes)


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


@pytest.mark.parametrize(
    "labels, expected",
    [
        pytest.param(np.array([2, 0, 1]), True, id="int"),
        pytest.param(np.array([0.5, 1.5]), True, id="float"),
        pytest.param(np.array(["low", "mid"]), False, id="str"),
        pytest.param(
            np.array(["2020-01-01"], dtype="datetime64[D]"), False, id="datetime"
        ),
        pytest.param(np.array([1, 2], dtype=object), True, id="object_int"),
        pytest.param(np.array([1 + 2j, 1], dtype=object), False, id="object_complex"),
        pytest.param(np.array(["low", "mid"], dtype=object), False, id="object_str"),
        pytest.param(
            np.array(["1", "2", "10"], dtype=object), False, id="object_digit"
        ),
    ],
)
def test_is_numeric_label_kinds(labels, expected):
    """Only labels whose sort order is the ordinal order count as numeric."""
    assert _is_numeric(labels) is expected


@pytest.mark.parametrize(
    "classes, match",
    [
        pytest.param(
            [["a", "b"]], r"labels must be a 1-D array; got shape \(1, 2\)", id="2d"
        ),
        pytest.param(
            ["a", "b", "a"],
            r"labels must not repeat a class; got \['a', 'b', 'a'\]",
            id="repeated",
        ),
    ],
)
def test_check_classes_rejects(classes, match):
    """A 2-D class array, or one that repeats a class, raises naming the input."""
    with pytest.raises(ValueError, match=match):
        _check_classes(classes, input_name="labels")


def test_encode_given_order():
    """Each label gets its position in classes, in the order that classes gives."""
    assert_array_equal(
        _encode(["b", "c", "a", "b"], classes=["c", "a", "b"]), [2, 0, 1, 2]
    )


@pytest.mark.parametrize(
    "y, classes, values",
    [
        pytest.param([0, 5], [0, 1, 2], r"\[5\]", id="above"),
        pytest.param([-1, 0], [0, 1, 2], r"\[-1\]", id="below"),
        pytest.param([0, 1], [0, 2], r"\[1\]", id="between"),
        pytest.param([0, 1], ["0", "1"], r"\[0, 1\]", id="number_among_strings"),
        pytest.param(
            [2, 0, 2],
            np.array(["low", "mid", "high"], dtype=object),
            r"\[0, 2\]",
            id="number_among_objects",
        ),
        pytest.param(
            [None, "low", 1, None],
            np.array(["low", "mid", "high"], dtype=object),
            r"\[None, 1\]",
            id="none_among_objects",
        ),
        pytest.param(
            [[2], [0]],
            np.array(["low", "mid", "high"], dtype=object),
            r"\[0, 2\]",
            id="column_among_objects",
        ),
    ],
)
def test_encode_rejects_unknown(y, classes, values):
    """A label that classes lacks raises instead of taking a neighbor's position."""
    with pytest.raises(ValueError, match=f"y contains values {values} not belonging"):
        _encode(y, classes=classes)


@pytest.mark.parametrize(
    "sample_weight, dtype, expected, expected_dtype",
    [
        pytest.param(None, None, [1.0, 1.0, 1.0], np.float64, id="none"),
        pytest.param(0.5, None, [0.5, 0.5, 0.5], np.float64, id="scalar"),
        pytest.param([1, 2, 3], None, [1.0, 2.0, 3.0], np.float64, id="int_list"),
        pytest.param(
            np.array([1.0, 2.0, 3.0], dtype=np.float32),
            None,
            [1.0, 2.0, 3.0],
            np.float32,
            id="float32",
        ),
        pytest.param(None, np.int64, [1.0, 1.0, 1.0], np.float64, id="int_dtype"),
        pytest.param(
            [1, 2, 3], np.float32, [1.0, 2.0, 3.0], np.float32, id="to_float32"
        ),
    ],
)
def test_check_sample_weight_accepts(sample_weight, dtype, expected, expected_dtype):
    """None, a scalar or one weight per sample give a float array of the weights."""
    weights = _check_sample_weight(sample_weight, np.zeros((3, 2)), dtype=dtype)

    assert weights.dtype == expected_dtype
    assert_array_equal(weights, expected)


@pytest.mark.parametrize(
    "sample_weight, kwargs, match",
    [
        pytest.param([[1.0, 2.0, 3.0]], {}, "got 2D array", id="2d"),
        pytest.param(
            [1.0, 2.0],
            {},
            r"sample_weight.shape == \(2,\), expected \(3,\)!",
            id="short",
        ),
        pytest.param([0.0, 0.0, 0.0], {}, "at least one non-zero", id="all_zero"),
        pytest.param(0, {}, "at least one non-zero", id="zero_scalar"),
        pytest.param(
            [1.0, -1.0, 1.0],
            {"ensure_non_negative": True},
            "Negative values in data passed to `sample_weight`",
            id="negative",
        ),
    ],
)
def test_check_sample_weight_rejects(sample_weight, kwargs, match):
    """Weights of the wrong shape, all zero, or negative when forbidden raise."""
    with pytest.raises(ValueError, match=match):
        _check_sample_weight(sample_weight, np.zeros((3, 2)), **kwargs)


@pytest.mark.parametrize(
    "class_weight, expected",
    [
        (None, [1.0, 1.0, 1.0, 1.0]),
        ("balanced", [2 / 3, 2 / 3, 2 / 3, 2.0]),
        ({10: 0.0, 30: 2.0}, [0.0, 0.0, 0.0, 2.0]),
    ],
)
def test_class_sample_weight_preserves_valid_weights(class_weight, expected):
    """Weights preserve label mapping, balanced weights and individual zeros."""
    classes = np.array([30, 10])
    y_encoded = np.array([1, 1, 1, 0], dtype=np.intp)
    weights = _compute_class_sample_weight(class_weight, classes, y_encoded)

    assert_allclose(weights, expected)
    assert weights.dtype == np.float64


def test_weight_by_class_zero_weight_class():
    """Balanced weights keep a class whose samples all weigh zero at zero."""
    weights = _weight_by_class(
        "balanced",
        np.array([0, 1, 2]),
        np.array([0, 0, 1, 2]),
        np.array([1.0, 1.0, 0.0, 2.0]),
    )

    assert_allclose(weights, [2 / 3, 2 / 3, 0.0, 4 / 3])


@pytest.mark.parametrize(
    "class_weight, classes, expected",
    [
        pytest.param(
            {"low": 1.0, 1: 2.0, "high": 3.0},
            np.array(["low", 1, "high"], dtype=object),
            [3.0, 0.5, 2.0, 4.0],
            id="mixed_types",
        ),
        pytest.param(
            {0.5: 1.0, 1.5: 2.0, 2.5: 3.0},
            np.array([0.5, 1.5, 2.5]),
            [3.0, 0.5, 2.0, 4.0],
            id="floats",
        ),
        pytest.param({0: 3.0}, np.array([0, 1, 2]), [1.0, 1.5, 1.0, 2.0], id="lacking"),
        pytest.param(None, np.array([0, 1, 2]), [1.0, 0.5, 1.0, 2.0], id="none"),
    ],
)
def test_weight_by_class_dict(class_weight, classes, expected):
    """None keeps the weights, and a dict weighs each class by its key or by one."""
    weights = _weight_by_class(
        class_weight, classes, np.array([2, 0, 1, 1]), np.array([1.0, 0.5, 1.0, 2.0])
    )

    assert_array_equal(weights, expected)


@pytest.mark.parametrize(
    "class_weight, sample_weight, match",
    [
        pytest.param(
            {"low": 1.0, "extra": 2.0},
            np.ones(3),
            r"The classes, \[1, 'high'\], are not in class_weight$",
            id="missing_classes",
        ),
        pytest.param(
            {"low": -1.0},
            np.ones(3),
            r"class_weight must be finite and non-negative; got -1.0 for class 'low'.",
            id="negative",
        ),
        pytest.param(
            {"low": "a"},
            np.ones(3),
            r"class_weight must be finite and non-negative; got 'a' for class 'low'.",
            id="not_a_number",
        ),
        pytest.param(
            {"low": 1.0},
            np.array([0.0, 0.0, 0.0]),
            "Sample weights must contain at least one non-zero number.",
            id="all_zero",
        ),
    ],
)
def test_weight_by_class_rejects(class_weight, sample_weight, match):
    """Missing classes, invalid class weights or all weights at zero raise."""
    with pytest.raises(ValueError, match=match):
        _weight_by_class(
            class_weight,
            np.array(["low", 1, "high"], dtype=object),
            np.array([0, 1, 2]),
            sample_weight,
        )
