"""Tests for target-based dataset imbalance metrics."""

import numpy as np
import pandas as pd
import pytest

from skordinal.datasets import (
    average_imbalance_ratio,
    load_dataset,
    maximum_imbalance_ratio,
)

IMBALANCE_RATIOS = [average_imbalance_ratio, maximum_imbalance_ratio]


def test_imbalance_metrics_from_target_counts():
    """AIR and MIR are computed from class frequencies in a target vector."""
    y = np.array([0, 0, 0, 0, 1, 1, 2])

    # Counts [4, 2, 1] yield class IRs [3/8, 5/4, 3]: AIR is their mean,
    # (3/8 + 5/4 + 3) / 3 = 37/24. MIR is 4 / 1 = 4.
    assert average_imbalance_ratio(y) == pytest.approx(37 / 24)
    assert maximum_imbalance_ratio(y) == pytest.approx(4)


def test_imbalance_metrics_support_string_labels():
    """Class labels need not be numeric or ordinally ordered."""
    y = ["small", "small", "large", "large"]

    # With two balanced classes, both class IRs are 1.
    assert average_imbalance_ratio(y) == pytest.approx(1)
    assert maximum_imbalance_ratio(y) == pytest.approx(1)


def test_imbalance_metrics_accept_target_from_load_dataset():
    """The loader's target can be passed directly to each metric."""
    target = load_dataset("balance_scale").target
    # Balance Scale has class counts [288, 49, 288] (left, balanced, right).
    # Derive expected AIR/MIR independently from those documented frequencies.
    counts = np.array([288, 49, 288])
    class_irs = (counts.sum() - counts) / ((len(counts) - 1) * counts)

    assert average_imbalance_ratio(target) == pytest.approx(class_irs.mean())
    assert maximum_imbalance_ratio(target) == pytest.approx(counts.max() / counts.min())


def test_single_class_target_raises_value_error():
    """At least two classes are required to compute imbalance ratios."""
    with pytest.raises(ValueError, match="at least two distinct classes"):
        average_imbalance_ratio([1, 1, 1])


def test_multidimensional_target_raises_value_error():
    """Targets must be one-dimensional class labels, not one-hot matrices."""
    with pytest.raises(ValueError, match="one-dimensional"):
        maximum_imbalance_ratio([[1, 0], [0, 1]])


def test_target_parameter_is_validated():
    """Public functions reject values that are not array-like targets."""
    with pytest.raises(ValueError, match="array-like"):
        average_imbalance_ratio(None)


@pytest.mark.parametrize(
    "y, match",
    [
        pytest.param(np.array(0), "one-dimensional", id="zero-dimensional"),
        pytest.param({0, 1}, "one-dimensional", id="set"),
        pytest.param({0: 1, 1: 2}, "one-dimensional", id="dict"),
        pytest.param([], "at least two distinct classes", id="empty"),
    ],
)
@pytest.mark.parametrize("fn", IMBALANCE_RATIOS)
def test_imbalance_ratio_invalid_target(fn, y, match):
    """A target without two classes or with a wrong shape raises ValueError."""
    with pytest.raises(ValueError, match=match):
        fn(y)


@pytest.mark.parametrize(
    "y",
    [
        pytest.param(np.array([0, "a", 0], dtype=object), id="mixed-types"),
        pytest.param([0, None, 1], id="none"),
        pytest.param(pd.Series(["a", "b", pd.NA], dtype="string"), id="pandas-na"),
        pytest.param([0, 1, pd.NA], id="pandas-na-list"),
    ],
)
@pytest.mark.parametrize("fn", IMBALANCE_RATIOS)
def test_imbalance_ratio_unorderable_or_missing_labels(fn, y):
    """Labels that cannot be compared or are missing raise ValueError."""
    with pytest.raises(ValueError, match="comparable class labels"):
        fn(y)
