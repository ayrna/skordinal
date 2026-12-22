"""Tests for the ordinal metrics."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import cohen_kappa_score

from skordinal.metrics import (
    accuracy_off1_score,
    average_mean_absolute_error,
    geometric_mean_score,
    gmsec_score,
    kendalls_tau,
    maximum_mean_absolute_error,
    mean_extreme_sensitivity_score,
    mean_zero_one_error,
    minimum_sensitivity_score,
    ranked_probability_score_loss,
    spearmans_rho,
    weighted_kappa_score,
)

ORDERED_METRICS = [
    accuracy_off1_score,
    average_mean_absolute_error,
    gmsec_score,
    maximum_mean_absolute_error,
    mean_extreme_sensitivity_score,
    weighted_kappa_score,
]

WEIGHTED_METRICS = ORDERED_METRICS + [
    geometric_mean_score,
    mean_zero_one_error,
    minimum_sensitivity_score,
    ranked_probability_score_loss,
]

ALL_METRICS = WEIGHTED_METRICS + [kendalls_tau, spearmans_rho]

PRED_ONLY_CLASS = pytest.mark.filterwarnings(
    "ignore:y_pred contains classes not in y_true:UserWarning"
)


def metric_inputs(fn):
    """Return six true labels and the predicted labels or probabilities fn scores."""
    y_true = np.array([0, 1, 2, 1, 0, 2])
    if fn is ranked_probability_score_loss:
        y_proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])
        return y_true, np.vstack([y_proba, y_proba[::-1]])
    return y_true, np.array([0, 1, 1, 2, 0, 2])


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [0, 1, 0, 1], 0.5, id="binary"),
        pytest.param([0, 0, 2, 1], [0, 2, 0, 1], 1.0, id="far"),
        pytest.param([0, 0, 2, 1, 3], [2, 2, 0, 3, 1], 2.0, id="all_wrong"),
        pytest.param(
            [0, 1, 2, 3, 3],
            [0, 1, 2, 3, 4],
            0.125,
            id="pred_only_class",
            marks=PRED_ONLY_CLASS,
        ),
    ],
)
def test_average_mean_absolute_error_known_values(y_true, y_pred, expected):
    """average_mean_absolute_error averages the rank errors of the true classes."""
    assert_allclose(average_mean_absolute_error(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [0, 1, 0, 1], 0.5, id="binary"),
        pytest.param([0, 0, 2, 1], [0, 2, 0, 1], 2.0, id="far"),
        pytest.param([0, 0, 2, 1, 3], [2, 2, 0, 3, 1], 2.0, id="all_wrong"),
        pytest.param(
            [0, 1, 2, 3, 3],
            [0, 1, 2, 3, 4],
            0.5,
            id="pred_only_class",
            marks=PRED_ONLY_CLASS,
        ),
    ],
)
def test_maximum_mean_absolute_error_known_values(y_true, y_pred, expected):
    """maximum_mean_absolute_error is the largest rank error of the true classes."""
    assert_allclose(maximum_mean_absolute_error(y_true, y_pred), expected)


def test_mean_zero_one_error_known_values():
    """mean_zero_one_error is the fraction of misclassified samples."""
    y_true, y_pred = ["a", "b", "c", "c"], ["a", "c", "c", "b"]
    assert_allclose(mean_zero_one_error(y_true, y_pred), 0.5)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 0], 5 / 6, id="shifted"),
        pytest.param([0, 1, 2, 3, 4], [0, 2, 1, 4, 3], 1.0, id="swapped"),
        pytest.param([1, 2, 3], [1, 2, -5], 2 / 3, id="out_of_scale"),
        pytest.param([1, 2, 3], [0, 1, 2], 1.0, id="one_below"),
    ],
)
def test_accuracy_off1_score_known_values(y_true, y_pred, expected):
    """accuracy_off1_score is the fraction of predictions within one rank."""
    assert_allclose(accuracy_off1_score(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [0, 0, 0, 0], 0.0, id="zero_recall"),
        pytest.param(
            [0, 0, 1, 1], [0, 1, 1, 2], 0.5, id="pred_only_class", marks=PRED_ONLY_CLASS
        ),
        pytest.param(
            ["a", "a", "b", "b"], ["a", "b", "b", "b"], 0.5**0.5, id="strings"
        ),
    ],
)
def test_geometric_mean_score_known_values(y_true, y_pred, expected):
    """geometric_mean_score is the geometric mean of the true class recalls."""
    assert_allclose(geometric_mean_score(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [0, 1, 0, 1], 0.5, id="binary"),
        pytest.param(
            [0, 0, 1, 1], [0, 1, 1, 2], 0.5, id="pred_only_class", marks=PRED_ONLY_CLASS
        ),
    ],
)
def test_gmsec_score_known_values(y_true, y_pred, expected):
    """gmsec_score is the geometric mean of the extreme true class recalls."""
    assert_allclose(gmsec_score(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [0, 1, 0, 1], 0.5, id="binary"),
        pytest.param(
            [0, 0, 1, 1], [0, 1, 1, 2], 0.5, id="pred_only_class", marks=PRED_ONLY_CLASS
        ),
        pytest.param(["a", "a", "b", "b"], ["a", "b", "b", "b"], 0.5, id="strings"),
    ],
)
def test_minimum_sensitivity_score_known_values(y_true, y_pred, expected):
    """minimum_sensitivity_score is the lowest true class recall."""
    assert_allclose(minimum_sensitivity_score(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 0, 1, 1], [1, 1, 1, 1], 0.5, id="constant_pred"),
        pytest.param(
            [0, 0, 1, 1], [0, 1, 1, 2], 0.5, id="pred_only_class", marks=PRED_ONLY_CLASS
        ),
    ],
)
def test_mean_extreme_sensitivity_score_known_values(y_true, y_pred, expected):
    """mean_extreme_sensitivity_score is the mean of the extreme true class recalls."""
    assert_allclose(mean_extreme_sensitivity_score(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 1, 2, 3], [0, 2, 1, 3], 2 / 3, id="swap"),
        pytest.param([0, 1, 2], [2, 1, 0], -1.0, id="reversed"),
        pytest.param([1, 1, 1, 1], [0, 1, 2, 3], 0.0, id="constant"),
    ],
)
def test_kendalls_tau_known_values(y_true, y_pred, expected):
    """kendalls_tau is the tau-b of the labels, or 0.0 for a constant input."""
    assert_allclose(kendalls_tau(y_true, y_pred), expected)


@pytest.mark.parametrize(
    "y_true, y_pred, expected",
    [
        pytest.param([0, 1, 2, 3], [0, 2, 1, 3], 0.8, id="swap"),
        pytest.param([1, 1, 1, 1], [0, 1, 2, 3], 0.0, id="constant"),
    ],
)
def test_spearmans_rho_known_values(y_true, y_pred, expected):
    """spearmans_rho is the correlation of the ranks, or 0.0 for a constant input."""
    assert_allclose(spearmans_rho(y_true, y_pred), expected)


@pytest.mark.parametrize("weights", ["linear", "quadratic"])
@pytest.mark.parametrize(
    "sample_weight",
    [
        pytest.param(None, id="unweighted"),
        pytest.param([0.5, 1.0, 2.0, 0.3, 1.5, 1.0, 0.7, 2.5], id="weighted"),
    ],
)
def test_weighted_kappa_score_matches_sklearn(weights, sample_weight):
    """weighted_kappa_score is cohen_kappa_score with the same weights."""
    y_true = np.array([0, 0, 1, 2, 3, 0, 2, 1])
    y_pred = np.array([0, 1, 1, 2, 3, 0, 1, 3])
    assert_allclose(
        weighted_kappa_score(
            y_true, y_pred, weights=weights, sample_weight=sample_weight
        ),
        cohen_kappa_score(y_true, y_pred, weights=weights, sample_weight=sample_weight),
    )


@pytest.mark.parametrize("replace_undefined_by", [np.nan, 0.0])
def test_weighted_kappa_score_undefined(replace_undefined_by):
    """A single shared class warns and returns replace_undefined_by."""
    with pytest.warns(
        UndefinedMetricWarning, match="`weighted_kappa_score` is undefined"
    ):
        score = weighted_kappa_score(
            [1, 1, 1], [1, 1, 1], replace_undefined_by=replace_undefined_by
        )
    assert_array_equal(score, replace_undefined_by)


@pytest.mark.parametrize(
    "y_true, y_proba, expected",
    [
        pytest.param(
            [5],
            [[0.21, 0.2, 0.11, 0.09, 0.03, 0.05, 0.08, 0.12, 0.11]],
            1.4254,
            id="janitza_model_1",
        ),
        pytest.param(
            [5],
            [[0.02, 0.0, 0.07, 0.09, 0.14, 0.29, 0.24, 0.11, 0.04]],
            0.3199,
            id="janitza_model_2",
        ),
        pytest.param(
            [0],
            [[0.3, 0.3, 0.3]],
            0.65,
            id="unnormalized_row",
            marks=pytest.mark.filterwarnings(
                "ignore:The y_proba values do not sum to one:UserWarning"
            ),
        ),
    ],
)
def test_ranked_probability_score_loss_known_values(y_true, y_proba, expected):
    """ranked_probability_score_loss gives the RPS of known predictions."""
    # The nine-class rows come from Figure 1 of Janitza, Tutz and Boulesteix 2016
    labels = np.arange(len(y_proba[0]))
    assert_allclose(
        ranked_probability_score_loss(y_true, y_proba, labels=labels), expected
    )


@pytest.mark.parametrize(
    "fn, best",
    [
        (accuracy_off1_score, 1.0),
        (average_mean_absolute_error, 0.0),
        (gmsec_score, 1.0),
        (maximum_mean_absolute_error, 0.0),
        (mean_extreme_sensitivity_score, 1.0),
        (weighted_kappa_score, 1.0),
        (geometric_mean_score, 1.0),
        (mean_zero_one_error, 0.0),
        (minimum_sensitivity_score, 1.0),
        (ranked_probability_score_loss, 0.0),
        (kendalls_tau, 1.0),
        (spearmans_rho, 1.0),
    ],
)
def test_metric_perfect_prediction(fn, best):
    """A perfect prediction, one-hot for probabilities, gets the best value."""
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.eye(3)[y_true] if fn is ranked_probability_score_loss else y_true
    assert_allclose(fn(y_true, y_pred), best)


@pytest.mark.parametrize("fn", ALL_METRICS)
def test_metric_returns_python_float(fn):
    """Every metric returns a Python float."""
    assert type(fn(*metric_inputs(fn))) is float


@pytest.mark.parametrize("fn", WEIGHTED_METRICS)
def test_metric_integer_weights_repeat_samples(fn):
    """Integer weights, zero included, score as the samples repeated that often."""
    y_true, y_pred = metric_inputs(fn)
    weight = np.array([1, 3, 0, 1, 4, 2])
    assert_allclose(
        fn(y_true, y_pred, sample_weight=weight),
        fn(np.repeat(y_true, weight), np.repeat(y_pred, weight, axis=0)),
    )


@pytest.mark.parametrize("fn", ALL_METRICS)
def test_metric_rejects_inconsistent_lengths(fn):
    """Every metric rejects true and predicted targets of different lengths."""
    y_true, y_pred = metric_inputs(fn)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        fn(y_true, y_pred[:-1])


@pytest.mark.parametrize(
    "fn",
    [
        average_mean_absolute_error,
        geometric_mean_score,
        gmsec_score,
        maximum_mean_absolute_error,
        mean_extreme_sensitivity_score,
        minimum_sensitivity_score,
    ],
)
def test_metric_warns_pred_only_class(fn):
    """A predicted class without true samples warns."""
    with pytest.warns(UserWarning, match="y_pred contains classes not in y_true"):
        fn([0, 0, 1, 1], [0, 1, 1, 2])


@pytest.mark.parametrize("fn", ORDERED_METRICS)
@pytest.mark.parametrize(
    "classes, labels",
    [
        pytest.param([-7, 0, 10, 35], None, id="gapped_numbers"),
        pytest.param(
            ["low", "mid", "high", "top"], ["low", "mid", "high", "top"], id="strings"
        ),
        pytest.param(
            ["low", "mid", "high", "top"],
            ["low", "mid", "between", "high", "top"],
            id="class_only_in_labels",
        ),
    ],
)
def test_ordered_metric_scores_ranks(fn, classes, labels):
    """Labels score as their ranks in labels, else as those of the sorted labels."""
    ranks_true = np.array([0, 1, 2, 3, 1, 0, 3])
    ranks_pred = np.array([0, 2, 2, 1, 1, 3, 3])
    classes = np.array(classes)

    # Score the position of each label in the whole scale, a gap included
    scale = list(classes if labels is None else labels)
    positions = np.array([scale.index(label) for label in classes])
    assert_allclose(
        fn(classes[ranks_true], classes[ranks_pred], labels=labels),
        fn(
            positions[ranks_true],
            positions[ranks_pred],
            labels=np.arange(len(scale)),
        ),
    )
