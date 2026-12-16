"""Tests for the public scorer API."""

import inspect

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.utils._param_validation import InvalidParameterError

from skordinal.metrics import (
    accuracy_off1_score,
    accuracy_score,
    average_mean_absolute_error,
    geometric_mean_score,
    get_ordinal_scorer,
    get_ordinal_scorer_names,
    gmsec_score,
    kendalls_tau,
    maximum_mean_absolute_error,
    mean_absolute_error,
    mean_extreme_sensitivity_score,
    mean_zero_one_error,
    minimum_sensitivity_score,
    spearmans_rho,
    weighted_kappa_score,
)

_EXPECTED_SCORERS = [
    ("neg_average_mean_absolute_error", average_mean_absolute_error, -1),
    ("neg_maximum_mean_absolute_error", maximum_mean_absolute_error, -1),
    ("neg_mean_absolute_error", mean_absolute_error, -1),
    ("neg_mean_zero_one_error", mean_zero_one_error, -1),
    ("accuracy_off1_score", accuracy_off1_score, 1),
    ("accuracy_score", accuracy_score, 1),
    ("geometric_mean_score", geometric_mean_score, 1),
    ("gmsec", gmsec_score, 1),
    ("kendalls_tau", kendalls_tau, 1),
    ("mean_extreme_sensitivity", mean_extreme_sensitivity_score, 1),
    ("minimum_sensitivity", minimum_sensitivity_score, 1),
    ("spearmans_rho", spearmans_rho, 1),
    ("weighted_kappa", weighted_kappa_score, 1),
]

_LOSS_METRIC_FNS = {
    average_mean_absolute_error,
    maximum_mean_absolute_error,
    mean_absolute_error,
    mean_zero_one_error,
}


@pytest.mark.parametrize(
    "name, metric_fn, sign",
    _EXPECTED_SCORERS,
    ids=[entry[0] for entry in _EXPECTED_SCORERS],
)
def test_registered_scorer_contract(name, metric_fn, sign):
    """Each scorer wraps its metric, and only a loss is negated."""
    scorer = get_ordinal_scorer(name)
    assert scorer._score_func is metric_fn
    assert scorer._sign == sign
    assert (metric_fn in _LOSS_METRIC_FNS) == name.startswith("neg_")


def test_scorer_names_match_expected():
    """Names are exactly the pinned contract, sorted, in a fresh list."""
    names = get_ordinal_scorer_names()
    assert names == sorted(entry[0] for entry in _EXPECTED_SCORERS)
    assert get_ordinal_scorer_names() is not names


def test_get_ordinal_scorer_returns_fresh_copy():
    """Mutating a returned scorer does not affect subsequent lookups."""
    first = get_ordinal_scorer("neg_mean_absolute_error")
    assert get_ordinal_scorer("neg_mean_absolute_error") is not first
    first._kwargs["sample_weight"] = None
    assert "sample_weight" not in get_ordinal_scorer("neg_mean_absolute_error")._kwargs


@pytest.mark.parametrize(
    "name, labels",
    [
        ("neg_mean_absolute_error", [0, 1, 2]),
        ("accuracy_score", [0, 1, 2]),
    ],
    ids=["loss", "utility"],
)
def test_scorer_drives_gridsearchcv(name, labels):
    """Every scorer shape works in GridSearchCV with the sign its name implies."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((60, 4))
    y = np.repeat(np.array(labels), 60 // len(labels))

    gs = GridSearchCV(
        LogisticRegression(max_iter=500),
        param_grid={"C": [0.1, 1.0]},
        scoring=get_ordinal_scorer(name),
        cv=StratifiedKFold(n_splits=3),
    ).fit(X, y)

    if name.startswith("neg_"):
        assert gs.best_score_ <= 0
    else:
        assert gs.best_score_ >= 0


def test_get_ordinal_scorer_passes_through_callable_and_none():
    """A callable is returned as is and None returns None, as in sklearn."""

    def scorer(estimator, X, y):
        return 0.0

    assert get_ordinal_scorer(scorer) is scorer
    assert get_ordinal_scorer(None) is None


@pytest.mark.parametrize(
    "name, exception, match",
    [
        (123, InvalidParameterError, "must be an instance of"),
        ("roc_auc", ValueError, "roc_auc"),
        ("mean_absolute_error", ValueError, "neg_mean_absolute_error"),
    ],
    ids=["wrong_type", "unknown_name", "unnegated_loss"],
)
def test_get_ordinal_scorer_rejects(name, exception, match):
    """Bad input raises, and a bare loss name points at its neg_ form."""
    with pytest.raises(exception, match=match):
        get_ordinal_scorer(name)


def test_whitespace_stripped():
    """Leading and trailing whitespace in the name is ignored."""
    assert get_ordinal_scorer("  neg_mean_absolute_error  ")._sign == -1


class _FixedPredictions(ClassifierMixin, BaseEstimator):
    """Fitted classifier that returns fixed predictions."""

    def __init__(self, predictions):
        self.predictions = predictions
        self.classes_ = np.unique(predictions)

    def predict(self, X):
        return self.predictions


def test_get_ordinal_scorer_labels_name_the_full_scale():
    """A fold without the middle class is scored on the full ordinal scale."""
    y_true = np.array([0, 0, 1, 3, 4, 4])
    y_pred = np.array([0, 0, 3, 3, 4, 4])  # the class 1 sample is two ranks off
    model = _FixedPredictions(y_pred)
    X = np.zeros((y_true.size, 1))

    default = get_ordinal_scorer("accuracy_off1_score")
    scaled = get_ordinal_scorer("accuracy_off1_score", labels=[0, 1, 2, 3, 4])

    assert default(model, X, y_true) == accuracy_off1_score(y_true, y_pred)
    assert default(model, X, y_true) == 1.0
    assert scaled(model, X, y_true) == accuracy_off1_score(
        y_true, y_pred, labels=[0, 1, 2, 3, 4]
    )
    assert scaled(model, X, y_true) == pytest.approx(5 / 6)


@pytest.mark.parametrize("name, metric_fn, sign", _EXPECTED_SCORERS)
def test_get_ordinal_scorer_labels_keep_the_contract(name, metric_fn, sign):
    """Labels reach only the metrics that accept them and keep the sign."""
    scorer = get_ordinal_scorer(name, labels=[0, 1, 2])
    assert scorer._score_func is metric_fn
    assert scorer._sign == sign
    takes_labels = "labels" in inspect.signature(metric_fn).parameters
    assert ("labels" in scorer._kwargs) is takes_labels
    assert "labels" not in get_ordinal_scorer(name)._kwargs


def test_get_ordinal_scorer_labels_leave_callable_and_none_unchanged():
    def custom(estimator, X, y):
        return 0.0

    assert get_ordinal_scorer(custom, labels=[0, 1]) is custom
    assert get_ordinal_scorer(None, labels=[0, 1]) is None
