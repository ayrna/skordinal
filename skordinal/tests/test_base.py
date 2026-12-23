"""Tests for the mixins of skordinal.base."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit
from sklearn.base import BaseEstimator

from skordinal._loss import AllThresholdLoss, HalfCumulativeLoss
from skordinal.base import OrdinalClassifierMixin, ThresholdClassifierMixin


class _LabelClassifier(OrdinalClassifierMixin, BaseEstimator):
    """Classifier without probabilities that predicts its last class."""

    def fit(self, X, y):
        """Store the classes of y."""
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        """Return the last class for every sample."""
        return np.full(len(X), self.classes_[-1])


class _LinearThresholdClassifier(ThresholdClassifierMixin, BaseEstimator):
    """Threshold model with the coefficients, thresholds and loss it is given."""

    def __init__(self, coef, thresholds, loss=None):
        """Keep the coefficients, the thresholds and the loss of the model."""
        self.coef = coef
        self.thresholds = thresholds
        self.loss = loss

    def fit(self, X, y):
        """Store the classes of y and the given coefficients, thresholds and loss."""
        self.classes_ = np.unique(y)
        self.coef_ = np.asarray(self.coef, dtype=np.float64)
        self.thresholds_ = np.asarray(self.thresholds, dtype=np.float64)
        self._loss = self._get_loss()
        return self

    def _project(self, X):
        """Return X @ coef_."""
        return np.asarray(X, dtype=np.float64) @ self.coef_

    def _get_loss(self):
        """Return the loss parameter."""
        return self.loss


class _FreeThresholdClassifier(_LinearThresholdClassifier):
    """Threshold model with a column of coefficients, so a projection, per threshold."""

    def _check_projection(self):
        """Return False, since a sample has one projection per threshold."""
        return False


class _ProbaThresholdClassifier(_LinearThresholdClassifier):
    """Threshold model without a loss whose own predict_proba is fixed."""

    def predict_proba(self, X):
        """Return the probabilities 0.2, 0.5 and 0.3 for every sample."""
        return np.tile([0.2, 0.5, 0.3], (len(X), 1))


@pytest.mark.parametrize("labels", ["positions", "spread"])
@pytest.mark.parametrize(
    "sample_weight, expected",
    [
        pytest.param(None, -2 / 3, id="unweighted"),
        pytest.param(np.r_[np.ones(8), 4.0], -1.0, id="weighted"),
    ],
)
def test_score_negative_mae_on_positions(X, y, labels, sample_weight, expected):
    """score is minus the mean absolute error between class positions."""
    # Miss four samples by one position and the last by two
    y_fit = y if labels == "positions" else np.array([3, 7, 20])[y]
    model = _LinearThresholdClassifier([1.0, 0.0], [3.95, 4.05]).fit(X, y_fit)
    assert_array_equal(model.predict(X), model.classes_[[0, 0, 0, 0, 0, 0, 1, 2, 0]])

    # Divide the errors by 9 samples, or by a weight of 12 when the last weighs 4
    assert_allclose(model.score(X, y_fit, sample_weight=sample_weight), expected)


def test_score_unsorted_classes():
    """score measures positions in the order of classes_, which need not be sorted."""
    model = _LabelClassifier()
    model.classes_ = np.array(["low", "mid", "high"])
    y = np.array(["low", "low", "mid", "high"])

    # Sorted positions would give -1.0, and an unsorted search of the predictions -0.75
    assert_allclose(model.score(np.zeros((4, 1)), y), -1.25)


def test_score_rejects_labels_outside_classes():
    """A label of y that is not in classes_ raises ValueError."""
    X, y = np.zeros((4, 1)), np.array([0, 1, 2, 1])
    model = _LabelClassifier().fit(X, y)

    with pytest.raises(ValueError, match=r"values \[5\] not belonging to classes_"):
        model.score(X, np.array([0, 1, 5, 1]))


def test_predict_cumproba_needs_predict_proba():
    """A classifier without predict_proba has no predict_cumproba."""
    model = _LabelClassifier().fit(np.zeros((3, 1)), np.array([0, 1, 2]))

    assert not hasattr(model, "predict_cumproba")


def test_threshold_mixin_loss_probabilities(X, y):
    """The loss turns the projection and thresholds_ into the probabilities."""
    # Fix the coefficients and thresholds, with the logistic margin of the loss
    model = _LinearThresholdClassifier([1.0, -0.5], [0.0, 2.0], AllThresholdLoss())
    model.fit(X, y)

    # Apply the logistic function to each threshold minus the projection
    cumproba = expit(np.array([0.0, 2.0]) - (X @ np.array([1.0, -0.5]))[:, np.newaxis])
    assert_allclose(model.predict_cumproba(X), cumproba)

    # Difference them with 0 before the first threshold and 1 after the last
    proba = np.diff(cumproba, axis=1, prepend=0.0, append=1.0)
    assert_allclose(model.predict_proba(X), proba)


def test_threshold_mixin_no_loss_no_proba():
    """Without a loss there is neither predict_proba nor predict_cumproba."""
    model = _LinearThresholdClassifier([1.0], [0.0, 1.0])

    assert not hasattr(model, "predict_proba")
    assert not hasattr(model, "predict_cumproba")


def test_threshold_mixin_accumulates_own_proba():
    """Without a loss, predict_cumproba accumulates the predict_proba of the class."""
    X = np.zeros((3, 1))
    model = _ProbaThresholdClassifier([1.0], [0.0, 1.0]).fit(X, [0, 1, 2])

    assert_allclose(model.predict_cumproba(X), np.tile([0.2, 0.7], (3, 1)))


def test_threshold_mixin_ties_lower_class():
    """Ties go to the lower class, and infinite projections to the extreme classes."""
    X = np.array([[-np.inf], [0.0], [1.0], [1.5], [np.inf]])

    # Repeat the last threshold, which leaves no projection for the class between
    model = _LinearThresholdClassifier([1.0], [0.0, 1.0, 1.0]).fit(X[1:], [0, 1, 2, 3])

    assert_array_equal(model.predict(X), [0, 0, 1, 3, 3])


@pytest.mark.parametrize(
    "method", ["predict", "predict_projection", "predict_cumproba", "predict_proba"]
)
def test_threshold_mixin_nan_projection_raises(method):
    """A projection with NaN makes the prediction methods raise ValueError."""
    model = _LinearThresholdClassifier([1.0], [0.0, 1.0], AllThresholdLoss())
    model.fit(np.array([[-1.0], [0.5], [2.0]]), [0, 1, 2])

    with pytest.raises(ValueError, match="projection of X contains NaN"):
        getattr(model, method)(np.array([[np.nan], [0.5]]))


def test_threshold_mixin_counts_free_projections():
    """predict counts the thresholds that their own projections exceed."""
    # Project each sample to its two features, one for each threshold
    X = np.array([[-1.0, 0.0], [0.5, 1.0], [0.5, 1.5], [-0.5, 1.5]])
    model = _FreeThresholdClassifier(np.eye(2), [0.0, 1.0]).fit(X, [0, 1, 2, 1])

    # A tie goes to the lower class and the last sample exceeds only the threshold above
    assert_array_equal(model.predict(X), [0, 1, 2, 1])


@pytest.mark.parametrize("loss", [AllThresholdLoss(), HalfCumulativeLoss()])
def test_threshold_mixin_repairs_crossed_cumproba(loss):
    """Cumulative probabilities that free projections cross are pooled by their mean."""
    # Cross the margins of the first sample, 1 and -2, and no others
    X = np.array([[-1.0, 3.0], [1.0, 0.0], [0.0, 0.0]])
    model = _FreeThresholdClassifier(np.eye(2), [0.0, 1.0], loss).fit(X, [0, 1, 2])
    pooled = (expit(1.0) + expit(-2.0)) / 2
    cumproba = np.array([[pooled, pooled], expit([-1.0, 1.0]), expit([0.0, 1.0])])

    assert_allclose(model.predict_cumproba(X), cumproba)
    assert_allclose(
        model.predict_proba(X), np.diff(cumproba, axis=1, prepend=0.0, append=1.0)
    )


def test_threshold_mixin_free_projections_hidden():
    """predict_projection exists only when there is one projection per sample."""
    shared = _LinearThresholdClassifier([1.0], [0.0, 1.0])
    free = _FreeThresholdClassifier(np.ones((1, 2)), [0.0, 1.0])

    assert hasattr(shared, "predict_projection")
    assert not hasattr(free, "predict_projection")
