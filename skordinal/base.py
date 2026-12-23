"""Mixins shared by the ordinal classifiers."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import ClassifierMixin
from sklearn.metrics import mean_absolute_error
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from skordinal.utils.extmath import proba_to_cumproba, repair_cumproba
from skordinal.utils.validation import _encode

__all__ = ["OrdinalClassifierMixin"]


class OrdinalClassifierMixin(ClassifierMixin):
    """Mixin class for all ordinal classifiers in skordinal.

    This mixin defines the following functionality.

    - ``score`` returns the negative mean absolute error between the positions
      of the predicted and true labels in ``classes_``.
    - ``predict_cumproba`` accumulates ``predict_proba`` in the classifiers
      that have it.

    It inherits from ``ClassifierMixin``, so ``is_classifier`` and the
    classifier tags keep working.

    Examples
    --------
    >>> import numpy as np
    >>> from sklearn.base import BaseEstimator
    >>> from skordinal.base import OrdinalClassifierMixin
    >>> # Mixin classes should always be on the left-hand side for a correct MRO
    >>> class MyClassifier(OrdinalClassifierMixin, BaseEstimator):
    ...     def fit(self, X, y):
    ...         self.classes_ = np.unique(y)
    ...         return self
    ...     def predict(self, X):
    ...         return np.full(len(X), self.classes_[1])
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> y = np.array([0, 1, 2, 1])
    >>> MyClassifier().fit(X, y).score(X, y)
    -0.5
    """

    def score(
        self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None
    ) -> float:
        """Return the negative mean absolute error on provided data and labels.

        The error is measured between the positions of the labels in
        ``classes_``, so it does not depend on the label values. Higher is
        better, as the hyper-parameter searches require.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Test samples.

        y : array-like of shape (n_samples,)
            True labels for ``X``.

        sample_weight : array-like of shape (n_samples,), default=None
            Sample weights.

        Returns
        -------
        score : float
            Negative mean absolute error of ``self.predict(X)`` w.r.t. ``y``.

        Raises
        ------
        ValueError
            If ``y`` holds a label that is not in ``classes_``.
        """
        y_true = _encode(y, classes=self.classes_, classes_name="classes_")
        y_pred = _encode(
            self.predict(X),
            classes=self.classes_,
            input_name="y_pred",
            classes_name="classes_",
        )
        return -float(mean_absolute_error(y_true, y_pred, sample_weight=sample_weight))

    @available_if(lambda self: hasattr(self, "predict_proba"))
    def predict_cumproba(self, X: ArrayLike) -> np.ndarray:
        """Predict cumulative class probabilities for X.

        Only available if the classifier has ``predict_proba``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        cumproba : ndarray of shape (n_samples, n_classes - 1)
            Probability that each sample belongs to class ``classes_[k]`` or a
            lower one, in column ``k``.
        """
        return proba_to_cumproba(self.predict_proba(X))


class ThresholdClassifierMixin(OrdinalClassifierMixin):
    """Mixin of the threshold models, which predict from a projection and thresholds.

    A class implements ``_project(X)``, which validates X and returns the
    projection, and sets ``thresholds_`` in ``fit``. The projection has shape
    ``(n_samples,)``, or ``(n_samples, n_classes - 1)`` with non-parallel
    effects. A class whose parameters can give these effects overrides
    ``_check_projection``, which tells from the fitted model, or from the
    parameters before ``fit``, whether there is one projection per sample, as
    ``predict_projection`` needs. Each sample gets the class whose position is
    the number of thresholds that its projection exceeds, so a tie goes to the
    lower class. When non-parallel effects cross, the class may have no
    probability once ``predict_cumproba`` repairs the crossing, but the count
    keeps the absolute error at most the number of thresholds on the wrong
    side. A class whose ``_get_loss`` returns a loss stores it as ``_loss`` in
    ``fit``, and the prediction methods use that loss, so a loss parameter
    changed after ``fit`` takes effect at the next ``fit``. When the loss
    estimates probabilities, it gives ``predict_cumproba`` and
    ``predict_proba``, whose availability ``_get_loss`` decides before
    ``fit``, and a loss with ``decision="mode"`` makes ``predict`` take the
    most probable class instead. Without such a loss, a class may write its
    own ``predict_proba``, which ``predict_cumproba`` accumulates. A
    projection with NaN, which has no class, raises a ``ValueError`` in every
    prediction method.
    """

    _loss: Any = None

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict class labels for samples in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The class whose position is the number of thresholds that the
            projection of each sample exceeds, or the most probable class
            when the loss of the classifier decides by the mode.
        """
        check_is_fitted(self)
        projection = self._validate_projection(self._project(X))

        # Take the most probable class when the loss decides by the mode
        loss = self._loss
        if loss is not None and loss.decision == "mode":
            proba = loss.predict_proba(projection, self.thresholds_)
            return self.classes_[np.argmax(proba, axis=1)]

        # Count the thresholds that each projection exceeds
        exceeded = projection.reshape(len(projection), -1) > self.thresholds_
        return self.classes_[exceeded.sum(axis=1)]

    @available_if(lambda self: self._check_projection())
    def predict_projection(self, X: ArrayLike) -> np.ndarray:
        """Predict the scalar projection for X.

        Only available when the parameters give one projection per sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        projection : ndarray of shape (n_samples,)
            Projection of each sample, on the scale of ``thresholds_``.
        """
        check_is_fitted(self)
        return self._validate_projection(self._project(X))

    @available_if(lambda self: hasattr(self, "predict_proba"))
    def predict_cumproba(self, X: ArrayLike) -> np.ndarray:
        """Predict cumulative class probabilities for X.

        Only available if the classifier has ``predict_proba``.

        With one projection per threshold, the rows that decrease are made
        non-decreasing by isotonic regression, as
        :func:`~skordinal.utils.repair_cumproba` does.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        cumproba : ndarray of shape (n_samples, n_classes - 1)
            Probability that each sample belongs to class ``classes_[k]`` or a
            lower one, in column ``k``.
        """
        # Accumulate predict_proba when no loss gives the probabilities
        if not self._check_proba():
            return super().predict_cumproba(X)

        # Take the cumulative probabilities of the loss at the projection
        check_is_fitted(self)
        projection = self._validate_projection(self._project(X))
        loss = self._loss
        cumproba = loss.predict_cumproba(projection, self.thresholds_)

        # Repair the cumulative probabilities that non-parallel effects cross
        if projection.ndim == 2 and loss.ordered_thresholds:
            return repair_cumproba(cumproba)
        return cumproba

    @available_if(lambda self: self._check_proba())
    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Predict class probabilities for X.

        Only available for the threshold models whose loss gives probabilities.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        proba : ndarray of shape (n_samples, n_classes)
            Probability of each class for each sample, in the order of
            ``classes_``.
        """
        check_is_fitted(self)
        projection = self._validate_projection(self._project(X))
        return self._loss.predict_proba(projection, self.thresholds_)

    def _validate_projection(self, projection):
        """Return the projection, raising a ValueError if it holds NaN."""
        if np.isnan(projection).any():
            raise ValueError(
                "The projection of X contains NaN. The input data may contain large "
                "values and need to be preprocessed."
            )
        return projection

    def _get_loss(self):
        """Return the loss that sets the prediction rule and probabilities, or None."""
        return None

    def _check_projection(self) -> bool:
        """Return whether the parameters give one projection per sample."""
        return True

    def _check_proba(self) -> bool:
        """Return whether the stored loss, else ``_get_loss``, gives probabilities."""
        if self._loss is not None:
            return self._loss.is_probabilistic
        try:
            loss = self._get_loss()
        except ValueError:
            # Let fit raise for an invalid combination of parameters
            return True
        return loss is not None and loss.is_probabilistic
