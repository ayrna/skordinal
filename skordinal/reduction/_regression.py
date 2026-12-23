"""Regressor-based meta-estimator for ordinal classification."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    MetaEstimatorMixin,
    _fit_context,
    clone,
    is_regressor,
)
from sklearn.svm import SVR
from sklearn.utils._param_validation import HasMethods
from sklearn.utils.validation import check_is_fitted

from skordinal.utils.validation import _validate_reduction_data, check_ordinal_targets


class RegressionClassifier(MetaEstimatorMixin, ClassifierMixin, BaseEstimator):
    """Regressor-based meta-estimator for ordinal classification.

    Wraps any scikit-learn regressor and adapts it for ordinal classification
    by training on the zero-based rank encoding of the labels and rounding each
    continuous prediction to the nearest rank, breaking ties toward the lower
    class. The default base estimator is an SVR.

    Parameters
    ----------
    estimator : regressor instance or None, default=None
        Base regressor. Must implement ``fit`` and ``predict``. If ``None``,
        an SVR with default hyperparameters is used.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels for each output.

    thresholds_ : ndarray of shape (n_classes - 1,)
        Ordered thresholds partitioning the projection into class regions,
        at the midpoints between consecutive ranks (``0.5, 1.5, ...``).
        Determined by ``n_classes`` alone, not learned from the data.

    estimator_ : regressor instance
        Fitted clone of the base estimator.

    n_features_in_ : int
        Number of features seen during fit.

    feature_names_in_ : ndarray of shape (`n_features_in_`,)
        Names of features seen during fit. Defined only when X has feature
        names that are all strings.

    Notes
    -----
    The regressor is trained on the rank encoding of the labels, not their
    raw values, so gaps between label values (e.g. ``[1, 3, 7]``) do not
    bias it toward larger numeric gaps.

    References
    ----------
    .. [1] P. A. Gutiérrez, M. Pérez-Ortiz, J. Sánchez-Monedero,
       F. Fernández-Navarro, and C. Hervás-Martínez, "Ordinal Regression
       Methods: Survey and Experimental Study", IEEE Transactions on
       Knowledge and Data Engineering, vol. 28, no. 1, pp. 127-146, 2016,
       https://doi.org/10.1109/TKDE.2015.2457911

    """

    _parameter_constraints: dict = {
        "estimator": [HasMethods(["fit", "predict"]), None],
    }

    def __init__(self, estimator=None) -> None:
        self.estimator = estimator

    @_fit_context(prefer_skip_nested_validation=True)
    def fit(self, X: ArrayLike, y: ArrayLike) -> RegressionClassifier:
        """Fit the wrapped regressor to ``(X, y)``.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        y : array-like of shape (n_samples,)
            The target values.

        Returns
        -------
        self : object
            Fitted estimator.

        Raises
        ------
        ValueError
            If the resolved base estimator is not a regressor.

        """
        X, y = _validate_reduction_data(
            self, X, y, accept_sparse=False, ensure_2d=True, dtype=None
        )

        self.classes_, y_enc = check_ordinal_targets(y)

        base = self.estimator if self.estimator is not None else SVR()

        if not is_regressor(base):
            raise ValueError(
                f"estimator must be a regressor; got {type(base).__name__}"
            )

        self.estimator_ = clone(base)
        self.estimator_.fit(X, y_enc)

        # nearest-rank rounding puts the boundaries at the rank midpoints
        self.thresholds_ = np.arange(self.classes_.size - 1, dtype=np.float64) + 0.5

        return self

    def predict(self, X: ArrayLike) -> np.ndarray:
        """Predict ordinal class labels by rounding regressor outputs.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted classes.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.

        ValueError
            If the wrapped regressor returns a NaN prediction.
        """
        check_is_fitted(self)
        X = _validate_reduction_data(self, X, reset=False, ensure_2d=True, dtype=None)

        y_cont = self._project(X)

        # Clip so unbounded output maps to the nearest extreme class
        max_rank = self.classes_.size - 1
        y_cont = np.clip(y_cont, 0.0, max_rank)

        ranks = np.arange(self.classes_.size, dtype=float)
        idx = np.abs(y_cont[:, None] - ranks[None, :]).argmin(axis=1)
        return self.classes_[idx]

    def _project(self, X: np.ndarray) -> np.ndarray:
        """Compute the raw regressor output on pre-validated X."""
        y_cont = self.estimator_.predict(X)

        if np.isnan(y_cont).any():
            raise ValueError(
                "The wrapped regressor returned NaN predictions. "
                "RegressionClassifier cannot map NaN to a rank."
            )

        return y_cont

    def predict_projection(self, X: ArrayLike) -> np.ndarray:
        """Return the raw latent projection for each sample.

        The wrapped regressor's continuous output on the zero-based rank
        scale is the raw latent projection (ordinal-axis score) that
        ``predict`` discretises by rounding to the nearest rank.  It is
        returned **unclipped**, so values outside ``[0, n_classes - 1]``
        are visible here even though ``predict`` folds them into the
        extreme classes.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input data.

        Returns
        -------
        projection : ndarray of shape (n_samples,)
            Raw regressor output for each sample.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted yet.

        ValueError
            If the wrapped regressor returns a NaN prediction.
        """
        check_is_fitted(self)
        X = _validate_reduction_data(self, X, reset=False, ensure_2d=True, dtype=None)
        return self._project(X)
