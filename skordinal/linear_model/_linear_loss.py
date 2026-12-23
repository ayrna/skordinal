"""Loss functions for linear models with raw_prediction = X @ coef and thresholds."""

import numpy as np

from skordinal.utils.extmath import (
    _floor_gaps,
    _params_to_thresholds,
    _thresholds_grad,
    _thresholds_to_params,
)


class LinearModelLoss:
    """General class for loss functions with raw_prediction = X @ coef and thresholds.

    It is scikit-learn's ``LinearModelLoss`` for the threshold models, whose
    intercepts are the thresholds of the loss. The loss is the average of per
    sample losses and includes a term for L2 regularization::

        loss = 1 / s_sum * sum_i s_i loss(y_i, X_i @ weights.T, thresholds)
               + 1/2 * l2_reg_strength * ||w||_2^2

    with sample weights s_i=1 if sample_weight=None, s_sum=sum_i s_i, weights
    as in ``coef_`` and w the free coefficients.

    Conventions that differ from scikit-learn's class.

    - ``coef`` is always 1-D, of length ``n_dof``, the number of free
      coefficients plus ``n_thresholds``. It holds w, the entries of ``coef_``
      by rows with each parallel column once, followed by the thresholds, or by
      the parameters of ``_params_to_thresholds`` if ``reparametrize``.
    - The loss is ``np.inf``, with a zero gradient, where it or its gradient is
      undefined or overflows. The likelihood of the cumulative family is
      undefined where non-parallel effects leave no probability to the class of
      a sample, an exponential margin overflows on long steps, and the gradient
      overflows on features near the largest float.
    - ``init_zero_coef`` takes the thresholds to start at instead of a dtype.
    - ``gradient_hessian`` returns the exact Hessian without a warning flag,
      and only in the thresholds, so it rejects ``reparametrize``.
    - Only the methods and arguments that the linear models use are kept.

    Parameters
    ----------
    base_loss : instance of class BaseLoss from skordinal._loss.
        The loss of the threshold model.

    n_thresholds : int
        The number of thresholds, ``n_classes - 1``.

    nonparallel : None or ndarray of shape (n_features,) of bool, default=None
        Mask of the features with one coefficient per threshold. ``None`` gives
        every feature one coefficient and ``raw_prediction`` one column.

    reparametrize : bool, default=False
        Whether ``coef`` ends in the parameters of ``_params_to_thresholds``,
        which keep the thresholds ordered, instead of the thresholds.
    """

    def __init__(self, base_loss, n_thresholds, nonparallel=None, reparametrize=False):
        self.base_loss = base_loss
        self.n_thresholds = n_thresholds
        self.nonparallel = nonparallel
        self.reparametrize = reparametrize
        self._index = None
        if nonparallel is not None:
            # Rows after the first repeat the parameters of the parallel columns
            free = np.ones((n_thresholds, len(nonparallel)), dtype=bool)
            free[1:, ~nonparallel] = False
            self._index = np.zeros(free.shape, dtype=np.intp)
            self._index[free] = np.arange(np.count_nonzero(free))
            self._index[1:, ~nonparallel] = self._index[0, ~nonparallel]

    def init_zero_coef(self, X, thresholds):
        """Allocate coef of correct shape with zeros and the given thresholds.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training data.

        thresholds : ndarray of shape (n_thresholds,)
            Thresholds to start at. If ``reparametrize``, every gap below 1e-4
            is raised to 1e-4, which separates ties, since a tie has no
            gradient in its parameter.

        Returns
        -------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.
        """
        n_coef = X.shape[1] if self._index is None else self._index.max() + 1
        if self.reparametrize:
            thresholds = _thresholds_to_params(_floor_gaps(thresholds))
        return np.concatenate([np.zeros(n_coef), thresholds])

    def weight_thresholds(self, coef):
        """Helper function to get coefficients and thresholds.

        Parameters
        ----------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.

        Returns
        -------
        weights : ndarray of shape (n_features,) or (n_thresholds, n_features)
            Coefficients without the thresholds, as in ``coef_``.

        thresholds : ndarray of shape (n_thresholds,)
            Thresholds, from their parameters if ``reparametrize``.
        """
        n_coef = len(coef) - self.n_thresholds
        weights = coef[:n_coef] if self._index is None else coef[:n_coef][self._index]
        thresholds = coef[n_coef:]
        if self.reparametrize:
            thresholds = _params_to_thresholds(thresholds)
        return weights, thresholds

    def weight_thresholds_raw(self, coef, X):
        """Helper function to get coefficients, thresholds and raw_prediction.

        Parameters
        ----------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.

        X : ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        weights : ndarray of shape (n_features,) or (n_thresholds, n_features)
            Coefficients without the thresholds, as in ``coef_``.

        thresholds : ndarray of shape (n_thresholds,)
            Thresholds, from their parameters if ``reparametrize``.

        raw_prediction : ndarray of shape (n_samples,) or \
                (n_samples, n_thresholds)
            The projection of the samples, one column per threshold with
            non-parallel effects.
        """
        weights, thresholds = self.weight_thresholds(coef)
        return weights, thresholds, X @ weights.T

    def loss_gradient(self, coef, X, y, sample_weight=None, l2_reg_strength=0.0):
        """Computes the sum of loss and gradient w.r.t. coef.

        Parameters
        ----------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.

        X : ndarray of shape (n_samples, n_features)
            Training data.

        y : ndarray of shape (n_samples,)
            Observed, true target values, as class indices.

        sample_weight : None or ndarray of shape (n_samples,), default=None
            Sample weights.

        l2_reg_strength : float, default=0.0
            L2 regularization strength.

        Returns
        -------
        loss : float
            Weighted average of losses per sample, plus penalty.

        gradient : ndarray of shape (n_dof,)
            The gradient of the loss.
        """
        n_coef = len(coef) - self.n_thresholds
        sw_sum = len(y) if sample_weight is None else sample_weight.sum()
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            _, thresholds, raw_prediction = self.weight_thresholds_raw(coef, X)
            loss, grad_raw, grad_thresholds = self.base_loss.loss_gradient(
                y, raw_prediction, thresholds, sample_weight
            )
            loss = float(loss.sum() / sw_sum)
            if l2_reg_strength > 0:
                loss += float(0.5 * l2_reg_strength * (coef[:n_coef] @ coef[:n_coef]))
            if not np.isfinite(loss):
                return np.inf, np.zeros_like(coef)
            grad = self._coef_gradient(coef, X, grad_raw, grad_thresholds) / sw_sum
            grad[:n_coef] += l2_reg_strength * coef[:n_coef]
        if not np.isfinite(grad).all():
            return np.inf, np.zeros_like(coef)
        return loss, grad

    def gradient_hessian(self, coef, X, y, sample_weight=None, l2_reg_strength=0.0):
        """Computes gradient and hessian w.r.t. coef.

        Parameters
        ----------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.

        X : ndarray of shape (n_samples, n_features)
            Training data.

        y : ndarray of shape (n_samples,)
            Observed, true target values, as class indices.

        sample_weight : None or ndarray of shape (n_samples,), default=None
            Sample weights.

        l2_reg_strength : float, default=0.0
            L2 regularization strength.

        Returns
        -------
        gradient : ndarray of shape (n_dof,)
            The gradient of the loss.

        hessian : ndarray of shape (n_dof, n_dof)
            Hessian matrix.

        Raises
        ------
        ValueError
            If ``reparametrize``, since ``coef`` must end in the thresholds.
        """
        # Reject the parameters of the thresholds, which only the solvers use
        if self.reparametrize:
            raise ValueError(
                "reparametrize must be False in gradient_hessian; got True."
            )

        # Evaluate the curvature along each threshold alone
        n_dof = len(coef)
        n_coef = n_dof - self.n_thresholds
        _, thresholds, raw_prediction = self.weight_thresholds_raw(coef, X)
        sw_sum = len(y) if sample_weight is None else sample_weight.sum()
        grad_raw, grad_thresholds, hessp = self.base_loss.gradient_hessian_product(
            y, raw_prediction, thresholds, sample_weight
        )
        still = np.zeros(raw_prediction.shape)
        products = [hessp(still, unit) for unit in np.eye(self.n_thresholds)]
        cross = np.stack([product[0] for product in products], axis=-1)

        # Chain each margin through its coefficients, which move it by minus a feature
        hess = np.zeros((n_dof, n_dof))
        if self._index is None:
            # Move the shared projection whole, since its parts in the margins cancel
            curvature = hessp(np.ones(len(y)), np.zeros(self.n_thresholds))[0]
            hess[:n_coef, :n_coef] = X.T @ (curvature[:, None] * X)
            hess[:n_coef, n_coef:] = X.T @ cross
        else:
            for k, rows in enumerate(self._index):
                hess[rows, n_coef:] += X.T @ cross[:, k]
                for m in range(k, self.n_thresholds):
                    if cross[:, k, m].any():
                        gram = X.T @ (cross[:, k, m, None] * X)
                        hess[np.ix_(rows, self._index[m])] -= gram
                        if m > k:
                            hess[np.ix_(self._index[m], rows)] -= gram.T
        hess[n_coef:, :n_coef] = hess[:n_coef, n_coef:].T
        hess[n_coef:, n_coef:] = np.column_stack([product[1] for product in products])

        # Average over the weights and add the penalty
        grad = self._coef_gradient(coef, X, grad_raw, grad_thresholds) / sw_sum
        grad[:n_coef] += l2_reg_strength * coef[:n_coef]
        hess /= sw_sum
        hess[np.arange(n_coef), np.arange(n_coef)] += l2_reg_strength
        return grad, hess

    def gradient_hessian_product(
        self, coef, X, y, sample_weight=None, l2_reg_strength=0.0
    ):
        """Computes gradient and hessp (hessian product function) w.r.t. coef.

        Parameters
        ----------
        coef : ndarray of shape (n_dof,)
            Coefficients of a linear model.

        X : ndarray of shape (n_samples, n_features)
            Training data.

        y : ndarray of shape (n_samples,)
            Observed, true target values, as class indices.

        sample_weight : None or ndarray of shape (n_samples,), default=None
            Sample weights.

        l2_reg_strength : float, default=0.0
            L2 regularization strength.

        Returns
        -------
        gradient : ndarray of shape (n_dof,)
            The gradient of the loss.

        hessp : callable
            Function that takes in a vector input of shape of gradient and
            returns matrix-vector product with hessian.
        """
        n_coef = len(coef) - self.n_thresholds
        _, thresholds, raw_prediction = self.weight_thresholds_raw(coef, X)
        sw_sum = len(y) if sample_weight is None else sample_weight.sum()
        grad_raw, grad_thresholds, base_hessp = self.base_loss.gradient_hessian_product(
            y, raw_prediction, thresholds, sample_weight
        )
        grad = self._coef_gradient(coef, X, grad_raw, grad_thresholds) / sw_sum
        grad[:n_coef] += l2_reg_strength * coef[:n_coef]
        t = coef[n_coef:]
        beyond = np.cumsum(grad_thresholds[::-1])[::-1]

        def hessp(s):
            s_weights = s[:n_coef] if self._index is None else s[:n_coef][self._index]
            s_thresholds = s[n_coef:]
            if self.reparametrize:
                # Map the direction of the parameters to the thresholds
                s_thresholds = np.cumsum(
                    np.concatenate([s_thresholds[:1], 2.0 * t[1:] * s_thresholds[1:]])
                )
            product_raw, product_thresholds = base_hessp(X @ s_weights.T, s_thresholds)
            ret = self._coef_gradient(coef, X, product_raw, product_thresholds)
            if self.reparametrize:
                # Add the curvature of the squares
                ret[n_coef + 1 :] += 2.0 * beyond[1:] * s[n_coef + 1 :]
            ret /= sw_sum
            ret[:n_coef] += l2_reg_strength * s[:n_coef]
            return ret

        return grad, hessp

    def _coef_gradient(self, coef, X, grad_raw, grad_thresholds):
        """Return the gradient in coef from those in raw_prediction and thresholds."""
        n_coef = len(coef) - self.n_thresholds
        if self._index is None:
            grad_weights = X.T @ grad_raw
        else:
            grad_weights = np.bincount(
                self._index.ravel(), (grad_raw.T @ X).ravel(), n_coef
            )
        if self.reparametrize:
            grad_thresholds = _thresholds_grad(coef[n_coef:], grad_thresholds)
        return np.concatenate([grad_weights, grad_thresholds])
