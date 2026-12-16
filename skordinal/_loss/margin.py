"""Module contains classes for convex margin penalty functions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import expit


class BaseMargin(ABC):
    """Abstract base class for convex margin penalty functions.

    A margin penalty function ``phi`` penalizes the signed margin
    ``z = s * eta`` of a sample at a threshold, with ``s = +1`` when its class
    lies at or below the threshold and ``-1`` otherwise. ``z`` is positive on
    the right side of the threshold, and ``phi`` is non-increasing. A margin
    penalty function that estimates probabilities also has ``cumproba(eta)``,
    its estimate of ``P(Y <= k)``.

    Attributes
    ----------
    name : str
        Name that :func:`get_margin` resolves.

    has_hessian : bool
        Whether ``phi''`` vanishes only where ``phi'`` does, so that a Newton
        solver can use it.

    is_probabilistic : bool
        Whether the margin penalty function has ``cumproba``.
    """

    is_probabilistic = False
    has_hessian = True

    @property
    @abstractmethod
    def name(self) -> str:
        """Name that :func:`get_margin` resolves."""

    @abstractmethod
    def phi(self, z: np.ndarray) -> np.ndarray:
        """Compute the margin penalty function phi(z).

        Parameters
        ----------
        z : array
            Signed margins.

        Returns
        -------
        array
            Output array, element-wise margin penalty function.
        """

    @abstractmethod
    def derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute the first and second derivatives of phi(z).

        Parameters
        ----------
        z : array
            Signed margins.

        Returns
        -------
        dphi : array
            Element-wise first derivatives.

        d2phi : array
            Element-wise second derivatives.
        """

    @abstractmethod
    def optimal_threshold(self, log_ratio: np.ndarray) -> np.ndarray:
        """Compute the threshold that minimizes ``num * phi(t) + den * phi(-t)``.

        It is the intercept-only optimum of a threshold with mass ``num`` at or
        below it and ``den`` above it.

        Parameters
        ----------
        log_ratio : array
            Logarithm of ``num / den``.

        Returns
        -------
        array
            Element-wise minimizer ``t``, non-decreasing in ``log_ratio``.
        """

    def gradient_hessian(
        self, eta: np.ndarray, above: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute gradient and hessian of phi(s * eta) w.r.t. eta.

        Parameters
        ----------
        eta : array
            Unsigned margins ``theta_k - f``.

        above : array of bool of the same shape as ``eta``
            Whether the class lies above the threshold, where ``s = -1``.

        Returns
        -------
        gradient : array
            Element-wise gradients.

        hessian : array
            Element-wise hessians.
        """
        s = np.where(above, -1.0, 1.0)
        dphi, d2phi = self.derivatives(s * eta)
        return s * dphi, d2phi


class LogisticMargin(BaseMargin):
    """Logistic margin penalty function ``phi(z) = log(1 + exp(-z))``.

    The all-threshold loss is then the composite likelihood of logistic models
    of ``Y <= k``, so ``sigma(eta)`` estimates ``P(Y <= k)``.
    """

    name = "logistic"
    is_probabilistic = True

    def phi(self, z: np.ndarray) -> np.ndarray:
        return np.logaddexp(0.0, -z)

    def derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Each sigmoid is evaluated directly, so neither loses precision near 1
        sigma_minus = expit(-z)
        return -sigma_minus, sigma_minus * expit(z)

    def cumproba(self, eta: np.ndarray) -> np.ndarray:
        """Predict cumulative probabilities.

        Parameters
        ----------
        eta : array
            Unsigned margins ``theta_k - f``.

        Returns
        -------
        array
            Element-wise estimates of ``P(Y <= k)``.
        """
        return expit(eta)

    def optimal_threshold(self, log_ratio: np.ndarray) -> np.ndarray:
        return log_ratio

    def gradient_hessian(
        self, eta: np.ndarray, above: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        sigma, sigma_minus = expit(eta), expit(-eta)
        return np.where(above, sigma, -sigma_minus), sigma * sigma_minus


class ExponentialMargin(BaseMargin):
    """Exponential margin penalty function ``phi(z) = exp(-z)``, that of ORBoost.

    The population minimizer of the exponential loss is half the log-odds, so
    ``sigma(2 * eta)`` estimates ``P(Y <= k)`` [1]_.

    References
    ----------
    .. [1] J. Friedman, T. Hastie and R. Tibshirani, "Additive logistic
       regression: a statistical view of boosting", The Annals of Statistics,
       vol. 28, no. 2, pp. 337-407, 2000.
    """

    name = "exponential"
    is_probabilistic = True

    def phi(self, z: np.ndarray) -> np.ndarray:
        return np.exp(-z)

    def derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        e = np.exp(-z)
        return -e, e

    def cumproba(self, eta: np.ndarray) -> np.ndarray:
        """Predict cumulative probabilities.

        Parameters
        ----------
        eta : array
            Unsigned margins ``theta_k - f``.

        Returns
        -------
        array
            Element-wise estimates of ``P(Y <= k)``.
        """
        # Doubling the largest finite margins gives infinities, whose sigmoid is exact
        with np.errstate(over="ignore"):
            return expit(2.0 * eta)

    def optimal_threshold(self, log_ratio: np.ndarray) -> np.ndarray:
        return 0.5 * log_ratio


class SmoothHingeMargin(BaseMargin):
    """Smooth hinge margin penalty function of Rennie and Srebro [1]_.

    ``phi(z)`` is ``1 / 2 - z`` for ``z <= 0``, ``(1 - z) ** 2 / 2`` for
    ``0 < z < 1`` and 0 for ``z >= 1``, the hinge with its corner rounded by a
    parabola, so the loss is differentiable everywhere. Its second derivative
    vanishes for ``z <= 0``, where the first does not, so a Newton solver
    cannot use it. It estimates no probabilities.

    References
    ----------
    .. [1] J. D. M. Rennie and N. Srebro, "Loss functions for preference
       levels: regression with discrete ordered labels", IJCAI Multidisciplinary
       Workshop on Advances in Preference Handling, 2005.
    """

    name = "smooth_hinge"
    has_hessian = False

    def phi(self, z: np.ndarray) -> np.ndarray:
        # Square only the clipped parabola, so that no finite margin overflows
        parabola = np.clip(1.0 - z, 0.0, 1.0)
        return 0.5 * parabola**2 + np.maximum(0.0, -z)

    def derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inside = (z > 0.0) & (z < 1.0)
        return -np.clip(1.0 - z, 0.0, 1.0), inside.astype(float)

    def optimal_threshold(self, log_ratio: np.ndarray) -> np.ndarray:
        return np.sign(log_ratio) * -np.expm1(-np.abs(log_ratio))


class SquaredHingeMargin(BaseMargin):
    """Squared hinge margin penalty function ``phi(z) = max(0, 1 - z) ** 2``.

    It is the modified least squares of Rennie and Srebro [1]_ and the
    ``squared_hinge`` of ``LinearSVC`` and ``SGDClassifier``. Its second
    derivative, 2 below ``z = 1`` and 0 above, where the first vanishes, is the
    generalized hessian of the Newton method of LIBLINEAR. It estimates no
    probabilities.

    References
    ----------
    .. [1] J. D. M. Rennie and N. Srebro, "Loss functions for preference
       levels: regression with discrete ordered labels", IJCAI Multidisciplinary
       Workshop on Advances in Preference Handling, 2005.
    """

    name = "squared_hinge"

    def phi(self, z: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, 1.0 - z) ** 2

    def derivatives(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return -2.0 * np.maximum(0.0, 1.0 - z), 2.0 * (z < 1.0)

    def optimal_threshold(self, log_ratio: np.ndarray) -> np.ndarray:
        return np.tanh(0.5 * log_ratio)


_MARGINS = {
    margin.name: margin
    for margin in (
        LogisticMargin(),
        ExponentialMargin(),
        SmoothHingeMargin(),
        SquaredHingeMargin(),
    )
}


def get_margin(margin: str | BaseMargin) -> BaseMargin:
    """Get a margin penalty function from string.

    Names resolve to shared instances, since margin penalty functions are
    stateless.

    Parameters
    ----------
    margin : {"logistic", "exponential", "smooth_hinge", "squared_hinge"} or \
            BaseMargin
        Margin penalty function as string. If a BaseMargin, it is returned as
        is.

    Returns
    -------
    margin : BaseMargin
        The margin penalty function.

    Raises
    ------
    ValueError
        If ``margin`` is an unknown name.
    """
    if isinstance(margin, BaseMargin):
        return margin
    if margin not in _MARGINS:
        raise ValueError(
            f"Unknown margin {margin!r}; valid margins are "
            f"{', '.join(repr(name) for name in _MARGINS)}."
        )
    return _MARGINS[margin]
