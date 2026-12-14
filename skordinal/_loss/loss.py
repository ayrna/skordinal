"""This module contains loss classes suitable for fitting."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from skordinal._loss.margin import BaseMargin, get_margin
from skordinal.utils.extmath import cumproba_to_proba


class BaseLoss(ABC):
    """Abstract base class for a loss function of threshold models.

    A threshold model scores sample ``i`` with a projection ``f_i``, the
    ``raw_prediction``, and separates its ``n_classes`` classes with
    ``n_classes - 1`` thresholds ``theta``. A loss is a function of the margins
    ``eta_ik = theta_k - f_i``, and a larger ``eta_ik`` favors the classes up
    to ``k``, so a larger ``f_i`` always means a larger class. Its derivatives
    are taken with respect to ``f`` and ``theta``, so that each estimator
    chains them through its own parameters (``X @ coef``, a booster, a
    network).

    Conventions shared by every loss.

    - ``y_true.shape = sample_weight.shape = (n_samples,)``
    - ``raw_prediction.shape = (n_samples,)``, or
      ``(n_samples, n_classes - 1)`` with one projection per threshold
    - ``thresholds.shape = (n_classes - 1,)``
    - ``y_true`` holds class indices ``0, ..., n_classes - 1`` (``intp``) and
      the other arrays are ``float64``, with ``n_samples >= 1``, some positive
      weight and ``n_classes >= 2``. Nothing is validated or converted.
    - The outputs of each sample are multiplied by its weight and not summed,
      while those in ``thresholds`` are summed over samples.
    - A loss holds no state beyond its parameters.

    Attributes
    ----------
    decision : {"threshold"}
        Rule of ``predict``, ``"threshold"`` for the class whose index is the
        number of thresholds that the projection exceeds.

    is_convex : bool
        Whether the loss is convex in the margins of each sample.

    has_hessian : bool
        Whether a Newton solver can use the second derivatives of
        :meth:`gradient_hessian`.

    is_probabilistic : bool
        Whether :meth:`predict_cumproba` and :meth:`predict_proba` are defined.

    ordered_thresholds : bool
        Whether the thresholds must be non-decreasing.
    """

    has_hessian = True
    is_probabilistic = True
    ordered_thresholds = True

    @property
    @abstractmethod
    def decision(self) -> str:
        """Rule of ``predict``, ``"threshold"``."""

    @property
    @abstractmethod
    def is_convex(self) -> bool:
        """Whether the loss is convex in the margins of each sample."""

    def loss(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the pointwise loss value for each input.

        Parameters
        ----------
        y_true : array of shape (n_samples,)
            Observed, true target values.

        raw_prediction : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        sample_weight : None or array of shape (n_samples,)
            Sample weights.

        Returns
        -------
        loss : array of shape (n_samples,)
            Element-wise loss function.
        """
        return self.loss_gradient(y_true, raw_prediction, thresholds, sample_weight)[0]

    @abstractmethod
    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute loss and gradient w.r.t. raw_prediction and thresholds.

        Parameters
        ----------
        y_true : array of shape (n_samples,)
            Observed, true target values.

        raw_prediction : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        sample_weight : None or array of shape (n_samples,)
            Sample weights.

        Returns
        -------
        loss : array of shape (n_samples,)
            Element-wise loss function.

        gradient : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Element-wise gradients.

        threshold_gradient : array of shape (n_classes - 1,)
            Gradient of the summed loss w.r.t. thresholds.
        """

    @abstractmethod
    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute gradient and hessian of loss w.r.t raw_prediction.

        Parameters
        ----------
        y_true : array of shape (n_samples,)
            Observed, true target values.

        raw_prediction : array of shape (n_samples,)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        sample_weight : None or array of shape (n_samples,)
            Sample weights.

        Returns
        -------
        gradient : arrays of shape (n_samples,)
            Element-wise gradients.

        hessian : arrays of shape (n_samples,)
            Element-wise hessians.
        """

    @abstractmethod
    def predict_cumproba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        """Predict cumulative class probabilities.

        Parameters
        ----------
        raw_prediction : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        Returns
        -------
        cumproba : array of shape (n_samples, n_classes - 1)
            Probability that each sample belongs to class ``k`` or a lower one,
            in column ``k``.
        """

    def predict_proba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        """Predict probabilities.

        The cumulative probabilities of :meth:`predict_cumproba` are made
        non-decreasing by isotonic regression where needed and differenced.

        Parameters
        ----------
        raw_prediction : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        Returns
        -------
        proba : array of shape (n_samples, n_classes)
            Element-wise class probabilities.
        """
        return cumproba_to_proba(self.predict_cumproba(raw_prediction, thresholds))

    @abstractmethod
    def fit_intercept_only(
        self,
        y_true: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the thresholds of an intercept-only model.

        This can be used as initial estimates of the thresholds, i.e. before the
        first iteration in fit. A class without mass counts as half a sample of
        the mean positive weight, so the thresholds are finite and depend on the
        weights only through their ratios.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            Observed, true target values.

        n_classes : int
            The number of classes for classification. It is passed because a
            class may have no sample.

        sample_weight : None or array of shape (n_samples,)
            Sample weights.

        Returns
        -------
        thresholds : array of shape (n_classes - 1,)
            Thresholds of an intercept-only model.
        """


def _margins(raw_prediction, thresholds):
    """Return the margins ``theta_k - f_ik`` of every sample and threshold."""
    return thresholds - raw_prediction.reshape(len(raw_prediction), -1)


def _pav(log_num, log_den):
    """Return the log-ratios ``log(num[k] / den[k])`` pooled until non-decreasing.
    The masses are given in log scale. Pool adjacent violators merges a block
    with the one before it while that one has a larger log-ratio, adding their
    masses. The optimal threshold of a margin penalty function is non-decreasing
    in the log-ratio, so it maps the pooled log-ratios to the ordered minimizers
    of a separable threshold problem.
    """
    blocks = []
    for k, (num, den) in enumerate(zip(log_num, log_den)):
        start, value = k, num - den
        while blocks and blocks[-1][4] > value:
            start, _, num_before, den_before, _ = blocks.pop()
            num, den = np.logaddexp(num_before, num), np.logaddexp(den_before, den)
            value = num - den
        blocks.append([start, k, num, den, value])
    log_ratios = np.empty(len(log_num))
    for start, end, _, _, value in blocks:
        log_ratios[start : end + 1] = value
    return log_ratios


def _at(raw_prediction, rows, thresholds):
    """Return the projection of each row at its threshold."""
    if raw_prediction.ndim == 1:
        return raw_prediction[rows]
    return raw_prediction[rows, thresholds]


def _add_at(out, rows, thresholds, values):
    """Add the values to ``out`` at the rows, and at their thresholds if it is 2-D."""
    if out.ndim == 1:
        np.add.at(out, rows, values)
    else:
        np.add.at(out, (rows, thresholds), values)


class _BaseThresholdLoss(BaseLoss):
    """Base class for the threshold losses of Rennie and Srebro.

    A threshold loss sums a margin penalty function of the signed margins of
    some thresholds, so it is convex, and the margin penalty function gives
    ``has_hessian`` and ``is_probabilistic``.

    Parameters
    ----------
    margin : {"logistic", "exponential", "smooth_hinge", "squared_hinge"} or \
            BaseMargin, default="logistic"
        Margin penalty function ``phi``.

    Attributes
    ----------
    margin : BaseMargin
        The margin penalty function.
    """

    decision = "threshold"
    is_convex = True

    def __init__(self, margin: str | BaseMargin = "logistic"):
        self.margin = get_margin(margin)
        self.has_hessian = self.margin.has_hessian
        self.is_probabilistic = self.margin.is_probabilistic

    def __repr__(self) -> str:
        return f"{type(self).__name__}(margin={self.margin.name!r})"

    def predict_cumproba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        """Predict cumulative class probabilities.

        They are ``margin.cumproba(eta)``.

        Parameters
        ----------
        raw_prediction : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Raw prediction values (in link space).

        thresholds : array of shape (n_classes - 1,)
            Thresholds on the projection that separate consecutive classes.

        Returns
        -------
        cumproba : array of shape (n_samples, n_classes - 1)
            Probability that each sample belongs to class ``k`` or a lower one,
            in column ``k``.
        """
        # Margins between extreme finite floats overflow to infinities, exact here
        with np.errstate(over="ignore"):
            return self.margin.cumproba(  # type: ignore[attr-defined]
                _margins(raw_prediction, thresholds)
            )

    @abstractmethod
    def _pairs(self, log_masses):
        """Return the log-masses on each side of every threshold."""

    def fit_intercept_only(
        self,
        y_true: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the thresholds of an intercept-only model.

        Each threshold is ``margin.optimal_threshold`` of the log-ratio of the
        class masses on its two sides, ordered with pool adjacent violators.
        Pooled thresholds are tied, and a tie has a zero gradient in the
        parameters of ``_params_to_thresholds``, so a consumer with that
        parametrization separates the ties first.
        A class without mass counts as half a sample of the mean positive weight,
        so the thresholds are finite and depend on the weights only through
        their ratios.

        Parameters
        ----------
        y_true : array-like of shape (n_samples,)
            Observed, true target values.

        n_classes : int
            The number of classes for classification. It is passed because a
            class may have no sample.

        sample_weight : None or array of shape (n_samples,)
            Sample weights.

        Returns
        -------
        thresholds : array of shape (n_classes - 1,)
            Thresholds of an intercept-only model.
        """
        counts = np.bincount(y_true, sample_weight, n_classes).astype(np.float64)
        n_weighted = (
            len(y_true) if sample_weight is None else np.count_nonzero(sample_weight)
        )
        # An empty class weighs half a mean sample, so no frequency is 0 or 1
        counts[counts == 0.0] = 0.5 * counts.sum() / n_weighted
        log_num, log_den = self._pairs(np.log(counts))
        return self.margin.optimal_threshold(_pav(log_num, log_den))


class AllThresholdLoss(_BaseThresholdLoss):
    """All-threshold loss ``sum_k phi(s_ik * eta_ik)`` over every threshold.

    Here ``s_ik = +1`` if ``y_i <= k`` and ``-1`` otherwise. With the logistic
    margin penalty function it is the objective of ``LogisticAT`` and with the
    exponential one that of ORBoost-All. Threshold ``k`` weighs the classes up
    to ``k`` against those above it, so the thresholds of an intercept-only
    model are ordered by construction.

    Parameters
    ----------
    margin : {"logistic", "exponential", "smooth_hinge", "squared_hinge"} or \
            BaseMargin, default="logistic"
        Margin penalty function ``phi``.

    Attributes
    ----------
    margin : BaseMargin
        The margin penalty function.

    References
    ----------
    .. [1] J. D. M. Rennie and N. Srebro, "Loss functions for preference
       levels: regression with discrete ordered labels", IJCAI Multidisciplinary
       Workshop on Advances in Preference Handling, 2005.

    .. [2] H.-T. Lin and L. Li, "Large-margin thresholded ensembles for ordinal
       regression: theory and practice", Algorithmic Learning Theory, LNAI
       4264, 319-333, 2006.
    """

    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Penalize the signed margin of every threshold
        s = np.where(y_true[:, None] <= np.arange(len(thresholds)), 1.0, -1.0)
        z = s * _margins(raw_prediction, thresholds)
        loss = self.margin.phi(z).sum(axis=1)

        # Differentiate each term in eta, where deta/df = -1 and deta/dtheta = 1
        g = s * self.margin.derivatives(z)[0]
        if sample_weight is not None:
            loss *= sample_weight
            g *= sample_weight[:, None]

        # Sum over the thresholds the gradient of a sample with a single projection
        gradient = -g.sum(axis=1) if raw_prediction.ndim == 1 else -g
        return loss, gradient, g.sum(axis=0)

    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        above = y_true[:, None] > np.arange(len(thresholds))
        g, h = self.margin.gradient_hessian(_margins(raw_prediction, thresholds), above)
        grad, hess = -g.sum(axis=1), h.sum(axis=1)
        if sample_weight is not None:
            grad *= sample_weight
            hess *= sample_weight
        return grad, hess

    def _pairs(self, log_masses):
        """Return the log-masses of the classes up to and above each threshold."""
        below = np.logaddexp.accumulate(log_masses)[:-1]
        above = np.logaddexp.accumulate(log_masses[::-1])[::-1][1:]
        return below, above


class ImmediateThresholdLoss(_BaseThresholdLoss):
    """Immediate-threshold loss ``phi(eta_{i, y_i}) + phi(-eta_{i, y_i - 1})``.

    Each sample only sees the threshold above its class (``k = y_i``, if
    ``y_i < n_classes - 1``) and the one below (``k = y_i - 1``, if
    ``y_i > 0``). With the logistic margin penalty function it is the objective
    of ``LogisticIT`` and with the exponential one that of ORBoost-LR.
    Threshold ``k`` only weighs the classes ``k`` and ``k + 1``, so the
    thresholds of an intercept-only model are ordered with pool adjacent
    violators. The probabilities apply the estimate of the margin penalty
    function to every threshold, as the all-threshold loss does, and are
    heuristic, since each sample only informs its two adjacent thresholds.

    Parameters
    ----------
    margin : {"logistic", "exponential", "smooth_hinge", "squared_hinge"} or \
            BaseMargin, default="logistic"
        Margin penalty function ``phi``.

    Attributes
    ----------
    margin : BaseMargin
        The margin penalty function.

    References
    ----------
    .. [1] J. D. M. Rennie and N. Srebro, "Loss functions for preference
       levels: regression with discrete ordered labels", IJCAI Multidisciplinary
       Workshop on Advances in Preference Handling, 2005.

    .. [2] H.-T. Lin and L. Li, "Large-margin thresholded ensembles for ordinal
       regression: theory and practice", Algorithmic Learning Theory, LNAI
       4264, 319-333, 2006.
    """

    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Penalize the signed margins of the thresholds above and below each class
        upper, lower = self._adjacent(y_true, raw_prediction, thresholds)
        (i_up, k_up, z_up), (i_lo, k_lo, z_lo) = upper, lower
        loss = np.zeros(len(y_true))
        loss[i_up] = self.margin.phi(z_up)
        loss[i_lo] += self.margin.phi(z_lo)

        # Differentiate them, with dz_up = dtheta_y - df and dz_lo = df - dtheta_{y - 1}
        d_up, d_lo = self.margin.derivatives(z_up)[0], self.margin.derivatives(z_lo)[0]
        if sample_weight is not None:
            loss *= sample_weight
            d_up, d_lo = d_up * sample_weight[i_up], d_lo * sample_weight[i_lo]

        # Send each term to its projection and its threshold
        gradient = np.zeros_like(raw_prediction)
        _add_at(gradient, i_up, k_up, -d_up)
        _add_at(gradient, i_lo, k_lo, d_lo)
        m = len(thresholds)
        threshold_gradient = np.bincount(k_up, d_up, m) - np.bincount(k_lo, d_lo, m)
        return loss, gradient, threshold_gradient

    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        upper, lower = self._adjacent(y_true, raw_prediction, thresholds)
        (i_up, _, z_up), (i_lo, _, z_lo) = upper, lower
        d_up, h_up = self.margin.derivatives(z_up)
        d_lo, h_lo = self.margin.derivatives(z_lo)
        grad, hess = np.zeros(len(y_true)), np.zeros(len(y_true))
        grad[i_up] = -d_up
        grad[i_lo] += d_lo
        hess[i_up] = h_up
        hess[i_lo] += h_lo
        if sample_weight is not None:
            grad *= sample_weight
            hess *= sample_weight
        return grad, hess

    def _adjacent(self, y_true, raw_prediction, thresholds):
        """Return rows, thresholds and signed margins of the terms above and below."""
        i_up = np.flatnonzero(y_true < len(thresholds))
        i_lo = np.flatnonzero(y_true > 0)
        k_up, k_lo = y_true[i_up], y_true[i_lo] - 1
        f_up, f_lo = _at(raw_prediction, i_up, k_up), _at(raw_prediction, i_lo, k_lo)
        upper = (i_up, k_up, thresholds[k_up] - f_up)
        lower = (i_lo, k_lo, f_lo - thresholds[k_lo])
        return upper, lower

    def _pairs(self, log_masses):
        """Return the log-masses of the two classes adjacent to each threshold."""
        return log_masses[:-1], log_masses[1:]
