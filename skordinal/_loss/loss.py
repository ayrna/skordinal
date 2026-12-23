"""This module contains loss classes suitable for fitting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from skordinal._loss.link import BaseLink, get_link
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
    decision : {"mode", "threshold"}
        Rule of ``predict``, ``"mode"`` for the most probable class or
        ``"threshold"`` for the class whose index is the number of thresholds
        that the projection exceeds.

    is_convex : bool
        Whether the loss is convex in the margins of each sample.

    has_hessian : bool
        Whether a Newton solver can use the second derivatives of
        :meth:`gradient_hessian` and :meth:`gradient_hessian_product`.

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
        """Rule of ``predict``, ``"mode"`` or ``"threshold"``."""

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
    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        """Compute gradient and hessp w.r.t. raw_prediction and thresholds.

        The hessian is that of the summed loss in ``raw_prediction`` and
        ``thresholds`` jointly, which has no form per sample as in
        :meth:`gradient_hessian`. One evaluation gives the gradients, those of
        :meth:`loss_gradient`, and the second derivatives that every product
        reuses.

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
        gradient : array of shape (n_samples,) or (n_samples, n_classes - 1)
            Element-wise gradients.

        threshold_gradient : array of shape (n_classes - 1,)
            Gradient of the summed loss w.r.t. thresholds.

        hessp : callable
            Function that takes in the two parts of a vector, ``v_f`` of the
            shape of ``raw_prediction`` and ``v_thresholds`` of shape
            (n_classes - 1,), and returns the two parts of its matrix-vector
            product with hessian, of the same shapes.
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


def _class_masses(y_true, n_classes, sample_weight):
    """Return the weighted class counts, half the mean positive weight if empty."""
    counts = np.bincount(y_true, sample_weight, n_classes).astype(np.float64)
    n_weighted = (
        len(y_true) if sample_weight is None else np.count_nonzero(sample_weight)
    )
    # An empty class weighs half a mean sample, so no frequency is 0 or 1
    counts[counts == 0.0] = 0.5 * counts.sum() / n_weighted
    return counts


def _link_of_share(link, part, rest, whole):
    """Return ``F^{-1}(part / whole)``, through ``rest`` where the share nears one.
    ``rest`` is the mass of ``whole`` outside ``part``. Once it weighs less than
    ``2**-26`` of the whole, the share has lost half its digits to rounding, and
    below about ``1e-16`` it rounds to 1, so the value comes from the reflected
    link ``G`` as ``-G^{-1}(rest / whole)``, since ``1 - F(t) = G(-t)``.
    """
    # Give both links the small rest where the share nears one, so neither meets 1
    near_one = rest < 2.0**-26 * whole
    share = np.where(near_one, rest, part) / whole
    return np.where(near_one, -link.reflect().link(share), link.link(share))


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


def _projection_gradient(margin_gradient, raw_prediction):
    """Return the gradient in ``raw_prediction`` from that in the margins.
    A sample with a single projection sums it over the thresholds.
    """
    if raw_prediction.ndim == 1:
        return -margin_gradient.sum(axis=1)
    return -margin_gradient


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


def _separable_hessp(curvature, raw_prediction):
    """Return the hessp of a loss whose curvature acts on each margin alone."""
    if raw_prediction.ndim == 1 and np.isfinite(curvature).all():
        # Expand a finite product, since the margins of a sample share its projection
        curvature_f, curvature_thresholds = curvature.sum(axis=1), curvature.sum(axis=0)

        def hessp(v_f, v_thresholds):
            product_f = curvature_f * v_f - curvature @ v_thresholds
            return product_f, curvature_thresholds * v_thresholds - v_f @ curvature

        return hessp

    def hessp(v_f, v_thresholds):
        # Multiply the curvature of each term by the change of its margin
        terms = curvature * _margins(v_f, v_thresholds)
        return _projection_gradient(terms, v_f), terms.sum(axis=0)

    return hessp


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
        counts = _class_masses(y_true, n_classes, sample_weight)
        log_num, log_den = self._pairs(np.log(counts))
        return self.margin.optimal_threshold(_pav(log_num, log_den))

    @abstractmethod
    def _pairs(self, log_masses):
        """Return the log-masses on each side of every threshold."""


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
        return loss, _projection_gradient(g, raw_prediction), g.sum(axis=0)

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

    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        # Differentiate the signed margin of every threshold twice
        s = np.where(y_true[:, None] <= np.arange(len(thresholds)), 1.0, -1.0)
        dphi, d2phi = self.margin.derivatives(s * _margins(raw_prediction, thresholds))
        g = s * dphi
        if sample_weight is not None:
            g *= sample_weight[:, None]
            d2phi = d2phi * sample_weight[:, None]
        hessp = _separable_hessp(d2phi, raw_prediction)
        return _projection_gradient(g, raw_prediction), g.sum(axis=0), hessp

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
        gradient, threshold_gradient = self._gradients(
            raw_prediction, len(thresholds), (i_up, k_up, d_up), (i_lo, k_lo, d_lo)
        )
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

    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        # Differentiate the terms above and below each class twice
        upper, lower = self._adjacent(y_true, raw_prediction, thresholds)
        (i_up, k_up, z_up), (i_lo, k_lo, z_lo) = upper, lower
        (d_up, d2_up), (d_lo, d2_lo) = (
            self.margin.derivatives(z_up),
            self.margin.derivatives(z_lo),
        )
        if sample_weight is not None:
            d_up, d_lo = d_up * sample_weight[i_up], d_lo * sample_weight[i_lo]
            d2_up, d2_lo = d2_up * sample_weight[i_up], d2_lo * sample_weight[i_lo]
        n_thresholds = len(thresholds)
        gradient, threshold_gradient = self._gradients(
            raw_prediction, n_thresholds, (i_up, k_up, d_up), (i_lo, k_lo, d_lo)
        )

        def hessp(v_f, v_thresholds):
            # Multiply the curvature of each term by the change of its margin
            t_up = d2_up * (v_thresholds[k_up] - _at(v_f, i_up, k_up))
            t_lo = d2_lo * (v_thresholds[k_lo] - _at(v_f, i_lo, k_lo))

            # Send each term to its projection and its threshold
            product_f = np.zeros_like(v_f)
            _add_at(product_f, i_up, k_up, -t_up)
            _add_at(product_f, i_lo, k_lo, -t_lo)
            product_thresholds = np.bincount(k_up, t_up, n_thresholds) + np.bincount(
                k_lo, t_lo, n_thresholds
            )
            return product_f, product_thresholds

        return gradient, threshold_gradient, hessp

    def _adjacent(self, y_true, raw_prediction, thresholds):
        """Return rows, thresholds and signed margins of the terms above and below."""
        i_up = np.flatnonzero(y_true < len(thresholds))
        i_lo = np.flatnonzero(y_true > 0)
        k_up, k_lo = y_true[i_up], y_true[i_lo] - 1
        f_up, f_lo = _at(raw_prediction, i_up, k_up), _at(raw_prediction, i_lo, k_lo)
        upper = (i_up, k_up, thresholds[k_up] - f_up)
        lower = (i_lo, k_lo, f_lo - thresholds[k_lo])
        return upper, lower

    def _gradients(self, raw_prediction, n_thresholds, upper, lower):
        """Return the gradients in the projection and the thresholds from the terms.
        Each term above or below a class comes as its rows, thresholds and
        weighted derivatives.
        """
        (i_up, k_up, d_up), (i_lo, k_lo, d_lo) = upper, lower
        gradient = np.zeros_like(raw_prediction)
        _add_at(gradient, i_up, k_up, -d_up)
        _add_at(gradient, i_lo, k_lo, d_lo)
        threshold_gradient = np.bincount(k_up, d_up, n_thresholds) - np.bincount(
            k_lo, d_lo, n_thresholds
        )
        return gradient, threshold_gradient

    def _pairs(self, log_masses):
        """Return the log-masses of the two classes adjacent to each threshold."""
        return log_masses[:-1], log_masses[1:]


def _log_difference(link, upper, lower, hessian):
    """Return ``log(F(upper) - F(lower))`` and its derivatives in both margins.
    With ``G1 = F(upper) >= G2 = F(lower)``, ``u = G2 / G1`` and ``q = 1 - u``,
    the difference is ``G1 * q`` and the outputs are its logarithm and the rates
    ``F'(upper) / (G1 - G2)`` and ``F'(lower) / (G1 - G2)``, from the rates
    ``r = F' / F`` as ``r1 / q`` and ``r2 * u / q``. With ``hessian`` they are
    followed by four second derivatives of ``-log(G1 - G2)``, along both
    margins at once, in ``upper``, in ``lower`` and in both. With ``c`` the
    derivative of ``r``, the first is
    ``(c2 * u - c1) / q + u * ((r1 - r2) / q) ** 2`` and the others
    ``-c1 / q + u * (r1 / q) ** 2``, ``c2 * u / q + u * (r2 / q) ** 2`` and
    ``-u * r1 * r2 / q ** 2``, forms that keep their relative precision. An
    infinite margin, the missing threshold of an end class or an overflow, has
    ``F`` of 1 or 0 and vanishing derivatives. Where ``F(lower)`` is 0, also by
    underflow, ``u`` is 0 and so is every term it scales, even where ``r`` or
    ``c`` overflows.
    """
    # Evaluate log F at every margin and its rate where the margin is finite
    finite_1, finite_2 = np.isfinite(upper), np.isfinite(lower)
    t_1, t_2 = np.where(finite_1, upper, 0.0), np.where(finite_2, lower, 0.0)
    log_1, log_2 = link.logcdf(upper), link.logcdf(lower)
    rate_1, rate_2 = finite_1 * link.dlogcdf(t_1), finite_2 * link.dlogcdf(t_2)

    # Take u as 0 where F(lower) is 0, and log(q) as log1p(-u) beyond a gap of log 2
    lost = log_2 == -np.inf
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(lost, np.inf, log_1 - log_2)
        u, q = np.exp(-gap), -np.expm1(-gap)
        log_q = np.where(gap > np.log(2.0), np.log1p(-u), np.log(q))

    # Drop the lower rate where F(lower) is 0, even if it overflows
    rate_2 = np.where(lost, 0.0, rate_2)
    terms = [log_1 + log_q, rate_1 / q, rate_2 * u / q]
    if not hessian:
        return terms

    # Drop there too the lower curvature and the upper rate, which u or sqrt(u) scale
    curv_1, curv_2 = finite_1 * link.d2logcdf(t_1), finite_2 * link.d2logcdf(t_2)
    curv_2, rate_1 = np.where(lost, 0.0, curv_2), np.where(lost, 0.0, rate_1)

    # sqrt(u) goes inside the squares, which would overflow where u is 0
    root_u = np.exp(-0.5 * gap)
    spread = root_u * (rate_1 - rate_2) / q
    scaled_1, scaled_2 = root_u * rate_1 / q, root_u * rate_2 / q
    terms += [
        (curv_2 * u - curv_1) / q + spread**2,
        -curv_1 / q + scaled_1**2,
        curv_2 * u / q + scaled_2**2,
        -scaled_1 * scaled_2,
    ]
    return terms


class HalfCumulativeLoss(BaseLoss):
    """Half deviance loss of the cumulative model ``P(Y <= k) = F(eta_k)``.

    The loss of a sample is ``-log(F(a) - F(b))``, with ``a`` and ``b`` the
    margins of the thresholds above and below its class (``F(a) = 1`` in the
    last class and ``F(b) = 0`` in the first). The probability ``F(a) - F(b)``
    is evaluated in log space, without a floor, as ``F(a) * (1 - exp(-D))``
    with ``D = log F(a) - log F(b)`` while ``b`` is below the median of ``F``,
    and above it as the same product in ``1 - F``, with ``a`` and ``b``
    swapped. The gradients come from the rates ``F' / F`` and ``F' / (1 - F)``
    and the hessians from their derivatives, so they keep their relative
    precision. With the logit link it is the negative log-likelihood of the
    proportional odds model, which with two classes is scikit-learn's
    ``HalfBinomialLoss`` of ``f - theta``.

    Parameters
    ----------
    link : {"logit", "probit", "cloglog", "loglog", "cauchit"} or BaseLink, \
            default="logit"
        Link function, the inverse of ``F``.

    Attributes
    ----------
    link : BaseLink
        The link function.

    References
    ----------
    .. [1] P. McCullagh, "Regression models for ordinal data", Journal of the
       Royal Statistical Society, Series B, vol. 42, no. 2, pp. 109-142, 1980.
    """

    decision = "mode"

    def __init__(self, link: str | BaseLink = "logit"):
        self.link = get_link(link)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(link={self.link.name!r})"

    @property
    def is_convex(self) -> bool:
        return self.link.is_log_concave

    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Weight the loss and the rates of both margins
        log_proba, rate_a, rate_b = self._log_proba_derivatives(
            y_true, raw_prediction, thresholds, hessian=False
        )
        loss = -log_proba
        if sample_weight is not None:
            loss *= sample_weight
            rate_a, rate_b = rate_a * sample_weight, rate_b * sample_weight

        # Send the rates to the projection and to the thresholds
        gradient, threshold_gradient = self._gradients(
            y_true, raw_prediction, len(thresholds), rate_a, rate_b
        )
        return loss, gradient, threshold_gradient

    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        _, rate_a, rate_b, hess, *_ = self._log_proba_derivatives(
            y_true, raw_prediction, thresholds, hessian=True
        )
        grad = rate_a - rate_b
        if sample_weight is not None:
            grad *= sample_weight
            hess *= sample_weight
        return grad, hess

    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        # Differentiate the log-probability of each class twice in its two margins
        _, rate_a, rate_b, *hessians = self._log_proba_derivatives(
            y_true, raw_prediction, thresholds, hessian=True
        )
        if sample_weight is not None:
            rate_a, rate_b = rate_a * sample_weight, rate_b * sample_weight
            hessians = [hessian * sample_weight for hessian in hessians]
        hess, hess_aa, hess_bb, hess_ab = hessians
        n_thresholds = len(thresholds)
        gradient, threshold_gradient = self._gradients(
            y_true, raw_prediction, n_thresholds, rate_a, rate_b
        )
        has_a, has_b = y_true < n_thresholds, y_true > 0
        k_a, k_b = y_true[has_a], y_true[has_b] - 1

        # Keep the curvature along f whole where it is finite, since its parts cancel
        whole = np.isfinite(hess) & np.isfinite(hess_aa) & np.isfinite(hess_ab)
        all_whole = whole.all()
        hess_f = np.where(whole, hess, 0.0)
        hess_a = np.add(hess_aa, hess_ab, out=np.zeros_like(hess), where=whole)

        def hessp(v_f, v_thresholds):
            # Apply the second derivatives in both margins to how the vector moves them
            delta_a, delta_b = self._adjacent_margins(y_true, v_f, v_thresholds, 0.0)
            along_a = hess_aa * delta_a + hess_ab * delta_b
            along_b = hess_ab * delta_a + hess_bb * delta_b

            # Send the upper margin to the threshold above the class, the lower below
            product_thresholds = np.bincount(
                k_a, along_a[has_a], n_thresholds
            ) + np.bincount(k_b, along_b[has_b], n_thresholds)
            if v_f.ndim == 1:
                product_f = hess_f * delta_b + hess_a * (delta_a - delta_b)
                if not all_whole:
                    product_f = np.where(whole, product_f, along_a + along_b)
                return -product_f, product_thresholds
            product_f = np.zeros_like(v_f)
            product_f[has_a, k_a] = -along_a[has_a]
            product_f[has_b, k_b] = -along_b[has_b]
            return product_f, product_thresholds

        return gradient, threshold_gradient, hessp

    def predict_cumproba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        # Margins between extreme finite floats overflow to infinities, exact here
        with np.errstate(over="ignore"):
            return self.link.inverse(_margins(raw_prediction, thresholds))

    def fit_intercept_only(
        self,
        y_true: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the thresholds of an intercept-only model.

        They are ``F^{-1}`` of the cumulative class frequencies.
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
        counts = _class_masses(y_true, n_classes, sample_weight)
        above = np.cumsum(counts[::-1])[::-1][1:]
        return _link_of_share(self.link, np.cumsum(counts)[:-1], above, counts.sum())

    def _log_proba_derivatives(self, y_true, raw_prediction, thresholds, hessian):
        """Return ``log P`` and the rates ``F' / P`` at ``a`` and ``b``.
        With ``hessian`` the second derivatives of the loss in ``f``, in ``a``,
        in ``b`` and in both margins follow.
        """
        # Below the median, F(a) - F(b) relative to F(a)
        a, b = self._adjacent_margins(y_true, raw_prediction, thresholds, np.inf)
        below = b < self.link.link(0.5)
        low, high = np.flatnonzero(below), np.flatnonzero(~below)
        terms = np.empty((7 if hessian else 3, len(y_true)))
        terms[:, low] = _log_difference(self.link, a[low], b[low], hessian)

        # Above it, the reflected link at -b and -a, which swaps both margins
        swapped = _log_difference(self.link.reflect(), -b[high], -a[high], hessian)
        terms[:, high] = [swapped[i] for i in (0, 2, 1, 3, 5, 4, 6)[: len(terms)]]
        return terms

    def _adjacent_margins(self, y_true, raw_prediction, thresholds, missing):
        """Return the margins of the thresholds above and below each class.
        The threshold that an end class lacks is ``missing`` above and its
        opposite below.
        """
        padded = np.concatenate([[-missing], thresholds, [missing]])
        upper, lower = padded[y_true + 1], padded[y_true]
        if raw_prediction.ndim == 1:
            return upper - raw_prediction, lower - raw_prediction
        rows, top = np.arange(len(y_true)), len(thresholds) - 1
        a = upper - raw_prediction[rows, np.minimum(y_true, top)]
        b = lower - raw_prediction[rows, np.maximum(y_true - 1, 0)]
        return a, b

    def _gradients(self, y_true, raw_prediction, n_thresholds, rate_a, rate_b):
        """Return the gradients in the projection and the thresholds from the rates.
        The weighted rates at both margins give ``dl/da = -F'(a) / P`` at
        threshold ``y`` and ``dl/db = F'(b) / P`` at threshold ``y - 1``.
        """
        has_a, has_b = y_true < n_thresholds, y_true > 0
        threshold_gradient = np.bincount(
            y_true[has_b] - 1, rate_b[has_b], n_thresholds
        ) - np.bincount(y_true[has_a], rate_a[has_a], n_thresholds)
        if raw_prediction.ndim == 1:
            return rate_a - rate_b, threshold_gradient
        gradient = np.zeros_like(raw_prediction)
        gradient[has_a, y_true[has_a]] = rate_a[has_a]
        gradient[has_b, y_true[has_b] - 1] = -rate_b[has_b]
        return gradient, threshold_gradient


class HalfSequentialLoss(BaseLoss):
    """Half deviance loss of the sequential model ``P(Y = k | Y >= k) = F(eta_k)``.

    This is the stopping ratio model. A sample of class ``y`` passes the
    thresholds below its class and stops at threshold ``y``, so its loss is
    ``-sum_{k < y} log(1 - F(eta_k)) - log F(eta_y)``, without the last term in
    the last class, a sum of conditional binary losses, each in log space. The
    continuation ratio ``P(Y > k | Y >= k) = F(-eta_k)`` is this loss with the
    reflected link ``1 - F(-t)``, so with the logit, probit and cauchit links
    both ratios are the same model. The thresholds are free, since each
    conditional binary model has its own intercept.

    Parameters
    ----------
    link : {"logit", "probit", "cloglog", "loglog", "cauchit"} or BaseLink, \
            default="logit"
        Link function, the inverse of ``F``.

    Attributes
    ----------
    link : BaseLink
        The link function.

    References
    ----------
    .. [1] G. Tutz, "Sequential models in categorical regression",
       Computational Statistics & Data Analysis, vol. 11, no. 3, pp. 275-295,
       1991.
    """

    decision = "mode"
    ordered_thresholds = False

    def __init__(self, link: str | BaseLink = "logit"):
        self.link = get_link(link)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(link={self.link.name!r})"

    @property
    def is_convex(self) -> bool:
        return self.link.is_log_concave

    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        log_proba, rate = self._terms(y_true, raw_prediction, thresholds, (0, 1))
        loss = -log_proba.sum(axis=1)
        # Derivative of each term in eta, where deta/df = -1 and deta/dtheta = 1
        g = -rate
        if sample_weight is not None:
            loss *= sample_weight
            g *= sample_weight[:, None]
        return loss, _projection_gradient(g, raw_prediction), g.sum(axis=0)

    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        rate, curvature = self._terms(y_true, raw_prediction, thresholds, (1, 2))
        grad, hess = rate.sum(axis=1), -curvature.sum(axis=1)
        if sample_weight is not None:
            grad *= sample_weight
            hess *= sample_weight
        return grad, hess

    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        # Differentiate each conditional term twice in its margin
        rate, curvature = self._terms(y_true, raw_prediction, thresholds, (1, 2))
        g, curvature = -rate, -curvature
        if sample_weight is not None:
            g *= sample_weight[:, None]
            curvature *= sample_weight[:, None]
        hessp = _separable_hessp(curvature, raw_prediction)
        return _projection_gradient(g, raw_prediction), g.sum(axis=0), hessp

    def predict_cumproba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        """Predict cumulative class probabilities.

        They are ``1 - prod_{j <= k} (1 - F(eta_j))``.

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
            log_sf = self.link.logsf(_margins(raw_prediction, thresholds))
        return -np.expm1(np.cumsum(log_sf, axis=1))

    def fit_intercept_only(
        self,
        y_true: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the thresholds of an intercept-only model.

        They are ``F^{-1}`` of the stopping frequency at each threshold.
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
        counts = _class_masses(y_true, n_classes, sample_weight)
        at_risk = np.cumsum(counts[::-1])[::-1]
        return _link_of_share(self.link, counts[:-1], at_risk[1:], at_risk[:-1])

    def _terms(self, y_true, raw_prediction, thresholds, orders):
        """Return derivatives of the given orders of each conditional log-probability.
        Entry ``(i, k)`` is the event of sample ``i`` at threshold ``k``,
        passing it below the class and stopping at it at the class, and it is 0
        above the class, where there is no event.
        """
        # Find the margins of the thresholds passed and of those stopped at
        eta = _margins(raw_prediction, thresholds)
        steps = np.arange(len(thresholds))
        passed = np.flatnonzero(y_true[:, None] > steps)
        stopped = np.flatnonzero(y_true[:, None] == steps)
        eta_passed, eta_stopped = eta.ravel()[passed], eta.ravel()[stopped]

        # Evaluate each side only where it applies
        link = self.link
        functions = [
            (link.logsf, link.logcdf),
            (link.dlogsf, link.dlogcdf),
            (link.d2logsf, link.d2logcdf),
        ]
        terms = np.zeros((len(orders), eta.size))
        for term, order in zip(terms, orders):
            term[passed] = functions[order][0](eta_passed)
            term[stopped] = functions[order][1](eta_stopped)
        return terms.reshape(len(orders), *eta.shape)


class HalfAdjacentLoss(BaseLoss):
    """Half deviance loss of the adjacent categories model.

    The model is ``P(Y = k | k <= Y <= k + 1) = F(eta_k)``, so the probability
    of class ``j`` is proportional to
    ``prod_{k < j} (1 - F(eta_k)) * prod_{k >= j} F(eta_k)``, whose logarithm
    is a sum of log-probabilities without cancellation, and the loss is
    ``-log P(Y = y)``. With the logit link the log-probabilities are
    ``j * f - sum_{k < j} theta_k`` up to a constant, a multinomial logit
    restricted to ordered classes and the only convex case. The thresholds are
    free, since every ratio has its own intercept.

    Parameters
    ----------
    link : {"logit", "probit", "cloglog", "loglog", "cauchit"} or BaseLink, \
            default="logit"
        Link function, the inverse of ``F``.

    Attributes
    ----------
    link : BaseLink
        The link function.

    References
    ----------
    .. [1] A. Agresti, "Analysis of Ordinal Categorical Data", 2nd ed., Wiley,
       2010.
    """

    decision = "mode"
    ordered_thresholds = False

    def __init__(self, link: str | BaseLink = "logit"):
        self.link = get_link(link)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(link={self.link.name!r})"

    @property
    def is_convex(self) -> bool:
        return self.link.name == "logit"

    def loss_gradient(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eta = _margins(raw_prediction, thresholds)
        loss, g, _ = self._margin_derivatives(y_true, eta, hessian=False)
        if sample_weight is not None:
            loss *= sample_weight
            g *= sample_weight[:, None]
        return loss, _projection_gradient(g, raw_prediction), g.sum(axis=0)

    def gradient_hessian(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        eta = _margins(raw_prediction, thresholds)
        _, g, margin_hessp = self._margin_derivatives(y_true, eta, hessian=True)
        # Every margin moves by -1 when f moves by 1
        grad, hess = -g.sum(axis=1), margin_hessp(np.ones_like(eta)).sum(axis=1)
        if sample_weight is not None:
            grad *= sample_weight
            hess *= sample_weight
        return grad, hess

    def gradient_hessian_product(
        self,
        y_true: np.ndarray,
        raw_prediction: np.ndarray,
        thresholds: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]:
        # Differentiate the loss twice in the margins of every threshold
        eta = _margins(raw_prediction, thresholds)
        _, g, margin_hessp = self._margin_derivatives(y_true, eta, hessian=True)
        if sample_weight is not None:
            g *= sample_weight[:, None]

        def hessp(v_f, v_thresholds):
            # Apply the hessian in the margins to the change of every margin
            terms = margin_hessp(_margins(v_f, v_thresholds))
            if sample_weight is not None:
                terms *= sample_weight[:, None]
            return _projection_gradient(terms, v_f), terms.sum(axis=0)

        return _projection_gradient(g, raw_prediction), g.sum(axis=0), hessp

    def predict_cumproba(
        self, raw_prediction: np.ndarray, thresholds: np.ndarray
    ) -> np.ndarray:
        # Margins between extreme finite floats overflow to infinities, exact here
        with np.errstate(over="ignore"):
            eta = _margins(raw_prediction, thresholds)
        return self._class_proba(eta)[1]

    def fit_intercept_only(
        self,
        y_true: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute the thresholds of an intercept-only model.

        They are ``F^{-1}`` of the share of each class in its adjacent pair.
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
        counts = _class_masses(y_true, n_classes, sample_weight)
        return _link_of_share(
            self.link, counts[:-1], counts[1:], counts[:-1] + counts[1:]
        )

    def _margin_derivatives(self, y_true, eta, hessian):
        """Return the loss, its gradient in the margins and its hessian product.
        The product is a function that multiplies the hessian in the margins by a
        direction, or None without ``hessian``.
        """
        # Take a loss that vanishes from P(Y != y), which keeps its precision
        log_proba, lower, upper = self._class_proba(eta)
        rows, zero = np.arange(len(y_true)), np.zeros((len(y_true), 1))
        rest = np.hstack([zero, lower])[rows, y_true]
        rest += np.hstack([upper, zero])[rows, y_true]
        with np.errstate(divide="ignore", invalid="ignore"):
            loss = np.where(rest < 0.5, -np.log1p(-rest), -log_proba[rows, y_true])

        # Multiply the rate of log((1 - F) / F) by a nonzero residual P(Y > k) - [y > k]
        passed = y_true[:, None] > np.arange(eta.shape[1])
        residual = np.where(passed, -lower, upper)
        link = self.link
        rate = link.dlogsf(eta) - link.dlogcdf(eta)
        with np.errstate(invalid="ignore"):
            gradient = np.where(residual == 0.0, 0.0, rate * residual)
        if not hessian:
            return loss, gradient, None

        # An infinite rate leaves P(Y <= k) or P(Y > k) at 0, which cancels its pairs
        curvature = link.d2logsf(eta) - link.d2logcdf(eta)
        with np.errstate(invalid="ignore"):
            curved = np.where(residual == 0.0, 0.0, curvature * residual)
        rate = np.where(np.isinf(rate), 0.0, rate)

        def margin_hessp(direction):
            # Entry (k, l) adds rate_k * rate_l * P(Y > max) * P(Y <= min)
            moved = rate * direction
            up_to = np.cumsum(moved * lower, axis=1)
            beyond = np.cumsum((moved * upper)[:, ::-1], axis=1)[:, ::-1]
            beyond = np.hstack([beyond[:, 1:], np.zeros((len(eta), 1))])
            product = curved * direction
            product += rate * (upper * up_to + lower * beyond)
            return product

        return loss, gradient, margin_hessp

    def _class_proba(self, eta):
        """Return the log-probability of each class, ``P(Y <= k)`` and ``P(Y > k)``."""
        # Add the logarithms of passing the thresholds below and stopping at the rest
        zero = np.zeros((len(eta), 1))
        passed = np.cumsum(self.link.logsf(eta), axis=1)
        stopped = np.cumsum(self.link.logcdf(eta)[:, ::-1], axis=1)[:, ::-1]
        joint = np.hstack([zero, passed]) + np.hstack([stopped, zero])

        # Sums of masses from each end stay exact where the probabilities are tiny
        joint -= joint.max(axis=1, keepdims=True)
        masses = np.exp(joint)
        below = np.cumsum(masses, axis=1)
        above = np.cumsum(masses[:, ::-1], axis=1)[:, ::-1]
        log_proba = joint - np.log(below[:, -1:])
        return log_proba, below[:, :-1] / below[:, -1:], above[:, 1:] / above[:, :1]


_THRESHOLD_LOSSES = {
    "all_threshold": AllThresholdLoss,
    "immediate_threshold": ImmediateThresholdLoss,
}

_FAMILIES = ("cumulative", "sratio", "cratio", "adjacent")


def get_ordinal_loss(
    loss: str,
    *,
    family: str = "cumulative",
    link: str | BaseLink = "logit",
    margin: str | BaseMargin = "logistic",
) -> BaseLoss:
    """Build the loss of a threshold model from its parameter vocabulary.

    Parameters
    ----------
    loss : {"log_loss", "all_threshold", "immediate_threshold"}
        Loss function. ``"log_loss"`` is the negative log-likelihood, and
        ``"all_threshold"`` and ``"immediate_threshold"`` are the threshold
        losses of Rennie and Srebro, only available in the cumulative family.

    family : {"cumulative", "sratio", "cratio", "adjacent"}, \
            default="cumulative"
        Model family. ``"cumulative"`` is the cumulative model, ``"sratio"``
        the stopping ratio model, ``"cratio"`` the continuation ratio model and
        ``"adjacent"`` the adjacent categories model.

    link : {"logit", "probit", "cloglog", "loglog", "cauchit"} or BaseLink, \
            default="logit"
        Link function. Only used with ``loss="log_loss"``.

    margin : {"logistic", "exponential", "smooth_hinge", "squared_hinge"} or \
            BaseMargin, default="logistic"
        Margin penalty function of the threshold losses. Only used with
        ``loss="all_threshold"`` and ``loss="immediate_threshold"``.

    Returns
    -------
    loss : BaseLoss
        The loss.

    Raises
    ------
    ValueError
        If ``loss`` or ``family`` is unknown, if a family other than
        ``"cumulative"`` or a link other than ``"logit"`` comes with a threshold
        loss, or if a margin other than ``"logistic"`` comes with
        ``loss="log_loss"``.
    """
    if family not in _FAMILIES:
        raise ValueError(
            f"Unknown family {family!r}. Valid families are {list(_FAMILIES)}."
        )
    if loss == "log_loss":
        if get_margin(margin).name != "logistic":
            raise ValueError(
                f"margin={margin!r} is only used by the threshold losses, "
                "not by loss='log_loss'."
            )
        if family == "cumulative":
            return HalfCumulativeLoss(link)
        if family == "adjacent":
            return HalfAdjacentLoss(link)
        # The continuation ratio is the stopping ratio with the reflected link
        return HalfSequentialLoss(
            get_link(link).reflect() if family == "cratio" else link
        )
    if loss not in _THRESHOLD_LOSSES:
        raise ValueError(
            f"Unknown loss {loss!r}. Valid losses are "
            f"{['log_loss', *_THRESHOLD_LOSSES]}."
        )
    if family != "cumulative":
        raise ValueError(
            f"family={family!r} is only used by loss='log_loss', not by loss={loss!r}."
        )
    if get_link(link).name != "logit":
        raise ValueError(
            f"link={link!r} is only used by loss='log_loss', not by loss={loss!r}."
        )
    return _THRESHOLD_LOSSES[loss](margin)
