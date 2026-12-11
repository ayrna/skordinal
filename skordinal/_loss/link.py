"""Module contains classes for invertible (and differentiable) link functions."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.special import erfcx, expit, exprel, log_expit, log_ndtr, logit, ndtr, ndtri

_SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)
_LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)
_LOG_PI = np.log(np.pi)


class BaseLink(ABC):
    """Abstract base class for differentiable, invertible link functions.

    The inverse link ``h`` is a cumulative distribution function ``F``, so the
    link ``g`` is its quantile function ``F^{-1}``. ``F(t)`` is the probability
    of the event below a threshold whose margin is ``t``, so the likelihood
    losses also need ``log F``, ``log(1 - F)`` and their first two derivatives.
    A link writes them in closed forms that keep their relative precision in
    both tails, so the losses need no probability floor. The survival side
    follows from the reflected link ``G(t) = 1 - F(-t)``, since
    ``1 - F(t) = G(-t)``.

    Attributes
    ----------
    name : str
        Name that :func:`get_link` resolves.

    is_log_concave : bool
        Whether the density ``F'`` is log-concave, which makes the cumulative
        and sequential losses convex.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Name that :func:`get_link` resolves."""

    @property
    @abstractmethod
    def is_log_concave(self) -> bool:
        """Whether the density ``F'`` is log-concave."""

    @abstractmethod
    def reflect(self) -> BaseLink:
        """Return the reflected link, ``G(t) = 1 - F(-t)``.

        Returns
        -------
        BaseLink
            The link whose inverse is ``G``.
        """

    @abstractmethod
    def link(self, y_pred: np.ndarray) -> np.ndarray:
        """Compute the link function g(y_pred).

        The link function maps (predicted) target values to raw predictions,
        i.e. `g(y_pred) = raw_prediction`.

        Parameters
        ----------
        y_pred : array
            Predicted target values.

        Returns
        -------
        array
            Output array, element-wise link function.
        """

    @abstractmethod
    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        """Compute the inverse link function h(raw_prediction).

        The inverse link function maps raw predictions to predicted target
        values, i.e. `h(raw_prediction) = y_pred`.

        Parameters
        ----------
        raw_prediction : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise inverse link function.
        """

    @abstractmethod
    def logcdf(self, t: np.ndarray) -> np.ndarray:
        """Compute ``log F(t)``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise ``log F(t)``.
        """

    def logsf(self, t: np.ndarray) -> np.ndarray:
        """Compute ``log(1 - F(t))``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise ``log(1 - F(t))``.
        """
        return self.reflect().logcdf(-t)

    @abstractmethod
    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        """Compute the first derivative of ``log F(t)``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise ``F'(t) / F(t)``.
        """

    def dlogsf(self, t: np.ndarray) -> np.ndarray:
        """Compute the first derivative of ``log(1 - F(t))``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise ``-F'(t) / (1 - F(t))``.
        """
        return -self.reflect().dlogcdf(-t)

    @abstractmethod
    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        """Compute the second derivative of ``log F(t)``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise second derivative of ``log F(t)``.
        """

    def d2logsf(self, t: np.ndarray) -> np.ndarray:
        """Compute the second derivative of ``log(1 - F(t))``.

        Parameters
        ----------
        t : array
            Raw prediction values (in link space).

        Returns
        -------
        array
            Output array, element-wise second derivative of ``log(1 - F(t))``.
        """
        return self.reflect().d2logcdf(-t)


class LogitLink(BaseLink):
    """The logit link function g(x)=logit(x)."""

    name = "logit"
    is_log_concave = True

    def reflect(self) -> BaseLink:
        return self

    def link(self, y_pred: np.ndarray) -> np.ndarray:
        return logit(y_pred)

    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        return expit(raw_prediction)

    def logcdf(self, t: np.ndarray) -> np.ndarray:
        return log_expit(t)

    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        return expit(-t)

    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        # Evaluate only the smaller sigmoid, whose complement cancels nothing
        p = expit(-np.abs(t))
        return -p * (1.0 - p)


class ProbitLink(BaseLink):
    """The probit link function g(x)=Phi^{-1}(x).

    ``Phi`` is the standard normal distribution function and ``phi`` its
    density. ``phi(t) / Phi(t)`` comes from ``erfcx``, so it has no 0/0 where
    ``Phi`` underflows. Where ``erfcx`` overflows ``Phi`` is 1 and the ratio is
    ``phi``, and below ``t = -1e8``, where ``erfcx`` is subnormal, the ratio is
    ``-t`` to the rounding. The second derivative needs its sum with ``t``,
    which below ``t = -30`` comes, with the ratio itself, from the asymptotic
    series of the inverse Mills ratio, since the two terms cancel there.
    """

    name = "probit"
    is_log_concave = True

    def reflect(self) -> BaseLink:
        return self

    def link(self, y_pred: np.ndarray) -> np.ndarray:
        return ndtri(y_pred)

    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        return ndtr(raw_prediction)

    def logcdf(self, t: np.ndarray) -> np.ndarray:
        return log_ndtr(t)

    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        # Take the density where erfcx overflows, since Phi is 1 there
        with np.errstate(over="ignore", divide="ignore"):
            scaled = erfcx(-t / np.sqrt(2.0))
            density = np.exp(-0.5 * t * t - _LOG_SQRT_2PI)
            ratio = np.where(np.isinf(scaled), density, _SQRT_2_OVER_PI / scaled)

        # Take -t far in the lower tail, where its next term is below the rounding
        return np.where(t < -1e8, -t, ratio)

    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        ratio = self.dlogcdf(t)
        # The series below replaces every entry that overflows here
        with np.errstate(over="ignore"):
            out = np.asarray(-ratio * (t + ratio))

        # Take the sum of t and the ratio from its series where the two cancel
        far = t < -30.0
        inv_x = -1.0 / t[far]
        inv2 = inv_x * inv_x
        tail = (
            1.0
            + inv2
            * (-2.0 + inv2 * (10.0 + inv2 * (-74.0 + inv2 * (706.0 - inv2 * 8162.0))))
        ) * inv_x
        out[far] = (t[far] - tail) * tail
        return out


class CloglogLink(BaseLink):
    """The complementary log-log link function g(x)=log(-log(1-x)).

    With ``w = exp(t)`` and ``exprel(x) = (exp(x) - 1) / x``, which is 1 at 0,
    ``F = w * exprel(-w)`` and ``F' / F = 1 / exprel(w)``, so ``log F`` nears
    ``t`` and ``F' / F`` nears 1 where ``w`` underflows. The derivative of
    ``F' / F`` is ``F' / F`` times ``1 - w / (1 - exp(-w))``, which takes its
    series below ``w = 0.1``, where its two terms cancel. Where ``exprel(w)``
    overflows ``1 - exp(-w)`` is 1, so ``F' / F`` is ``exp(t - w)``. An overflow
    of ``w`` gives the limit of every method.
    """

    name = "cloglog"
    is_log_concave = True

    def reflect(self) -> BaseLink:
        return _LINKS["loglog"]

    def link(self, y_pred: np.ndarray) -> np.ndarray:
        return np.log(-np.log1p(-y_pred))

    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return -np.expm1(-np.exp(raw_prediction))

    def logcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            w = np.exp(t)
            # Switch to log1p at log 2 as log1mexp does, before t and the factor cancel
            return np.where(
                w > np.log(2.0), np.log1p(-np.exp(-w)), t + np.log(exprel(-w))
            )

    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            w = np.exp(t)
            scaled = exprel(w)
            # Take exp(t - w) where only exprel overflows, 1 / inf where w does too
            return np.where(
                np.isinf(scaled) & np.isfinite(w), np.exp(t - w), 1.0 / scaled
            )

    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore"):
            w = np.exp(t)
            small = np.where(w < 0.1, w, 0.0)
            series = -small * (
                0.5
                + small
                * (
                    1.0 / 12.0
                    - small**2
                    * (1.0 / 720.0 - small**2 * (1.0 / 30240.0 - small**2 / 1209600.0))
                )
            )
            factor = np.where(w < 0.1, series, 1.0 - w / -np.expm1(-w))
            # Return the limit zero where w is infinite and the product undefined
            return np.where(np.isinf(w), 0.0, factor * self.dlogcdf(t))


class LoglogLink(BaseLink):
    """The log-log link function g(x)=-log(-log(x)).

    It is the complementary log-log link reflected. An overflow of ``exp(-t)``
    gives the limit of every method.
    """

    name = "loglog"
    is_log_concave = True

    def reflect(self) -> BaseLink:
        return _LINKS["cloglog"]

    def link(self, y_pred: np.ndarray) -> np.ndarray:
        return -np.log(-np.log(y_pred))

    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.exp(-np.exp(-raw_prediction))

    def logcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return -np.exp(-t)

    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return np.exp(-t)

    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            return -np.exp(-t)


class CauchitLink(BaseLink):
    """The cauchit link function g(x)=tan(pi*(x-1/2)).

    The link is ``-1 / tan(pi * x)`` below 1/4 and ``1 / tan(pi * (1 - x))``
    above 3/4, where ``x - 1/2`` loses the digits of ``x`` or of ``1 - x``.
    ``F(t) = arctan2(1, -t) / pi`` keeps its relative precision in the lower
    tail, where ``1/2 + arctan(t) / pi`` cancels, and ``log F`` goes through
    ``log1p`` in the upper one. ``1 + t^2`` enters as two factors
    ``hypot(1, t)``, so the derivatives keep their precision up to the largest
    double. The Cauchy density is not log-concave, so no likelihood loss is
    convex with this link.
    """

    name = "cauchit"
    is_log_concave = False

    def reflect(self) -> BaseLink:
        return self

    def link(self, y_pred: np.ndarray) -> np.ndarray:
        # Take the cotangent of the distance to the nearer end in the outer quarters
        near = np.minimum(y_pred, 1.0 - y_pred)
        with np.errstate(divide="ignore", over="ignore"):
            tail = np.copysign(1.0 / np.tan(np.pi * near), y_pred - 0.5)
        return np.where(near < 0.25, tail, np.tan(np.pi * (y_pred - 0.5)))

    def inverse(self, raw_prediction: np.ndarray) -> np.ndarray:
        return np.arctan2(1.0, -raw_prediction) / np.pi

    def logcdf(self, t: np.ndarray) -> np.ndarray:
        # The angle is pi times F of minus the absolute margin, on either side
        angle = np.arctan2(1.0, np.abs(t))
        with np.errstate(divide="ignore"):
            return np.where(t > 0.0, np.log1p(-angle / np.pi), np.log(angle) - _LOG_PI)

    def dlogcdf(self, t: np.ndarray) -> np.ndarray:
        h = np.hypot(1.0, t)
        # Where the product overflows the ratio underflows to 0, its limit
        with np.errstate(over="ignore"):
            return 1.0 / (h * (h * np.arctan2(1.0, -t)))

    def d2logcdf(self, t: np.ndarray) -> np.ndarray:
        ratio = self.dlogcdf(t)
        h = np.hypot(1.0, t)
        return -ratio * (2.0 * (t / h) / h + ratio)


_LINKS = {
    link.name: link
    for link in (LogitLink(), ProbitLink(), CloglogLink(), LoglogLink(), CauchitLink())
}


def get_link(link: str | BaseLink) -> BaseLink:
    """Get a link from string.

    Names resolve to shared instances, since links are stateless.

    Parameters
    ----------
    link : {"logit", "probit", "cloglog", "loglog", "cauchit"} or BaseLink
        Link function as string. If a BaseLink, it is returned as is.

    Returns
    -------
    link : BaseLink
        The link.

    Raises
    ------
    ValueError
        If ``link`` is an unknown name.
    """
    if isinstance(link, BaseLink):
        return link
    if link not in _LINKS:
        raise ValueError(
            f"Unknown link {link!r}; valid links are "
            f"{', '.join(repr(name) for name in _LINKS)}."
        )
    return _LINKS[link]
