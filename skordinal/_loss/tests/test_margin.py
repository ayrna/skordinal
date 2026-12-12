"""Tests for the margin penalty functions of the threshold losses."""

import math

import numpy as np
import pytest
import scipy.optimize
from numpy.testing import assert_allclose, assert_array_equal
from sklearn._loss.tests.test_loss import numerical_derivative

from skordinal._loss import (
    ExponentialMargin,
    LogisticMargin,
    SmoothHingeMargin,
    get_margin,
)
from skordinal._loss.margin import _MARGINS

FORMULAS = {
    "logistic": {
        "phi": lambda z: math.log1p(math.exp(-z)),
        "dphi": lambda z: -1.0 / (1.0 + math.exp(z)),
        "d2phi": lambda z: 1.0 / ((1.0 + math.exp(-z)) * (1.0 + math.exp(z))),
        "cumproba": lambda eta: 1.0 / (1.0 + math.exp(-eta)),
    },
    "exponential": {
        "phi": lambda z: math.exp(-z),
        "dphi": lambda z: -math.exp(-z),
        "d2phi": lambda z: math.exp(-z),
        "cumproba": lambda eta: 1.0 / (1.0 + math.exp(-2.0 * eta)),
    },
    "smooth_hinge": {
        "phi": lambda z: 0.5 - z if z <= 0.0 else 0.5 * max(0.0, 1.0 - z) ** 2,
        "dphi": lambda z: -min(1.0, max(0.0, 1.0 - z)),
        "d2phi": lambda z: float(0.0 < z < 1.0),
    },
    "squared_hinge": {
        "phi": lambda z: max(0.0, 1.0 - z) ** 2,
        "dphi": lambda z: -2.0 * max(0.0, 1.0 - z),
        "d2phi": lambda z: 2.0 * (z < 1.0),
    },
}
MARGINS = list(_MARGINS)


@pytest.fixture
def z():
    """Return signed margins on both sides of zero that miss the kinks of the hinges."""
    return np.linspace(-6.0, 6.0, 25) + 0.05


@pytest.mark.parametrize("name", MARGINS)
def test_margin_formulas(name, z):
    """Every method follows its formula, cumproba only where it exists."""
    margin, formulas = get_margin(name), FORMULAS[name]
    dphi, d2phi = margin.derivatives(z)
    values = {"phi": margin.phi(z), "dphi": dphi, "d2phi": d2phi}
    if margin.is_probabilistic:
        values["cumproba"] = margin.cumproba(z)

    assert values.keys() == formulas.keys()
    for method, value in values.items():
        assert_allclose(value, np.vectorize(formulas[method])(z))


@pytest.mark.parametrize("name", MARGINS)
def test_margin_derivatives_numerically(name, z):
    """derivatives match central differences of phi and dphi."""
    margin = get_margin(name)

    dphi, d2phi = margin.derivatives(z)

    assert_allclose(dphi, numerical_derivative(margin.phi, z, eps=1e-3))
    numeric_d2phi = numerical_derivative(
        lambda x: margin.derivatives(x)[0], z, eps=1e-3
    )
    assert_allclose(d2phi, numeric_d2phi)


@pytest.mark.parametrize("name", MARGINS)
def test_margin_has_hessian(name, z):
    """has_hessian tells whether phi'' vanishes only where phi' does."""
    margin = get_margin(name)

    dphi, d2phi = margin.derivatives(z)

    assert margin.has_hessian == (not np.any((d2phi == 0.0) & (dphi != 0.0)))


@pytest.mark.parametrize("name", MARGINS)
def test_margin_gradient_hessian(name, z):
    """gradient_hessian differentiates ``phi(s * eta)`` with respect to ``eta``."""
    margin, formulas = get_margin(name), FORMULAS[name]
    # Alternate sides so that margins of both signs lie above their threshold
    above = np.arange(z.size) % 2 == 1
    s = np.where(above, -1.0, 1.0)

    grad, hess = margin.gradient_hessian(z, above)

    assert_allclose(grad, s * np.vectorize(formulas["dphi"])(s * z))
    assert_allclose(hess, np.vectorize(formulas["d2phi"])(s * z))


@pytest.mark.parametrize("name", MARGINS)
def test_margin_optimal_threshold(name):
    """optimal_threshold minimizes the block term and is non-decreasing."""
    margin = get_margin(name)
    log_ratio = np.linspace(-6.0, 6.0, 13)

    def block_term(t, num):
        """Return the block term of a threshold with mass ``num`` below and 1 above."""
        return num * margin.phi(t) + margin.phi(-t)

    thresholds = margin.optimal_threshold(log_ratio)

    assert np.all(np.diff(thresholds) >= 0.0)
    for num, threshold in zip(np.exp(log_ratio), thresholds):
        result = scipy.optimize.minimize_scalar(block_term, args=(num,))
        # Brent's method finds the minimizer to about 3e-8
        assert_allclose(threshold, result.x, atol=1e-7)


@pytest.mark.filterwarnings("error")
def test_logistic_margin_extremes():
    """The logistic margin keeps its relative precision far from zero, silently."""
    z = np.array([-800.0, -40.0, 40.0, 800.0])
    tail = np.exp(-40.0)
    margin = LogisticMargin()

    phi, cumproba = margin.phi(z), margin.cumproba(z)
    dphi, d2phi = margin.derivatives(z)
    grad, hess = margin.gradient_hessian(z, z < 0.0)

    assert_allclose(phi, [800.0, 40.0, tail, 0.0])
    assert_allclose(dphi, [-1.0, -1.0, -tail, 0.0])
    assert_allclose(d2phi, [0.0, tail, tail, 0.0])
    assert_allclose(cumproba, [0.0, tail, 1.0, 1.0])
    assert_allclose(grad, [0.0, tail, -tail, 0.0])
    assert_allclose(hess, [0.0, tail, tail, 0.0])


@pytest.mark.filterwarnings("error")
def test_exponential_margin_cumproba_extremes():
    """The exponential estimate is 0 and 1 at the largest finite margins, silently."""
    largest = np.finfo(np.float64).max

    cumproba = ExponentialMargin().cumproba(np.array([-largest, largest]))

    assert_array_equal(cumproba, [0.0, 1.0])


@pytest.mark.filterwarnings("error")
def test_smooth_hinge_margin_extremes():
    """The smooth hinge is exact up to the largest finite margins, silently."""
    largest = np.finfo(np.float64).max
    z = np.array([-largest, -1e200, 1e200, largest])

    phi = SmoothHingeMargin().phi(z)

    assert_array_equal(phi, [largest, 1e200, 0.0, 0.0])


@pytest.mark.parametrize("name", MARGINS)
def test_get_margin(name):
    """A name gives the shared margin of that name, and a margin gives itself."""
    margin = get_margin(name)
    assert get_margin(name) is margin
    assert margin.name == name
    assert get_margin(margin) is margin


def test_get_margin_unknown():
    """An unknown name raises a ValueError."""
    with pytest.raises(ValueError, match="Unknown margin 'hinge'"):
        get_margin("hinge")
