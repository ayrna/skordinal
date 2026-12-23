"""Tests for the loss of the threshold linear models."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn._loss.tests.test_loss import numerical_derivative

from skordinal._loss import get_ordinal_loss
from skordinal._loss.link import _LINKS
from skordinal._loss.margin import _MARGINS
from skordinal.linear_model._linear_loss import LinearModelLoss

LOSS_PARAMS = [
    *(
        {"loss": "log_loss", "family": family, "link": link}
        for family in ("cumulative", "sratio", "cratio", "adjacent")
        for link in _LINKS
    ),
    *(
        {"loss": loss, "margin": margin}
        for loss in ("all_threshold", "immediate_threshold")
        for margin in _MARGINS
    ),
]

NONPARALLEL = {
    "parallel": None,
    "free": np.ones(3, dtype=bool),
    "mask": np.array([True, False, True]),
}

DERIVATIVE_CASES = [
    pytest.param(
        params,
        structure,
        reparametrize,
        id="-".join([*params.values(), structure, str(reparametrize)]),
    )
    for params in LOSS_PARAMS
    for structure in NONPARALLEL
    for reparametrize in (False, True)
    if not reparametrize
    or (structure == "parallel" and get_ordinal_loss(**params).ordered_thresholds)
]


@pytest.mark.parametrize(
    "structure, n_coef, reparametrize",
    [
        ("parallel", 3, False),
        ("parallel", 3, True),
        ("free", 9, False),
        ("mask", 7, False),
    ],
)
def test_linear_loss_init_zero_coef(structure, n_coef, reparametrize):
    """init_zero_coef starts at zero coefficients and the given thresholds."""
    loss = LinearModelLoss(
        get_ordinal_loss("log_loss"), 3, NONPARALLEL[structure], reparametrize
    )
    X = np.ones((5, 3))

    coef = loss.init_zero_coef(X, np.array([-1.0, 0.5, 0.5]))
    weights, thresholds, raw_prediction = loss.weight_thresholds_raw(coef, X)

    assert coef.shape == (n_coef + 3,)
    assert_array_equal(coef[:n_coef], 0.0)
    assert weights.shape == ((3,) if structure == "parallel" else (3, 3))
    assert raw_prediction.shape == ((5,) if structure == "parallel" else (5, 3))
    # A tie stays as given unless its parameter would have no gradient
    assert_allclose(thresholds, [-1.0, 0.5, 0.5001 if reparametrize else 0.5])


@pytest.mark.parametrize("params, structure, reparametrize", DERIVATIVE_CASES)
def test_linear_loss_gradient_hessian(params, structure, reparametrize):
    """The gradient and the Hessian match central differences of the weighted loss."""
    # Draw weighted data and small coefficients, which keep non-parallel models ordered
    rng = np.random.RandomState(0)
    X = rng.standard_normal((40, 3))
    args = (X, rng.randint(4, size=40), rng.uniform(0.5, 2.0, size=40), 0.7)
    loss = LinearModelLoss(
        get_ordinal_loss(**params), 3, NONPARALLEL[structure], reparametrize
    )
    coef = loss.init_zero_coef(X, np.array([-1.0, 0.2, 1.1]))
    coef[:-3] = 0.05 * rng.standard_normal(len(coef) - 3)
    direction = rng.standard_normal(len(coef))

    # Compute the gradient and the curvature through the methods of the solvers
    gradient = loss.loss_gradient(coef, *args)[1]
    grad, hessp = loss.gradient_hessian_product(coef, *args)

    # Move each coefficient alone, and all of them along the direction
    numeric_gradient = numerical_derivative(
        lambda steps: np.array(
            [loss.loss_gradient(moved, *args)[0] for moved in coef + np.diag(steps)]
        ),
        np.zeros_like(coef),
        eps=1e-5,
    )
    numeric_product = numerical_derivative(
        lambda step: loss.loss_gradient(coef + step * direction, *args)[1],
        0.0,
        eps=1e-5,
    )

    # Expect both methods of the solvers to give the same gradient
    assert_allclose(grad, gradient)

    # Rounding by 1e-15 over steps of 1e-5 errs by about 1e-10
    assert_allclose(numeric_gradient, gradient, atol=1e-9)
    assert_allclose(numeric_product, hessp(direction), atol=1e-9)

    # Expect the full Hessian, defined in the thresholds, to give the same curvature
    if not reparametrize:
        grad_again, hessian = loss.gradient_hessian(coef, *args)
        assert_allclose(grad_again, gradient)
        assert_allclose(hessian @ direction, hessp(direction))


def test_linear_loss_hessian_rejects_reparametrize():
    """The full Hessian rejects coefficients that end in threshold parameters."""
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 2, reparametrize=True)
    X, y = np.ones((3, 1)), np.array([0, 1, 2])

    with pytest.raises(ValueError, match="reparametrize must be False"):
        loss.gradient_hessian(loss.init_zero_coef(X, np.array([-1.0, 1.0])), X, y)


def test_linear_loss_hessian_close_thresholds():
    """The Hessian in the coefficients stays precise between close thresholds."""
    rng = np.random.RandomState(0)
    X, y = rng.standard_normal((50, 3)), np.ones(50, dtype=np.intp)
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 2)
    coef = np.array([0.1, -0.2, 0.3, 0.0, 1e-6])

    hessian = loss.gradient_hessian(coef, X, y)[1]
    hessp = loss.gradient_hessian_product(coef, X, y)[1]
    products = np.column_stack([hessp(unit)[:3] for unit in np.eye(5)[:3]])

    # The curvature in each margin, about 1e12, cancels to about 1 along the projection
    assert_allclose(hessian[:3, :3], products)


def test_linear_loss_huge_coefficients_without_penalty():
    """Without a penalty, coefficients whose square overflows keep the loss finite."""
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 2)
    X, y = np.zeros((4, 1)), np.array([0, 1, 1, 2])

    value, grad = loss.loss_gradient(np.array([1e200, -1.0, 1.0]), X, y)
    expected, expected_grad = loss.loss_gradient(np.array([0.0, -1.0, 1.0]), X, y)

    assert value == expected
    assert_array_equal(grad[1:], expected_grad[1:])


def test_linear_loss_overflowing_gradient():
    """A gradient that overflows gives an infinite loss and a zero gradient."""
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 1)
    X, y = np.full((4, 1), 1e308), np.zeros(4, dtype=np.intp)

    value, grad = loss.loss_gradient(np.zeros(2), X, y)

    assert value == np.inf
    assert_array_equal(grad, 0.0)


@pytest.mark.parametrize("structure", NONPARALLEL)
def test_linear_loss_l2_excludes_thresholds(structure):
    """The L2 term adds half its strength times the squared coefficients only."""
    rng = np.random.RandomState(0)
    X, y = rng.standard_normal((30, 3)), rng.randint(4, size=30)
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 3, NONPARALLEL[structure])
    coef = loss.init_zero_coef(X, np.array([-1.0, 0.2, 1.1]))
    n_coef = len(coef) - 3
    coef[:n_coef] = 0.05 * rng.standard_normal(n_coef)

    value, grad = loss.loss_gradient(coef, X, y, None, 0.7)
    unpenalized, grad_unpenalized = loss.loss_gradient(coef, X, y, None, 0.0)

    assert_allclose(value - unpenalized, 0.35 * coef[:n_coef] @ coef[:n_coef])
    assert_allclose(grad[:n_coef] - grad_unpenalized[:n_coef], 0.7 * coef[:n_coef])
    assert_array_equal(grad[n_coef:], grad_unpenalized[n_coef:])


def test_linear_loss_none_is_unit_weight():
    """No sample weights give the loss and the gradient of unit weights."""
    rng = np.random.RandomState(0)
    X, y = rng.standard_normal((30, 2)), rng.randint(3, size=30)
    loss = LinearModelLoss(get_ordinal_loss("log_loss"), 2)
    coef = np.array([0.3, -0.2, -0.5, 0.6])

    value, grad = loss.loss_gradient(coef, X, y, None, 0.1)
    weighted, grad_weighted = loss.loss_gradient(coef, X, y, np.ones(30), 0.1)

    assert_allclose(value, weighted)
    assert_allclose(grad, grad_weighted)
