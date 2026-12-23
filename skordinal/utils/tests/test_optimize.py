"""Tests for the optimization utilities."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import OptimizeResult
from sklearn.exceptions import ConvergenceWarning

from skordinal.utils.optimize import _check_optimize_result, _fista, _newton_cg


@pytest.mark.parametrize("lipschitz", [2.0, 1e4])
@pytest.mark.parametrize(
    "ordered, thresholds",
    [
        pytest.param(True, [0.2, 0.2, 0.2], id="ordered"),
        pytest.param(False, [0.3, 0.1, 0.2], id="free"),
    ],
)
def test_fista_quadratic_proximal_point(ordered, thresholds, lipschitz):
    """On a unit quadratic FISTA stops at the shrunk and projected center from any L."""
    # Define a unit quadratic around a center
    center = np.array([1.5, -0.2, 0.3, 0.1, 0.2])

    def fun(x):
        """Return half the squared distance to the center and its gradient."""
        return 0.5 * (x - center) @ (x - center), x - center

    # Run FISTA with an l1 penalty on the first two coordinates
    result = _fista(
        fun,
        np.zeros(5),
        n_coef=2,
        l1=0.5,
        ordered=ordered,
        lipschitz=lipschitz,
        maxiter=1000,
        tol=1e-15,
    )

    # Check the shrunk coefficients and the projected thresholds
    assert result.status == 0
    assert_allclose(result.x, [1.0, 0.0, *thresholds])


def test_fista_stops_on_largest_entry():
    """FISTA stops on the largest entry of the gradient mapping, not on its norm."""
    # Step from 0 to the center, each entry under tol and the L1 and L2 norms over it
    center = np.full(2, 0.8e-3)

    def fun(x):
        """Return half the squared distance to the center and its gradient."""
        return 0.5 * (x - center) @ (x - center), x - center

    # Stop after the first step, whose gradient mapping is the gradient at the start
    result = _fista(
        fun,
        np.zeros(2),
        n_coef=0,
        l1=0.0,
        ordered=False,
        lipschitz=1.0,
        maxiter=10,
        tol=1e-3,
    )

    assert (result.status, result.nit) == (0, 1)


def test_fista_first_steps_without_momentum():
    """FISTA takes its first two steps without momentum, as y1 = x0 and y2 = x1."""
    # Define a linear loss, whose zero curvature accepts each step at once
    a = np.array([1.0, -2.0])

    def fun(x):
        """Return the inner product of a and x and its gradient."""
        return a @ x, a

    # Run two iterations, where L falls from 1 to 0.9 and then to 0.81
    result = _fista(
        fun,
        np.zeros(2),
        n_coef=0,
        l1=0.0,
        ordered=False,
        lipschitz=1.0,
        maxiter=2,
        tol=1e-8,
    )

    # Check two gradient steps from the start, without extrapolation
    assert result.status == 1
    assert_allclose(result.x, -a / 0.9 - a / 0.81)


def test_fista_restarts_outside_domain():
    """FISTA restarts where the extrapolated point leaves the domain of the loss."""

    # Define a loss that is infinite outside the positive reals
    def fun(x):
        """Return x - 0.1 log(x) and its gradient, infinite outside x > 0."""
        if np.any(x <= 0.0):
            return np.inf, np.full_like(x, np.nan)
        return (x - 0.1 * np.log(x)).sum(), 1.0 - 0.1 / x

    # Run FISTA from a point far from the minimum at 0.1
    result = _fista(
        fun,
        np.array([10.0]),
        n_coef=0,
        l1=0.0,
        ordered=False,
        lipschitz=1.0,
        maxiter=2000,
        tol=1e-9,
    )

    # Check that it converges to the minimum
    assert result.status == 0
    assert_allclose(result.x, [0.1])


def test_fista_keeps_tied_thresholds():
    """At a minimum whose thresholds tie FISTA returns the start exactly."""
    # Start at the center of a unit quadratic with seven equal thresholds
    center = np.full(7, 0.1)

    def fun(x):
        """Return half the squared distance to the center and its gradient."""
        return 0.5 * (x - center) @ (x - center), x - center

    # Run FISTA from the center, where the gradient is zero
    result = _fista(
        fun,
        center,
        n_coef=0,
        l1=0.0,
        ordered=True,
        lipschitz=1.0,
        maxiter=10,
        tol=1e-8,
    )

    assert result.status == 0
    assert_array_equal(result.x, center)


def test_fista_line_search_failure():
    """A gradient that is not finite stops FISTA at the start without a search."""
    # Define a loss whose gradient is always NaN, counting its evaluations
    evaluations = 0

    def fun(x):
        """Return the squared norm of x and a NaN gradient."""
        nonlocal evaluations
        evaluations += 1
        return (x**2).sum(), np.full_like(x, np.nan)

    # Run FISTA from a point of finite loss
    result = _fista(
        fun,
        np.ones(2),
        n_coef=1,
        l1=0.1,
        ordered=False,
        lipschitz=1.0,
        maxiter=10,
        tol=1e-8,
    )

    # Check the failure before any step, after the one evaluation at the start
    assert (result.status, result.message, result.nit) == (
        2,
        "The backtracking line search failed.",
        0,
    )
    assert_array_equal(result.x, [1.0, 1.0])
    assert evaluations == 1


def test_newton_cg_stops_below_tol():
    """Newton-CG stops where no entry of the gradient exceeds tol."""
    # Draw a regression problem
    rng = np.random.RandomState(0)
    A = rng.standard_normal((30, 5))
    b = rng.standard_normal(30)

    # Define the mean log cosh loss, its gradient and its Hessian product
    def func_grad(x):
        """Return the mean of log(cosh) of the residuals and its gradient."""
        residual = A @ x - b
        return np.logaddexp(residual, -residual).mean(), A.T @ np.tanh(residual) / 30

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        curvature = 1.0 / np.cosh(A @ x - b) ** 2
        return func_grad(x)[1], lambda p: A.T @ (curvature * (A @ p)) / 30

    # Run Newton-CG and check that it stops below tol at the value it returns
    result = _newton_cg(grad_hess, func_grad, np.zeros(5), tol=1e-8, maxiter=200)

    assert result.status == 0
    assert np.abs(func_grad(result.x)[1]).max() <= 1e-8
    assert result.fun == func_grad(result.x)[0]


def test_newton_cg_stops_on_largest_entry():
    """Newton-CG stops on the largest entry of the gradient, not on its norm."""
    # Start with each entry of the gradient under tol and its L1 and L2 norms over it
    center = np.full(2, 0.8e-3)

    def func_grad(x):
        """Return half the squared distance to the center and its gradient."""
        return 0.5 * (x - center) @ (x - center), x - center

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        return x - center, lambda p: p

    # Stop before the first iteration
    result = _newton_cg(grad_hess, func_grad, np.zeros(2), tol=1e-3, maxiter=10)

    assert (result.status, result.nit) == (0, 0)


def test_newton_cg_stops_at_maxiter():
    """Newton-CG returns status 1 and its iteration count when maxiter stops it."""

    def func_grad(x):
        """Return a quartic bowl and its gradient."""
        return (x**4).sum(), 4 * x**3

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        return 4 * x**3, lambda p: 12 * x**2 * p

    result = _newton_cg(grad_hess, func_grad, np.full(3, 5.0), tol=1e-12, maxiter=2)

    assert (result.status, result.nit) == (1, 2)


def test_newton_cg_negative_curvature():
    """A negative curvature in the first inner iteration takes the steepest descent."""

    def func_grad(x):
        """Return -cos(x) and its gradient."""
        return -np.cos(x).sum(), np.sin(x)

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        return np.sin(x), lambda p: np.cos(x) * p

    result = _newton_cg(grad_hess, func_grad, np.array([2.5]), tol=1e-10, maxiter=50)

    assert result.status == 0
    # The solver stops once the gradient, the sine of x, is below tol
    assert_allclose(result.x, [0.0], atol=1e-10)


def test_newton_cg_vanishing_curvature():
    """A vanishing curvature ends the conjugate gradient with the step found so far."""

    def func_grad(x):
        """Return half the square of x0 plus log(cosh(x1)) and its gradient."""
        value = 0.5 * x[0] ** 2 + np.logaddexp(x[1], -x[1]) - np.log(2.0)
        return value, np.array([x[0], np.tanh(x[1])])

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        curvature = np.array([1.0, 1.0 / np.cosh(x[1]) ** 2])
        return func_grad(x)[1], lambda p: curvature * p

    # Start far along x1, where a curvature of about 2e-17 ends the inner loop early
    x0 = np.array([1.0, 20.0])

    # Finish with the full step accepted where the losses differ only by rounding
    result = _newton_cg(grad_hess, func_grad, x0, tol=1e-10, maxiter=50)

    assert result.status == 0
    # The gradient nears x itself at the minimum, so x ends below tol
    assert_allclose(result.x, [0.0, 0.0], atol=1e-10)


def test_newton_cg_line_search_failure():
    """A huge singular Hessian fails both line searches without a step or a warning."""
    # Define a singular quadratic whose scale defeats both line searches
    A = np.array([[1.0, 2.0], [2.0, 4.0]]) * 1e30
    b = np.array([1.0, 2.0])

    def func_grad(x):
        """Return the quadratic form of A minus b times x, and its gradient."""
        return 0.5 * x @ A @ x - b @ x, A @ x - b

    def grad_hess(x):
        """Return the gradient at x and the product of its Hessian with a vector."""
        return A @ x - b, lambda p: A @ p

    # Run Newton-CG, which reports the failure only in its result
    result = _newton_cg(
        grad_hess, func_grad, np.array([-2.0, 1.0]), tol=1e-10, maxiter=100
    )

    # Check the failure status and the unchanged start
    assert (result.status, result.message, result.nit) == (
        2,
        "The line search failed.",
        0,
    )
    assert_array_equal(result.x, [-2.0, 1.0])


def test_cor_converged_returns_nit_without_warning():
    """A converged result returns its iteration count and does not warn."""
    result = OptimizeResult(nit=3, status=0, message="CONVERGENCE")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        assert _check_optimize_result("lbfgs", result, 10) == 3


def test_check_optimize_result_clips_nit():
    """An iteration count above max_iter, as L-BFGS-B gives with 0, is clipped."""
    result = OptimizeResult(nit=1, status=1, message="STOP")
    with pytest.warns(ConvergenceWarning, match=r"after 0 iteration\(s\)"):
        assert _check_optimize_result("lbfgs", result, 0) == 0


@pytest.mark.parametrize("solver", ["lbfgs", "newton-cg"])
def test_cor_warning_names_solver_iterations_and_reason(solver):
    """The warning names the solver, its iterations, its status and SciPy's reason."""
    result = OptimizeResult(nit=2, status=2, message="ABNORMAL")
    expected = (
        rf"^{solver} failed to converge after 2 iteration\(s\) \(status=2\):\n"
        "ABNORMAL"
    )
    with pytest.warns(ConvergenceWarning, match=expected):
        assert _check_optimize_result(solver, result, 10) == 2


@pytest.mark.parametrize(
    "nit, max_iter, advised",
    [(1, 1, True), (1, None, False), (2, 10, False)],
    ids=["used-up", "no-max-iter", "stopped-early"],
)
def test_cor_advises_max_iter_only_when_used_up(nit, max_iter, advised):
    """Raising max_iter is advised only when the solver used all its iterations."""
    result = OptimizeResult(nit=nit, status=1, message="STOP")
    with pytest.warns(ConvergenceWarning) as record:
        _check_optimize_result("lbfgs", result, max_iter)

    message = str(record[0].message)
    assert ("Increase the number of iterations" in message) is advised
    assert "scale the data" in message
