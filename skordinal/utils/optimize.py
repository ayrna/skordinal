"""Solvers and convergence checks shared by the estimators."""

import warnings

import numpy as np
from scipy.optimize import OptimizeResult, isotonic_regression
from scipy.optimize._linesearch import (
    LineSearchWarning,
    line_search_wolfe1,
    line_search_wolfe2,
)
from sklearn.exceptions import ConvergenceWarning


def _fista(fun, x0, args=(), *, n_coef, l1, ordered, lipschitz, maxiter, tol):
    """Minimize ``fun`` plus ``l1`` times the L1 norm of the first ``n_coef`` entries.
    It runs FISTA (Beck and Teboulle 2009). ``fun(x, *args)`` returns the value
    and gradient of the smooth part. The proximal step soft-thresholds those
    entries and, if ``ordered``, projects the rest onto the non-decreasing
    vectors. Each iteration multiplies ``L``, which starts at ``lipschitz``, by
    0.9 and, while the step does not decrease enough, sets it to twice the
    curvature along the step, as TFOCS does, so the step grows again where the
    paper only shortens it, or doubles it where ``fun`` is infinite at the new
    point, as in ensmallen and regreg. The curvature comes from the values and,
    once the value changes by less than ``1e-10`` of its size, from the
    gradients, as in TFOCS, since rounding then hides the decrease. The momentum
    is the paper's, as in jaxopt and apg, whose steps also grow, and the first
    extrapolation comes at the third iteration, after ``y1 = x0`` and
    ``y2 = x1`` as in the paper, jaxopt, ensmallen and FASTA. The momentum
    restarts where a step opposes the previous one, the gradient scheme of
    O'Donoghue and Candès (2015) from the current iterate, as in FASTA and
    ensmallen. It also restarts where ``fun`` is infinite at the extrapolated
    point, which can leave the domain of a likelihood. The FISTA references
    assume a smooth part finite everywhere, and the ordinal packages ordinalNet,
    ordinal and VGAM halve their steps toward the last point in the domain,
    which the restart takes at once. It stops when no entry of the gradient
    mapping, ``L`` times the step from the extrapolated point, exceeds ``tol``,
    as in ProximalAlgorithms.jl, which is the gradient where no penalty or order
    is active, or after ``maxiter`` iterations, since the paper gives no
    stopping rule. It stops with status 2, without counting the iteration, where
    the backtracking fails, at once where the gradient is not finite and
    otherwise once ``L`` is not finite. It returns an ``OptimizeResult``.
    """
    # Start at x0 with no momentum, L at lipschitz and curvatures from values
    x = x_prev = np.array(x0, dtype=np.float64)
    value_x, grad_x = fun(x, *args)
    objective = value_x + l1 * np.abs(x[:n_coef]).sum()
    momentum, L = 0.0, lipschitz
    by_value = True
    status, message = 1, "Maximum number of iterations reached."
    n_iter = 0
    while n_iter < maxiter:
        n_iter += 1

        # Extrapolate where the momentum moves off x, restarting where it is not finite
        next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
        if momentum <= 1.0:
            y, value_y, grad_y = x, value_x, grad_x
        else:
            y = x + (momentum - 1.0) / next_momentum * (x - x_prev)
            value_y, grad_y = fun(y, *args)
            if not np.isfinite(value_y):
                y, next_momentum = x, 1.0
                value_y, grad_y = value_x, grad_x

        # Lower L by a tenth, then raise it until the proximal step decreases enough
        L *= 0.9
        while np.isfinite(L) and np.isfinite(grad_y).all():
            z = y - grad_y / L
            candidate = z.copy()
            shrunk = np.maximum(np.abs(z[:n_coef]) - l1 / L, 0.0)
            candidate[:n_coef] = np.sign(z[:n_coef]) * shrunk
            if ordered and not (z[n_coef + 1 :] >= z[n_coef:-1]).all():
                candidate[n_coef:] = isotonic_regression(z[n_coef:]).x
            step = candidate - y
            value, grad = fun(candidate, *args)
            squared = step @ step
            if squared == 0.0:
                break

            # Measure the curvature by values, or by gradients once values stall
            if not np.isfinite(value):
                curvature = np.inf
            elif by_value:
                curvature = 2.0 * (value - value_y - grad_y @ step) / squared
                by_value = abs(value - value_y) >= 1e-10 * max(abs(value), abs(value_y))
            else:
                curvature = 2.0 * (grad - grad_y) @ step / squared
            if curvature <= L:
                break
            L = 2.0 * (curvature if np.isfinite(curvature) else L)
        else:
            return OptimizeResult(
                x=x,
                fun=objective,
                nit=n_iter - 1,
                status=2,
                message="The backtracking line search failed.",
            )

        # Restart the momentum where the step opposes the previous one
        if step @ (candidate - x) < 0.0:
            next_momentum = 1.0

        # Accept the step and stop when the gradient mapping is below tol
        x_prev, x, momentum = x, candidate, next_momentum
        value_x, grad_x = value, grad
        objective = value_x + l1 * np.abs(x[:n_coef]).sum()
        if L * np.abs(step).max() <= tol:
            status, message = 0, "The gradient mapping is below tol."
            break
    return OptimizeResult(
        x=x, fun=objective, nit=n_iter, status=status, message=message
    )


def _newton_cg(grad_hess, func_grad, x0, args=(), *, tol, maxiter, maxinner=200):
    """Minimize a function with the Newton-CG of scikit-learn.
    It is a copy of ``sklearn.utils.optimize._newton_cg`` of scikit-learn 1.9.1
    with its ``_cg`` and ``_line_search_wolfe12`` in one function.
    ``grad_hess(x, *args)`` returns the gradient and the function that
    multiplies a vector by the Hessian, as there. ``func_grad(x, *args)``
    returns the value and the gradient, which the losses compute together and
    the line search needs at the same point, so it is evaluated once per point,
    where scikit-learn takes ``func`` and ``grad``. It works on NumPy arrays
    only, always searches the line, and returns an ``OptimizeResult`` instead of
    warning or printing, so it silences the ``LineSearchWarning`` of
    ``line_search_wolfe2``, the fallback search, as SciPy's own Newton-CG does.
    It calls SciPy's ``line_search_wolfe1``, as scikit-learn 1.8.0 does, where
    1.9 copies it only to write ``@`` for ``np.dot``. It sums the absolute
    values of the gradient where scikit-learn calls ``scipy.linalg.norm``, which
    raises where the gradient is not finite, a case in which this copy rejects
    the full step. With a negative curvature in the first inner iteration it
    takes the steepest descent, as SciPy does, where scikit-learn takes its
    opposite, an ascent that its convex losses never meet. Each iteration solves
    the Newton system by conjugate gradient, until the L1 norm of the residual
    is below ``min(0.5, sqrt(g)) * g``, with ``g`` that of the gradient, or the
    curvature along the direction is not positive or at most ``16 * eps`` times
    its squared norm, and takes a step that meets the Wolfe conditions, or the
    last step that the fallback search tries when it runs out of iterations. It
    stops when no entry of the gradient exceeds ``tol``, after ``maxiter``
    iterations, or with status 2 when both line searches fail.
    """
    # Cache the last value and gradient, which the line searches ask for separately
    last = []

    def func(x):
        if not (last and np.array_equal(last[0], x)):
            last[:] = [x.copy(), *func_grad(x, *args)]
        return last[1]

    def grad(x):
        func(x)
        return last[2]

    # Start at x0 with the curvature floor of the conjugate gradient
    eps = 16 * np.finfo(np.float64).eps
    xk = np.array(x0, dtype=np.float64)
    old_fval, old_old_fval = func(xk), None
    status, message = 1, "Maximum number of iterations reached."
    k = 0
    while k < maxiter:
        # Stop when no entry of the gradient exceeds tol
        fgrad, fhess_p = grad_hess(xk, *args)
        absgrad = np.abs(fgrad)
        if absgrad.max() <= tol:
            status, message = 0, "The gradient is below tol."
            break

        # Solve the Newton system by conjugate gradient, without the Hessian itself
        maggrad = absgrad.sum()
        termcond = min(0.5, np.sqrt(maggrad)) * maggrad
        xsupi = np.zeros_like(fgrad)
        ri = fgrad.copy()
        psupi = -ri
        dri0 = psupi_norm2 = ri @ ri
        i = 0
        while i <= maxinner and np.abs(ri).sum() > termcond:
            Ap = fhess_p(psupi)
            curv = psupi @ Ap
            if 0 <= curv <= eps * psupi_norm2:
                break
            if curv < 0:
                if i == 0:
                    # Fall back to the steepest descent, as SciPy does
                    xsupi += dri0 / -curv * psupi
                break
            alphai = dri0 / curv
            xsupi += alphai * psupi
            ri += alphai * Ap
            dri1 = ri @ ri
            betai = dri1 / dri0
            psupi = -ri + betai * psupi
            psupi_norm2 = dri1 + betai**2 * psupi_norm2
            i += 1
            dri0 = dri1

        # Take a step that meets the Wolfe conditions
        ret = line_search_wolfe1(func, grad, xk, xsupi, fgrad, old_fval, old_old_fval)
        if ret[0] is None:
            # Accept the full step where the loss differences are around rounding
            fval = func(xk + xsupi)
            if abs(fval - old_fval) <= abs(old_fval * eps):
                new_grad = grad(xk + xsupi)
                if np.abs(new_grad).sum() < maggrad:
                    ret = (1.0, None, None, fval, old_fval, new_grad)
        if ret[0] is None:
            # Fall back to SciPy's other search without its warning, as SciPy does
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", LineSearchWarning)
                ret = line_search_wolfe2(
                    func, grad, xk, xsupi, fgrad, old_fval, old_old_fval
                )
        if ret[0] is None:
            status, message = 2, "The line search failed."
            break
        alphak, _, _, old_fval, old_old_fval, _ = ret
        xk += alphak * xsupi
        k += 1
    return OptimizeResult(x=xk, fun=old_fval, nit=k, status=status, message=message)


def _check_optimize_result(solver, result, max_iter=None):
    """Warn as scikit-learn if ``result`` did not converge and return its ``nit``.
    The count is at most ``max_iter``, clipped as there, since SciPy's L-BFGS-B
    still runs one iteration with ``maxiter=0``. It is a copy of
    ``sklearn.utils.optimize._check_optimize_result`` of scikit-learn 1.9.1,
    identical in 1.8.0, apart from taking any ``solver`` name, not only
    ``"lbfgs"``, and having no ``extra_warning_msg``.
    """
    # Clip the count as scikit-learn does
    n_iter = result.nit if max_iter is None else min(result.nit, max_iter)

    # Warn with the solver, its iterations, its status and its reason
    if result.status != 0:
        warning_msg = (
            f"{solver} failed to converge after {n_iter} iteration(s) "
            f"(status={result.status}):\n"
            f"{result.message}\n"
        )

        # Advise more iterations only when the solver used them all
        if max_iter is not None and n_iter == max_iter:
            warning_msg += (
                "\nIncrease the number of iterations to improve the "
                f"convergence (max_iter={max_iter})."
            )

        # Advise scaling the data, as scikit-learn always does
        warning_msg += (
            "\nYou might also want to scale the data as shown in:\n"
            "    https://scikit-learn.org/stable/modules/preprocessing.html"
        )
        warnings.warn(warning_msg, ConvergenceWarning, stacklevel=2)

    return n_iter
