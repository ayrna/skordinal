"""Tests for the losses of the threshold models."""

import warnings
from functools import partial

import numpy as np
import pytest
import scipy.optimize
from numpy.testing import assert_allclose, assert_array_equal
from sklearn._loss.tests.test_loss import numerical_derivative

from skordinal._loss import AllThresholdLoss, ImmediateThresholdLoss, get_margin
from skordinal._loss.tests.test_margin import FORMULAS, MARGINS
from skordinal.linear_model import LogisticAT, LogisticIT
from skordinal.utils.extmath import (
    _params_to_thresholds,
    _thresholds_grad,
    _thresholds_to_params,
)

LOSSES = [
    *(AllThresholdLoss(margin) for margin in MARGINS),
    *(ImmediateThresholdLoss(margin) for margin in MARGINS),
]
PROBABILISTIC = [loss for loss in LOSSES if loss.is_probabilistic]


@pytest.fixture(params=LOSSES, ids=repr)
def loss(request):
    """Return a threshold model loss, one of each class with each margin."""
    return request.param


@pytest.fixture(
    params=[
        pytest.param((1, 2, False), id="n1_K2"),
        pytest.param((1, 5, True), id="n1_K5_weighted"),
        pytest.param((30, 2, True), id="n30_K2_weighted"),
        pytest.param((30, 5, False), id="n30_K5"),
        pytest.param((30, 5, True), id="n30_K5_weighted"),
    ]
)
def problem(request):
    """Return a random problem in read-only arrays, not every class in its labels."""
    n_samples, n_classes, weighted = request.param
    arrays = make_problem(n_samples, n_classes, weighted=weighted)
    for array in arrays:
        if array is not None:
            array.flags.writeable = False
    return arrays


@pytest.fixture(params=["single", "per_threshold"])
def shaped_problem(request, problem):
    """Return the problem with one projection per sample, or one per threshold."""
    y, f, thresholds, sample_weight = problem
    if request.param == "per_threshold":
        # Lower the projection at each threshold, so that no margin crosses another
        steps = np.random.RandomState(2).uniform(0.0, 0.2, (len(y), len(thresholds)))
        f = f[:, None] - np.cumsum(steps, axis=1)
        f.flags.writeable = False
    return y, f, thresholds, sample_weight


@pytest.fixture(
    params=[
        pytest.param((2, False), id="K2"),
        pytest.param((3, True), id="K3-weighted"),
        pytest.param((5, False), id="K5"),
        pytest.param((5, True), id="K5-weighted"),
        pytest.param(None, id="K5-alternating"),
    ]
)
def intercept_problem(request):
    """Labels, weights and classes where every class has mass."""
    if request.param is not None:
        n_classes, weighted = request.param
        y, _, _, w = make_problem(30, n_classes, weighted=weighted, all_classes=True)
        return y, w, n_classes
    # Alternating class sizes force the immediate-threshold PAV to merge blocks
    y = np.repeat(np.arange(5), [10, 2, 10, 2, 10])
    return y, np.random.RandomState(1).uniform(0.5, 2.0, size=len(y)), 5


def make_problem(n_samples, n_classes, *, weighted=False, all_classes=False):
    """Return labels, projections growing with them, ordered thresholds and weights."""
    rng = np.random.RandomState(0)
    y = rng.randint(n_classes, size=n_samples)
    if all_classes:
        y[:n_classes] = np.arange(n_classes)
    # Projections grow with the label, as those of a fitted model do
    f = 0.5 * (y - (n_classes - 1) / 2) + rng.standard_normal(n_samples)
    thresholds = np.sort(rng.standard_normal(n_classes - 1))
    sample_weight = None
    if weighted:
        sample_weight = rng.uniform(0.5, 2.0, size=n_samples)
        # Zero a third of the weights, sparing the first n_classes samples
        sample_weight[n_classes::3] = 0.0
    return y.astype(np.intp), f, thresholds, sample_weight


def optimal_thresholds(loss, y, sample_weight, n_classes):
    """Return the minimiser of the loss at ``f = 0`` by L-BFGS-B from three starts."""
    f = np.zeros(len(y))

    def objective(params):
        theta = _params_to_thresholds(params)
        value, _, grad = loss.loss_gradient(y, f, theta, sample_weight)
        return value.sum(), _thresholds_grad(params, grad)

    results = [
        scipy.optimize.minimize(
            objective,
            _thresholds_to_params(np.linspace(low, high, n_classes - 1)),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 10_000},
        )
        for low, high in [(-2.0, 2.0), (0.5, 1.5), (-1.0, 0.0)]
    ]
    return _params_to_thresholds(min(results, key=lambda result: result.fun).x)


def naive_pav(num, den, optimal_threshold):
    """Return the ordered optima of the blocks of thresholds by naive merging."""
    blocks = [[k] for k in range(len(num))]
    while True:
        values = [
            optimal_threshold(np.log(num[b].sum() / den[b].sum())) for b in blocks
        ]
        unordered = [j for j in range(len(blocks) - 1) if values[j] > values[j + 1]]
        if not unordered:
            break
        # Merge the first pair out of order, adding its masses
        j = unordered[0]
        blocks[j : j + 2] = [blocks[j] + blocks[j + 1]]
    theta = np.empty(len(num))
    for block, value in zip(blocks, values):
        theta[block] = value
    return theta


def threshold_masses(loss, counts):
    """Return the masses on each side of every threshold from the per-class ones."""
    if isinstance(loss, AllThresholdLoss):
        return np.cumsum(counts)[:-1], np.cumsum(counts[::-1])[::-1][1:]
    return counts[:-1], counts[1:]


def column_derivatives(func, x, eps):
    """Return the derivatives of func in each column of x, whose rows do not mix."""

    def at_column(k, values):
        """Return func with column k of x set to values."""
        moved = x.copy()
        moved[:, k] = values
        return func(moved)

    return np.column_stack(
        [
            numerical_derivative(partial(at_column, k), x[:, k], eps)
            for k in range(x.shape[1])
        ]
    )


def test_loss_outputs(loss, problem):
    """Every output is float64, with an entry per sample or threshold."""
    y, f, thresholds, sample_weight = problem
    n, m = len(y), len(thresholds)
    args = (y, f, thresholds)

    # Compute every output
    value, grad, grad_thresholds = loss.loss_gradient(*args, sample_weight)

    # Check them by whether they have an entry per sample or per threshold
    per_sample = [
        loss.loss(*args, sample_weight),
        value,
        grad,
        *loss.gradient_hessian(*args, sample_weight),
    ]
    per_threshold = [grad_thresholds, loss.fit_intercept_only(y, m + 1, sample_weight)]
    assert all(a.shape == (n,) and a.dtype == np.float64 for a in per_sample)
    assert all(a.shape == (m,) and a.dtype == np.float64 for a in per_threshold)


def test_loss_methods_agree(loss, shaped_problem):
    """The methods agree on the loss and on the gradient."""
    y, f, thresholds, sample_weight = shaped_problem
    args = (y, f, thresholds, sample_weight)

    value, grad, _ = loss.loss_gradient(*args)

    # Compare loss with loss_gradient
    assert_array_equal(loss.loss(*args), value)

    # Compare gradient_hessian, which takes one projection, with loss_gradient
    if f.ndim == 1:
        assert_allclose(loss.gradient_hessian(*args)[0], grad)


def test_sample_weight_multiplies(loss, problem):
    """Sample weights multiply the loss, the gradients and the hessian."""
    y, f, thresholds, sample_weight = problem
    weight = np.full(len(y), 2.0) if sample_weight is None else sample_weight

    unweighted = loss.loss_gradient(y, f, thresholds)
    unit = loss.loss_gradient(y, f, thresholds, np.ones(len(y)))
    value, grad, _ = loss.loss_gradient(y, f, thresholds, weight)
    grad_alone, hess = loss.gradient_hessian(y, f, thresholds, weight)

    # Unit weights change nothing, and other weights multiply each sample
    for without, with_ones in zip(unweighted, unit):
        assert_array_equal(without, with_ones)
    value_ref, grad_ref, _ = unweighted
    grad_alone_ref, hess_ref = loss.gradient_hessian(y, f, thresholds)
    assert_allclose(value, weight * value_ref)
    assert_allclose(grad, weight * grad_ref)
    assert_allclose(grad_alone, weight * grad_alone_ref)
    assert_allclose(hess, weight * hess_ref)


def test_gradients_numerically(loss, shaped_problem):
    """Both gradients match central differences of the loss."""
    y, f, thresholds, sample_weight = shaped_problem

    _, grad, grad_thresholds = loss.loss_gradient(y, f, thresholds, sample_weight)

    # Move a whole column of projections at once, since each enters one sample
    numeric = column_derivatives(
        lambda moved: loss.loss(y, moved.reshape(f.shape), thresholds, sample_weight),
        f.reshape(len(y), -1),
        eps=1e-3,
    )
    # Rounding leaves up to about 2e-12 in the central differences of vanishing terms
    assert_allclose(grad, numeric.reshape(f.shape), atol=1e-11, equal_nan=False)

    # Differentiate the summed loss in each threshold, as a row of one sample
    numeric_thresholds = column_derivatives(
        lambda row: loss.loss(y, f, row[0], sample_weight).sum(keepdims=True),
        thresholds[None, :],
        eps=1e-3,
    )
    assert_allclose(grad_thresholds, numeric_thresholds[0], atol=1e-11, equal_nan=False)


def test_equal_projections_per_threshold(loss, problem):
    """A projection repeated at every threshold gives the outputs of a single one."""
    y, f, thresholds, sample_weight = problem
    m = len(thresholds)
    f_wide = np.repeat(f[:, None], m, axis=1)

    # Evaluate the loss and its gradients for both shapes
    value, grad, grad_thresholds = loss.loss_gradient(y, f, thresholds, sample_weight)
    value_wide, grad_wide, grad_thresholds_wide = loss.loss_gradient(
        y, f_wide, thresholds, sample_weight
    )

    # Compare per sample and threshold, a single projection moving every margin
    assert grad_wide.shape == (len(y), m)
    assert_allclose(value_wide, value)
    assert_allclose(grad_thresholds_wide, grad_thresholds)
    assert_allclose(grad_wide.sum(axis=1), grad)

    # Predict the same probabilities from both shapes
    if loss.is_probabilistic:
        assert_allclose(
            loss.predict_cumproba(f_wide, thresholds),
            loss.predict_cumproba(f, thresholds),
        )


@pytest.mark.parametrize("margin", MARGINS)
@pytest.mark.parametrize("loss_cls", [AllThresholdLoss, ImmediateThresholdLoss])
def test_threshold_loss_properties(loss_cls, margin):
    """A threshold loss predicts by thresholds and takes the rest from its margin."""
    loss = loss_cls(margin)

    assert loss.decision == "threshold"
    assert loss.is_convex and loss.ordered_thresholds
    assert loss.has_hessian == loss.margin.has_hessian
    assert loss.is_probabilistic == loss.margin.is_probabilistic


@pytest.mark.parametrize("n_samples, n_classes", [(1, 2), (1, 5), (30, 2), (30, 5)])
@pytest.mark.parametrize("loss", PROBABILISTIC, ids=repr)
def test_predict_proba(loss, n_samples, n_classes):
    """predict_cumproba is non-decreasing in [0, 1], predict_proba its differences."""
    _, f, thresholds, _ = make_problem(n_samples, n_classes)

    cumproba = loss.predict_cumproba(f, thresholds)
    proba = loss.predict_proba(f, thresholds)

    assert cumproba.shape == (n_samples, n_classes - 1)
    assert np.all((cumproba >= 0.0) & (cumproba <= 1.0))
    assert np.all(np.diff(cumproba, axis=1) >= 0.0)
    expected = np.diff(cumproba, axis=1, prepend=0.0, append=1.0)
    assert_allclose(proba, expected, atol=1e-12)


def test_loss_intercept_only(loss, intercept_problem):
    """fit_intercept_only is the ordered minimiser of the loss at ``f = 0``."""
    y, sample_weight, n_classes = intercept_problem

    theta = loss.fit_intercept_only(y, n_classes, sample_weight)

    assert theta.shape == (n_classes - 1,)
    assert np.all(np.diff(theta) >= 0.0)
    expected = optimal_thresholds(loss, y, sample_weight, n_classes)
    assert_allclose(theta, expected, atol=1e-6)


def test_fit_intercept_only_weight_scale(loss):
    """fit_intercept_only depends on the weights only through their ratios."""
    y, _, _, sample_weight = make_problem(30, 5, weighted=True, all_classes=True)
    # An empty class brings in the pseudo-count, which must scale with the weights
    y[y == 2] = 3

    theta = loss.fit_intercept_only(y, 5, sample_weight)
    scaled = loss.fit_intercept_only(y, 5, 0.01 * sample_weight)

    assert_allclose(scaled, theta, rtol=1e-12)


@pytest.mark.parametrize(
    "loss_cls, signs",
    [
        pytest.param(
            AllThresholdLoss,
            [[1, 1], [-1, 1], [-1, -1], [-1, 1], [1, 1], [-1, -1]],
            id="AllThresholdLoss",
        ),
        pytest.param(
            ImmediateThresholdLoss,
            [[1, 0], [-1, 1], [0, -1], [-1, 1], [1, 0], [0, -1]],
            id="ImmediateThresholdLoss",
        ),
    ],
)
@pytest.mark.parametrize("margin", MARGINS)
def test_loss_on_specific_values(loss_cls, signs, margin):
    """Losses, gradients, hessians and probabilities take known values."""
    # The last two samples lie far above both thresholds, misclassified and not
    y, f = np.array([0, 1, 2, 1, 0, 2]), np.array([0.3, -0.2, 1.1, 0.4, 40.0, 40.0])
    thresholds = np.array([-0.5, 0.8])
    w = np.array([1.0, 2.0, 0.5, 1.5, 1.0, 0.5])
    formulas = FORMULAS[margin]
    loss = loss_cls(margin)

    # Add the term of each sample and threshold, of sign s and absent where s is 0
    loss_ref, grad_f_ref, hess_ref = np.zeros(6), np.zeros(6), np.zeros(6)
    grad_t_ref = np.zeros(2)
    for i, k in np.ndindex(6, 2):
        s = signs[i][k]
        if s:
            z = s * (thresholds[k] - f[i])
            loss_ref[i] += w[i] * formulas["phi"](z)
            grad_f_ref[i] -= w[i] * s * formulas["dphi"](z)
            grad_t_ref[k] += w[i] * s * formulas["dphi"](z)
            hess_ref[i] += w[i] * formulas["d2phi"](z)

    # Compare the loss and its derivatives with the sums of the terms
    value, grad_f, grad_t = loss.loss_gradient(y, f, thresholds, w)
    _, hess = loss.gradient_hessian(y, f, thresholds, w)
    assert_allclose(value, loss_ref)
    assert_allclose(grad_f, grad_f_ref)
    assert_allclose(grad_t, grad_t_ref)
    assert_allclose(hess, hess_ref)

    # Compare the probabilities with the estimate of the margin
    if loss.is_probabilistic:
        cumproba_ref = np.vectorize(formulas["cumproba"])(thresholds - f[:, None])
        assert_allclose(loss.predict_cumproba(f, thresholds), cumproba_ref)


@pytest.mark.parametrize("margin", MARGINS)
def test_threshold_losses_with_two_classes(margin):
    """The all-threshold and immediate-threshold losses agree with two classes."""
    y, f, thresholds, w = make_problem(30, 2, weighted=True, all_classes=True)
    at, it = AllThresholdLoss(margin), ImmediateThresholdLoss(margin)
    args = (y, f, thresholds, w)

    for a, b in zip(at.loss_gradient(*args), it.loss_gradient(*args)):
        assert_allclose(a, b)
    assert_allclose(at.gradient_hessian(*args), it.gradient_hessian(*args))
    assert_allclose(at.fit_intercept_only(y, 2, w), it.fit_intercept_only(y, 2, w))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("loss", PROBABILISTIC, ids=repr)
def test_predict_cumproba_extremes(loss):
    """Margins that overflow give the exact limits 0 and 1, silently."""
    largest = np.finfo(np.float64).max
    f = np.array([largest, -largest])

    cumproba = loss.predict_cumproba(f, np.array([-largest, largest]))

    # A zero margin gives the distribution at zero, one half for a symmetric one
    middle = loss.predict_cumproba(np.zeros(1), np.zeros(1))[0, 0]
    assert_array_equal(cumproba, [[0.0, middle], [middle, 1.0]])


@pytest.mark.parametrize(
    "estimator_cls, loss_cls",
    [(LogisticAT, AllThresholdLoss), (LogisticIT, ImmediateThresholdLoss)],
    ids=["LogisticAT", "LogisticIT"],
)
@pytest.mark.parametrize("n_classes", [2, 3, 5])
@pytest.mark.parametrize("weighted", [False, True])
def test_logistic_estimators(estimator_cls, loss_cls, n_classes, weighted):
    """The logistic losses rebuild the objective and gradient of LogisticAT/IT."""
    rng = np.random.RandomState(0)
    n, p, alpha = 40, 3, 0.7
    X = rng.standard_normal((n, p))
    y = rng.randint(n_classes, size=n)
    coef, t = rng.standard_normal(p), rng.standard_normal(n_classes - 1)
    weight = rng.uniform(0.5, 2.0, size=n) if weighted else None

    J_ref, grad_ref = estimator_cls(alpha=alpha)._objective(
        np.concatenate([coef, t]),
        X,
        y,
        np.ones(n) if weight is None else weight,
        p,
        n_classes,
    )
    value, grad_f, grad_t = loss_cls("logistic").loss_gradient(
        y, X @ coef, _params_to_thresholds(t), weight
    )
    J = value.sum() / n + alpha / (2 * n) * (coef @ coef)
    grad_coef = X.T @ grad_f / n + alpha / n * coef
    grad = np.concatenate([grad_coef, _thresholds_grad(t, grad_t / n)])

    assert_allclose(J, J_ref, rtol=1e-12)
    assert_allclose(grad, grad_ref, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("n_classes", [3, 6])
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("margin", list(FORMULAS))
def test_pav(n_classes, seed, margin):
    """Immediate-threshold intercept-only thresholds match a naive isotonic merge."""
    rng = np.random.RandomState(seed)
    proportions = rng.dirichlet(np.full(n_classes, 0.7))
    y = np.concatenate([np.arange(n_classes), rng.choice(n_classes, 60, p=proportions)])
    w = rng.uniform(0.2, 3.0, size=len(y))

    theta = ImmediateThresholdLoss(margin).fit_intercept_only(y, n_classes, w)

    counts = np.bincount(y, w, n_classes)
    optimal_threshold = get_margin(margin).optimal_threshold
    assert_allclose(
        theta, naive_pav(counts[:-1], counts[1:], optimal_threshold), rtol=1e-10
    )


@pytest.mark.parametrize("loss", LOSSES, ids=repr)
@pytest.mark.parametrize(
    "missing", [[2], [0, 1], [4]], ids=["middle", "first_two", "last"]
)
@pytest.mark.parametrize("how", ["absent", "absent_unweighted", "zero_weight"])
def test_empty_classes(loss, missing, how):
    """Empty classes count as half a mean sample and give finite thresholds silently."""
    y, _, _, w = make_problem(30, 5, weighted=True, all_classes=True)
    empty = np.isin(y, missing)
    if how == "zero_weight":
        w[empty] = 0.0
    else:
        y[empty] = 3
    if how == "absent_unweighted":
        w = None
    counts = np.bincount(y, w, 5).astype(np.float64)
    n_weighted = len(y) if w is None else np.count_nonzero(w)
    counts[counts == 0.0] = 0.5 * counts.sum() / n_weighted
    num, den = threshold_masses(loss, counts)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        theta = loss.fit_intercept_only(y, 5, w)

    assert np.all(np.isfinite(theta)) and np.all(np.diff(theta) >= 0.0)
    expected = naive_pav(num, den, loss.margin.optimal_threshold)
    assert_allclose(theta, expected, rtol=1e-10)
