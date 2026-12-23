"""Tests for the losses of the threshold models."""

from functools import partial

import numpy as np
import pytest
import scipy.optimize
from numpy.testing import assert_allclose, assert_array_equal
from sklearn._loss.loss import HalfBinomialLoss
from sklearn._loss.loss import HalfMultinomialLoss as HalfMultinomialLoss_sklearn
from sklearn._loss.tests.test_loss import numerical_derivative

from skordinal._loss import (
    AllThresholdLoss,
    HalfAdjacentLoss,
    HalfCumulativeLoss,
    HalfSequentialLoss,
    ImmediateThresholdLoss,
    get_link,
    get_ordinal_loss,
)
from skordinal._loss.tests.test_link import LINKS, max_relative_error, mp_distribution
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
    *(HalfCumulativeLoss(link) for link in LINKS),
    *(HalfSequentialLoss(link) for link in LINKS),
    *(HalfAdjacentLoss(link) for link in LINKS),
]
LOSS_CLASSES = [
    AllThresholdLoss,
    ImmediateThresholdLoss,
    HalfCumulativeLoss,
    HalfSequentialLoss,
    HalfAdjacentLoss,
]
PROBABILISTIC = [loss for loss in LOSSES if loss.is_probabilistic]


@pytest.fixture(params=LOSSES, ids=repr)
def loss(request):
    """Return a threshold model loss, one of each class with each link or margin."""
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
        pytest.param((3, True), id="K3_weighted"),
        pytest.param((5, False), id="K5"),
        pytest.param((5, True), id="K5_weighted"),
    ]
)
def intercept_problem(request):
    """Return labels, weights and the number of classes, every class with mass."""
    n_classes, weighted = request.param
    y, _, _, sample_weight = make_problem(
        30, n_classes, weighted=weighted, all_classes=True
    )
    return y, sample_weight, n_classes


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
    """Return the minimizer of the loss at ``f = 0`` by L-BFGS-B from three starts."""
    f = np.zeros(len(y))
    ordered = loss.ordered_thresholds

    def objective(params):
        """Return the summed loss and its gradient in the free parameters."""
        theta = _params_to_thresholds(params) if ordered else params
        value, _, grad = loss.loss_gradient(y, f, theta, sample_weight)
        return value.sum(), _thresholds_grad(params, grad) if ordered else grad

    results = [
        scipy.optimize.minimize(
            objective,
            _thresholds_to_params(start) if ordered else start,
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 0.0, "gtol": 1e-12, "maxiter": 10_000},
        )
        for start in (
            np.linspace(low, high, n_classes - 1)
            for low, high in [(-2.0, 2.0), (0.5, 1.5), (-1.0, 0.0)]
        )
    ]
    best = min(results, key=lambda result: result.fun).x
    return _params_to_thresholds(best) if ordered else best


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


def mp_likelihood(mp, family, name, y, f, thresholds):
    """Return the likelihood loss of one sample and its two derivatives in ``f``."""
    # Take the distribution and its complement at each margin, with derivatives
    cdf, sf = [], []
    for theta in thresholds:
        F, S, pdf, dpdf = mp_distribution(mp, name, theta - f)
        cdf.append((F, -pdf, dpdf))
        sf.append((S, pdf, -dpdf))

    def log_of(value, first, second):
        """Return the logarithm of a function and its two derivatives."""
        rate = first / value
        return mp.log(value), rate, second / value - rate**2

    def total(terms):
        """Return the sum of terms, each a value and its two derivatives."""
        return tuple(sum(parts) for parts in zip(*terms))

    m = len(thresholds)
    if family == "cumulative":
        # Subtract distribution values below the median and complements above it
        upper = (cdf[y], sf[y]) if y < m else ((1, 0, 0), (0, 0, 0))
        lower = (cdf[y - 1], sf[y - 1]) if y > 0 else ((0, 0, 0), (1, 0, 0))
        if lower[0][0] < 0.5:
            log_proba = log_of(*(a - b for a, b in zip(upper[0], lower[0])))
        else:
            log_proba = log_of(*(b - a for a, b in zip(upper[1], lower[1])))
    elif family == "sratio":
        # Pass the thresholds below the class and stop at the one above it
        stop = [log_of(*cdf[y])] if y < m else []
        log_proba = total([log_of(*sf[k]) for k in range(y)] + stop)
    else:
        # Normalize the products of passing below each class and stopping above it
        joint = [
            total(
                [log_of(*sf[k]) for k in range(j)]
                + [log_of(*cdf[k]) for k in range(j, m)]
            )
            for j in range(m + 1)
        ]
        values, firsts, seconds = zip(*joint)
        norm = mp.log(sum(mp.exp(value) for value in values))
        proba = [mp.exp(value - norm) for value in values]
        mean = sum(p * d for p, d in zip(proba, firsts))
        curvature = sum(
            p * (s + (d - mean) ** 2) for p, d, s in zip(proba, firsts, seconds)
        )
        log_proba = (values[y] - norm, firsts[y] - mean, seconds[y] - curvature)
    return tuple(-term for term in log_proba)


def test_loss_outputs(loss, problem):
    """Every output is float64, with an entry per sample or threshold."""
    y, f, thresholds, sample_weight = problem
    n, m = len(y), len(thresholds)
    args = (y, f, thresholds)

    # Compute every output, a product of the hessian included
    value, grad, grad_thresholds = loss.loss_gradient(*args, sample_weight)
    grad_same, grad_thresholds_same, hessp = loss.gradient_hessian_product(
        *args, sample_weight
    )
    product, product_thresholds = hessp(np.ones(n), np.ones(m))

    # Check them by whether they have an entry per sample or per threshold
    per_sample = [
        loss.loss(*args, sample_weight),
        value,
        grad,
        *loss.gradient_hessian(*args, sample_weight),
        grad_same,
        product,
    ]
    per_threshold = [
        grad_thresholds,
        grad_thresholds_same,
        product_thresholds,
        loss.fit_intercept_only(y, m + 1, sample_weight),
    ]
    assert all(a.shape == (n,) and a.dtype == np.float64 for a in per_sample)
    assert all(a.shape == (m,) and a.dtype == np.float64 for a in per_threshold)


def test_loss_methods_agree(loss, shaped_problem):
    """The methods agree on the loss, on both gradients and on the hessian."""
    y, f, thresholds, sample_weight = shaped_problem
    args = (y, f, thresholds, sample_weight)

    value, grad, grad_thresholds = loss.loss_gradient(*args)
    grad_same, grad_thresholds_same, hessp = loss.gradient_hessian_product(*args)

    # Compare loss and gradient_hessian_product with loss_gradient
    assert_array_equal(loss.loss(*args), value)
    assert_array_equal(grad_same, grad)
    assert_array_equal(grad_thresholds_same, grad_thresholds)

    # Compare gradient_hessian, which takes one projection, with hessp
    if f.ndim == 1:
        grad_alone, hess = loss.gradient_hessian(*args)
        assert_allclose(grad_alone, grad)
        assert_allclose(hess, hessp(np.ones(len(y)), np.zeros(len(thresholds)))[0])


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


def test_hessian_product_numerically(loss, shaped_problem):
    """hessp matches central differences of both gradients along a direction."""
    y, f, thresholds, sample_weight = shaped_problem
    rng = np.random.RandomState(1)
    v_f = rng.standard_normal(f.shape)
    v_thresholds = rng.standard_normal(len(thresholds))

    # Multiply the hessian by the direction in projections and thresholds
    hessp = loss.gradient_hessian_product(y, f, thresholds, sample_weight)[2]
    product, product_thresholds = hessp(v_f, v_thresholds)

    # Differentiate each gradient along the direction
    def gradient_at(step, part):
        """Return output part of loss_gradient after a step along the direction."""
        moved = (y, f + step * v_f, thresholds + step * v_thresholds, sample_weight)
        return loss.loss_gradient(*moved)[part]

    numeric = numerical_derivative(partial(gradient_at, part=1), 0.0, eps=1e-3)
    numeric_thresholds = numerical_derivative(
        partial(gradient_at, part=2), 0.0, eps=1e-3
    )
    # Rounding leaves up to about 2e-12 in the central differences of vanishing terms
    assert_allclose(product, numeric, atol=1e-11, equal_nan=False)
    assert_allclose(product_thresholds, numeric_thresholds, atol=1e-11, equal_nan=False)


def test_equal_projections_per_threshold(loss, problem):
    """A projection repeated at every threshold gives the outputs of a single one."""
    y, f, thresholds, sample_weight = problem
    m = len(thresholds)
    rng = np.random.RandomState(1)
    v_f, v_thresholds = rng.standard_normal(len(y)), rng.standard_normal(m)
    f_wide = np.repeat(f[:, None], m, axis=1)
    v_wide = np.repeat(v_f[:, None], m, axis=1)

    # Evaluate the loss, its gradients and a product of the hessian for both shapes
    value, grad, grad_thresholds = loss.loss_gradient(y, f, thresholds, sample_weight)
    value_wide, grad_wide, grad_thresholds_wide = loss.loss_gradient(
        y, f_wide, thresholds, sample_weight
    )
    hessp = loss.gradient_hessian_product(y, f, thresholds, sample_weight)[2]
    hessp_wide = loss.gradient_hessian_product(y, f_wide, thresholds, sample_weight)[2]
    product, product_thresholds = hessp(v_f, v_thresholds)
    product_wide, product_thresholds_wide = hessp_wide(v_wide, v_thresholds)

    # Compare per sample and threshold, a single projection moving every margin
    assert grad_wide.shape == product_wide.shape == (len(y), m)
    assert_allclose(value_wide, value)
    assert_allclose(grad_thresholds_wide, grad_thresholds)
    assert_allclose(product_thresholds_wide, product_thresholds)
    assert_allclose(grad_wide.sum(axis=1), grad)
    assert_allclose(product_wide.sum(axis=1), product)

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


def test_is_convex(loss):
    """is_convex tells whether every hessian in the margins is positive semidefinite."""
    rng = np.random.RandomState(0)
    y = rng.randint(4, size=200).astype(np.intp)
    f, thresholds = 2.0 * rng.standard_normal((200, 3)), np.zeros(3)
    if loss.ordered_thresholds:
        # Ordered margins are the domain of the losses with ordered thresholds
        f = -np.sort(-f, axis=1)

    # Samples do not interact, so one product gives a column of every Hessian
    hessp = loss.gradient_hessian_product(y, f, thresholds)[2]
    columns = [hessp(np.tile(step, (200, 1)), np.zeros(3))[0] for step in np.eye(3)]
    eigenvalues = np.linalg.eigvalsh(np.stack(columns, axis=2))

    assert (eigenvalues.min() > -1e-10) == loss.is_convex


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


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("loss", PROBABILISTIC, ids=repr)
def test_predict_cumproba_extremes(loss):
    """Margins that overflow give the exact limits 0 and 1, silently."""
    largest = np.finfo(np.float64).max
    f = np.array([largest, -largest])

    cumproba = loss.predict_cumproba(f, np.array([-largest, largest]))

    # A zero margin gives the distribution at zero, one half for symmetric links
    middle = loss.predict_cumproba(np.zeros(1), np.zeros(1))[0, 0]
    assert_array_equal(cumproba, [[0.0, middle], [middle, 1.0]])


def test_loss_intercept_only(loss, intercept_problem):
    """fit_intercept_only returns the minimizer of the loss."""
    y, sample_weight, n_classes = intercept_problem

    theta = loss.fit_intercept_only(y, n_classes, sample_weight)

    expected = optimal_thresholds(loss, y, sample_weight, n_classes)
    # L-BFGS-B finds the minimizer to about 2e-8
    assert_allclose(theta, expected, atol=1e-7)
    if loss.ordered_thresholds:
        assert np.all(np.diff(theta) >= 0.0)


@pytest.mark.parametrize("loss_cls", LOSS_CLASSES)
def test_loss_intercept_only_weight_scale(loss_cls):
    """fit_intercept_only only depends on the ratios of the weights."""
    y, _, _, sample_weight = make_problem(30, 5, weighted=True, all_classes=True)
    # An empty class brings in the pseudo-count, which must scale with the weights
    y[y == 2] = 3
    loss = loss_cls()

    theta = loss.fit_intercept_only(y, 5, sample_weight)
    scaled = loss.fit_intercept_only(y, 5, 0.01 * sample_weight)

    assert_allclose(scaled, theta)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "missing",
    [
        pytest.param([2], id="middle"),
        pytest.param([0, 1], id="first_two"),
        pytest.param([4], id="last"),
    ],
)
@pytest.mark.parametrize("how", ["absent", "absent_unweighted", "zero_weight"])
@pytest.mark.parametrize("loss_cls", LOSS_CLASSES)
def test_loss_intercept_only_empty_classes(loss_cls, how, missing):
    """An empty class silently counts as half the mean positive weight."""
    y, _, _, w = make_problem(30, 5, weighted=True, all_classes=True)
    loss = loss_cls()

    # Empty the missing classes, moving their samples or zeroing their weights
    empty = np.isin(y, missing)
    if how == "zero_weight":
        w[empty] = 0.0
    else:
        y[empty] = 3
    if how == "absent_unweighted":
        w = None

    # Give each empty class a sample of half the mean positive weight instead
    weight = np.ones(len(y)) if w is None else w
    y_filled = np.append(y, missing)
    w_filled = np.append(weight, np.full(len(missing), 0.5 * weight[weight > 0].mean()))

    theta = loss.fit_intercept_only(y, 5, w)

    assert np.all(np.isfinite(theta))
    assert_allclose(theta, loss.fit_intercept_only(y_filled, 5, w_filled))


@pytest.mark.parametrize("weight", [1e-12, 1e-17])
@pytest.mark.parametrize(
    "loss, light, odds",
    [
        pytest.param(
            HalfCumulativeLoss(),
            3,
            lambda t: [1 / (2 + t), 2 / (1 + t), 3 / t],
            id="cumulative",
        ),
        pytest.param(
            HalfSequentialLoss(),
            3,
            lambda t: [1 / (2 + t), 1 / (1 + t), 1 / t],
            id="sequential",
        ),
        pytest.param(HalfAdjacentLoss(), 2, lambda t: [1.0, 1 / t, t], id="adjacent"),
    ],
)
def test_loss_intercept_only_light_class(loss, light, odds, weight):
    """A class far lighter than the others gives the log-odds of the class masses."""
    y = np.arange(4)
    sample_weight = np.where(y == light, weight, 1.0)

    theta = loss.fit_intercept_only(y, 4, sample_weight)

    assert_allclose(theta, np.log(odds(weight)))


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("margin", MARGINS)
def test_immediate_threshold_loss_pav(seed, margin):
    """The immediate-threshold intercept-only thresholds match a naive PAV."""
    # Draw six classes, whose pooled blocks span four or five thresholds
    rng = np.random.RandomState(seed)
    proportions = rng.dirichlet(np.full(6, 0.7))
    y = np.concatenate([np.arange(6), rng.choice(6, 60, p=proportions)])
    w = rng.uniform(0.2, 3.0, size=len(y))
    loss = ImmediateThresholdLoss(margin)

    theta = loss.fit_intercept_only(y, 6, w)

    counts = np.bincount(y, w, 6)
    optimal_threshold = loss.margin.optimal_threshold
    assert_allclose(theta, naive_pav(counts[:-1], counts[1:], optimal_threshold))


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


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("family", ["cumulative", "sratio", "adjacent"])
def test_likelihood_loss_mpmath(family, link):
    """Loss, gradient and hessian, hessp too, match mpmath to 3e-11 or its limit."""
    mp = pytest.importorskip("mpmath")
    loss = get_ordinal_loss("log_loss", family=family, link=link)
    thresholds = np.array([-1.3, 0.4])
    f = np.concatenate(
        [np.linspace(-700.0, 700.0, 57), [-3.0, -0.5, 0.5, 3.0], [-750.0, 750.0]]
    )
    for y in range(3):
        y_true = np.full(len(f), y, dtype=np.intp)
        value, grad, _ = loss.loss_gradient(y_true, f, thresholds)
        hess = loss.gradient_hessian(y_true, f, thresholds)[1]

        # Take the hessian also as the product with a step of f alone
        hessp = loss.gradient_hessian_product(y_true, f, thresholds)[2]
        hess_along_f = hessp(np.ones(len(f)), np.zeros(len(thresholds)))[0]

        # Resolve with 350 digits the logarithms of distributions within 1e-304 of 1
        with mp.workdps(350):
            references = [
                mp_likelihood(
                    mp, family, link, y, mp.mpf(f_i), [mp.mpf(k) for k in thresholds]
                )
                for f_i in f
            ]
            value_ref, grad_ref, hess_ref = zip(*references)
            for got, expected in [
                (value, value_ref),
                (grad, grad_ref),
                (hess, hess_ref),
                (hess_along_f, hess_ref),
            ]:
                assert max_relative_error(mp, got, expected) < 3e-11


@pytest.mark.parametrize("link", LINKS)
def test_cumulative_loss_infinite_projection(link):
    """An infinite projection gives the end class it leaves an infinite loss."""
    loss = HalfCumulativeLoss(link)
    f = np.array([np.inf, -np.inf])

    value = loss.loss(np.array([0, 2]), f, np.array([-1.3, 0.4]))

    assert_array_equal(value, [np.inf, np.inf])


def test_cumulative_loss_binomial():
    """The logit cumulative loss with two classes is the binomial loss."""
    # Compute the binomial loss of the projection minus the threshold
    y, f, _, w = make_problem(50, 2, weighted=True)
    thresholds = np.array([0.3])
    binomial, target = HalfBinomialLoss(), y.astype(np.float64)
    expected_loss, expected_grad = binomial.loss_gradient(
        target, f - thresholds[0], sample_weight=w
    )
    _, expected_hess = binomial.gradient_hessian(
        target, f - thresholds[0], sample_weight=w
    )

    # Compute the cumulative loss on the same problem
    loss, grad, threshold_grad = HalfCumulativeLoss("logit").loss_gradient(
        y, f, thresholds, w
    )
    _, hess = HalfCumulativeLoss("logit").gradient_hessian(y, f, thresholds, w)

    # Compare the outputs, the threshold gradient being minus their sum
    assert_allclose(loss, expected_loss)
    assert_allclose(grad, expected_grad)
    assert_allclose(hess, expected_hess)
    assert_allclose(threshold_grad, -expected_grad.sum(keepdims=True))


@pytest.mark.parametrize("n_classes", [2, 4])
def test_sequential_loss_binomial(n_classes):
    """The logit sequential loss is the binomial loss of the expanded data."""
    # Draw a problem with a projection per threshold
    y, f, thresholds, w = make_problem(40, n_classes, weighted=True)
    m = n_classes - 1
    f_wide = f[:, None] + np.random.RandomState(3).standard_normal((len(y), m))

    # Expand each sample into the thresholds up to its class, where it stops
    rows, steps = np.nonzero(y[:, None] >= np.arange(m))
    stop = (y[rows] == steps).astype(np.float64)
    expected, expected_grad = HalfBinomialLoss().loss_gradient(
        stop, thresholds[steps] - f_wide[rows, steps], sample_weight=w[rows]
    )

    # Compute the sequential loss on the same problem
    loss, grad_f, grad_t = HalfSequentialLoss("logit").loss_gradient(
        y, f_wide, thresholds, w
    )

    # Add up the binary terms of each sample and of each threshold
    grad_f_ref = np.zeros_like(f_wide)
    np.add.at(grad_f_ref, (rows, steps), -expected_grad)
    assert_allclose(loss, np.bincount(rows, expected, len(y)))
    assert_allclose(grad_f, grad_f_ref)
    assert_allclose(grad_t, np.bincount(steps, expected_grad, m))


@pytest.mark.parametrize("n_classes", [2, 5])
def test_adjacent_loss_multinomial(n_classes):
    """The logit adjacent loss is a multinomial loss of summed margins."""
    # Draw a problem with a projection per threshold
    y, f, thresholds, w = make_problem(40, n_classes, weighted=True)
    m = n_classes - 1
    f_wide = f[:, None] + np.random.RandomState(3).standard_normal((len(y), m))

    # Sum the negated margins below each class into its logit
    logits = np.hstack([np.zeros((len(y), 1)), np.cumsum(f_wide - thresholds, axis=1)])
    expected, raw_grad = HalfMultinomialLoss_sklearn(n_classes=n_classes).loss_gradient(
        y.astype(np.float64), logits, sample_weight=w
    )

    # Compute the adjacent loss on the same problem
    loss, grad_f, grad_t = HalfAdjacentLoss("logit").loss_gradient(
        y, f_wide, thresholds, w
    )

    # Compare the outputs, threshold k entering the logits of the classes above it
    beyond = np.cumsum(raw_grad[:, ::-1], axis=1)[:, ::-1][:, 1:]
    assert_allclose(loss, expected)
    assert_allclose(grad_f, beyond)
    assert_allclose(grad_t, -beyond.sum(axis=0))


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("family", ["cumulative", "sratio", "cratio", "adjacent"])
def test_family_probabilities(family, link):
    """The class probabilities follow the model of the family and give the loss."""
    y, f, thresholds, _ = make_problem(30, 4)
    # Halve the margins, since proba resolves tiny probabilities only to about 1e-16
    f, thresholds = 0.5 * f, 0.5 * thresholds
    loss = get_ordinal_loss("log_loss", family=family, link=link)
    cdf, margins = get_link(link).inverse, thresholds - f[:, None]

    proba = loss.predict_proba(f, thresholds)

    # Take the cumulative, stopping, continuation or adjacent probabilities modeled
    at_least = np.cumsum(proba[:, ::-1], axis=1)[:, ::-1]
    modeled, expected = {
        "cumulative": (np.cumsum(proba, axis=1)[:, :-1], cdf(margins)),
        "sratio": (proba[:, :-1] / at_least[:, :-1], cdf(margins)),
        "cratio": (at_least[:, 1:] / at_least[:, :-1], cdf(-margins)),
        "adjacent": (proba[:, :-1] / (proba[:, :-1] + proba[:, 1:]), cdf(margins)),
    }[family]
    assert_allclose(modeled, expected)
    assert_allclose(loss.loss(y, f, thresholds), -np.log(proba[np.arange(len(y)), y]))


@pytest.mark.parametrize(
    "kwargs, loss_cls, expected",
    [
        pytest.param(
            {"loss": "log_loss", "link": "probit"},
            HalfCumulativeLoss,
            "probit",
            id="log_loss",
        ),
        pytest.param(
            {"loss": "log_loss", "family": "sratio", "link": "cloglog"},
            HalfSequentialLoss,
            "cloglog",
            id="sratio",
        ),
        pytest.param(
            {"loss": "log_loss", "family": "cratio", "link": "cloglog"},
            HalfSequentialLoss,
            "loglog",
            id="cratio",
        ),
        pytest.param(
            {"loss": "log_loss", "family": "adjacent"},
            HalfAdjacentLoss,
            "logit",
            id="adjacent",
        ),
        pytest.param(
            {"loss": "all_threshold", "margin": "exponential"},
            AllThresholdLoss,
            "exponential",
            id="all_threshold",
        ),
        pytest.param(
            {"loss": "immediate_threshold"},
            ImmediateThresholdLoss,
            "logistic",
            id="immediate_threshold",
        ),
    ],
)
def test_get_ordinal_loss(kwargs, loss_cls, expected):
    """The vocabulary selects the loss and its link or margin."""
    loss = get_ordinal_loss(**kwargs)
    component = loss.link if kwargs["loss"] == "log_loss" else loss.margin
    assert type(loss) is loss_cls
    assert component.name == expected


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param(
            {"loss": "log_loss", "margin": "exponential"},
            "margin='exponential' is only used by the threshold losses",
            id="margin",
        ),
        pytest.param(
            {"loss": "all_threshold", "link": "probit"},
            "link='probit' is only used by loss='log_loss'",
            id="link",
        ),
        pytest.param(
            {"loss": "all_threshold", "family": "adjacent"},
            "family='adjacent' is only used by loss='log_loss'",
            id="family",
        ),
        pytest.param({"loss": "hinge"}, "Unknown loss 'hinge'", id="loss"),
        pytest.param(
            {"loss": "log_loss", "family": "acat"},
            "Unknown family 'acat'",
            id="unknown_family",
        ),
    ],
)
def test_get_ordinal_loss_rejects(kwargs, match):
    """An unknown name, or a link, margin or family of another loss, raises."""
    with pytest.raises(ValueError, match=match):
        get_ordinal_loss(**kwargs)
