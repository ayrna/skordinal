"""Tests for the mathematical utilities."""

from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import isotonic_regression
from sklearn._loss.tests.test_loss import numerical_derivative

from skordinal.utils import extmath
from skordinal.utils.extmath import (
    _batched_isotonic_regression,
    _exact_fma,
    _floor_gaps,
    _losses_to_proba,
    _params_to_thresholds,
    _thresholds_grad,
    _thresholds_to_params,
    cumproba_to_proba,
    normalize_proba_rows,
    proba_to_cumproba,
    repair_cumproba,
)


@pytest.mark.parametrize(
    "params, thresholds",
    [
        pytest.param([1.0, 2.0, -3.0], [1.0, 5.0, 14.0], id="three"),
        pytest.param([3.0], [3.0], id="one"),
    ],
)
def test_params_to_thresholds_known_values(params, thresholds):
    """The first parameter is the first threshold and the squares of the rest add."""
    assert_array_equal(_params_to_thresholds(np.array(params)), thresholds)


def test_params_to_thresholds_always_ordered():
    """Any parameter vector maps to non-decreasing thresholds."""
    params = np.random.RandomState(0).standard_normal(6)

    assert np.all(np.diff(_params_to_thresholds(params)) >= 0.0)


@pytest.mark.parametrize(
    "thresholds, expected",
    [
        pytest.param([-1.0, 0.0, 2.0], [-1.0, 0.0, 2.0], id="wide"),
        pytest.param([0.5], [0.5], id="one"),
        pytest.param([0.0, 0.0, 1.0], [0.0, 1e-4, 1.0001], id="tied"),
        pytest.param([1.0, 0.5, 2.0], [1.0, 1.0001, 2.5001], id="decreasing"),
    ],
)
def test_floor_gaps_known_values(thresholds, expected):
    """Gaps below 1e-4 rise to 1e-4 and shift every threshold above them."""
    assert_allclose(_floor_gaps(np.array(thresholds)), expected)


@pytest.mark.parametrize(
    "thresholds, expected",
    [
        pytest.param([-2.0, 0.0, 3.0], [-2.0, 0.0, 3.0], id="increasing"),
        pytest.param([0.5], [0.5], id="one"),
        pytest.param([1.0, 1.0, 2.0], [1.0, 1.0, 2.0], id="tied"),
        pytest.param([1.0, 0.5, 2.0], [1.0, 1.0, 2.5], id="decreasing"),
    ],
)
def test_thresholds_to_params_round_trip(thresholds, expected):
    """Thresholds come back from their parameters, with negative gaps floored at 0."""
    params = _thresholds_to_params(np.array(thresholds))

    # Squaring the square root of a gap again rounds by an ulp
    assert_allclose(_params_to_thresholds(params), expected, atol=1e-15)


@pytest.mark.parametrize("n_thresholds", [1, 2, 5])
def test_thresholds_grad_central_differences(n_thresholds):
    """The gradient pulled back to the parameters matches central differences."""
    rng = np.random.RandomState(n_thresholds)
    params = rng.standard_normal(n_thresholds)
    grad_thresholds = rng.standard_normal(n_thresholds)

    def objective(value, j):
        """Return the gradient times the thresholds, with parameter j set to value."""
        shifted = params.copy()
        shifted[j] = value
        return grad_thresholds @ _params_to_thresholds(shifted)

    # Differentiate the dot product of the gradient with the thresholds
    expected = [
        numerical_derivative(lambda value: objective(value, j), params[j], eps=1e-3)
        for j in range(n_thresholds)
    ]
    assert_allclose(_thresholds_grad(params, grad_thresholds), expected)


@pytest.mark.parametrize("n_thresholds", [1, 2, 4, 9, 30])
def test_repair_cumproba_matches_scipy(n_thresholds):
    """Every decreasing row comes out as SciPy's isotonic_regression of it exactly."""
    # Values on a grid of 1024ths tie often, so pooling meets equal means
    rng = np.random.RandomState(0)
    cumproba = rng.randint(0, 1025, size=(500, n_thresholds)) / 1024
    expected = np.vstack([isotonic_regression(row).x for row in cumproba])

    assert_array_equal(repair_cumproba(cumproba), expected)


def test_repair_cumproba_keeps_tied_plateau():
    """A non-decreasing row with a tied plateau comes back unchanged."""
    # SciPy pools the plateau and rounds its mean one ulp below 0.7
    assert_array_equal(repair_cumproba([[0.7, 0.7, 0.7, 0.8]]), [[0.7, 0.7, 0.7, 0.8]])


@pytest.mark.parametrize("n_cols", [1, 2, 3, 5, 9, 20, 64])
def test_repair_cumproba_matches_isotonic_regression_row_by_row(n_cols):
    """Noisy rows come out as SciPy's isotonic_regression of each exactly."""
    rng = np.random.RandomState(n_cols)
    noise = 0.3 * rng.standard_normal((1000, n_cols))
    ordered = np.sort(rng.random_sample((1000, n_cols)), axis=1)
    cumproba = np.clip(ordered + noise, 0.0, 1.0)
    expected = np.vstack([isotonic_regression(row).x for row in cumproba])

    assert_array_equal(repair_cumproba(cumproba), expected)


def test_repair_cumproba_keeps_monotone_rows():
    """The non-decreasing rows among decreasing ones come back unchanged."""
    rng = np.random.RandomState(0)
    cumproba = rng.random_sample((200, 5))
    cumproba[::2] = np.sort(cumproba[::2], axis=1)

    repaired = repair_cumproba(cumproba)

    assert_array_equal(repaired[::2], cumproba[::2])
    assert (np.diff(repaired, axis=1) >= 0.0).all()


def test_repair_cumproba_chunks_match_scipy(monkeypatch):
    """Rows pooled in chunks of three come out as SciPy's isotonic_regression."""
    monkeypatch.setattr(extmath, "_REPAIR_CHUNK_ELEMENTS", 12)
    rng = np.random.RandomState(0)
    cumproba = rng.random_sample((500, 4))
    expected = np.vstack([isotonic_regression(row).x for row in cumproba])

    assert_array_equal(repair_cumproba(cumproba), expected)


def _fused_isotonic_regression(y):
    """Run SciPy's isotonic regression with its pooled sums rounded once."""

    # Round a product and a sum once, as a fused multiply-add
    def fma(a, b, c):
        return float(Fraction(a) * Fraction(b) + Fraction(c))

    # Pool as SciPy's pool adjacent violators algorithm does
    x = [float(value) for value in y]
    n = len(x)
    w = [1.0] * n
    r = [0, 1] + [0] * (n - 1)
    b, x_prev, w_prev, i = 0, x[0], 1.0, 1
    while i < n:
        b, xb, wb = b + 1, x[i], w[i]
        if x_prev >= xb:
            b -= 1
            sb = fma(w_prev, x_prev, wb * xb)
            wb += w_prev
            xb = sb / wb
            while i < n - 1 and xb >= x[i + 1]:
                i += 1
                sb, wb = fma(w[i], x[i], sb), wb + w[i]
                xb = sb / wb
            while b > 0 and x[b - 1] >= xb:
                b -= 1
                sb, wb = fma(w[b], x[b], sb), wb + w[b]
                xb = sb / wb
        x[b], w[b], r[b + 1] = xb, wb, i + 1
        x_prev, w_prev, i = xb, wb, i + 1

    # Spread each block value over its positions
    fitted = np.empty(n)
    for k in range(b + 1):
        fitted[r[k] : r[k + 1]] = x[k]
    return SimpleNamespace(x=fitted)


def test_repair_cumproba_matches_a_fused_scipy(monkeypatch):
    """Rows come out as a SciPy whose pooled sums fuse multiply and add gives them."""
    # Draw rows whose fused repair rounds differently from the unfused one
    rng = np.random.RandomState(0)
    noise = 0.15 * rng.standard_normal((1000, 9))
    cumproba = np.clip(np.sort(rng.random_sample((1000, 9)), axis=1) + noise, 0, 1)
    expected = np.vstack([_fused_isotonic_regression(row).x for row in cumproba])
    unfused = _batched_isotonic_regression(cumproba, (False, False))
    assert not np.array_equal(expected, unfused)

    # Repair them with the fused SciPy installed
    monkeypatch.setattr(extmath, "isotonic_regression", _fused_isotonic_regression)
    extmath._scipy_fused_sums.cache_clear()
    try:
        assert extmath._scipy_fused_sums() == (True, True)
        repaired = repair_cumproba(cumproba)
    finally:
        extmath._scipy_fused_sums.cache_clear()

    assert_array_equal(repaired, expected)


def test_repair_cumproba_falls_back_on_unknown_rounding(monkeypatch):
    """Rows go through SciPy one by one when no pooling rounds as it does."""

    # Round SciPy's results one ulp up, as no choice of fused sums does
    def shifted_isotonic_regression(y):
        result = isotonic_regression(y)
        result.x = np.nextafter(result.x, np.inf)
        return result

    # Draw enough decreasing rows for the batched pass to be the cheaper
    rng = np.random.RandomState(0)
    cumproba = np.sort(rng.random_sample((200, 4)), axis=1)[:, ::-1]
    expected = np.vstack([shifted_isotonic_regression(row).x for row in cumproba])

    # Repair them with the shifted SciPy installed
    monkeypatch.setattr(extmath, "isotonic_regression", shifted_isotonic_regression)
    extmath._scipy_fused_sums.cache_clear()
    try:
        assert extmath._scipy_fused_sums() is None
        repaired = repair_cumproba(cumproba)
    finally:
        extmath._scipy_fused_sums.cache_clear()

    assert_array_equal(repaired, expected)


def test_batched_isotonic_regression_fuses_pooled_sums():
    """Fused pooling of tying 1024ths gives a fused SciPy's results exactly."""
    rng = np.random.RandomState(0)
    values = rng.randint(0, 1025, size=(500, 30)) / 1024
    expected = np.vstack([_fused_isotonic_regression(row).x for row in values])

    assert_array_equal(_batched_isotonic_regression(values, (True, True)), expected)


def test_exact_fma_rounds_once():
    """The emulated fused multiply-add rounds the exact value of a * b + c."""
    # Draw random operands and two whose sum of errors must round to odd
    rng = np.random.RandomState(0)
    a = np.append(rng.randint(1, 1000, size=20000), [5, 3])
    b = np.append(
        rng.randint(1, 2**20, size=20000) / rng.randint(1, 64, size=20000),
        [0.2 * 2.0**-52, 2.0**-52 / 3],
    )
    c = np.append(rng.random_sample(20000) * a[:-2], [2.0, 2.0 + 2.0**-51])
    exact = [Fraction(int(x)) * Fraction(y) + Fraction(z) for x, y, z in zip(a, b, c)]

    assert_array_equal(_exact_fma(a, b, c), [float(value) for value in exact])


@pytest.mark.parametrize(
    "cumproba, proba",
    [
        pytest.param([[0.3], [0.7]], [[0.3, 0.7], [0.7, 0.3]], id="two_classes"),
        pytest.param([[0.0, 0.0]], [[0.0, 0.0, 1.0]], id="all_zero"),
        pytest.param([[1.0, 1.0]], [[1.0, 0.0, 0.0]], id="all_one"),
    ],
)
def test_cumproba_to_proba_known_values(cumproba, proba):
    """The class probabilities are the differences of the cumulative ones."""
    assert_allclose(cumproba_to_proba(np.array(cumproba)), proba)


def test_cumproba_to_proba_repairs_decreasing_rows():
    """A decreasing row is pooled by isotonic regression before differencing."""
    proba = cumproba_to_proba(np.array([[0.5, 0.3, 0.9]]))

    assert_allclose(proba, [[0.4, 0.0, 0.5, 0.1]])


@pytest.mark.parametrize("n_thresholds", [1, 2, 5, 9])
def test_cumproba_to_proba_gives_distributions(n_thresholds):
    """Every row is non-negative, sums to one and has one more class."""
    rng = np.random.RandomState(n_thresholds)
    cumproba = rng.uniform(0.0, 1.0, size=(50, n_thresholds))

    proba = cumproba_to_proba(cumproba)

    assert proba.shape == (50, n_thresholds + 1)
    assert np.all(proba >= 0.0)
    assert_allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "func, kwargs, cumproba, match",
    [
        pytest.param(
            repair_cumproba,
            {},
            [[-0.1, 0.5]],
            "cumproba contains values lower than 0",
            id="repair_negative",
        ),
        pytest.param(
            repair_cumproba,
            {},
            [[0.5, 1.2]],
            "cumproba contains values greater than 1",
            id="repair_above_one",
        ),
        pytest.param(
            cumproba_to_proba,
            {},
            [[-0.1, 0.5]],
            "cumproba contains values lower than 0",
            id="negative",
        ),
        pytest.param(
            cumproba_to_proba,
            {},
            [[0.5, 1.2]],
            "cumproba contains values greater than 1",
            id="above_one",
        ),
        pytest.param(
            cumproba_to_proba,
            {},
            [[0.01, np.nextafter(1.0, 2.0)]],
            r"1\.0000000000000002",
            id="above_one_by_an_ulp",
        ),
        pytest.param(
            cumproba_to_proba,
            {"repair": False},
            [[0.5, 0.3]],
            "cumproba rows must be non-decreasing",
            id="decreasing_without_repair",
        ),
        pytest.param(
            cumproba_to_proba,
            {},
            np.empty((3, 0)),
            "minimum of 1 is required",
            id="zero_columns",
        ),
    ],
)
def test_cumproba_functions_reject(func, kwargs, cumproba, match):
    """Entries outside [0, 1], decreasing rows without repair or no column raise."""
    with pytest.raises(ValueError, match=match):
        func(np.array(cumproba), **kwargs)


def test_proba_to_cumproba_known_values():
    """The cumulative probabilities are the partial row sums without the last."""
    proba = np.array([[0.3, 0.7], [0.6, 0.4]])

    assert_allclose(proba_to_cumproba(proba), [[0.3], [0.6]])


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
def test_proba_to_cumproba_round_trip(n_classes):
    """Differencing the cumulative probabilities recovers the class ones."""
    proba = np.random.RandomState(n_classes).dirichlet(np.ones(n_classes), size=30)

    recovered = cumproba_to_proba(proba_to_cumproba(proba), repair=False)

    assert_allclose(recovered, proba)


def test_proba_to_cumproba_clips_rounding_above_one():
    """A partial sum that rounds above one is clipped, so it stays a valid input."""
    proba = np.append(np.full(100, 0.01), 0.0)[np.newaxis, :]
    assert np.cumsum(proba)[:-1].max() > 1.0

    cumproba = proba_to_cumproba(proba)

    assert cumproba.max() == 1.0
    cumproba_to_proba(cumproba, repair=False)


def test_proba_to_cumproba_returns_float64():
    """A float32 input gives a float64 result."""
    proba = np.array([[0.25, 0.25, 0.5]], dtype=np.float32)

    assert proba_to_cumproba(proba).dtype == np.float64


@pytest.mark.parametrize(
    "proba, match",
    [
        pytest.param([0.2, 0.3, 0.5], "Expected 2D array", id="1d"),
        pytest.param(np.full((2, 2, 2), 0.25), "Found array with dim 3", id="3d"),
        pytest.param([[0.2, np.nan, 0.8]], "Input proba contains NaN", id="nan"),
        pytest.param([[0.2, np.inf, 0.8]], "Input proba contains infinity", id="inf"),
    ],
)
def test_proba_to_cumproba_rejects_invalid(proba, match):
    """A proba that is not a finite 2-D array raises ValueError."""
    with pytest.raises(ValueError, match=match):
        proba_to_cumproba(np.array(proba))


@pytest.mark.parametrize(
    "func, values",
    [
        pytest.param(proba_to_cumproba, [[0.2, 0.3, 0.4, 0.1]], id="proba_to_cumproba"),
        pytest.param(repair_cumproba, [[0.5, 0.3, 0.9]], id="repair_cumproba"),
        pytest.param(cumproba_to_proba, [[0.5, 0.3, 0.9]], id="cumproba_to_proba"),
    ],
)
def test_cumproba_functions_keep_input(func, values):
    """The partial sums and the repairs are written to a new array."""
    # Pass a float64 array, which the functions take without a copy
    values = np.array(values)
    saved = values.copy()

    func(values)

    assert_array_equal(values, saved)


@pytest.mark.parametrize(
    "losses, proba",
    [
        pytest.param(
            [[0.1, 0.2, 0.3], [0.3, 0.2, 0.1]],
            [[0.9921, 0.0067, 0.0013], [0.0013, 0.0067, 0.9921]],
            id="scaled",
        ),
        pytest.param([[1.0, 1.0, 1.0]], [[1 / 3, 1 / 3, 1 / 3]], id="equal"),
        pytest.param(
            [[0.0, 1.0, 2.0], [0.0, 0.0, 3.0]],
            [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]],
            id="zero",
        ),
    ],
)
def test_losses_to_proba_known_values(losses, proba):
    """The probabilities are the softmax of the inverse losses, a zero loss winning."""
    # The expected probabilities are rounded to four decimals
    assert_allclose(_losses_to_proba(np.array(losses)), proba, atol=5e-5)


def test_losses_to_proba_ranks_classes_by_loss():
    """Each row is a distribution whose largest probability has the least loss."""
    losses = np.random.RandomState(0).uniform(0.0, 5.0, size=(30, 5))

    proba = _losses_to_proba(losses)

    assert np.all(proba >= 0.0)
    assert_allclose(proba.sum(axis=1), 1.0)
    assert_array_equal(proba.argmax(axis=1), losses.argmin(axis=1))


@pytest.mark.parametrize(
    "losses",
    [
        pytest.param([[0.1, -0.2, 0.3]], id="negative"),
        pytest.param([[0.1, np.nan, 0.3]], id="nan"),
    ],
)
def test_losses_to_proba_rejects(losses):
    """A negative or NaN loss raises ValueError."""
    with pytest.raises(ValueError, match=r"losses must be non-negative"):
        _losses_to_proba(np.array(losses))


def test_npr_rows_sum_to_one():
    """normalize_proba_rows output rows sum to 1.0 within atol=1e-12."""
    rng = np.random.default_rng(42)
    S = rng.uniform(0.0, 2.0, size=(30, 5))
    P = normalize_proba_rows(S)
    assert_allclose(P.sum(axis=1), np.ones(30), atol=1e-12)


def test_npr_all_entries_positive():
    """normalize_proba_rows guarantees all entries > 0 (clipped to floor)."""
    S = np.array([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])
    P = normalize_proba_rows(S)
    assert (P > 0.0).all(), "normalize_proba_rows should clip zeros to a positive floor"


def test_npr_underflow_regression_all_entries_strictly_positive():
    """An extreme-scale row no longer underflows to an exact zero entry."""
    S = np.array([[0.0, 1e20]])
    P = normalize_proba_rows(S)
    assert (P > 0.0).all()
    assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


def test_npr_zero_row_becomes_valid():
    """An all-zero row is clipped to floor and normalised to uniform."""
    K = 4
    S = np.zeros((1, K), dtype=float)
    P = normalize_proba_rows(S)
    assert P.shape == (1, K)
    assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
    # Clip every zero to the same tiny value, so the row becomes uniform
    assert_allclose(P[0], np.full(K, 1.0 / K), atol=1e-12)


def test_npr_shape_preserved():
    """normalize_proba_rows preserves the input array shape."""
    rng = np.random.default_rng(7)
    for shape in [(1, 2), (10, 3), (50, 7)]:
        S = rng.uniform(0.1, 1.0, size=shape)
        P = normalize_proba_rows(S)
        assert P.shape == shape, f"Shape changed: {shape} -> {P.shape}"


def test_npr_custom_floor_respected():
    """A custom floor clips input entries before normalisation."""
    S = np.array([[0.0, 1.0, 0.0]])
    floor = 0.1
    P = normalize_proba_rows(S, floor=floor)
    assert_allclose(P[0], [0.1 / 1.2, 1.0 / 1.2, 0.1 / 1.2], atol=1e-12)
    assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize(
    "floor",
    [0.0, -5.0, float("nan"), np.inf],
    ids=["zero", "negative", "nan", "inf"],
)
def test_npr_non_positive_floor_raises(floor):
    """A non-positive, non-finite, or NaN floor raises ValueError."""
    S = np.array([[1.0, 2.0]])
    with pytest.raises(ValueError, match=r"floor must be strictly positive"):
        normalize_proba_rows(S, floor=floor)


def test_npr_nan_scores_raises():
    """A NaN entry in scores raises ValueError."""
    S = np.array([[np.nan, 1.0, 2.0]])
    with pytest.raises(ValueError, match=r"scores must be finite"):
        normalize_proba_rows(S)


def test_npr_inf_scores_raises():
    """An infinite entry in scores raises ValueError."""
    S = np.array([[np.inf, 1.0, 2.0]])
    with pytest.raises(ValueError, match=r"scores must be finite"):
        normalize_proba_rows(S)


def test_npr_finite_overflow_row_sum_raises():
    """A finite row whose sum overflows to infinity raises ValueError."""
    S = np.array([[1e308, 1e308]])
    with pytest.raises(ValueError, match=r"scores must be finite"):
        normalize_proba_rows(S)


def test_npr_already_normalised_input_stays_close():
    """A row summing to 1 with positive entries is approximately unchanged."""
    rng = np.random.default_rng(11)
    raw = rng.dirichlet(np.ones(5), size=20)
    P = normalize_proba_rows(raw.copy())
    assert_allclose(P, raw, atol=1e-12)


def test_npr_does_not_mutate_input_array():
    """normalize_proba_rows leaves its ndarray argument unchanged."""
    rng = np.random.default_rng(11)
    S = rng.uniform(0.1, 1.0, size=(20, 5)).astype(np.float64)
    saved = S.copy()
    normalize_proba_rows(S)
    np.testing.assert_array_equal(S, saved)


def test_npr_negative_scores_clipped_to_floor():
    """Negative input entries are clipped up to the tiny floor, not to zero."""
    S = np.array([[-1.0, 2.0, 3.0]])
    P = normalize_proba_rows(S)
    # -1.0 clips to tiny, so the row becomes [tiny, 2.0, 3.0] before dividing
    # by its sum of approximately 5.0
    assert 0.0 < P[0, 0] < 1e-300
    assert_allclose(P[0, 1:], [0.4, 0.6], atol=1e-12)
    assert_allclose(P.sum(axis=1), 1.0, atol=1e-12)
