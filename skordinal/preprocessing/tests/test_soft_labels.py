"""Tests for the soft-label distributions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skordinal.preprocessing import (
    get_beta_soft_labels,
    get_binomial_soft_labels,
    get_exponential_soft_labels,
    get_general_triangular_soft_labels,
    get_geometric_soft_labels,
    get_poisson_soft_labels,
    get_sord_soft_labels,
    get_triangular_soft_labels,
)

SOFT_LABELS = [
    pytest.param(
        get_triangular_soft_labels, lambda n: {"alpha2": 0.125}, id="triangular"
    ),
    pytest.param(
        get_beta_soft_labels,
        lambda n: {"params_set": {2: [[1, 4, 1], [4, 1, 1]]}} if n == 2 else {},
        id="beta",
    ),
    pytest.param(get_binomial_soft_labels, lambda n: {}, id="binomial"),
    pytest.param(get_poisson_soft_labels, lambda n: {}, id="poisson"),
    pytest.param(
        get_exponential_soft_labels, lambda n: {"p": 2.0, "tau": 0.5}, id="exponential"
    ),
    pytest.param(get_geometric_soft_labels, lambda n: {"alphas": 0.25}, id="geometric"),
    pytest.param(
        get_general_triangular_soft_labels,
        lambda n: {"alphas": np.full(2 * n, 0.0625)},
        id="general_triangular",
    ),
    pytest.param(get_sord_soft_labels, lambda n: {"distance_scale": 1.5}, id="sord"),
]

HAAS_CAUTIOUS_LABELS = np.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.2, 0.8, 0.0, 0.0, 0.0],
        [0.069230769231, 0.230769230769, 0.7, 0.0, 0.0],
        [0.041025641026, 0.102564102564, 0.25641025641, 0.6, 0.0],
        [0.033333333333, 0.066666666667, 0.133333333333, 0.266666666667, 0.5],
    ]
)


@pytest.mark.parametrize("n_classes", [2, 5, 14])
@pytest.mark.parametrize("get_soft_labels, params", SOFT_LABELS)
def test_soft_labels_distributions(get_soft_labels, params, n_classes):
    """Each row is a distribution over the classes."""
    probs = get_soft_labels(n_classes, **params(n_classes))
    assert probs.shape == (n_classes, n_classes)
    assert probs.dtype == np.float64
    assert np.all(probs >= 0)
    assert_allclose(probs.sum(axis=1), 1.0)


@pytest.mark.parametrize("n_classes", [2, 5, 14])
@pytest.mark.parametrize(
    "get_soft_labels, params",
    [p for p in SOFT_LABELS if p.id not in {"binomial", "poisson"}],
)
def test_soft_labels_unimodal(get_soft_labels, params, n_classes):
    """Each row peaks on its own class and decreases away from it."""
    probs = get_soft_labels(n_classes, **params(n_classes))
    assert_array_equal(probs.argmax(axis=1), np.arange(n_classes))
    for j, row in enumerate(probs):
        assert np.all(np.diff(row[: j + 1]) >= 0)
        assert np.all(np.diff(row[j:]) <= 0)


@pytest.mark.parametrize(
    "get_soft_labels, params, expected",
    [
        pytest.param(
            get_triangular_soft_labels,
            {"alpha2": 0.9},
            [[0.918607074813, 0.081392922329], [0.007144817918, 0.99285517842]],
            id="triangular_2_classes",
        ),
        pytest.param(
            get_triangular_soft_labels,
            {"alpha2": 0.1},
            [
                [0.971385958807, 0.028614036208, 0.0],
                [0.100000000494, 0.799999999011, 0.100000000494],
                [0.0, 0.006608078381, 0.993391916107],
            ],
            id="triangular_3_classes",
        ),
        pytest.param(
            get_triangular_soft_labels,
            {},
            [
                [0.98845494, 0.01154505, 0.0, 0.0, 0.0],
                [0.01, 0.98, 0.01, 0.0, 0.0],
                [0.0, 0.01, 0.98, 0.01, 0.0],
                [0.0, 0.0, 0.01, 0.98, 0.01],
                [0.0, 0.0, 0.0, 0.00505524, 0.99494475],
            ],
            id="triangular_docstring",
        ),
        pytest.param(
            get_beta_soft_labels,
            {},
            [
                [0.83222783, 0.150976, 0.0161408, 0.0006528, 2.56000006e-06],
                [0.16306231, 0.67401521, 0.15985465, 0.00306715, 6.79695223e-07],
                [0.00059739, 0.16304605, 0.67271312, 0.16304605, 0.00059739],
                [6.79695221e-07, 0.00306715, 0.15985465, 0.67401521, 0.16306231],
                [2.56000006e-06, 0.0006528, 0.0161408, 0.150976, 0.83222783],
            ],
            id="beta_docstring",
        ),
        pytest.param(
            get_beta_soft_labels,
            {"params_set": {5: [[5, 1, 2]] * 5}},
            [[1.024e-07, 1.04755e-04, 0.00594176, 0.10132756, 0.89262581]] * 5,
            id="beta_exponent",
        ),
        pytest.param(
            get_binomial_soft_labels,
            {},
            [
                [0.6561, 0.2916, 0.0486, 0.0036, 0.0001],
                [0.2401, 0.4116, 0.2646, 0.0756, 0.0081],
                [0.0625, 0.25, 0.375, 0.25, 0.0625],
                [0.0081, 0.0756, 0.2646, 0.4116, 0.2401],
                [0.0001, 0.0036, 0.0486, 0.2916, 0.6561],
            ],
            id="binomial_docstring",
        ),
        pytest.param(
            get_poisson_soft_labels,
            {},
            [
                [0.23414552, 0.23414552, 0.19480578, 0.17232403, 0.16457916],
                [0.18896888, 0.21635436, 0.21635436, 0.19768881, 0.18063359],
                [0.17822335, 0.19688341, 0.21214973, 0.21214973, 0.20059378],
                [0.17919028, 0.18931175, 0.20370191, 0.21389803, 0.21389803],
                [0.18400408, 0.18903075, 0.19882883, 0.21031236, 0.21782399],
            ],
            id="poisson_docstring",
        ),
        pytest.param(
            get_exponential_soft_labels,
            {},
            [
                [0.63640865, 0.23412166, 0.08612854, 0.03168492, 0.01165623],
                [0.19151597, 0.52059439, 0.19151597, 0.07045479, 0.02591887],
                [0.06745081, 0.1833503, 0.49839779, 0.1833503, 0.06745081],
                [0.02591887, 0.07045479, 0.19151597, 0.52059439, 0.19151597],
                [0.01165623, 0.03168492, 0.08612854, 0.23412166, 0.63640865],
            ],
            id="exponential_docstring",
        ),
        pytest.param(
            get_geometric_soft_labels,
            {},
            [
                [0.9, 0.090009, 0.0090009, 0.00090009, 0.00009001],
                [0.04739336, 0.9, 0.04739336, 0.00473934, 0.00047393],
                [0.00454545, 0.04545455, 0.9, 0.04545455, 0.00454545],
                [0.00047393, 0.00473934, 0.04739336, 0.9, 0.04739336],
                [0.00009001, 0.00090009, 0.0090009, 0.090009, 0.9],
            ],
            id="geometric_docstring",
        ),
        pytest.param(
            get_geometric_soft_labels,
            {"alphas": [0.3, 0.2, 0.05, 0.02, 0.5]},
            [
                [0.7, 0.21171489, 0.06351447, 0.01905434, 0.0057163],
                [0.08928571, 0.8, 0.08928571, 0.01785714, 0.00357143],
                [0.00119048, 0.02380952, 0.95, 0.02380952, 0.00119048],
                [0.00000396, 0.00019798, 0.00989903, 0.98, 0.00989903],
                [0.03333333, 0.06666667, 0.13333333, 0.26666667, 0.5],
            ],
            id="geometric_factors",
        ),
        pytest.param(
            get_geometric_soft_labels,
            {
                "alphas": [
                    (0.2, 0.0, 1.0),
                    (0.05, 0.8, 0.2),
                    (0.1, 0.5, 0.5),
                    (0.15, 0.6, 0.4),
                    (0.1, 1.0, 0.0),
                ]
            },
            [
                [0.8, 0.16025641, 0.03205128, 0.00641026, 0.00128205],
                [0.04, 0.95, 0.00950119, 0.00047506, 0.00002375],
                [0.00454545, 0.04545455, 0.9, 0.04545455, 0.00454545],
                [0.00172708, 0.01151386, 0.07675906, 0.85, 0.06],
                [0.00009001, 0.00090009, 0.0090009, 0.090009, 0.9],
            ],
            id="geometric_triples",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            {"alphas": [0, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0]},
            [
                [0.95, 0.05, 0.0, 0.0, 0.0],
                [0.05, 0.9, 0.05, 0.0, 0.0],
                [0.0, 0.05, 0.9, 0.05, 0.0],
                [0.0, 0.0, 0.05, 0.85, 0.1],
                [0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            id="general_triangular_docstring",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            {"alphas": [0, 0, 0.05, 0.05, 0.05, 0.28, 0.28, 0.05, 0.05, 0.05]},
            [
                [0.95, 0.05, 0.0, 0.0, 0.0],
                [0.05, 0.9, 0.05, 0.0, 0.0],
                [0.030011136, 0.249988869, 0.44, 0.249988869, 0.030011136],
                [0.0, 0.0, 0.05, 0.9, 0.05],
                [0.0, 0.0, 0.0, 0.05, 0.95],
            ],
            id="general_triangular_past_the_neighbors",
        ),
    ],
)
def test_soft_labels_match_dlordinal(get_soft_labels, params, expected):
    """The labels match dlordinal 2.6.0 and 2.7.0 to an absolute error of 2e-8."""
    # Its functions and docstring examples give the values, which differ by up to 1.3e-8
    assert_allclose(
        get_soft_labels(len(expected), **params), expected, rtol=0, atol=2e-8
    )


@pytest.mark.parametrize(
    "get_soft_labels, params",
    [
        pytest.param(get_triangular_soft_labels, {"alpha2": 0.0}, id="triangular"),
        pytest.param(get_geometric_soft_labels, {"alphas": 0.0}, id="geometric"),
        pytest.param(
            get_general_triangular_soft_labels,
            {"alphas": np.zeros(8)},
            id="general_triangular",
        ),
    ],
)
def test_soft_labels_unsmoothed_one_hot(get_soft_labels, params):
    """Without smoothing every class keeps all of its probability."""
    assert_array_equal(get_soft_labels(4, **params), np.eye(4))


@pytest.mark.parametrize("get_soft_labels, params", SOFT_LABELS)
def test_soft_labels_accept_numpy_scalars(get_soft_labels, params):
    """NumPy scalars give the labels of the Python numbers they hold."""
    # The float32 values are dyadic, so they hold the Python floats exactly
    numpy_params = {
        name: np.float32(value) if isinstance(value, float) else value
        for name, value in params(5).items()
    }
    assert_array_equal(
        get_soft_labels(np.int64(5), **numpy_params), get_soft_labels(5, **params(5))
    )


@pytest.mark.parametrize(
    "get_soft_labels, n_classes, params, match",
    [
        pytest.param(
            get_triangular_soft_labels,
            3,
            {"alpha2": 0.23},
            r"\[0, 2/9\]",
            id="triangular_alpha2_above_two_ninths",
        ),
        pytest.param(
            get_beta_soft_labels,
            2,
            {},
            "an entry for n_classes=2",
            id="beta_outside_the_standard_set",
        ),
        pytest.param(
            get_beta_soft_labels,
            4,
            {"params_set": {4: [[1, 5, 1]] * 3}},
            "triples",
            id="beta_too_few_triples",
        ),
        pytest.param(
            get_beta_soft_labels,
            3,
            {"params_set": {3: [[1, 4, 0]] * 3}},
            "triples",
            id="beta_zero_parameter",
        ),
        pytest.param(
            get_beta_soft_labels,
            3,
            {"params_set": {3: [[1, 4, np.inf]] * 3}},
            "triples",
            id="beta_infinite_parameter",
        ),
        pytest.param(
            get_geometric_soft_labels,
            5,
            {"alphas": [0.1] * 4 + [1.0]},
            r"\[0, 1\)",
            id="geometric_factor_of_one",
        ),
        pytest.param(
            get_geometric_soft_labels,
            5,
            {"alphas": [0.1] * 4},
            r"shape \(n_classes,\)",
            id="geometric_too_few_factors",
        ),
        pytest.param(
            get_geometric_soft_labels,
            5,
            {"alphas": [(0.1, 0.7, 0.4)] * 5},
            "sum to one",
            id="geometric_fractions_not_summing_to_one",
        ),
        pytest.param(
            get_geometric_soft_labels,
            5,
            {"alphas": [(0.1, -0.5, 1.5)] * 5},
            "sum to one",
            id="geometric_negative_fraction",
        ),
        pytest.param(
            get_geometric_soft_labels,
            5,
            {"alphas": [(0.1, 0.5, 0.500009)] * 5},
            "sum to one",
            id="geometric_fractions_summing_to_1.000009",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            5,
            {"alphas": [0.05] * 9},
            r"2 \* n_classes = 10",
            id="general_triangular_too_few_errors",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            5,
            {"alphas": [0.05] * 9 + [1.0]},
            r"\[0, 1\)",
            id="general_triangular_error_of_one",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            5,
            {"alphas": [0, 0, 0, 0.6, 0.5, 0, 0, 0, 0, 0]},
            "less than one",
            id="general_triangular_errors_summing_above_one",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            3,
            {"alphas": [0, 0, 0, 0.6, 0.3999999999999999, 0]},
            r"inside \[0, 1\]",
            id="general_triangular_errors_summing_almost_one",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            3,
            {"alphas": [0, 0, 0, 0.8081367518135681, 0.19186324818643172, 0]},
            r"inside \[0, 1\]",
            id="general_triangular_errors_summing_one_after_rounding",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            3,
            {"alphas": [0, 0, 0, 0.4, 0, 0]},
            r"inside \[0, 1\]",
            id="general_triangular_triangle_below_zero",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            2,
            {"alphas": [0, 0, 0.6, 0]},
            r"inside \[0, 1\]",
            id="general_triangular_triangle_above_one",
        ),
        pytest.param(
            get_general_triangular_soft_labels,
            3,
            {"alphas": [0, 0, 0, 0.22224, 0.22224, 0]},
            r"inside \[0, 1\]",
            id="general_triangular_triangle_slightly_outside",
        ),
    ],
)
def test_soft_labels_reject_invalid_parameters(
    get_soft_labels, n_classes, params, match
):
    """Invalid parameters raise a ValueError that says what is wrong."""
    with pytest.raises(ValueError, match=match):
        get_soft_labels(n_classes, **params)


@pytest.mark.parametrize("n_classes", range(3, 15))
def test_beta_soft_labels_tail_symmetry(n_classes):
    """The standard set gives tiny tail masses mirrored to the last digits."""
    probs = get_beta_soft_labels(n_classes)
    assert np.all(probs > 0)
    assert_allclose(probs, probs[::-1, ::-1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("n_classes", [3, 10])
@pytest.mark.parametrize("alpha2", [0.1, 2 / 9])
def test_triangular_soft_labels_neighbors(n_classes, alpha2):
    """Middle classes give alpha2 to each neighbor and no class reaches farther."""
    probs = get_triangular_soft_labels(n_classes, alpha2=alpha2)
    assert_allclose(np.diag(probs, 1)[1:], alpha2)
    assert_allclose(np.diag(probs, -1)[:-1], alpha2)
    assert_array_equal(probs, np.triu(np.tril(probs, 1), -1))


@pytest.mark.parametrize(
    "alphas",
    [
        pytest.param([0.3, 0.2, 0.05, 0.02, 0.5], id="factors"),
        pytest.param([(0.2, 0.3, 0.7)] * 5, id="triples"),
    ],
)
@pytest.mark.parametrize("container", [tuple, np.array])
def test_geometric_soft_labels_array_like(alphas, container):
    """A tuple or an array gives the labels of the list it holds."""
    assert_array_equal(
        get_geometric_soft_labels(5, alphas=container(alphas)),
        get_geometric_soft_labels(5, alphas=alphas),
    )


def test_geometric_soft_labels_end_fractions():
    """The rows of the first and last classes do not depend on their fractions."""
    probs = get_geometric_soft_labels(4, alphas=[(0.2, 0.5, 0.5)] * 4)
    assert_allclose(probs[[0, -1]], get_geometric_soft_labels(4, alphas=0.2)[[0, -1]])


def test_geometric_soft_labels_rescaled_fractions():
    """Fractions that sum to one within the tolerance give rows that sum to one."""
    alphas = [(0.9, 0.0, 1.0), (0.99, 0.5, 0.5 + 2e-8), (0.9, 1.0, 0.0)]
    probs = get_geometric_soft_labels(3, alphas=alphas)
    assert_allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    "alphas, expected",
    [
        pytest.param(
            [(0, 0, 0), (0.2, 1, 0), (0.3, 1, 0), (0.4, 1, 0), (0.5, 1, 0)],
            HAAS_CAUTIOUS_LABELS,
            id="cautious",
        ),
        pytest.param(
            [(0.5, 0, 1), (0.4, 0, 1), (0.3, 0, 1), (0.2, 0, 1), (0, 0, 0)],
            np.flip(HAAS_CAUTIOUS_LABELS),
            id="generous",
        ),
    ],
)
def test_geometric_soft_labels_paper_relations(alphas, expected):
    """The relations of Haas and Hüllermeier's Table 1 give their one-sided labels."""
    # The values hold the equation of the paper for one side, in exact fractions
    assert_allclose(get_geometric_soft_labels(5, alphas=alphas), expected)


@pytest.mark.parametrize("n_classes", [2, 3, 9])
def test_general_triangular_soft_labels_neighbors(n_classes):
    """Each class gives its errors to its neighbors and nothing farther away."""
    # The masses equal the errors to 1.1e-14, the rounding of the distribution functions
    alphas = np.random.RandomState(n_classes).uniform(0, 0.15, 2 * n_classes)
    probs = get_general_triangular_soft_labels(n_classes, alphas=alphas)
    assert_allclose(np.diag(probs, 1), alphas[2:-1:2], rtol=1e-13)
    assert_allclose(np.diag(probs, -1), alphas[3::2], rtol=1e-13)
    assert_array_equal(probs, np.triu(np.tril(probs, 1), -1))


@pytest.mark.parametrize("distance_scale", [0.5, 3.0])
def test_sord_soft_labels_exponential(distance_scale):
    """SORD labels are exponential ones with p of one and tau the inverse scale."""
    assert_allclose(
        get_sord_soft_labels(6, distance_scale=distance_scale),
        get_exponential_soft_labels(6, p=1.0, tau=1 / distance_scale),
    )


@pytest.mark.parametrize(
    "get_soft_labels, params",
    [
        pytest.param(get_exponential_soft_labels, {"p": 40}, id="exponential"),
        pytest.param(get_sord_soft_labels, {"distance_scale": 2**62}, id="sord"),
    ],
)
def test_soft_labels_large_integer_parameters(get_soft_labels, params):
    """A large integer parameter gives the labels of the float it equals."""
    float_params = {name: float(value) for name, value in params.items()}
    assert_array_equal(get_soft_labels(4, **params), get_soft_labels(4, **float_params))
