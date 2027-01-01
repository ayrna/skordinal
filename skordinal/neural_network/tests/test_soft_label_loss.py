"""Tests for the base class of the soft label losses."""

import warnings

import numpy as np
import pytest
from scipy.optimize import check_grad
from scipy.special import log_softmax

from skordinal.neural_network._beta_loss import BetaLoss
from skordinal.neural_network._soft_label_loss import SoftLabelLoss
from skordinal.neural_network._triangular_loss import TriangularLoss

_CLS_PROBS = np.array(
    [[0.7, 0.2, 0.1, 0.0], [0.2, 0.5, 0.2, 0.1], [0.0, 0.3, 0.6, 0.1], [0.1, 0, 0, 0.9]]
)


@pytest.fixture
def problem():
    """Return logits, one-hot targets, encoded targets and sample weights."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, size=12)
    logits = rng.normal(scale=2.0, size=(12, 4))
    return logits, np.eye(4)[y], y, rng.uniform(0.2, 3.0, size=12)


@pytest.mark.parametrize("loss_class", [BetaLoss, TriangularLoss])
def test_soft_label_loss_is_the_base_of_the_named_losses(loss_class, problem):
    """A named loss equals the base loss on its own soft labels."""
    logits, Y, _, w = problem
    named = loss_class(4, eta=0.6)
    loss, grad = named.loss_and_grad(logits, Y, w)
    expected, expected_grad = SoftLabelLoss(named.cls_probs, eta=0.6).loss_and_grad(
        logits, Y, w
    )

    assert loss == expected
    np.testing.assert_array_equal(grad, expected_grad)


@pytest.mark.parametrize("eta", [-0.1, 1.01, np.nan, np.inf, "1", None, True])
def test_soft_label_loss_rejects_invalid_eta(eta):
    """``eta`` must be a finite number in [0, 1]."""
    with pytest.raises(ValueError, match="eta must be a float in"):
        SoftLabelLoss(_CLS_PROBS, eta=eta)


@pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 4, 4)])
def test_soft_label_loss_rejects_non_square_soft_labels(shape):
    """The soft labels must be a square matrix."""
    with pytest.raises(ValueError, match="cls_probs must have shape"):
        SoftLabelLoss(np.ones(shape))


@pytest.mark.parametrize("eta", [0.0, 0.5, 1.0])
def test_soft_label_loss_value(eta, problem):
    """The loss is the weighted mean cross-entropy against the blended targets."""
    logits, Y, y, w = problem
    loss_fn = SoftLabelLoss(_CLS_PROBS, eta=eta)
    T = (1 - eta) * np.eye(4)[y] + eta * _CLS_PROBS[y]
    per_sample = -np.sum(T * log_softmax(logits, axis=1), axis=1)

    np.testing.assert_allclose(loss_fn.soft_targets(Y), T)
    assert loss_fn.loss_and_grad(logits, Y)[0] == pytest.approx(per_sample.mean())
    assert loss_fn.loss_and_grad(logits, Y, w)[0] == pytest.approx(
        np.average(per_sample, weights=w)
    )


@pytest.mark.parametrize("eta", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("row_sum", [1.0, 0.9])
def test_soft_label_loss_gradient_matches_finite_difference(
    eta, weighted, row_sum, problem
):
    """The gradient is exact, also when the soft labels do not sum to one."""
    logits, Y, _, w = problem
    w = w if weighted else None
    loss_fn = SoftLabelLoss(row_sum * _CLS_PROBS, eta=eta)

    error = check_grad(
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y, w)[0],
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y, w)[1].ravel(),
        logits.ravel(),
    )

    assert error < 1e-6


def test_soft_label_loss_rejects_wrong_shapes(problem):
    """Logits, targets and weights must describe the same samples and classes."""
    logits, Y, _, w = problem
    loss_fn = SoftLabelLoss(_CLS_PROBS)

    with pytest.raises(ValueError, match="logits must have shape"):
        loss_fn.loss_and_grad(logits[:, :3], Y)
    with pytest.raises(ValueError, match="Y must have shape"):
        loss_fn.loss_and_grad(logits, Y[:, :3])
    with pytest.raises(ValueError, match="same number of samples"):
        loss_fn.loss_and_grad(logits, Y[:-1])
    with pytest.raises(ValueError, match="sample_weight must have shape"):
        loss_fn.loss_and_grad(logits, Y, w[:-1])


def test_soft_label_loss_is_stable_for_large_logits(problem):
    """Huge logits give finite loss and gradient without warnings."""
    logits, Y, _, _ = problem

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss, grad = SoftLabelLoss(_CLS_PROBS).loss_and_grad(1e6 * np.sign(logits), Y)

    assert np.isfinite(loss)
    assert np.isfinite(grad).all()
