"""Tests for the exponential soft label loss."""

import numpy as np
import pytest
from scipy.optimize import check_grad

from skordinal.neural_network._exponential_loss import ExponentialLoss
from skordinal.preprocessing import get_exponential_soft_labels


def _problem():
    """Return the logits and one-hot targets used to get the dlordinal values."""
    logits = 3.0 * np.sin(np.arange(50)).reshape(10, 5)
    return logits, np.eye(5)[np.arange(10) % 5]


def test_exponential_loss_stores_configuration():
    """The constructor stores its arguments and the soft label matrix."""
    params = {"p": 1.0, "tau": 1.0}
    loss_fn = ExponentialLoss(5, eta=0.3, **params)

    assert loss_fn.n_classes == 5
    assert loss_fn.eta == 0.3
    for name, value in params.items():
        assert getattr(loss_fn, name) == value
    np.testing.assert_array_equal(
        loss_fn.cls_probs, get_exponential_soft_labels(5, **params)
    )


@pytest.mark.parametrize(
    "params, eta, expected",
    [
        ({"p": 1.0, "tau": 1.0}, 1.0, 4.103424022174617),
        ({"p": 1.5, "tau": 2.0}, 0.5, 4.329766106653747),
    ],
)
def test_exponential_loss_matches_dlordinal(params, eta, expected):
    """The loss equals the value of ExponentialLoss in dlordinal 2.7.0."""
    loss, _ = ExponentialLoss(5, eta=eta, **params).loss_and_grad(*_problem())

    # dlordinal rounds the soft labels to float32
    assert loss == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("eta", [0.0, 0.4, 1.0])
def test_exponential_loss_gradient_matches_finite_difference(eta):
    """The analytic gradient matches finite differences."""
    logits, Y = _problem()
    loss_fn = ExponentialLoss(5, eta=eta, **{"p": 1.0, "tau": 1.0})

    error = check_grad(
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y)[0],
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y)[1].ravel(),
        logits.ravel(),
    )

    assert error < 1e-6


@pytest.mark.parametrize(
    "n_classes, params, match",
    [
        (1, {}, "n_classes"),
        (5, {"p": 0.0}, "'p'"),
        (5, {"tau": -1.0}, "'tau'"),
    ],
)
def test_exponential_loss_validates_soft_label_arguments(n_classes, params, match):
    """Invalid soft label arguments are rejected at construction."""
    with pytest.raises(ValueError, match=match):
        ExponentialLoss(n_classes, **params)


def test_exponential_loss_rejects_invalid_eta():
    """``eta`` must lie in [0, 1]."""
    with pytest.raises(ValueError, match="eta must be a float in"):
        ExponentialLoss(5, eta=1.1, **{"p": 1.0, "tau": 1.0})
