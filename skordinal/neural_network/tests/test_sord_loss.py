"""Tests for the SORD soft label loss."""

import numpy as np
import pytest
from scipy.optimize import check_grad

from skordinal.neural_network._sord_loss import SORDLoss
from skordinal.preprocessing import get_sord_soft_labels


def _problem():
    """Return the logits and one-hot targets used to get the dlordinal values."""
    logits = 3.0 * np.sin(np.arange(50)).reshape(10, 5)
    return logits, np.eye(5)[np.arange(10) % 5]


def test_sord_loss_stores_configuration():
    """The constructor stores its arguments and the soft label matrix."""
    params = {"distance_scale": 1.0}
    loss_fn = SORDLoss(5, eta=0.3, **params)

    assert loss_fn.n_classes == 5
    assert loss_fn.eta == 0.3
    for name, value in params.items():
        assert getattr(loss_fn, name) == value
    np.testing.assert_array_equal(loss_fn.cls_probs, get_sord_soft_labels(5, **params))


@pytest.mark.parametrize(
    "params, eta, expected",
    [
        ({"distance_scale": 1.0}, 1.0, 4.10342404052352),
        ({"distance_scale": 2.5}, 1.0, 4.623810271779105),
    ],
)
def test_sord_loss_matches_dlordinal(params, eta, expected):
    """The loss equals the value of SORDLoss in dlordinal 2.7.0."""
    loss, _ = SORDLoss(5, eta=eta, **params).loss_and_grad(*_problem())

    # dlordinal rounds the soft labels to float32
    assert loss == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("eta", [0.0, 0.4, 1.0])
def test_sord_loss_gradient_matches_finite_difference(eta):
    """The analytic gradient matches finite differences."""
    logits, Y = _problem()
    loss_fn = SORDLoss(5, eta=eta, **{"distance_scale": 1.0})

    error = check_grad(
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y)[0],
        lambda z: loss_fn.loss_and_grad(z.reshape(logits.shape), Y)[1].ravel(),
        logits.ravel(),
    )

    assert error < 1e-6


@pytest.mark.parametrize(
    "n_classes, params, match",
    [
        (1, {"distance_scale": 1.0}, "n_classes"),
        (5, {"distance_scale": 0.0}, "distance_scale"),
    ],
)
def test_sord_loss_validates_soft_label_arguments(n_classes, params, match):
    """Invalid soft label arguments are rejected at construction."""
    with pytest.raises(ValueError, match=match):
        SORDLoss(n_classes, **params)


def test_sord_loss_rejects_invalid_eta():
    """``eta`` must lie in [0, 1]."""
    with pytest.raises(ValueError, match="eta must be a float in"):
        SORDLoss(5, eta=1.1, **{"distance_scale": 1.0})


@pytest.mark.parametrize(
    "proximity, expected",
    [
        ("max", 4.234127230691359),
        ("norm_max", 3.3430927886173536),
        ("log", 4.062299383882787),
        ("norm_log", 4.1013025852598375),
        ("division", 3.9713039769668113),
        ("norm_division", 4.6641817322023105),
    ],
)
def test_sord_loss_with_proximity_matches_dlordinal(proximity, expected):
    """The loss equals SORDLoss with prox=True and that ftype in dlordinal 2.7.0."""
    loss_fn = SORDLoss(
        5, distance_scale=1.5, proximity=proximity, class_counts=[10, 40, 25, 5, 20]
    )
    loss, _ = loss_fn.loss_and_grad(*_problem())

    assert loss == pytest.approx(expected, rel=1e-12)
    np.testing.assert_allclose(loss_fn.cls_probs.sum(axis=1), 1.0)


def test_sord_loss_proximity_brings_rare_neighbors_closer():
    """A class separated by fewer samples gets more probability."""
    loss_fn = SORDLoss(3, 1.0, proximity="max", class_counts=[5, 50, 45])

    assert loss_fn.cls_probs[1, 0] > loss_fn.cls_probs[1, 2]


def test_sord_loss_rejects_invalid_proximity():
    """``proximity`` must be one of the known distances."""
    with pytest.raises(ValueError, match="proximity must be None or one of"):
        SORDLoss(3, 1.0, proximity="l2", class_counts=[1, 1, 1])


def test_sord_loss_proximity_requires_class_counts():
    """The proximity distances need the class frequencies."""
    with pytest.raises(ValueError, match="class_counts is required"):
        SORDLoss(3, 1.0, proximity="max")


@pytest.mark.parametrize("counts", [[1, 2], [1, 0, 2], [1, -1, 2], [1, np.nan, 2]])
def test_sord_loss_rejects_invalid_class_counts(counts):
    """``class_counts`` must have one positive number per class."""
    with pytest.raises(ValueError, match="class_counts must have 3 finite positive"):
        SORDLoss(3, 1.0, proximity="max", class_counts=counts)
