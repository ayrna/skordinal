"""Synthetic ordinal classification dataset generator."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Interval, validate_params


def _resolve_weights(weights, n_classes):
    """Return class proportions summing to one."""
    if weights is None:
        return np.full(n_classes, 1.0 / n_classes)
    weights = np.asarray(weights, dtype=np.float64)
    # Reject non-1-D input explicitly: a multi-dimensional array whose
    # total element count happens to match n_classes would otherwise
    # slip past the size check below and be returned as-is
    if weights.ndim != 1:
        raise ValueError(
            "weights must be a 1-D array-like of length n_classes "
            f"({n_classes}) or n_classes - 1 ({n_classes - 1}); got an "
            f"array of shape {weights.shape}."
        )
    if weights.size not in (n_classes, n_classes - 1):
        raise ValueError(
            f"weights must have length n_classes ({n_classes}) or "
            f"n_classes - 1 ({n_classes - 1}); got {weights.size}."
        )
    if not np.all(np.isfinite(weights)):
        raise ValueError(
            f"weights must contain only finite values; got weights={weights.tolist()}."
        )
    if weights.size == n_classes - 1:
        with np.errstate(over="ignore"):
            weights = np.append(weights, 1.0 - weights.sum())
    if np.any(weights < 0) or not weights.any():
        raise ValueError("weights must be non-negative and sum to a positive value.")
    with np.errstate(over="ignore"):
        weight_sum = weights.sum()
    if not np.isfinite(weight_sum):
        # Scale before summing when finite non-negative weights overflow.
        weights = weights / weights.max()
        weight_sum = weights.sum()
    return weights / weight_sum


@validate_params(
    {
        "n_samples": [Interval(Integral, 1, None, closed="left")],
        "n_features": [Interval(Integral, 1, None, closed="left")],
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "n_informative": [Interval(Integral, 1, None, closed="left")],
        "noise": [Interval(Real, 0, None, closed="left")],
        "weights": ["array-like", None],
        "random_state": ["random_state"],
    },
    prefer_skip_nested_validation=True,
)
def make_ordinal_classification(
    n_samples=100,
    n_features=10,
    n_classes=5,
    *,
    n_informative=5,
    noise=0.1,
    weights=None,
    random_state=None,
):
    """Generate a synthetic ordinal classification dataset.

    The features are standard normal, and a random linear combination of the
    first ``n_informative`` of them, scaled to unit variance and perturbed by
    Gaussian noise, is a latent score that thresholds at its quantiles cut
    into ``n_classes`` ordered classes. The class frequencies therefore follow
    ``weights``, and the noise moves samples across nearby thresholds, so that
    the labels it changes stay close in the order of the classes.

    Parameters
    ----------
    n_samples : int, default=100
        The number of samples.

    n_features : int, default=10
        The total number of features. These comprise ``n_informative``
        informative features and ``n_features - n_informative`` useless
        features drawn at random.

    n_classes : int, default=5
        The number of classes (or labels) of the classification problem.

    n_informative : int, default=5
        The number of informative features. They are the first
        ``n_informative`` columns of ``X``.

    noise : float, default=0.1
        Standard deviation of the Gaussian noise added to the latent score
        after its scaling to unit variance. With ``0`` the latent score alone
        sets the labels.

    weights : array-like of shape (n_classes,) or (n_classes - 1,), \
            default=None
        The proportions of samples assigned to each class. If None, then
        classes are balanced. Note that if ``len(weights) == n_classes - 1``,
        then the last class weight is automatically inferred. They must be
        finite and non-negative, and are normalized to sum to one, so that
        exactly ``n_samples`` samples are returned.

    random_state : int, RandomState instance or None, default=None
        Determines random number generation for dataset creation. Pass an int
        for reproducible output across multiple function calls.
        See :term:`Glossary <random_state>`.

    Returns
    -------
    X : ndarray of shape (n_samples, n_features)
        The generated samples.

    y : ndarray of shape (n_samples,)
        The integer labels for class membership of each sample. They are 0 to
        ``n_classes - 1`` in the order of the classes. A class may get no
        sample when ``n_samples`` or its weight is small, though a first class
        of weight zero still gets the sample of lowest score.

    Raises
    ------
    ValueError
        If ``n_informative`` exceeds ``n_features``, or if ``weights``
        is not 1-D, has a length other than ``n_classes`` or
        ``n_classes - 1``, contains a non-finite or negative value, or
        does not sum to a positive value.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.datasets import make_ordinal_classification
    >>> X, y = make_ordinal_classification(
    ...     n_samples=200, n_classes=4, random_state=0
    ... )
    >>> X.shape, y.shape
    ((200, 10), (200,))
    >>> _, y = make_ordinal_classification(
    ...     n_samples=1000, n_classes=3,
    ...     weights=[0.6, 0.3, 0.1], random_state=0
    ... )
    >>> np.round(np.bincount(y) / y.size, 1).tolist()
    [0.6, 0.3, 0.1]
    """
    if n_informative > n_features:
        raise ValueError(
            f"n_informative ({n_informative}) must not exceed "
            f"n_features ({n_features})."
        )
    proportions = _resolve_weights(weights, n_classes)

    rng = check_random_state(random_state)

    X = rng.randn(n_samples, n_features)
    w = rng.randn(n_informative)
    z = X[:, :n_informative] @ w
    # Standardise the latent score so `noise` acts on a unit-variance scale
    std = z.std()
    if std > 0:
        z = z / std
    if noise > 0:
        z = z + noise * rng.randn(n_samples)

    # Quantile cut points make the class frequencies follow `proportions`
    cut_percentiles = np.cumsum(proportions)[:-1] * 100.0
    # Cumulative rounding can place a boundary just above 100 percent.
    np.clip(cut_percentiles, 0.0, 100.0, out=cut_percentiles)
    thresholds = np.percentile(z, cut_percentiles)
    y = np.searchsorted(thresholds, z).astype(np.int32)

    return X, y
