"""Soft labels, the training targets that spread each class over its neighbors."""

from math import sqrt
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import betainc, betaincc, softmax
from scipy.stats import binom, poisson, triang
from sklearn.utils._param_validation import Interval, StrOptions, validate_params

_BETA_PARAMS = {
    3: [[1, 4, 1], [4, 4, 1], [4, 1, 1]],
    4: [[1, 6, 1], [6, 10, 1], [10, 6, 1], [6, 1, 1]],
    5: [[1, 8, 1], [6, 14, 1], [12, 12, 1], [14, 6, 1], [8, 1, 1]],
    6: [[1, 10, 1], [7, 20, 1], [15, 20, 1], [20, 15, 1], [20, 7, 1], [10, 1, 1]],
    7: [
        [1, 12, 1],
        [7, 26, 1],
        [16, 28, 1],
        [24, 24, 1],
        [28, 16, 1],
        [26, 7, 1],
        [12, 1, 1],
    ],
    8: [
        [1, 14, 1],
        [7, 31, 1],
        [17, 37, 1],
        [27, 35, 1],
        [35, 27, 1],
        [37, 17, 1],
        [31, 7, 1],
        [14, 1, 1],
    ],
    9: [
        [1, 16, 1],
        [8, 40, 1],
        [18, 47, 1],
        [30, 47, 1],
        [40, 40, 1],
        [47, 30, 1],
        [47, 18, 1],
        [40, 8, 1],
        [16, 1, 1],
    ],
    10: [
        [1, 18, 1],
        [8, 45, 1],
        [19, 57, 1],
        [32, 59, 1],
        [45, 55, 1],
        [55, 45, 1],
        [59, 32, 1],
        [57, 19, 1],
        [45, 8, 1],
        [18, 1, 1],
    ],
    11: [
        [1, 21, 1],
        [8, 51, 1],
        [20, 68, 1],
        [34, 73, 1],
        [48, 69, 1],
        [60, 60, 1],
        [69, 48, 1],
        [73, 34, 1],
        [68, 20, 1],
        [51, 8, 1],
        [21, 1, 1],
    ],
    12: [
        [1, 23, 1],
        [8, 56, 1],
        [20, 76, 1],
        [35, 85, 1],
        [51, 85, 1],
        [65, 77, 1],
        [77, 65, 1],
        [85, 51, 1],
        [85, 35, 1],
        [76, 20, 1],
        [56, 8, 1],
        [23, 1, 1],
    ],
    13: [
        [1, 25, 1],
        [8, 61, 1],
        [20, 84, 1],
        [36, 98, 1],
        [53, 100, 1],
        [70, 95, 1],
        [84, 84, 1],
        [95, 70, 1],
        [100, 53, 1],
        [98, 36, 1],
        [84, 20, 1],
        [61, 8, 1],
        [25, 1, 1],
    ],
    14: [
        [1, 27, 1],
        [2, 17, 1],
        [5, 23, 1],
        [9, 27, 1],
        [13, 28, 1],
        [18, 28, 1],
        [23, 27, 1],
        [27, 23, 1],
        [28, 18, 1],
        [28, 13, 1],
        [27, 9, 1],
        [23, 5, 1],
        [17, 2, 1],
        [27, 1, 1],
    ],
}


def _normalize_rows(weight):
    """Divide each row by its sum, leaving the rows that sum to zero at zero."""
    total = weight.sum(axis=1, keepdims=True)
    return np.divide(weight, total, out=np.zeros_like(weight), where=total > 0)


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "alpha2": [Interval(Real, 0, 1, closed="both")],
    },
    prefer_skip_nested_validation=True,
)
def get_triangular_soft_labels(
    n_classes: int, *, alpha2: float = 0.01
) -> NDArray[np.float64]:
    r"""Compute the triangular soft labels.

    Every middle class leaves probability :math:`\alpha_2` on each of its
    two neighbors and keeps :math:`1 - 2\alpha_2`. The first class leaves
    :math:`\alpha_1` on the second and the last class leaves :math:`\alpha_3`
    on the one before it, with

    .. math::
        \alpha_1 = \left(\frac{1 - \sqrt{1 - 4\gamma}}{2}\right)^2

        \alpha_3 = \left(\frac{1 - \sqrt{1 - 4\left(\frac{J - 1}{J}\right)^2
            \gamma}}{2}\right)^2

        \gamma = (1 - 2\alpha_2)(2\alpha_2 - \sqrt{2\alpha_2})

    These are the masses that a triangular distribution per class puts on
    the :math:`J` equal intervals, one per class, that split :math:`[0, 1]`
    [1]_. The triangle of a middle class is symmetric about the center of
    its interval, and those of the first and last classes have their modes
    at 0 and 1.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    alpha2 : float, default=0.01
        Probability :math:`\alpha_2` that a middle class leaves on each
        neighbor. Must lie in ``[0, 2/9]`` with three or more classes,
        because beyond ``2/9`` a middle triangle reaches past its neighbors
        and the triangles next to the first and last classes leave
        :math:`[0, 1]`. With two classes there is no middle class and
        ``alpha2`` only sets :math:`\alpha_1` and :math:`\alpha_3`, so any
        value in ``[0, 1]`` is accepted.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    See Also
    --------
    get_general_triangular_soft_labels : Triangular soft labels with the
        errors of each class chosen one by one.

    References
    ----------
    .. [1] V. M. Vargas, P. A. Gutiérrez, J. Barbero-Gómez and
       C. Hervás-Martínez, "Soft labelling based on triangular distributions
       for ordinal classification", Information Fusion, vol. 93,
       pp. 258-267, 2023,
       https://doi.org/10.1016/j.inffus.2023.01.003

    Examples
    --------
    >>> from skordinal.preprocessing import get_triangular_soft_labels
    >>> get_triangular_soft_labels(5).round(4)
    array([[0.9885, 0.0115, 0.    , 0.    , 0.    ],
           [0.01  , 0.98  , 0.01  , 0.    , 0.    ],
           [0.    , 0.01  , 0.98  , 0.01  , 0.    ],
           [0.    , 0.    , 0.01  , 0.98  , 0.01  ],
           [0.    , 0.    , 0.    , 0.0051, 0.9949]])
    """
    # Reject an alpha2 that takes a middle triangle past its neighbors
    if n_classes > 2 and alpha2 > 2 / 9:
        raise ValueError(
            "alpha2 must be in [0, 2/9] with three or more classes; got "
            f"{float(alpha2)}."
        )

    # Derive the errors of the first and last classes from alpha2
    alpha2 = float(alpha2)
    gamma = (1 - 2 * alpha2) * (2 * alpha2 - sqrt(2 * alpha2))
    alpha1 = ((1 - sqrt(1 - 4 * gamma)) / 2) ** 2
    alpha3 = ((1 - sqrt(1 - 4 * ((n_classes - 1) / n_classes) ** 2 * gamma)) / 2) ** 2

    # Leave each error on a neighbor and the rest on the class itself
    above = np.r_[alpha1, np.full(n_classes - 2, alpha2)]
    below = np.r_[np.full(n_classes - 2, alpha2), alpha3]
    probs = np.diag(above, 1) + np.diag(below, -1)
    np.fill_diagonal(probs, 1 - probs.sum(axis=1))
    return probs


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "params_set": [StrOptions({"standard"}), dict],
    },
    prefer_skip_nested_validation=True,
)
def get_beta_soft_labels(
    n_classes: int, *, params_set: str | dict[int, ArrayLike] = "standard"
) -> NDArray[np.float64]:
    r"""Compute the beta soft labels.

    The interval :math:`[0, 1]` is split into :math:`J` equal intervals, one
    per class, and the soft label of class :math:`j` gives each class
    :math:`k` the mass that a random variable :math:`X_j` puts on interval
    :math:`k` [1]_,

    .. math::
        P_{jk} = F_j\left(\frac{k + 1}{J}\right) - F_j\left(\frac{k}{J}\right),
        \qquad F_j(x) = I_{x^{a_j}}(p_j, q_j),

    where :math:`I` is the regularized incomplete beta function, so that
    :math:`X_j^{a_j}` follows the beta distribution :math:`B(p_j, q_j)`.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    params_set : "standard" or dict, default="standard"
        Parameters ``[p, q, a]`` of each class. ``"standard"`` is the set of
        dlordinal, for 3 to 14 classes and with :math:`a = 1`. A dict maps
        the number of classes to ``n_classes`` triples of finite positive
        numbers, one per class, for example
        ``{3: [[1, 4, 1], [4, 4, 1], [4, 1, 1]]}``.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    References
    ----------
    .. [1] V. M. Vargas, P. A. Gutiérrez and C. Hervás-Martínez, "Unimodal
       regularisation based on beta distribution for deep ordinal
       regression", Pattern Recognition, vol. 122, 108310, 2022,
       https://doi.org/10.1016/j.patcog.2021.108310

    Examples
    --------
    >>> from skordinal.preprocessing import get_beta_soft_labels
    >>> get_beta_soft_labels(3).round(4)
    array([[0.8025, 0.1852, 0.0123],
           [0.1733, 0.6534, 0.1733],
           [0.0123, 0.1852, 0.8025]])
    """
    # Look up the triples of the classes and check them
    table = _BETA_PARAMS if isinstance(params_set, str) else params_set
    if n_classes not in table:
        raise ValueError(
            f"params_set must have an entry for n_classes={n_classes}; got "
            f"entries for {list(table)}."
        )
    params = np.asarray(table[n_classes], dtype=np.float64)
    if params.shape != (n_classes, 3) or not np.all((params > 0) & (params < np.inf)):
        raise ValueError(
            f"params_set must give {n_classes} triples [p, q, a] of finite "
            f"positive numbers for n_classes={n_classes}; got {params.tolist()}."
        )

    # Take the masses past the median from the upper tail to avoid cancellation
    p, q, a = params.T[:, :, np.newaxis]
    bounds = np.linspace(0.0, 1.0, n_classes + 1) ** a
    cdf, sf = betainc(p, q, bounds), betaincc(p, q, bounds)
    return np.where(cdf[:, :-1] <= 0.5, np.diff(cdf, axis=1), -np.diff(sf, axis=1))


@validate_params(
    {"n_classes": [Interval(Integral, 2, None, closed="left")]},
    prefer_skip_nested_validation=True,
)
def get_binomial_soft_labels(n_classes: int) -> NDArray[np.float64]:
    r"""Compute the binomial soft labels.

    The soft label of class :math:`j` is the binomial distribution
    :math:`B(J - 1, p_j)` over the classes :math:`0, \ldots, J - 1`, one of
    the unimodal targets of Liu et al. [1]_, with the success probabilities
    :math:`p_j` evenly spaced from 0.1 to 0.9 as in dlordinal.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    Notes
    -----
    The mean of row :math:`j` lies a fifth of the way from :math:`j` to the
    middle class, at :math:`j + ((J - 1) / 2 - j) / 5`. With ten classes the
    first and last rows therefore give their own class and its neighbor
    the same probability, up to rounding. With more classes the rows of the
    classes nearest the ends peak closer to the middle than their own class,
    and with twenty classes only the six middle rows peak on their own class.

    References
    ----------
    .. [1] X. Liu, F. Fan, L. Kong, Z. Diao, W. Xie, J. Lu and J. You,
       "Unimodal regularized neuron stick-breaking for ordinal
       classification", Neurocomputing, vol. 388, pp. 34-44, 2020,
       https://doi.org/10.1016/j.neucom.2020.01.025

    Examples
    --------
    >>> from skordinal.preprocessing import get_binomial_soft_labels
    >>> get_binomial_soft_labels(3).round(4)
    array([[0.81, 0.18, 0.01],
           [0.25, 0.5 , 0.25],
           [0.01, 0.18, 0.81]])
    """
    success = np.linspace(0.1, 0.9, n_classes)[:, np.newaxis]
    return binom.pmf(np.arange(n_classes), n_classes - 1, success)


@validate_params(
    {"n_classes": [Interval(Integral, 2, None, closed="left")]},
    prefer_skip_nested_validation=True,
)
def get_poisson_soft_labels(n_classes: int) -> NDArray[np.float64]:
    r"""Compute the Poisson soft labels.

    The soft label of class :math:`j` is the softmax of the Poisson
    probabilities :math:`P(X = k)` of the classes :math:`k = 0, \ldots,
    J - 1`, with rate :math:`\lambda = j + 1`, as in Liu et al. [1]_.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    Notes
    -----
    The softmax of probabilities, which lie in :math:`[0, 1]`, gives rows
    close to uniform, and the row of every class but the last gives the
    class and the next one the same probability, because
    :math:`P(X = \lambda - 1) = P(X = \lambda)`. Liu et al. mix these rows
    with the one-hot labels with a weight of 0.15.

    References
    ----------
    .. [1] X. Liu, F. Fan, L. Kong, Z. Diao, W. Xie, J. Lu and J. You,
       "Unimodal regularized neuron stick-breaking for ordinal
       classification", Neurocomputing, vol. 388, pp. 34-44, 2020,
       https://doi.org/10.1016/j.neucom.2020.01.025

    Examples
    --------
    >>> from skordinal.preprocessing import get_poisson_soft_labels
    >>> get_poisson_soft_labels(3).round(4)
    array([[0.3531, 0.3531, 0.2938],
           [0.304 , 0.348 , 0.348 ],
           [0.3035, 0.3353, 0.3613]])
    """
    rate = np.arange(1, n_classes + 1)[:, np.newaxis]
    return softmax(poisson.pmf(np.arange(n_classes), rate), axis=1)


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "p": [Interval(Real, 0, None, closed="neither")],
        "tau": [Interval(Real, 0, None, closed="neither")],
    },
    prefer_skip_nested_validation=True,
)
def get_exponential_soft_labels(
    n_classes: int, *, p: float = 1.0, tau: float = 1.0
) -> NDArray[np.float64]:
    r"""Compute the exponential soft labels.

    The soft label of class :math:`j` is the softmax over the classes
    :math:`k` of :math:`-|k - j|^p / \tau`, as in Liu et al. [1]_ and
    Vargas et al. [2]_.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    p : float, default=1.0
        Exponent :math:`p` of the distance between classes. Must be
        positive.

    tau : float, default=1.0
        Temperature :math:`\tau` of the softmax. Must be positive. A smaller
        value gives sharper rows.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    See Also
    --------
    get_sord_soft_labels : The same labels when ``p=1``, with
        ``distance_scale=1 / tau``.

    References
    ----------
    .. [1] X. Liu, F. Fan, L. Kong, Z. Diao, W. Xie, J. Lu and J. You,
       "Unimodal regularized neuron stick-breaking for ordinal
       classification", Neurocomputing, vol. 388, pp. 34-44, 2020,
       https://doi.org/10.1016/j.neucom.2020.01.025

    .. [2] V. M. Vargas, P. A. Gutiérrez, R. Rosati, L. Romeo, E. Frontoni
       and C. Hervás-Martínez, "Exponential loss regularisation for
       encouraging ordinal constraint to shotgun stocks quality assessment",
       Applied Soft Computing, vol. 138, 110191, 2023,
       https://doi.org/10.1016/j.asoc.2023.110191

    Examples
    --------
    >>> from skordinal.preprocessing import get_exponential_soft_labels
    >>> get_exponential_soft_labels(3).round(4)
    array([[0.6652, 0.2447, 0.09  ],
           [0.2119, 0.5761, 0.2119],
           [0.09  , 0.2447, 0.6652]])
    """
    classes = np.arange(n_classes, dtype=np.float64)
    distance = np.abs(np.subtract.outer(classes, classes))
    return softmax(-(distance**p) / tau, axis=1)


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "alphas": [Interval(Real, 0, 1, closed="left"), "array-like"],
    },
    prefer_skip_nested_validation=True,
)
def get_geometric_soft_labels(
    n_classes: int, *, alphas: float | ArrayLike = 0.1
) -> NDArray[np.float64]:
    r"""Compute the geometric soft labels.

    The soft label of class :math:`j` keeps :math:`1 - \alpha_j` on the
    class and spreads :math:`\alpha_j` over the other classes :math:`k` in
    proportion to :math:`\alpha_j^{|k - j|}`, as in Haas and Hüllermeier
    [1]_. Given the fractions :math:`F_{l,j}` and :math:`F_{r,j}`, the
    classes below :math:`j` share :math:`F_{l,j} \alpha_j` and those above
    share :math:`F_{r,j} \alpha_j`, each side in those proportions and
    normalized on its own, as in dlordinal. The extended formula of Haas
    and Hüllermeier divides both sides by one constant instead, and its
    rows sum to less than one when both fractions are positive.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    alphas : float or array-like of shape (n_classes,) or (n_classes, 3), default=0.1
        Smoothing factors :math:`\alpha_j`, in ``[0, 1)``. A float smooths
        every class alike. An array-like of ``n_classes`` floats gives one
        factor per class. An array-like of ``n_classes`` triples
        ``(alpha, F_l, F_r)`` also gives the fractions of the factor that go
        below and above the class, which must lie in ``[0, 1]`` and, except
        in the first and last classes, sum to one. The first class sends
        everything above it and the last everything below it, whatever their
        fractions. A factor of 0 gives the one-hot label, and one above 0.5
        may give a neighbor more probability than the class. Unlike in
        dlordinal, the fractions of the first and last classes need not sum
        to one, and the others must sum to one within 2.5e-8 instead of
        exactly, and are then rescaled to sum to one.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    References
    ----------
    .. [1] S. Haas and E. Hüllermeier, "Rectifying bias in ordinal
       observational data using unimodal label smoothing", Machine Learning
       and Knowledge Discovery in Databases, ECML PKDD 2023, LNCS 14174,
       pp. 3-18, 2023,
       https://doi.org/10.1007/978-3-031-43427-3_1

    Examples
    --------
    >>> from skordinal.preprocessing import get_geometric_soft_labels
    >>> get_geometric_soft_labels(3).round(4)
    array([[0.9   , 0.0909, 0.0091],
           [0.05  , 0.9   , 0.05  ],
           [0.0091, 0.0909, 0.9   ]])
    """
    # Read one factor per class and, from the triples, the two fractions
    alphas = np.asarray(alphas, dtype=np.float64)
    if alphas.ndim == 0:
        alphas = np.full(n_classes, alphas)
    if alphas.shape not in {(n_classes,), (n_classes, 3)}:
        raise ValueError(
            f"alphas must be a float or have shape (n_classes,) or (n_classes, 3) "
            f"with n_classes={n_classes}; got an array of shape {alphas.shape}."
        )
    factors, fractions = alphas, None
    if alphas.ndim == 2:
        factors, fractions = alphas[:, 0], alphas[:, 1:]

    # Check that the factors and the fractions are proportions
    if not np.all((factors >= 0) & (factors < 1)):
        raise ValueError(f"alphas must have factors in [0, 1); got {factors.tolist()}.")
    if fractions is not None and not (
        np.all((fractions >= 0) & (fractions <= 1))
        and np.allclose(
            fractions[1:-1].sum(axis=1), 1.0, rtol=np.sqrt(np.finfo(np.float64).eps)
        )
    ):
        raise ValueError(
            "alphas must have fractions F_l and F_r in [0, 1] that sum to one "
            f"except in the first and last classes; got {fractions.tolist()}."
        )

    # Weight each other class by the factor raised to its distance
    classes = np.arange(n_classes)
    weight = factors[:, np.newaxis] ** np.abs(np.subtract.outer(classes, classes))
    np.fill_diagonal(weight, 0.0)

    # Share each factor over all other classes or, by its fractions, each side
    if fractions is None:
        share = _normalize_rows(weight)
    else:
        middle = _normalize_rows(fractions[1:-1])
        below, above = np.vstack([(0.0, 1.0), middle, (1.0, 0.0)]).T
        share = below[:, np.newaxis] * _normalize_rows(np.tril(weight))
        share += above[:, np.newaxis] * _normalize_rows(np.triu(weight))

    # Keep one minus the factor on the class itself
    probs = factors[:, np.newaxis] * share
    np.fill_diagonal(probs, 1.0 - factors)
    return probs


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "alphas": ["array-like"],
    },
    prefer_skip_nested_validation=True,
)
def get_general_triangular_soft_labels(
    n_classes: int, *, alphas: ArrayLike
) -> NDArray[np.float64]:
    r"""Compute the general triangular soft labels.

    The interval :math:`[0, 1]` is split into :math:`J` equal intervals,
    one per class, and the soft label of class :math:`j` is the mass that
    a triangular distribution puts on each interval, as in
    :func:`get_triangular_soft_labels`. Here each class chooses its own
    errors, the probabilities it leaves below and above its interval. A
    middle class has its mode at the center of its interval and the bounds
    that produce its two errors, and the first and last classes have half
    triangles with the mode at 0 and at 1 [1]_.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    alphas : array-like of shape (2 * n_classes,)
        Errors of the classes, in ``[0, 1)``. As in dlordinal, class ``j``
        takes the error below it from ``alphas[2 * j + 1]`` and the error
        above it from ``alphas[2 * j + 2]``, except that the first class has
        no error below it and the last none above it, so ``alphas[0]`` and
        ``alphas[1]`` are not used. The two errors of a middle class must
        sum to less than one, and every triangle must stay inside
        :math:`[0, 1]`, which limits the errors of the classes nearest the
        ends.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    See Also
    --------
    get_triangular_soft_labels : Triangular soft labels with the same error
        on both sides of every middle class.

    Notes
    -----
    A middle triangle of width :math:`w` whose mode splits it into the
    fractions :math:`x` and :math:`1 - x` leaves :math:`(x - t)^2 / x` below
    its interval and :math:`(1 - x - t)^2 / (1 - x)` above it, with
    :math:`t = 1 / (2Jw)`. Equating them to the errors :math:`\alpha_l` and
    :math:`\alpha_r` of the class gives

    .. math::
        2x - 1 = \sqrt{\alpha_l x} - \sqrt{\alpha_r (1 - x)}

    whose only root in :math:`[\alpha_l, 1 - \alpha_r]` is found with
    Brent's method, and the width follows from
    :math:`t = x - \sqrt{\alpha_l x}`.

    References
    ----------
    .. [1] V. M. Vargas, A. M. Durán-Rosal, D. Guijo-Rubio, P. A. Gutiérrez
       and C. Hervás-Martínez, "Generalised triangular distributions for
       ordinal deep learning: Novel proposal and optimisation", Information
       Sciences, vol. 648, 119606, 2023,
       https://doi.org/10.1016/j.ins.2023.119606

    Examples
    --------
    >>> from skordinal.preprocessing import get_general_triangular_soft_labels
    >>> alphas = [0, 0.1, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0]
    >>> get_general_triangular_soft_labels(5, alphas=alphas).round(4)
    array([[0.95, 0.05, 0.  , 0.  , 0.  ],
           [0.05, 0.9 , 0.05, 0.  , 0.  ],
           [0.  , 0.05, 0.9 , 0.05, 0.  ],
           [0.  , 0.  , 0.05, 0.85, 0.1 ],
           [0.  , 0.  , 0.  , 0.  , 1.  ]])
    """
    # Check the number, the range and the sums of the errors
    alphas = np.asarray(alphas, dtype=np.float64)
    if alphas.shape != (2 * n_classes,):
        raise ValueError(
            f"alphas must have 2 * n_classes = {2 * n_classes} entries; got an "
            f"array of shape {alphas.shape}."
        )
    if not np.all((alphas >= 0) & (alphas < 1)):
        raise ValueError(f"alphas must lie in [0, 1); got {alphas.tolist()}.")
    below, above = alphas[3:-1:2], alphas[4::2]
    if np.any(below + above >= 1):
        raise ValueError(
            "alphas must give each middle class two errors that sum to less than "
            f"one; got {alphas.tolist()}."
        )

    # Find the fraction of its width that each middle triangle has below its mode
    try:
        middle = np.array(
            [
                brentq(
                    lambda x: 2 * x - 1 - sqrt(lo * x) + sqrt(hi * (1 - x)),
                    lo,
                    1 - hi,
                    xtol=1e-15,
                )
                for lo, hi in zip(below.tolist(), above.tolist())
            ]
        )
    except ValueError as error:
        raise ValueError(
            f"alphas must keep every triangle inside [0, 1]; got {alphas.tolist()}."
        ) from error

    # Reject a middle triangle whose errors leave it no finite width
    t = middle - np.sqrt(below * middle)
    if np.any(t <= 0):
        raise ValueError(
            f"alphas must keep every triangle inside [0, 1]; got {alphas.tolist()}."
        )

    # Place the triangles, with the modes of the first and last classes at the ends
    interval = 1 / n_classes
    split = np.r_[0.0, middle, 1.0]
    mode = np.r_[0.0, (np.arange(1, n_classes - 1) + 0.5) * interval, 1.0]
    width = np.r_[
        interval / (1 - sqrt(alphas[2])),
        interval / (2 * t),
        interval / (1 - sqrt(alphas[-1])),
    ]
    lower = mode - split * width

    # Reject a triangle that leaves the unit interval by more than rounding
    if np.any(lower < -1e-12) or np.any(lower + width > 1 + 1e-12):
        raise ValueError(
            f"alphas must keep every triangle inside [0, 1]; got {alphas.tolist()}."
        )

    # Evaluate the distribution function of each triangle at the class bounds
    bounds = np.linspace(0.0, 1.0, n_classes + 1)[:, np.newaxis]
    cdf = triang.cdf(bounds, split, lower, width)
    return np.diff(cdf, axis=0).T


@validate_params(
    {
        "n_classes": [Interval(Integral, 2, None, closed="left")],
        "distance_scale": [Interval(Real, 0, None, closed="neither")],
    },
    prefer_skip_nested_validation=True,
)
def get_sord_soft_labels(
    n_classes: int, *, distance_scale: float
) -> NDArray[np.float64]:
    r"""Compute the SORD soft labels.

    The soft label of class :math:`j` is the softmax over the classes
    :math:`k` of :math:`-s |k - j|`. ``distance_scale=1`` gives the labels
    of [1]_, whose classification experiments use the distance
    :math:`\phi(r_t, r_i) = |r_t - r_i|` between the ranks of the classes.
    ``distance_scale`` is the ``alpha`` of ``SORDLoss`` in dlordinal.

    Parameters
    ----------
    n_classes : int
        The number of classes :math:`J`. Must be at least 2.

    distance_scale : float
        Factor :math:`s` of the distance between classes. Must be positive.
        A larger value gives sharper rows.

    Returns
    -------
    probs : ndarray of shape (n_classes, n_classes)
        Soft labels. Row ``j`` is the target distribution of class ``j``.

    See Also
    --------
    get_exponential_soft_labels : The same labels with ``p=1`` and
        ``tau=1 / distance_scale``.

    References
    ----------
    .. [1] R. Díaz and A. Marathe, "Soft labels for ordinal regression",
       Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
       Recognition, pp. 4733-4742, 2019,
       https://doi.org/10.1109/CVPR.2019.00487

    Examples
    --------
    >>> from skordinal.preprocessing import get_sord_soft_labels
    >>> get_sord_soft_labels(3, distance_scale=2.0).round(4)
    array([[0.8668, 0.1173, 0.0159],
           [0.1065, 0.787 , 0.1065],
           [0.0159, 0.1173, 0.8668]])
    """
    classes = np.arange(n_classes, dtype=np.float64)
    distance = np.abs(np.subtract.outer(classes, classes))
    return softmax(-distance_scale * distance, axis=1)
