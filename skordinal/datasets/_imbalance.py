"""Class-imbalance metrics for ordinal classification targets."""

from __future__ import annotations

from collections import Counter

from sklearn.utils._param_validation import validate_params
from sklearn.utils.validation import check_array


def _class_counts(y) -> dict[object, int]:
    """Return the count of each class in a one-dimensional target array."""
    targets = check_array(y, ensure_2d=False, dtype=None, input_name="y")
    if targets.ndim != 1:
        raise ValueError(f"y must be one-dimensional; got shape {targets.shape}.")

    counts = dict(Counter(targets.tolist()))
    if len(counts) < 2:
        raise ValueError("y must contain at least two distinct classes.")
    return counts


def _class_imbalance_ratios(class_counts: dict[object, int]) -> list[float]:
    """Return the per-class imbalance ratios for validated class counts."""
    total_samples = sum(class_counts.values())
    n_classes = len(class_counts)
    return [
        (total_samples - count) / ((n_classes - 1) * count)
        for count in class_counts.values()
    ]


@validate_params({"y": ["array-like"]}, prefer_skip_nested_validation=True)
def average_imbalance_ratio(y) -> float:
    """Compute the average imbalance ratio (AIR) from class labels.

    The imbalance ratio of class :math:`j` is :math:`(N - n_j) / ((K - 1) n_j)`,
    where :math:`N` is the number of samples, :math:`n_j` that of class
    :math:`j` and :math:`K` the number of classes. AIR is the mean of these
    ratios over the classes, so a balanced dataset has AIR equal to 1.

    The ratio without the factor :math:`K - 1` was introduced for ordinal class
    imbalance by Pérez-Ortiz et al. [1]_. The factor, which makes the ratio of a
    balanced dataset equal to 1, follows Vargas et al. [2]_.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Array of original class labels per sample.

    Returns
    -------
    air : float
        Mean of the imbalance ratios of the classes.

    Raises
    ------
    ValueError
        If ``y`` is not one-dimensional or contains fewer than two distinct
        classes.

    References
    ----------
    .. [1] M. Pérez-Ortiz, A. Sáez, J. Sánchez-Monedero, P. A. Gutiérrez,
           and C. Hervás-Martínez, "Tackling the ordinal and imbalance nature
           of a melanoma image classification problem," 2016 International
           Joint Conference on Neural Networks (IJCNN), pp. 2156-2163, 2016.
           https://doi.org/10.1109/IJCNN.2016.7727466
    .. [2] V. M. Vargas, D. Guijo-Rubio, R. Ayllón-Gavilán, A. M.
           Gómez-Orellana, P. A. Gutiérrez, and C. Hervás-Martínez,
           "Soft labelling for deep ordinal classification: an experimental
           review," IEEE Transactions on Knowledge and Data Engineering,
           2026. https://doi.org/10.1109/TKDE.2026.3681678

    Examples
    --------
    >>> from skordinal.datasets import average_imbalance_ratio
    >>> average_imbalance_ratio([0, 0, 0, 1, 1, 2])
    1.3333333333333333
    """
    class_counts = _class_counts(y)
    class_irs = _class_imbalance_ratios(class_counts)
    return sum(class_irs) / len(class_irs)


@validate_params({"y": ["array-like"]}, prefer_skip_nested_validation=True)
def maximum_imbalance_ratio(y) -> float:
    """Compute the maximum imbalance ratio (MIR) from class labels.

    MIR is the number of samples of the majority class divided by that of the
    minority class, so a balanced dataset has MIR equal to 1.

    The ratio is a standard measure of class imbalance, whose use and limits
    in multi-class problems Ortigosa-Hernández et al. [1]_ discuss.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Array of original class labels per sample.

    Returns
    -------
    mir : float
        Number of samples of the majority class over that of the minority one.

    Raises
    ------
    ValueError
        If ``y`` is not one-dimensional or contains fewer than two distinct
        classes.

    References
    ----------
    .. [1] J. Ortigosa-Hernández, I. Inza, and J. A. Lozano, "Measuring the
           class-imbalance extent of multi-class problems," Pattern
           Recognition Letters, vol. 98, pp. 32-38, 2017.
           https://doi.org/10.1016/j.patrec.2017.08.002

    Examples
    --------
    >>> from skordinal.datasets import maximum_imbalance_ratio
    >>> maximum_imbalance_ratio([0, 0, 0, 1, 1, 2])
    3.0
    """
    class_counts = _class_counts(y)
    return max(class_counts.values()) / min(class_counts.values())
