"""Metrics for ordinal classification."""

import warnings
from numbers import Real

import numpy as np
import scipy.stats
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.utils._param_validation import Interval, StrOptions, validate_params

from ._base import (
    _check_numeric_targets,
    _check_ordinal_labels,
    _check_targets,
    _confusion_matrix,
    _unique_labels,
    _validate_multiclass_probabilistic_prediction,
)


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def average_mean_absolute_error(y_true, y_pred, *, labels=None, sample_weight=None):
    """Compute the average mean absolute error (AMAE).

    The mean absolute error between the ranks of the true and the predicted
    classes is computed for each class of ``y_true``, and these errors are
    averaged with equal weight, so that the frequent classes do not dominate
    the score. The best value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    loss : float
        Average mean absolute error.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its error is undefined.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import average_mean_absolute_error
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> average_mean_absolute_error(y_true, y_pred)
    0.125
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Skip the classes absent from y_true, whose error is undefined
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")

    # Average the rank error of each remaining class
    ranks = np.arange(len(labels))
    errors = (cm * np.abs(ranks[:, None] - ranks)).sum(axis=1)
    return float(np.mean(errors[support > 0] / support[support > 0]))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def maximum_mean_absolute_error(y_true, y_pred, *, labels=None, sample_weight=None):
    """Compute the maximum mean absolute error (MMAE).

    The mean absolute error between the ranks of the true and the predicted
    classes is computed for each class of ``y_true``, and the largest one is
    returned, that of the worst predicted class. The best value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    loss : float
        Maximum mean absolute error.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its error is undefined.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import maximum_mean_absolute_error
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> maximum_mean_absolute_error(y_true, y_pred)
    0.5
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Skip the classes absent from y_true, whose error is undefined
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")

    # Take the largest rank error of the remaining classes
    ranks = np.arange(len(labels))
    errors = (cm * np.abs(ranks[:, None] - ranks)).sum(axis=1)
    return float(np.max(errors[support > 0] / support[support > 0]))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def mean_zero_one_error(y_true, y_pred, *, sample_weight=None):
    """Compute the mean zero-one error (MZE).

    The fraction of misclassifications, ``1 - accuracy``, as returned by
    :func:`sklearn.metrics.zero_one_loss`. The best value is 0 and the worst
    value is 1.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    loss : float
        Fraction of misclassifications.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import mean_zero_one_error
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> mean_zero_one_error(y_true, y_pred)
    0.2857142857142857
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _unique_labels(y_true, y_pred)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)
    return float(1 - np.diagonal(cm).sum() / cm.sum())


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def accuracy_off1_score(y_true, y_pred, *, labels=None, sample_weight=None):
    """Compute the 1-off accuracy.

    The fraction of samples whose predicted class is at most one rank away
    from the true one. The best value is 1 and the worst value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    score : float
        1-off accuracy.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import accuracy_off1_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 0, 0, 1])
    >>> accuracy_off1_score(y_true, y_pred)
    0.8571428571428571
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Count the predictions at most one rank away
    ranks = np.arange(len(labels))
    near = np.abs(ranks[:, None] - ranks) <= 1
    return float(np.sum(near * cm) / np.sum(cm))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def geometric_mean_score(y_true, y_pred, *, sample_weight=None):
    """Compute the geometric mean of the per-class sensitivities.

    The geometric mean (G-mean) is the root of the product of the
    sensitivities, or recalls, of the classes of ``y_true``, so it is 0 when a
    class is never predicted correctly. The best value is 1 and the worst
    value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    score : float
        Geometric mean of the sensitivities.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its sensitivity is undefined. The function of the same name in
    imbalanced-learn counts it as 0.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import geometric_mean_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> geometric_mean_score(y_true, y_pred)
    0.8408964152537145
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _unique_labels(y_true, y_pred)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Skip the classes absent from y_true, whose recall is undefined
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")
    recall = np.diagonal(cm)[support > 0] / support[support > 0]

    # Return 0 for a zero recall, else average the logs to avoid underflow
    if (recall == 0).any():
        return 0.0
    return float(np.exp(np.log(recall).mean()))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def gmsec_score(y_true, y_pred, *, labels=None, sample_weight=None):
    """Compute the geometric mean of the sensitivities of the extreme classes.

    GMSEC [1]_ is the geometric mean of the sensitivities of the lowest and
    the highest classes of ``y_true``. The best value is 1 and the worst value
    is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    score : float
        Geometric mean of the sensitivities of the extreme classes.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its sensitivity is undefined.

    References
    ----------
    .. [1] V. M. Vargas, P. A. Gutiérrez, J. Barbero-Gómez and
           C. Hervás-Martínez, "Improving the classification of extreme
           classes by means of loss regularisation and generalised beta
           distributions", arXiv:2407.12417, 2024,
           https://doi.org/10.48550/arXiv.2407.12417

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import gmsec_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> gmsec_score(y_true, y_pred)
    0.7071067811865476
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Take the recalls of the extreme classes of y_true
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")
    recall = np.diagonal(cm)[support > 0] / support[support > 0]
    return float(np.sqrt(recall[0] * recall[-1]))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def minimum_sensitivity_score(y_true, y_pred, *, sample_weight=None):
    """Compute the minimum sensitivity (MS).

    The lowest sensitivity, or recall, of the classes of ``y_true``, that of
    the worst recognized class. The best value is 1 and the worst value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    score : float
        Minimum sensitivity.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its sensitivity is undefined.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import minimum_sensitivity_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> minimum_sensitivity_score(y_true, y_pred)
    0.5
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _unique_labels(y_true, y_pred)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Skip the classes absent from y_true, whose recall is undefined
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")
    recall = np.diagonal(cm)[support > 0] / support[support > 0]
    return float(np.min(recall))


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "sample_weight": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def mean_extreme_sensitivity_score(y_true, y_pred, *, labels=None, sample_weight=None):
    """Compute the mean of the sensitivities of the extreme classes.

    The arithmetic mean of the sensitivities of the lowest and the highest
    classes of ``y_true``. The best value is 1 and the worst value is 0.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    Returns
    -------
    score : float
        Mean of the sensitivities of the extreme classes.

    Notes
    -----
    A class of ``y_pred`` absent from ``y_true`` is left out with a warning,
    since its sensitivity is undefined.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import mean_extreme_sensitivity_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> mean_extreme_sensitivity_score(y_true, y_pred)
    0.75
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Take the recalls of the extreme classes of y_true
    support = cm.sum(axis=1)
    if cm.sum(axis=0)[support == 0].any():
        warnings.warn("y_pred contains classes not in y_true")
    recall = np.diagonal(cm)[support > 0] / support[support > 0]
    return float((recall[0] + recall[-1]) / 2.0)


@validate_params(
    {"y_true": ["array-like"], "y_pred": ["array-like"]},
    prefer_skip_nested_validation=True,
)
def kendalls_tau(y_true, y_pred):
    """Compute Kendall's tau.

    Kendall's tau-b measures the ordinal association between ``y_true`` and
    ``y_pred`` by comparing their concordant and discordant pairs of samples,
    with a correction for ties, as computed by :func:`scipy.stats.kendalltau`.
    The best value is 1 and the worst value is -1.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    Returns
    -------
    tau : float
        Kendall's tau-b.

    Notes
    -----
    The labels must be numeric, since the ordinal order of strings cannot be
    inferred. The coefficient is undefined for a constant input, and 0.0, no
    association, is then returned. There is no ``sample_weight``, since
    :func:`scipy.stats.kendalltau` takes none.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import kendalls_tau
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> kendalls_tau(y_true, y_pred)
    0.8140915784106943
    """
    y_true, y_pred = _check_numeric_targets(y_true, y_pred)
    if np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return 0.0
    return float(scipy.stats.kendalltau(y_true, y_pred).statistic)


@validate_params(
    {"y_true": ["array-like"], "y_pred": ["array-like"]},
    prefer_skip_nested_validation=True,
)
def spearmans_rho(y_true, y_pred):
    """Compute Spearman's rho.

    Spearman's rho is the Pearson correlation between the ranks of ``y_true``
    and ``y_pred``, tied samples taking their average rank, as computed by
    :func:`scipy.stats.spearmanr`. The best value is 1 and the worst value is
    -1.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    Returns
    -------
    rho : float
        Spearman's rho.

    Notes
    -----
    The labels must be numeric, since the ordinal order of strings cannot be
    inferred. The coefficient is undefined for a constant input, and 0.0, no
    association, is then returned. There is no ``sample_weight``, since
    :func:`scipy.stats.spearmanr` takes none.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import spearmans_rho
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> spearmans_rho(y_true, y_pred)
    0.8464861424907173
    """
    y_true, y_pred = _check_numeric_targets(y_true, y_pred)
    if np.unique(y_true).size < 2 or np.unique(y_pred).size < 2:
        return 0.0
    return float(scipy.stats.spearmanr(y_true, y_pred).statistic)


@validate_params(
    {
        "y_true": ["array-like"],
        "y_pred": ["array-like"],
        "labels": ["array-like", None],
        "weights": [StrOptions({"linear", "quadratic"})],
        "sample_weight": ["array-like", None],
        "replace_undefined_by": [Interval(Real, -1.0, 1.0, closed="both"), "nan"],
    },
    prefer_skip_nested_validation=True,
)
def weighted_kappa_score(
    y_true,
    y_pred,
    *,
    labels=None,
    weights="linear",
    sample_weight=None,
    replace_undefined_by=np.nan,
):
    """Compute Cohen's weighted kappa.

    The kappa statistic compares the disagreement between ``y_true`` and
    ``y_pred`` with the one expected by chance, weighting each disagreement by
    the distance between the ranks of its classes, so that an error of one
    rank costs less than a larger one. It equals
    :func:`sklearn.metrics.cohen_kappa_score` with the same ``labels`` and
    ``weights``.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        Ground truth (correct) target values.

    y_pred : array-like of shape (n_samples,)
        Estimated targets as returned by a classifier.

    labels : array-like of shape (n_classes,), default=None
        List of labels in ascending ordinal order, whose positions are the
        ranks of the classes. It must contain every label of ``y_true`` and
        ``y_pred``. If ``None`` is given, those that appear at least once in
        ``y_true`` or ``y_pred`` are used in sorted order, which requires
        numeric labels, since the ordinal order of strings cannot be inferred.

    weights : {"linear", "quadratic"}, default="linear"
        Weighting type to calculate the score, ``"linear"`` for the cost
        ``|i - j|`` and ``"quadratic"`` for the cost ``(i - j) ** 2`` between
        the ranks ``i`` and ``j``. The unweighted kappa, which ignores the
        order of the classes, is :func:`sklearn.metrics.cohen_kappa_score`.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    replace_undefined_by : np.nan, float in [-1.0, 1.0], default=np.nan
        Sets the return value when the metric is undefined. This can happen
        when ``y_true`` and ``y_pred`` hold a single label, the same in both.
        In this case, an :class:`~sklearn.exceptions.UndefinedMetricWarning` is
        raised. It takes ``np.nan`` to return ``np.nan``, or a floating point
        value in the range of [-1.0, 1.0] to return a specific value.

    Returns
    -------
    kappa : float
        The kappa statistic, which is a number between -1.0 and 1.0. The
        maximum value means complete agreement, the minimum value means
        complete disagreement, and 0.0 indicates no agreement beyond what
        would be expected by chance.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import weighted_kappa_score
    >>> y_true = np.array([0, 0, 1, 2, 3, 0, 0])
    >>> y_pred = np.array([0, 1, 1, 2, 3, 0, 1])
    >>> weighted_kappa_score(y_true, y_pred)
    0.7586206896551724
    >>> weighted_kappa_score(y_true, y_pred, weights="quadratic")
    0.8771929824561403
    """
    y_true, y_pred, sample_weight = _check_targets(y_true, y_pred, sample_weight)
    labels = _check_ordinal_labels(y_true, y_pred, labels)
    cm = _confusion_matrix(y_true, y_pred, labels=labels, sample_weight=sample_weight)

    # Weigh each disagreement by the distance between its ranks
    ranks = np.arange(len(labels))
    costs = np.abs(ranks[:, None] - ranks)
    if weights == "quadratic":
        costs = costs**2

    # Compare the disagreement with the one expected by chance
    pred_totals = cm.sum(axis=0)
    expected = np.outer(cm.sum(axis=1), pred_totals) / pred_totals.sum()
    chance = (costs * expected).sum()
    if chance == 0:
        warnings.warn(
            "`y_true`, `y_pred` and `labels` have only one label in common. "
            "`weighted_kappa_score` is undefined and set to the value defined by the "
            f"`replace_undefined_by` param, which is set to {replace_undefined_by}.",
            UndefinedMetricWarning,
            stacklevel=2,
        )
        return float(replace_undefined_by)
    return float(1 - (costs * cm).sum() / chance)


@validate_params(
    {
        "y_true": ["array-like"],
        "y_proba": ["array-like"],
        "sample_weight": ["array-like", None],
        "labels": ["array-like", None],
    },
    prefer_skip_nested_validation=True,
)
def ranked_probability_score_loss(y_true, y_proba, *, sample_weight=None, labels=None):
    """Compute the ranked probability score loss.

    The ranked probability score [1]_ sums over the classes the squared
    differences between the predicted and the true cumulative distributions,
    and averages them over the samples, so that the probability of a class far
    from the true one costs more than that of a near one. The best value is 0
    and the worst value is ``n_classes - 1``.

    Parameters
    ----------
    y_true : array-like or label indicator matrix
        Ground truth (correct) labels for n_samples samples.

    y_proba : array-like of shape (n_samples,) or (n_samples, n_classes)
        Predicted probabilities, as returned by a classifier's
        ``predict_proba`` method. If ``y_proba.shape = (n_samples,)`` the
        probabilities provided are assumed to be that of the positive class.
        The columns of ``y_proba`` are assumed to correspond to ``labels``, in
        their order.

    sample_weight : array-like of shape (n_samples,), default=None
        Sample weights, which must be non-negative.

    labels : array-like of shape (n_classes,), default=None
        Class labels in ascending ordinal order, that of the columns of
        ``y_proba``, such as the ``classes_`` of a fitted classifier. If not
        provided, labels will be inferred from ``y_true`` in sorted order,
        which requires numeric labels, since the ordinal order of strings
        cannot be inferred.

    Returns
    -------
    score : float
        Ranked probability score loss.

    References
    ----------
    .. [1] S. Janitza, G. Tutz and A.-L. Boulesteix, "Random forest for ordinal
           responses: prediction and variable selection", Computational
           Statistics & Data Analysis, vol. 96, pp. 57-73, 2016,
           https://doi.org/10.1016/j.csda.2015.10.005

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.metrics import ranked_probability_score_loss
    >>> y_true = np.array([0, 0, 3, 2])
    >>> y_proba = np.array(
    ...     [[0.2, 0.4, 0.2, 0.2],
    ...      [0.7, 0.1, 0.1, 0.1],
    ...      [0.5, 0.05, 0.1, 0.35],
    ...      [0.1, 0.05, 0.65, 0.2]])
    >>> ranked_probability_score_loss(y_true, y_proba, labels=[0, 1, 2, 3])
    0.5068750000000001
    >>> ranked_probability_score_loss(y_true + 1, y_proba, labels=[1, 2, 3, 4])
    0.5068750000000001
    """
    y_true, y_proba, sample_weight = _validate_multiclass_probabilistic_prediction(
        y_true, y_proba, sample_weight, labels
    )

    # Compare the cumulative distributions below the last class, where both are one
    cum_true = np.arange(y_proba.shape[1] - 1) >= y_true[:, None]
    per_sample = ((y_proba[:, :-1].cumsum(axis=1) - cum_true) ** 2).sum(axis=1)
    return float(np.average(per_sample, weights=sample_weight))


_LABEL_METRICS = {
    "accuracy_off1_score": accuracy_off1_score,
    "accuracy_score": accuracy_score,
    "average_mean_absolute_error": average_mean_absolute_error,
    "geometric_mean_score": geometric_mean_score,
    "gmsec": gmsec_score,
    "kendalls_tau": kendalls_tau,
    "maximum_mean_absolute_error": maximum_mean_absolute_error,
    "mean_absolute_error": mean_absolute_error,
    "mean_extreme_sensitivity": mean_extreme_sensitivity_score,
    "mean_zero_one_error": mean_zero_one_error,
    "minimum_sensitivity": minimum_sensitivity_score,
    "spearmans_rho": spearmans_rho,
    "weighted_kappa": weighted_kappa_score,
}


def _resolve_label_metric(name):
    """Return the label metric registered under name, or raise ValueError."""
    if name not in _LABEL_METRICS:
        raise ValueError(
            f"Unknown metric name: {name!r}. Available: {sorted(_LABEL_METRICS)}."
        )
    return _LABEL_METRICS[name]
