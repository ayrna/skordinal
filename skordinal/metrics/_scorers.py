"""Scorer registry for ordinal classification metrics."""

import copy
from inspect import signature

from sklearn.metrics import accuracy_score, make_scorer, mean_absolute_error
from sklearn.utils._param_validation import validate_params

from ._metrics import (
    accuracy_off1_score,
    average_mean_absolute_error,
    geometric_mean_score,
    gmsec_score,
    kendalls_tau,
    maximum_mean_absolute_error,
    mean_extreme_sensitivity_score,
    mean_zero_one_error,
    minimum_sensitivity_score,
    spearmans_rho,
    weighted_kappa_score,
)

_SCORERS = {
    "neg_average_mean_absolute_error": make_scorer(
        average_mean_absolute_error, greater_is_better=False
    ),
    "neg_mean_absolute_error": make_scorer(
        mean_absolute_error, greater_is_better=False
    ),
    "neg_maximum_mean_absolute_error": make_scorer(
        maximum_mean_absolute_error, greater_is_better=False
    ),
    "neg_mean_zero_one_error": make_scorer(
        mean_zero_one_error, greater_is_better=False
    ),
    "accuracy_score": make_scorer(accuracy_score),
    "accuracy_off1_score": make_scorer(accuracy_off1_score),
    "geometric_mean_score": make_scorer(geometric_mean_score),
    "gmsec": make_scorer(gmsec_score),
    "mean_extreme_sensitivity": make_scorer(mean_extreme_sensitivity_score),
    "kendalls_tau": make_scorer(kendalls_tau),
    "minimum_sensitivity": make_scorer(minimum_sensitivity_score),
    "spearmans_rho": make_scorer(spearmans_rho),
    "weighted_kappa": make_scorer(weighted_kappa_score),
}


@validate_params(
    {"scoring": [str, callable, None], "labels": ["array-like", None]},
    prefer_skip_nested_validation=True,
)
def get_ordinal_scorer(scoring, *, labels=None):
    """Return a scikit-learn-compatible scorer.

    Every registered scorer is greater-is-better, matching the
    scikit-learn convention: a metric where a lower value is better is
    registered only under its ``neg_``-prefixed name.

    Parameters
    ----------
    scoring : str, callable or None
        Scorer name. Use :func:`get_ordinal_scorer_names` for the full
        list. Leading and trailing whitespace is stripped before lookup.
        A callable is returned as is, and ``None`` returns ``None``,
        matching :func:`sklearn.metrics.get_scorer`.

    labels : array-like of shape (n_classes,), default=None
        Ordinal scale in increasing order, forwarded as ``labels`` to a
        registered metric that accepts it. Without it, each scored split
        takes the union of its true and predicted labels as the scale. A
        cross-validation fold that holds and predicts no sample of an
        intermediate class then collapses the rank gap that class spans.
        Pass the classes of the full training set to score every fold on
        the same scale. A metric without a ``labels`` argument and a
        callable ``scoring`` ignore it.

    Returns
    -------
    scorer : callable or None
        A scorer compatible with :class:`~sklearn.model_selection.GridSearchCV`
        and :func:`~sklearn.model_selection.cross_val_score`.

    Raises
    ------
    ValueError
        If ``scoring`` is a string that is not a registered scorer name.

    Notes
    -----
    Returns a fresh copy of the registered scorer on every call, so
    mutating the result does not affect subsequent lookups.

    Examples
    --------
    >>> from skordinal.metrics import get_ordinal_scorer
    >>> scorer = get_ordinal_scorer("neg_mean_absolute_error")
    >>> callable(scorer)
    True

    """
    if not isinstance(scoring, str):
        return scoring
    key = scoring.strip()
    if key in _SCORERS:
        scorer = copy.deepcopy(_SCORERS[key])
        if labels is not None and "labels" in signature(scorer._score_func).parameters:
            scorer._kwargs["labels"] = labels
        return scorer
    if f"neg_{key}" in _SCORERS:
        raise ValueError(
            f"Unknown scorer name: {scoring!r}. A scorer must be "
            f"greater-is-better, so a loss is only registered as 'neg_{key}'."
        )
    raise ValueError(
        f"Unknown scorer name: {scoring!r}. Available: {get_ordinal_scorer_names()}."
    )


def get_ordinal_scorer_names():
    """Return the sorted list of registered ordinal scorer names.

    Returns
    -------
    names : list of str
        Sorted list of all scorer names accepted by :func:`get_ordinal_scorer`.

    Examples
    --------
    >>> from skordinal.metrics import get_ordinal_scorer_names
    >>> all_scorers = get_ordinal_scorer_names()
    >>> type(all_scorers)
    <class 'list'>
    >>> "neg_mean_absolute_error" in all_scorers
    True
    >>> "accuracy_score" in all_scorers
    True

    """
    return sorted(_SCORERS)
