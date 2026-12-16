"""Ordinal classification metrics and their scorers."""

from sklearn.metrics import accuracy_score, mean_absolute_error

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
    ranked_probability_score_loss,
    spearmans_rho,
    weighted_kappa_score,
)
from ._scorers import get_ordinal_scorer, get_ordinal_scorer_names

__all__ = [
    "accuracy_off1_score",
    "accuracy_score",
    "average_mean_absolute_error",
    "geometric_mean_score",
    "get_ordinal_scorer",
    "get_ordinal_scorer_names",
    "gmsec_score",
    "kendalls_tau",
    "maximum_mean_absolute_error",
    "mean_absolute_error",
    "mean_extreme_sensitivity_score",
    "mean_zero_one_error",
    "minimum_sensitivity_score",
    "ranked_probability_score_loss",
    "spearmans_rho",
    "weighted_kappa_score",
]
