"""Ordinal preprocessing utilities."""

from ._coding import build_coding_matrix
from ._soft_labels import (
    get_beta_soft_labels,
    get_binomial_soft_labels,
    get_exponential_soft_labels,
    get_general_triangular_soft_labels,
    get_geometric_soft_labels,
    get_poisson_soft_labels,
    get_sord_soft_labels,
    get_triangular_soft_labels,
)

__all__ = [
    "build_coding_matrix",
    "get_beta_soft_labels",
    "get_binomial_soft_labels",
    "get_exponential_soft_labels",
    "get_general_triangular_soft_labels",
    "get_geometric_soft_labels",
    "get_poisson_soft_labels",
    "get_sord_soft_labels",
    "get_triangular_soft_labels",
]
