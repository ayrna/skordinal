"""Validation utilities for ordinal classification."""

from __future__ import annotations

import numbers

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.utils import check_array
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import column_or_1d


def _is_numeric(labels: NDArray) -> bool:
    """Return whether every label is a real number, so sorting gives their order."""
    if labels.dtype.kind in "biuf":
        return True
    if labels.dtype.kind != "O":
        return False
    return all(isinstance(value, numbers.Real) for value in labels)


def _check_classes(classes: ArrayLike, *, input_name: str) -> NDArray:
    """Return a class array validated as 1-D and without a repeated class."""
    classes = check_array(classes, ensure_2d=False, dtype=None, input_name=input_name)
    if classes.ndim != 1:
        raise ValueError(
            f"{input_name} must be a 1-D array; got shape {classes.shape}."
        )
    if len(set(classes.tolist())) != classes.size:
        raise ValueError(
            f"{input_name} must not repeat a class; got {classes.tolist()}."
        )
    return classes


def _encode(
    values: ArrayLike,
    *,
    classes: ArrayLike,
    input_name: str = "y",
    classes_name: str = "the passed classes",
) -> NDArray[np.intp]:
    """Return the position of each value in ``classes``, which may be in any order.
    It raises a ValueError that names the values that ``classes`` lacks, whatever
    their type.
    """
    # Search each value among the sorted classes, flagging one unlike the class found
    values, classes = np.asarray(values), np.asarray(classes)
    try:
        order = np.argsort(classes)
        index = np.searchsorted(classes, values, sorter=order)
        positions = order[np.minimum(index, classes.size - 1)]
        unknown = classes[positions] != values
    except TypeError:
        # Look each value up instead when values and classes do not compare
        table = {label: position for position, label in enumerate(classes.tolist())}
        positions = np.array(
            [table.get(value, -1) for value in values.ravel().tolist()], dtype=np.intp
        ).reshape(values.shape)
        unknown = positions < 0

    # Name the unknown values once each, sorted when they compare with each other
    if unknown.any():
        unknown_values = values[unknown]
        try:
            listed = np.unique(unknown_values).tolist()
        except TypeError:
            listed = list(dict.fromkeys(unknown_values.tolist()))
        raise ValueError(
            f"{input_name} contains values {listed} "
            f"not belonging to {classes_name} {classes.tolist()}."
        )
    return positions


def check_ordinal_targets(
    y: ArrayLike, *, classes: ArrayLike | None = None
) -> tuple[NDArray, NDArray[np.intp]]:
    """Validate an ordinal target vector and return its integer encoding.

    The ordinal order is that of ``classes``, else that of an ordered
    ``pandas.Categorical``, else the sort order of numeric labels. A column
    vector is raveled with a ``DataConversionWarning``.

    Parameters
    ----------
    y : array-like of shape (n_samples,)
        Target labels. Without ``classes`` or an ordered
        ``pandas.Categorical`` they must be numeric. An object array of
        numbers is converted as NumPy converts the list of them, so integer
        labels give integer classes.

    classes : array-like of shape (n_classes,), default=None
        Classes in ascending ordinal order, covering every label of ``y``.

    Returns
    -------
    classes : ndarray of shape (n_classes,)
        The classes present in ``y``, in ordinal order.

    y_encoded : ndarray of shape (n_samples,)
        Position of each label in ``classes``.

    Raises
    ------
    ValueError
        If ``y`` has fewer than two classes, non-numeric labels without an
        order or a label outside ``classes``, or if ``classes`` repeats a
        class.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from skordinal.utils.validation import check_ordinal_targets
    >>> classes, y_enc = check_ordinal_targets(np.array([3, 1, 2, 1, 3]))
    >>> classes
    array([1, 2, 3])
    >>> y_enc
    array([2, 0, 1, 0, 2])
    >>> y = pd.Categorical(
    ...     ["high", "low", "mid"], categories=["low", "mid", "high"], ordered=True
    ... )
    >>> classes, y_enc = check_ordinal_targets(y)
    >>> classes
    array(['low', 'mid', 'high'], dtype=object)
    >>> y_enc
    array([2, 0, 1])
    """
    # Reject a missing target, as validate_data does
    if y is None:
        raise ValueError("requires y to be passed, but the target y is None.")

    # Take the order of an ordered categorical unless classes is given
    dtype = getattr(y, "dtype", None)
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        dtype = y.dtypes.iloc[0]
    if classes is None and isinstance(dtype, pd.CategoricalDtype) and dtype.ordered:
        classes = dtype.categories

    # Validate y as a non-empty vector, raveling a column with a warning
    y = check_array(
        y, ensure_2d=False, dtype=None, ensure_min_samples=1, input_name="y"
    )
    y = column_or_1d(y, warn=True)

    # Infer the dtype of an object array of numbers, which type_of_target calls unknown
    numeric = _is_numeric(y)
    if numeric and y.dtype.kind == "O":
        y = np.asarray(y.tolist())

    # Sort numeric labels, or keep the given classes present in y in their order
    if classes is None:
        check_classification_targets(y)
        if not numeric:
            raise ValueError(
                "y must be numeric or an ordered pandas.Categorical to determine "
                f"the ordinal order; got {np.unique(y).tolist()}."
            )
        classes, y_encoded = np.unique(y, return_inverse=True)
    else:
        classes = _check_classes(classes, input_name="classes")
        positions = _encode(y, classes=classes)
        present = np.bincount(positions, minlength=classes.size) > 0
        classes = classes[present]
        y_encoded = np.cumsum(present)[positions] - 1

    # Require two classes
    if classes.size < 2:
        raise ValueError(
            "The number of classes has to be greater than one; got 1 class"
        )
    return classes, y_encoded.astype(np.intp, copy=False)


def check_thresholds(thresholds: ArrayLike) -> None:
    """Check that a threshold vector is finite and non-decreasing.

    Equal thresholds are valid.

    Parameters
    ----------
    thresholds : array-like of shape (n_classes - 1,)
        Thresholds between consecutive classes.

    Raises
    ------
    ValueError
        If ``thresholds`` is not 1-D, is empty, holds a non-finite value or
        decreases.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.utils.validation import check_thresholds
    >>> check_thresholds(np.array([-1.0, 0.0, 1.0]))
    """
    # Reject a vector that is not 1-D, is empty or holds a non-finite value
    thresholds = np.asarray(thresholds, dtype=float)
    if thresholds.ndim != 1:
        raise ValueError(
            f"thresholds must be a 1-D array; got shape {thresholds.shape}."
        )
    if thresholds.size < 1:
        raise ValueError("thresholds must have length >= 1; got 0.")
    if not np.isfinite(thresholds).all():
        raise ValueError(f"thresholds must be finite; got {thresholds.tolist()}.")

    # Compare neighbors, since np.diff overflows between extreme values
    if (thresholds[1:] < thresholds[:-1]).any():
        raise ValueError(
            f"thresholds must be non-decreasing; got {thresholds.tolist()}."
        )
