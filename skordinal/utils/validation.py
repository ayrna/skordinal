"""Validation utilities for ordinal classification."""

from __future__ import annotations

import numbers
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, DTypeLike, NDArray
from sklearn.utils import check_array
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_non_negative, column_or_1d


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


def _check_sample_weight(
    sample_weight: Any,
    X: NDArray,
    *,
    dtype: DTypeLike | None = None,
    ensure_non_negative: bool = False,
    copy: bool = False,
) -> NDArray:
    """Validate sample weights, which may not all be zero, as scikit-learn 1.9 does.
    Copy of ``sklearn.utils.validation._check_sample_weight`` of scikit-learn 1.9.1,
    since 1.8 accepts weights that are all zero. It works on NumPy arrays only, so
    ``X`` must be an array and there is no array API namespace or device, and it
    has no ``force_float_dtype``, ``ensure_same_device`` or
    ``allow_all_zero_weights``, which keep their defaults.
    """
    # Take float64 for a dtype that is not a float
    n_samples = X.shape[0]
    if dtype is not None and dtype not in (np.float64, np.float32):
        dtype = np.float64

    # Expand None or a scalar, or validate an array of one weight per sample
    if sample_weight is None:
        sample_weight = np.ones(n_samples, dtype=dtype)
    elif isinstance(sample_weight, numbers.Number):
        sample_weight = np.full(n_samples, sample_weight, dtype=dtype)
    else:
        sample_weight = check_array(
            sample_weight,
            accept_sparse=False,
            ensure_2d=False,
            dtype=[np.float64, np.float32] if dtype is None else dtype,
            order="C",
            copy=copy,
            input_name="sample_weight",
        )
        if sample_weight.ndim != 1:
            raise ValueError(
                f"Sample weights must be 1D array or scalar, got "
                f"{sample_weight.ndim}D array. Expected either a scalar value "
                f"or a 1D array of length {n_samples}."
            )
        if sample_weight.shape != (n_samples,):
            raise ValueError(
                f"sample_weight.shape == {sample_weight.shape}, expected "
                f"{(n_samples,)}!"
            )

    # Reject weights that are all zero, and negative ones if asked
    if np.all(sample_weight == 0):
        raise ValueError("Sample weights must contain at least one non-zero number.")
    if ensure_non_negative:
        check_non_negative(sample_weight, "`sample_weight`")
    return sample_weight


def _weight_by_class(
    class_weight: dict | str | None,
    classes: NDArray,
    y_enc: NDArray[np.intp],
    sample_weight: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Multiply ``sample_weight`` by ``class_weight``, counting each class by weight.
    It returns ``sample_weight`` itself when ``class_weight`` is ``None``. With
    ``"balanced"`` the class weights are those of ``compute_class_weight`` given
    ``sample_weight``, except that a class whose samples all weigh zero keeps them
    at zero instead of dividing by its zero total. A dict is read as the loop of
    ``compute_class_weight`` of scikit-learn 1.9.1 reads it, a class it lacks weighing
    one and its error raised when it lacks a class and holds another key, except that
    each class is looked up as itself, not as ``int(c)`` or else ``str(c)``, so float,
    digit string, interval and mixed classes find their own keys. It raises a
    ``ValueError`` naming the first class of ``classes`` whose weight is not a finite
    non-negative number, and ``_check_sample_weight``'s error when it leaves every
    weight at zero.
    """
    # Return the weights unchanged, or balanced by the weighted count of each class
    if class_weight is None:
        return sample_weight
    if isinstance(class_weight, str):
        counts = np.bincount(y_enc, weights=sample_weight, minlength=len(classes))
        total = counts.sum()
        counts[counts == 0.0] = 1.0
        return sample_weight * (total / (len(classes) * counts))[y_enc]

    # Reject a dict that lacks a class while it holds another key
    found = np.array([label in class_weight for label in classes], dtype=bool)
    if not found.all() and found.sum() != len(class_weight):
        raise ValueError(
            f"The classes, {classes[~found].tolist()}, are not in class_weight"
        )

    # Take each weight given, or one, rejecting a weight that is not a valid number
    weights = []
    for label, name in zip(classes, classes.tolist()):
        weight = class_weight.get(label, 1.0)
        weight = float(weight) if isinstance(weight, numbers.Real) else weight
        if not (isinstance(weight, float) and np.isfinite(weight) and weight >= 0.0):
            raise ValueError(
                "class_weight must be finite and non-negative; got "
                f"{weight!r} for class {name!r}."
            )
        weights.append(weight)

    # Weigh each sample by its class, rejecting weights that are all zero
    sample_weight = sample_weight * np.array(weights)[y_enc]
    if not sample_weight.any():
        raise ValueError("Sample weights must contain at least one non-zero number.")
    return sample_weight


def _compute_class_sample_weight(
    class_weight: dict | str | None,
    classes: NDArray,
    y_encoded: NDArray[np.intp],
) -> NDArray[np.float64]:
    """Compute class weights with a finite positive total over training samples."""
    weights = _weight_by_class(
        class_weight, classes, y_encoded, np.ones(y_encoded.shape, dtype=np.float64)
    )
    with np.errstate(over="ignore"):
        total_weight = weights.sum()
    if not np.isfinite(total_weight) or total_weight <= 0.0:
        raise ValueError(
            "Class weights must have a finite positive sum over training samples."
        )
    return weights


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
