"""Validation and counting shared by the ordinal metrics."""

import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.utils import check_array, check_consistent_length

from skordinal.utils.validation import (
    _check_classes,
    _check_sample_weight,
    _encode,
    _is_numeric,
)


def _check_target(y, *, input_name):
    """Return a target validated as a 1-D array of class labels, raveling a column
    and rejecting bytes and continuous values.
    """
    # Ravel a column without column_or_1d, which would validate again
    y = check_array(y, ensure_2d=False, dtype=None, input_name=input_name)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(
            f"y should be a 1d array, got an array of shape {y.shape} instead."
        )
    if isinstance(y[0], bytes):
        raise TypeError(
            "Support for labels represented as bytes is not supported. Convert "
            "the labels to a string or integer format."
        )

    # Reject continuous values
    if y.dtype.kind == "f":
        continuous = y[np.trunc(y) != y]
    elif y.dtype.kind == "O":
        continuous = y[
            [
                isinstance(v, Real)
                and not isinstance(v, Integral)
                and not float(v).is_integer()
                for v in y
            ]
        ]
    else:
        continuous = y[:0]
    if continuous.size:
        raise ValueError(
            f"{input_name} must hold class labels; got continuous values "
            f"{np.unique(continuous)[:5].tolist()}."
        )
    return y


def _check_targets(y_true, y_pred, sample_weight=None):
    """Return the targets of a metric, validated as class labels of equal length,
    and its validated sample weights.
    """
    y_true = _check_target(y_true, input_name="y_true")
    y_pred = _check_target(y_pred, input_name="y_pred")
    check_consistent_length(y_true, y_pred)
    if sample_weight is None:
        return y_true, y_pred, None

    # Reject negative and all-zero weights
    sample_weight = _check_sample_weight(
        sample_weight, y_true, dtype=np.float64, ensure_non_negative=True
    )
    return y_true, y_pred, sample_weight


def _check_ordinal_labels(y_true, y_pred, labels):
    """Return the classes of a metric in ordinal order, ``labels`` as given or else
    the sorted labels of the data, which must then be numeric.
    """
    if labels is not None:
        return _check_classes(labels, input_name="labels")
    labels = np.union1d(y_true, y_pred)
    if not _is_numeric(labels):
        raise ValueError(
            "y_true and y_pred must be numeric unless labels is given; got "
            f"{labels.tolist()}."
        )
    return labels


def _confusion_matrix(y_true, y_pred, *, labels, sample_weight=None):
    """Return the confusion matrix of the classes of ``labels``, in their order,
    equal to scikit-learn's ``confusion_matrix`` but raising for a label that
    ``labels`` lacks.
    """
    n_classes = len(labels)
    true_pos = _encode(
        y_true, classes=labels, input_name="y_true", classes_name="the passed labels"
    )
    pred_pos = _encode(
        y_pred, classes=labels, input_name="y_pred", classes_name="the passed labels"
    )
    cm = np.bincount(
        true_pos * n_classes + pred_pos, weights=sample_weight, minlength=n_classes**2
    )
    return cm.reshape(n_classes, n_classes)


def _unique_labels(y_true, y_pred):
    """Return the sorted labels of y_true and y_pred, which must be all strings or
    all numbers.
    """
    uniques = np.unique(y_true), np.unique(y_pred)
    if len({isinstance(label, str) for unique in uniques for label in unique}) > 1:
        raise ValueError(
            "Mix of label input types (string and number); "
            f"Got {uniques[0]} and {uniques[1]}."
        )
    return np.union1d(*uniques)


def _check_numeric_targets(y_true, y_pred):
    """Return the targets of a rank correlation validated as numeric arrays, since
    the ordinal order of strings cannot be inferred.
    """
    y_true, y_pred, _ = _check_targets(y_true, y_pred)
    for name, y in (("y_true", y_true), ("y_pred", y_pred)):
        if not _is_numeric(y):
            non_numeric = [v for v in y.tolist() if not isinstance(v, Real)]
            raise ValueError(
                f"{name} must hold numeric labels, ordinal categories encoded as "
                f"integers in their order; got {non_numeric[:5]}."
            )

    # Replace object arrays, on which scipy fails, by their ranks among their values
    if y_true.dtype == object:
        y_true = np.unique(y_true, return_inverse=True)[1]
    if y_pred.dtype == object:
        y_pred = np.unique(y_pred, return_inverse=True)[1]
    return y_true, y_pred


def _validate_multiclass_probabilistic_prediction(
    y_true, y_proba, sample_weight, labels
):
    """Return the inputs of a probabilistic metric validated by the checks of
    scikit-learn's function of the same name, with the columns of y_proba in the
    order of labels, not sorted, and y_true as the column of each sample, not one-hot,
    a 2-D y_true being rejected unless each of its rows is one-hot.
    """
    # Find the column of each sample, from a one-hot y_true or its label
    if labels is not None:
        labels = _check_classes(labels, input_name="labels")
        if len(labels) < 2:
            raise ValueError(
                f"The labels array needs to contain at least two labels, got {labels}."
            )
    if np.ndim(y_true) == 2 and np.shape(y_true)[1] > 1:
        y_true = check_array(y_true, dtype=None, input_name="y_true")

        # Reject a 2-D y_true unless each row holds a single 1 and zeros elsewhere
        one_hot = np.isin(y_true, (0, 1)).all(axis=1)
        one_hot[one_hot] = y_true[one_hot].sum(axis=1) == 1
        if not one_hot.all():
            raise ValueError(
                "y_true must hold a single 1 and zeros elsewhere in each row of a "
                f"2-D array; got {y_true[~one_hot][:5].tolist()}."
            )
        n_classes, y_true = y_true.shape[1], y_true.argmax(axis=1)
    else:
        y_true = _check_target(y_true, input_name="y_true")
        classes = labels
        if labels is None:
            classes = np.unique(y_true)
            if not _is_numeric(classes):
                raise ValueError(
                    "y_true must be numeric unless labels is given; got "
                    f"{classes.tolist()}."
                )
        n_classes = len(classes)
        y_true = _encode(
            y_true,
            classes=classes,
            input_name="y_true",
            classes_name="the passed labels",
        )

    # Check y_proba, a lone column being the positive class
    y_proba = check_array(
        y_proba, ensure_2d=False, dtype=[np.float64, np.float32], input_name="y_proba"
    )
    tolerance = np.sqrt(np.finfo(y_proba.dtype).eps)
    y_proba = y_proba.astype(np.float64, copy=False)
    if y_proba.max() > 1:
        raise ValueError(f"y_proba contains values greater than 1: {y_proba.max()}")
    if y_proba.min() < 0:
        raise ValueError(f"y_proba contains values lower than 0: {y_proba.min()}")
    if y_proba.ndim == 1:
        y_proba = y_proba[:, np.newaxis]
    if y_proba.shape[1] == 1:
        y_proba = np.hstack([1.0 - y_proba, y_proba])

    # Match y_true with the rows and the classes with the columns
    check_consistent_length(y_true, y_proba)
    if labels is not None and len(labels) != y_proba.shape[1]:
        raise ValueError(
            "The number of classes in labels is different from that in y_proba. "
            f"Classes found in labels: {labels}"
        )
    if n_classes != y_proba.shape[1]:
        raise ValueError(
            "y_true and y_proba contain different number of classes: "
            f"{n_classes} vs {y_proba.shape[1]}. Please provide the true labels "
            "explicitly through the labels argument."
        )

    # Warn when a row does not sum to one
    if not np.allclose(y_proba.sum(axis=1), 1.0, rtol=tolerance, atol=1e-8):
        warnings.warn(
            "The y_proba values do not sum to one. Make sure to pass probabilities.",
            UserWarning,
        )
    if sample_weight is None:
        return y_true, y_proba, None

    # Reject negative and all-zero weights
    sample_weight = _check_sample_weight(
        sample_weight, y_true, dtype=np.float64, ensure_non_negative=True
    )
    return y_true, y_proba, sample_weight
