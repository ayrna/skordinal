"""Mathematical utilities shared across ordinal classifiers."""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import isotonic_regression
from sklearn.utils import check_array
from sklearn.utils.extmath import softmax


def _params_to_thresholds(params):
    """Map unconstrained parameters to non-decreasing thresholds.
    The thresholds are ``b[k] = params[0] + sum_{j=1..k} params[j]^2``, so that an
    optimizer needs no order constraints. A zero ``params[j]`` has zero gradient, so
    tied thresholds stay tied.
    """
    squares = np.square(params)
    squares[0] = params[0]
    return np.cumsum(squares)


def _floor_gaps(thresholds):
    """Raise every gap between consecutive thresholds below 1e-4 to 1e-4.
    It also separates tied thresholds, whose parameter in ``_params_to_thresholds``
    would have no gradient and keep them tied.
    """
    gaps = np.maximum(np.diff(thresholds), 1e-4)
    return thresholds[0] + np.concatenate([[0.0], np.cumsum(gaps)])


def _thresholds_to_params(thresholds):
    """Invert ``_params_to_thresholds``, flooring the gaps of ``thresholds`` at zero."""
    params = np.empty_like(thresholds)
    params[0] = thresholds[0]
    params[1:] = np.sqrt(np.maximum(np.diff(thresholds), 0.0))
    return params


def _thresholds_grad(params, grad_thresholds):
    """Pull a threshold gradient back to the parameters of ``_params_to_thresholds``."""
    suffix_sums = np.cumsum(grad_thresholds[::-1])[::-1]
    grad_params = 2.0 * params * suffix_sums
    grad_params[0] = suffix_sums[0]
    return grad_params


def _check_cumproba(cumproba):
    """Validate a cumulative-probability matrix and cast it to float64."""
    cumproba = check_array(
        cumproba, ensure_2d=True, dtype=np.float64, input_name="cumproba"
    )

    if cumproba.max() > 1.0:
        raise ValueError(f"cumproba contains values greater than 1: {cumproba.max()}")
    if cumproba.min() < 0.0:
        raise ValueError(f"cumproba contains values lower than 0: {cumproba.min()}")

    return cumproba


_REPAIR_CHUNK_ELEMENTS = 2**18


@cache
def _scipy_fused_sums():
    """Return which pooled sums SciPy's isotonic regression fuses, None if unknown.

    The pair tells whether SciPy rounds once the weighted sum of a new block and the
    previous one, and the sum that absorbs a preceding block, as a compiler that
    contracts multiply and add into a fused multiply-add does. ``None`` means that
    no choice of the two reproduces SciPy.
    """
    # One row pools a value into a block of three, the other pools such a block back
    probes = np.array([[0.5, 0.7, 0.1, 0.4, 1.0], [0.1, 0.1, 0.0, 0.1, 0.0]])
    scalar = np.stack([isotonic_regression(row).x for row in probes])
    for fused in ((False, False), (True, True), (True, False), (False, True)):
        if np.array_equal(_batched_isotonic_regression(probes, fused), scalar):
            return fused
    return None


def _exact_fma(a, b, c):
    """Return ``a * b + c`` rounded once, for integers ``a`` below ``2**26``.

    Veltkamp's split of ``b`` makes ``a * b`` an exact sum of two doubles (Dekker
    1971), Knuth's two-sum does the same for the rounded product plus ``c``, and the
    rounding to odd of the low part makes the last sum round as the exact value
    (Boldo and Melquiond 2008).
    """
    # Write a times b exactly as its rounded product plus an error
    split = b * 134217729.0
    b_high = split - (split - b)
    product = a * b
    product_error = (a * b_high - product) + a * (b - b_high)

    # Write the rounded product plus c exactly as their rounded sum plus an error
    total = product + c
    shift = total - product
    sum_error = (product - (total - shift)) + (c - shift)

    # Add both errors and round that low part to odd
    low = product_error + sum_error
    shift = low - product_error
    residual = (product_error - (low - shift)) + (sum_error - shift)
    bits = low.view(np.int64)
    even = (residual != 0.0) & (low != 0.0) & (bits & 1 == 0)
    bits[even] += np.where((residual[even] > 0.0) == (low[even] > 0.0), 1, -1)
    return total + low


def _isotonic_repair(cumproba, diffs):
    """Return ``cumproba`` with each decreasing row replaced by its isotonic regression.

    ``diffs`` is ``np.diff(cumproba, axis=1)``. The ``n_rows`` decreasing rows of
    ``n_cols`` columns go together through ``_batched_isotonic_regression``, fusing
    the pooled sums that the installed SciPy fuses, when that takes less time than
    SciPy's ``isotonic_regression`` one row at a time. Timed, it takes about
    ``n_cols * (20 / n_rows + 0.02)`` times as long. They also go one at a time if
    SciPy rounds in a way neither choice reproduces. No value leaves ``[0, 1]``,
    since a mean of values in ``[0, 1]`` rounds into it.
    """
    repaired = cumproba.copy()

    # Pool only the rows that decrease somewhere, the others need no repair
    rows = np.flatnonzero((diffs < 0.0).any(axis=1))
    if not rows.size:
        return repaired

    # Call SciPy row by row where pooling is slower or cannot round as SciPy
    n_cols = cumproba.shape[1]
    fused = None
    if n_cols * (20 / rows.size + 0.02) < 1:
        fused = _scipy_fused_sums()
    if fused is None:
        for row in rows:
            repaired[row] = isotonic_regression(cumproba[row]).x
        return repaired

    # Pool the rows in chunks that keep the work arrays small
    chunk_size = max(1, _REPAIR_CHUNK_ELEMENTS // n_cols)
    for start in range(0, rows.size, chunk_size):
        chunk = rows[start : start + chunk_size]
        repaired[chunk] = _batched_isotonic_regression(cumproba[chunk], fused)
    return repaired


def _batched_isotonic_regression(values, fused=(False, False)):
    """Apply SciPy's pool adjacent violators algorithm to every row at once.

    The rows advance together through the steps of SciPy's ``isotonic_regression``
    (Busing 2022) in its order of operations, so that each block mean rounds as
    there. Only the rows that pool in a step take part in its inner loops. ``fused``
    tells which pooled sums are rounded once, as ``_scipy_fused_sums`` returns.
    """
    # Start each row with its first value as the only block
    n_rows, width = values.shape
    means = np.empty_like(values)
    weights = np.empty(values.shape, dtype=np.intp)
    starts = np.empty(values.shape, dtype=np.intp)
    means[:, 0] = values[:, 0]
    weights[:, 0] = 1
    starts[:, 0] = 0
    last_block = np.zeros(n_rows, dtype=np.intp)
    next_position = np.ones(n_rows, dtype=np.intp)

    # Advance every unfinished row by one value
    rows = np.flatnonzero(next_position < width)
    while rows.size:
        position = next_position[rows]
        block = last_block[rows] + 1
        mean = values[rows, position]
        weight = np.ones(rows.size, dtype=np.intp)
        start = position.copy()

        # Pool the value with the previous block where it does not increase
        violations = np.flatnonzero(means[rows, block - 1] >= mean)
        if violations.size:
            pooled_rows = rows[violations]
            previous = block[violations] - 1
            previous_weight = weights[pooled_rows, previous]
            previous_mean = means[pooled_rows, previous]
            if fused[0]:
                total = _exact_fma(previous_weight, previous_mean, mean[violations])
            else:
                total = previous_mean * previous_weight + mean[violations]
            block[violations] = previous
            start[violations] = starts[pooled_rows, previous]
            weight[violations] += previous_weight
            mean[violations] = total / weight[violations]

            # Absorb the following values while they do not exceed the block mean
            forward = np.arange(violations.size)
            while True:
                forward = forward[position[violations[forward]] < width - 1]
                if not forward.size:
                    break
                destinations = violations[forward]
                following = values[pooled_rows[forward], position[destinations] + 1]
                merge = mean[destinations] >= following
                forward = forward[merge]
                if not forward.size:
                    break
                destinations = destinations[merge]
                position[destinations] += 1
                weight[destinations] += 1
                total[forward] += following[merge]
                mean[destinations] = total[forward] / weight[destinations]

            # Absorb the preceding blocks while they are not below the block mean
            backward = np.arange(violations.size)
            while True:
                backward = backward[block[violations[backward]] > 0]
                if not backward.size:
                    break
                destinations = violations[backward]
                previous = block[destinations] - 1
                previous_mean = means[pooled_rows[backward], previous]
                merge = previous_mean >= mean[destinations]
                backward = backward[merge]
                if not backward.size:
                    break
                destinations = destinations[merge]
                previous = previous[merge]
                previous_mean = previous_mean[merge]
                previous_weight = weights[pooled_rows[backward], previous]
                if fused[1]:
                    total[backward] = _exact_fma(
                        previous_weight, previous_mean, total[backward]
                    )
                else:
                    total[backward] += previous_mean * previous_weight
                weight[destinations] += previous_weight
                mean[destinations] = total[backward] / weight[destinations]
                block[destinations] = previous
                start[destinations] = starts[pooled_rows[backward], previous]

        # Store the block and move every row on
        means[rows, block] = mean
        weights[rows, block] = weight
        starts[rows, block] = start
        last_block[rows] = block
        next_position[rows] = position + 1
        rows = rows[next_position[rows] < width]

    # Spread each block mean over the columns from its start to the next one
    index = np.zeros(values.shape, dtype=np.intp)
    rows, blocks = np.nonzero(np.arange(width) <= last_block[:, None])
    index[rows, starts[rows, blocks]] = blocks
    np.maximum.accumulate(index, axis=1, out=index)
    return means[np.arange(n_rows)[:, None], index]


def repair_cumproba(cumproba: ArrayLike) -> NDArray[np.float64]:
    """Project each row onto the non-decreasing sequences by isotonic regression.

    Each row becomes the closest non-decreasing row in the least-squares sense,
    which stays in ``[0, 1]``. A non-decreasing row is returned unchanged.

    Parameters
    ----------
    cumproba : array-like of shape (n_samples, n_classes - 1)
        Cumulative probabilities in ``[0, 1]``.

    Returns
    -------
    repaired : ndarray of shape (n_samples, n_classes - 1)
        Non-decreasing cumulative probabilities.

    Raises
    ------
    ValueError
        If ``cumproba`` is not 2-D, is empty, holds a non-finite value or has an
        entry outside ``[0, 1]``.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.utils.extmath import repair_cumproba
    >>> repair_cumproba(np.array([[0.4, 0.2, 0.7]]))
    array([[0.3, 0.3, 0.7]])
    """
    cumproba = _check_cumproba(cumproba)
    return _isotonic_repair(cumproba, np.diff(cumproba, axis=1))


def proba_to_cumproba(proba: ArrayLike) -> NDArray[np.float64]:
    """Convert class-wise ``P(Y = k)`` to cumulative ``P(Y <= k)``.

    The cumulative probabilities are the partial row sums without the last
    one, clipped to ``[0, 1]``, which rounding can exceed.

    Parameters
    ----------
    proba : array-like of shape (n_samples, n_classes)
        Class probabilities, each row non-negative and summing to one.

    Returns
    -------
    cumproba : ndarray of shape (n_samples, n_classes - 1)
        Cumulative probabilities.

    Raises
    ------
    ValueError
        If ``proba`` is not 2-D, is empty or holds a non-finite value.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.utils.extmath import cumproba_to_proba, proba_to_cumproba
    >>> proba = np.array([[0.2, 0.3, 0.4, 0.1]])
    >>> proba_to_cumproba(proba)
    array([[0.2, 0.5, 0.9]])
    >>> np.allclose(cumproba_to_proba(proba_to_cumproba(proba)), proba)
    True
    """
    proba = check_array(proba, dtype=np.float64, input_name="proba")

    # Add the columns one by one, faster than a cumsum along the short rows
    cumproba = proba[:, :-1].copy()
    for k in range(1, cumproba.shape[1]):
        cumproba[:, k] += cumproba[:, k - 1]

    np.clip(cumproba, 0.0, 1.0, out=cumproba)
    return cumproba


def cumproba_to_proba(
    cumproba: ArrayLike, *, repair: bool = True
) -> NDArray[np.float64]:
    """Convert cumulative ``P(Y <= k)`` to class-wise ``P(Y = k)``.

    Takes a matrix of cumulative probabilities ``P(Y <= k | x)`` for
    ``k = 1, ..., n_classes - 1`` and returns a matrix of class-wise
    probabilities ``P(Y = k | x)`` for ``k = 1, ..., n_classes``.

    When ``repair=True``, monotonicity violations in each row are
    silently fixed via isotonic regression before differencing. When
    ``repair=False``, any non-monotonic row triggers a ``ValueError``.

    Special row behaviours:

    - An all-zero row becomes ``[0, 0, ..., 1]``; the final class absorbs
      all probability mass.
    - An all-one row becomes ``[1, 0, ..., 0]``; the first class absorbs
      all probability mass.

    Parameters
    ----------
    cumproba : array-like of shape (n_samples, n_classes - 1)
        Cumulative probabilities. Each row should be a non-decreasing
        sequence of values in ``[0, 1]``.

    repair : bool, default=True
        If ``True``, apply isotonic regression row-wise to enforce
        monotonicity before differencing, then clip and renormalise.
        If ``False``, raise ``ValueError`` when any row is non-monotonic.

    Returns
    -------
    class_proba : ndarray of shape (n_samples, n_classes), dtype np.float64
        Class-wise probabilities. Each row is non-negative and sums to
        ``1.0`` up to floating-point rounding, in both the
        ``repair=True`` and ``repair=False`` branches.

    Raises
    ------
    ValueError
        If ``cumproba`` is not 2-D, has zero columns, contains NaN / inf
        values, contains values outside ``[0, 1]``, or — when
        ``repair=False`` — has any row whose entries are not
        non-decreasing. Upstream ``ValueError`` from ``check_array``
        (e.g. NaN inputs) is propagated unchanged.

    TypeError
        If ``cumproba`` is a sparse matrix.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.utils.extmath import cumproba_to_proba
    >>> cumproba = np.array([[0.2, 0.5, 0.9]])
    >>> cumproba_to_proba(cumproba)
    array([[0.2, 0.3, 0.4, 0.1]])
    """
    cumproba = _check_cumproba(cumproba)

    n_samples, n_thresholds = cumproba.shape
    class_proba = np.empty((n_samples, n_thresholds + 1), dtype=np.float64)

    if not repair:
        diffs = np.diff(cumproba, axis=1)
        if (diffs < 0.0).any():
            raise ValueError(
                "cumproba rows must be non-decreasing; got a minimum difference "
                f"of {diffs.min()}."
            )
        class_proba[:, 0] = cumproba[:, 0]
        class_proba[:, 1:-1] = diffs
        class_proba[:, -1] = 1.0 - cumproba[:, -1]
        return class_proba

    # Reuse the scan diffs when no row needs repairing, which is the
    # common case for threshold models
    repaired = cumproba
    diffs = np.diff(cumproba, axis=1)
    if (diffs < 0.0).any():
        repaired = _isotonic_repair(cumproba, diffs)
        diffs = np.diff(repaired, axis=1)

    class_proba[:, 0] = repaired[:, 0]
    class_proba[:, 1:-1] = diffs
    class_proba[:, -1] = 1.0 - repaired[:, -1]

    np.clip(class_proba, 0.0, None, out=class_proba)
    row_sums = class_proba.sum(axis=1, keepdims=True)
    # Guard against division by zero on an all-zero row, though y_min=0
    # already rules this out
    row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
    class_proba /= row_sums
    return class_proba


def normalize_proba_rows(scores, *, floor=np.finfo(np.float64).tiny):
    """Clip a score matrix to a positive floor and row-normalise to sum to 1.

    Each entry is clipped to ``>= floor`` and each row is divided by its
    sum; a second clip-and-renormalise keeps every output entry strictly
    positive even when the first division underflows a tiny entry to
    zero. Callers must pass finite ``scores`` — non-finite input or an
    overflowing row sum raises.

    This is the shared primitive used by ensemble meta-estimators that fuse
    sub-classifier scores via a product or sum combiner, where underflow to
    zero would otherwise produce degenerate rows.

    Parameters
    ----------
    scores : ndarray of shape (n_samples, n_classes), dtype float
        Raw (non-negative) score matrix. Negative values are clipped up to
        ``floor``.

    floor : float, default=numpy.finfo(numpy.float64).tiny
        Minimum value every entry is clipped to before normalisation. Must
        be strictly positive and finite.

    Returns
    -------
    proba : ndarray of shape (n_samples, n_classes), dtype float64
        Row-normalised probability matrix. Every entry is strictly
        positive, though an entry may fall below ``floor`` after
        normalisation. Each row sums to 1.0 up to floating-point
        rounding.

    Raises
    ------
    ValueError
        If ``floor`` is not strictly positive and finite (this also
        rejects ``NaN``), or if ``scores`` contains NaN or positive
        infinity, or if any row sum overflows to infinity.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.utils.extmath import normalize_proba_rows
    >>> S = np.array([[0.0, 0.5, 0.5], [1.0, 0.0, 0.0]])
    >>> P = normalize_proba_rows(S)
    >>> np.allclose(P.sum(axis=1), 1.0)
    True
    >>> bool((P > 0).all())
    True
    """
    if not 0.0 < floor < np.inf:
        raise ValueError(f"floor must be strictly positive and finite, got {floor!r}.")

    scores = np.array(scores, dtype=np.float64)
    np.clip(scores, floor, None, out=scores)
    row_sums = scores.sum(axis=1, keepdims=True)
    if not np.isfinite(row_sums).all():
        raise ValueError("scores must be finite and row sums must not overflow.")
    scores /= row_sums

    # Clip to the smallest positive float64 and re-normalise; the first
    # division can underflow an entry to exactly zero
    tiny = np.finfo(np.float64).tiny
    np.clip(scores, tiny, None, out=scores)
    scores /= scores.sum(axis=1, keepdims=True)
    return scores


def _losses_to_proba(losses):
    """Return the softmax of the reciprocals of each row of ``losses``.
    Its argmax is the argmin of the losses up to ties that rounding creates. The
    probabilities depend on the scale of the losses and are not calibrated. Raises
    ``ValueError`` on a negative or NaN loss.
    """
    losses = np.asarray(losses, dtype=np.float64)
    if not (losses >= 0.0).all():
        raise ValueError("losses must be non-negative and not NaN.")

    scores = losses + np.finfo(np.float64).tiny
    np.divide(1.0, scores, out=scores)
    return softmax(scores, copy=False)
