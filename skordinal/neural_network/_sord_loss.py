"""Cross-entropy loss regularised with SORD soft labels."""

import numpy as np
from scipy.special import softmax

from skordinal.preprocessing import get_sord_soft_labels

from ._soft_label_loss import SoftLabelLoss

_PROXIMITIES = ("max", "norm_max", "log", "norm_log", "division", "norm_division")


def _proximity_matrix(class_counts):
    """Return how close each pair of classes is, given the class frequencies.

    Entry ``(j, k)`` is ``-log`` of the fraction of samples between class
    ``j`` and class ``k``, which counts half of class ``j`` and the whole of
    class ``k``. Classes with few samples between them are closer.
    """
    total = np.cumsum(class_counts)
    below = total - class_counts
    classes = np.arange(len(class_counts))
    j, k = np.meshgrid(classes, classes, indexing="ij")
    between = np.where(k >= j, total[k] - total[j], below[j] - below[k])
    return -np.log((class_counts[j] / 2 + between) / total[-1])


def _proximity_soft_labels(n_classes, distance_scale, proximity, class_counts):
    """Return the SORD soft labels of a distance based on class frequencies."""
    counts = np.asarray(class_counts, dtype=float)
    if counts.shape != (n_classes,) or not np.all((counts > 0) & (counts < np.inf)):
        raise ValueError(
            f"class_counts must have {n_classes} finite positive numbers, got "
            f"{class_counts!r}."
        )

    matrix = _proximity_matrix(counts)
    if proximity.startswith("norm_"):
        matrix = matrix / matrix.sum(axis=0)
    if proximity.endswith("max"):
        distance = matrix.max() - matrix
    elif proximity.endswith("log"):
        distance = -np.log(matrix)
    else:
        distance = 1.0 / matrix
    return softmax(-distance_scale * distance, axis=1)


class SORDLoss(SoftLabelLoss):
    """Cross-entropy against SORD soft labels.

    NumPy port of the loss of dlordinal with the soft labels of
    Díaz and Marathe [1]_. Each one-hot target is blended with the soft label of
    its class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. Must be at least 2.

    distance_scale : float
        Factor of the distance between classes, the ``alpha`` of dlordinal.
        Must be positive. A larger value gives sharper soft labels.

    proximity : {"max", "norm_max", "log", "norm_log", "division", \
            "norm_division"} or None, default=None
        Distance between classes. ``None`` uses ``|j - k|``. The others
        derive it from the proximity ``M`` of each pair of classes, which
        grows as fewer training samples lie between them: ``max(M) - M``,
        ``-log(M)`` or ``1 / M``. The ``norm_`` variants first divide each
        column of ``M`` by its sum. They are the ``ftype`` of dlordinal with
        ``prox=True``.

    class_counts : array-like of shape (n_classes,) or None, default=None
        Number of training samples of each class. Required when
        ``proximity`` is not ``None`` and ignored otherwise.

    eta : float, default=1.0
        Weight of the soft labels in the targets, in ``[0, 1]``. ``1.0``
        uses the soft labels alone and ``0.0`` recovers the standard
        cross-entropy on one-hot targets.

    Attributes
    ----------
    cls_probs : ndarray of shape (n_classes, n_classes)
        Soft label of each class, one per row.

    References
    ----------
    .. [1] R. Díaz and A. Marathe, "Soft labels for ordinal regression," in
       Proceedings of the IEEE/CVF Conference on Computer Vision and
       Pattern Recognition, pp. 4733-4742, 2019.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._sord_loss import SORDLoss
    >>> loss_fn = SORDLoss(n_classes=3, distance_scale=2.0)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(
        self, n_classes, distance_scale, proximity=None, class_counts=None, eta=1.0
    ):
        cls_probs = get_sord_soft_labels(n_classes, distance_scale=distance_scale)
        if proximity is not None:
            if proximity not in _PROXIMITIES:
                raise ValueError(
                    f"proximity must be None or one of {_PROXIMITIES}, got "
                    f"{proximity!r}."
                )
            if class_counts is None:
                raise ValueError(
                    f"class_counts is required with proximity={proximity!r}."
                )
            cls_probs = _proximity_soft_labels(
                n_classes, distance_scale, proximity, class_counts
            )

        super().__init__(cls_probs, eta=eta)
        self.distance_scale = distance_scale
        self.proximity = proximity
        self.class_counts = class_counts
