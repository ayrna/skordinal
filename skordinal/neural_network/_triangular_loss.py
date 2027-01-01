"""Cross-entropy loss regularised with triangular soft labels."""

from ._soft_label_loss import SoftLabelLoss
from ._triangular_distribution import get_triangular_soft_labels


class TriangularLoss(SoftLabelLoss):
    """Cross-entropy against triangular soft labels.

    NumPy port of the triangular regularised loss of Vargas et al. [1]_.
    Each one-hot target is blended with the triangular soft label of its
    class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. Must be at least 2.

    alpha2 : float, default=0.05
        Probability given to each neighbour of a middle class by the
        triangular soft labels. See :func:`get_triangular_soft_labels` for
        its valid range.

    eta : float, default=1.0
        Weight of the soft labels in the targets, in ``[0, 1]``. ``1.0``
        uses the soft labels alone and ``0.0`` recovers the standard
        cross-entropy on one-hot targets.

    Attributes
    ----------
    cls_probs : ndarray of shape (n_classes, n_classes)
        Triangular soft label of each class, one per row.

    References
    ----------
    .. [1] V. M. Vargas, P. A. Gutiérrez, J. Barbero-Gómez, and
       C. Hervás-Martínez, "Soft labelling based on triangular distributions
       for ordinal classification," Information Fusion, vol. 93,
       pp. 258-267, 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._triangular_loss import TriangularLoss
    >>> loss_fn = TriangularLoss(n_classes=3, alpha2=0.05, eta=1.0)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, alpha2=0.05, eta=1.0):
        super().__init__(get_triangular_soft_labels(n_classes, alpha2), eta=eta)
        self.alpha2 = float(alpha2)
