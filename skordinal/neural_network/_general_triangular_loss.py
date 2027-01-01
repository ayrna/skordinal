"""Cross-entropy loss regularised with general triangular soft labels."""

from skordinal.preprocessing import get_general_triangular_soft_labels

from ._soft_label_loss import SoftLabelLoss


class GeneralTriangularLoss(SoftLabelLoss):
    """Cross-entropy against general triangular soft labels.

    NumPy port of the loss of dlordinal with the soft labels of
    Vargas et al. [1]_. Each one-hot target is blended with the soft label of
    its class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. Must be at least 2.

    alphas : array-like of shape (2 * n_classes,)
        Errors that each class leaves on the classes below and above it, in
        ``[0, 1)``. See
        :func:`~skordinal.preprocessing.get_general_triangular_soft_labels`
        for their order and valid range.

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
    .. [1] V. M. Vargas, A. M. Durán-Rosal, D. Guijo-Rubio, P. A. Gutiérrez,
       and C. Hervás-Martínez, "Generalised triangular distributions for
       ordinal deep learning: Novel proposal and optimisation," Information
       Sciences, vol. 648, 119606, 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._general_triangular_loss import GeneralTriangularLoss
    >>> loss_fn = GeneralTriangularLoss(n_classes=3, alphas=[0, 0, 0.1, 0.05, 0.05, 0.1])
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, alphas, eta=1.0):
        super().__init__(
            get_general_triangular_soft_labels(n_classes, alphas=alphas), eta=eta
        )
        self.alphas = alphas
