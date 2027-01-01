"""Cross-entropy loss regularised with exponential soft labels."""

from skordinal.preprocessing import get_exponential_soft_labels

from ._soft_label_loss import SoftLabelLoss


class ExponentialLoss(SoftLabelLoss):
    """Cross-entropy against exponential soft labels.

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

    p : float, default=1.0
        Exponent of the distance between classes. Must be positive.

    tau : float, default=1.0
        Temperature of the softmax that gives the soft labels. Must be
        positive. A smaller value gives sharper soft labels.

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
    .. [1] V. M. Vargas, P. A. Gutiérrez, R. Rosati, L. Romeo, E. Frontoni,
       and C. Hervás-Martínez, "Exponential loss regularisation for
       encouraging ordinal constraint to shotgun stocks quality
       assessment," Applied Soft Computing, vol. 138, 110191, 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._exponential_loss import ExponentialLoss
    >>> loss_fn = ExponentialLoss(n_classes=3)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, p=1.0, tau=1.0, eta=1.0):
        super().__init__(get_exponential_soft_labels(n_classes, p=p, tau=tau), eta=eta)
        self.p = p
        self.tau = tau
