"""Cross-entropy loss regularised with binomial soft labels."""

from skordinal.preprocessing import get_binomial_soft_labels

from ._soft_label_loss import SoftLabelLoss


class BinomialLoss(SoftLabelLoss):
    """Cross-entropy against binomial soft labels.

    NumPy port of the loss of dlordinal with the soft labels of
    Liu et al. [1]_. Each one-hot target is blended with the soft label of
    its class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. Must be at least 2.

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
    .. [1] X. Liu, F. Fan, L. Kong, Z. Diao, W. Xie, J. Lu, and J. You,
       "Unimodal regularized neuron stick-breaking for ordinal
       classification," Neurocomputing, vol. 388, pp. 34-44, 2020.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._binomial_loss import BinomialLoss
    >>> loss_fn = BinomialLoss(n_classes=3)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, eta=1.0):
        super().__init__(get_binomial_soft_labels(n_classes), eta=eta)
