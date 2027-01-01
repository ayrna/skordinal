"""Cross-entropy loss regularised with SORD soft labels."""

from skordinal.preprocessing import get_sord_soft_labels

from ._soft_label_loss import SoftLabelLoss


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

    def __init__(self, n_classes, distance_scale, eta=1.0):
        super().__init__(
            get_sord_soft_labels(n_classes, distance_scale=distance_scale), eta=eta
        )
        self.distance_scale = distance_scale
