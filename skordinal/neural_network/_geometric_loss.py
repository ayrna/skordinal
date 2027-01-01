"""Cross-entropy loss regularised with geometric soft labels."""

from skordinal.preprocessing import get_geometric_soft_labels

from ._soft_label_loss import SoftLabelLoss


class GeometricLoss(SoftLabelLoss):
    """Cross-entropy against geometric soft labels.

    NumPy port of the loss of dlordinal with the soft labels of
    Haas and Hüllermeier [1]_. Each one-hot target is blended with the soft label of
    its class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. Must be at least 2.

    alphas : float or array-like of shape (n_classes,) or (n_classes, 3), default=0.1
        Smoothing factors, in ``[0, 1)``: one for every class, one per
        class, or one triple ``(alpha, F_l, F_r)`` per class with the
        fractions of the factor that go below and above it. See
        :func:`~skordinal.preprocessing.get_geometric_soft_labels`.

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
    .. [1] S. Haas and E. Hüllermeier, "Rectifying bias in ordinal
       observational data using unimodal label smoothing," in Machine
       Learning and Knowledge Discovery in Databases, ECML PKDD 2023,
       LNCS 14174, pp. 3-18, 2023.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._geometric_loss import GeometricLoss
    >>> loss_fn = GeometricLoss(n_classes=3)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, alphas=0.1, eta=1.0):
        super().__init__(get_geometric_soft_labels(n_classes, alphas=alphas), eta=eta)
        self.alphas = alphas
