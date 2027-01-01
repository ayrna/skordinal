"""Cross-entropy loss regularised with beta soft labels."""

from ._beta_distribution import get_beta_soft_labels
from ._soft_label_loss import SoftLabelLoss


class BetaLoss(SoftLabelLoss):
    """Cross-entropy against beta soft labels.

    NumPy port of the beta regularised loss of Vargas et al. [1]_. Each
    one-hot target is blended with the beta soft label of its class,

        T = (1 - eta) * Y + eta * Y @ cls_probs

    and the loss is the weighted mean cross-entropy between ``T`` and the
    softmax of the logits. Only cross-entropy is supported as the base
    loss.

    Parameters
    ----------
    n_classes : int
        Number of classes. The named parameter sets cover
        ``3 <= n_classes <= 14``.

    params_set : {"standard", "gen"} or dict, default="standard"
        Parameters of the beta distribution of each class. See
        :func:`get_beta_soft_labels`.

    eta : float, default=1.0
        Weight of the soft labels in the targets, in ``[0, 1]``. ``1.0``
        uses the soft labels alone and ``0.0`` recovers the standard
        cross-entropy on one-hot targets.

    Attributes
    ----------
    cls_probs : ndarray of shape (n_classes, n_classes)
        Beta soft label of each class, one per row.

    References
    ----------
    .. [1] V. M. Vargas, P. A. Gutiérrez, and C. Hervás-Martínez,
       "Unimodal regularisation based on beta distribution for deep
       ordinal regression," Pattern Recognition, vol. 122, 108310, 2022.

    Examples
    --------
    >>> import numpy as np
    >>> from skordinal.neural_network._beta_loss import BetaLoss
    >>> loss_fn = BetaLoss(n_classes=3, eta=1.0)
    >>> Y = np.eye(3)[[0, 2]]
    >>> logits = np.array([[2.0, 0.0, -2.0], [-1.0, 0.0, 3.0]])
    >>> loss, grad = loss_fn.loss_and_grad(logits, Y)
    >>> grad.shape
    (2, 3)
    """

    def __init__(self, n_classes, params_set="standard", eta=1.0):
        super().__init__(get_beta_soft_labels(n_classes, params_set), eta=eta)
        self.params_set = params_set
