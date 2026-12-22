"""Loss function classes suitable for fitting ordinal classification tasks."""

from skordinal._loss.link import (
    BaseLink,
    CauchitLink,
    CloglogLink,
    LogitLink,
    LoglogLink,
    ProbitLink,
    get_link,
)
from skordinal._loss.loss import (
    AllThresholdLoss,
    BaseLoss,
    HalfAdjacentLoss,
    HalfCumulativeLoss,
    HalfSequentialLoss,
    ImmediateThresholdLoss,
    get_ordinal_loss,
)
from skordinal._loss.margin import (
    BaseMargin,
    ExponentialMargin,
    LogisticMargin,
    SmoothHingeMargin,
    SquaredHingeMargin,
    get_margin,
)

__all__ = [
    "AllThresholdLoss",
    "BaseLink",
    "BaseLoss",
    "BaseMargin",
    "CauchitLink",
    "CloglogLink",
    "ExponentialMargin",
    "HalfAdjacentLoss",
    "HalfCumulativeLoss",
    "HalfSequentialLoss",
    "ImmediateThresholdLoss",
    "LogisticMargin",
    "LogitLink",
    "LoglogLink",
    "ProbitLink",
    "SmoothHingeMargin",
    "SquaredHingeMargin",
    "get_link",
    "get_margin",
    "get_ordinal_loss",
]
