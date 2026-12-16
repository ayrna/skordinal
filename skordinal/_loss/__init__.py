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
from skordinal._loss.loss import AllThresholdLoss, BaseLoss, ImmediateThresholdLoss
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
    "ImmediateThresholdLoss",
    "LogisticMargin",
    "LogitLink",
    "LoglogLink",
    "ProbitLink",
    "SmoothHingeMargin",
    "SquaredHingeMargin",
    "get_link",
    "get_margin",
]
