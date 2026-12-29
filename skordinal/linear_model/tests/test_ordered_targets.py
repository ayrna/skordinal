"""Ordered categorical targets in ordinal linear models."""

import numpy as np
import pandas as pd
import pytest

from skordinal.linear_model import POM, LogisticAT, LogisticIT


@pytest.mark.parametrize("estimator", [LogisticAT, LogisticIT, POM])
@pytest.mark.parametrize("levels", [[1, 3, 2], ["low", "medium", "high"]])
def test_ordered_target_matches_training_on_codes(estimator, levels):
    """A categorical target should use its declared order, including for weights."""
    X = np.arange(30).reshape(-1, 1) / 10
    y = pd.Categorical(np.repeat(levels, 10), categories=levels, ordered=True)
    clf = estimator(class_weight={levels[1]: 2.0}).fit(X, y)
    reference = estimator(class_weight={1: 2.0}).fit(X, y.codes)

    np.testing.assert_array_equal(clf.classes_, levels)
    np.testing.assert_array_equal(
        clf.predict(X), np.asarray(levels)[reference.predict(X)]
    )
