"""Check that reduction estimators pass DataFrames to their inner estimators."""

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from skordinal.reduction import (
    OPBE,
    CostSensitiveClassifier,
    OrdinalDecompositionClassifier,
    RegressionClassifier,
)


@pytest.mark.parametrize(
    "classifier", [OrdinalDecompositionClassifier, RegressionClassifier, OPBE]
)
def test_named_columns_in_pipeline(classifier):
    X = pd.DataFrame(
        {"size": [1, 2, 3, 4, 5, 6], "kind": ["a", "b", "a", "b", "b", "a"]},
        index=range(10, 16),
    )
    y = [0, 0, 1, 1, 2, 2]
    encoder = make_column_transformer(
        (OneHotEncoder(), ["kind"]), remainder="passthrough"
    )
    if classifier is OrdinalDecompositionClassifier:
        clf = classifier(make_pipeline(encoder, LogisticRegression()))
    else:
        clf = RegressionClassifier(make_pipeline(encoder, LinearRegression()))
        if classifier is OPBE:
            clf = OPBE(clf)

    clf.fit(X, y)
    assert clf.predict(X).shape == (len(X),)
    if classifier is RegressionClassifier:
        assert clf.predict_projection(X).shape == (len(X),)
    else:
        assert clf.predict_proba(X).shape == (len(X), 3)

    with pytest.raises(ValueError, match="feature names"):
        clf.predict(X[["kind", "size"]])


@pytest.mark.filterwarnings("error:X does not have valid feature names")
def test_cost_sensitive_preserves_feature_names():
    X = pd.DataFrame({"size": [1, 2, 3, 4, 5, 6]})
    clf = CostSensitiveClassifier(LogisticRegression()).fit(X, [0, 0, 1, 1, 2, 2])

    for estimator in clf.estimators_:
        np.testing.assert_array_equal(estimator.feature_names_in_, X.columns)
    assert clf.predict(X).shape == (len(X),)
    assert clf.predict_proba(X).shape == (len(X), 3)
