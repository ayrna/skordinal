"""Share the test datasets, and run each doctest on its own imports."""

from importlib.util import find_spec

import numpy as np
import pytest
from _pytest.doctest import DoctestItem

from skordinal.datasets import make_ordinal_classification

collect_ignore_glob = ["svm/src/*"]

_ENGINES = {"OrdinalXGBClassifier": "xgboost"}


def pytest_collection_modifyitems(config, items):
    """Run each doctest on its own imports, and skip it without its engine."""
    for item in items:
        if not isinstance(item, DoctestItem):
            continue

        # Leave out the namespace of the module, as a user runs the example
        item.dtest.globs = {}

        # Skip the examples of a wrapper whose engine is not installed
        for name, engine in _ENGINES.items():
            if name in item.name.split(".") and find_spec(engine) is None:
                item.add_marker(pytest.mark.skip(reason=f"{engine} is not installed"))


@pytest.fixture
def X():
    """Return the features of a 9-sample toy problem of three separable classes."""
    return np.array(
        [
            [0.0, 0.0],
            [0.1, 0.1],
            [-0.1, 0.2],
            [2.0, 2.0],
            [2.1, 1.9],
            [1.9, 2.1],
            [4.0, 4.0],
            [4.1, 3.9],
            [3.9, 4.1],
        ]
    )


@pytest.fixture
def y():
    """Return the labels of the toy problem, three samples of each class."""
    return np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])


@pytest.fixture
def ordinal_data():
    """Return a 90-sample ordinal problem with four features and three classes."""
    return make_ordinal_classification(
        n_samples=90,
        n_features=4,
        n_classes=3,
        n_informative=4,
        noise=0.1,
        random_state=0,
    )
