"""Share the test datasets, and run each doctest on its own imports."""

from importlib.util import find_spec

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
