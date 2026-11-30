"""Run each doctest on its own imports, and skip it without its engine."""

from importlib.util import find_spec

import pytest
from _pytest.doctest import DoctestItem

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
