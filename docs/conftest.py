"""Run the code of the documentation pages as doctests, each in a temporary folder."""

import pytest
from _pytest.doctest import DoctestItem

collect_ignore_glob = ["_build/*", "api/*", "auto_examples/*", "sphinxext/*", "conf.py"]


@pytest.fixture(autouse=True)
def _doctest_in_tmp_path(request, monkeypatch):
    """Run each page in a temporary working directory, which takes its files."""
    if isinstance(request.node, DoctestItem):
        monkeypatch.chdir(request.getfixturevalue("tmp_path"))
