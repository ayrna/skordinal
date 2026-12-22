"""Tests for the checks of path names and the atomic writes of files and folders."""

import os
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import joblib
import pytest

from skordinal.utils._io import (
    _TEMP_PREFIX,
    _atomic_path,
    _check_path_component,
    _replace_dir,
)


@pytest.fixture
def before_replace(monkeypatch):
    """Return a map of sources to actions, each run once before os.replace moves it."""
    actions = {}
    replace = os.replace

    def fake_replace(src, dst):
        """Run the action of the source, if any, then rename it."""
        action = actions.pop(Path(src), None)
        if action is not None:
            action()
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fake_replace)
    return actions


def write_files(root, files):
    """Write each text of files at its path under root, creating its folders."""
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def read_files(root):
    """Map the path under root of every file there to its text."""
    return {
        path.relative_to(root).as_posix(): path.read_text()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize(
    "name, exc_type, match",
    [
        pytest.param("", ValueError, "empty or a dot segment", id="empty"),
        pytest.param(".", ValueError, "empty or a dot segment", id="dot"),
        pytest.param("..", ValueError, "empty or a dot segment", id="dot-dot"),
        pytest.param("a/b", ValueError, "path separator", id="slash"),
        pytest.param("x\\y", ValueError, "path separator", id="backslash"),
        pytest.param("..\\esc", ValueError, "path separator", id="backslash-up"),
        pytest.param("D:", ValueError, "colon", id="drive"),
        pytest.param("a\x00b", ValueError, "control character", id="nul"),
        pytest.param("a\tb", ValueError, "control character", id="tab"),
        pytest.param('a"b', ValueError, "control character or any of", id="quote"),
        pytest.param("a*b", ValueError, "control character or any of", id="star"),
        pytest.param("a<b", ValueError, "control character or any of", id="less"),
        pytest.param("a>b", ValueError, "control character or any of", id="greater"),
        pytest.param("a?b", ValueError, "control character or any of", id="question"),
        pytest.param("a|b", ValueError, "control character or any of", id="pipe"),
        pytest.param("POM.", ValueError, "end with a dot", id="final-dot"),
        pytest.param("POM ", ValueError, "end with a dot or a space", id="final-space"),
        pytest.param("...", ValueError, "end with a dot", id="dots"),
        pytest.param("CON", ValueError, "device name", id="device"),
        pytest.param("nul.txt", ValueError, "device name", id="device-extension"),
        pytest.param("Com1 .csv", ValueError, "device name", id="device-space"),
        pytest.param("LPT¹", ValueError, "device name", id="device-superscript"),
        pytest.param("conin$", ValueError, "device name", id="device-console"),
        pytest.param(3, TypeError, "must be a str", id="int"),
        pytest.param(None, TypeError, "must be a str", id="none"),
        pytest.param(("x",), TypeError, "must be a str", id="tuple"),
    ],
)
def test_check_path_component_rejects(name, exc_type, match):
    """A name that cannot name one folder on every system raises."""
    with pytest.raises(exc_type, match=match):
        _check_path_component(name, "model_name")


@pytest.mark.parametrize(
    "write, read, content",
    [
        pytest.param(
            partial(Path.write_text, data="a,b\n1,2\n"),
            Path.read_text,
            "a,b\n1,2\n",
            id="text",
        ),
        pytest.param(
            partial(joblib.dump, {"k": [1, 2, 3]}),
            joblib.load,
            {"k": [1, 2, 3]},
            id="joblib",
        ),
    ],
)
def test_atomic_path_round_trips(tmp_path, write, read, content):
    """A file written to the yielded path lands whole on the target in a new folder."""
    target = tmp_path / "nested" / "f"

    with _atomic_path(target) as tmp:
        write(tmp)

    assert read(target) == content
    assert list(target.parent.iterdir()) == [target]


def test_atomic_path_hidden_temp(tmp_path):
    """The block writes a hidden path in the folder of the target, not the target."""
    target = tmp_path / "f.csv"
    with _atomic_path(target) as tmp:
        tmp.write_text("x")
        assert tmp.parent == tmp_path
        assert tmp.name.startswith(_TEMP_PREFIX)
        assert not target.exists()


def test_atomic_path_keeps_mkdir_error(tmp_path):
    """A file where the folder goes raises the FileExistsError of mkdir as it is."""
    (tmp_path / "nested").write_text("a file where the folder goes")

    with pytest.raises(FileExistsError, match="nested"):
        _atomic_path(tmp_path / "nested" / "f.csv").__enter__()


@pytest.mark.parametrize(
    "existing",
    [
        pytest.param({}, id="no_target"),
        pytest.param({"target": "old"}, id="target"),
    ],
)
@pytest.mark.parametrize(
    "raised, exc_type, match",
    [
        pytest.param(RuntimeError("stop"), RuntimeError, "stop", id="block_error"),
        pytest.param(
            KeyboardInterrupt("stop"), KeyboardInterrupt, "stop", id="interrupt"
        ),
        pytest.param(None, OSError, "no rename", id="replace_error"),
    ],
)
def test_atomic_path_failure_restores(
    tmp_path, before_replace, raised, exc_type, match, existing
):
    """A failing block, an interrupt included, or replace leaves the folder as is."""
    write_files(tmp_path, existing)

    # Write the temporary file, then fail in the block or else in the replace
    with pytest.raises(exc_type, match=match):
        with _atomic_path(tmp_path / "target") as tmp:
            tmp.write_text("partial")
            if raised is not None:
                raise raised
            before_replace[tmp] = Mock(side_effect=OSError("no rename"))

    assert read_files(tmp_path) == existing


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_atomic_path_honors_umask(tmp_path):
    """The file gets the permissions that the umask leaves, as with a plain open."""
    umask = os.umask(0o027)
    try:
        with _atomic_path(tmp_path / "f.csv") as tmp:
            tmp.write_text("x")
    finally:
        os.umask(umask)
    assert (tmp_path / "f.csv").stat().st_mode & 0o777 == 0o640


def test_atomic_path_fsync_before_replace(tmp_path, monkeypatch):
    """The temporary file is synced once, before it replaces the target."""
    # Record the syncs and the replaces in the order they happen
    calls = Mock()
    calls.attach_mock(Mock(wraps=os.fsync), "fsync")
    calls.attach_mock(Mock(wraps=os.replace), "replace")
    monkeypatch.setattr(os, "fsync", calls.fsync)
    monkeypatch.setattr(os, "replace", calls.replace)

    with _atomic_path(tmp_path / "f.txt") as tmp:
        tmp.write_text("x")

    assert [name for name, _, _ in calls.mock_calls] == ["fsync", "replace"]


@pytest.mark.parametrize(
    "occupant",
    [
        pytest.param({}, id="absent"),
        pytest.param({"target/old.txt": "old", "target/other.txt": "old"}, id="folder"),
        pytest.param({"target": "old"}, id="file"),
    ],
)
def test_replace_dir_any_occupant(tmp_path, occupant):
    """The staging folder takes the name, whatever held it, leaving nothing aside."""
    write_files(tmp_path, {"staging/new.txt": "new", **occupant})

    _replace_dir(tmp_path / "staging", tmp_path / "target")

    assert read_files(tmp_path) == {"target/new.txt": "new"}


@pytest.mark.skipif(os.name == "nt", reason="Symbolic links need a privilege")
def test_replace_dir_link_occupant(tmp_path):
    """A link at the name is removed, not left hidden, and its folder stays intact."""
    write_files(tmp_path, {"staging/new.txt": "new", "linked/old.txt": "old"})
    (tmp_path / "target").symlink_to(tmp_path / "linked", target_is_directory=True)

    _replace_dir(tmp_path / "staging", tmp_path / "target")

    assert read_files(tmp_path) == {"target/new.txt": "new", "linked/old.txt": "old"}
    assert sorted(path.name for path in tmp_path.iterdir()) == ["linked", "target"]


@pytest.mark.parametrize(
    "occupant",
    [
        pytest.param({}, id="absent"),
        pytest.param({"target/old.txt": "old"}, id="folder"),
        pytest.param({"target": "old"}, id="file"),
    ],
)
def test_replace_dir_rename_failure(tmp_path, before_replace, occupant):
    """A failing rename raises, putting back what held the name beside the staging."""
    write_files(tmp_path, {"staging/new.txt": "new", **occupant})
    before_replace[tmp_path / "staging"] = Mock(side_effect=OSError("no rename"))

    with pytest.raises(OSError, match="no rename"):
        _replace_dir(tmp_path / "staging", tmp_path / "target")

    assert read_files(tmp_path) == {"staging/new.txt": "new", **occupant}


def test_replace_dir_occupant_moved_first(tmp_path, before_replace):
    """The staging folder takes a name whose occupant a concurrent call moved first."""
    write_files(tmp_path, {"staging/new.txt": "new", "target/old.txt": "old"})
    before_replace[tmp_path / "target"] = lambda: os.replace(
        tmp_path / "target", tmp_path / "moved"
    )

    _replace_dir(tmp_path / "staging", tmp_path / "target")

    assert read_files(tmp_path) == {"target/new.txt": "new", "moved/old.txt": "old"}


@pytest.mark.parametrize(
    "occupant",
    [
        pytest.param({}, id="absent"),
        pytest.param({"target/old.txt": "old"}, id="folder"),
        pytest.param({"target": "old"}, id="file"),
    ],
)
def test_replace_dir_concurrent_rename(tmp_path, before_replace, occupant):
    """A folder that a concurrent rename puts at the name first stays, and it raises."""
    write_files(
        tmp_path, {"staging/new.txt": "new", "rival/won.txt": "won", **occupant}
    )
    before_replace[tmp_path / "staging"] = lambda: os.replace(
        tmp_path / "rival", tmp_path / "target"
    )

    with pytest.raises(FileExistsError, match="concurrent call"):
        _replace_dir(tmp_path / "staging", tmp_path / "target")

    assert read_files(tmp_path) == {"staging/new.txt": "new", "target/won.txt": "won"}
