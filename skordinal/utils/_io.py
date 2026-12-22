"""Checks of path names and atomic writes of files and folders."""

from __future__ import annotations

import errno
import os
import shutil
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

_TEMP_PREFIX = ".skordinal-tmp-"
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{port}{digit}" for port in ("COM", "LPT") for digit in "123456789¹²³"}
)


def _check_path_component(name: Any, what: str) -> None:
    """Reject a path component that cannot name one folder on every system.
    The rules are those of Windows that ntpath.isreserved applies from Python 3.13, so
    that a tree written on Linux keeps its folders on Windows.
    """
    # Reject a name that is not a string, an empty one and a dot segment
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a str; got {type(name).__name__}.")
    if name in ("", ".", ".."):
        raise ValueError(f"{what} must not be empty or a dot segment; got {name!r}.")

    # Reject slashes of both systems, since a backslash separates on Windows
    if "/" in name or "\\" in name:
        raise ValueError(f"{what} must not contain a path separator; got {name!r}.")

    # Reject a colon, since a drive name on Windows leaves the parent folder
    if ":" in name:
        raise ValueError(f"{what} must not contain a colon; got {name!r}.")

    # Reject the control characters and the other characters that Windows reserves
    if any(char < " " or char in '"*<>?|' for char in name):
        raise ValueError(
            f"{what} must not contain a control character or any of "
            f'" * < > ? |; got {name!r}.'
        )

    # Reject a final dot or space, which Windows drops from a folder name
    if name[-1] in ". ":
        raise ValueError(f"{what} must not end with a dot or a space; got {name!r}.")

    # Reject a device name of Windows, alone or before an extension
    if name.partition(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES:
        raise ValueError(f"{what} must not be a Windows device name; got {name!r}.")


@contextmanager
def _atomic_path(path: Path) -> Iterator[Path]:
    """Yield a hidden path beside path for the block to write, then move it onto path.
    The file is moved once synced, or removed if anything fails, so that path holds a
    whole file with the permissions that the umask leaves, which mkstemp would narrow.
    """
    # Create the folder of the file with any folders above it
    path.parent.mkdir(parents=True, exist_ok=True)

    # Move the file into place once on disk, or remove it on any failure
    tmp = path.parent / f"{_TEMP_PREFIX}{uuid.uuid4().hex}.tmp"
    try:
        yield tmp
        with open(tmp, "rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _replace_dir(staging: Path, target: Path) -> None:
    """Rename the folder staging to target, moving aside what holds the name first.
    A rename cannot replace it when it is a file, a folder with files or, on Windows,
    any folder. What was moved aside is put back if the rename fails while the name
    is free. When something fills the name first, as a concurrent call does, it
    stays, what this call moved aside is removed and a FileExistsError raised.
    """
    # Move aside what holds the name, if anything does
    aside = target.with_name(f"{_TEMP_PREFIX}{target.name}-{uuid.uuid4().hex}")
    with suppress(FileNotFoundError):
        os.replace(target, aside)

    # Rename the staging folder into place, or put back what was moved aside
    taken: OSError | None = None
    try:
        os.replace(staging, target)
    except OSError as exc:
        filled = exc.errno in (errno.ENOTEMPTY, errno.EEXIST)
        if not filled and not os.path.lexists(target):
            with suppress(OSError):
                os.replace(aside, target)
            raise
        taken = exc

    # Remove what was moved aside, which stays hidden if the system holds it open
    if aside.is_dir() and not aside.is_symlink():
        shutil.rmtree(aside, ignore_errors=True)
    else:
        aside.unlink(missing_ok=True)

    # Leave the folder that a concurrent rename put in place first
    if taken is not None:
        raise FileExistsError(
            f"A concurrent call renamed a folder to {target} first."
        ) from taken
