"""When rustytree imports zarr-python (#307): not with ``import rustytree``,
and on the first open of a process in a thread, while the Rust walk runs.

Every case runs in a child process: this one has zarr-python imported.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

THREAD = "rustytree-import-zarr"

#: Records, in `finds`, the thread of each import of zarr-python. A child sets
#: `on_find` to something to run at that moment. The children open with the
#: backend class: a name such as ``engine="rustytree"`` makes xarray look for
#: every engine's package, zarr-python too, without importing it.
_PRELUDE = """
import json, sys, threading

finds = []
on_find = lambda: None


class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == "zarr":
            finds.append(threading.current_thread().name)
            on_find()
        return None


sys.meta_path.insert(0, Finder())
store = sys.argv[1]


def report(**extra):
    threads = [t.name for t in threading.enumerate()]
    print(json.dumps({"finds": finds, "threads": threads, **extra}))
"""


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A root and one group, each with an array of the default codecs."""
    path = tmp_path_factory.mktemp("zarr_import") / "s.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for group in (root, root.create_group("a")):
        group.create_array("v", shape=(4,), dtype="f4", dimension_names=("x",))[:] = np.ones(4)
    return path


def _run(code: str, store: Path, cwd: Path) -> dict[str, Any]:
    """What ``code`` reports, run in a new process after `_PRELUDE`."""
    child = subprocess.run(
        [sys.executable, "-c", _PRELUDE + code, str(store)],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


def test_import_rustytree_does_not_import_zarr(store: Path, tmp_path: Path) -> None:
    result = _run("import rustytree; report(zarr='zarr' in sys.modules)", store, tmp_path)
    assert result == {"finds": [], "threads": ["MainThread"], "zarr": False}


@pytest.mark.parametrize("opener", ["open_datatree", "open_groups", "open_dataset"])
def test_first_open_imports_zarr_in_a_thread(store: Path, tmp_path: Path, opener: str) -> None:
    """The thread is gone when the open returns, a second open starts none,
    and ``encoding`` is that of ``engine="zarr"``."""
    code = f"""
import xarray as xr
from rustytree import RustytreeBackendEntrypoint

def encoding(engine):
    opened = xr.{opener}(store, engine=engine)
    ds = opened if "{opener}" == "open_dataset" else opened["/a"]
    return ds["v"].encoding

first = encoding(RustytreeBackendEntrypoint)
after = [t.name for t in threading.enumerate()]
encoding(RustytreeBackendEntrypoint)
reference = encoding("zarr")
report(after=after, same=first == reference, keys=sorted(first))
"""
    result = _run(code, store, tmp_path)
    assert result["finds"] == [THREAD]
    assert result["after"] == ["MainThread"]
    assert result["same"] is True
    assert "compressors" in result["keys"]


def test_failed_open_leaves_no_thread(tmp_path: Path) -> None:
    code = """
import xarray as xr
from rustytree import RustytreeBackendEntrypoint
try:
    xr.open_datatree(store, engine=RustytreeBackendEntrypoint)
except Exception as exc:
    report(error=type(exc).__name__)
"""
    result = _run(code, tmp_path / "missing.zarr", tmp_path)
    assert result["finds"] == [THREAD]
    assert result["threads"] == ["MainThread"]


def test_error_of_the_zarr_import_reaches_the_caller(store: Path, tmp_path: Path) -> None:
    """An error other than ``ImportError`` is raised by the open, as when the
    import ran on the opening thread only."""
    code = """
import xarray as xr
from rustytree import RustytreeBackendEntrypoint

def on_find():
    raise RuntimeError("broken zarr")

try:
    xr.open_datatree(store, engine=RustytreeBackendEntrypoint)
except RuntimeError as exc:
    report(error=str(exc))
"""
    result = _run(code, store, tmp_path)
    assert result["error"] == "broken zarr"
    assert result["finds"] == [THREAD, "MainThread"]
    assert result["threads"] == ["MainThread"]


def test_first_opens_at_once(store: Path, tmp_path: Path) -> None:
    code = """
from concurrent.futures import ThreadPoolExecutor
import xarray as xr
from rustytree import RustytreeBackendEntrypoint

barrier = threading.Barrier(8)

def one(_):
    barrier.wait()
    return "compressors" in xr.open_datatree(store, engine=RustytreeBackendEntrypoint)["a/v"].encoding

with ThreadPoolExecutor(8) as pool:
    described = list(pool.map(one, range(8)))
report(described=described)
"""
    result = _run(code, store, tmp_path)
    assert result["described"] == [True] * 8
    assert result["threads"] == ["MainThread"]


def test_open_inside_an_import_starts_no_thread(store: Path, tmp_path: Path) -> None:
    """A module that opens a store at its top level holds its own import
    lock. Here zarr-python's import needs that module too: a thread would
    wait for the lock, and the open for the thread, forever."""
    (tmp_path / "opener.py").write_text(
        "import sys\nimport xarray as xr\n"
        "from rustytree import RustytreeBackendEntrypoint\n"
        "tree = xr.open_datatree(sys.argv[1], engine=RustytreeBackendEntrypoint)\n"
    )
    code = """
import importlib

def on_find():
    importlib.import_module("opener")

import opener
report(described="compressors" in opener.tree["a/v"].encoding)
"""
    result = _run(code, store, tmp_path)
    assert result["finds"] == ["MainThread"]
    assert result["described"] is True
