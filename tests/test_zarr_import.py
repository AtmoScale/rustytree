"""How an open imports zarr-python, which describes the codecs in
``encoding`` (#307): not with ``import rustytree``, once per open, and without
remembering a failure.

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
from zarr.codecs import GzipCodec, ZstdCodec

#: Counts, in `finds`, the imports of zarr-python that are looked for. A
#: child sets `on_find` to something to run at that moment. The children open
#: with the backend class: a name such as ``engine="rustytree"`` makes xarray
#: look for every engine's package, zarr-python too, without importing it.
_PRELUDE = """
import json, sys

finds = []
on_find = lambda: None


class Finder:
    def find_spec(self, name, path=None, target=None):
        if name == "zarr":
            finds.append(name)
            on_find()
        return None


sys.meta_path.insert(0, Finder())

import xarray as xr
import rustytree
from rustytree import RustytreeBackendEntrypoint

store = sys.argv[1]


def described():
    # Whether each variable of an open of the store has the codec keys.
    tree = xr.open_datatree(store, engine=RustytreeBackendEntrypoint)
    return [
        "compressors" in var.encoding
        for node in tree.subtree
        for var in node.to_dataset(inherit=False).variables.values()
    ]


def report(**results):
    print(json.dumps(results))
"""

#: The variables of `store`, each with a codec setup of its own.
N_VARIABLES = 4


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A root and a group with two arrays each, no two of one codec setup."""
    path = tmp_path_factory.mktemp("zarr_import") / "s.zarr"
    root = zarr.create_group(store=str(path), zarr_format=3)
    for level, group in enumerate((root, root.create_group("a")), start=1):
        for name, codec in (("v", ZstdCodec(level=level)), ("w", GzipCodec(level=level))):
            array = group.create_array(
                name, shape=(4,), dtype="f4", dimension_names=("x",), compressors=codec
            )
            array[:] = np.ones(4)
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
    result = _run("report(zarr='zarr' in sys.modules, finds=len(finds))", store, tmp_path)
    assert result == {"zarr": False, "finds": 0}


def test_open_without_arrays_does_not_import_zarr(tmp_path: Path) -> None:
    zarr.create_group(store=str(tmp_path / "empty.zarr"), zarr_format=3)
    result = _run(
        "report(described=described(), finds=len(finds))", tmp_path / "empty.zarr", tmp_path
    )
    assert result == {"described": [], "finds": 0}


@pytest.mark.parametrize(
    "error",
    [
        "ModuleNotFoundError(\"No module named 'zarr'\", name='zarr')",
        "ImportError('partially initialized module')",
        "RuntimeError('broken zarr')",
    ],
    ids=["not-installed", "import-error", "other-error"],
)
def test_failing_import_is_tried_once_per_open(store: Path, tmp_path: Path, error: str) -> None:
    """However many codec setups the store has; no variable has the codec
    keys, and the open returns."""
    code = f"""
def on_find():
    raise {error}

opens = [(described(), len(finds)) for _ in range(2)]
report(opens=opens)
"""
    result = _run(code, store, tmp_path)
    assert result["opens"] == [[[False] * N_VARIABLES, 1], [[False] * N_VARIABLES, 2]]


@pytest.mark.parametrize(
    "error",
    [
        "ModuleNotFoundError(\"No module named 'numcodecs'\", name='numcodecs')",
        "ImportError('partially initialized module')",
        "KeyError('zarr')",
    ],
    ids=["missing-dependency", "import-error", "key-error"],
)
def test_import_that_failed_once_is_not_remembered(store: Path, tmp_path: Path, error: str) -> None:
    code = f"""
def on_find():
    if len(finds) == 1:
        raise {error}

report(opens=[described() for _ in range(2)])
"""
    result = _run(code, store, tmp_path)
    assert result["opens"] == [[False] * N_VARIABLES, [True] * N_VARIABLES]


def test_unregistered_codecs_are_registered(store: Path, tmp_path: Path) -> None:
    """What an import of ``zarr.codecs`` that fails in another thread leaves
    behind: zarr imported, its codecs not registered, so that
    ``engine="zarr"`` cannot open the store either."""
    code = """
import zarr
import zarr.registry

del sys.modules["zarr.codecs"]
for name in ("bytes", "gzip", "zstd"):
    zarr.registry._codec_registries.pop(name)
try:
    xr.open_datatree(store, engine="zarr", consolidated=False)
except ValueError as exc:
    error = type(exc).__name__
report(described=described(), zarr_error=error)
"""
    result = _run(code, store, tmp_path)
    assert result == {"described": [True] * N_VARIABLES, "zarr_error": "UnknownCodecError"}


def test_codec_unknown_for_a_moment_is_not_remembered(store: Path, tmp_path: Path) -> None:
    """An interrupted import of zarr-python can leave its codec registry
    without a codec; what the open could not describe then, the next can."""
    code = """
import zarr.core.metadata.v3 as v3


def unknown(*args, **kwargs):
    raise ValueError("unknown codec")


parse, v3.parse_codecs = v3.parse_codecs, unknown
during = described()
v3.parse_codecs = parse
report(during=during, after=described())
"""
    result = _run(code, store, tmp_path)
    assert result == {"during": [False] * N_VARIABLES, "after": [True] * N_VARIABLES}


@pytest.mark.parametrize("module", ["zarr.codecs", "zarr.storage", "zarr"])
def test_import_of_zarr_in_another_thread_during_the_walk(
    store: Path, tmp_path: Path, module: str
) -> None:
    """A slow walk, as over a network, with another thread importing from
    zarr-python meanwhile: that import works, and so does every open."""
    code = f"""
import threading, time
from rustytree import _rustytree

real, walking = _rustytree.open_datatree, threading.Event()


def slow_walk(*args, **kwargs):
    walking.set()
    time.sleep(0.5)
    return real(*args, **kwargs)


_rustytree.open_datatree = slow_walk
opens = []
thread = threading.Thread(target=lambda: opens.append(described()))
thread.start()
walking.wait()
time.sleep(0.02)
__import__("{module}")
thread.join()
opens += [described(), described()]
report(opens=opens)
"""
    assert _run(code, store, tmp_path)["opens"] == [[True] * N_VARIABLES] * 3
