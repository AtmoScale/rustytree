"""``import rustytree`` lets xarray find ``engine="rustytree"`` without
importing the engine plugins of other packages (#290).

Every open runs in a child process: xarray keeps the plugins it has imported.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import xarray as xr
from rustytree import RustytreeBackendEntrypoint
from rustytree._engine_name import register_engine
from xarray.backends import common

#: The module of the engine plugin that `plugins` installs.
PLUGIN = "other_engine_plugin"

OPENS = {
    "open_datatree": "xr.open_datatree(store, engine='rustytree')",
    "open_groups": "xr.open_groups(store, engine='rustytree')",
    "open_dataset": "xr.open_dataset(store, engine='rustytree')",
}


@pytest.fixture
def plugins(tmp_path: Path) -> Path:
    """A directory for ``PYTHONPATH`` with an installed engine plugin, "other"."""
    path = tmp_path / "plugins"
    info = path / "other_engine-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: other-engine\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[xarray.backends]\nother = {PLUGIN}:Other\n")
    (path / f"{PLUGIN}.py").write_text(
        "from xarray.backends import BackendEntrypoint\n\n\n"
        "class Other(BackendEntrypoint):\n"
        "    def open_dataset(self, filename_or_obj, *, drop_variables=None):\n"
        "        raise NotImplementedError\n"
    )
    return path


def _run(code: str, store: Path, plugins: Path) -> Any:
    """What ``code`` passes to ``report``, run in a new process."""
    prelude = (
        "import json, sys\nimport xarray as xr\nstore = sys.argv[1]\n"
        f"loaded = lambda: {PLUGIN!r} in sys.modules\n"
        "report = lambda *results: print(json.dumps(results))\n"
    )
    path = os.pathsep.join(filter(None, [str(plugins), os.environ.get("PYTHONPATH")]))
    child = subprocess.run(
        [sys.executable, "-c", prelude + code, str(store)],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": path},
        timeout=120,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout)


@pytest.mark.parametrize("open_", OPENS.values(), ids=OPENS)
def test_open_by_name_imports_no_other_plugin(
    tiny_zarr_store: Path, plugins: Path, open_: str
) -> None:
    code = f"import rustytree\n{open_}\nreport(loaded())"
    assert _run(code, tiny_zarr_store, plugins) == [False]


def test_open_by_name_works_without_importing_rustytree(
    tiny_zarr_store: Path, plugins: Path
) -> None:
    """Through the entry point, which imports the other plugins too."""
    code = f"{OPENS['open_datatree']}\nreport(loaded())"
    assert _run(code, tiny_zarr_store, plugins) == [True]


def test_other_engines_are_still_found(tiny_zarr_store: Path, plugins: Path) -> None:
    code = (
        "import rustytree\n"
        f"{OPENS['open_datatree']}\n"
        "engines = xr.backends.list_engines()\n"
        "report('other' in engines, 'zarr' in engines, type(engines['rustytree']).__name__)"
    )
    assert _run(code, tiny_zarr_store, plugins) == [True, True, "RustytreeBackendEntrypoint"]


@pytest.mark.parametrize("change", ["del common.BACKEND_ENTRYPOINTS", "entries.clear()"])
def test_open_by_name_works_without_the_registry(
    tiny_zarr_store: Path, plugins: Path, change: str
) -> None:
    """An xarray without the name: rustytree imports, and the entry point serves."""
    code = (
        "from xarray.backends import common\n"
        "entries = common.BACKEND_ENTRYPOINTS\n"
        f"{change}\n"
        "import rustytree\n"
        f"{OPENS['open_datatree']}\n"
        "report(loaded(), 'rustytree' in entries)"
    )
    assert _run(code, tiny_zarr_store, plugins) == [True, False]


@pytest.mark.parametrize(
    "registry",
    [
        {"zarr": xr.backends.ZarrBackendEntrypoint},
        {"zarr": ("zarr", xr.backends.ZarrBackendEntrypoint, "more")},
        {"zarr": ("zarr", "xarray.backends.zarr:ZarrBackendEntrypoint")},
        [("zarr", xr.backends.ZarrBackendEntrypoint)],
    ],
    ids=["class", "triple", "class-by-name", "list"],
)
def test_a_registry_of_another_shape_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, registry: Any
) -> None:
    before = registry.copy()
    monkeypatch.setattr(common, "BACKEND_ENTRYPOINTS", registry)
    register_engine("rustytree", RustytreeBackendEntrypoint)
    assert registry == before


def test_an_engine_registered_before_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    registry = {"rustytree": (None, xr.backends.ZarrBackendEntrypoint)}
    monkeypatch.setattr(common, "BACKEND_ENTRYPOINTS", registry)
    register_engine("rustytree", RustytreeBackendEntrypoint)
    assert registry == {"rustytree": (None, xr.backends.ZarrBackendEntrypoint)}
