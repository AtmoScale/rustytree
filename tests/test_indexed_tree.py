"""xarray's default-index pass returns at once on a tree with all its indexes
(`_indexed_tree`, #311), and the opened tree is the one the pass makes."""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import xarray.backends.api as xarray_api
import zarr

from rustytree import _indexed_tree, backend


def _array(group: zarr.Group, name: str, dims: tuple[str, ...], values: Any, **attrs: Any) -> None:
    values = np.asarray(values)
    array = group.create_array(name, shape=values.shape, dtype=values.dtype, dimension_names=dims)
    array[...] = values
    array.attrs.update(attrs)


@pytest.fixture
def store(tmp_path: Path) -> str:
    """Two volumes with a time coordinate, their sweeps with other
    coordinates, one sweep with its own copy of the time and one without any
    dimension coordinate."""
    path = str(tmp_path / "s.zarr")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    root.attrs["title"] = "root"
    for v in range(2):
        volume = root.create_group(f"v{v}")
        volume.attrs["volume"] = v
        _array(volume, "time", ("time",), [1, 2, 3], units="days since 2000-01-01")
        _array(volume, "lat", (), 4.5)
        for s in range(3):
            sweep = volume.create_group(f"s{s}")
            _array(sweep, "DBZH", ("time", "x"), np.ones((3, 2), "i2"), scale_factor=0.5)
            if s:
                _array(sweep, "x", ("x",), [10.0, 20.0], coordinates="lon")
                _array(sweep, "lon", ("x",), [1.0, 2.0])
        _array(volume["s1"], "time", ("time",), [1, 2, 3], units="days since 2000-01-01")
    return path


@pytest.fixture
def shadowed_store(tmp_path: Path) -> str:
    path = str(tmp_path / "shadowed.zarr")
    root = zarr.open_group(path, mode="w", zarr_format=3)
    _array(root, "time", ("time",), [30, 20])
    _array(root.create_group("c"), "time", ("n",), [1, 2, 3])
    return path


def _describe(tree: xr.DataTree) -> dict[str, Any]:
    out: dict[str, Any] = {"repr": repr(tree)}
    for node in tree.subtree:
        own = node.to_dataset(inherit=False)
        out[node.path] = {
            "name": node.name,
            "sizes": list(node.sizes.items()),
            "own": list(own.variables),
            "coords": sorted(map(str, node.coords)),
            "indexes": {str(k): type(v) for k, v in node.xindexes.items()},
            "attrs": node.attrs,
            "encoding": node.encoding,
            "close": node._close,
            "variables": {
                # Not the exact class: the pass swaps an already read lazy
                # coordinate (`v0/time` here) for a plain `IndexVariable`.
                str(name): (
                    isinstance(v, xr.IndexVariable),
                    v.dims,
                    v.dtype,
                    v.attrs,
                    repr(v.encoding),
                )
                for name, v in node.variables.items()
            },
        }
    return out


class _Passes:
    """Counts the groups xarray's default-index pass visits. The mark knows
    the function by identity, so it is replaced in both modules."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.groups = 0
        original = xarray_api._maybe_create_default_indexes

        def counting(ds: xr.Dataset) -> xr.Dataset:
            self.groups += 1
            return original(ds)

        monkeypatch.setattr(xarray_api, "_maybe_create_default_indexes", counting)
        monkeypatch.setattr(_indexed_tree, "_maybe_create_default_indexes", counting)


@pytest.mark.parametrize("create", [True, False])
@pytest.mark.parametrize("chunks", [None, {}])
def test_a_lazy_open_skips_the_pass_and_gives_its_tree(
    store: str, monkeypatch: pytest.MonkeyPatch, create: bool, chunks: Any
) -> None:
    passes = _Passes(monkeypatch)
    kwargs: dict[str, Any] = {"engine": "rustytree", "lazy_indexes": True, "chunks": chunks}
    actual = xr.open_datatree(store, create_default_indexes=create, **kwargs)
    assert passes.groups == 0
    monkeypatch.setattr(backend, "indexed_tree", lambda tree, groups: tree)
    expected = xr.open_datatree(store, **kwargs)
    assert passes.groups == 9
    assert {type(node) for node in actual.subtree} == {xr.DataTree}
    assert _describe(actual) == _describe(expected)
    xr.testing.assert_equal(actual, expected)


def test_the_pass_runs_where_it_has_work(
    store: str, shadowed_store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes = _Passes(monkeypatch)
    default = xr.open_datatree(store, engine="rustytree")
    assert passes.groups == 9
    assert type(default["v0"].xindexes["time"]).__name__ == "PandasIndex"
    # The root's `time` hides the child's: it is left to the pass (#152).
    passes.groups = 0
    shadowed = xr.open_datatree(shadowed_store, engine="rustytree", lazy_indexes=True)
    assert passes.groups == 2
    assert type(shadowed.xindexes["time"]).__name__ == "PandasIndex"
    assert shadowed["c"].to_dataset(inherit=False)["time"].dims == ("n",)
    # A root that takes its ancestors' variables.
    passes.groups = 0
    xr.open_datatree(store, engine="rustytree", lazy_indexes=True, group="v0/s2")
    assert passes.groups == 1


def _marked(store: str) -> xr.DataTree:
    """What the engine gives xarray, before any step of xarray's own."""
    tree = backend.RustytreeBackendEntrypoint().open_datatree(store, lazy_indexes=True)
    assert type(tree) is _indexed_tree._IndexedTree
    return tree


def test_a_marked_tree_is_a_plain_one_in_use(store: str) -> None:
    mapped = _marked(store).map_over_datasets(lambda ds: ds.assign_attrs(seen=1))
    assert type(mapped) is xr.DataTree
    assert mapped["v1/s2"].attrs["seen"] == 1
    tree = _marked(store)
    tree.encoding = {"a": 1}
    assert type(tree) is xr.DataTree
    assert tree.encoding == {"a": 1}
    assert type(_marked(store).copy()) is xr.DataTree
    with_values = _marked(store).load()
    assert type(pickle.loads(pickle.dumps(with_values))) is xr.DataTree
    copied = copy.deepcopy(_marked(store).load())
    assert type(copied) is xr.DataTree
    assert copied.equals(with_values)


def test_without_xarrays_function_the_pass_runs(
    store: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_indexed_tree, "_maybe_create_default_indexes", None)
    tree = backend.RustytreeBackendEntrypoint().open_datatree(store, lazy_indexes=True)
    assert type(tree) is xr.DataTree
