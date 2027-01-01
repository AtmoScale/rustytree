"""The `scale_offset` filter of Zarr v3 (`src/scale_offset.rs`), against
`engine="zarr"`, bit for bit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array, write_store
from zarr.codecs import BytesCodec, ScaleOffset, ShardingCodec
from zarr.codecs.numcodecs import FixedScaleOffset

_LAYOUTS: dict[str, dict[str, Any]] = {
    "chunked": {"chunks": (20,)},
    "in_shards": {"chunks": (20,), "shards": (40,)},
    "before_shards": {
        "chunks": (40,),
        "serializer": ShardingCodec(chunk_shape=(20,), codecs=[BytesCodec()]),
    },
}
_INTEGERS = ["int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64"]


def _write(
    root: zarr.Group, values: np.ndarray, filters: list, layout: str, fill_value: float
) -> None:
    """``values`` but for the last 30: a part of a chunk and a whole one."""
    root.create_array(
        "v",
        shape=values.shape,
        dtype=values.dtype,
        filters=filters,
        fill_value=fill_value,
        dimension_names=("x",),
        **_LAYOUTS[layout],
    )[:-30] = values[:-30]


def _check(
    path: Path,
    values: np.ndarray,
    *filters: Any,
    layout: str = "chunked",
    fill_value: float = 0,
    kind: str = "vanilla",
) -> None:
    source, store = write_store(
        kind, path, lambda root: _write(root, values, list(filters), layout, fill_value)
    )
    actual = xr.open_dataset(source, engine="rustytree", mask_and_scale=False)["v"]
    expected = xr.open_dataset(store, engine="zarr", consolidated=False, mask_and_scale=False)["v"]
    for name, sel in {
        "whole": slice(None),
        "part": slice(3, 57),
        "one_chunk": slice(20, 40),
        "stepped": slice(1, None, 7),
        "points": [1, 25, 51, 79],
    }.items():
        assert_same_array(actual[sel].values, expected[sel].values, name)


@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize(
    "config", [{"offset": -273.15}, {"scale": 0.001}, {"offset": 5, "scale": 0.3}]
)
@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", ">f4"])
def test_floats(tmp_path: Path, dtype: str, config: dict, layout: str, kind: str) -> None:
    values = (280 + np.random.default_rng(0).normal(size=80) * 20).astype(dtype)
    values[:3] = [np.nan, np.inf, -0.0]
    _check(tmp_path, values, ScaleOffset(**config), layout=layout, fill_value=1.5, kind=kind)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("dtype", [*_INTEGERS, ">i2"])
def test_integers(tmp_path: Path, dtype: str, layout: str) -> None:
    """Of an unsigned type, 0 is below the offset: zarrs encodes it too, for a
    fill value it does not use."""
    if "uint" in dtype and layout == "in_shards":
        pytest.skip("zarr-python does not write it, as it encodes that 0 as well")
    values = (10 + np.arange(80) % 30).astype(dtype)
    _check(tmp_path, values, ScaleOffset(offset=10, scale=3), layout=layout, fill_value=12)


@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_large_integers(tmp_path: Path, dtype: str) -> None:
    """Beyond the 53 bits of a float."""
    values = np.iinfo(dtype).max - np.arange(80, dtype=dtype)
    _check(tmp_path, values, ScaleOffset(offset=2**62 + 1), fill_value=2**62 + 1)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("config", [{"offset": 1000}, {"offset": 1, "scale": -1}])
def test_int64_wraps_around(tmp_path: Path, config: dict, layout: str) -> None:
    """The lowest value stands for missing data: zarr-python wraps it around on
    write and back on read."""
    values, lowest = np.arange(80), np.iinfo("int64").min
    values[::5] = lowest
    _check(tmp_path, values, ScaleOffset(**config), layout=layout, fill_value=lowest)


def test_no_settings(tmp_path: Path) -> None:
    _check(tmp_path, np.arange(80.0), ScaleOffset())


@pytest.mark.parametrize(
    ("dtype", "config"),
    [
        ("float64", {"offset": "0.1", "scale": "0x3fd3333333333333"}),
        ("float32", {"offset": "0x3dcccccd"}),
        # The digits give the width of the float, not the dtype.
        ("float64", {"offset": "0x3dcccccd", "scale": "0x4200"}),
        ("float32", {"offset": "0x3c00", "scale": "0x3fd3333333333333"}),
        ("int64", {"offset": "9007199254740993"}),
        ("int16", {"offset": 2.0}),
    ],
)
def test_settings_as_strings(tmp_path: Path, dtype: str, config: dict) -> None:
    offset = 2**53 + 1 if dtype == "int64" else 0
    values = np.arange(offset, offset + 80).astype(dtype)
    _check(tmp_path, values, ScaleOffset(**config), fill_value=offset)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_two_in_a_row(tmp_path: Path, layout: str) -> None:
    filters = ScaleOffset(offset=1.1, scale=0.7), ScaleOffset(offset=-3, scale=9)
    _check(tmp_path, np.arange(80.0), *filters, layout=layout, fill_value=7)


@pytest.mark.parametrize("layout", _LAYOUTS)
@pytest.mark.parametrize("first", [True, False])
def test_with_fixedscaleoffset(tmp_path: Path, first: bool, layout: str) -> None:
    """The two change the fill value differently: a left-out inner chunk behind
    both reads as zarr-python reads it."""
    fixed = FixedScaleOffset(offset=2, scale=10, dtype="<f8", astype="<i4")
    filters = [ScaleOffset(offset=5, scale=4), fixed][:: 1 if first else -1]
    _check(tmp_path, np.arange(80.0), *filters, layout=layout, fill_value=8)


@pytest.mark.parametrize("layout", _LAYOUTS)
def test_between_two_fixedscaleoffset(tmp_path: Path, layout: str) -> None:
    """Which fill value the last one gets is not worked out: with shards the
    read fails, rather than give another value."""
    filters = [
        FixedScaleOffset(offset=0, scale=1, dtype="<f8", astype="<f4"),
        ScaleOffset(offset=5),
        FixedScaleOffset(offset=0, scale=1, dtype="<f4", astype="<i2"),
    ]
    if layout == "chunked":
        _check(tmp_path, np.arange(80.0), *filters, layout=layout)
    else:
        with pytest.raises((RuntimeError, ValueError), match="not supported with shards"):
            _check(tmp_path, np.arange(80.0), *filters, layout=layout)


def _with_filter(path: Path, dtype: str, config: dict, stored: int = 5) -> Path:
    """An array of ``stored`` whose metadata gets the filter afterwards."""
    array = zarr.create_group(store=str(path / "s"), zarr_format=3).create_array(
        "v", shape=(4,), chunks=(4,), dtype=dtype, dimension_names=("x",)
    )
    array[:] = stored
    file = path / "s/v/zarr.json"
    metadata = json.loads(file.read_text())
    metadata["codecs"].insert(0, {"name": "scale_offset", "configuration": config})
    file.write_text(json.dumps(metadata))
    return path / "s"


@pytest.mark.parametrize(
    ("dtype", "config"),
    [
        ("int16", {"scale": 2}),  # 5 / 2
        ("int8", {"offset": 125}),  # 130
        ("uint8", {"offset": -1}),
        ("int16", {"offset": 0.5}),
        ("int16", {"offset": 40000}),
        ("float64", {"scale": 0}),
        ("float64", {"scale": "zero"}),
        ("float64", {"scale": None}),
        ("float64", {"other": 1}),
        ("bool", {"offset": 0}),
    ],
    ids=str,
)
def test_what_zarr_python_refuses(tmp_path: Path, dtype: str, config: dict) -> None:
    """A result that the dtype cannot hold exactly, or a setting that is none."""
    path = _with_filter(tmp_path, dtype, config)
    with pytest.raises((ValueError, TypeError)):
        _ = xr.open_dataset(path, engine="zarr", consolidated=False)["v"].values
    with pytest.raises((RuntimeError, ValueError), match="scale_offset"):
        _ = xr.open_dataset(path, engine="rustytree")["v"].values
