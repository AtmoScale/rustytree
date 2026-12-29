"""Arrays compressed with `numcodecs.pcodec` (#335).

Earthmover's public ERA5 store is written with this codec. zarrs decodes it
with its cargo feature ``pcodec``; the files here are written by numcodecs, so
the tests fail if the feature is dropped or the two formats move apart.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array, write_store

pytest.importorskip("pcodec")
_PCodec = pytest.importorskip("zarr.codecs.numcodecs").PCodec


def _values(dtype: str) -> np.ndarray:
    """120 x 7 values: random bits, so every size, and NaN and infinity."""
    kind = np.dtype(dtype)
    data = np.random.default_rng(0).bytes(120 * 7 * kind.itemsize)
    values = np.frombuffer(data, dtype).reshape(120, 7).copy()
    if kind.kind == "f":
        values[0, :4] = [np.nan, np.inf, -np.inf, -0.0]
    values[60:] = np.arange(60 * 7).reshape(60, 7) / (10 if kind.kind == "f" else 1)
    return values


def _write(root: zarr.Group, values: np.ndarray, shards: tuple | None, **config) -> None:
    root.create_array(
        "v",
        shape=values.shape,
        dtype=values.dtype,
        chunks=(20, 7),
        shards=shards,
        serializer=_PCodec(**config),
        compressors=None,
        fill_value=1,
        dimension_names=("t", "x"),
    )[: len(values) - 20] = values[:-20]  # the last chunk is left out


@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
@pytest.mark.parametrize("shards", [None, (60, 7)], ids=["chunked", "sharded"])
@pytest.mark.parametrize("dtype", ["<i2", "<i4", "<i8", "<u2", "<u4", "<u8", "<f4", "<f8"])
def test_reads_as_with_the_zarr_engine(
    tmp_path: Path, dtype: str, shards: tuple | None, kind: str
) -> None:
    """Whole, cut, stepped and listed reads, bit for bit."""
    values = _values(dtype)
    source, store = write_store(kind, tmp_path, lambda root: _write(root, values, shards))
    options = {"mask_and_scale": False}
    expected = xr.open_dataset(store, engine="zarr", consolidated=False, **options)["v"]
    actual = xr.open_dataset(source, engine="rustytree", **options)["v"]
    for selection in (
        {},
        {"t": -1},
        {"t": slice(15, 45), "x": slice(2, 5)},
        {"t": slice(None, None, 7)},
        {"t": [0, 59, 99, 110]},
    ):
        a, b = actual.isel(selection).values, expected.isel(selection).values
        assert_same_array(a, b, str(selection))
    assert (actual[-20:] == 1).all()
    np.testing.assert_array_equal(actual[:-20].values, values[:-20])


@pytest.mark.parametrize(
    "config",
    [
        {"level": 0},
        {"level": 12, "mode_spec": "classic"},
        {"delta_spec": "try_consecutive", "delta_encoding_order": 2},
        {"delta_spec": "try_lookback"},
        {"delta_spec": "no_op"},
        {"equal_pages_up_to": 16},
    ],
    ids=str,
)
def test_every_setting_of_numcodecs(tmp_path: Path, config: dict) -> None:
    """They say how to compress; a read must not depend on them."""
    values = _values("<f4")
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, values, None, **config))
    actual = xr.open_dataset(source, engine="rustytree", mask_and_scale=False)["v"]
    np.testing.assert_array_equal(actual[:-20].values, values[:-20])


@pytest.mark.parametrize("damage", ["cut", "fewer", "more", "other dtype", "garbage"])
def test_a_damaged_chunk_raises(tmp_path: Path, damage: str) -> None:
    """A chunk file that does not hold the chunk's values is an error, never
    other values."""
    from pcodec import ChunkConfig, standalone

    values = _values("<f4")
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, values, None))
    (chunk,) = [p for p in Path(tmp_path).rglob("v/c/0/0") if p.is_file()]
    data = chunk.read_bytes()
    chunk.write_bytes(
        {
            "cut": lambda: data[: len(data) // 2],
            "fewer": lambda: standalone.simple_compress(np.ones(20, "f4"), ChunkConfig()),
            "more": lambda: standalone.simple_compress(np.ones(500, "f4"), ChunkConfig()),
            "other dtype": lambda: standalone.simple_compress(np.ones(140, "i4"), ChunkConfig()),
            "garbage": lambda: b"\xff" * len(data),
        }[damage]()
    )
    array = xr.open_dataset(source, engine="rustytree", mask_and_scale=False)["v"]
    with pytest.raises((RuntimeError, ValueError, OSError)):
        _ = array[:20].values
