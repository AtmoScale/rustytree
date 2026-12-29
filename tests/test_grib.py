"""Arrays whose chunks are GRIB messages, with the `gribberish` codec.

The virtual Icechunk stores of dynamical.org are such arrays: each chunk is a
message of a GRIB file of a weather service. The codec here is the Rust crate
``gribberish``, linked into rustytree; ``engine="zarr"`` takes the one of the
Python package, by the same author. The messages below are written byte by
byte, as neither can write one.
"""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import assert_same_array, write_store
from zarr.core.buffer import cpu
from zarr.core.sync import sync

NJ, NI = 5, 12  # a global grid of 45 by 30 degrees, from the south, from 0 E


def _png(packed: np.ndarray) -> bytes:
    """A 16-bit greyscale PNG image."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    rows = b"".join(b"\0" + row.tobytes() for row in packed.astype(">u2"))
    header = struct.pack(">IIBBBBB", NI, NJ, 16, 0, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _message(packed: np.ndarray, *, png: bool = False) -> bytes:
    """A GRIB2 message whose values are ``(200 + packed) / 10``."""

    def section(number: int, body: bytes) -> bytes:
        return struct.pack(">IB", len(body) + 5, number) + body

    micro = 1_000_000
    grid = struct.pack(
        ">BIBBH BBIBIBI IIII IIBII II B",
        *(0, NJ * NI, 0, 0, 0),
        *(6, 0, 0, 0, 0, 0, 0),
        *(NI, NJ, 0, 0xFFFFFFFF),
        # South is a sign bit, not two's complement.
        *(90 * micro | 1 << 31, 0, 48, 90 * micro, 330 * micro),
        *(30 * micro, 45 * micro),
        0b0100_0000,  # rows from the south
    )
    product = struct.pack(">HH BBBBBHBBI BBI BBI", 0, 0, *([0] * 9), 1, 0, 0, 255, 0, 0)
    packing = struct.pack(">IHfhhBB", NJ * NI, 41 if png else 0, 200.0, 0, 1, 16, 0)
    body = b"".join(
        [
            section(1, struct.pack(">HHBBBHBBBBBBB", 7, 0, 2, 1, 1, 2026, 1, 1, 0, 0, 0, 0, 1)),
            section(3, grid),
            section(4, product),
            section(5, packing),
            section(6, b"\xff"),
            section(7, _png(packed) if png else packed.astype(">u2").tobytes()),
            b"7777",
        ]
    )
    return b"GRIB" + struct.pack(">HBBQ", 0, 0, 2, len(body) + 16) + body


PACKED = np.random.default_rng(0).integers(0, 65536, (3, NJ, NI))


def _write(
    root: zarr.Group,
    *,
    dtype: str = "float64",
    png: bool = False,
    config: dict | None = None,
    before: tuple[dict, ...] = (),
) -> None:
    """Group ``pressure`` with ``t`` (time, lat, lon), the last chunk left out,
    and its coordinates, decoded from a message as well."""
    config = {"adjust_longitude_range": True, "north_up": True} | (config or {})
    group = root.create_group("pressure")
    message = _message(PACKED[0])
    arrays = {
        "t": ((4, NJ, NI), (1, NJ, NI), ("time", "lat", "lon"), dtype, "TMP"),
        "lat": ((NJ,), (NJ,), ("lat",), "float64", "latitude"),
        "lon": ((NI,), (NI,), ("lon",), "float64", "longitude"),
    }
    for name, (shape, chunks, dims, kind, var) in arrays.items():
        codec = {"name": "gribberish", "configuration": config | {"var": var}}
        metadata = {
            "zarr_format": 3,
            "node_type": "array",
            "shape": shape,
            "data_type": kind,
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunks}},
            "chunk_key_encoding": {"name": "default"},
            "fill_value": "NaN",
            "codecs": [*(before if name == "t" else ()), codec],
            "dimension_names": dims,
            "attributes": {},
        }
        files = {"zarr.json": json.dumps(metadata).encode()}
        if name == "t":
            files |= {f"c/{i}/0/0": _message(x, png=png) for i, x in enumerate(PACKED)}
        else:
            files["c/0"] = message
        for key, data in files.items():
            path = f"{group.path}/{name}/{key}"
            sync(root.store.set(path, cpu.Buffer.from_bytes(data)))


def _open(kind: str, path: Path, **options) -> tuple[xr.DataTree, xr.DataTree]:
    source, store = write_store(kind, path, lambda root: _write(root, **options))
    return (
        xr.open_datatree(source, engine="rustytree"),
        xr.open_datatree(store, engine="zarr", consolidated=False),
    )


@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
@pytest.mark.parametrize("png", [False, True], ids=["simple", "png"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_reads_as_with_the_zarr_engine(tmp_path: Path, dtype: str, png: bool, kind: str) -> None:
    pytest.importorskip("gribberish")
    actual, expected = _open(kind, tmp_path, dtype=dtype, png=png)
    xr.testing.assert_identical(actual, expected)
    for selection in (
        {},
        {"time": 1},
        {"time": slice(1, 4), "lat": slice(1, 3), "lon": slice(2, 9)},
        {"lon": slice(None, None, 5)},
        {"time": [0, 2], "lat": [4, 1]},
    ):
        a, b = (tree["pressure/t"].isel(selection).values for tree in (actual, expected))
        assert_same_array(a, b, str(selection))


@pytest.mark.parametrize("png", [False, True], ids=["simple", "png"])
def test_values_and_coordinates(tmp_path: Path, png: bool) -> None:
    """Against what was packed, without the Python package: rows from the north
    and longitudes from -180, as the two settings ask."""
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, png=png))
    data = xr.open_datatree(source, engine="rustytree")["pressure"]
    np.testing.assert_allclose(data["lat"], np.linspace(90, -90, NJ))
    np.testing.assert_allclose(data["lon"], np.arange(-180, 180, 30))
    unpacked = np.roll((200 + PACKED[:, ::-1]) / 10, NI // 2, axis=-1)
    np.testing.assert_allclose(data["t"][:3], unpacked, rtol=1e-12)
    assert np.isnan(data["t"][3]).all()


def test_the_settings_default_to_the_order_of_the_message(tmp_path: Path) -> None:
    config = {"adjust_longitude_range": False, "north_up": False}
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, config=config))
    data = xr.open_datatree(source, engine="rustytree")["pressure"]
    np.testing.assert_allclose(data["t"][:3], (200 + PACKED) / 10, rtol=1e-12)


def test_with_scale_offset(tmp_path: Path) -> None:
    """dynamical.org stores kelvin as degrees Celsius with this pair."""
    pytest.importorskip("gribberish")
    celsius = {"name": "scale_offset", "configuration": {"offset": -273.15}}
    actual, expected = _open("icechunk", tmp_path, before=(celsius,))
    assert_same_array(actual["pressure/t"].values, expected["pressure/t"].values, "t")


@pytest.mark.parametrize("damage", ["cut", "garbage", "empty", "other_grid"])
def test_a_damaged_message_raises(tmp_path: Path, damage: str) -> None:
    """An error, never other values, and not a crash of the process."""
    source, _ = write_store("vanilla", tmp_path, _write)
    chunk = Path(source, "pressure/t/c/0/0/0")
    data = chunk.read_bytes()
    if damage == "other_grid":
        array = Path(source, "pressure/t/zarr.json")
        array.write_text(array.read_text().replace(f"[1, {NJ}, {NI}]", f"[1, {NJ}, {NI - 1}]"))
    else:
        chunk.write_bytes({"cut": data[:-40], "garbage": b"\xff" * 300, "empty": b""}[damage])
    array = xr.open_datatree(source, engine="rustytree")["pressure/t"]
    with pytest.raises(ValueError):
        _ = array[0].values
