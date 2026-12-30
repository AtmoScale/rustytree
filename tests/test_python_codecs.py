"""Codecs that zarrs does not have and zarr-python does (#340).

The codecs here are made up, one of each kind. ``engine="zarr"`` finds them in
zarr-python's registry, and rustytree decodes their chunks with zarr-python.
"""

from __future__ import annotations

import asyncio
import json
import pickle
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr
import zarr.registry
from conftest import assert_same_array, write_store
from rustytree import _rustytree
from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec
from zarr.codecs import ShardingCodec
from zarr.registry import register_codec


@dataclass(frozen=True)
class _Codec:
    is_fixed_size = True
    name = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _Codec:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "configuration": {}}

    def compute_encoded_size(self, n: int, spec: Any) -> int:
        return n


class FlipBytes(_Codec, BytesBytesCodec):
    """A compressor: every bit is inverted. Runs in a thread of its own, as
    the compressors of zarr-python do."""

    name = "demo-flip"

    def _flip(self, data: Any, spec: Any) -> Any:
        return spec.prototype.buffer.from_bytes((~np.frombuffer(data.to_bytes(), "u1")).tobytes())

    async def _decode_single(self, data: Any, spec: Any) -> Any:
        return await asyncio.to_thread(self._flip, data, spec)

    _encode_single = _decode_single


class AsInt16(_Codec, ArrayArrayCodec):
    """A filter that changes the dtype: `float32` stored as `int16` tenths."""

    name = "demo-int16"

    def resolve_metadata(self, spec: Any) -> Any:
        from zarr.core.dtype import Int16

        return replace(spec, dtype=Int16(), fill_value=np.int16(0))

    async def _decode_single(self, chunk: Any, spec: Any) -> Any:
        values = chunk.as_numpy_array().astype("f4") / np.float32(10)
        return spec.prototype.nd_buffer.from_numpy_array(values)

    async def _encode_single(self, chunk: Any, spec: Any) -> Any:
        values = np.round(chunk.as_numpy_array() * 10).astype("i2")
        return spec.prototype.nd_buffer.from_numpy_array(values)


class ColumnMajor(_Codec, ArrayBytesCodec):
    """A serializer: the elements in column-major order."""

    name = "demo-column-major"

    async def _decode_single(self, data: Any, spec: Any) -> Any:
        values = np.frombuffer(data.to_bytes(), spec.dtype.to_native_dtype())
        return spec.prototype.nd_buffer.from_numpy_array(values.reshape(spec.shape, order="F"))

    async def _encode_single(self, chunk: Any, spec: Any) -> Any:
        return spec.prototype.buffer.from_bytes(chunk.as_numpy_array().tobytes(order="F"))


CODECS = {codec.name: codec for codec in (FlipBytes, AsInt16, ColumnMajor)}
for _name, _class in CODECS.items():
    register_codec(_name, _class)


@pytest.fixture
def unregistered() -> Iterator[None]:
    """Hide the codecs of this module from zarr-python."""
    registries = zarr.registry._codec_registries
    hidden = {name: registries.pop(name) for name in CODECS}
    yield
    registries.update(hidden)


VALUES = (np.arange(47 * 11).reshape(47, 11) / 10).astype("f4")

_BYTES = [zarr.codecs.BytesCodec()]

CHAINS: dict[str, dict[str, Any]] = {
    "compressor": {"compressors": [FlipBytes()]},
    "filter": {"filters": [AsInt16()]},
    "serializer": {"serializer": ColumnMajor(), "compressors": None},
    "all": {
        "filters": [AsInt16()],
        "serializer": ColumnMajor(),
        "compressors": [zarr.codecs.GzipCodec(), FlipBytes()],
    },
    "in-shards": {"shards": (20, 8), "compressors": [FlipBytes()]},
    "filter-in-shards": {"shards": (20, 8), "filters": [AsInt16()]},
    "around-shards": {
        "chunks": (20, 8),
        "serializer": ShardingCodec(chunk_shape=(10, 4)),
        "compressors": [FlipBytes()],
    },
    "in-shard-index": {
        "chunks": (20, 8),
        "serializer": ShardingCodec(
            chunk_shape=(10, 4), index_codecs=[zarr.codecs.BytesCodec(), FlipBytes()]
        ),
        "compressors": None,
    },
    "in-shards-with-gzip-around": {
        "chunks": (20, 8),
        "serializer": ShardingCodec(chunk_shape=(10, 4), codecs=[*_BYTES, FlipBytes()]),
        "compressors": [zarr.codecs.GzipCodec()],
    },
    "in-shards-with-transpose-before": {
        "chunks": (20, 8),
        "filters": [zarr.codecs.TransposeCodec(order=(1, 0))],
        "serializer": ShardingCodec(chunk_shape=(4, 4), codecs=[*_BYTES, FlipBytes()]),
        "compressors": None,
    },
    "in-shard-index-with-gzip-around": {
        "chunks": (20, 8),
        "serializer": ShardingCodec(chunk_shape=(10, 4), index_codecs=[*_BYTES, FlipBytes()]),
        "compressors": [zarr.codecs.GzipCodec()],
    },
    "in-shards-of-shards": {
        "chunks": (20, 8),
        "serializer": ShardingCodec(
            chunk_shape=(10, 4),
            codecs=[ShardingCodec(chunk_shape=(5, 2), codecs=[*_BYTES, FlipBytes()])],
        ),
        "compressors": None,
    },
}


def _write(root: zarr.Group, **chain: Any) -> None:
    """``/plain/v`` with zarr-python's codecs, ``/custom/v`` with ``chain``."""
    for group, options in {"plain": {}, "custom": chain}.items():
        array = root.create_group(group).create_array(
            "v",
            shape=VALUES.shape,
            dtype=VALUES.dtype,
            fill_value=-1,
            dimension_names=("t", "x"),
            **{"chunks": (10, 4), **options},
        )
        array[:40] = VALUES[:40]  # the last chunks are left out


SELECTIONS: tuple[dict[str, Any], ...] = (
    {},
    {"t": -1},
    {"t": 3, "x": 5},
    {"t": slice(10, 20), "x": slice(4, 8)},
    {"t": slice(15, 45), "x": slice(2, 5)},
    {"t": slice(None, None, 7)},
    {"t": slice(None, None, -1)},
    {"t": [0, 39, 41, 12]},
    {"t": slice(0, 0)},
    {"t": xr.DataArray([1, 25, 46], dims="p"), "x": xr.DataArray([10, 0, 4], dims="p")},
)


@pytest.mark.parametrize("kind", ["vanilla", "icechunk"])
@pytest.mark.parametrize("chain", CHAINS)
def test_reads_as_with_the_zarr_engine(tmp_path: Path, chain: str, kind: str) -> None:
    source, store = write_store(kind, tmp_path, lambda root: _write(root, **CHAINS[chain]))
    options = {"mask_and_scale": False}
    expected = xr.open_datatree(store, engine="zarr", consolidated=False, **options)
    actual = xr.open_datatree(source, engine="rustytree", **options)
    assert set(actual.groups) == set(expected.groups)
    a, b = actual["custom/v"], expected["custom/v"]
    for selection in SELECTIONS:
        assert_same_array(a.isel(selection).values, b.isel(selection).values, str(selection))
    for key in ("chunks", "shards", "preferred_chunks", "compressors", "filters", "serializer"):
        assert a.encoding[key] == b.encoding[key], key
    np.testing.assert_array_equal(a[:40], VALUES[:40])


@pytest.mark.parametrize("chain", CHAINS)
def test_a_codec_nobody_has_fails_the_read_alone(
    tmp_path: Path, chain: str, unregistered: None
) -> None:
    """The tree opens, and every other array reads."""
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS[chain]))
    tree = xr.open_datatree(source, engine="rustytree")
    assert tree.groups == ("/", "/custom", "/plain")
    np.testing.assert_array_equal(tree["plain/v"][:40], VALUES[:40])
    array = tree["custom/v"]
    assert (array.shape, array.dtype, array.dims) == (VALUES.shape, VALUES.dtype, ("t", "x"))
    with pytest.raises(
        ValueError, match=r"array /custom/v: .*no decoder of its own.*UnknownCodecError.*demo-"
    ):
        _ = array[:10].values


def test_a_codec_marked_as_optional_is_not_skipped(tmp_path: Path) -> None:
    """zarrs skips an unknown codec with this mark; zarr-python applies it."""
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["compressor"]))
    path = Path(source) / "custom/v/zarr.json"
    metadata = json.loads(path.read_text())
    metadata["codecs"][-1]["must_understand"] = False
    path.write_text(json.dumps(metadata))
    array = xr.open_datatree(source, engine="rustytree")["custom/v"]
    np.testing.assert_array_equal(array[:40].values, VALUES[:40])


def test_a_codec_registered_after_a_failed_read(tmp_path: Path) -> None:
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["all"]))
    registries = zarr.registry._codec_registries
    hidden = {name: registries.pop(name) for name in CODECS}
    try:
        array = xr.open_datatree(source, engine="rustytree")["custom/v"]
        with pytest.raises(ValueError, match="UnknownCodecError"):
            _ = array[:10].values
    finally:
        registries.update(hidden)
    np.testing.assert_array_equal(array[:10].values, VALUES[:10])


def test_drop_variables(tmp_path: Path, unregistered: None) -> None:
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["compressor"]))
    tree = xr.open_datatree(source, engine="rustytree", drop_variables="v")
    assert tree.groups == ("/", "/custom", "/plain")
    assert not tree["custom"].data_vars


@pytest.mark.parametrize(
    "values",
    [
        np.array(["", "a", "é", "日本", "long " * 9], dtype="T"),
        np.array(["", "a", "é", "日本", "long"], dtype="<U4"),
        np.array([True, False, True, True, False]),
        np.array([1, -2, 300, 4, 5], dtype=">i2"),
        np.array([1.5, np.nan, -0.0, np.inf, 2], dtype="f8"),
    ],
    ids=["string", "fixed-string", "bool", "big-endian", "float64"],
)
def test_dtypes(tmp_path: Path, values: np.ndarray) -> None:
    def write(root: zarr.Group) -> None:
        for name in ("v", "x"):  # `x` is a coordinate, read at open
            root.create_array(
                name,
                shape=values.shape,
                chunks=(2,),
                dtype=values.dtype,
                compressors=[FlipBytes()],
                dimension_names=("x",),
            )[:] = values

    source, store = write_store("vanilla", tmp_path, write)
    options = {"mask_and_scale": False}
    expected = xr.open_dataset(store, engine="zarr", consolidated=False, **options)
    actual = xr.open_dataset(source, engine="rustytree", **options)
    for name in ("v", "x"):
        assert_same_array(actual[name].values, expected[name].values, name)
    assert_same_array(actual["v"][1:4].values, expected["v"][1:4].values, "part")


def test_a_scalar(tmp_path: Path) -> None:
    def write(root: zarr.Group) -> None:
        root.create_array("s", shape=(), dtype="i4", compressors=[FlipBytes()])[...] = 7

    source, _ = write_store("vanilla", tmp_path, write)
    assert xr.open_dataset(source, engine="rustytree")["s"].item() == 7


def test_read_in_a_running_event_loop(tmp_path: Path) -> None:
    """As in a Jupyter cell. One chunk, which is decoded on the reading
    thread, and several."""
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["all"]))
    array = xr.open_datatree(source, engine="rustytree")["custom/v"]

    async def cell() -> tuple[np.ndarray, np.ndarray]:
        return array[:10, :4].values, array[:40].values

    one, several = asyncio.run(cell())
    np.testing.assert_array_equal(one, VALUES[:10, :4])
    np.testing.assert_array_equal(several, VALUES[:40])


def test_part_of_a_shard_decodes_only_its_inner_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = write_store("icechunk", tmp_path, lambda root: _write(root, **CHAINS["in-shards"]))
    array = xr.open_datatree(source, engine="rustytree")["custom/v"]
    decoded = []
    decode = FlipBytes._decode_single

    async def counted(self: Any, data: Any, spec: Any) -> Any:
        decoded.append(len(data))
        return await decode(self, data, spec)

    monkeypatch.setattr(FlipBytes, "_decode_single", counted)
    np.testing.assert_array_equal(array[2:5, 1:3].values, VALUES[2:5, 1:3])
    assert decoded == [10 * 4 * 4]


def test_a_failing_codec_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["compressor"]))
    array = xr.open_datatree(source, engine="rustytree")["custom/v"]

    async def fail(self: Any, data: Any, spec: Any) -> Any:
        raise OSError("a damaged chunk")

    monkeypatch.setattr(FlipBytes, "_decode_single", fail)
    with pytest.raises(ValueError, match="array /custom/v: OSError: a damaged chunk"):
        _ = array[:20].values

    async def nothing(self: Any, data: Any, spec: Any) -> Any:
        return None

    # zarr-python reads the fill value where a codec returns nothing.
    monkeypatch.setattr(ColumnMajor, "_decode_single", nothing)
    source, _ = write_store("icechunk", tmp_path, lambda root: _write(root, **CHAINS["serializer"]))
    array = xr.open_datatree(source, engine="rustytree", mask_and_scale=False)["custom/v"]
    assert (array[:20].values == -1).all()


def test_a_wrong_shape_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["serializer"]))
    array = xr.open_datatree(source, engine="rustytree")["custom/v"]

    async def short(self: Any, data: Any, spec: Any) -> Any:
        return spec.prototype.nd_buffer.from_numpy_array(np.zeros((9, 4), "f4"))

    monkeypatch.setattr(ColumnMajor, "_decode_single", short)
    with pytest.raises(ValueError, match=r"shape \(9, 4\), expected \(10, 4\)"):
        _ = array[:10].values


def test_interrupt_of_a_one_chunk_read(tmp_path: Path) -> None:
    """Ctrl-C while the reading thread waits for zarr-python is a
    `KeyboardInterrupt`, not the `ValueError` of a failed decode."""
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["compressor"]))
    code = """
import signal, sys, threading, time
import xarray as xr
from test_python_codecs import FlipBytes

started = threading.Event()

def slow(self, data, spec):
    started.set()
    time.sleep(2)
    return data

FlipBytes._flip = slow
array = xr.open_datatree(sys.argv[1], engine="rustytree")["custom/v"]

def interrupt():
    started.wait()
    time.sleep(0.2)
    signal.raise_signal(signal.SIGINT)

threading.Thread(target=interrupt).start()
try:
    array[:10, :4].load()
except Exception as exc:
    print("Exception", exc)
except KeyboardInterrupt:
    print("KeyboardInterrupt")
"""
    child = subprocess.run(
        [sys.executable, "-c", code, source],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).parent,
    )
    assert child.stdout == "KeyboardInterrupt\n", child.stdout + child.stderr


def test_pickled_array(tmp_path: Path) -> None:
    repo_path, store = write_store(
        "icechunk", tmp_path, lambda root: _write(root, **CHAINS["in-shards"])
    )
    array = xr.open_datatree(store, engine="rustytree")["custom/v"]
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(array))[:40], VALUES[:40])


def test_codec_metadata_is_the_stores(tmp_path: Path) -> None:
    """Our stand-in for the codecs is in nothing Python sees."""
    for name, chain in CHAINS.items():
        path = tmp_path / name
        path.mkdir()
        source, _ = write_store("vanilla", path, lambda root, chain=chain: _write(root, **chain))
        (var,) = _rustytree.open_datatree(source, group="/custom")["/custom"]["vars"]
        stored = json.loads((Path(source) / "custom/v/zarr.json").read_text())["codecs"]
        given = json.loads(var["handle"].codec_metadata)["codecs"]
        assert "rustytree" not in var["sig"]
        assert [codec["name"] for codec in given] == [codec["name"] for codec in stored]
        if stored[0]["name"] == "sharding_indexed":
            for key in ("codecs", "index_codecs"):
                names = [
                    [c if isinstance(c, str) else c["name"] for c in side[0]["configuration"][key]]
                    for side in (given, stored)
                ]
                assert names[0] == names[1]


def test_without_zarr_python(tmp_path: Path) -> None:
    source, _ = write_store("vanilla", tmp_path, lambda root: _write(root, **CHAINS["compressor"]))
    code = """
import sys
sys.modules["zarr"] = None
import xarray as xr
from rustytree import RustytreeBackendEntrypoint
tree = xr.open_datatree(sys.argv[1], engine=RustytreeBackendEntrypoint)
assert tree["plain/v"][0, 1].item() == xr.DataArray(0.1).astype("f4").item()
try:
    tree["custom/v"].load()
except ValueError as exc:
    print(exc)
"""
    child = subprocess.run(
        [sys.executable, "-c", code, source], capture_output=True, text=True, timeout=120
    )
    assert child.returncode == 0, child.stderr
    assert "with the package zarr, which cannot be imported" in child.stdout
