"""The Zarr v3 data types beyond the plain numbers and strings: `float16`,
complex, numpy `datetime64` and `timedelta64` stored as such, fixed-length and
raw bytes, structured types and variable-length bytes. One array of them opens
with the rest of the tree, and reads what ``engine="zarr"`` reads.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import xarray as xr
import zarr

pytestmark = [
    # zarr-python warns that some of these data types have no specification.
    pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning"),
    pytest.mark.filterwarnings("ignore:Missing 'endian' for structured dtype:UserWarning"),
    pytest.mark.filterwarnings("ignore:The 'generic' unit for NumPy:DeprecationWarning"),
    pytest.mark.filterwarnings("ignore:`pandas.Index` does not support:FutureWarning"),
]

SHAPE = (9, 7)
CHUNKS = (4, 3)
COUNT = SHAPE[0] * SHAPE[1]
NUMBERS = np.arange(COUNT) * 1001 + 5

POINT = np.dtype([("x", "<f4"), ("y", "<i2")])
RECORD = np.dtype(
    [("id", "<i4"), ("name", "S3"), ("at", POINT), ("z", "<c8"), ("u", "<U2"), ("ok", "?")]
)


def _records() -> np.ndarray:
    out = np.zeros(COUNT, RECORD)
    out["id"] = NUMBERS
    out["name"] = [b"n%d" % (i % 90) for i in range(COUNT)]
    out["at"]["x"] = NUMBERS / 7
    out["at"]["y"] = -np.arange(COUNT)
    out["z"] = NUMBERS / 3 - 2j
    out["u"] = [chr(233 + i) for i in range(COUNT)]
    out["ok"] = np.arange(COUNT) % 2
    return out


def _times(dtype: str) -> np.ndarray:
    times = NUMBERS.astype(dtype)
    times.view("i8")[3] = np.iinfo("i8").min  # NaT
    return times


VALUES: dict[str, np.ndarray] = {
    "float16": np.where(NUMBERS % 5 == 0, np.nan, NUMBERS / 64).astype("f2"),
    "complex64": (NUMBERS / 7 + 1j * NUMBERS).astype("c8"),
    "complex128": NUMBERS / 7 - 1j * NUMBERS,
    "datetime64[ns]": _times("M8[ns]"),
    "datetime64[s]": _times("M8[s]"),
    "datetime64[D]": _times("M8[D]"),
    "datetime64[10m]": _times("M8[10m]"),
    "timedelta64[ms]": _times("m8[ms]"),
    "timedelta64": _times("m8"),
    "S1": np.array([b"%c" % (97 + i % 26) for i in range(COUNT)], "S1"),
    "S4": np.array([b"" if i == 2 else b"a%d" % i for i in range(COUNT)], "S4"),
    "S11": np.array([b"station %d" % i for i in range(COUNT)], "S11"),
    "V3": np.array([bytes([i, 0, 255 - i]) for i in range(COUNT)], "V3"),
    "V16": np.array([bytes(range(i, i + 16)) for i in range(COUNT)], "V16"),
    "struct": _records(),
}
VALUES = {name: values.reshape(SHAPE) for name, values in VALUES.items()}

#: Layouts of the stored array: `create_array` arguments.
LAYOUTS: dict[str, dict[str, Any]] = {
    "plain": {"compressors": None},
    "compressed": {},
    "big": {"serializer": zarr.codecs.BytesCodec(endian="big")},
    "sharded": {"chunks": (2, 3), "shards": (4, 6)},
    "transposed": {"filters": [zarr.codecs.TransposeCodec(order=(1, 0))]},
}


def _write(path: Path, values: np.ndarray, **options: Any) -> None:
    """`values`, without the chunks of its last rows, in a group beside one of
    plain numbers."""
    root = zarr.create_group(str(path), zarr_format=3)
    root.create_array("other", data=np.arange(3.0), dimension_names=["n"])
    array = root.create_array(
        "g/v",
        shape=values.shape,
        dtype=values.dtype,
        dimension_names=["y", "x"],
        **{"chunks": CHUNKS, **options},
    )
    array[:8] = values[:8]


def _open(path: Path, engine: str, **kwargs: Any) -> xr.DataTree:
    if engine == "zarr":
        kwargs["consolidated"] = False
    return xr.open_datatree(str(path), engine=engine, **kwargs)


def _assert_same(ours: xr.DataArray, theirs: xr.DataArray) -> None:
    assert ours.dtype == theirs.dtype
    assert ours.dims == theirs.dims
    got, expected = ours.values, theirs.values
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    # Bytes, so that NaN and NaT count as equal and padding is compared.
    assert got.tobytes() == expected.tobytes()


SELECTIONS: dict[str, dict[str, Any]] = {
    "whole": {},
    "chunk": {"y": slice(0, 4), "x": slice(0, 3)},
    "chunks": {"y": slice(4, 8), "x": slice(0, 6)},
    "cut": {"y": slice(1, 9), "x": slice(2, 5)},
    "stepped": {"y": slice(None, None, 3), "x": slice(None, None, -2)},
    "positions": {"y": [7, 0, 0, 3], "x": [1, 6]},
    "points": {"y": xr.DataArray([8, 2, 5], dims="p"), "x": xr.DataArray([0, 6, 3], dims="p")},
    "integer": {"y": 5, "x": 1},
    "empty": {"y": slice(3, 3)},
}


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", VALUES)
def test_reads_as_zarr(tmp_path: Path, name: str, layout: str) -> None:
    """Every kind of selection, over written and unwritten chunks."""
    values = VALUES[name]
    options = LAYOUTS[layout]
    _write(tmp_path, values, **options)
    if layout == "big" and values.dtype.kind in "SV" and name != "struct":
        # zarr-python leaves out the byte order of a dtype that has none.
        assert "big" not in (tmp_path / "g/v/zarr.json").read_text()
    ours, theirs = _open(tmp_path, "rustytree"), _open(tmp_path, "zarr")
    assert list(ours["g"].data_vars) == ["v"]
    np.testing.assert_array_equal(ours["other"].values, np.arange(3.0))
    for selection in SELECTIONS.values():
        if name == "S1":
            # xarray joins the characters along the last dimension.
            selection = {dim: at for dim, at in selection.items() if dim != "x"}
        _assert_same(ours["g/v"].isel(selection), theirs["g/v"].isel(selection))
    mine, other = ours["g/v"].encoding, theirs["g/v"].encoding
    assert mine.keys() == other.keys()
    assert repr(mine.pop("fill_value")) == repr(other.pop("fill_value"))
    assert mine.pop("source", None) == other.pop("source", None)
    assert mine == other


#: Half way between two `float16` once it is rounded to `float32`.
HALF_WAY = 0.0029459

FILL_VALUES: list[tuple[str, Any, Any]] = [
    ("f2", 0, HALF_WAY),
    ("f2", 0, -65519.999999999),
    ("f2", 0, 1e300),
    (np.dtype([("a", "<f2")]), (0,), {"a": HALF_WAY}),
    ("f2", -1.5, None),
    ("f2", np.nan, None),
    ("c8", 1.5 - 2j, None),
    ("c16", complex(np.nan, np.inf), None),
    ("M8[s]", np.datetime64("2024-02-29", "s"), None),
    ("m8[h]", np.timedelta64(-3, "h"), None),
    ("S4", b"ab", None),
    ("S4", b"abcd", None),
    ("V3", b"\x01\x00\x02", None),
    # The form of the specification's `r*` types.
    ("V3", b"\x00\x00\x00", [1, 0, 255]),
    (POINT, (1.5, -2), None),
    # A field left out takes the default of its own type.
    (np.dtype([("t", "<M8[s]"), ("n", "<i2"), ("s", "S2")]), (0, 1, b""), {"n": 7}),
    # Base64 of the bytes, as zarr-python wrote it before.
    (POINT, (0, 0), "AADAP/7/"),
]


@pytest.mark.parametrize(("dtype", "fill", "stored"), FILL_VALUES)
def test_fill_value(tmp_path: Path, dtype: Any, fill: Any, stored: Any) -> None:
    """Chunks that were never written."""
    dtype = np.dtype(dtype)
    root = zarr.create_group(str(tmp_path), zarr_format=3)
    if dtype.names:
        fill = np.array([fill], dtype)[0]
    root.create_array(
        "v", shape=(5,), chunks=(2,), dtype=dtype, fill_value=fill, dimension_names=["x"]
    )
    if stored is not None:
        path = tmp_path / "v/zarr.json"
        metadata = json.loads(path.read_text())
        path.write_text(json.dumps({**metadata, "fill_value": stored}))
    ours, theirs = _open(tmp_path, "rustytree")["v"], _open(tmp_path, "zarr")["v"]
    _assert_same(ours, theirs)
    _assert_same(ours[1:4], theirs[1:4])


@pytest.mark.parametrize("endian", ["little", "big"])
def test_legacy_structured(tmp_path: Path, endian: str) -> None:
    """The name and the fields zarr-python wrote for a structured type before
    it had a specification."""
    values = VALUES["struct"]
    _write(tmp_path, values, serializer=zarr.codecs.BytesCodec(endian=endian))
    path = tmp_path / "g/v/zarr.json"
    metadata = json.loads(path.read_text())
    fields = metadata["data_type"]["configuration"]["fields"]
    metadata["data_type"] = {
        "name": "structured",
        "configuration": {"fields": [[f["name"], f["data_type"]] for f in fields]},
    }
    path.write_text(json.dumps(metadata))
    _assert_same(_open(tmp_path, "rustytree")["g/v"], _open(tmp_path, "zarr")["g/v"])


@pytest.mark.parametrize("sharded", [False, True])
def test_variable_length_bytes(tmp_path: Path, sharded: bool) -> None:
    values = np.array([bytes([i]) * (i % 5) for i in range(COUNT)], object).reshape(SHAPE)
    root = zarr.create_group(str(tmp_path), zarr_format=3)
    options = LAYOUTS["sharded"] if sharded else {"chunks": CHUNKS}
    array = root.create_array(
        "v",
        shape=SHAPE,
        dtype=zarr.dtype.VariableLengthBytes(),
        dimension_names=["y", "x"],
        **options,
    )
    array[:8] = values[:8]
    ours, theirs = _open(tmp_path, "rustytree")["v"], _open(tmp_path, "zarr")["v"]
    assert ours.dtype == theirs.dtype == object
    for selection in SELECTIONS.values():
        got, expected = ours.isel(selection).values, theirs.isel(selection).values
        assert got.shape == expected.shape
        assert got.tolist() == expected.tolist()


@pytest.mark.parametrize("kwargs", [{}, {"lazy_indexes": True}])
@pytest.mark.parametrize(
    "name", ["float16", "datetime64[D]", "datetime64[ns]", "timedelta64[ms]", "S4"]
)
def test_dimension_coordinate(tmp_path: Path, name: str, kwargs: dict[str, Any]) -> None:
    """A coordinate of these types is indexed as ``engine="zarr"`` indexes it,
    in each of several groups of one layout."""
    labels = np.unique(VALUES[name][4:6].ravel())[:10]
    root = zarr.create_group(str(tmp_path), zarr_format=3)
    for group in "abc":
        root.create_array(f"{group}/t", data=labels, chunks=(4,), dimension_names=["t"])
        root.create_array(f"{group}/v", data=np.arange(10), dimension_names=["t"])
    ours, theirs = _open(tmp_path, "rustytree", **kwargs), _open(tmp_path, "zarr")
    for group in "abc":
        mine, other = ours[group].to_dataset(), theirs[group].to_dataset()
        assert int(mine.v.sel(t=labels[6])) == int(other.v.sel(t=labels[6])) == 6
        assert mine.indexes["t"].equals(other.indexes["t"])
        assert mine.indexes["t"].dtype == other.indexes["t"].dtype
        xr.testing.assert_identical(mine.drop_indexes("t").load(), other.drop_indexes("t").load())


def test_complex_fill_value_attribute(tmp_path: Path) -> None:
    """A complex `_FillValue` as xarray writes it masks the same elements."""
    values = np.array([1 + 1j, 2 - 2j, 3], "c8")
    ds = xr.Dataset({"v": ("x", values, {"_FillValue": np.complex64(2 - 2j)})})
    ds.to_zarr(str(tmp_path), zarr_format=3, consolidated=False)
    ours, theirs = _open(tmp_path, "rustytree")["v"], _open(tmp_path, "zarr")["v"]
    assert np.isnan(theirs.values[1])
    _assert_same(ours, theirs)
    assert ours.encoding["_FillValue"] == theirs.encoding["_FillValue"]


@pytest.mark.parametrize(
    "data_type",
    [
        {"name": "null_terminated_bytes", "configuration": {"length_bytes": 0}},
        {"name": "raw_bytes"},
        {"name": "raw_bytes", "configuration": {"length_bytes": 1 << 40}},
        {"name": "struct", "configuration": {"fields": []}},
        {"name": "struct", "configuration": {"fields": [{"name": "a"}]}},
        {"name": "struct", "configuration": {"fields": [{"name": "a", "data_type": "string"}]}},
    ],
)
def test_malformed_data_type(tmp_path: Path, data_type: dict[str, Any]) -> None:
    """Metadata that describes no dtype is an error that names the array."""
    _write(tmp_path, VALUES["V3"])
    path = tmp_path / "g/v/zarr.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "data_type": data_type}))
    with pytest.raises(RuntimeError, match=f"/g/v.*data type {data_type['name']}: "):
        _open(tmp_path, "rustytree")


@pytest.mark.parametrize("config", [{"offset": HALF_WAY}, {"scale": HALF_WAY}])
def test_scale_offset_rounds_once(tmp_path: Path, config: dict[str, float]) -> None:
    values = (np.arange(COUNT) / 1000).astype("f2").reshape(SHAPE)
    _write(tmp_path, values, filters=[zarr.codecs.ScaleOffset(**config)])
    # zarr-python writes the parameter as it is given.
    assert str(HALF_WAY) in (tmp_path / "g/v/zarr.json").read_text()
    _assert_same(_open(tmp_path, "rustytree")["g/v"], _open(tmp_path, "zarr")["g/v"])


@pytest.mark.filterwarnings("ignore:Numcodecs codecs are not in the Zarr")
@pytest.mark.parametrize("options", [{}, LAYOUTS["sharded"]], ids=["chunked", "sharded"])
@pytest.mark.parametrize("dtype", ["<f2", "<c8", "<c16"])
def test_fixedscaleoffset(tmp_path: Path, dtype: str, options: dict[str, Any]) -> None:
    """zarrs has no such filter for these types: zarr-python decodes it."""
    codec = zarr.codecs.numcodecs.FixedScaleOffset(offset=1, scale=10, dtype=dtype)
    _write(tmp_path, np.arange(COUNT).reshape(SHAPE).astype(dtype), filters=[codec], **options)
    ours, theirs = _open(tmp_path, "rustytree")["g/v"], _open(tmp_path, "zarr")["g/v"]
    for selection in SELECTIONS.values():
        _assert_same(ours.isel(selection), theirs.isel(selection))
