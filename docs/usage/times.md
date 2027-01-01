# CF times and encoding

CF times are decoded by xarray's own coders, as with `engine="zarr"`, with one difference.
By default, the dtype is inferred from metadata. So an open does not read an ordinary time
variable to find its dtype. A dimension coordinate is still read for its index;
[Lazy indexes](lazy.md#lazy-indexes-lazy_indexestrue) can defer that.

Where metadata cannot decide, xarray reads the first and last values at open. A value that
needs another dtype than the one inferred from metadata raises `ValueError` when it is
decoded.

Each variable's `encoding` holds what `engine="zarr"` reports. So `to_zarr` to a Zarr v3
store writes the source's codecs, fill values and shards ([exceptions](#encoding)).
`session` is as in [Getting started](../getting-started.md#open-a-store).

```python
tree = xr.open_datatree(session.store, engine="rustytree")
# To get xarray's default inference back, shown on one group: it reads the
# first and last values of each time variable at open.
ds = xr.open_dataset(
    session.store, engine="rustytree", group="/VCP-12/sweep_0",
    decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data"),
)
```

## CF time decoding

CF times are decoded by xarray's own coders, as with `engine="zarr"`, with
one difference in the default. Where you ask for default time decoding
(`decode_times` not given, `True`, or `None` on `xr.open_*`), rustytree
passes xarray `xr.coders.CFDatetimeCoder(infer_dtype="metadata")`. xarray's
default is `CFDatetimeCoder()` (`infer_dtype="data"`).

With `"metadata"`, xarray infers each CF time variable's decoded dtype from
its `units`, `calendar`, `use_cftime` and `time_unit`. It does not read the
variable's first and last values. So an open reads no chunk of an ordinary
time variable. With xarray's default, on a remote tree with hundreds of time
variables, those reads would be most of an open's time. This is why rustytree needs xarray
2026.12.0 or later, the first release with `infer_dtype`.

### What rustytree passes to xarray

What rustytree passes to xarray for each form of `decode_times`:

| `decode_times` | Passed to xarray |
|---|---|
| not given, `True`, or `None` (which `xr.open_*` turns into the default) | `CFDatetimeCoder(use_cftime=use_cftime, infer_dtype="metadata")` and `use_cftime=None`; a `decode_timedelta` left unset becomes `CFTimedeltaCoder()` |
| `False`, or `decode_cf=False` | unchanged: no time decoding |
| a `CFDatetimeCoder` you made | unchanged, its `infer_dtype` included (`"data"` unless you set it) |
| a per-variable mapping (`{"time": True, ...}`) | each variable's entry by the rows above, with `use_cftime` and `decode_timedelta` taken per variable too and the default for a variable the mapping does not name; an empty mapping (`{}`) too, so every variable gets the default; as xarray does for an empty mapping, a bounds variable then does not take its time variable's `units` |

- `use_cftime=` on its own, which xarray deprecates in favour of
  `CFDatetimeCoder(use_cftime=...)`, goes into the coder. xarray's
  `FutureWarning` about it, with the same text, is issued once per
  `open_dataset` or `open_datatree` call, at your line.

  This differs from `engine="zarr"` on purpose. xarray issues it once for
  every variable it decodes, time or not. So under an "always" filter,
  `engine="zarr"` gives one per variable where rustytree gives one per open.

  rustytree decides the warning from the arguments, before reading the
  store. So it also warns in the following cases, where xarray decodes no
  variable with the keyword and stays silent:

  - an empty group;
  - every variable dropped;
  - a `use_cftime` mapping naming no variable of the opened group;
  - an open that then fails.

  With a warning filter that turns `FutureWarning` into an error, an open in
  any of these cases raises. An open that decodes a CF time variable prints
  the warning again when the same line opens again.
- `CFTimedeltaCoder()` is what xarray uses beside `decode_times=True`.
  Beside a `CFDatetimeCoder` xarray would decode timedeltas at the coder's
  `time_unit` (`ns`) instead. So, with `CFTimedeltaCoder()`, a timedelta
  stored with a `dtype` attribute such as `"timedelta64[s]"` stays
  `timedelta64[s]`, as on a default `engine="zarr"` open. (`engine="zarr"`
  given `decode_times=CFDatetimeCoder(infer_dtype="metadata")` alone gives
  `timedelta64[ns]` there.)
- To get xarray's default inference back, pass
  `decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, with any
  `use_cftime` and `time_unit` you need inside it. There is no other
  switch. A coder you pass is used as given, so
  `CFDatetimeCoder(time_unit="s")` reads the first and last values of each
  time variable at open; add `infer_dtype="metadata"` to avoid that.

### Edge cases

**Where metadata cannot decide**, xarray reads the first and last values,
as with `"data"`. Metadata cannot decide in the following cases:

- with `use_cftime` unset and a standard calendar, when dates near the
  reference date need cftime (a reference date `datetime64[ns]` cannot hold,
  such as `days since 0001-01-01`, or one before 1582-10-15);
- when decoding dates near the reference date fails (`days since 2262-04-11`,
  whose next day is past `datetime64[ns]`).

Such a variable is read at open, also with `lazy_indexes=True`.

A zero-length variable of this kind has no values to read. So, with cftime
installed, xarray's decode raises `ValueError` ("unable to decode time units
... with 'the default calendar'") at open, on a lazy open too. The open of
the whole tree then fails, as on `engine="zarr"`. An example is an array
created empty to be appended to, with `days since 0001-01-01`. Pass
`decode_times=xr.coders.CFDatetimeCoder(use_cftime=True,
infer_dtype="metadata")`, which decodes every CF time variable to cftime
dates, or `decode_times=False`.

**Values that need another dtype** than the one inferred raise
`ValueError` when they are decoded. The message is `time values with units
'days since 2000-01-01' decode to object, not to datetime64[ns] as inferred
from metadata. Open the dataset with
decode_times=CFDatetimeCoder(infer_dtype='data'), ...`. The following values
need another dtype:

- a date that does not fit `datetime64[ns]` after a reference date that
  does. An example is `days since 2000-01-01` with a value of 400000, a date
  in 3095, which xarray's default inference decodes to cftime dates;
- with a coarser `time_unit` and `infer_dtype="metadata"` in a coder you
  pass, float values with fractions finer than it.

A dimension coordinate is decoded when a default open builds its index, so
the open raises. With `lazy_indexes=True`, and for every other variable, the
first read raises. Open such data with
`decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, or with
`use_cftime=True` or a coarser `time_unit` in the coder.

**Warnings for an ambiguous reference date.** Take a reference date such as
`days since 1-1-1`. xarray reads it as year 1 and warns about it
(`SerializationWarning: Ambiguous reference date string`). Under Python's
default warning filters, you see that warning several times per time
variable. It comes from the following steps:

- xarray's metadata inference;
- the read of the first and last values that follows, as metadata cannot
  decide such a reference date;
- for a time variable that is a dimension coordinate, once more when its
  index is built.

Between them, xarray's time decoding enters `warnings.catch_warnings()`.
That resets Python's once-per-location record, so the warnings are not
deduplicated. Expect two to three per time variable, 80 to 120 on a tree
with 40 of them.

`engine="zarr"` given
`decode_times=CFDatetimeCoder(infer_dtype="metadata")` prints about the
same; rustytree does not filter xarray's warnings. With
`decode_times=xr.coders.CFDatetimeCoder(infer_dtype="data")`, xarray's
default inference, an open prints about one per dimension coordinate, and
reads the first and last values of every CF time variable at open. Writing
the reference date in full (`days since 0001-01-01`) avoids this warning.

A second warning of xarray's repeats the same way when the dates
themselves need cftime (dates in year 1, say). This is so with the reference
date written in full or not. The warning is `SerializationWarning: Unable to
decode time axis into full numpy.datetime64 objects, continuing using
cftime.datetime objects instead`. You see it once or twice per time
variable. Dates that fit `datetime64[ns]` after such a reference date give no such warning.

**Groups of one layout.** An `open_datatree` of more than one group runs
xarray's decode once per group layout and replays it for the other groups of
that layout (see [Decode plans](../architecture/decode-plans.md)). One layout means
the same variable names, dtypes, dimension names and attributes. The tree is the
same.

A warning xarray issues from its CF decode of a group (not while it decodes
values) is then issued for the first group of each such layout only. So with
a reference date metadata can decide, the open warns once per layout instead
of once per group, and each read still warns. An example is
`days since 1-1-1` with
`CFDatetimeCoder(time_unit="s", infer_dtype="metadata")`.

A layout whose time dtype xarray reads from values is decoded group by group,
so the warnings described above for default decoding are unchanged. This
covers the cases above where metadata cannot decide, and a coder with
`infer_dtype="data"`. Warnings issued when a variable or a group Dataset is
constructed (such as xarray's "Duplicate dimension names") still come for
every group (see [Decode plans](../architecture/decode-plans.md)).

## Encoding

Each variable's `encoding` holds what `engine="zarr"` reports for it. So
`to_zarr` to a Zarr v3 store writes the source's codecs, fill values and
shards (for a Zarr v2 store, see *Writing* below). `encoding` holds the
following keys:

- `chunks` and `preferred_chunks`; `dtype` for a variable-length string;
  and the CF keys xarray's decoding moves there (`_FillValue`,
  `scale_factor`, `add_offset`, `units`, `calendar`, `dtype`).
- `compressors`, `filters`, `serializer`, `shards` and `fill_value`, as
  zarr-python's own objects (for example `(ZstdCodec(level=3,
  checksum=True),)`, `BytesCodec(endian='little')`, `np.float32(nan)`), equal
  to those of `engine="zarr"`.
- For a sharded array, `chunks` is the inner chunk shape and `shards` the
  shard shape, as with `engine="zarr"`.  `preferred_chunks` stays the shard shape, so
  `chunks={}` gives one dask chunk per shard, as
  `engine="zarr"` does.

**Writing.** With these keys a write behaves as it does after an
`engine="zarr"` open, in the following cases too (measured with xarray
2026.12 and zarr-python 3.4.2):

- `to_zarr(..., zarr_format=2)`, of a Dataset or a DataTree, raises
  `ValueError`, because Zarr v2 arrays cannot take v3 codecs. The message is,
  for example, ``Zarr format 2 arrays do not support `serializer` `` or, for
  a sharded array, ``Zarr format 2 arrays can only be created with
  `shard_shape` set to `None` ``. `to_zarr(..., mode="a")` raises it too when
  it adds a new variable to an existing Zarr v2 store. Drop the encoding
  first: `ds.drop_encoding()` for a Dataset, and for a DataTree
  `tree.map_over_datasets(lambda ds: ds.drop_encoding())`, which drops it on
  every node. (To keep the other keys, remove `compressors`, `filters`,
  `serializer`, `shards` and `fill_value` from each variable's `encoding`
  instead.)
- An `encoding=` argument of `to_zarr` replaces the whole encoding of each
  variable it names, as xarray always does. So those variables are written
  with the keys given there and xarray's defaults for the rest; every other
  variable is written with its source's codecs.
- `to_zarr` with `append_dim`, or `region`, onto an existing store keeps
  writing with the codecs that store already has.
- `to_netcdf` (`netcdf4`, `h5netcdf` and `scipy` engines) ignores the five
  keys and the sharded `chunks`: the files are the same as
  after an `engine="zarr"` open.

### Edge cases: rectilinear grids and keys that cannot be described

- For an array whose chunk grid is not regular (a `rectilinear` grid,
  whose chunks along a dimension have different sizes), `chunks`,
  `preferred_chunks` and `shards` give per dimension one of the following:

  - an `int` where the chunks are regular in effect (all of one size but a
    last one no larger, such as `[4, 4, 2]`);
  - the tuple of the chunk sizes where they are not (`(4, 3, 1, 1, 1)`).

  This is as `engine="zarr"` does, so `chunks={}` gives one dask chunk per
  stored chunk (shard).

  xarray cannot write a rectilinear grid yet: `to_zarr` of such a variable
  raises xarray's `TypeError`, as from `engine="zarr"`. To write it with a
  regular grid:

  - drop its `chunks` (and `shards`) from `encoding`;
  - if it was opened with dask chunks (`chunks={}` gives the stored, uneven
    ones), also rechunk it first, to chunks of one size but a last one no
    larger.

  An example of such a rechunk is `ds.chunk({"t": 4})`. xarray's `ValueError`
  "Zarr requires uniform chunk sizes except for final chunk" says so too.

  The codec keys are given for these arrays whatever the zarr config;
  `engine="zarr"` opens them only under
  `zarr.config.set({"array.rectilinear_chunks": True})`. A grid that declares
  more than 33,554,432 chunks along its axes together is refused with
  `ValueError`. So is an open whose arrays on such grids declare more than
  that together (see [Errors](errors.md#errors)).

The five keys come from zarr-python, which rustytree imports at the first
open that has an array, unless the process has imported it already (importing
`icechunk` does). zarr-python parses each distinct codec setup it can describe
once per process, whatever the shape and chunks of the arrays that share it.
Sharded arrays on a `regular` grid share it only with the same
shard shape. The variables share the resulting objects.

The five keys are left out, with no warning, in the following cases, where
they cannot be described:

- zarr-python is not installed (it is not a dependency of rustytree; xarray
  needs it for `to_zarr` anyway);
- importing zarr-python fails although it is installed, for example because
  another thread is importing part of it at that moment. No variable of that
  open has the keys; the next open tries again;
- zarr-python cannot parse an array's codecs, for example `packbits`, which
  rustytree reads and zarr-python does not know (`engine="zarr"` cannot open
  such an array at all). Such a setup is tried once more at each open.

The open succeeds and reads work in all these cases. `to_zarr` then writes that
variable with xarray's defaults, unless you set its `encoding` yourself. A
Dataset or DataTree that holds the codec objects pickles like one opened
with `engine="zarr"`: unpickling it needs zarr-python.
