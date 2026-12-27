# Lazy reads and indexes

Variables come back lazy: chunks are not fetched until xarray asks for them, except that
1-D self-named dimension coordinates are read at open. Pass `lazy_indexes=True` to read
those on first use instead. On most large trees that opens much faster, and passing
`create_default_indexes=False` with it saves a little more. Two kinds of store are
exceptions, where one or both keywords do harm:
[check them first](#two-kinds-of-store-to-check-first).

With or without `lazy_indexes=True`, a time variable is read at open in two cases:

- metadata cannot decide its dtype;
- a `CFDatetimeCoder` you pass infers the dtype from the values.

See [CF time decoding](times.md#cf-time-decoding). `session` is as in
[Getting started](../getting-started.md#open-a-store).

```python
tree = xr.open_datatree(session.store, engine="rustytree",
                        lazy_indexes=True, create_default_indexes=False)
```

## Lazy reads

Variables come back as `LazilyIndexedArray(RustyBackendArray)`. Chunks are not fetched
until xarray asks for them (e.g. `ds.foo.values`, `ds.compute()`, indexing, dask
scheduling).

The exception: 1-D self-named dim coords are **eagerly** fetched during the walk (the
eager-fetch step). This keeps xarray's `_maybe_create_default_indexes` from fanning out
N serial chunk reads on open. With `lazy_indexes=True` (below) the coordinates skip that
step and are not read at open. On a tree open, the exception is a child group's own copy
of an ancestor's coordinate (see below).

A variable named in `drop_variables` is never fetched. Neither is any variable of a group
that `group_filter` leaves out. (On Python 3.12 a few `group_filter` patterns differ: see
the edge cases below.)

**What a read fetches.** A read fetches only the chunks that hold a selected element, and
allocates only the result.

- A slice reads the chunks it overlaps.
- A stepped slice (`isel(t=slice(None, None, 24))`, `thin`) and a list of positions
  (`isel(t=[0, 63])`, a boolean mask, `.sel` with a list of labels) read only the chunks
  that hold a selected position. They do not read the chunks between them.
- Lists on several dimensions select every combination of their positions, as
  `engine="zarr"` does.
- Of a sharded array whose only codec is `sharding_indexed`, a read of part of a shard
  reads the shard's index first. It then reads only the inner chunks that hold a selected
  position, nearby ones joined into one request, as zarr-python does.
- A shard with a selected position in every inner chunk is read whole, with one request.
- A pointwise selection (`isel(t=xr.Variable("p", [1, 20]), y=xr.Variable("p", [0, 15]))`,
  `.sel(..., method="nearest")` with `DataArray` indexers, indexers of two or more
  dimensions) reads only the chunks that hold a point. Of a sharded array, it reads only
  the inner chunks that hold one. It does this as zarr-python's `vindex` does, and
  allocates an output of the points alone.
- An indexer that shares no dimension with another one (a list on one dimension, a slice,
  a scalar) is read as above, along its own dimension.

On a `chunks=` open, with either engine, dask reads a list or pointwise selection by
reading each dask chunk that holds a selected position whole, one backend read each. It
then picks the positions from it. The dask chunks between are not read.

Variable-length string variables (Zarr v3 `string`) are declared as numpy 2's
`StringDType`, with `encoding["dtype"]` set to it. `engine="zarr"` declares them the same
way on xarray 2026.9. They stay lazy: no chunk of one is read at open, whether or not
`cftime` is installed. The exception is a self-named 1-D one on a default open, whose
index needs its values. Reads return `StringDType` arrays.

### Edge cases: `drop_variables` and `group_filter`

A one-shot iterable (a generator, `iter(list)`, `map`) given as `drop_variables` drops its
names in every group of a tree open. This is unlike `engine="zarr"`, which drops them only
in the first group.

The walk decides which groups `group_filter` keeps as `PurePosixPath.match` does on
Python 3.14. Python 3.12 matches a few relative patterns differently, for example one with
`**` or one whose first segment is a character class. There:

- a group that the filter leaves out can still have its coordinates fetched;
- a group that Python 3.12's filter keeps but the walk's matcher does not (for example
  `/sweep_0` for `**/sweep_0`) is not pre-fetched by the walk, so xarray reads its
  coordinates at open.

## Lazy indexes (`lazy_indexes=True`)

By default every dimension coordinate is read at open and indexed with a `PandasIndex`.
On a large tree (hundreds of groups) that is most of the open time, although a session
usually selects on one or two coordinates.

`lazy_indexes=True` opens without reading the dimension coordinates. There are two
exceptions on a tree open, both below:

- a child group's own copy of an ancestor's coordinate, which can make the open much slower
  than a default one;
- with the default `create_default_indexes=True`, a shadowed coordinate.

This covers string coordinates too. A vlen string coordinate stays lazy like a numeric one.
It reports `StringDType` before and after its read, as `engine="zarr"` and a default open
do, with or without `chunks`. Fixed-width (`<U`) string coordinates stay lazy too.

Here `session` is the icechunk session of the public KLOT store, as in
[Getting started](../getting-started.md#open-a-store):

```python
import xarray as xr
import rustytree

tree = xr.open_datatree(session.store, engine="rustytree", lazy_indexes=True)
ds = xr.open_dataset(session.store, engine="rustytree",
                     group="/VCP-12/sweep_0", lazy_indexes=True)

ds.xindexes["azimuth"]                   # <LazyIndex 'azimuth' (not loaded)>
ds.sel(azimuth=90.0, method="nearest")   # reads azimuth, once
```

The keyword works on:

- `xr.open_datatree` (including a literal `group=` subtree open);
- `xr.open_groups`;
- `xr.open_dataset`.

The default is `lazy_indexes=False`.

Each dimension coordinate gets a `rustytree.LazyIndex`. The coordinate is read, once, the
first time an operation needs real labels:

- `.sel`, alignment and `concat`;
- `ds.indexes`;
- `ds["x"].values`;
- using the labels of a selection of it.

The `PandasIndex` that the `LazyIndex` stands for is built from that read when an index
operation first needs it (`.sel`, alignment, `concat`, `ds.indexes`;
`LazyIndex.materialize()`). It is reused from then on. So `LazyIndex.loaded` says whether
that index was built, not whether the coordinate was read. After `ds["x"].values` alone it
is still `False`, and building the index later reads nothing more.

These read nothing:

- opening, apart from the two exceptions above;
- `repr` (text and HTML), `sizes` and `nbytes`;
- `.isel` (except a dask indexer, below);
- `copy` (shallow and deep);
- `chunk()` and `open_dataset(chunks={})`;
- pickling;
- renames that leave the coordinate alone.

The coordinate read once is shared by the Dataset, its copies, the index, every node that
inherits it and every selection of it. A coordinate inherited through the tree is one
`LazyIndex` shared by the parent and every child, so it is read once.

A few operations need the labels themselves and so read the coordinate (once; later
operations reuse that read):

- `ds.equals(other)` and `Variable.equals` compare them;
- `dask.base.tokenize(ds)` hashes them;
- `ds.load()`, `ds.compute()` and `xr.load_dataset(...)` read them, so the loaded result
  does not depend on the store.

### Two kinds of store to check first

**Child groups with their own copy of an ancestor's dimension coordinate.** A store written
group by group with `ds.to_zarr(group=...)` can have them. On such a store
`lazy_indexes=True` can be much slower than a default open, with or without
`create_default_indexes=False`. The copies are read at open, one at a time, where a default
open reads all coordinates in parallel. The time grows with the number of child groups:

| Child groups with their own copy | Default open | `lazy_indexes=True` | Both keywords |
| --- | --- | --- | --- |
| 8 | 0.21 s | 0.63 s | 0.62 s |
| 16 | 0.28 s | 1.12 s | 1.11 s |
| 32 | 0.37 s | 2.12 s | 2.10 s |

With the coordinate stored once, in the parent, 32 child groups open in 0.30 s, 0.10 s and
0.09 s. If your store may have such copies, time both opens and keep the faster one.
[Measurements](#child-groups-with-their-own-copy-of-a-coordinate) says how these were taken.

**A group with a variable named like an ancestor's dimension coordinate, on other
dimensions.** The ancestor's coordinate is then *shadowed*. Keep the default
`create_default_indexes=True` for such a store. With `create_default_indexes=False` the
groups below the ancestor have no labels for that dimension. There, `.sel` by that name
with integers (one, a list or a slice of them) selects by position, without an error, so it
can return the wrong values.

For example, the root has `time = [30, 20, 10, 2]`, the group `/c` has its own variable
`time` on a dimension `n`, and `/c/g` has `w = [0, 100, 200, 300]` on `time`:

| Open | `tree["/c/g"].to_dataset().sel(time=2)["w"]` |
| --- | --- |
| `lazy_indexes=True` | 300, the value at the label 2 |
| `lazy_indexes=True, create_default_indexes=False` | 200, the value at position 2 |

A single integer that is not a valid position raises `IndexError`, and a float or a
`datetime64` raises `TypeError`. This is xarray's behaviour: `engine="zarr"` gives the same two results with and
without the keyword. [Details](#details-what-is-read-and-when) says what else happens to a shadowed coordinate.

### Pass `create_default_indexes=False` with it

`create_default_indexes` is an xarray keyword of `xr.open_datatree`, `xr.open_groups` and
`xr.open_dataset` (default `True`).
After the backend returns, xarray goes over every group. It gives each 1-D dimension
coordinate that has no index yet a default `PandasIndex`.

With `lazy_indexes=True` the backend has already given every such coordinate its
`LazyIndex`, except a shadowed one. So on a store without shadowed coordinates that pass
has nothing to index. It still costs time, because xarray rebuilds every group, and the
tree, to run it. This skips it (`session` as in
[Getting started](../getting-started.md#open-a-store)):

```python
tree = xr.open_datatree(session.store, engine="rustytree",
                        lazy_indexes=True, create_default_indexes=False)
```

Without shadowed coordinates, the tree has a `LazyIndex` on the same coordinates, the same
inherited coordinates and the same variables, and `.sel` gives the same results. One thing
can differ: the order of the dimensions of the root, on a `group=` open that merges the
ancestors' variables onto it (`include_ancestor_coords=True`, the default). It shows in
`tree.sizes`, in the `repr` of the tree, and in `tree.to_dataset(inherit=False)`, where the
index levels of `to_dataframe()` follow it. The values and the indexes are the same.

The open times with and without the keyword are under
[Measurements](#measurements).

:::{warning}
Do not pass it without `lazy_indexes=True` unless you want no indexes at all. On a default
open:

- it leaves every dimension coordinate without an index: `ds.xindexes` is empty;
- a child group does not inherit its ancestors' coordinates, because a DataTree inherits
  only indexed coordinates (in a tree shaped like KLOT, a sweep then has no `vcp_time`
  coordinate);
- it does not save the reads either: a default open still reads every dimension coordinate
  at open, for the indexes it then does not build.
:::

### Changing labels and combining objects

**Read-only coordinates.** A lazily indexed coordinate is a real `xarray.IndexVariable`,
as on a default open, so it is read-only by xarray's own rules:

- `ds["x"][0] = v` raises `TypeError`;
- `ds["x"].values[0] = v` (under pandas >= 3, see below), `ds["x"].values = new` and
  `ds["x"].data = new` raise `ValueError`.

This holds before and after the read, on the Dataset, its copies, a slice of it and every
node that inherits the coordinate. The coordinate is never turned into a dask array
(`Dataset.chunk`, `open_dataset(chunks=...)`).

To change the labels, do one of these:

- assign new ones with `assign_coords`, for example
  `ds.assign_coords(x=ds["x"].values * 2)` (the new coordinate gets a `PandasIndex`);
- convert with `rustytree.to_pandas_indexes(ds)`, after which the coordinates behave
  exactly as on a default open.

Read-only labels (`ds["x"].values[0] = v` raising `ValueError`) are pandas >= 3 behaviour,
as in xarray itself: pandas 3 makes index arrays read-only. Under pandas 2 a write into
`.values` of an index coordinate is accepted on every engine (`engine="zarr"`, a default
open and a lazy one). It changes the labels in place. A write through a copy (deep ones
included), a slice or a node that inherits the coordinate changes the original Dataset's
labels and index too.

There is one difference from a default open under pandas 2. It appears after such a write
through a deep copy (`ds.copy(deep=True)` or `copy.deepcopy(ds)`). On a lazy open, the
copy's own index (`copy.xindexes["x"]`) shows the written label. On a default open and on
`engine="zarr"` it keeps the original label.

Converting with `rustytree.to_pandas_indexes(ds)` first, or running pandas 3, avoids it.
The other refusals above hold under pandas 2 as well.

**Limitation.** xarray groups indexes for alignment by their exact type. A
`LazyIndex`-indexed object aligns with a `PandasIndex`-indexed one (for example a default
open, or a Dataset built in memory) only when the labels are equal. When a join is needed
xarray raises `AlignmentError: conflicting indexes`. For the same reason
`Dataset.identical` is `False` against a default open, while `Dataset.equals` is `True`.
Objects derived from one lazy open (slices, selections, arithmetic results) all keep
`LazyIndex`, so they align and concat with each other.

The same rule catches two more operations:

- `Dataset.reindex` and `DataArray.reindex` to labels that differ from the current ones
  (a subset, new labels, `method="nearest"`, `fill_value`) raise
  `AlignmentError: conflicting indexes`. This happens even on a single lazily indexed
  object, because xarray builds a `PandasIndex` from the new labels. So does
  `reindex_like` against a `PandasIndex`-indexed object. Reindexing to the current labels,
  or `reindex_like` against an object from the same lazy open, works.
- `xr.concat` along the indexed dimension works when a lazily indexed
  object comes first (the result keeps a `LazyIndex`), but raises
  `AttributeError: 'LazyIndex' object has no attribute 'dim'` when a
  `PandasIndex`-indexed object comes first.

To combine with objects indexed elsewhere, or to reindex to new labels,
convert first:

```python
ds = rustytree.to_pandas_indexes(ds)  # reads every lazily indexed coordinate
```

`to_pandas_indexes` replaces every `LazyIndex` of a Dataset with its
`PandasIndex` and returns the Dataset unchanged when there is none.

### Details: what is read, and when

**Selections follow one rule.** A positional selection taken before the read
(`ds.isel(x=slice(1, 3))`, `ds.isel(x=[3, 0])`, `ds.isel(x=2)`, `ds.thin(x=2)`,
`ds["x"][::-1]`, a multi-dimensional key, and a selection of a selection) reads nothing at
the selection. It never reads its own range. Instead, it remembers the coordinate and the
positions it selects.

When its labels are first needed, the whole coordinate is read, once. This is the same read
that the coordinate and every other selection of it share. The selection is then taken from
those labels in memory, as a default open selects from its in-memory index. Using the
coordinate or another selection afterwards reads nothing more, in either order.

So after the read the values, dtype, index type and `.sel` results of the coordinate and of
every selection of it are a default open's, for every dtype and decoding option. A slice
that keeps every label (which xarray takes internally in `rolling` and `cumulative`) is the
coordinate itself.

The cost: the first use of a slice of an unread coordinate reads the whole coordinate
(once), not only the selected range. Coordinates are 1-D, and a default open reads every
one of them at open.

The one key that reads the coordinate at the selection is a dask (or other non-numpy) array
indexer, for example on an `open_dataset(chunks={})` open. The positions it selects are
known only by computing it, and a default open computes it against its in-memory labels.
This key reads the whole coordinate (the shared read) and selects in memory. The index it
keeps, if any, is built from that read.

Every other key reads nothing at the selection. An out-of-range integer raises
`IndexError` at the selection, as on a default open, without a read.

A selection that keeps no label reads nothing, whatever its kind:

- an empty slice of any step (such as `ds.isel(x=slice(1, 3, -1))`);
- an empty list;
- an all-`False` mask;
- any other array of size 0 of any number of dimensions (such as
  `xr.Variable(("a", "b"), np.zeros((0, 2), int))`), including a dask array whose shape
  is known.

A dask indexer of unknown (NaN) length, such as the result of boolean indexing a dask
array, still reads, since whether it is empty is known only by computing it.

**The dtype before the read.** Until the coordinate is read, it and its selections report
the dtype CF decoding declared at open (see
[CF time decoding](times.md#cf-time-decoding)). An empty selection used before the read is
built from that dtype:

- an empty `CFTimeIndex` for a coordinate declared to decode to cftime dates (a
  non-standard calendar such as `noleap` or `360_day`, `use_cftime=True`, or dates that
  need cftime);
- an empty `DatetimeIndex` for one declared `datetime64`.

Once the coordinate is read, everything reports the read labels, an empty selection taken
before the read (and its index) included.

For most coordinates the declared dtype is a default open's dtype. It differs where xarray
decides the decoded dtype from more stored values than were read at open:

- A CF datetime whose dtype xarray inferred from its first and last values, when a value
  between them needs another dtype. Such a value is a date that needs cftime in a standard
  calendar, or a fraction finer than `time_unit`. xarray infers this way with a
  `CFDatetimeCoder` you pass (its `infer_dtype` is `"data"` unless you set it), or where
  metadata cannot decide. For example, take float values `[0, 1.5, 2, 3]` with
  `units="seconds since 2000-01-01"` and
  `decode_times=xr.coders.CFDatetimeCoder(time_unit="s")`. They report `datetime64[s]`
  before the read, where a default open reports `datetime64[ms]`.
- A CF timedelta decoded with a `time_unit` coarser than its values need. For example,
  take `units="seconds"`, float values `[0, 1, 2, 3.5]` and
  `decode_timedelta=xr.coders.CFTimedeltaCoder(time_unit="s")`, with
  `decode_via_units=True` or a `dtype` attribute such as `timedelta64[s]`. It reports
  `timedelta64[s]` before the read and `timedelta64[ms]` after it.

With default time decoding a CF datetime's dtype is inferred from metadata. Values that need
another dtype raise `ValueError` at the read instead of reporting it (see
[CF time decoding](times.md#cf-time-decoding)).

**Decoding that fails.** A coordinate can fail to decode at open on a default open: dates
that need cftime where cftime is not installed, or with `use_cftime=False`. Such a
coordinate opens lazily wherever the declared dtype does not need the values, as for
`days since 2000-01-01` with a date in 3095. The lazy open then raises the default open's
exception at the first operation that reads the coordinate, the use of any selection of it
included. That exception is:

- `ImportError` without cftime;
- `OutOfBoundsTimedelta` with `use_cftime=False`;
- the `ValueError` above with cftime installed and default time decoding.

In the other cases that need cftime where it is not installed (a non-standard calendar
such as `noleap`, or a reference date `datetime64` cannot hold), deciding the dtype itself
needs cftime. So the lazy open fails at open with the default open's exception.

On a tree open, only coordinates stored once, at the level the children inherit from, stay
unread at open. A child group may store its own copy of an ancestor's dimension coordinate
(for example a store written group by group with `ds.to_zarr(group=...)` from Datasets that
each carry it). Both copies are then read at open. This is because `DataTree` checks that
the child's coordinate matches its parent's, which compares two different `LazyIndex`
objects by value. Those reads go one at a time through the lazy backend, where the default
open pre-fetches the coordinates during the walk. So such an open can be much slower than a
default one: see [the measured times](#two-kinds-of-store-to-check-first).

A literal `group=` subtree open rooted at such a child does not read them. The merge that
brings the ancestors' variables onto the subtree root (`include_ancestor_coords=True`, the
default) runs before the lazy indexes are attached, as on a default open. So it compares
nothing and the child's own coordinate wins.

**A descendant variable named like an ancestor's dimension coordinate.** A group may hold
its own variable `time` on other dimensions than `("time",)`: a data variable, scalar or
not, or a non-index coordinate. If an ancestor group has the dimension coordinate `time`,
the ancestor's coordinate is *shadowed*. A node's dataset view then shows the inherited
`time`, not the group's own.

xarray's default-index pass rebuilds each group from that view. So an ancestor `time` that
already had an index when the pass ran would lose the group's own `time` from the tree.

With `lazy_indexes=True` the backend therefore leaves a shadowed coordinate as
`engine="zarr"` and a default open hold it before that pass: its unread backend variable,
with no index. The pass gives it a `PandasIndex`, which reads it at open, and every node
has the variables of `engine="zarr"`. Every other coordinate keeps its unread `LazyIndex`.

With `create_default_indexes=False` (no pass) a shadowed coordinate stays un-indexed and
unread, as with `engine="zarr"`. A selection or a dask chunk of it reads only its own
range. The groups below it do not inherit it, so they have no labels for that dimension:
`.sel` by that name with integers (one, a list or a slice of them) selects by position
there, without an error. Keep the default `create_default_indexes=True` for such a store
([example](#two-kinds-of-store-to-check-first)).

The same loss happens later, on every engine, `engine="zarr"` included, once the ancestor's
`time` is indexed. Both of these drop the group's own `time`:

- `chunks=` at open (xarray rebuilds the chunked tree with `DataTree.from_dict` from each
  group's dataset view);
- any `map_over_datasets` on the tree.

This is xarray behaviour, not rustytree's; rename one of the two variables if you need
both.

The laziness lives in the coordinate's data object, a subclass of xarray's internal
`PandasIndexingAdapter`, under a subclass of `IndexVariable` (see
[`architecture.md`](../architecture.md#lazy-indexes)). The feature is tested with xarray
2026.12.0 and uses non-public parts of xarray, listed there, so an xarray upgrade can break
it.

The selections do not depend on how xarray decodes CF times, since they always take their
labels from a decode of the whole coordinate.

## Measurements

### First opens with `lazy_indexes=True`, with and without `create_default_indexes=False`

A default open of a large tree, the same open with `lazy_indexes=True`, and with both
keywords (see [Lazy indexes](#lazy-indexes-lazy_indexestrue)):

| Open | KLOT, whole open | KLOT, Python part | Local store, whole open |
| --- | --- | --- | --- |
| default | 3.76 s (3.34 to 5.50) | 0.37 s | 0.48 s |
| `lazy_indexes=True` | 1.48 s (1.25 to 1.88) | 0.29 s | 0.37 s |
| `lazy_indexes=True, create_default_indexes=False` | 1.35 s (1.29 to 1.74) | 0.17 s | 0.22 s |

So `create_default_indexes=False` saves 0.13 s on KLOT and 0.15 s on the local store. The
saving is Python time, which grows with the number of groups and variables, not with the
distance to the store. On KLOT the whole open varies between runs by more than that, so
the "Python part" column shows the saving best. Neither store has a child group with its own
copy of an ancestor's coordinate, nor a shadowed coordinate.

Measured on 2026-12-27:

- Method: medians of 11 new processes per row (in brackets, the fastest and the slowest),
  one open each, a release build, Python 3.12, xarray 2026.12.0. The machine is a Linux
  laptop (Intel i7-9750H).
- "Python part" is a share of the same opens. Its clock starts when the call into
  rustytree's Rust core returns and stops when `xr.open_datatree` returns. It holds the
  decoding, the building of the Datasets and the tree, and xarray's own steps. It leaves out
  what comes before: connecting, reading the metadata and, on a default open, the
  coordinates, and converting the result to Python objects. It was taken with
  `time.perf_counter` around that call, from Python.
- KLOT is `s3://nexrad-arco/KLOT` (185 groups, 2309 variables), opened anonymously from
  its URL with `branch="main"`, connection included.
- The local store is a synthetic icechunk repository on local disk with the same group
  layout (185 groups, 2905 variables).
- zarr-python was imported before the clock started. The first open of a process that has
  not imported it also pays for that import.

### Child groups with their own copy of a coordinate

The table under [Two kinds of store to check first](#two-kinds-of-store-to-check-first),
measured on 2026-12-27:

- Method: medians of 5 processes, which each opened every store once with every combination
  of keywords. A release build on the same laptop.
- The stores are plain Zarr stores with consolidated metadata: a root, one parent group with
  a `vcp_time` coordinate, and 8, 16 or 32 child groups, each with its own `azimuth` and
  `range` and with or without a copy of `vcp_time`. Each coordinate is one chunk.
- They were served by a local S3 stand-in that waits 60 ms before each answer, so these are
  times of a simulated network, not of a real object store.
