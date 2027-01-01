# Lazy indexes

`lazy_indexes=True` (on `open_datatree`, `open_groups_as_dict` and
`open_dataset`) changes two
steps of the [open path](opening.md#open-path). The Rust call gets `eager_coords=False`, so
step 3 skips the 1-D self-named coordinates and they stay lazy
behind their handles, except those the tree build compares (below). Step 7 then builds each Dataset with its indexes in
place: `_node_to_dataset` repeats the steps of
`StoreBackendEntrypoint.open_dataset` (`decode_cf_variables`, the data/coord
split, `set_close`, `encoding`) and hands the coordinates to the `Dataset`
constructor as `lazy_indexed_coordinates` (`python/rustytree/_index.py`)
builds them: every coordinate xarray's default pass would index
(`coord.dims == (name,)`) gets a `LazyIndex`. With them already indexed,
xarray's `_maybe_create_default_indexes` reads nothing, except a shadowed
coordinate (below), which is left un-indexed for it. (Attaching the
indexes afterwards with `attach_lazy_indexes`, as `open_dataset` and the
merged subtree root below still do, costs a `Dataset.assign_coords` per
group: a copy and a merge of the whole Dataset.)

On a literal `group=` subtree open with `include_ancestor_coords=True`,
`open_datatree` (`python/rustytree/backend.py`) merges the ancestors'
Datasets onto the subtree root (`_merge_ancestors`): every ancestor
variable, coordinate or data variable, except one whose name a nearer group
(the root, then closer ancestors) holds, kept or left out, and one that does
not fit beside the variables kept so far (`_fits`): a dimension of another
length there; a name that is a dimension there it is not on alone, for a
scalar or a data variable; a dimension named like a variable there that is
not on it alone and is a scalar or a data variable. xarray rejects a scalar
`t` beside a variable on `t` (#181). It finds a data variable `t` on other
dimensions beside one ambiguous (a `UserWarning`) and makes it a coordinate
when it next rebuilds the Dataset, which an open does only when the merged
root has an indexed coordinate: `assign_coords` on a lazy open, the
default-index pass on a default open with `create_default_indexes=True`,
and nothing on one with `create_default_indexes=False` (#182); a non-index coordinate
`t` stays a coordinate either way and is merged in. Leaving those variables
out keeps each of the root's own variables as `engine="zarr"` has it. Since
no name is then in two of the merged Datasets, xarray's merge overrides
nothing and never has to pick a status; the merged root keeps the subtree
root's attrs and closer. That merge runs on un-indexed Datasets (the
ancestors' nodes come from the open's one Rust call, their coordinates
pre-fetched as the subtree's (not with `lazy_indexes=True`), and are
decoded with no index, and the subtree root is built without one), exactly as on a default open, and `attach_lazy_indexes` runs on the
merged root afterwards. Merging Datasets that already carried a `LazyIndex`
would align them, and outer-join a child's own copy of an ancestor's
coordinate with the ancestor's, where the default open lets the child's
copy win.

The pass itself rebuilds every group and the tree, which on a tree of hundreds
of groups took a third or more of the Python time even with nothing to index
(#311). An engine is not told `create_default_indexes` and cannot say that its
tree is indexed, so `open_datatree` marks such a tree
(`python/rustytree/_indexed_tree.py`): its root becomes an instance of a
`DataTree` subclass without attributes, whose `map_over_datasets` returns the
tree itself when it is given xarray's own `_maybe_create_default_indexes`
(compared by identity; private name). The mark comes off in that call, or, with
`create_default_indexes=False`, when xarray next reads `tree.encoding`, so the
user gets a plain `DataTree`. A tree is marked only on a `lazy_indexes=True`
open, when each group's dimension coordinates all have an index and no
ancestors were merged onto the root (there the rebuild can change the order of
the root's dimensions). If xarray renames the function or stops calling it this
way, the pass runs as before.

So xarray's default-index pass does read one kind of coordinate: a
shadowed one. A node's dataset view puts an inherited coordinate over the
node's own variable of the same name, and the pass
(`map_over_datasets(_maybe_create_default_indexes)` in
`xarray/backends/api.py`) rebuilds each node from that view. When a
descendant group has its own variable `name` on dimensions other than
`(name,)` and an ancestor's `name` is already indexed when the pass runs,
the descendant's variable is lost (#152); on a default open and with
`engine="zarr"` no ancestor is indexed yet, so it survives. Right before
building the tree, `open_datatree` therefore calls
`_unindex_shadowed_coordinates` (`python/rustytree/backend.py`), which
puts every such ancestor coordinate back as a default open holds it (after
the merged subtree root got its indexes): its unread backend variable,
from `unindexed_coordinate` (`_index.py`), with no index and the group's
closer kept. The pass then gives it a `PandasIndex`, which reads it, and
every node comes out as on a default open; with
`create_default_indexes=False` it stays unread, and a selection or dask
chunk of it reads only its own range. The check
looks up each indexed name of each group's ancestors among the group's
variables: about 0.6 ms on a 205-group tree with 2,338 variables
(coordinates included), 0.9 ms with one clash to put back (release build of
96ce70b, 12-thread i7-9750H, local disk, medians of 30 opens after a
warm-up in each of 3 fresh processes: 0.62 to 0.63 ms and 0.93 to 0.94 ms).
`open_dataset` builds no tree and needs no such step.

Besides a shadowed coordinate (read by xarray's pass, so only with
`create_default_indexes=True`), reads can remain at open from one place
that compares coordinates by value: DataTree's parent/child alignment
check, made when step 8 attaches
each node to its parent (as in `DataTree.from_dict`).
Each node gets its own `LazyIndex`, so when a child group stores its own
copy of an ancestor's dimension coordinate, the check calls
`LazyIndex.equals` on two different objects and both coordinates are read.
Through the lazy backend these reads would go one at a time, so
`open_datatree` passes `_compared_coords=True` and the walk pre-fetches these
coordinates, and no others, in parallel (`compared_coords` in
`src/walk.rs`). It finds them from the metadata alone: a group's own copy, and
the nearest ancestor's coordinate of that name. It leaves out what the
check does not compare: a shadowed coordinate, the copy of the group a
`group=` open starts at, and an ancestor's coordinate that is not merged onto
that group. `open_groups_as_dict` and `open_dataset` build no tree and
pre-fetch none. A coordinate over the element caps is still read on its own
when it is compared.
Only coordinates stored once, at the level the children inherit from, stay
unread at a tree open. String dimension coordinates, vlen and fixed-width
(`<U`), are not pre-fetched with `lazy_indexes=True` and stay lazy like
numeric ones. Before its read the lazy coordinate reports the dtype its read
is predicted to produce (`_read_dtype`, which `attach_lazy_indexes` finds
through the `LazilyIndexedArray` around the backend array): an unread vlen
string coordinate is declared and read as `StringDType`, so the coordinate,
its selections and its index report the dtype of `engine="zarr"` and of a
default open, without a read. A
selection that keeps no label, used before the read, builds its empty
`pandas.Index` from one placeholder value of that dtype (`_no_labels`), so
it keeps the pandas dtype (`str` for strings) that a selection of read
labels keeps, and it is an empty `CFTimeIndex` where the coordinate is
predicted to decode to cftime dates (`_reads_cftime`: declared `object`,
with CF `units` in its `encoding`).

That dtype is a prediction, and the read decides: once the coordinate is
read, it and every selection of it report the dtype of the values the read
gave (`_LazyLabels.read_dtype`), which is what a default open, built from
those values, reports. The two differ where xarray picks the decoded dtype
from more values than the prediction saw: a CF datetime whose dtype xarray
inferred from the first and last values (a caller's
`CFDatetimeCoder(infer_dtype="data")`, or default decoding where metadata
cannot decide) while a value between them needs `cftime` or a finer
resolution; and a CF timedelta decoded with a `time_unit` coarser than its
values need, which xarray decodes to a finer resolution. Default time
decoding (`backend._time_decoding`) infers a CF datetime's dtype from
metadata, and a decode of values that need another dtype raises
`ValueError` (xarray checks every decoded chunk), so there the read
cannot report another dtype.

**One rule for selections.** A positional selection taken before the read
never reads its own range. Its `_LazyLabels` holds a reference to the
coordinate's `_LazyLabels` and the positions it selects in the coordinate
(a `range` for slices of slices, an integer array once an array key is
involved; a selection of a selection composes its key onto those positions,
`_LazyLabels.select`). When its labels are first needed, it reads the whole
coordinate through the coordinate's holder (the one shared read) and takes
`index[positions]` from the read `pandas.Index`, in memory, as a default
open selects from its index; then it drops the reference. Because xarray
then always decodes the whole coordinate, the values, dtype, index type and
`.sel` results of every selection after the read are a default open's by
construction, whatever the dtype and the decoding options, with no case
that depends on how xarray decodes. The cost is that the first use of a
slice of an unread coordinate reads the whole coordinate (once), not only
the covering range.

`attach_lazy_indexes` replaces each such coordinate with a real
`xarray.IndexVariable`, as on a default open, and puts the laziness inside
its data object. Four small classes in `_index.py` do this:

- `_LazyLabels` holds the labels of a coordinate or of a selection of it.
  A coordinate's holder (`_LazyLabels.of`) keeps the backend variable until
  the first access, then the `pandas.Index` built from it, and drops the
  variable. Data already in memory and a length-0 array are taken as read
  when the holder is made, so the backend is never called for them. A selection's holder keeps the
  coordinate's holder and its positions, as above. It is not locked (a race
  costs a duplicate read, not a wrong answer) and pickles with whatever it
  holds, so objects pickled before the read read once per unpickled
  process. It records the dtype of the values the coordinate's read gave
  (`read_dtype`).
- `_LazyIndexingAdapter` is a `PandasIndexingAdapter`, the data object of
  every `IndexVariable`, whose `pandas.Index` comes from a shared
  `_LazyLabels`. It overrides only what would otherwise read or would cast
  the read labels to the predicted dtype: the `array` attribute itself (the
  read; for an empty selection of an unread coordinate, the predicted empty
  labels, with no read), `dtype` (the prediction until the coordinate's
  read, then the read's), `__array__` (reads before it takes the dtype,
  which the base takes first), `shape`, `nbytes`, `_in_memory` and the
  reprs (answered from metadata while unread, for sizes, `repr`, HTML and
  `open_dataset(chunks=...)`), positional selection (`_index_get`: while
  the coordinate is unread a slice or a 1-D integer array composes a new
  selection holder, a slice that keeps every label shares this one, an
  integer or a multi-dimensional key gives a `_LabelsAt`, and an
  out-of-range integer raises `IndexError` at the selection, as on a
  default open, from a check of the key alone; only a dask (or other
  non-numpy) array, which cannot be composed without computing it, reads
  the shared labels and selects in memory as the base class does, unless
  its known shape selects nothing; once the labels are known every key
  takes the base class's selection), `transpose` (the identity in 1-D), and
  `copy`, `__deepcopy__` and `__reduce__` (every copy and every pickle
  shares the `_LazyLabels`, since a `pandas.Index` is immutable).
- `_LabelsAt` is the data of a selection that leaves the `IndexVariable`,
  taken before the read: a scalar or a multi-dimensional (vectorized) key.
  It holds an adapter over the coordinate's holder and the positions; when
  used it reads the whole coordinate (the shared read) and takes the labels
  with the base class's selection, as a default open does, so it has a
  default open's values and dtype. It keeps no labels of its own: each
  `get_duck_array` call takes them from the shared read again and returns
  a new array, so a deep copy, which shares this object
  (`CopyOnWriteArray.__deepcopy__`), still gets labels of its own. It sits
  under `CopyOnWriteArray` and, unless it selects nothing,
  `MemoryCachedArray`, as xarray wraps a lazy backend variable; one that
  selects nothing is not cached, so it reports the prediction until the
  read and the read's dtype after it.
- `_LazyIndexVariable` is an `IndexVariable` whose `load` and `load_async`
  perform the shared read. `IndexVariable.load` is a no-op, because an
  `IndexVariable`'s data is normally in memory; without the override
  `Dataset.load`, `compute` and `xr.load_dataset` would leave the
  coordinate backed by the store.

Because the coordinate is an `IndexVariable`, xarray's own code makes it
read-only (element writes raise `TypeError`, `.values =` and `.data =`
raise `ValueError`, and under pandas >= 3 `.values` returns a read-only
array; under pandas 2 a write into it is accepted on every engine, see
`docs/usage/lazy.md`, *Read-only coordinates*), keeps it out
of dask (`IndexVariable.chunk` returns a shallow copy, so `Dataset.chunk`
and `open_dataset(chunks=...)` leave it unchunked), and makes copies share
the immutable index. The one read is shared by the Dataset, its copies
(`create_variables` hands each a new `_LazyIndexVariable` over the same
`_LazyLabels`), the `LazyIndex`, every selection and every DataTree node
that inherits the coordinate. xarray's backend post-processing adds its
in-memory cache only to un-indexed variables; `_LazyLabels` is that cache
here.

A few operations need the labels themselves and so read the coordinate
(once, like every other read): `Dataset.equals` and `Variable.equals`
compare them, `dask.base.tokenize` hashes them, and `load` and `compute`
read them.

The design is tested with xarray 2026.12.0 and uses these non-public parts
of xarray (the module docstring of `_index.py` says what each is used for),
all from `xarray.core.indexing` unless named otherwise:
`PandasIndexingAdapter` (subclassed: its `array` slot and `dtype`, `shape`,
`nbytes`, `_in_memory`, `_index_get`, `__array__`, `transpose`, `copy`,
`_repr_inline_` and `__repr__` overridden, its `_dtype` slot set, its base
`_index_get` and `_convert_scalar` used on read labels, its constructor
used to build every in-memory index); `xarray.IndexVariable` (subclassed)
with its `fastpath=True` constructor, and `Variable._data` and
`Variable._in_memory`; `LazilyIndexedArray`; `ExplicitlyIndexedNDArrayMixin`
(with `vindex`), `NumpyIndexingAdapter`, `MemoryCachedArray`,
`CopyOnWriteArray`, `ExplicitIndexer`, `BasicIndexer` and
`VectorizedIndexer`; the `Index` hooks `_copy` and `_repr_inline_`; and the
CF decoding's move of a decoded time's `units` into `encoding`, which
`_reads_cftime` reads (if that changes, it answers False and an empty
selection used before the read is a plain `pandas.Index`; nothing raises).

`LazyIndex` holds the variable and builds `PandasIndex.from_variables`
when an index operation first needs it (`materialize()`, which reads the
labels first, or reuses the shared read, because
`from_variables` takes the variable's dtype before it reads; unlocked so
the object stays picklable; a race costs a duplicate read, not a wrong
answer). Reading the labels alone (`.values`, or using a selection's
labels) performs the shared read without building the index, so `loaded`
reports whether the index was built, not whether the coordinate was read.
The index of an empty selection of an unread coordinate is built
from the predicted empty labels and not kept, so after the read it is built
from the read. `create_variables`
(a new `_LazyIndexVariable` over the same `_LazyLabels` on each call,
owning its attrs and encoding as `PandasIndex`'s result does, so a copied
Dataset does not alias the original's attrs and encoding),
`isel` (slices and 1-D arrays become a new `LazyIndex` over the selected
variable, which takes its labels from the coordinate's one read; a slice
that keeps every label returns `self`; scalars and re-dimensioning indexers
drop it), `rename` that leaves the name and dimension alone, `copy`
(returns `self`) and `repr` never read. The exception is a dask indexer
along the dimension (one that does not select nothing): it builds the
index from the shared read, as `PandasIndex.isel` would. `sel`, `equals`,
`join`, `reindex_like`, `roll`, `concat` and `to_pandas_index` read and
delegate. Every method that returns an index
returns a `LazyIndex`, because xarray keys alignment on the exact index
type: objects derived from one lazy open must all carry the same type.
The cost follows from the same rule: xarray does not join indexes of
different types, so a lazily indexed object cannot be combined with a
`PandasIndex`-indexed one where labels have to be joined (and new labels
passed to `reindex` get a `PandasIndex`).
[Lazy indexes](../usage/lazy.md#lazy-indexes-lazy_indexestrue) lists the operations
this affects and the way out (`to_pandas_indexes`).
