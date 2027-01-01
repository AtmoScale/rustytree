# Lazy chunk reads

Every var dict produced by `_rustytree.open_datatree(...)` carries a
`handle` field — a `ZarrsArrayHandle` PyO3 class wrapping the opened
`zarrs::Array`. The walk already holds a built `zarrs::Array` per
variable to populate `VarMeta` (`Array::new_with_metadata` from the
metadata its group's listing read or consolidated metadata gave; from the
snapshot for icechunk); the handle keeps that `Arc<Array>` alive instead of
dropping it.

A var dict of an array whose chunk grid is not `regular` (a `rectilinear`
one) also carries `chunk_sizes` (#204): per dimension, the size of each
chunk, clipped to the array's shape, without a chunk that starts past its
end, as zarr-python's `Array.write_chunk_sizes` gives them
(`walk::grid_chunk_sizes`, made in the walk with the rest of `VarMeta`
from the grid's configuration). Each dimension is read as runs of equal
chunks, whatever its spelling (a `rectilinear` scalar or a
`zarrs.regular_bounded` size is one run as long as the dimension, an edge a
run of one), clipped to the shape run by run (`walk::clipped_runs`), with
no work per chunk. Where the clipped sizes are regular in effect by
xarray's `_compact_chunk_sizes` rule (all equal but a last one no larger,
`walk::regular_size`), the dimension gets only its first size (none if the
dimension is empty), which compacts to the same value (#218): listing its
chunks would cost one entry per chunk, and a dimension of 2**40 chunks of 1
is a valid grid. Only a dimension that is not regular in effect is listed,
one entry per chunk, as it is reported. zarrs itself lists a run-length
dimension's chunks with their offsets when it builds the array, so opening
1e7 run-length chunks (`[[1, 10000000]]`) still costs what that takes
(72 to 92 ms and a 231 MB peak in zarrs): 199 to 208 ms and a 339 MB peak,
against 130 to 136 ms and 110 MB for the same dimension declared uniform
(`engine="zarr"` takes 10.1 s and 703 MB). These are release builds
(`maturin develop --release`) on a 12-thread Intel i7-9750H laptop, the
store on local disk, a fresh process per open, three runs each, peak RSS;
the zarrs step was timed in Rust on the same build.
`_RustyDataStore.get_variables` reports them as `engine="zarr"` does
(`_compact_chunk_sizes`, a copy of xarray's): `chunks` and
`preferred_chunks` from them, and `shards` too for a sharded array, whose
`chunks` is then the inner chunk shape. For a `regular` grid the key is
absent and the handle's `chunks` gives the chunk (shard) shape, as before.

Before zarrs builds an array, its chunk grid is checked
(`walk::check_chunk_grid`, #219). zarrs lists every chunk that a
`rectilinear` or `rectangular` axis given by edges declares, run-length runs
expanded, whatever the array's shape (zarrs 0.23.15,
`RectilinearChunkGrid::new`, `RectangularChunkGrid::new`): a run of 2**40
chunks made that allocation fail and the process abort, with no Python
exception. A grid zarrs would list more than 2**25 (33,554,432) chunks of,
along all its axes together (`walk::MAX_LISTED_CHUNKS`), or whose chunks
along an axis end past 2**64 - 1, where zarrs's chunk offsets wrap, is
refused with `ValueError` (`RustytreeError::ChunkGrid`): the first names
the array, the axis and the count, the second the array and the axis. The
check reads the declaration run by run, with no work per chunk, and leaves
the grids zarrs builds without a list (`regular`, `zarrs.regular_bounded`,
an axis given by one size) alone. It
runs wherever rustytree hands an array's metadata to zarrs: the plain walk
(`walk::array_from_metadata`, from a listing or consolidated metadata), the
icechunk walk (`walk::build_var_meta_from_snapshot`) and the reopen of a
pickled handle (`walk::open_array`, which reads `zarr.json` as zarrs's
`Array::async_open` does, for `array::reopen_handle`).

The arrays of one open also share a budget of listed chunks
(`walk::ChunkBudget`, #226): 2**25 in total
(`walk::MAX_LISTED_CHUNKS_PER_OPEN`), as arrays each within their own bound
add up. Each array's count, which the check above returns, is added to an
atomic counter before zarrs builds the array, and the array that would take
the total over the budget is refused with `ValueError`
(`GridRefusal::OverBudget`), before its list is allocated; the counter is
shared by the threads that build an icechunk walk's groups, so there the
array named may differ between opens. It counts the arrays one
`walk_recursive` call builds: the ancestors a `group=` open merges, dropped
variables, and groups the glob predicate cannot prune (`GlobPredicate`) but
Python filters out later are included, and arrays outside the group are not. An array on a grid built without a list
counts nothing. The reopen of a pickled handle builds one array and has no
budget. Growth of peak RSS over `open_datatree` of arrays of 2**25 chunks,
without the budget (the same to 1 MiB in three fresh processes each, release
build `.so` md5 `01a6e0d7d07872bc82386d2aa9035ff9`, 12-thread Intel
i7-9750H, local disk):

| Arrays | Regular in effect (a run of chunks of 1) | Not regular (half of 300, half of 301) |
| --- | --- | --- |
| 1 | 797 MiB | 2,337 MiB |
| 1.5 (one of 2**25, one of 2**24) | not measured | 3,235 MiB |
| 2 | 1,309 MiB | 4,389-4,390 MiB |
| 2, opened with `group=` naming one's group | not measured | 2,338 MiB |

Sizes that are not regular in effect are also reported to Python one by
one, which is most of their cost. The budget was to be 2**26 if two arrays
opened within 2 GB; those that are not regular do not, so it is 2**25. Two
arrays of 2**25 chunks on a `regular` grid grow it by 30 MiB, as a small
store does.

`ZarrsArrayHandle` exposes:

- `shape`, `dtype` (canonical NumPy string), `chunks`. A vlen `string`
  array is `"T"`, numpy-2 `StringDType`, and `_RustyDataStore` puts that
  dtype in the variable's `encoding["dtype"]` too, as `engine="zarr"` does:
  xarray's `Numpy2StringDTypeCoder` then keeps it instead of converting it
  to `object`, and xarray's open-time check for cftime dates, which samples
  the first element of every `object`-dtype variable, never reads it.
- `codec_metadata` (#128): the array's Zarr v3 metadata as a JSON string,
  without attributes and dimension names, with the shape zeroed and a
  `regular` placeholder for the chunk grid, whatever the array's own
  (`placeholder_chunk_grid` in `src/array.rs`, #217): chunks of 1 for an
  unsharded array; for a sharded one its own grid if that is `regular`
  (zarr-python reads `shards` from it), else the sharding codec's inner
  chunk shape. So arrays that share a codec setup share the string whatever
  their grid, except that sharded arrays on `regular` grids share it only
  with the same shard shape, and the keys depend neither on the grid nor on
  zarr-python's `array.rectilinear_chunks` switch.
  `_RustyDataStore.get_variables` sets the `shards` of an array on a
  non-`regular` grid from its `chunk_sizes` (#204).
  `_RustyDataStore` uses it as a cache key: `_zarr_codec_encoding`, the one
  place that uses zarr-python classes outside its public API
  (`ArrayV3Metadata.from_dict`, `AsyncArray`, `StorePath`, `MemoryStore`),
  parses each distinct string it can describe once per process and reads
  `compressors`, `filters`, `serializer`, `shards` and `fill_value` (and,
  when sharded, the inner `chunks`) from a `zarr.Array` over it, the properties
  `engine="zarr"` reads, so the values are equal to that engine's. No store
  is read. `_new_failed_codecs` imports zarr-python once per open, after the
  walk, if the tree has an array; where that fails, for any reason, the whole
  open goes without the keys. They are also left out of an array for which
  zarr-python raises, for example for an unknown codec, an unsupported chunk
  grid or a changed API; the open remembers such a string and does not
  parse it twice. Neither failure outlives the open, since an import of
  zarr-python in another thread can cause both for a moment, so the next open
  tries again (`docs/usage/times.md`, *Encoding*);
  `test_ordinary_codecs_are_described` fails if that happens for an
  ordinary codec setup.
- `read_subset(ranges, steps=None, *, positions=None, points=None)` where `ranges =
  list[tuple[int, int]]` (one `(start, stop)` per dim, exclusive stop),
  `steps`, when given, is one positive step per dim, and `positions`, when
  given, is one entry per dim: `None`, or a contiguous 1-D `uint64` NumPy
  array of strictly increasing positions inside the dim, which stands in
  for that dim's range and step (#162). It is taken as a read-only borrow
  (`PyReadonlyArray1<u64>`) and copied once into a `Positions`
  (`src/positions.rs`, 2 bytes per position, #216), with no Python object
  per position. Each dim becomes an `AxisSelection`
  (`src/shards.rs`): `Stepped { start, stop, step }`, or `Positions` for a
  dim with positions. Runs
  `runtime.block_on(read_stepped_selection_with::<T>(&array, shards, &axes))`
  (with `points`, `read_points_output`, below)
  with the GIL released via `Python::detach`; with every dim a step-1 range
  that is `read_selection`. Returns a 1-D NumPy array of the matching
  primitive type, holding the selected elements only: every combination of
  one selected position per dim (an outer, or orthogonal, selection).

  `points` (keyword-only, #176), when given, is one entry per dim: `None`,
  or a contiguous 1-D `uint64` NumPy array, all of one length `n`, in any
  order and with repeats; point `i` is the element at `points[d][i]` along
  each dim `d` with an array, and those dims are read pointwise (NumPy's
  `vindex`). Each is borrowed and copied once into an `Arc<[u64]>` (a
  `Points`). A wrong number of entries or a position past the dim raises
  `IndexError`; an array that is not 1-D `uint64` raises `TypeError`; a
  non-contiguous array, arrays of unequal lengths, or a dim
  with both `positions` and `points` raise `ValueError`, before any chunk
  is read. The other dims keep their range, step or positions. The result
  is `n` rows, in the order of the points, each the outer selection of the
  other dims. `read_points_output` reads it: a `PointSelection` sorts the
  points by the chunk that holds them (a sort of the triples `(chunk key,
  inner-chunk key, index)`, which the index makes all distinct, so their
  order is fixed and the points of a chunk keep the caller's order; a
  chunk's points are then found by binary search), fetches every combination of a chunk holding a point and the
  chunks the other dims select, concurrently with the same limits as
  `read_selection`, and copies each point's row into its place in the
  output (`Part::rows`). Of a sharded array, a shard is read whole when
  its points and the other dims touch every inner chunk, and otherwise its
  index and only the inner chunks holding a point
  (`Shards::inner_chunks_with_cells`), joined as for any other partial
  read. A chunk or inner chunk with no point is never requested, as in
  zarr-python's `CoordinateIndexer` and its sharding codec's partial
  decode.

  A point's chunk is its position divided by the chunk length on a
  `regular` grid. On any other grid (`rectilinear`, zarrs's `rectangular`
  and `zarrs.regular_bounded`) `AxisGrid` holds the start of chunks along
  each point dim and searches them: of every chunk when the dim has no more
  chunks than there are points, and otherwise only of the chunks that hold
  a point, which zarrs finds (`axis_chunks`, the lookup lists of positions
  use too). So what the lookup builds is bounded by the number of points,
  not of the dim's chunks (#220). The grid's declaration is not parsed for this: doing it
  on every read costs more than listing the chunks did where the dim is
  given edge by edge. xarray itself still makes an index array as long as
  each dim before it hands over the points of a lazy variable
  (`_arrayize_vectorized_indexer`), with either engine.

  `read_selection` (`src/array.rs`, also used by the walk's eager
  pre-fetch) reads every chunk the selection touches whole, with one
  request
  each, and no other chunk (of a sharded array, see [Sharded arrays](sharded-arrays.md)). zarrs reads a whole chunk through a
  path that returns the array's `fill_value` for a chunk that was never
  written; a read of part of a chunk does not have that fallback, and on
  icechunk it raises `ChunkNotFound` (#66). When the touched chunks lie
  wholly inside the selection, each chunk is decoded straight into its
  part of the output. For several chunks of a fixed-size dtype, each is
  fetched by its own runtime task and decoded on the decode runtime, writing
  through a zarrs `ArrayBytesFixedDisjointView` into the shared output
  bytes (`OutputBytes` in `src/chunk_tasks.rs`, freed only when the last
  task has let go of them), or the fill value for a chunk that was never
  written; `read_subset` hands those bytes to NumPy as a view of the
  array's dtype, without a copy (a `bool` array goes through zarrs's
  conversion, which checks every byte is 0 or 1). For exactly one whole
  chunk (or one whole shard) of a fixed-size dtype, zarrs's own one-chunk
  read runs on the calling thread, its fetch and decode made by rustytree,
  and its decoded bytes (`ArrayBytes`) are kept as they are (`read_chunk_bytes`, #179). For an
  integer or float dtype NumPy gets them the same way, as a view; `bool`
  bytes are converted as above, and those of a fixed-width string array
  (`<U`) into Python `str` objects, as for several chunks. Asked for a
  typed `Vec`, zarrs copies them into it; decoding into the output as `read_whole_chunks` does would
  decompress into a temporary and copy that. Either way that is a second
  buffer the size of the result. For a variable-length dtype, zarrs's own
  read runs on the calling thread; of a sharded array, rustytree's copy of
  it (`read_whole_vlen_chunks`: each chunk fetched and decoded on the
  calling thread, as many in flight as zarrs has).
  Otherwise (a selection that cuts through a chunk, or reaches a ragged
  edge, where the last chunk runs past the array) the output, the size of
  the selection, starts out holding the fill value; the chunks are fetched
  in runtime tasks and decoded on the decode runtime (one chunk: on the
  calling thread, unless it is a shard read inner chunk by inner chunk);
  there each chunk's overlap with the selection is gathered, in contiguous runs (from zarrs's
  `contiguous_linearised_indices`), and only that overlap goes back to be
  copied into the output. A chunk that was never written is skipped. Peak
  memory is the selection plus what is in flight (see
  [Concurrency model](concurrency.md)). The first chunk that fails fails the read with its error: the other
  tasks are aborted and awaited before the read returns (a decode already
  running on the decode runtime cannot be interrupted; it finishes on its
  own and frees what it holds), and a panic in a task is resumed on the
  calling thread (a `PanicException` in Python). No partial output is
  returned.

  Ranges must arrive **already normalised**: `0 <= start <= stop <=
  shape[i]`. Translating Python slice semantics — reversed, negative or
  out-of-range endpoints — is the Python adapter's job (see
  `_raw_indexing_method` in [Python adapter](python-adapter.md)), so that a malformed range from any
  other caller still raises rather than being silently read as empty.
  An empty selection (`start == stop` on any axis) is answered without
  fetching a chunk.

  `read_stepped_selection_with` (#118) selects `range(start, stop, step)`
  along each axis, or, along an axis of `AxisSelection::Positions`, the
  listed positions (#162). It finds, axis by axis, the chunks along that
  axis that hold a selected position (for a list, by binary search for the
  first position at or after each chunk's start), and fetches every
  combination of them, each whole with one request (of
  a sharded array, see [Sharded arrays](sharded-arrays.md)), concurrently with the same limits as
  `read_selection`; a chunk that lies wholly in the gaps between selected
  positions is never requested. Each fetched chunk's selected elements are
  copied into an output the size of the selection that starts out holding
  the fill value: trailing unit-step axes in contiguous runs, a stepped or
  listed last axis element by element. The positions of a list that fall in
  one chunk are a run of the list, so they fill a run of the output along
  that axis; when they are consecutive in the chunk (a block of a boolean
  mask) they are copied as a unit-step run. A chunk that was never written is skipped. The covering range
  from the first to the last selected position is never allocated, so peak
  memory is the selection plus the chunks being decoded at once. When the
  chunks along a stepped axis are longer than the step, every chunk of the
  covering range holds a selected position and the same chunks are fetched
  as for the covering range.

  *Dtypes read as bytes*. `for_each_supported_dtype!` covers the dtypes with a
  Rust number type that `NumPy` has too. `src/numpy_types.rs` covers the other
  ones of fixed size: `float16`, complex, `datetime64`, `timedelta64`, `S`, `V`
  and structured. zarrs does not know the last three
  (`null_terminated_bytes`, `raw_bytes`, `struct`), so a data type for them is
  registered at import; it swaps the bytes of each multi-byte field of a
  big-endian chunk. An element is read as its bytes, `Raw<N>` for 1, 2, 4, 8 and
  16 of them and a shared slice for any other size, and `NumPy` views the bytes
  of the result as the dtype. A part of a chunk of another size thus takes more
  memory while it is read: 16 bytes and a small allocation per element.
  Variable-length bytes are read as the strings are, into an `object` array of
  `bytes`.
