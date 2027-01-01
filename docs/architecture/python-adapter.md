# Python adapter

Python-side, `RustyBackendArray(BackendArray)` adapts xarray's
indexing protocol to the handle:

- Advertises `IndexingSupport.OUTER` (#162): per axis a slice, a scalar
  int, or a 1-D integer array of positions, the axes combined as outer
  (orthogonal) indexing. xarray turns a boolean mask into its positions
  before the backend. Only a basic key (ints and slices) goes through
  `explicit_indexing_adapter`. An outer key (`OuterIndexer`) goes to
  `_raw_indexing_method` as it is (#206), which reads every outer key
  itself: the adapter would first copy each array of positions to make it
  non-negative (`np.where`) and take its differences to see whether it is
  sorted, more than the read of a boolean mask's positions then holds
  (see the memory of a read of positions, below). A vectorized
  (pointwise) key does not go through the adapter either, which would
  read the outer selection of the distinct positions along each axis and
  pick the points from it in memory: `__getitem__` hands a `VectorizedIndexer` to
  `_vectorized_indexing_method` (#176), below. With
  `IndexingSupport.BASIC`, before #162, xarray read a list such as
  `isel(t=[0, 63])` as the slice `0:64` and picked the positions in memory:
  every chunk between the positions was fetched and the covering range
  allocated.
- `_raw_indexing_method` translates xarray's tuple of slices, ints and
  arrays into a `(start, stop)` range and a positive step per entry, calls
  `handle.read_subset(ranges)` or, when any step is not 1,
  `handle.read_subset(ranges, steps)`, or, when any entry is a list read as
  positions, `handle.read_subset(ranges, steps, positions=positions)`, then
  reshapes, flips the axes of negative-step slices, puts the positions of
  an array key back in its own order and repeats, and squeezes axes
  selected by integer indexers.
- An array key is checked as NumPy checks one (`IndexError` for a position
  outside the axis, negative positions counted from the end) and reduced to
  its distinct positions, ascending (`np.unique(..., return_inverse=True)`
  when it is not ascending already; a boolean mask's positions ascend, a
  list may come in any order and repeat). One position, or evenly spaced
  ones, are read as a range with a step, through the stepped path of [Lazy chunk reads](reads.md);
  any other list is passed as `positions`, the `uint64` view of the array,
  with no Python object per position: a boolean mask can name millions.
  For a key already ascending, the check is one comparison pass, the
  bounds and the even spacing are read off its ends in O(1), and the
  spacing is checked gap by gap only when the ends allow it and the step
  is longer than 1 (`n` strictly increasing integers that span `n - 1` are
  consecutive), a block of 65,536 gaps at a time (#206).
  The key's order and repeats are restored with `np.take`
  along the axis, a copy the size of the result, only when they differ
  from the distinct ascending positions.
  This is the normalisation layer for the contract in [Lazy chunk reads](reads.md): `slice.indices()`
  clamps the endpoints, and a reversed slice (`v[5:3]`) is folded to
  an empty range here rather than reaching Rust.
- Memory of a read of positions (#206). xarray holds the positions of a
  boolean mask as an `int64` array (8 bytes each) from the `isel` on,
  before any read. A read of an uneven list then adds, at its peak, the
  copy of the positions in the Rust `AxisSelection::Positions` (2 bytes
  each, 8 before #216, held through the read: the chunk tasks run on the
  decode threads without the GIL, so they cannot borrow NumPy's array
  without `unsafe`) and the result (its itemsize per position); before it, the check that
  the positions ascend takes 1 byte each and is freed before Rust is
  entered. An evenly spaced list is read as a step: the result, and that
  check. A first read in a fresh process also starts its decode threads, a
  few MiB whatever it selects. Before #206 an outer key went through
  `explicit_indexing_adapter`, whose copy and differences of the positions
  held 17 bytes per position at its peak, and a key whose ends allowed
  even spacing then had the differences of the whole key taken (9 bytes
  per position).
  `tests/test_stepped_reads.py::test_stepped_read_memory_follows_the_selection`
  bounds it. #206, measured on release builds (`maturin develop --release` of
  #215 and of the `main` it was based on) on a 12-thread Intel i7-9750H
  laptop, from local-disk stores, plain Zarr v3 and icechunk, of 2,000,000
  `int8` in chunks of 100,000: peak memory as the growth of peak RSS over
  `.values` in a fresh process with the selection loaded from a file, 5
  runs per store; read time as the median of 21 warm reads, 3 processes
  per store and build, the builds alternated. Each range covers both
  stores.

  | Selection | Peak growth, before (MiB) | after (MiB) | Read, before (ms) | after (ms) |
  | --- | --- | --- | --- | --- |
  | Half, by a random mask (999,589 positions) | 19.4-22.5 | 12.7-14.1 | 7.55-8.93 | 2.48-2.62 |
  | The same positions as a sorted list | 20.5-22.4 | 12.2-14.1 | 6.12-7.02 | 2.45-2.78 |
  | 0.1%, by a random mask | 2.2-3.9 | 2.5-4.2 | 0.37-0.41 | 0.27-0.36 |
  | 90%, by a random mask | 35.2-36.6 | 20.3-21.5 | 13.03-13.57 | 4.03-4.39 |
  | All, by a mask (read as a range) | 33.5-34.5 | 3.7-5.0 | 12.72-13.91 | 1.23-1.35 |
  | `slice(None, None, 7)` (a basic key, path unchanged) | | | 0.39-0.46 | 0.32-0.44 |

  `engine="zarr"` grows 14.2-14.9 MiB on the half mask and 14.4-15.1 MiB
  on the list.
- How the copy of the positions is held (#216, `src/positions.rs`). The
  axis is cut into blocks of 65,536 elements, whatever the chunk grid, and
  each position is held as its `u16` offset in its block, beside one
  16-byte entry (origin, index of the first position) per block that holds
  a position. A chunk's positions are a run of that list, found by two
  binary searches, one over the blocks and one in a block. It costs more
  than 8 bytes per position only when positions lie over 24,000 elements
  apart on average, where the chunks that hold them cost far more.
  Alternatives considered: `u32` positions save 4 of the 8 bytes and need a
  second form for a dimension of 2**32 elements or more; a bitmap of the
  axis (built and measured, build named below) saves all but 0.3 bytes per
  position of a half mask, but setting two million bits takes longer than
  copying the positions, and the dense-mask read of `int8` took 7.3-7.4 ms
  against 5.4-5.5 on `main`, and it needs a second form for sparse lists;
  borrowing NumPy's array needs `unsafe`.
  A chunk's selected elements are gathered by walking each axis in order,
  block by block (`copy_axes` in `src/array.rs`), so no position is
  searched for on its own, on a leading axis as on the last.
  Measured on release builds of `main` at 24d5a86 (v0.8.0, `.so` md5
  `0999ab0e`) and of #216 (`40bead32`), on the laptop above: 4,000,000
  elements in chunks of 100,000 (sharded: ten to a shard), peak memory as
  the growth of peak RSS over the first read in a fresh process, read time
  as the median of the reads after it (15 to 100 of them); range and
  median of 5 processes per build, the builds alternated, all with
  `RAYON_NUM_THREADS=4`. The copy of these positions takes 15.3 MiB at 8
  bytes each and 3.8 at 2.

  | Half mask of 4,000,000 (1,999,159 positions) | Peak growth, `main` (MiB) | #216 (MiB) | Read, `main` (ms) | #216 (ms) |
  | --- | --- | --- | --- | --- |
  | int8, plain, unsharded | 25.9-27.1 (26.2) | 14.0-15.4 (15.1) | 5.60-7.11 (6.35) | 5.28-6.84 (6.23) |
  | int8, plain, sharded | 26.9-27.1 (27.0) | 15.2-15.5 (15.5) | 5.45-5.79 (5.56) | 5.37-5.90 (5.43) |
  | int8, icechunk, unsharded | 26.7-27.7 (27.2) | 15.6-16.6 (16.0) | 9.10-9.58 (9.53) | 9.02-9.84 (9.09) |
  | int8, icechunk, sharded | 29.2-30.0 (29.9) | 16.4-18.3 (17.3) | 7.02-7.77 (7.10) | 6.86-7.06 (6.95) |
  | float64, plain, unsharded | 62.5-64.1 (63.8) | 52.3-53.8 (52.7) | 16.86-19.51 (17.59) | 16.73-18.30 (17.82) |
  | float64, plain, sharded | 67.0-68.6 (68.1) | 57.0-57.5 (57.0) | 17.16-17.84 (17.68) | 16.93-17.77 (17.49) |
  | float64, icechunk, unsharded | 62.6-68.0 (66.5) | 52.6-55.9 (54.5) | 20.27-23.33 (20.39) | 20.43-25.70 (22.12) |
  | float64, icechunk, sharded | 71.7-75.3 (73.9) | 59.9-62.5 (61.4) | 20.38-22.03 (20.69) | 20.05-22.66 (21.08) |

  A mask of the rows of an array of two columns, `int8`, uncompressed, on a
  plain store, where a chunk of 100,000 rows or more holds several blocks:

  | Half mask of the rows: rows by rows a chunk, columns read | Peak growth, `main` (MiB) | #216 (MiB) | Read, `main` (ms) | #216 (ms) |
  | --- | --- | --- | --- | --- |
  | 4,000,000 by 2,000,000, one | 35.5-35.5 (35.5) | 23.8-24.1 (24.1) | 13.82-14.87 (14.29) | 6.62-7.46 (7.07) |
  | 4,000,000 by 2,000,000, both | 39.1-39.3 (39.3) | 27.6-27.9 (27.9) | 15.23-17.31 (15.64) | 12.44-20.82 (15.55) |
  | 8,000,000 by 8,000,000, one | 65.4-65.4 (65.4) | 42.2-42.5 (42.5) | 47.04-55.04 (47.76) | 15.20-16.69 (16.23) |
  | 8,000,000 by 8,000,000, both | 69.2-69.2 (69.2) | 46.0-46.3 (46.3) | 45.39-49.53 (47.05) | 34.88-39.12 (37.65) |
  | 8,000,000 by 1,000,000, one | 70.1-70.1 (70.1) | 45.2-47.1 (46.8) | 19.47-20.52 (20.26) | 12.72-14.40 (13.16) |
  | 8,000,000 by 1,000,000, both | 77.7-77.8 (77.7) | 54.5-54.8 (54.5) | 19.53-20.03 (19.61) | 17.37-17.82 (17.54) |
  | 8,000,000 by 100,000, one | 50.0-52.6 (51.8) | 28.3-29.1 (28.9) | 17.01-20.10 (18.34) | 10.68-13.16 (11.25) |
  | 8,000,000 by 100,000, both | 56.3-58.8 (57.2) | 33.8-35.1 (34.1) | 16.90-20.65 (17.49) | 15.13-16.92 (16.10) |

  No cell was worse, in peak or in time, "worse" and "better" meaning that
  the ranges do not overlap. Of 24 cells of such tall arrays (these, on
  icechunk too, and `float64` for the first and third), 24 peaks and 12
  times were better. Of 64 others (the stores of the first table, and a 3%
  mask, a sorted list of 2,000, a million unsorted positions with repeats,
  a mask beside a slice, an integer or a whole axis, and 500,000 points),
  11 peaks and 2 times were better. Ranges that overlap can hide a small
  difference, so six of the cells whose medians rose were run again in 20
  alternated pairs each. #216 was slower in 8 (`int8`, plain, unsharded, the
  unsorted positions), 11 (`int8`, plain, sharded, a mask beside an
  integer), 10 (the same on icechunk) and 16 (`float64`, icechunk,
  unsharded, the half mask) of 20; and, measured in the review of #255 with
  the same builds, in 5 (`int8`, icechunk, unsharded, the unsorted
  positions) and 11 (`int8`, icechunk, sharded, the points). The `float64`
  half mask stayed slower in 25 of 40 further pairs, by 0.22 ms of 21 (1%)
  at the median; the same read on the plain store was slower in 15 of 40.
  The bitmap's figures above are those of a build of its own (`7e6e2295`) in
  3 processes, on the plain unsharded `int8` store; its peak was 11.3-11.8
  MiB.
- Slices can arrive with any step: `explicit_indexing_adapter` passes
  a `BasicIndexer`'s slices through with their step
  (`isel(t=slice(None, None, 2))`, `thin`, and dask's fused chunk reads
  on a `chunks={}` open), and an `OuterIndexer`'s arrive as xarray made
  them. For a basic key, xarray's `_decompose_slice` rewrites a negative
  step first into a positive-step slice plus an in-memory reversal, which
  is why a step of -1 arrives as step 1 there. For a
  step other than 1, `_raw_indexing_method` passes the range from the
  lowest to the highest selected position with the step's magnitude, so
  `read_subset` reads only the selected positions and fetches only the
  chunks that hold one; the gaps are neither fetched nor allocated, and the
  selection is never split into one read per element. A negative step
  selects the same positions in reverse, so its axis is reversed (a view)
  after the read. A slice that selects one position is read as a plain
  one-element range, and an empty stepped selection becomes a `(0, 0)`
  range, which reads no chunk.
- `_vectorized_indexing_method` (#176) reads a `VectorizedIndexer` as
  NumPy's `vindex` defines it. xarray hands one over for `isel`/`sel` with
  `DataArray` indexers that share a dimension, indexers of two or more
  dimensions, and selections of a selection. Its arrays already have the
  broadcast shape of the result (`_arrayize_vectorized_indexer` turns the
  slices of a lazy selection into arrays too), so the backend cannot avoid
  the key's own size. Each entry is turned into an array (a slice into its
  `arange`, on a dimension after the broadcast ones, as NumPy places it),
  and the method finds the result dimensions each array varies along (it
  compares the array with its first slice along each dimension). Arrays
  that vary along a common dimension, joined transitively, select points:
  their axes are passed as `points=`, one row per combination of the
  dimensions they vary along. The positions are checked and normalised as
  for a list: `IndexError` as in NumPy, negatives counted from the end, and
  any integer dtype and byte order, read-only or strided, copied to a
  contiguous `uint64` array. Every other array varies along dimensions of
  its own: it is read as a list of positions along its axis, as an outer
  key is, and its order and repeats are restored with `np.take`. A
  dimension no array varies along is a broadcast copy, made only when one
  exists. The result is then reshaped and transposed into the broadcast
  order. A key with no point axes passes no points: it is the outer read
  xarray would have made, without the pick. A broadcast shape with a 0
  reads nothing.

The `RustytreeBackendEntrypoint` builds a `_RustyDataStore` shim
around each `NodeData` and delegates to xarray's
`StoreBackendEntrypoint.open_dataset`, which runs the standard
`decode_cf_variables` + data/coord split + encoding/`set_close`
plumbing — no decode logic is reimplemented in rustytree. An
`open_datatree` of more than one group, and one with `lazy_indexes=True`,
repeats those few steps of `StoreBackendEntrypoint.open_dataset` itself for
each group, decoding through the plans (see [Decode plans](decode-plans.md)), so that
replayed decodes and the `LazyIndex` objects go into the `Dataset`. Tests
compare an open with plans and one without for every decoding option they
cover, and compare each group with what `StoreBackendEntrypoint` builds
with the default options.
`open_dataset(lazy_indexes=True)` and the merged root of a literal `group=`
subtree open still delegate and then call `attach_lazy_indexes` (see
[Lazy indexes](lazy-indexes.md)).
