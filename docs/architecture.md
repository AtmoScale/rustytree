# Architecture

## Why a Rust backend

`xr.open_datatree(engine="zarr")` is sequential at every level that matters
for object-storage latency:

- Per-group decode: `open_groups_as_dict` decodes one group at a time
  (xarray issue #10579, PR #10742).
- Per-coordinate index creation: one round-trip per coord.
- Per-time-variable dtype inference: two extra reads per time variable for
  CF datetime decoding (issue #11303, PR #11304; xarray 2026.12.0 made the
  metadata inference available as `CFDatetimeCoder(infer_dtype="metadata")`,
  which rustytree uses by default).
- No subtree pruning: `group=` is a literal path, not a glob pattern
  (issue #11196, PR #11302).

xarray's PRs above all fight Python-side: `asyncio.gather` + thread-pool
wrappers + `max_concurrency` semaphores reentering the GIL. `rustytree`
collapses that stack by owning the read path in Rust: one tokio runtime
for I/O (plus a second one that only decodes chunks, see
[Concurrency model](architecture/concurrency.md)), one FFI crossing with the GIL released, and `try_join_all` over async
store operations under the hood. The recursive multi-node walk, lazy
chunk reads via `RustyBackendArray`, the icechunk snapshot fast-path,
glob `group_filter=` filtering with pre-discovery prune, and non-recursive
single-Dataset opens are all shipped — see [`CHANGELOG.md`](https://github.com/AtmoScale/rustytree/blob/main/CHANGELOG.md)
for the per-PR breakdown.

## Primary target: icechunk-backed Zarr v3

The dominant use case is icechunk-backed Zarr v3. icechunk is **not** a
regular Zarr v3 store — chunks live at content-addressed hashed paths and
metadata lives inline in snapshot files, not at canonical `c/0/0` keys.
Reading icechunk requires icechunk's storage layer.

The official Rust adapter [`zarrs_icechunk`](https://github.com/zarrs/zarrs_icechunk)
exposes `AsyncIcechunkStore::new(session)` returning an
`AsyncReadableStorageTraits` impl. `rustytree` pins `icechunk = "=2.6.1"`,
`zarrs = "0.23.15"`, `zarrs_icechunk = "0.9"`.

icechunk reframes the bottleneck profile:

- **Snapshot file IS the consolidated metadata.** One GET fetches every
  group's `zarr.json` inline. Earthmover explicitly recommends
  `consolidated=False` against icechunk because the snapshot already plays
  that role.
- The N-groups × RTT problem (#10579) shrinks to N-groups × *parse* —
  parallelizable in Rust without GIL ping-pong.
- Per-coord round-trips and CF datetime decoding round-trips should remain
  real wins (to be confirmed by the eventual benchmark suite).

## How it works

- <a id="polymorphic-engine"></a><a id="open-path"></a><a id="glob-group_filter-filtering"></a><a id="performance"></a>[Opening a store](architecture/opening.md): the inputs, the walk of the groups, the open path, and where an open gains time.
- <a id="decode-plans"></a>[Decode plans](architecture/decode-plans.md): one CF decode per group layout.
- <a id="lazy-indexes"></a>[Lazy indexes](architecture/lazy-indexes.md): dimension coordinates read on first use.
- <a id="lazy-chunk-reads"></a>[Lazy chunk reads](architecture/reads.md): the array handle, chunk grids, and which chunks a read fetches.
- [Sharded arrays](architecture/sharded-arrays.md): reads of part of a shard, and when a shard index is kept.
- [Codecs](architecture/codecs.md): the codecs rustytree adds or replaces.
- [Python adapter](architecture/python-adapter.md): from xarray's indexing to the handle.
- <a id="concurrency-model"></a>[Concurrency model](architecture/concurrency.md): the runtimes, the limits, the memory of a read and the session cache.

```{toctree}
:maxdepth: 1
:hidden:

architecture/opening
architecture/decode-plans
architecture/lazy-indexes
architecture/reads
architecture/sharded-arrays
architecture/codecs
architecture/python-adapter
architecture/concurrency
```

## Module map

```
rustytree/
├── Cargo.toml                # rust-version = "1.95", edition = "2024"
├── pyproject.toml            # maturin build, xarray.backends entry point
├── CHANGELOG.md              # Keep a Changelog
├── README.md
├── docs/                     # this folder
├── src/                      # Rust sources
│   ├── lib.rs                # PyO3 module: registers open_datatree
│   ├── runtime.rs            # Shared tokio multi-thread runtime (OnceLock)
│   ├── logging.rs            # Opt-in stderr logging of icechunk requests (RUSTYTREE_LOG)
│   ├── store.rs              # filename_or_obj → AsyncReadableListableStorage
│   ├── icechunk_store.rs     # icechunk dispatch: unwrap Python Session, open a repository
│   ├── cloud_store.rs        # Plain stores on gs:// and https://
│   ├── redacted_store.rs     # A plain remote store whose errors do not hold its keys
│   ├── url.rs                # Parse URL / path inputs
│   ├── walk.rs               # Async hierarchy walk + glob prune
│   ├── node_location.rs      # Reading nodes whose names start with `__`
│   ├── positions.rs          # The listed positions of a read, 2 bytes each
│   ├── node.rs               # NodeData / VarMeta: per-group metadata snapshot
│   ├── array.rs              # ZarrsArrayHandle: lazy chunk reads via zarrs
│   ├── chunk_tasks.rs        # Chunks of one read as tasks; the decode runtime
│   ├── shards.rs             # Reads of part of a shard
│   ├── py_credentials.rs     # Refreshable credentials of icechunk-python sessions
│   ├── glob.rs               # group_filter= glob predicate (pre-discovery prune)
│   ├── dtype_dispatch.rs     # for_each_supported_dtype! macro
│   ├── error.rs              # RustytreeError (thiserror) + impl From → PyErr
│   ├── fixed_scale_offset.rs # numcodecs.fixedscaleoffset, as numcodecs decodes it
│   ├── numpy_types.rs        # data types zarrs lacks; dtypes read as bytes
│   ├── pcodec.rs             # numcodecs.pcodec, with the settings numcodecs writes
│   ├── python_codecs.rs      # codecs zarrs lacks, decoded with zarr-python
│   ├── scale_offset.rs       # scale_offset filter of Zarr v3, which zarrs lacks
│   ├── transpose.rs          # transpose codec of fixed-size dtypes, decoded in tiles
│   ├── zlib.rs               # numcodecs.zlib, with the settings numcodecs writes
│   └── test_support.rs       # Helpers shared by the unit tests
├── python/rustytree/         # Python package
│   ├── __init__.py
│   ├── backend.py            # RustytreeBackendEntrypoint + _RustyDataStore shim
│   ├── _decode_plan.py       # per-open decode plans (one decode per group layout)
│   ├── _gc_pause.py          # garbage collector off while a tree is built
│   ├── _indexed_tree.py      # lets xarray's default-index pass return at once
│   ├── _python_codecs.py     # decodes a chunk with zarr-python (python_codecs.rs)
│   ├── _index.py             # LazyIndex (lazy_indexes=True) and to_pandas_indexes
│   └── _array.py             # RustyBackendArray (xarray BackendArray adapter)
├── tests/
└── docs/demos/               # demo notebooks, also pages of the documentation site
```

The Python decode path is inline in `backend.py` via the
`_RustyDataStore(AbstractDataStore)` shim — `StoreBackendEntrypoint`
handles the CF decode + data/coord split + `set_close` / `encoding`
plumbing, so there's no separate `_decode.py`. In an `open_datatree` of
more than one group, and with `lazy_indexes=True`, `_node_to_dataset`
repeats those steps itself (see [Decode plans](architecture/decode-plans.md) and [Lazy indexes](architecture/lazy-indexes.md)).
