# Concurrency model

- Two process-global `tokio::runtime::Runtime`s, each created via
  `OnceLock` and never torn down: the main runtime (`runtime.rs`,
  multi-thread, default workers, at most `BLOCKING_THREADS` = **64**
  blocking threads, see below) runs the discovery walk and the I/O of
  lazy chunk reads; the decode runtime (`chunk_tasks.rs`, one worker per
  logical CPU, at most 16) runs only CPU work, chunk decodes and the
  icechunk walk's array builds, and is built on the first read of several
  chunks or of a shard inner chunk by inner chunk, or the first icechunk
  open of a group holding arrays.
  Neither is fork-safe.
- The icechunk walk builds each group's arrays from the snapshot
  (`Array::new_with_metadata`: CPU work, no I/O) as one job per group on
  the decode runtime, at most one per logical CPU (and 16) at once (#137).
  Before #137 each group was a `spawn_blocking` job, all started at once,
  and tokio's blocking pool started a thread for nearly every group: 236
  threads in the process right after an open of a 185-group remote tree,
  on a 12-CPU laptop. On a local 200-group icechunk repository opened by
  path (1200 arrays, same laptop, release builds, medians of 8 fresh
  processes) the peak during the first open went from 261 to 82 threads;
  the walk took 9 ms instead of 12 ms, and the open as a whole (0.37 to
  0.38 s) did not
  change. On a local store the eager pre-fetch still starts blocking
  threads (16 to 71 `rustytree-tokio` threads in that case, 12 of them the
  workers): `object_store`'s `LocalFileSystem` runs every file read on
  tokio's blocking pool, which a remote store's reads do not use. The
  vanilla walk of a local plain Zarr store reads its metadata files the
  same way; #146 caps that pool (next item).
- The main runtime's blocking pool keeps at most `BLOCKING_THREADS`
  (**64**, a constant in `runtime.rs`) threads (#146); tokio's default is
  512. `object_store`'s `LocalFileSystem` runs every file operation of a
  local store (plain Zarr or Icechunk) as a `spawn_blocking` job on it, a
  `get` as two (open, then read). The vanilla walk's listings read each
  child's `zarr.json`, as many listings at once as the walk semaphore
  allows (below); below consolidated metadata it reads nothing. Before
  #146 and #177 the walk read the
  `zarr.json` of every discovered group and array at once, so a local open
  started a thread for most of those reads. Jobs beyond the cap wait in
  tokio's queue, which they share with icechunk's own `spawn_blocking`
  jobs (asset decodes) and hyper's DNS lookups. zarr-python runs all local
  file I/O on one executor of `min(32, CPUs + 4)` threads
  (`zarr.core.sync`, `threading.max_workers`). The cap is at least
  `READ_CONCURRENCY` (a compile-time assertion), so the up to 32 chunk
  fetches of one read of an unsharded array never wait for a thread when
  nothing else runs. A read of a sharded array by inner chunk keeps at
  most 40 ranged requests in flight (4 shards of `RANGE_CONCURRENCY` = 10,
  from zarrs's split of the 32 between shards and inner chunks, checked by
  a test in `runtime.rs`), also under the cap.
  Measured on a 12-CPU laptop (release builds, medians of 8 fresh
  processes, main and the cap alternated): the first open of a local
  200-group plain store (`benchmarks/synthetic_tree.py`) peaked at 112
  threads instead of 253 (226 to 360 over 16 runs), of a 61-group one at
  112 instead of 122 (103 to 221); open and walk times did not change
  beyond run-to-run noise (0.84 to 0.87 s and about 0.2 s of walk at 200
  groups), nor did caps of 32 or 128. A 64-chunk read of 84 MB from a local
  Zarr v3, sharded or Icechunk array read at the same speed (3.9 to 4.6
  GB/s, one thread or eight at once). Peak threads with eight reads at
  once: Zarr v3 132 instead of 300, Icechunk 132 instead of 249, sharded
  114.5 instead of 107; with one read, Icechunk 124 instead of 237, Zarr v3
  106.5 against 104 and sharded 67 on both.
- A `tokio::sync::Semaphore` (`max_concurrency=` kwarg of
  `xr.open_datatree`, default permits = **32**) caps the vanilla walk's
  group discovery (in-flight group opens and child listings) and how many
  eager pre-fetches of self-named coordinates run at once. It does not
  gate the build of each group's arrays once every group is listed (no
  request: each is built from the metadata its group's listing read or
  consolidated metadata gave), lazy reads after the open, or the chunks of
  one read.
- The whole walk is one `runtime.block_on(...)` from the PyO3 boundary;
  the GIL is held only for the final dict marshalling.
- A lazy read (`read_subset`) is one `runtime.block_on(...)` on the calling
  Python thread, with the GIL released. A future polled by `block_on` runs
  on that thread, so a read of several chunks does not stay in that future:
  each chunk is fetched in its own runtime task (`src/chunk_tasks.rs`) and
  decoded on a second runtime of rustytree's own, the decode runtime (one
  worker thread per logical CPU up to `MAX_DECODERS` = 16,
  `rustytree-decode`, built on the first read of several chunks or of a
  shard inner chunk by inner chunk, or the first icechunk open of a group
  holding arrays, see above), and the calling thread only waits and collects
  (#97). The main runtime's workers never decode, so they stay free to poll
  I/O. Decoding on tokio's blocking pool kept the workers free too, but
  spread the decodes over every pool thread, and each thread's allocator
  arena kept its last decode's buffers (measured on a
  12-CPU laptop: reading 0.9 MB cut from 200 chunks of 480 KB grew peak RSS by
  60 to 89 MB); on the decode runtime they stay on a fixed set of
  threads. At most `READ_CONCURRENCY` (**32**, a constant) chunks of one
  read are in flight at once, fewer for a codec chain that zarrs decodes in
  parallel within a chunk (sharding; a shard read by inner chunk has up to
  10 byte-range requests in flight, see [Sharded arrays](sharded-arrays.md)), and at most one
  decode per logical
  CPU (`available_parallelism()`, which follows cgroup CPU quotas), and
  never more than 16, of one read is running or queued at once (`Decoder`,
  a per-read semaphore, so one read's decodes never queue far ahead of
  another's). The cap of 16 bounds what a read holds in decoded form on
  any host; on a 12-CPU laptop, under the cap, it costs nothing, and its
  cost above 16 CPUs was not measured.
- What one read holds besides its output: the encoded bytes of the chunks
  in flight (up to 32), and per decode slot one chunk being decoded with
  its intermediate buffers. On the cut and stepped paths a decoded chunk
  that the selection takes only part of never leaves its decode thread:
  the elements the read selects are gathered there, and only they go back
  to be copied into the output; a decoded chunk that lies wholly inside a
  cut goes back as it is, being all selected (#193).
  Measured on a 12-CPU laptop: reading 48 MiB as 192 whole chunks grew peak
  RSS by about 60 MiB (`main`: 98 MiB, which holds the decoded bytes and a
  converted copy at once); reading 0.9 MB cut from 200 chunks of 480 KB, by
  11 to 17 MB (`main`: 3 MB, one decode at a time). The overhead scales with
  the number of decoders (one per logical CPU, at most 16), not with the
  size of the read: about 1 MB per decoder for that cut, so about 19 MB at
  the cap (extrapolated from the 12-CPU runs, not measured on a larger
  host). A read of exactly one whole chunk or shard of an integer or float
  dtype holds its output and the encoded chunk, not a second, converted
  copy (#179); `bool` and strings are still converted, as before. Reading
  one 32 MiB chunk, or one shard of 256 KiB inner chunks, of compressible
  `float32` grew peak RSS by 37 to 41 MiB from a local plain store and 42
  to 46 MiB from a local icechunk repository, against 64 to 68 and 69 to
  73 MiB before (release builds, 12-CPU laptop, a fresh process per read,
  three runs each; `tests/test_one_chunk_reads.py`). A shard's inner
  chunks decode on zarrs's rayon pool, one thread per logical CPU, and
  each thread adds a little to that peak (about 0.3 MiB here). A
  by-chunk read of several shards (one that is not exactly a set of whole
  shards) of an array whose only codec is `sharding_indexed` does not hold
  a decoded shard when the shard's inner chunks hold at least 4 KiB
  decoded each (#193, #208): a shard whose inner chunks it all touches is
  then decoded inner chunk by inner chunk. A shard of smaller inner chunks
  is still decoded whole, as is a shard read alone and exactly, one read
  alone in part that would not hold less by inner chunk (#210, below), each
  shard of a read of exactly whole shards, a shard of an array with a codec
  around
  `sharding_indexed`, and each shard of a whole-chunk read of a
  variable-length (`string`) dtype. A chunk that lies wholly inside a by-chunk read is copied into the
  output from its decoded buffer, not gathered into a new one first. The
  parts of such a shard go to the calling future batch by batch as they are
  decoded, and are copied into the output while the rest of the shard
  decodes, when what the read takes from the shard exceeds the fetched shard
  by more than the batches that can wait to be copied: the channel's 4
  (`PARTS_IN_FLIGHT`), the one being sent and one per decode slot
  (`streams_batches`, `Decoder::most_parts_waiting`; #212). What the read
  takes is counted from the selection, inner chunk by inner chunk
  (`ChunkSelection::selected_in`, `held_bytes`), not from the decoded inner
  chunks: a stepped or cut selection that touches every inner chunk but
  takes a small share of each holds only that share collected. Streamed, the
  read holds, besides its output, the fetched shard (until its last inner
  chunk is decoded) and those waiting batches, not every part. A shard whose
  taken elements do not outgrow its stored size by that margin, such as less
  than half of an uncompressed shard, or in the measured zstd and lz4 stores (64 MiB shards
  of 1 MiB inner chunks stored in 17.0 to 19.1 MiB) every 4th element or
  fewer, sends all its parts together once the last is decoded, as #208 did:
  streamed, it gained nothing and peaked higher, because the calling thread
  copies into the output more slowly than the decode threads decode, so
  batches wait, and each decode thread's allocator arena keeps the buffers
  it decoded. Measured on a 12-thread laptop (release builds of this change
  at `4c7a2d2`, of `main` at `b5711c9` and of `0d2c91d` before #208,
  `float32` from a local store, the growth of peak RSS in a fresh process,
  five runs each, builds alternating), this change against `main` and before
  #208: a shard plus one element, zstd, a 64 MiB shard of 1 MiB inner chunks
  94.7 to 103.4 (144.8; 142.2 to 142.5) MiB, of 4 KiB inner chunks 104.9 to
  112.9 (137.5 to 138.1; 131.3 to 131.5), a 32 MiB shard of 512 KiB inner
  chunks 50.5 to 51.6 (74.7; 72.9 to 73.4); blosc lz4 with shuffle, 64 MiB
  of 1 MiB inner chunks 101.3 to 109.3 (154.2 to 154.3; 148.5 to 148.8);
  every 2nd element of two such 64 MiB shards, zstd 112.3 to 118.4 (149.1 to
  151.1; 265.5 to 267.2), lz4 121.9 to 129.2 (153.6; 269.5 to 271.3);
  columns 0:512 of 1024 of two 64 MiB 2-D shards, zstd 113.1 to 116.2 (149.2
  to 152.1; 258.7 to 269.0), lz4 115.9 to 124.6 (153.7; 268.6 to 274.1). In
  these stores every 4th, 8th, 16th and 64th element and columns 0:64
  collect, as `main` does; zstd every 4th element peaked 88.3 to 89.9 (83.6
  to 88.2; 265.2 to 268.4) in those runs and 81.4 to 90.1 against 81.2 to
  89.9 in 20 more, the builds' order swapped each run. With #212 uncompressed
  shards stayed as with #208 and above their figure before it: 64 MiB of 1 MiB inner
  chunks 152.4 to 153.5 (153.0 to 153.3; 129.0 to 129.4), of 4 KiB inner
  chunks 135.7 to 136.7 (135.7 to 137.0; 130.5 to 130.8), 32 MiB of 512 KiB
  inner chunks 76.6 to 77.9 (77.4 to 77.8; 66.4 to 66.7). Since #346 a read of at least half of an uncompressed shard, in a read of at most two
  shards and not of points, is copied from the fetched shard on the calling thread, and holds that shard, its output and
  64 KiB (`copies_stored`). Measured on a 4-CPU cloud machine (release builds
  of #346 and of `main` at `f2b925e`, `float32` from a local store, the growth
  of peak RSS in a fresh process, three runs each), against `main`: a 64 MiB
  shard plus one element, in inner chunks of 8 MiB 129.1
  to 129.3 (184.6 to 192.7) MiB, of 1 MiB 129.2 to 129.4 (136.6 to 136.7) MiB. Reads of most of a shard were faster
  and every 2nd element about as fast: the median of 11 reads in a
  process, three processes each, the builds alternating: that
  shard plus one element, 1 MiB inner chunks, 52.7 to 53.6 ms (60.9 to 65.1);
  all but its last element, 51.8 to 54.9 ms (77.4 to 78.4); every 2nd element
  of it, 50.3 to 51.7 ms (48.4 to 50.2).
  Decoding the inner
  chunks of a compressed shard straight into the output, as
  `read_whole_chunks` decodes whole chunks, would leave no parts and no
  per-inner-chunk buffers, but needs a shared output and new `unsafe` (not
  done). A read of part of one shard
  that touches its every inner chunk is decoded the same way when that is
  estimated to hold at least 2 MiB less than zarrs's whole decode
  (`LoneShard`, `LONE_SHARD_MARGIN`; #210). The whole decode holds the
  decoded shard and, beside it, the larger of the fetched shard and a
  converted copy; by inner chunk, the read holds what it takes of the shard,
  the fetched shard and the parts that wait to be copied, or, where those are
  not streamed, all of them (of a pointwise read, with the row of each point
  once an inner chunk along the other axes), and the inner chunks being
  decoded. The waiting batches and the decode slots follow the CPU count (17
  and 12 on 12 CPUs), so the choice depends on the host, and on how large the
  shard is next to its inner chunks. On 12 CPUs, of zstd shards stored in
  27 to 30% of their size, all but the last element of a shard is read
  by inner chunk from 64 MiB of 1 MiB inner chunks, 32 MiB of 512 KiB, 16 MiB
  of 64 KiB and 8 MiB of 64 KiB, but decoded whole, as before, from 32 or 16
  MiB of 1 MiB, 8 MiB of 256 KiB and 4 MiB of 64 or 256 KiB; every 8th element
  is read by inner chunk from 32 MiB of 1 MiB, 8 MiB of 256 KiB and 4 MiB of
  64 KiB, and decoded whole from 16 MiB of 1 MiB and 4 MiB of 256 KiB. On 4
  CPUs all but the last element of 32 MiB of 1 MiB, and every 8th element of
  any of these, is read by inner chunk. Decoded whole on any host: any part of a shard of about 1 MiB or less, and
  over half of a shard of strings (the estimate leaves their text out, and all
  but one of 2,097,152 strings peaked higher by inner chunk).
  Measured (release builds of this change and of `main` at `df1da1a`,
  `float32` in a plain store on local disk, 12-thread Intel i7-9750H laptop
  also running other work, five runs each, the builds alternating), the growth
  of peak RSS over one read in a fresh process, this change (`main`), in MiB:
  all but the last element of a shard, zstd, 64 MiB of 1 MiB inner chunks 95.5
  to 97.9 (139.2 to 139.7), 32 MiB of 512 KiB 49.7 to 53.1 (70.2 to 70.7), 64
  MiB of 4 KiB 106.0 to 110.3 (129.1 to 129.6); blosc lz4 with shuffle, 64 MiB
  of 1 MiB 105.1 to 110.1 (145.0 to 145.4); every 8th element, 64 MiB of 1
  MiB, zstd 50.1 to 56.1 (139.5 to 139.7), lz4 58.1 to 58.3 (144.6 to 145.3),
  uncompressed 95.9 to 96.6 (128.2 to 128.3); every 2nd, uncompressed, 112.5
  to 116.0 (127.9 to 128.3). Every 16th row of two
  32 MiB shards grows 24 to 26 MiB instead of
  132 to 134 (release builds, 12-CPU laptop, three to five runs each). On icechunk, a
  chunk or shard stored in more than 12 MiB is held twice while it is
  fetched: icechunk splits the request (its `ideal_concurrent_request_size`,
  12 MiB by default) and collects every part before copying them into one
  buffer (icechunk 2.5.0; measured with icechunk-python alone, 31.8 MiB of
  growth for a 16 MiB uncompressed chunk, 16.4 MiB with the request left
  whole; #194).
- A read of one chunk, and a whole-chunk read of a variable-length dtype
  (vlen `string`), run on the calling thread as before, except that the
  inner chunks of a shard read inner chunk by inner chunk are decoded on the
  decode runtime, also when it is the only chunk touched. `max_concurrency`
  bounds group discovery and how many eager coordinate pre-fetches run at
  once; it does not bound the per-group metadata phase of the open, lazy
  reads after the open, nor the chunks within one read, and there is no setting for the read
  limit. Before #97 every chunk of a read was decoded on the calling
  thread, which capped one read at one core whatever `max_concurrency` was.

- A process-global session cache (`icechunk_store.rs`) keeps up to **8** live
  icechunk sessions, keyed by the exact session bytes, with least-recently-used
  eviction. `store::build_store_from_spec` goes through it, so a repeat open of
  the same `bytes` source and every per-array reopen after unpickling share one
  `Arc<RwLock<Session>>`: a new session (`Session::from_bytes` on a miss or
  when the cache is bypassed) fetches the snapshot on its first `list_nodes`,
  and a reused one already holds it. An `s3://` URL opened as an icechunk
  repository with anonymous or environment credentials also puts the session
  it opened in the cache, under that session's bytes, for the handles revived
  from its pickles. It replaces an entry with equal bytes
  (`LruCache::replace`), because the bytes do not say in which environment
  (keys, endpoint, proxy) that entry's client was built. So sessions with equal
  bytes share one live session, except that a URL open reads through its own
  (anonymous ones of a kept repository share its asset manager). Separate `Repository.open` calls of the same snapshot usually
  serialize to equal bytes, but can differ (for example for a repository with
  several virtual chunk containers, whose containers and credentials icechunk
  serializes from `HashMap`s); such sessions each get their own entry and gain
  nothing, and the cache stays bounded at 8 either way. The cache is a
  `std::sync::Mutex` that is never held across `Session::from_bytes` or an
  `.await`; a poisoned lock is recovered. `RUSTYTREE_NO_SESSION_CACHE` bypasses
  it and `rustytree.clear_session_cache()` empties it. Like the tokio runtime,
  cached sessions are not fork-safe. A second cache of the same kind keeps the
  repositories of anonymous `s3://` opens (`LIVE_REPOSITORIES`, see
  `open_session` in [Opening a store](opening.md#polymorphic-engine)); the same two switches apply to it.
