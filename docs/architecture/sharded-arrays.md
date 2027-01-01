# Sharded arrays

*Sharded arrays* (#160). An array whose only codec is `sharding_indexed`
is read shard by shard, as zarr-python 3.4 reads it (`src/shards.rs`). A
shard whose inner chunks the selection all touches (it need not cover
them whole) is read whole with one request, as any other chunk. When the
read touches other shards too without being exactly a set of whole
shards (a whole shard plus a slot of the next, or every inner chunk of
two shards cut by a stepped or listed selection or by points) and an
inner chunk holds at least 4 KiB decoded (counted in the read's element
type, a `String` as its own 24 bytes), the shard's index is taken from
the fetched bytes and each inner chunk is decoded on the decode runtime,
as the inner chunks of a partial read are, in at most 64
tasks a shard, a batch of inner chunks one after the other in each
(`read_whole_shard`, #193, #208); zarrs is not asked to decode the shard
whole, which made a buffer the size of the shard, converted it into a
second and gathered the selected elements into a third. The parts of
each batch go to the calling future as soon as the batch is decoded,
through a channel of at most 4 waiting values (`Parts`,
`PARTS_IN_FLIGHT` in `src/chunk_tasks.rs`), and are copied into the
output while the rest of the shard decodes, when what the read takes
from the shard outgrows it by more than the batches that can wait
(`streams_batches`); otherwise, as for a small share of a shard,
all together once the last is decoded (#212). An uncompressed shard (its
inner chunks' only codec is `bytes`) of which the read takes at least half
is not decoded into parts when the read touches at most two shards
(`MOST_COPIED_SHARDS`) and is not pointwise: the calling thread copies from the fetched shard
into the output, converting at most 64 KiB at a time (`copies_stored`,
`Stored`; #212, #243), also when it is the read's only shard. A shard of
smaller inner chunks is decoded whole by zarrs on the decode runtime, as
before: many
small inner chunks decode faster that way than as tasks. A sweep of
`float32` shards of 64 to 16,384 inner chunks of 32 B to 1 MiB (shards up
to 64 MiB, uncompressed and zstd), each read as a shard plus one element
from a local-disk store, timed as the median of 15 reads in one fresh
process, three runs, on release builds of this change and of the commit
before it on a 12-thread Intel i7-9750H laptop: by inner chunk, batched,
was as fast or faster from 4 KiB up, and up to 3 times slower at 256 B
and below. A shard that is the read's only one, touched in every inner
chunk but not covered, is fetched on the calling thread and its inner
chunks are decoded as above when that holds less memory by the estimate of
`LoneShard` (`read_lone_shard`, #210; measured in the memory notes of [Concurrency model](concurrency.md)).
When it does not, when the read covers its only shard exactly, when the
read is exactly a set of whole shards, and for any read of an array with a codec around
`sharding_indexed`, zarrs decodes each shard whole. An index entry that
puts an inner chunk outside its shard fails such a read with a
`ValueError`, in zarrs's words, also for the inner shards of a shard of
shards. zarrs before 0.23.15 panicked on an entry whose end wraps `u64`,
so rustytree used to decode and check every index before zarrs did (#210);
`Cargo.toml` now asks for 0.23.15 instead. A read of
exactly whole shards of a variable-length dtype, which zarrs's own read
served, is read by `read_whole_vlen_chunks` in the same way, on the
calling thread. Of any
other shard the read fetches the shard index (a suffix range of the
index's size, or a range from the start when `index_location` is
`start`) and then only the inner chunks holding a selected position,
stepped selections and lists of positions included: their byte ranges, sorted by offset, are
joined into one request while the gap between two is at most 1 MiB and
the joined request at most 16 MiB (zarr-python's
`sharding_coalesce_max_gap_bytes` and `sharding_coalesce_max_bytes`), and
up to 10 such requests of a shard run at once. Each inner chunk is
decoded on the decode runtime with the inner codec chain, and only its
selected elements come back. The index is decoded here
(`Shards::decode_index`), not by zarrs, which refuses all of it for one
entry whose end wraps `u64`: as in zarr-python, a corrupt entry fails
only a read of its own inner chunk. Two cases are stricter than
zarr-python, before and after that change: in a shard of shards, zarrs
decodes an inner shard whole, so a corrupt entry in the inner shard's
index fails every read of that inner shard; and an entry of an
uncompressed inner chunk whose length runs past the shard's end raises,
where zarr-python may read to the end instead. An inner chunk the index marks as never
written, a shard with no index (never written) and a shard that is gone
by the time its inner chunks are read all read as the fill value. Before
#160 a read of one 0.26 MB inner chunk of a 16.8 MB shard read the whole
shard (measured on a 12-CPU laptop with release builds, local store,
medians of 15 fresh opens: 16.8 MB and 11 to 12 ms, against 0.26 MB and
0.5 ms after, and 0.27 MB and 1.5 ms for `engine="zarr"`).

Within one read each shard's index is read once (a read asks for each
shard once). Whether it is kept after the read depends on the store
(`StoreContents`, decided where the store is built; see
the store table of [Opening a store](opening.md#polymorphic-engine)):

- On icechunk (a repository path, a session, or a handle revived from a
  pickle of one) a `ZarrsArrayHandle` keeps the indexes it reads for its
  life, so a time series read one slot at a time through one handle reads
  each index once (zarr-python reads it on every read). rustytree's
  session reads one snapshot: it opens its own (a read-only session at
  the requested branch tip, tag or snapshot for a local path or an
  `s3://` URL, `Session::from_bytes` of the session's bytes otherwise) and never writes through it, and icechunk writes every chunk
  to a new object, never over an old one, so a commit made since leaves
  what the handle reads, indexes included, as it was. A session's bytes,
  taken when the dataset is opened, carry its uncommitted writes as they
  were then; writes made on the live session after that do not reach the
  handle. The exception is a virtual shard (part of an object outside the
  repository), whose object can be rewritten like a plain store (#166).
  The decision is made per shard when its index is read
  (`Snapshot::chunk_is_fixed` and `payload_is_fixed` in `src/store.rs`):
  the handle looks the shard's reference up in the session it reads
  through (after the index read, which loaded the manifest into
  icechunk's cache, so the lookup normally sends no request: only if
  icechunk evicted that manifest from its cache since the index read),
  and keeps the index of a native or inline shard, of a virtual shard
  whose reference pins its object's `ETag`, and of one whose reference
  pins a modification time `T`, when the index read started more than
  `LAST_MODIFIED_MARGIN` (an hour) after `T + 1 s` by this machine's
  clock. icechunk refuses to
  read an object modified after the pinned second (with
  `the checksum of the object owning the virtual chunk has changed`), and
  its HTTP-style and storage-backed fetchers compare the modification time
  floored to a second, so a rewrite stamped at or before `T`, or within
  the second after it, still reads with no error; past the margin, any
  later rewrite is stamped later than that. The guarantee assumes that
  how far the store's clock lags this machine's plus how long a write
  takes to become visible after the store stamps it (S3 stamps an upload
  when it starts) is no more than the margin: the two share the one hour
  (a 15-minute skew leaves about 45 minutes of upload); an object whose
  modification time is set back on purpose (a local file with a forged
  mtime) is outside what a last-modified pin protects, for icechunk as for
  rustytree. Every other virtual shard (no pin, or a pin within the margin
  or in the future), a failed lookup and a reference of an unknown kind
  keep nothing: the index is read on every read, as on a plain store. The
  decision is not remembered, so a pin too recent for one index read is
  kept by a read that starts once it is old enough. Through a kept index,
  any read that fetches a rewritten pinned shard's bytes fails instead of
  reading them at old offsets; a read the kept index answers alone (an
  inner chunk it lists as never written) reads the fill value,
  as the referenced version of the object holds it. The indexes are kept
  up to 1 MiB per handle, each counted with 256 bytes for keeping it, the
  least recently used dropped first (the one just read is always kept).
  They are not pickled: a handle revived on a worker starts with none,
  and decides per shard through the session it reopens.
- On a plain store (local or `s3://`), which another process can rewrite
  while the dataset is open, each read reads the indexes it needs again,
  as zarr-python does, and drops them after. Kept across reads, an index
  read before a rewrite would read the inner chunks at their old offsets:
  another inner chunk's values, with no error (the review of #161
  reproduced it). This costs one ranged request per shard per read, of
  16 bytes per inner chunk plus a checksum: for one slot of the 64-slot
  shard of the issue's case, read 64 times through one handle, 1028
  bytes and at most 0.06 ms more per read on a 12-CPU laptop (release
  builds, per-read medians of 12 opens, 3 rounds: 0.37 to 0.42 ms
  against 0.36 to 0.37 ms for a build patched to keep the index);
  on object storage, one more round trip per read.

`read_selection` on its own (the walk's eager pre-fetch) keeps the
indexes for the one read.

zarrs's own partial shard read (`AsyncShardingPartialDecoder`) was not
used: it fetches each inner chunk with its own request, decodes them on
the polling thread, and keeps nothing between reads unless its unbounded
per-shard cache is held.

On a plain `object_store` store (local or `s3://`), `zarrs_object_store`
asks for an object's size (a `HEAD` request) before every read of part
of it, so a partial shard read was four requests where zarr-python sends
two. `RangedReads` (`src/store.rs`) sends a read of one byte range as one
ranged `GET` instead (an offset and length, an offset, or a suffix, as
zarr-python sends them), with a missing object read as absent, and a
read of a whole value as `zarrs_object_store` sends it (one `GET`), so
that a refused read keeps its kind (#211); every other read goes through
`zarrs_object_store`. On icechunk each byte range
is one ranged read of the chunk's object (icechunk translates it into the
object's own offsets).
