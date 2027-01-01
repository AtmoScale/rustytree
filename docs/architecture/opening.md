# Opening a store

## Polymorphic engine

`engine="rustytree"` resolves both icechunk and vanilla Zarr v3 stores
polymorphically at the store boundary, the same way `engine="zarr"` does
today. The input contract is **symmetric with
xarray's stock `engine="zarr"`**: users construct an icechunk
`Session` themselves and pass `session.store`, with full control over
branch / credentials / cache via the icechunk Python API. An icechunk
repository on S3 also opens from its URL when the caller names the version
(`branch=`, `tag=` or `snapshot_id=`, #289); no remote URL is ever probed to
find out what it holds.

| `filename_or_obj` | Rust store impl |
| --- | --- |
| `icechunk.IcechunkStore` (i.e. `session.store`) | `PySession.as_bytes()` → session cache (equal bytes reuse a live session; `Session::from_bytes` on a miss or when bypassed) → `AsyncIcechunkStore` |
| `icechunk.Session` directly | same path; `session._session.as_bytes()` |
| Local path to an icechunk repo (auto-detected) | `icechunk::storage::new_local_filesystem_storage` → `open_session` (below) → `AsyncIcechunkStore` |
| `s3://` URL with `branch=`, `tag=` or `snapshot_id=` | `icechunk::storage::new_s3_storage` → `open_session` (below) → `AsyncIcechunkStore`: one client, one read of the `repo` object, and one asset manager shared by the walk and the manifest preload, so one snapshot download. Handles carry `Session::as_bytes` of that session, except with static keys (`Pickling::StaticKeys`): those handles carry no `ReopenSpec` and refuse to pickle |
| Local path to a plain Zarr v3 store | `RangedReads` over `LocalFileSystem` wrapped in `LiteralNames` (`zarrs_object_store::AsyncObjectStore` for every read but one of a whole value or of a single byte range) |
| `s3://` URL to a plain Zarr v3 store | `RangedReads` over `AmazonS3` wrapped in `LiteralKeys` and, under a prefix, `object_store::prefix::PrefixStore` (as above); when the store has keys, inside `redacted_store::Redacting`, which takes them out of its errors |
| `gs://` URL to a plain Zarr v3 store | the same, over `GoogleCloudStorage` (`src/cloud_store.rs`) |
| `https://` or `http://` URL to a plain Zarr v3 store | `RangedReads` over `HttpStore` wrapped in `LiteralKeys`, which refuses every listing; inside `Redacting` when the URL has a query string |

`open_session` (`src/icechunk_store.rs`) returns the session that icechunk's
own `Repository::open` and `readonly_session` return, and starts the same
manifest preload. Those two calls each ask for the `repo` object, one after
the other (up to icechunk 2.6.0 both downloaded it; from 2.6.1 the second is a
conditional request). `open_session` asks once, with icechunk's public
`fetch_repo_info_from_path` (`read_repository`), and builds the session from
icechunk's public parts (`RepoInfo`, `RepositoryConfig`, `AssetManager`,
`VirtualChunkResolver`, `Session::create_readonly_session`). A Rust test
compares the serialized session with icechunk's own: the configuration, the
storage settings, the limits of the asset manager, the virtual chunk resolver
and the snapshot id. The preload is not part of those bytes.
`preload_manifests` is a copy of icechunk 2.6.1's private function: stub tests
compare its requests with icechunk's, and an icechunk bump compares the code
by hand ([Bumping icechunk](../contributing.md#bumping-icechunk)). A version-1
repository has no `repo` object: it opens through icechunk's two calls, after
the request that finds this out, which costs it one more round trip. So does
the `KeyError` for a repository that is not there.

An anonymous `s3://` open keeps what it read as a `LiveRepository` (the
storage with its HTTP client, the `RepoInfo` and its `ETag`, the configuration
and the asset manager), and the next one with the same key starts from it. This
is what an icechunk `Repository` a user keeps does for `readonly_session`: the
`repo` object is requested again with `If-None-Match`, and a 304 means the
`RepoInfo` still holds. A changed object replaces the entry and gets a new
asset manager, on the same client. So does the ninth different snapshot opened
(`SNAPSHOTS_PER_ASSET_MANAGER`). Without these two, the snapshots of a branch
that keeps moving, or of a loop over versions, would all be kept, up to
icechunk's own limits of 500,000 nodes and 15,000,000 chunk references.

The check of `repo` through the kept client never decides that an open fails
(`read_kept_repository`). When that read does not end within 5 s
(`KEPT_READ_TIMEOUT`), gives an error, or finds no `repo` object, the open goes
on with a new client, as a first open does. icechunk itself would wait 10
minutes on a connection that died without a word. Two limits:

- Only that check is bounded. Once it has passed, a snapshot, manifest or index
  value not read before goes through the kept connections with icechunk's own
  timeouts, so an open can still wait on another of them that has died.
- The 5 s include the download of a `repo` object that changed. On a link too
  slow for that, the read is cut and the new client downloads the object again,
  which can happen after every commit.

- The key is the storage as icechunk serializes it (bucket, prefix, options,
  kind of credentials) and a hash of the process environment, from which the
  AWS SDK takes a region, an endpoint or a proxy when it builds a client.
- Only anonymous opens are kept. With environment credentials the client keeps
  the keys it resolved, and each open must resolve them again; static keys
  would be in the key.
- A repository at the root of a bucket is not kept: there icechunk's storage
  looks up once which of two key layouts it has (`repo` or `/repo`), and a
  kept one would never see a repository made anew in the other.
- At most 8 are kept, least recently used dropped first. The switches of the
  session cache (see [Concurrency model](concurrency.md)) apply, and like it they are not fork-safe.

The four icechunk rows read one snapshot and the four plain rows a store
another process can rewrite: that is the store's `StoreContents`
(`src/store.rs`), decided where it is built (`WalkSource::contents`) and
carried to every array handle, and it decides how long a handle keeps the
shard indexes it reads (see [Sharded arrays](sharded-arrays.md)). For the icechunk rows
it carries the session the store reads through, which tells, per shard,
the virtual ones that can still change (#166).

Detection cues:
- **Python object**: `isinstance(obj, icechunk.{Session,IcechunkStore})` → bytes-roundtrip path.
- **Local string**: `<root>/repo` file + `<root>/snapshots/` directory → icechunk; otherwise vanilla Zarr v3.
- **`s3://` string**: an icechunk repository when `branch=`, `tag=` or `snapshot_id=` is given, vanilla Zarr v3 otherwise. Decided by the keywords alone, with no request.
- **`gs://` and `https://` string**: vanilla Zarr v3; `branch=`, `tag=` and `snapshot_id=` are refused.
- **Azure**: not yet supported.

Vanilla stores are Zarr v3 only, and Zarr v2 metadata the walk reaches is
refused: when the walk opens a group or lists an array whose metadata zarrs
read from `.zgroup` / `.zarray` (its `GroupMetadata::V2` / `ArrayMetadata::V2`
variant), the open raises `NotImplementedError` naming the path and pointing
to `engine="zarr"`, before any chunk is read. The check inspects metadata
zarrs has already read, so a v3 store pays no extra request. icechunk cannot
hold v2 metadata, so its snapshot path has no such check. A store whose root
is a bare v2 array has no root group for the walk to open and raises
`KeyError` instead.

Node names on a local plain store: `zarrs_object_store` turns a key into an
`object_store` path with `Path::from`, which percent-encodes non-ASCII bytes
and the characters `object_store` reserves (`` % # [ ] { } ^ ~ * ? | < > " ` ``,
the backslash, control characters), and `LocalFileSystem` keeps that
encoding in the file name it opens, while its listings report names as they
are on disk. `LiteralNames` (`src/store.rs`) decodes each path before it
reaches `LocalFileSystem`, so a key reads the file of the same name, as
zarr-python writes it (issue #123). `LocalFileSystem` cannot address a name
holding an ASCII control character at all, and the walk never drops such a
node silently. A walk that lists its parent fails the open with
`RuntimeError` naming it. A walk that takes it from consolidated metadata
(#199) builds it without a read, as `engine="zarr"` does, and the first read
of its chunks fails with the read's `ValueError` naming the key: at open
when the node is or holds a dimension coordinate of its own (the pre-fetch
of that coordinate; at load with `lazy_indexes=True`), otherwise at load. A
read of such a name that does not exist is "not found", so an absent
`group=` stays a `KeyError`.

Node names starting with `__` (issue #153): the Zarr v3 specification
reserves the prefix, and zarrs refuses such a node path (`NodePath::new`), so
`Group::async_open`, `Array::async_open` and `Array::new_with_metadata` fail
on such a node, and zarrs's child listing drops a child of the root named so
(`async_discover_children` filters prefixes starting with `__`) and fails on
a deeper one. zarr-python and icechunk read and list these nodes, and xarray
writes one: a variable named `None` is stored as the array `__values__`
(`NONE_VAR_NAME`), which `engine="zarr"` reads back as `None`; so does
rustytree, through the `AbstractDataStore` it subclasses. `src/node_location.rs`
holds the two pieces the walk uses instead:

- `locate(store, path)` returns `store` and `path` unchanged for every path
  zarrs accepts. For a path zarrs refuses only because a name in it starts
  with `__`, it returns `NodeRooted`, a read-only store rooted at the node
  (each key `k` reads `prefix + k` of the store; listings drop the prefix;
  every method of the store traits is forwarded, the ones with a default
  included), and the path `/`. The vanilla walk's group opens and builds,
  its array opens and builds, the icechunk walk's array builds and the
  reopen of a pickled handle go through it. The array handle keeps the node's own path, which
  it pickles (the state is still `(ReopenSpec, path)`) and names in errors,
  and roots its icechunk snapshot at the node, so the shard-index check of
  #166 looks up the chunk the read names under the node's path.
- `child_nodes(store, path, group)` finds a group's children as zarrs's
  `async_children(false)` does, with the same requests in the same order:
  the group's consolidated metadata when zarrs's
  `use_consolidated_metadata` policy uses it (`Children::Consolidated`,
  nested, see below), otherwise `listed_child_nodes`: one `list_dir` and,
  one child after the other, the child's metadata read as zarrs reads it
  (`zarr.json`, then `.zarray` / `.zgroup` with `.zattrs`); a prefix with no
  metadata is skipped, and a `__` name is kept (`Children::Listed`). An open of a
  store without such names sends the requests of
  `test_an_open_sends_the_requests_it_sent` in
  `tests/test_s3_plain_store.py`; one with them sends, name for name, the
  requests of the same tree with ordinary names. The icechunk walk lists from
  the snapshot and does not use it.
- The vanilla walk (`walk_with_ancestors`) reads each node's `zarr.json` once
  per open (#177). It opens the root group (`Group::async_open`), then
  lists every group it visits once (`discover_groups`, under the
  `max_concurrency` semaphore) and keeps the metadata the listing read: a
  child group is built from it (`Group::new_with_metadata`), and so is
  each array once every group is listed (`Array::new_with_metadata`, in
  `ListedGroup::into_node`). Both are first checked as zarrs's own open
  checks what it read (the node path, then any additional field marked
  `must_understand`; zarrs's check is private), so a node fails with the
  error its open gave. Before #177 the walk listed every group twice (to
  find the groups, then to open each) and opened every node again: on a
  store without consolidated metadata, each array's `zarr.json` was read
  three times and each group's four (the root's twice); zarr-python 3.4
  reads each array's twice and each group's three times (the root's
  twice).
- Consolidated metadata is trusted as zarr-python trusts it (#199). Where
  the walk starts (`start`, `Origin`): a walk from the root opens it; a
  walk from a group below the root (`group=`) reads the root's `zarr.json`
  first (one request, `node_location::read_root`), as xarray's zarr engine
  opens the root (`open_consolidated`) and then the group
  (`Group.__getitem__`). A root that is missing, does not parse, is not a
  Zarr v3 group, or that the store refuses for want of permission
  (`access_denied`: `object_store`'s 403 and 401, a local file the
  operating system refuses to open or to read) has no map, and the group is read from the store as before;
  any other storage error fails the open. That refusal is told by its kind,
  not its text (#211): `RangedReads::get` reads a whole value itself, with
  the one `GET` `zarrs_object_store` sends, and gives a refusal of it, or
  of its read of one byte range, as `StorageError::IOError` of kind
  `PermissionDenied` with the same text
  (`store::storage_error`), where `zarrs_object_store` hands every error on
  as `StorageError::Other` text. Each store says what a refusal is
  (`Refusals`): `object_store`'s `PermissionDenied` and `Unauthenticated`;
  on the local store also a generic error caused by the operating system's
  `PermissionDenied` (`EACCES` or `EPERM`) at any step, as
  `LocalFileSystem` reports a file it may not open or read. Before #211
  only an `EACCES` refusal of the open counted; a root refused with
  `EPERM`, or one that opens but whose read is refused, failed the open.
  An icechunk store's reads do not pass through `RangedReads`
  (`zarrs_icechunk` hands errors on as text), and its root is never taken
  as refused. The read is kept in a `RootCell`
  (a `tokio::sync::OnceCell`) of the Rust call, which a default
  `open_datatree(group=...)` makes once for the group and every ancestor
  it merges (the private `_ancestors=True`, #200; `walk_with_ancestors`):
  the first walk that needs the root reads it, and a walk that starts at
  the root builds it from that read (`group_from_metadata`), so the root's
  `zarr.json` is read once per open and every walk takes its nodes from
  the same map. That call makes the walks the open made before #200, a
  Python call each, in the same order: the subtree, then each ancestor
  alone (`recursive=false`: its arrays, and its children read to tell
  groups from arrays), closest first, each failing where it failed, with
  the same requests. One read is left out: each walk keeps the metadata of
  the group it started at (`read_start`), and the next ancestor's listing
  takes that child as read (`Earlier.known`, `listed_child_nodes`), where
  it read it again; so on a store without consolidated metadata each
  `zarr.json` is read once. On icechunk (`walk_icechunk_with_ancestors`)
  the call takes the ancestors from the session it already holds, where
  a repository path built a session per walk. When the start group
  has consolidated metadata, its own or the root's entry for it, every
  node below it is built from there (`Origin::Consolidated`,
  `consolidated_subtree`) and nothing else is read or listed; a `group=`
  the root's map does not hold is `RustytreeError::NotInConsolidated` (a
  `KeyError` that `store::name_not_found` does not rewrite), and one it
  names as an array is opened, failing as before. The read of the root
  for a `group=` keeps only the part of the map the open's walks need
  (`node_location::Cover`: the children of each group from the root down
  to the group, and every node of the group's subtree for a walk of it);
  `covered_root` parses the document with a `serde` visitor that skips
  every other entry as JSON (`IgnoredAny`), never as metadata, and the
  kept map is nested from the owned value. A later walk of the same open
  that the cover does not hold reads the root again for itself. A key of
  the map holding a name no node can have (empty, `.`, `..`) is never a
  node: it is kept at the group it names a child of, its names before the
  first such one, and refused with zarrs's error by a walk that takes that
  group's children (`Consolidated::refused`), as zarr-python refuses the
  opens of that group; an ancestor's walk within the open of a group below
  it leaves it out. `node_location::Consolidated`
  keeps the map in an arena (`Vec` of nodes, each child an index): one
  `zarr.json` can name a chain of groups thousands deep, and neither the
  build of the map, its lookup (`find`), its drop, nor the walk of a
  subtree taken from it (`consolidated_subtree`, a loop with an explicit
  stack, pre-order) recurses over that depth. Only the nesting of maps
  inside entries recurses, which `serde_json` bounds at 128 levels. Each
  group's own `consolidated_metadata` field is taken out of its metadata
  once nested (unless marked `must_understand`, which the group's build
  then refuses as zarrs's open does), so the map's values are held once.
  It nests the map as zarr-python's
  `ConsolidatedMetadata.from_dict` does: zarr-python writes it flat, one
  key per descendant, a group's entry with an empty map of its own, so a
  group's children are the keys one level below it; a nested entry no key
  names a child of keeps its own map, a top-level entry's is always
  replaced. Without consolidated metadata at the start, the walk lists as
  above, and a group below it with consolidated metadata of its own takes
  its arrays from it, and its child groups are named by it at every depth,
  each read from the store (`Origin::Named`, which carries the group's
  node in that map): xarray finds the groups by walking the ones that
  map built (`_iter_zarr_groups`) and reads each from the store
  (`Group.__getitem__` of the group it opens). A group named so takes its
  arrays from its own map, else from a listing; the listing's child groups
  are not walked, but a child the map names that the listing read is built
  from the metadata the listing read, not read again. So a map older than the store opens as it was written, as with
  `engine="zarr"`: a node added later is missing, a removed one is still
  there (its chunks read as the fill value), and shapes and attributes are
  the map's. `consolidated=False` (`Origin::Start { trust: false }`) does
  not read the root's map and lists the start group, its own map dropped,
  as xarray's `consolidated=False` does; a group below it keeps its own.
  Every node built from consolidated metadata is checked as one built from
  a listing (the node path, `must_understand`, Zarr v2). Before #199 the
  walk used consolidated metadata only to list a group's children and
  opened each child, reading every node's `zarr.json` and listing every
  group below the root (xarray writes the map on the root only): 41 reads
  and 10 listings for the 41-node store of #199, against zarr-python's one
  read.

  A `__` directory is read as one with any other name, where zarrs skipped
  it unread (a child of the root) or failed on it (deeper down). One with no
  metadata costs the three metadata reads (`zarr.json`, `.zarray`, `.zgroup`)
  each time its parent is listed (once per open), and is skipped. One holding Zarr v2 metadata or a
  bad `zarr.json` fails as under an ordinary name
  (`test_zarr_v2_metadata_under_a_reserved_name_is_refused_as_under_any`):
  a `.zgroup` fails a tree open (the Zarr v2 `NotImplementedError`) but not
  `open_dataset` of its parent, which skips child groups; a
  `.zarray` fails both; so does a `zarr.json` that does not parse or holds
  Zarr v2 metadata (`RuntimeError`). `engine="zarr"` ignores the `.zgroup`
  and `.zarray` in a v3 tree. These names are deliberately not
  special-cased.

`s3://bucket/prefix` stores (issue #135): `AmazonS3Builder` takes only the
bucket from an `s3://` URL, so `build_vanilla_s3` gives it `s3://bucket` and
applies the prefix with `PrefixStore`, built from the literal prefix
(`Path::parse`). Listings come back relative to the store's root; a store at
the bucket root has no `PrefixStore`. Names have the same `Path::from` problem
as local ones, with a different last step: the S3 client percent-encodes the
path again for the request, so S3 was asked for the key with the first
encoding in it (`é/zarr.json` became the key `%C3%A9/zarr.json`).
`LiteralKeys` decodes each path before it reaches `PrefixStore` and the S3
client, which then encodes the literal key once. A key `object_store` cannot
represent (an ASCII control character) raises `RuntimeError`, and a prefix it
cannot represent (`a//b`, `.`, `..`, a control character) raises
`ValueError`. When the requested group is missing, the `KeyError` names the
object, `s3://bucket/prefix/<group>/zarr.json`.

`gs://` stores (`cloud_store::build_gcs`) are built the same way over
`GoogleCloudStorage`. With no credentials in `storage_options` or in the
environment, `object_store` asks the metadata server of a Google Cloud
machine for a token. Elsewhere that fails only after the client's 10 retries,
each up to a second, at two addresses. So the token comes from a second client
limited to 3 retries, and the error says to pass `anon`.

`https://` stores (`cloud_store::build_http`) are read with plain `GET`s. A
web server has no listing, so `LiteralKeys` refuses one without sending a
request, and the walk works only where it lists nothing: a start group with
consolidated metadata, or one below a root that has it. `object_store`'s own
listing is a WebDAV `PROPFIND`, which static servers refuse, some with a 501
that the client retries for minutes. The query string of the URL goes out with
every request (`HttpStore` keeps it when it adds the key to the path).

The cross-extension Session unwrap goes through `PySession.as_bytes()`
(msgpack-serde) and, on a session-cache miss or with the cache bypassed,
`icechunk::session::Session::from_bytes()`. Both
crates link the same icechunk minor so the format matches. PyO3 type
extraction can't reach across cdylibs, so the bytes path is the only
way to hand a live Session from icechunk-python to rustytree without
re-opening the repo.

## Open path

```text
Python: xr.open_datatree(filename_or_obj, engine="rustytree", ...)
        (or xr.open_groups(...): the same path up to step 7)
   │
   ▼  (xarray: its registry after `import rustytree`, else the entry point)
RustytreeBackendEntrypoint.open_datatree           [python/rustytree/backend.py]
  (.open_groups_as_dict; both walk with _walk_groups, steps 1 to 6)
   │  • Globs come only through `group_filter=`; `group=` is literal
   │  • Normalise `group=` with zarr-python's `normalize_path` rule
   │    (backslash is a separator, empty segments dropped, `ValueError`
   │    on a `.`/`..` segment), joined onto `/` first for open_datatree
   │    and open_groups, not open_dataset (docs/usage/groups.md, `group=` and
   │    `group_filter=`)
   │  • Translate Session/IcechunkStore inputs to bytes via
   │    PySession.as_bytes() — cross-extension handoff
   │
   ▼  (one PyO3 call, GIL released around `Python::detach` + block_on)
_rustytree.open_datatree(source, *, group, branch, tag, snapshot_id,
                         storage_options, max_concurrency, recursive, glob,
                         eager_coords, drop_variables, consolidated,
                         _ancestors, _compared_coords)
   │  • _ancestors: private, open_datatree(group=) with
   │    include_ancestor_coords only: walk each ancestor of `group`
   │    too (recursive=False), in the same call
   │  • _compared_coords: private, open_datatree(lazy_indexes=True)
   │    only: see step 3
   │
   ▼  Rust: runtime.block_on(...)
1. Build WalkSource:
     • bytes      → cached_bundle_from_session_bytes (session cache,
                    else Session::from_bytes)
     • local path → auto-detect icechunk vs vanilla
     • s3:// URL  → with branch / tag / snapshot_id: icechunk
                    (icechunk_store::open_session);
                    otherwise vanilla S3
     • gs:// or https:// URL → vanilla
2. walk::walk_recursive(source, root, max_concurrency, recursive,
                         consolidated, ancestors, glob, eager_coords,
                         drop_variables)
     • Icechunk: snapshot walk via Session::list_nodes (fetches the
       snapshot on a new session; in memory on a cached one)
       (one parse per group from `user_data`)
     • Vanilla: start (root's zarr.json first for a group= below the
       root, read once per call through the RootCell; its map parsed as
       JSON whole, but only the entries the walk's Cover needs built:
       the group's subtree and its ancestors' children); below a start
       group with consolidated metadata every node is built from it,
       nothing else read; a map key no node can have refuses the walks
       that take its group's children alone; otherwise discover_groups
       (recursive Box::pin + try_join_all), gated on a 32-permit
       semaphore, then each group's arrays built from the metadata the
       listing read (each zarr.json read once)
     • Glob predicate prunes subtrees that can't match (vanilla:
       skips their listings; icechunk: skips
       Array::new_with_metadata)
     • recursive=False short-circuits to a single NodeData
     • ancestors: the subtree, then each ancestor alone, closest
       first, its listing taking the group the walk before read as
       read; nodes returned in that order
3. eager_phase: parallel try_join_all over 1-D self-named coords
     (gated on the same semaphore), numeric and vlen string, only when
     eager_coords is true and within their element caps. With
     eager_coords false and _compared_coords true, only a group's own
     copy of an ancestor's coord, and the ancestor's
     (compared_coords): step 8 compares them by value. Never a
     dropped var (drop_variables), a var in a group the glob
     post-filter drops (step 5), any other vlen string var, or a
     fixed-width <U string coord
4. Build PyDict[path → {path, attrs, vars: [{name, dims, dtype,
   shape, attrs, sig?, handle, eager_data?}]}]
   │
   ▼  Back in Python (RustytreeBackendEntrypoint)
5. If glob → _filter_by_glob(tree, pattern) — PurePosixPath.match
   plus auto-include ancestors
6. If literal `group=` not in tree → KeyError; open_datatree takes the
   ancestors it merges (step 8) out of the same tree (an ancestor not
   in it → KeyError); the Rust call has returned, so the root's map is
   let go before anything is decoded
7. _group_datasets: for each (path, node):
     • _RustyDataStore(node, plans) — AbstractDataStore shim
     • one group: StoreBackendEntrypoint.open_dataset(store, ...)
        → decode_cf_variables, data/coord split, set_close, encoding
     • more than one group: the same steps in `_node_to_dataset`, the
        decode replayed or recorded (see *Decode plans*)
8. open_groups_as_dict returns the groups          → dict[str, Dataset]
     (keys relative to a given `group=`, "." for the group itself).
   open_datatree re-roots a literal `group=`, merges (by default) its ancestors'
   variables that fit (`_merge_ancestors`), then
   _datatree_from_groups(groups)                     → xr.DataTree
     (one node per group, attached to its parent through the
     `children` setter; as `datatree_from_dict_with_io_cleanup`,
     without its second copy of every node; on any error it rebuilds
     with that helper, so the error is `from_dict`'s own)
```

When the caller passes a literal `group=/foo`, the rust walk
surfaces absolute paths (`/foo`, `/foo/bar`, …) and the entrypoint
re-roots them at `/` to match xarray's subtree contract. Glob
results stay rooted at `/` — matched paths can span siblings without
a common non-root prefix.

## Glob `group_filter=` filtering

Globs come only through `group_filter=` (xarray PR #11302's keyword);
`group=` is always a literal path, metacharacters included. Matching uses
`pathlib.PurePosixPath.match` as the source of truth, with every
ancestor of a matched path auto-included, so that each ancestor keeps its
own data and attrs and the matched groups inherit its coordinates (a
missing ancestor would become an empty node).

The Rust `GlobPredicate` (`src/glob.rs`) is a *conservative* prefix
predicate: it parses absolute `*`-only patterns into per-segment
matchers and prunes subtrees that can't match before the walk
descends into them. Patterns containing `?` or `[` (which our hand-
rolled per-segment matcher doesn't fully implement) fall back to
"no prune" — the Python post-filter still applies them correctly,
just without the structural speedup.

The `//`-collapse rule applies on both sides: `parse` filters empty
pattern segments to mirror `PurePosixPath`'s coalescing of `//`
runs, and `_normalize_literal_group` drops empty segments of a literal
`group=` (zarr-python's `normalize_path` rule, see docs/usage/groups.md) so
canonical-form mismatches can't produce a missing-key lookup.

## Performance

The KLOT measurements are in
[Performance](../performance.md#klot-measurements).

The S3 win has multiple stacked drivers, each shipped as its own PR
(see `CHANGELOG.md`):

- **Cross-group parallelism** ([#12]): xarray opens the groups (107
  when measured) sequentially through `IcechunkStore`'s `SyncMixin`,
  paying ~470 ms per group (xarray's own cost over the network; no
  rustytree build involved). The recursive walk fans them out through
  one tokio runtime with `try_join_all` and a 32-permit semaphore.
- **Probe pipelining** ([#13]): the icechunk-vs-vanilla auto-detect
  HEAD on `<prefix>/repo` races alongside `Repository::open` rather
  than running before it.
- **Parallel eager fanout for self-named dim coords** ([#15]):
  xarray's `_maybe_create_default_indexes` post-pass reads every
  self-named 1-D coord on every node to build pandas Index objects.
  Pre-fetched in parallel from Rust (gated on the same semaphore)
  it's resident memory by the time xarray touches it.
- **Metadata-only datetime dtype inference** ([#15]): default time
  decoding infers each CF time variable's dtype from its `units`,
  `calendar`, `use_cftime` and `time_unit` instead of reading its first and
  last values. Since xarray 2026.12.0 (xarray PR #11304) this is xarray's
  own `CFDatetimeCoder(infer_dtype="metadata")`, which `backend._time_decoding`
  passes for default time decoding; xarray still reads the two values where
  metadata cannot decide. Releases up to 0.6.x got the effect by swapping
  xarray's private `_decode_cf_datetime_dtype` for a version that decoded
  two synthesised zeros, around each group's decode, with a process-wide
  cache of the results (PR #125); that swap was not thread-safe and is gone.
- **One decode per group layout** (PR #149): an `open_datatree` of more
  than one group runs xarray's `decode_cf_variables` once per distinct
  group layout and replays it for the other groups of
  that layout (see [Decode plans](decode-plans.md)); a layout whose CF time dtype xarray
  reads from values is decoded group by group.
- **No `dask.array` import from eager values** (PR #125): eager values
  reach xarray wrapped in `NumpyIndexingAdapter` (which xarray wraps a
  bare array in anyway), so xarray never asks whether one is a dask array,
  a check that imports `dask.array` when dask is installed. No open
  imports dask (with xarray >= 2026.12.0; before it, xarray's default-index
  pass converted every dimension coordinate with `to_numpy`, which asked
  whether it is a dask collection and so imported `dask` on a default
  open). xarray's own checks still import
  dask later, at the first read of a coordinate (`dask`) or the first
  label-based selection (`dask.array`), so the import is moved out of the
  open, not removed.
- **icechunk snapshot fast path** ([#19]): for icechunk inputs,
  metadata is read from the session's snapshot (fetched on a new
  session's first `list_nodes`, in memory on a cached one) rather than via
  per-node `Group::async_open` / `Array::async_open` round-trips —
  ~1.5 s → ~350 ms on KLOT (release build, network-bound).
- **Non-recursive walk for `open_dataset(group=literal)`** ([#22]):
  skip walking siblings/descendants when the user wants only one
  group as a flat Dataset.
- **Glob pre-discovery prune** ([#25]): glob `group_filter=` patterns
  compile to a conservative prefix predicate; subtrees that can't
  match are skipped before they are listed (vanilla) or built with
  `Array::new_with_metadata` (icechunk).
