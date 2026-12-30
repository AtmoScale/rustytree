# Tuning and debugging

## Session cache

Opening an icechunk `session.store` (or a `Session`) hands rustytree the
session's serialized bytes. These carry the snapshot id and storage
configuration. They carry no fetched snapshot, manifests or connections.

To avoid fetching the snapshot again on every open, rustytree keeps the live
Rust-side sessions it builds in a process-wide cache. The cache is keyed by those
exact bytes:

- Opening the same session again in the same process reuses the live session.
  So the metadata walk skips the snapshot fetch and reuses warm connections and
  icechunk's asset cache. Reviving a pickled array handle goes through the same
  cache (see
  [Distributed compute](dask.md#distributed-compute-daskdistributed--coiled)).
- Up to **8** sessions are kept. The least recently used one is dropped when a
  ninth is opened.
- Sessions with equal bytes share one live session. Separate
  `Repository.open` calls of the same snapshot usually serialize identically,
  but can differ, for example for a repository with several virtual chunk
  containers. Each such session then gets its own entry and gains nothing
  from the cache. The cache stays bounded at 8 entries either way.
- Sessions taken from one already-open `Repository` object serialize
  identically. So open the repository once and call `readonly_session(...)` on
  it for each open. This keeps the cache effective, also for repositories whose
  separate opens serialize differently:

  ```python
  import icechunk
  import xarray as xr

  storage = icechunk.s3_storage(
      bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
  )
  repo = icechunk.Repository.open(storage)  # open the repository once
  tree1 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  # same bytes as tree1's session, so this reuses its live session
  tree2 = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
  ```
- A different snapshot, branch tip or credentials configuration is a different
  entry. So another kind of credentials, or other static keys, never reads
  through an old session. Refreshable credentials keep refreshing inside a
  cached session. rustytree only reads through cached sessions.
- Environment credentials (`from_env`) are the exception: the session's bytes
  say `from_env`, not which keys the environment held.
  - For a repository opened from its `s3://` URL, each open resolves the
    environment again, and its session replaces the cached one.
  - For a session you pass (`session.store`), a second session with equal bytes
    still reuses the first one's live session, even if you built it after
    changing `AWS_*` in the environment. It signs with the keys the first one
    resolved, until they expire.
  - A lazy array revived from a pickle in the same process reads through
    whichever session is cached under its bytes.

  Call `rustytree.clear_session_cache()` after changing the environment, or set
  `RUSTYTREE_NO_SESSION_CACHE`.
- An anonymous open of a repository from its `s3://` URL (`"anon": True`) also
  keeps the repository, with its connections. Up to **8** repositories are kept.
  The next open of the same URL and options asks S3 whether the repository
  changed:
  - If not, it reads neither the repository file nor a snapshot it has already
    read.
  - If it changed, the open reads the new file, so it always returns the current
    tip of a branch.

  See [Repeat opens of an `s3://` URL](#repeat-opens-of-an-s3-url).
- Set the environment variable `RUSTYTREE_NO_SESSION_CACHE` (to any value) to
  bypass both caches: every open then builds a fresh session.
- Call `rustytree.clear_session_cache()` to drop every cached session and
  repository. Arrays already opened keep their own reference to their session.

```python
import icechunk
import rustytree
import xarray as xr

storage = icechunk.s3_storage(
    bucket="nexrad-arco", prefix="KLOT", region="us-east-1", anonymous=True
)
session = icechunk.Repository.open(storage).readonly_session("main")

tree1 = xr.open_datatree(session.store, engine="rustytree")  # fetches the snapshot
tree2 = xr.open_datatree(session.store, engine="rustytree")  # reuses the live session
rustytree.clear_session_cache()                               # next open starts cold
```

Like the tokio runtimes, cached sessions are not fork-safe. A process forked
after an open must not reuse them. Use the `spawn` start-method (see
[Distributed compute](dask.md#distributed-compute-daskdistributed--coiled)).

### Repeat opens of an `s3://` URL

What an open of an icechunk repository from its URL reuses in the same process:

| Credentials in `storage_options` | Reused by the next open |
|---|---|
| `"anon": True`, below a prefix | The connections, the repository file if it did not change, and the snapshots and manifests already read |
| `"anon": True`, at the root of a bucket (`s3://bucket`) | Nothing |
| None (environment) | Nothing: each open resolves the environment again |
| `access_key_id` and `secret_access_key` | Nothing |

- With `lazy_indexes=True` and a version already read, the question whether the
  repository changed is the open's only request.
- A default open also reads its index coordinates again.
- An open of another branch, tag or snapshot id also reads its own snapshot.
- If that check does not finish within 5 seconds, the open starts again with a
  new connection, as a first open does. (A connection can die unnoticed, for
  example when a laptop sleeps or changes network.)
- What the open reads after the check has icechunk's own, much longer timeouts.
- The 5 seconds include downloading the repository file if it changed. On a slow
  but healthy link that download can be cut. The open then downloads the file
  again from the start. This can repeat after every commit.
- Memory: a kept repository holds at most 8 different snapshots, with the
  manifests read for them. The ninth starts again from none.
  - On KLOT (185 groups) one snapshot takes about 10 MB. So its repository holds
    up to about 80 MB, and eight like it up to about 640 MB.
  - Opening 40 KLOT snapshots one after the other took the process to 320 MB at
    most. That is in line with a run without kept repositories (340 MB).
- Those figures are for opens alone. The manifests of the variables you read
  afterwards come on top, up to icechunk's limit of 15,000,000 chunk references
  per repository.
- Open trees of one repository share this cache. So a tree you keep open can
  hold up to 8 snapshots (about 80 MB on KLOT). It can do so also after
  `rustytree.clear_session_cache()`, until the tree and its arrays are dropped.
- To reuse the connections with credentials, keep one icechunk `Repository`
  and pass `repo.readonly_session("main").store` for each open, as above.
- A kept repository is only for opens with the same options and the same
  environment variables.
- A change of an `~/.aws` file is not noticed. Call
  `rustytree.clear_session_cache()` after a change that matters to an anonymous
  open (a region or an endpoint).
- A repository in icechunk's version-1 format is not kept.

## Timing an open (`RUSTYTREE_TIMING`)

Set the environment variable `RUSTYTREE_TIMING` (to any value) to have
each open print where its time went to stderr, one line per span in the
form `[rustytree timing] <span>: <seconds>s`:

```bash
RUSTYTREE_TIMING=1 python my_open_script.py
```

| Span | What it covers |
| --- | --- |
| `session build` | For an icechunk `Session` or `session.store` input: looking up the session in rustytree's session cache and, on a miss (or with `RUSTYTREE_NO_SESSION_CACHE` set), building a new one with `Session::from_bytes` (no network I/O). For an `s3://` URL opened as an icechunk repository: connecting, opening the repository and resolving the branch, tag or snapshot, network included (the reads of `repo`) |
| `walk (metadata)` | The metadata walk over the groups and arrays being opened; on a new session it includes fetching the snapshot (see [Session cache](#session-cache)) |
| `eager phase` | The parallel pre-fetch of the small values xarray reads at open (self-named 1-D coordinates, unless `lazy_indexes=True`) |
| `marshal` | Converting the walk result into Python objects |

The variable is read once per process, the first time an open reaches a
span, and cached. Changing it later in the same process has no effect.
A line that cannot be written (stderr closed or a broken pipe) is
dropped and never fails the open. When the variable is unset, nothing
is printed and the behaviour of opens does not change.

An `open_datatree(group=...)` subtree open walks each ancestor group in the same
call (unless `include_ancestor_coords=False`), so it prints one set of spans.

`benchmarks/open_store.py` times repeated opens of a store on S3. See
`benchmarks/README.md`.

## Logging Icechunk requests (`RUSTYTREE_LOG`)

rustytree links its own copy of Icechunk, so the requests it makes do not
appear in the Icechunk Python package's `ICECHUNK_LOG` output. Set
`RUSTYTREE_LOG` to have rustytree print Icechunk's events to stderr:

```bash
RUSTYTREE_LOG=icechunk=debug python my_open_script.py
```

`icechunk=debug` shows the repository file, snapshot and manifest fetches.
Chunk fetches are logged at TRACE, so seeing them needs `icechunk=trace`.

When `RUSTYTREE_LOG` is unset or empty, `ICECHUNK_LOG` is used instead. So
`ICECHUNK_LOG=icechunk=debug` alone shows the requests of both packages. To
keep `ICECHUNK_LOG` for the Icechunk Python package but silence rustytree,
set `RUSTYTREE_LOG=off`.

The rules below govern rustytree's output only. The Icechunk Python package
reads `ICECHUNK_LOG` through its own filter, which applies a bare level to every
crate. So on the usual `session.store` path, `ICECHUNK_LOG=debug` or
`ICECHUNK_LOG=trace` makes that package print AWS SDK lines. These can
include custom header values and, depending on its AWS SDK version, the session
token. When the
output may be shared, prefer `RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`.

**Accepted values.** The value is a comma-separated list of entries. Each
entry is trimmed, and an empty entry (a trailing or doubled comma) is
skipped. Every other entry must be one of:

- a level: `off`, `error`, `warn`, `info`, `debug` or `trace`, in any case.
  At most one per value (`debug,trace` is invalid).
- `target=level`, where `level` is one of those words and `target` is a Rust
  path: one or more identifiers (letters, digits and `_`, not starting with a
  digit) joined by `::`, such as `icechunk`, `icechunk::asset_manager` or
  `aws_sigv4`. Each target at most once per value.

Anything else makes the whole value invalid:

- an empty target (`=trace`);
- a word that is not a level (a misspelled level such as `debgu`, a bare target
  such as `icechunk`, or a number);
- whitespace inside an entry (`icechunk =debug`);
- more than one `=`;
- the span and field directives of `tracing-subscriber`'s `EnvFilter` (`[`, `]`,
  `{`, `}`).

An invalid value prints one line naming the variable and the reason to stderr,
and logging stays off. The open still succeeds. Icechunk's documented forms
(`icechunk=info`, `trace`, `icechunk=trace`,
`debug,icechunk=trace,rustls=info,h2=info,hyper=info`) are all valid.

**Which crates are logged.** A target applies to its own events and to
those of its `::` sub-paths, never to a crate whose name merely starts with
it. So `aws=trace` enables a crate named `aws` only, not `aws_sigv4`, and
`aws_smithy_runtime=debug` does not enable `aws_smithy_runtime_api`. Two
names are special:

- `icechunk` stands for the Icechunk family: `icechunk` and every crate
  whose name starts with `icechunk_` (`icechunk_s3`, `icechunk_storage`, ...).
- `rustytree` is an alias for rustytree's own target, `_rustytree` (the name
  the compiled library is built under).

Levels and targets combine as follows:

- A bare level applies only to those two names. `RUSTYTREE_LOG=trace` means
  `icechunk=trace,rustytree=trace` and nothing else. The same holds for a
  bare level in `ICECHUNK_LOG` as far as rustytree's output goes.
- A level written for one of the two by name wins over the bare level
  (`debug,icechunk=trace` logs Icechunk at `trace`).
- When several entries apply to an event, the one with the longest target
  decides. So `trace,icechunk::asset_manager=info` or
  `icechunk=debug,icechunk_s3=off` narrow one part of Icechunk.
- Any other crate is logged only when the value names it, for example
  `aws_config=debug` or `hyper_util=debug`. rustytree then prints whatever that
  crate emits.

The Icechunk Python package applies a bare `ICECHUNK_LOG` level to every
crate. So its own lines can include custom header values and, depending on its
AWS SDK version, the session token. When the output may be shared, prefer
`RUSTYTREE_LOG`, or `ICECHUNK_LOG=icechunk=<level>`.

Name a crate other than `icechunk` and `rustytree` only on purpose. The AWS SDK
and HTTP crates can print credentials, such as the values of custom headers
passed with `icechunk.s3_storage(headers=..., read_headers=..., write_headers=...)`.
At `trace`, `aws_smithy_runtime` and `aws_sigv4` print them with the request. Up to
rustytree 0.10.0, the events of the other AWS crates could show them too.

The AWS SDK crates linked since Icechunk 2.4 print two secrets as a
length only:

- the session token of a signed request (`aws_sigv4` at `trace`);
- an ECS/EKS container authorization token (`aws_config` at `warn`).

Earlier versions printed the values. That redaction is the SDK's, not
rustytree's, and other crates or later versions may differ. Do not share such
output.

To diagnose a slow or stalled request on S3, name the crates that report
attempts, retries and connections next to Icechunk's own events:

```bash
# Prints AWS SDK and connection-pool lines too; they include request details
# such as the access key id, and can include credentials. Do not share.
RUSTYTREE_LOG=icechunk=trace,aws_smithy_runtime=debug,hyper_util=debug python my_open_script.py
```

The variable is read once per process, when rustytree's compiled extension
is first loaded. That is the first open, or the first array unpickled on a dask
worker. Changing it later has no effect.

A value that cannot be parsed prints one line naming the variable to stderr and
leaves logging off. The open still succeeds. When neither variable is set (or
both are empty), nothing is installed and nothing is printed. A log line that
cannot be written (stderr closed or a broken pipe) is dropped. rustytree adds no
fields to the lines it prints. `RUSTYTREE_TIMING` is separate and unchanged.

## Faster first open

Import rustytree before the first open of a process:

```python
import rustytree
import xarray as xr

tree = xr.open_datatree("/path/to/store.zarr", engine="rustytree")
```

The import is not required. Without it, xarray imports every engine plugin that
other packages install, to find `rustytree` by its name. So with others
installed, such as those of rioxarray, cfgrib and xradar, the first open is
slower. `import rustytree` adds the engine to xarray's own list, and xarray
then finds it without importing the others.

| Before the first open | First open |
| --- | --- |
| only `import xarray` | 0.65 s |
| `import rustytree` too | 0.11 s |

The times are medians of 11 new processes each. They are timed after
`import xarray` and include the import of rustytree. The setup was:

- a release build of rustytree 0.9.0 with the Python files of this change;
- xarray 2026.12.0 and Python 3.12, with zarr, dask, netCDF4, h5netcdf, scipy,
  rioxarray, cfgrib and xradar installed;
- a 4-CPU cloud machine;
- a store of 10 groups on local disk.

The cost is paid once per process, and the opened tree is the same.

Skipping the other plugins also skips what importing them sets up. To use the
`.rio` or `.xradar` accessor, import rioxarray or xradar yourself: after
`import rustytree`, an open no longer does it for you.

xarray's list is not part of its public API. If a later xarray changes it, the
open still works, at the slower speed. Passing the backend class,
`engine=rustytree.RustytreeBackendEntrypoint`, skips the other plugins too and
does not depend on the list.

## Faster opens of a large tree

On a tree of hundreds of groups, `lazy_indexes=True` usually opens faster.
First check that your store is not one of these:

- **Child groups store their own copy of an ancestor's dimension coordinate**, for example
  because the store was written group by group with `ds.to_zarr(group=...)`.
  - Then `lazy_indexes=True` can be much slower than a default open: the copies are read at
    open, one at a time.
  - With 32 such groups and 60 ms per request (a local S3 stand-in), the open took 2.12 s
    with it and 0.37 s by default. The time grows with the number of groups.
  - Time both opens on your store.
- **A group has a variable named like an ancestor's dimension coordinate, on other
  dimensions** (a *shadowed* coordinate).
  - Then keep the default `create_default_indexes=True`.
  - Without it the groups below have no labels for that dimension. `.sel` by that name with
    integers (one, a list or a slice of them) then selects by position, without an error.
  - `engine="zarr"` does the same with that keyword.

[Two kinds of store to check first](lazy.md#two-kinds-of-store-to-check-first) has an
example of each. The public KLOT store is neither:

```python
import xarray as xr

tree = xr.open_datatree(
    "s3://nexrad-arco/KLOT",
    engine="rustytree",
    branch="main",
    storage_options={"region": "us-east-1", "anon": True},
    lazy_indexes=True,
)
```

- `lazy_indexes=True` (rustytree) leaves the dimension coordinates unread at open, except the
  copies above. Each is read when it is first used. On KLOT, that takes the open from 3.76 s
  to 1.48 s.
- Leave xarray's `create_default_indexes` at its default, `True`. From 0.10.0 on, its pass over
  the tree returns at once when `lazy_indexes=True` has already indexed every coordinate.

Do not pass `create_default_indexes=False` without `lazy_indexes=True`: the tree then has
no indexes at all, and the coordinates are still read. [Lazy indexes](lazy.md#lazy-indexes-lazy_indexestrue) says
what else changes with `lazy_indexes=True`.
[Measurements](lazy.md#measurements) says how the times were taken.
