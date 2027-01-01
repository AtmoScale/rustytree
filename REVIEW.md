# REVIEW.md

How pull requests of this repo are reviewed, by a person or an agent. Read it together with [`docs/contributing.md`](docs/contributing.md) (gates, branches, the changelog rule) and [`docs/architecture.md`](docs/architecture.md) (how the open and the reads work). Keep this file short.

rustytree is a read-only xarray DataTree backend (`engine="rustytree"`): a Rust/PyO3 extension that opens Zarr v3 and Icechunk stores, local or on object storage, and reads them lazily. It never writes a store. The reference for every value it returns is `engine="zarr"` on the same store.

A review exists to stop a change that would return wrong data, leak a credential, crash or hang the process, or break a session or a pickle. It is not there to polish. One round, no waiting.

## Which pull requests get a review

**One short review, before the merge**, when the change touches how data is read, the tree an open returns, credentials, or the state passed between processes: `src/` and `python/rustytree/`.

**No review** for anything else: documents, tests, benchmarks, CI, dependency updates, and a change that alters only comments or docstrings.

[`.github/review-paths`](.github/review-paths) holds these paths for the automatic check. Change both together.

**Always, reviewed or not:** the checks are green on the last commit; new behaviour has a test that fails without the change; the owner merges.

## The review

1. Two reviewers with fresh context read the diff against the whole repo: one for "What failure looks like here", one for bugs in general. They get this file and what the PR says it does. They change nothing.
2. A third tries to prove each finding wrong: open the code at the PR head, look for what already handles the case, and reproduce the failure. A finding that does not hold is dropped. One that cannot be reproduced says so.
3. The author fixes what is real in the same PR, with a test that fails without the fix. There is no second round and no follow-up issue.
4. The PR body gets the line below.

The full test gates are run once, by the author, never by the reviewers. When a small PR is reviewed by one agent alone, it does steps 1 and 2 itself, in that order.

**Report only** a problem that can really happen and that matches "What failure looks like here". Each finding cites `path:line`, the input that triggers it and what was run to show it. No style, naming, wording, simplification or missing-test remarks. Finding nothing is a good result.

**Ask the owner only** when a fix needs a choice about public behaviour. A problem that was there before the change is fixed if it is small, and otherwise gets its own issue.

## The line in the description

A line of its own in the PR body, which the check `review line` ([`.github/workflows/review-line.yml`](.github/workflows/review-line.yml)) looks for when a PR that is not a draft changes one of the paths above:
- `Reviewed once: 2 problems, both fixed.` or `Reviewed once: no problems.`
- `Review not needed: <reason>.`, only when the change cannot alter what the code does (comments, docstrings, a rename).

Write it only after the review was done. The check sees the line, not the review.

## What failure looks like here

**Read correctness (`src/array.rs`, `src/shards.rs`, `src/positions.rs`, `src/chunk_tasks.rs`, `src/dtype_dispatch.rs`, `src/numpy_types.rs`, `src/fixed_scale_offset.rs`, `src/python_codecs.rs`, `python/rustytree/_array.py`, `python/rustytree/_python_codecs.py`)**: *a read returns different data than `engine="zarr"`.*
- Values, dtype or shape differ from `engine="zarr"` for the same store and selection: whole, cut, stepped, negative-step, integer-indexed, empty, 0-D.
- A chunk, shard or inner chunk that was never written does not read as the fill value. Vanilla stores and Icechunk differ here: only Icechunk raises `ChunkNotFound` on a partial read of a missing chunk (#66), so a test on one store kind does not cover the other.
- A dtype maps differently: big-endian, `bool`, fixed-width `<U`, variable-length `string` (NumPy `StringDType`, `"T"`).
- A codec chain or sharding layout reads differently, or an array with a codec around `sharding_indexed` takes the partial-shard path of `src/shards.rs`, which is only for arrays whose only codec is `sharding_indexed`.
- A shard index is used after the shard may have changed: it reads another inner chunk's values, with no error. A handle keeps indexes across reads only on a `StoreContents::Snapshot` store (Icechunk), and there only of shards `Snapshot::chunk_is_fixed` says cannot change (a virtual shard only if its reference pins the ETag, or a modification time more than `LAST_MODIFIED_MARGIN` past; icechunk accepts an object stamped at or before a last-modified pin, #166); on a plain store (`Mutable`) each read reads them again. A store or shard whose kind is uncertain must be treated as mutable.
- A read range is accepted that is not normalised (`0 <= start <= stop <= shape`) and is read as empty instead of raising.

**Requests, memory and threads (`src/array.rs`, `src/shards.rs`, `src/positions.rs`, `src/chunk_tasks.rs`, `src/store.rs`, `src/runtime.rs`, `src/walk.rs`)**: *a read or an open costs more than it did.*
- A read fetches a chunk, shard or byte range the selection does not need, or sends more requests than before. Where a test pins a request count or parity with zarr-python, that test is the contract: for partial-shard reads, `tests/test_partial_shards.py` requires every request rustytree sends to be one of zarr-python's, each a `GET`, with no `HEAD` before a single-range read (`RangedReads` in `src/store.rs`).
- Peak memory stops following the selection: the covering range of a stepped read is allocated, or a decoded chunk leaves its decode thread whole on a cut or stepped read.
- The read limits change without saying so: `READ_CONCURRENCY`, the decoder cap of 16, the walk's `max_concurrency` semaphore.
- An open starts more threads, or takes longer, than before (`tests/test_open_threads.py`, `RUSTYTREE_TIMING`, `benchmarks/`).

**Open and the xarray backend contract (`python/rustytree/backend.py`, `_decode_plan.py`, `_index.py`, `src/walk.rs`, `src/node.rs`, `src/glob.rs`, `src/url.rs`)**: *the same store opens as a different tree.*
- The tree differs from `engine="zarr"`'s: group paths, node names with special characters (#123, #135), dims, coords, attrs, `encoding` keys and values (`chunks`, `shards`, `preferred_chunks`, codecs, #128).
- CF time decoding, a replayed decode plan, or a lazy index gives a different result than a default decode of the same group.
- An error changes type: an absent `group=` is `KeyError`, a Zarr v2 store is `NotImplementedError`, a name `object_store` cannot represent is `RuntimeError`.
- A public kwarg of `open_datatree` / `open_dataset` changes default or meaning, or the `xarray.backends` entry point moves.
- An open starts reading values it did not read before (an eager pre-fetch outside its caps, a `dask` import on a default open).

**Wire formats and interop (`src/store.rs`, `src/icechunk_store.rs`, `src/py_credentials.rs`, `src/lib.rs`)**: *a session or a pickle stops loading.*
- The msgpack `Session` bytes stop round-tripping between icechunk-python and the Rust `icechunk` crate: the exact pin in `Cargo.toml` and the range of the `icechunk` extra in `pyproject.toml` move apart.
- The `typetag` pin no longer equals the version icechunk links, which splits the `inventory` registry the credential shim registers `PythonCredentialsFetcher` in.
- The pickle state of an array handle (`__reduce__`, `ReopenSpec`) changes shape, so a pickle from the previous release, or one sent to a `dask.distributed` worker, fails to load or reopens a different store.
- The session cache returns a session for different bytes, or keeps one past `clear_session_cache()` or `RUSTYTREE_NO_SESSION_CACHE`.

**Unsafe, FFI and concurrency**: *the process crashes, hangs or corrupts memory.*
- An `unsafe` block whose `SAFETY` comment does not hold: overlapping disjoint views into the shared output (`OutputBytes`, `unsafe_cell_slice`), a buffer freed while a task still writes to it.
- The GIL is held across `block_on` or I/O, or Python is called from a runtime thread without attaching.
- A panic crosses the FFI boundary other than as `PanicException`, or a failed chunk leaves other chunk tasks running after the read returns.
- The tokio runtime is blocked by CPU work, or a decode runs on the main runtime's workers.
- Process-global state changes behaviour: the two runtimes, the session cache, one-shot env-driven init (`RUSTYTREE_LOG`, `ICECHUNK_LOG`, `RUSTYTREE_TIMING`). Fork after an open is unsupported; a change must not make it look supported.

**Security**: *credentials leak.*
- A secret, token or signed request reaches a pickle, a task graph, a log line (`RUSTYTREE_LOG` / `ICECHUNK_LOG` output), an error message, a test fixture or a benchmark output.
- Credential code is written natively instead of reusing icechunk's own serde (`Session::as_bytes` / `from_bytes`), so the credential enum no longer rides along unchanged.

**Dependencies, build and release (`Cargo.toml`, `Cargo.lock`, `pyproject.toml`, `rust-toolchain.toml`, `.github/`)**: *a pin or build change breaks users or the release.*
- An exact or minor pin (`icechunk`, `typetag`, the `zarrs` stack, the Python `icechunk` minor, `xarray`, `ruff`) is relaxed or bumped without the coupled change its comment names (see `.github/dependabot.yml` for the pins bumped by hand together).
- A temporary `[patch.crates-io]` or git dependency ships in a release.
- `rust-version` (MSRV) or `rust-toolchain.toml` changes without saying why; the wheel matrix or `release.yml` stops building a cell it built.
- A CI job that branch protection requires (`cargo (fmt, clippy, test)`, `pytest (Python 3.12)`) is renamed or removed.
- A dependency PR is set to merge itself: the owner merges every dependency PR by hand.

**Tests**: *a regression stops being caught.*
- A test is removed, weakened or merged into another without the PR body naming the test that still pins the same behaviour.
- A test passes vacuously: it compares rustytree with itself, skips where it should fail, or asserts on a store kind or dtype it never builds.
- A test is not safe under pytest-xdist (`-n logical` in CI): a process-wide counter, thread count or env-driven init measured in the worker instead of a child process, a fixed path, a shared port.
- A Rust test writes to a fixed temp path, which collides when two `cargo test` runs overlap: use `unique_temp_dir` (`src/test_support.rs`), whose guard removes the directory when dropped. `clippy.toml` disallows `std::env::temp_dir` everywhere else.

**Docs**: *they lie.*
- A file:line, measurement or behavioural claim in `docs/`, `README.md`, a docstring or `CHANGELOG.md` does not match the code.
- A timing or throughput figure the PR adds or changes breaks the rule in `docs/contributing.md`, *Measurements* (release builds, stated). Figures that predate it are pre-existing (#188).
- A documented command would not run as written.

## Rules for every PR

A PR with one of these is not ready to merge:
- A PR without a `CHANGELOG.md` entry under `[Unreleased]`: a Keep a Changelog subsection, the `([#NN])` link to this PR, and its link definition at the bottom of the file in ascending order. Also an entry that does not match what the PR does, or a placeholder PR number left in it.
  - Exempt: a PR opened by Dependabot whose diff changes only `Cargo.lock`, or version numbers in `Cargo.toml` / `pyproject.toml` that stay inside the range the requirement already allowed (Cargo's `"0.2.2"` to `"0.2.4"`).
  - Not exempt, whoever opens it: any other dependency change, such as an exact pin (`=`), a bound or a pin's comment that changes, a dependency added or removed, a GitHub Action's major version, or a bump that changes behaviour (#155, the icechunk 2.5 bump).
- A PR title that is not in the repo's commit convention (`type: description`, Conventional Commits, see `docs/contributing.md`), or a behaviour change the PR body does not state clearly.
- A new `unsafe` block without a `// SAFETY:` comment that states why it holds.
- A temporary `[patch.crates-io]` or git dependency without a note saying what removes it and when.
- Emoji in code, comments, docs or commit messages. Not in test data (string fixtures may hold any character on purpose), and not the Claude Code line at the end of a PR body.

## Paths a person must approve

An agent may review these, but its approval never counts:
- `unsafe` code, and the shared output buffer of `src/chunk_tasks.rs`;
- `src/shards.rs`, `src/positions.rs`, and the store-kind classification in `src/store.rs` (`StoreContents`, `WalkSource::contents()`): a mistake there returns wrong data silently;
- `src/py_credentials.rs`, any credential handling, and what `src/logging.rs` lets through;
- the pickle state (`__reduce__`, `ReopenSpec` in `src/store.rs`) and the session bytes handoff (`src/icechunk_store.rs`);
- `Cargo.toml` dependency pins and `[patch]` sections, `Cargo.lock`, `pyproject.toml` dependencies and build system, `rust-toolchain.toml`;
- `.github/` (workflows and Dependabot), `LICENSE`.
