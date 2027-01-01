# Contributing

This is a young project, so the workflow is still shaping up — open an issue
first if you're planning a non-trivial change.

## Local setup

You need Rust 1.95+ (`rust-version` in `Cargo.toml`), Python 3.12+ and
[uv](https://docs.astral.sh/uv/). `uv sync` makes the venv, installs the
Python dependencies and compiles the Rust extension (through
[maturin](https://www.maturin.rs/)'s PEP 517 hook):

```bash
git clone https://github.com/AtmoScale/rustytree.git
cd rustytree
uv sync --extra dev
.venv/bin/pytest tests/
```

After an edit to the Rust code, rebuild in place. maturin is not in the `dev`
extra, so install it first (and again after a later `uv sync`, which removes
it):

```bash
uv pip install --python .venv/bin/python maturin
.venv/bin/maturin develop --release
```

To run the demo notebooks, first install Jupyter and the packages that the
notebooks import; they are not in the `dev` extra:

```bash
uv pip install jupyterlab xradar cmweather matplotlib
.venv/bin/jupyter lab docs/demos/
```

None of them needs AWS credentials: they read public stores anonymously.

## Validation gates

Every PR must pass these before review (install maturin first, see
[Local setup](#local-setup)):

```bash
cargo fmt --check
cargo clippy --all-targets --all-features --locked -- -D warnings
cargo test
.venv/bin/maturin develop
.venv/bin/pytest tests/
```

CI runs the same chain on every push to `main` and every pull request
([`.github/workflows/ci.yml`](https://github.com/AtmoScale/rustytree/blob/main/.github/workflows/ci.yml)) against Python
3.12 and 3.14, on Linux. The tests also run on Windows and on a Mac with an Apple
chip ([`.github/workflows/platforms.yml`](https://github.com/AtmoScale/rustytree/blob/main/.github/workflows/platforms.yml)),
on every push to `main` and on pull requests that change the dependencies. To run
them on another branch, start that workflow by hand.

## Documentation site

The pages of `docs/` are also built as a website, with Sphinx. Build it from
the root of the repo, then open `docs/_build/html/index.html`:

```bash
uvx --python 3.13 --from sphinx --with-requirements docs/requirements.txt \
  sphinx-build -W --keep-going -b html docs docs/_build/html
```

The packages of the site are pinned in `docs/requirements.txt`. The cards and
tabs come from [`sphinx-design`](https://sphinx-design.readthedocs.io/) and its
`:::` blocks, which GitHub shows as plain text.

The demo notebooks in `docs/demos/` are pages of the site too, through
[`myst-nb`](https://myst-nb.readthedocs.io/). The build does not run them: it shows
the outputs saved in the files. So run a notebook from top to bottom, and save it,
before you commit a change to it.

This needs no Rust build. `-W` makes every warning an error. Links to other
projects (`intersphinx_mapping` in `docs/conf.py`) need the network; a site that
cannot be reached leaves its names as plain text and does not fail the build.
In `docs/`, link to
another page by its file name (`getting-started.md#inputs`), and to a file outside
`docs/` by its full GitHub URL, so that links work on GitHub and on the site.

## Measurements

Timing and throughput figures added or changed in `docs/`, `README.md`,
`CHANGELOG.md` entries and PR bodies from #184 on come from release builds
(`maturin develop --release`, or an installed wheel), and say so. Earlier
figures that name no build are pre-existing: report them, do not block on
them (#188 went through the ones known when the rule was added). An
expectation for a network-bound open (a rough range that depends on the
reader's connection) is not a measurement of a build and needs no build or
machine. The `maturin develop` of the gates above is a dev build, whose
unoptimised Rust code can be several times slower: a read of one slot of a
16.8 MB local shard before #161 took 78 ms in a dev build and 11 to 12 ms in
a release build (#180). Time nothing right after the gates without
rebuilding with `--release` first. A figure that could only be taken on a
dev build says so next to it. Byte counts and request counts do not depend
on the build. State the machine, the store (local disk or object storage)
and how the figure was taken (median or minimum of how many runs, fresh
process or not).

## Branching and PR workflow

- One feature per branch. Names: `feat/<topic>`, `fix/<topic>`,
  `chore/<topic>`, `docs/<topic>`, `ci/<topic>`. No commits to `main` after
  the inaugural commit.
- [Conventional Commits](https://www.conventionalcommits.org/) for messages
  (`feat:`, `fix:`, `chore:`, `docs:`, `refactor:`, `test:`, `perf:`,
  `build:`, `ci:`). Subject ≤ 72 chars; body wraps at 80.
- Sign your commits where possible.
- One PR = one logical change. Toolchain bumps, refactors, and feature work
  each get their own PR.
- PR base is always `main` unless deliberately stacking on another open PR
  (and even then, retarget to `main` before merge).

## Bumping icechunk

The icechunk crate, `typetag` and the range of the Python `icechunk` are bumped
by hand and together; the header of `.github/dependabot.yml` says why. The
range is the `icechunk` extra in `pyproject.toml`: the minor of the crate and
the one before it. The CI job `pytest with the oldest icechunk` runs the suite
on its lowest version, the other jobs on the newest. The same PR also extends `KNOWN_TAGS` in `src/error.rs` with the serde tags the new
release adds to the credentials and the storage of a session: they are the
only values the error for an unreadable session shows, and every other one is
`<redacted>`. The test
`known_tags_are_those_the_linked_icechunk_expects` fails
until the list equals the tags of the types it probes (a tag the release
drops leaves the list too); a new tagged type has to be probed there by hand.
Add exact names only, never a pattern.

Compare by hand `preload_manifests` in `src/icechunk_store.rs` with the new
release's private `Repository::preload_manifests` (`src/repository.rs` of the
crate), which it copies from icechunk 2.6.1, and `open_session` with the new
`open` (`src/repository/builder.rs`) and `readonly_session`. Compare
`read_repository` with the new `AssetManager::fetch_repo_info`
(`src/asset_manager.rs`): both send one conditional request for `repo`. The Rust test
`open_session_is_icechunks_own_session` checks only what a serialized session
holds, and the stub tests of `tests/test_icechunk_url.py` only the manifests a
few stored preload configurations ask for.

## Per-PR audit

For any PR touching Rust source or build configuration:

1. Confirm the validation gates above all pass locally.
2. Re-read the diff for: unjustified `unsafe`, swallowed errors, redundant
   clones, premature abstractions, dead code.

## Review process

A pull request that changes `src/` or `python/rustytree/` gets one short review
before the merge. The others get none.
[`REVIEW.md`](https://github.com/AtmoScale/rustytree/blob/main/REVIEW.md) says
how it is done, what a failure looks like in this repo and which paths a person
must approve. The result is one line in the PR description, such as
`Reviewed once: 2 problems, both fixed.` The check `review line` fails while a
pull request that needs the line does not have it.

## CHANGELOG

Every PR appends an entry under `[Unreleased]` in
[`CHANGELOG.md`](https://github.com/AtmoScale/rustytree/blob/main/CHANGELOG.md) using
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) subsections
(`Added` / `Changed` / `Deprecated` / `Removed` / `Fixed` / `Security`).
A missing entry is a request-changes item.

## Releases

See [`release-process.md`](release-process.md).

## Issue triage

- Bug reports: include the `xr.open_datatree(...)` call shape, store layout
  (icechunk vs vanilla, v2 vs v3, local vs remote), Python/Rust versions,
  and the full traceback.
- Feature requests: link to the bottleneck issue/PR in upstream `pydata/xarray`
  if relevant; benchmarks help the case.
