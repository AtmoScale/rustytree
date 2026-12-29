"""The error for icechunk session bytes the Rust core cannot decode (#259).

Those bytes are icechunk's own format, which can change between versions, so
the error names the icechunk crate rustytree links and the Python icechunk
installed, on an open and where a pickled handle is reopened (a Dask worker).
The bytes are a real session of Python icechunk 2.1.2, or damaged ones.
"""

from __future__ import annotations

import base64
import importlib.metadata
import pickle
import shutil
import tomllib
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import icechunk
import numpy as np
import pytest
import xarray as xr
from conftest import all_text_of as _all_text_of
from conftest import handle_of

import rustytree
from rustytree._rustytree import ICECHUNK_VERSION, _reopen_array_handle

INSTALLED = importlib.metadata.version("icechunk")

#: `_session.as_bytes()` of an empty repository, from Python icechunk 2.1.2.
SESSION_2_1_2 = base64.b64decode(
    "mpvAwMDAwJqSBc0QAJMBAADAwsDCwMDAwMDAwMDAmpIFzRAAkwEAAMDCwMLAwMDAgqR0eXBlrU9iamVjdFN0b3Jh"
    "Z2WnYmFja2VuZIK6b2JqZWN0X3N0b3JlX3Byb3ZpZGVyX3R5cGXZJ2xvY2FsX2ZpbGVfc3lzdGVtX29iamVjdF9z"
    "dG9yZV9wcm92aWRlcqRwYXRorC90bXAvcmVwbzI1OZuCpHR5cGWtT2JqZWN0U3RvcmFnZadiYWNrZW5kgrpvYmpl"
    "Y3Rfc3RvcmVfcHJvdmlkZXJfdHlwZdknbG9jYWxfZmlsZV9zeXN0ZW1fb2JqZWN0X3N0b3JlX3Byb3ZpZGVypHBh"
    "dGisL3RtcC9yZXBvMjU5mpIFzRAAkwEAAMDCwMLAwMDAolYyzgAHoSDOAOThwAAAAAPNAQDDk5CAmpIFzRAAkwEA"
    "AMDCwMLAwMDAw8CSxAwLHMjWeHWA8OM6ZTSQgaRFZGl0moCAgICAAMKAkJCA"
)

#: Made-up static S3 credentials: access key id, secret and session token.
CREDENTIALS = ("AKIAFAKEACCESSKEY000", "SECRETKEYSECRETKEYSECRETKEY0123456789abc", "TOKENTOKEN123")

#: Made-up secrets with the shape of a serde tag, which a rule on the shape of
#: a value would show (#262): a default password, a lowercase hex key, a short
#: capitalised password, a passphrase, an id with an underscore.
TAG_SHAPED_SECRETS = (
    "minioadmin",
    "a3f1c29e8b7d4e6f9012ab34cd56ef78",
    "Hunter",
    "correcthorsebatterystaple",
    "tid_abc",
)

#: Made-up secrets that hold what serde's message puts around a value. Each
#: half is searched for on its own.
HALVES = ("Zq9XkP2m", "Lw8RtY5v")
HOSTILE_SECRETS = {
    "backquote": "Zq9XkP2m`Lw8RtY5v",
    "expected": "Zq9XkP2m, expected Lw8RtY5v",
    "backquote-expected": "Zq9XkP2m`, expected `Lw8RtY5v",
    "there-are-no": "Zq9XkP2m`, there are no Lw8RtY5v",
    "double-quote": 'Zq9XkP2m"Lw8RtY5v',
    "double-quote-expected": 'Zq9XkP2m", expected Lw8RtY5v',
    "newline": "Zq9XkP2m\nLw8RtY5v",
    "non-ascii": "Zq9XkP2m\u00e9\u2713Lw8RtY5v",
    "leading-backquote": "`Zq9XkP2m Lw8RtY5v",
    "trailing-backquote": "Zq9XkP2m Lw8RtY5v`",
    "known-tag-then-secret": "static`, expected `Zq9XkP2m Lw8RtY5v",
    "secret-then-known-tag": "Zq9XkP2m Lw8RtY5v`, expected `static",
    "long": "Zq9XkP2m" + "x" * 5000 + "Lw8RtY5v",
}


def _session(repo_path: Path) -> icechunk.Session:
    storage = icechunk.local_filesystem_storage(str(repo_path))
    return icechunk.Repository.open(storage).readonly_session("main")


def _set_installed_icechunk(monkeypatch: pytest.MonkeyPatch, version: str | None) -> None:
    """Make the package metadata say icechunk is at `version`, or absent."""
    real = importlib.metadata.version

    def fake(name: str) -> str:
        if name != "icechunk":
            return real(name)
        if version is None:
            raise importlib.metadata.PackageNotFoundError(name)
        return version

    monkeypatch.setattr(importlib.metadata, "version", fake)


def _msgpack_str(value: str) -> bytes:
    """`value` as a msgpack string, written by hand: these tests must not be
    skipped where the optional `msgpack` package is missing."""
    data = value.encode()
    if len(data) < 32:
        return bytes([0xA0 | len(data)]) + data
    if len(data) < 256:
        return bytes([0xD9, len(data)]) + data
    return b"\xda" + len(data).to_bytes(2, "big") + data


def _handle_state(variant: str, session: bytes) -> bytes:
    """The pickle state of an array handle: msgpack of
    `[{variant: [session]}, "/temp"]`, where `session` is msgpack already."""
    return b"\x92\x81" + _msgpack_str(variant) + b"\x91" + session + _msgpack_str("/temp")


def _reopen(session_bytes: bytes) -> None:
    """What unpickling an array handle of this session does, on a worker say.

    The state is msgpack of `[{"IcechunkSession": [[byte, ...]]}, "/temp"]`.
    """
    numbers = b"".join(bytes([b]) if b < 0x80 else bytes([0xCC, b]) for b in session_bytes)
    session = b"\xdd" + len(session_bytes).to_bytes(4, "big") + numbers
    _reopen_array_handle(_handle_state("IcechunkSession", session))


def _open(session_bytes: bytes) -> None:
    xr.open_datatree(session_bytes, engine="rustytree")


def _virtual_repository(
    tmp_path: Path, prefix: str, store: Any, credentials: Any
) -> icechunk.Repository:
    """An empty repository with a virtual chunk container at `prefix`, opened
    with `credentials` for it."""
    config = icechunk.RepositoryConfig.default()
    config.set_virtual_chunk_container(icechunk.VirtualChunkContainer(prefix, store))
    return icechunk.Repository.create(
        icechunk.local_filesystem_storage(str(tmp_path / "repo")),
        config=config,
        authorize_virtual_chunk_access=icechunk.containers_credentials({prefix: credentials}),
    )


def _virtual_session_bytes(tmp_path: Path, credentials: Any) -> bytes:
    """The bytes of a session with `credentials` for a virtual chunk container."""
    store = icechunk.s3_store(region="us-east-1")
    repo = _virtual_repository(tmp_path, "s3://bucket/", store, credentials)
    return repo.readonly_session("main")._session.as_bytes()


def _versions(installed: str) -> str:
    return (
        f"Versions here: rustytree {rustytree.__version__}, "
        f"its icechunk crate {ICECHUNK_VERSION}, Python icechunk {installed}."
    )


def _assert_explained(error: BaseException, installed: str = INSTALLED) -> None:
    message = str(error)
    assert "The likely cause is a version mismatch." in message
    assert _versions(installed) in message
    # The session was made here, or the array was pickled by another rustytree.
    assert "a Python icechunk of the same minor version as the crate" in message
    assert "the same rustytree version where it is pickled and where it is reopened" in message
    # Equal versions here say nothing about who wrote the bytes.
    assert (
        "If the two icechunk versions here match, the session was written by another "
        "icechunk version elsewhere, or the bytes are damaged"
    ) in message
    # icechunk's own error is the cause, and the message repeats it.
    assert type(error.__cause__) is ValueError
    original = str(error.__cause__)
    assert original.startswith("icechunk session: ")
    assert message.endswith(f"Original error: {original}")


def test_icechunk_version_is_the_locked_crate() -> None:
    lock = tomllib.loads((Path(__file__).parents[1] / "Cargo.lock").read_text())
    locked = [p["version"] for p in lock["package"] if p["name"] == "icechunk"]
    assert locked == [ICECHUNK_VERSION]


def test_the_icechunk_extra_goes_with_the_crate_and_ci() -> None:
    """The extra is the crate's minor and the one before it, and CI runs the
    suite on the lowest version of it."""
    root = Path(__file__).parents[1]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    major, minor = map(int, ICECHUNK_VERSION.split(".")[:2])
    lowest = f"{major}.{minor - 1}"
    extra = pyproject["project"]["optional-dependencies"]["icechunk"]
    assert extra == [f"icechunk>={lowest},<{major}.{minor + 1}"]
    assert f'"icechunk=={lowest}.0"' in (root / ".github/workflows/ci.yml").read_text()


@pytest.mark.parametrize("open_", [xr.open_datatree, xr.open_dataset, xr.open_groups])
@pytest.mark.parametrize(
    "damage",
    [lambda b: b[:-20], lambda _: b"\x00not msgpack", lambda _: SESSION_2_1_2],
    ids=["truncated", "not-msgpack", "icechunk-2.1.2"],
)
def test_open_of_undecodable_session_names_both_versions(
    tiny_icechunk_repo: Path, open_: Callable[..., Any], damage: Callable[[bytes], bytes]
) -> None:
    blob = damage(_session(tiny_icechunk_repo)._session.as_bytes())
    with pytest.raises(ValueError) as excinfo:
        open_(blob, engine="rustytree")
    _assert_explained(excinfo.value)


def test_an_error_that_quotes_no_value_is_shown_whole() -> None:
    with pytest.raises(ValueError) as excinfo:
        _open(SESSION_2_1_2)
    assert str(excinfo.value).endswith(
        "Original error: icechunk session: unknown error: wrong msgpack marker FixArray(2)"
    )


def test_a_handle_is_unpickled_by_the_function_these_tests_call(tiny_icechunk_repo: Path) -> None:
    tree = xr.open_datatree(_session(tiny_icechunk_repo).store, engine="rustytree")
    assert handle_of(tree["temp"]).__reduce__()[0] is _reopen_array_handle


@pytest.mark.parametrize("installed", ["2.1.2", INSTALLED, None])
def test_reopen_of_another_versions_session_names_the_versions(
    monkeypatch: pytest.MonkeyPatch, installed: str | None
) -> None:
    """An array pickled by a rustytree that could read its session, reopened
    by this one, which cannot. The worker's Python icechunk may equal the
    crate, or be absent."""
    _set_installed_icechunk(monkeypatch, installed)
    with pytest.raises(ValueError) as excinfo:
        _reopen(SESSION_2_1_2)
    _assert_explained(excinfo.value, installed or "not found")
    assert str(excinfo.value).endswith(
        "Original error: icechunk session: unknown error: wrong msgpack marker FixArray(2)"
    )


def test_unknown_credentials_fetcher_keeps_its_own_explanation(tmp_path: Path) -> None:
    blob = _virtual_session_bytes(
        tmp_path, icechunk.s3_credentials(get_credentials=_static_credentials)
    )
    renamed = blob.replace(b"PythonCredentialsFetcher", b"PythonCredentialsFetchXX")
    assert renamed != blob

    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        _open(renamed)
    assert _versions(INSTALLED) in str(excinfo.value)
    cause = str(excinfo.value.__cause__)
    assert cause.startswith("icechunk session: ")
    # The name the session holds is not a known one, so it is not shown.
    assert "unknown variant `<redacted>`, expected `PythonCredentialsFetcher`" in cause
    assert "PythonCredentialsFetchXX" not in _all_text_of(excinfo.value)


def _static_credentials() -> icechunk.S3StaticCredentials:
    return icechunk.S3StaticCredentials(access_key_id="a", secret_access_key="b")


@pytest.fixture(scope="module")
def static_session(tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """Session bytes with static S3 credentials; each test edits a copy."""
    tmp_path = tmp_path_factory.mktemp("static-session")
    key, secret, token = CREDENTIALS
    credentials = icechunk.s3_credentials(
        access_key_id=key, secret_access_key=secret, session_token=token
    )
    blob = _virtual_session_bytes(tmp_path, credentials)
    assert blob.count(b"\xa6static") == 1
    return blob


OPEN_AND_REOPEN = pytest.mark.parametrize("open_", [_open, _reopen], ids=["open", "reopen"])


@pytest.mark.parametrize("value", CREDENTIALS + TAG_SHAPED_SECRETS)
@OPEN_AND_REOPEN
def test_a_credential_in_the_place_of_a_tag_is_redacted(
    static_session: bytes, open_: Callable[[bytes], Any], value: str
) -> None:
    """Credentials are stored by position, so a layout of another version can
    put one where a tag is expected, and serde quotes the tag it rejects.
    Whatever the value looks like, it is not one of icechunk's tag names."""
    shifted = static_session.replace(b"\xa6static", _msgpack_str(value))
    with pytest.raises(ValueError) as excinfo:
        open_(shifted)
    _assert_explained(excinfo.value)
    assert "unknown variant `<redacted>`, expected one of `from_env`" in str(excinfo.value)
    text = _all_text_of(excinfo.value)
    for secret in CREDENTIALS + TAG_SHAPED_SECRETS:
        assert secret not in text


@pytest.mark.parametrize("value", HOSTILE_SECRETS.values(), ids=HOSTILE_SECRETS.keys())
@OPEN_AND_REOPEN
def test_a_value_holding_the_text_around_a_value_is_redacted(
    static_session: bytes, open_: Callable[[bytes], Any], value: str
) -> None:
    shifted = static_session.replace(b"\xa6static", _msgpack_str(value))
    with pytest.raises(ValueError) as excinfo:
        open_(shifted)
    _assert_explained(excinfo.value)
    assert str(excinfo.value).endswith(
        "unknown variant `<redacted>`, expected one of "
        "`from_env`, `anonymous`, `static`, `refreshable`"
    )
    text = _all_text_of(excinfo.value)
    for secret in HALVES + CREDENTIALS:
        assert secret not in text


@pytest.mark.parametrize(
    "tag", ["s3_requester_pays", "gcs_requester_pays", "http_access", "ObjectStorage"]
)
@OPEN_AND_REOPEN
def test_a_known_tag_is_still_named(
    static_session: bytes, open_: Callable[[bytes], Any], tag: str
) -> None:
    """Tags that icechunk knows, in a place where it expects others: as an
    older crate rejects the tag of a newer icechunk (#258)."""
    renamed = static_session.replace(b"\xa6static", _msgpack_str(tag))
    with pytest.raises(ValueError) as excinfo:
        open_(renamed)
    assert f"unknown variant `{tag}`, expected one of `from_env`" in str(excinfo.value)
    _assert_explained(excinfo.value)
    restored = pickle.loads(pickle.dumps(excinfo.value))
    assert str(restored) == str(excinfo.value)


#: Per case: the tag in the session bytes, and what makes the container and its
#: credentials (called in the test: they are keywords of icechunk 2.6).
REQUESTER_PAYS = {
    "s3-static": (
        "s3_requester_pays",
        "s3://bucket/",
        lambda: icechunk.s3_store(region="us-east-1", requester_pays=True),
        lambda: icechunk.s3_credentials(
            access_key_id="a", secret_access_key="b", requester_pays=True
        ),
    ),
    "s3-refreshable": (
        "s3_requester_pays",
        "s3://bucket/",
        lambda: icechunk.s3_store(region="us-east-1", requester_pays=True),
        lambda: icechunk.s3_credentials(get_credentials=_static_credentials, requester_pays=True),
    ),
    "gcs": (
        "gcs_requester_pays",
        "gs://bucket/",
        lambda: icechunk.gcs_store(requester_pays=True),
        lambda: icechunk.gcs_credentials(bearer_token="a", billing_project="project"),
    ),
}


@pytest.mark.skipif(
    INSTALLED.startswith("2.5."), reason="requester-pays credentials are new in icechunk 2.6"
)
@pytest.mark.parametrize("case", REQUESTER_PAYS)
def test_a_session_with_requester_pays_credentials_opens(tmp_path: Path, case: str) -> None:
    """rustytree 0.9.0, with the crate of icechunk 2.5, could not read these
    sessions: "unknown variant `s3_requester_pays`" (#258). The array read here
    is not virtual, so no request goes to the bucket."""
    tag, prefix, store, credentials = REQUESTER_PAYS[case]
    repo = _virtual_repository(tmp_path, prefix, store(), credentials())
    writer = repo.writable_session("main")
    written = xr.Dataset({"v": ("x", np.arange(4.0))})
    written.to_zarr(writer.store, zarr_format=3, consolidated=False)
    writer.commit("data")
    session = repo.readonly_session("main")
    assert _msgpack_str(tag) in session._session.as_bytes()

    tree = xr.open_datatree(session.store, engine="rustytree")
    xr.testing.assert_identical(tree["v"].load(), written["v"])

    # As on a Dask worker: the handle opens the session again from its bytes.
    lazy = xr.open_datatree(session.store, engine="rustytree")["v"].variable
    state = pickle.dumps(lazy)
    rustytree.clear_session_cache()
    np.testing.assert_array_equal(pickle.loads(state).values, written["v"].values)


def test_the_fetcher_tag_is_still_named_where_a_pickled_array_is_reopened(
    static_session: bytes,
) -> None:
    """The name the Python side looks for on an open
    (`_is_python_credentials_fetcher_error`)."""
    renamed = static_session.replace(b"\xa6static", _msgpack_str("PythonCredentialsFetcher"))
    with pytest.raises(ValueError) as excinfo:
        _reopen(renamed)
    assert "unknown variant `PythonCredentialsFetcher`, expected one of" in str(excinfo.value)
    with pytest.raises(ValueError, match="a credentials fetcher the Rust core") as excinfo:
        _open(renamed)
    assert "unknown variant `PythonCredentialsFetcher`" in str(excinfo.value.__cause__)


#: Made-up secrets for the place of a URL, whose error ends with the value:
#: nothing after it is text of the code, whatever the value says.
URL_SECRETS = {
    "plain": "Zq9XkP2mLw8RtY5v",
    "expected": "Zq9XkP2m, expected Lw8RtY5v",
    "there-are-no": "Zq9XkP2m, there are no Lw8RtY5v",
    "double-quote-expected": 'Zq9XkP2m", expected Lw8RtY5v',
    "known-tag-expected": "static, expected Zq9XkP2m Lw8RtY5v",
    "known-tag-double-quote-expected": 'static", expected Zq9XkP2m Lw8RtY5v',
    "serde-message": "unknown variant `static`, expected Zq9XkP2m Lw8RtY5v",
}


@pytest.fixture(scope="module")
def local_session(tmp_path_factory: pytest.TempPathFactory) -> tuple[bytes, bytes]:
    """Session bytes of a local repository, and its storage as they hold it."""
    path = tmp_path_factory.mktemp("local-session") / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    blob = repo.readonly_session("main")._session.as_bytes()
    storage = (
        b"\x82"
        + _msgpack_str("type")
        + _msgpack_str("ObjectStorage")
        + _msgpack_str("backend")
        + b"\x82"
        + _msgpack_str("object_store_provider_type")
        + _msgpack_str("local_file_system_object_store_provider")
        + _msgpack_str("path")
        + _msgpack_str(str(path))
    )
    assert storage in blob
    return blob, storage


@pytest.mark.parametrize("value", URL_SECRETS.values(), ids=URL_SECRETS.keys())
@OPEN_AND_REOPEN
def test_a_value_that_ends_an_error_of_another_crate_is_redacted_to_the_end(
    local_session: tuple[bytes, bytes], open_: Callable[[bytes], Any], value: str
) -> None:
    """The url crate quotes the URL it cannot parse last (`RedirectStorage`),
    so a value there that holds serde's `, expected ` has no text after it."""
    blob, storage = local_session
    redirect = (
        b"\x82"
        + _msgpack_str("type")
        + _msgpack_str("RedirectStorage")
        + _msgpack_str("url")
        + _msgpack_str(value)
    )
    with pytest.raises(ValueError) as excinfo:
        open_(blob.replace(storage, redirect))
    _assert_explained(excinfo.value)
    assert str(excinfo.value).endswith('relative URL without a base: "<redacted>"')
    text = _all_text_of(excinfo.value)
    for secret in HALVES:
        assert secret not in text


def test_store_failure_of_a_decodable_session_is_not_explained(tiny_icechunk_repo: Path) -> None:
    blob = _session(tiny_icechunk_repo)._session.as_bytes()
    rustytree.clear_session_cache()
    shutil.rmtree(tiny_icechunk_repo / "snapshots")
    with pytest.raises(RuntimeError) as excinfo:
        _open(blob)
    assert "mismatch" not in str(excinfo.value)


def test_other_version_that_opens_does_not_warn(
    tiny_icechunk_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = _session(tiny_icechunk_repo)
    expected = xr.open_datatree(session.store, engine="zarr", consolidated=False)["temp"].values
    _set_installed_icechunk(monkeypatch, "9.9.9")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tree = xr.open_datatree(session.store, engine="rustytree")
        np.testing.assert_array_equal(tree["temp"].values, expected)


#: Made-up values for a pickle state that rustytree never writes (#274): an
#: access key id, and a presigned URL whose query string is the secret.
STATE_SECRETS = ("AKIAFAKEFAKEFAKE1234", "s3://bucket/key?X-Amz-Signature=deadbeef")

#: The state of an array handle is msgpack of
#: `[{"IcechunkSession": [[byte, ...]]}, "/temp"]`. Each of these puts a string
#: where that layout has none, as a state of another tool or of a later
#: `ReopenSpec` could, and gives what serde says of it once redacted.
CORRUPT_STATES = {
    "variant": (
        lambda value: _handle_state(value, b"\x90"),
        "unknown variant `<redacted>`, expected `IcechunkSession`",
    ),
    "session-bytes": (
        lambda value: _handle_state("IcechunkSession", _msgpack_str(value)),
        'invalid type: string "<redacted>", expected a sequence',
    ),
}


@pytest.mark.parametrize("value", STATE_SECRETS + tuple(HOSTILE_SECRETS.values()))
@pytest.mark.parametrize("place", CORRUPT_STATES)
def test_a_value_in_a_corrupt_pickle_state_is_redacted(place: str, value: str) -> None:
    """The outer state of a pickled array does not decode, and serde quotes
    the value it rejects there: the error still says what failed, without the
    value (#274), as the error for the session bytes inside does (#262)."""
    state, serde_text = CORRUPT_STATES[place]
    with pytest.raises(ValueError) as excinfo:
        _reopen_array_handle(state(value))
    message = str(excinfo.value)
    assert message.startswith("rustytree: corrupt ZarrsArrayHandle pickle state. ")
    assert "have the same rustytree version" in message
    assert message.endswith("Original error: " + serde_text)
    text = _all_text_of(excinfo.value)
    for secret in STATE_SECRETS + HALVES + ("X-Amz-Signature", "deadbeef"):
        assert secret not in text


def test_a_corrupt_pickle_state_that_quotes_no_value_is_shown_whole() -> None:
    with pytest.raises(ValueError) as excinfo:
        _reopen_array_handle(b"\x92\x81")
    message = str(excinfo.value)
    assert message.startswith("rustytree: corrupt ZarrsArrayHandle pickle state. ")
    assert message.endswith(
        "Original error: IO error while reading marker: failed to fill whole buffer"
    )
