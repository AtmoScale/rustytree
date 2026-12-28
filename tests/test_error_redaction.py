"""No storage or network error holds a signed URL or a key (issue #314).

The libraries under rustytree print what they were given: `object_store` the
URL of a failed request and the body of the answer, icechunk the location of
a virtual chunk it cannot read, rustytree the URL it was asked to open. So
the userinfo of an endpoint (`https://user:pass@host`), the query string of
a presigned URL and the keys a server repeats in a refusal reached the
exception. Each test marked "on main" failed before #314; the others are
guards: the text holds no secret today, and a dependency that starts to
print one fails them.

All values are made up. A second server (`Scripted`) answers what the S3
stand-in of `conftest.py` cannot: a body of S3's own shape, a redirect.
"""

from __future__ import annotations

import base64
import logging
import os
import pickle
import socket
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import conftest
import icechunk
import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, all_text_of, handle_of, s3_endpoint

import rustytree

KEY_ID = "AKIAFAKEFAKEFAKE1234"
SECRET = "fakeSecretKey/abc+123"
TOKEN = "FakeSessionToken/xyz+789=="
USERINFO = "user:pass"
#: The query string of a presigned URL.
SIGNED = f"?X-Amz-Signature=deadbeef&X-Amz-Credential={KEY_ID}"
#: A key the store does not know: one fetched while it runs (an instance
#: profile), or the key of another party that a server names.
UNKNOWN_KEY = "ASIAFAKEUNKNOWNKEY99"
#: An SSE-C key: 32 bytes, base64.
SSE_KEY = base64.b64encode(b"fake-sse-c-key-fake-sse-c-key-32").decode()
#: What no text may hold. `pass@`, `deadbeef` and the two parts of the secret
#: key: the halves count too.
MARKERS = (
    KEY_ID,
    SECRET,
    *SECRET.split("/"),
    TOKEN,
    TOKEN.encode().hex(" "),
    SSE_KEY,
    UNKNOWN_KEY,
    USERINFO,
    "pass@",
    "X-Amz-Signature",
    "deadbeef",
)

PREFIX = "data/store"
URL = f"s3://{BUCKET}/{PREFIX}"


def _assert_no_marker(text: str | bytes) -> None:
    for marker in MARKERS:
        found = marker.encode() if isinstance(text, bytes) else marker
        assert found not in text, f"{marker!r} in {text!r}"


#: The `failure` fixture.
Failure = Callable[[Callable[[], object]], str]


@pytest.fixture
def failure(caplog: pytest.LogCaptureFixture, capfd: pytest.CaptureFixture[str]) -> Failure:
    """A function that gives the message of the error `act` raises, after
    checking that no text of it, no log record and nothing printed holds a
    marker."""

    def check(act: Callable[[], object]) -> str:
        capfd.readouterr()
        with caplog.at_level(logging.DEBUG), pytest.raises(Exception) as excinfo:  # noqa: PT011
            act()
        _assert_no_marker(all_text_of(excinfo.value))
        _assert_no_marker(caplog.text)
        printed = capfd.readouterr()
        _assert_no_marker(printed.out + printed.err)
        return str(excinfo.value)

    return check


def _open(options: dict[str, object] | None, url: str = URL, **kwargs: Any) -> xr.DataTree:
    return xr.open_datatree(url, engine="rustytree", storage_options=options, **kwargs)


def _dataset() -> xr.Dataset:
    return xr.Dataset({"t": ("x", np.arange(8.0))}, coords={"x": np.arange(8)}).chunk(x=2)


@pytest.fixture
def store(s3: S3Stub, tmp_path: Path) -> list[str]:
    """A plain store at `URL` on `s3`; the keys of the chunks of `t`."""
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict({"/": _dataset()}).to_zarr(path, zarr_format=3, consolidated=True)
    s3.put_tree(path, PREFIX)
    chunks = [key for key in s3.objects if key.startswith(f"{PREFIX}/t/c/")]
    assert chunks
    return chunks


def _static(endpoint: str) -> dict[str, object]:
    """`storage_options` with static keys and a session token."""
    return {
        "endpoint": endpoint,
        "allow_http": True,
        "region": "us-east-1",
        "access_key_id": KEY_ID,
        "secret_access_key": SECRET,
        "session_token": TOKEN,
    }


def _anonymous(endpoint: str) -> dict[str, object]:
    return {"endpoint": endpoint, "allow_http": True, "region": "us-east-1", "anon": True}


def _with_userinfo(endpoint: str) -> str:
    """`endpoint` with `USERINFO` before its host."""
    scheme, _, rest = endpoint.partition("://")
    return f"{scheme}://{USERINFO}@{rest}"


def _closed_port() -> int:
    """A port of 127.0.0.1 that nothing listens on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Scripted(ThreadingHTTPServer):
    """Answers every `GET` and `HEAD` with `status`, `headers` and `body`,
    and keeps the request lines."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _ScriptedHandler)
        self.status = 403
        self.headers: dict[str, str] = {}
        self.body = ""
        self.requests: list[str] = []
        #: The headers of each request.
        self.sent: list[dict[str, str]] = []


class _ScriptedHandler(BaseHTTPRequestHandler):
    server: Scripted
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:
        self.server.requests.append(self.requestline)
        self.server.sent.append(dict(self.headers))
        data = self.server.body.encode()
        self.send_response(self.server.status)
        for name, value in self.server.headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command == "GET":
            self.wfile.write(data)

    do_HEAD = do_GET


@pytest.fixture
def scripted(s3: S3Stub) -> Iterator[Scripted]:
    """A running `Scripted` (`s3` clears the environment of `AWS_*`)."""
    server = Scripted()
    thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


#: The body S3 answers a request with whose signature does not match: it
#: names the access key id, and its canonical request holds the session token
#: (a signed header). The resource is not S3's: a proxy that names the
#: presigned URL it was sent.
_SIGNATURE_DOES_NOT_MATCH = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>SignatureDoesNotMatch</Code>'
    "<Message>The request signature we calculated does not match the signature you provided."
    f"</Message><AWSAccessKeyId>{KEY_ID}</AWSAccessKeyId>"
    "<StringToSign>AWS4-HMAC-SHA256\n20261227T000000Z</StringToSign>"
    f"<CanonicalRequest>GET\n/{BUCKET}/{PREFIX}/zarr.json\n\nhost:127.0.0.1\n"
    f"x-amz-security-token:{TOKEN}\n</CanonicalRequest>"
    f"<Resource>https://{USERINFO}@proxy.example/{BUCKET}/k{SIGNED}</Resource>"
    "<RequestId>0123456789ABCDEF</RequestId></Error>"
)


# ---- (e), (d): a plain store whose server repeats the keys (on main) ------


@pytest.mark.parametrize("status", [400, 401, 403])
@pytest.mark.parametrize("failing", ["open", "read"])
def test_keys_a_server_repeats_are_not_in_the_error_of_a_plain_store(
    s3: S3Stub,
    store: list[str],
    failing: str,
    status: int,
    failure: Failure,
) -> None:
    """On main: the stand-in repeats the `Authorization` header (the access
    key id) and the session token in its refusal, of the root's metadata on
    an open, or of a chunk on a read. A 401 or 403 is an I/O error on its
    way, a 400 is text: both are redacted."""
    s3.echo_credentials = True
    options = _static(s3_endpoint(s3))
    if failing == "open":
        s3.refused[f"{PREFIX}/zarr.json"] = status
        message = failure(lambda: _open(options))
    else:
        tree = _open(options)
        s3.refused.update(dict.fromkeys(store, status))
        message = failure(lambda: tree["t"].values)
    # The error still says what failed, where, and what the server said.
    assert f"{s3_endpoint(s3)}/{BUCKET}/{PREFIX}/" in message
    assert f"{status} " in message
    assert "<Code>Refused</Code>" in message
    assert "Credential=<redacted>/" in message
    assert message.endswith(" <redacted></Message></Error>")


def test_keys_from_the_environment_are_redacted_too(
    s3: S3Stub,
    monkeypatch: pytest.MonkeyPatch,
    failure: Failure,
) -> None:
    """On main. The keys of a plain store come from `storage_options` or
    from the environment; a server repeats either."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", KEY_ID)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.setenv("AWS_SESSION_TOKEN", TOKEN)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    s3.echo_credentials = True
    s3.refused[f"{PREFIX}/zarr.json"] = 403
    options = {"endpoint": s3_endpoint(s3), "allow_http": True, "region": "us-east-1"}
    message = failure(lambda: _open(options))
    assert "Credential=<redacted>/" in message


def test_a_listing_a_server_refuses_holds_no_key(
    s3: S3Stub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: Failure,
) -> None:
    """On main. Without consolidated metadata the open lists the store: the
    error of a list request is text `zarrs_object_store` builds. Its URL has
    a query string (the prefix listed), which is redacted as any other; the
    status and the allowed fields of the answer after it stay."""
    path = tmp_path / "store.zarr"
    xr.DataTree.from_dict({"/": _dataset()}).to_zarr(path, zarr_format=3, consolidated=False)
    s3.put_tree(path, PREFIX)

    def refuse(handler: Any, query: dict[str, list[str]], body: bool) -> None:
        handler._reply(403, _SIGNATURE_DOES_NOT_MATCH.encode(), body)

    monkeypatch.setattr(conftest._S3Handler, "_list", refuse)
    options = _static(s3_endpoint(s3))
    message = failure(lambda: _open(options))
    assert any("list-type=2" in line for line in s3.requests), s3.requests
    assert f"GET {s3_endpoint(s3)}/{BUCKET}?<redacted>" in message
    assert "<Code>SignatureDoesNotMatch</Code>" in message
    assert "<RequestId>0123456789ABCDEF</RequestId></Error> (4 more not shown)" in message


@pytest.mark.parametrize("status", [400, 403, 409, 412])
def test_a_body_of_s3s_own_shape_holds_no_key_and_no_signed_url(
    scripted: Scripted,
    status: int,
    failure: Failure,
) -> None:
    """On main: `object_store` puts the body of every answer that is not a
    success in its error, whatever the status (#314, case e)."""
    scripted.status, scripted.body = status, _SIGNATURE_DOES_NOT_MATCH
    options = _static(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    # What the error is and its request id stay; the four elements that
    # repeat the request (the key id, the token, the signed URL) go.
    assert f"{status} " in message
    assert message.endswith(
        "<Error><Code>SignatureDoesNotMatch</Code><Message>The request signature we "
        "calculated does not match the signature you provided.</Message>"
        "<RequestId>0123456789ABCDEF</RequestId></Error> (4 more not shown)"
    )


def test_an_sse_c_key_from_the_environment_is_redacted_too(
    scripted: Scripted, monkeypatch: pytest.MonkeyPatch, failure: Failure
) -> None:
    """The fourth secret of a plain store: a customer encryption key, which
    `object_store` takes from the environment only and sends with every
    request, as a signed header. Here the server repeats it in its message."""
    monkeypatch.setenv("AWS_SERVER_SIDE_ENCRYPTION", "sse-c")
    monkeypatch.setenv("AWS_SSE_CUSTOMER_KEY_BASE64", SSE_KEY)
    header = "x-amz-server-side-encryption-customer-key"
    scripted.body = f"<Error><Code>Refused</Code><Message>{header}:{SSE_KEY}</Message></Error>"
    options = _static(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    assert scripted.sent[0][header] == SSE_KEY
    assert f"<Message>{header}:<redacted></Message>" in message


def test_a_token_a_server_repeats_in_hex_is_not_shown(scripted: Scripted, failure: Failure) -> None:
    """S3's answer to a signature that does not match holds the canonical
    request a second time, as the hex of its bytes: a form of the token that
    cannot be searched for. Only the allowed fields of an answer are shown."""
    request = f"GET\n/{BUCKET}/{PREFIX}/zarr.json\n\nx-amz-security-token:{TOKEN}\n"
    scripted.body = _SIGNATURE_DOES_NOT_MATCH.replace(
        "<RequestId>",
        f"<CanonicalRequestBytes>{request.encode().hex(' ')}</CanonicalRequestBytes><RequestId>",
    )
    options = _static(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    assert "</RequestId></Error> (5 more not shown)" in message


#: Answers that are not an S3 error document, each holding `UNKNOWN_KEY`.
_OTHER_ANSWERS = {
    "html": f"<html><body><h1>403 Forbidden</h1><p>key {UNKNOWN_KEY}</p></body></html>",
    "json": f'{{"error": "AccessDenied", "accessKeyId": "{UNKNOWN_KEY}"}}',
    "text": f"access denied for {UNKNOWN_KEY}",
    "cut-short": f"<Error><Code>AccessDenied</Code><Message>denied to {UNKNOWN_KEY}",
    "nested": f"<Error><Code>AccessDenied</Code><Detail><Key>{UNKNOWN_KEY}</Key></Detail></Error>",
    "cdata": f"<Error><Code>AccessDenied</Code><Message><![CDATA[{UNKNOWN_KEY}]]></Message></Error>",
    "other-root": f"<ErrorResponse><Error><Code>{UNKNOWN_KEY}</Code></Error></ErrorResponse>",
    "text-after": f"<Error><Code>AccessDenied</Code></Error>{UNKNOWN_KEY}",
}


@pytest.mark.parametrize("options_of", [_anonymous, _static])
@pytest.mark.parametrize("answer", list(_OTHER_ANSWERS))
def test_an_answer_that_is_not_an_s3_error_document_is_not_shown(
    scripted: Scripted,
    answer: str,
    options_of: Callable[[str], dict[str, object]],
    failure: Failure,
) -> None:
    """HTML of a proxy, JSON, plain text, XML cut short or of another shape:
    nothing of it is shown, the status is. No key is needed to find what to
    leave out, so an anonymous store is covered too."""
    scripted.body = _OTHER_ANSWERS[answer]
    options = options_of(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    assert message.endswith("403 Forbidden: <answer not shown: not an S3 error document>")


def test_an_answer_to_a_chunk_read_of_an_anonymous_store_is_not_shown(
    s3: S3Stub, store: list[str], failure: Failure
) -> None:
    """The error of a read does not pass where the error of an open becomes
    a Python exception, and an anonymous store has no keys to wrap it for:
    the read cuts the answer down itself."""
    tree = _open(_anonymous(s3_endpoint(s3)))
    s3.refused.update(dict.fromkeys(store, 403))
    s3.refusal_body = f"<html><body>denied: {UNKNOWN_KEY}</body></html>".encode()
    message = failure(lambda: tree["t"].values)
    assert message.startswith("zarrs read failed: ")
    assert message.endswith("403 Forbidden: <answer not shown: not an S3 error document>")


@pytest.mark.parametrize("options_of", [_anonymous, _static])
def test_only_the_allowed_fields_of_an_s3_error_document_are_shown(
    scripted: Scripted, options_of: Callable[[str], dict[str, object]], failure: Failure
) -> None:
    """`ExpiredToken`, as S3 answers it: the token is in `Token-0`. The six
    allowed fields are shown as they came; an element that is not one of
    them, known (`Token-0`, `AWSAccessKeyId`) or not, is left out, with the
    key it holds."""
    scripted.status = 400
    scripted.body = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<Error><Code>ExpiredToken</Code>'
        "<Message>The provided token has expired.</Message>"
        f"<Token-0>{TOKEN}</Token-0><AWSAccessKeyId>{UNKNOWN_KEY}</AWSAccessKeyId>"
        f"<Made-Up>{UNKNOWN_KEY}</Made-Up><{UNKNOWN_KEY}/>"
        "<RequestId>0123456789ABCDEF</RequestId><HostId>aG9zdC1pZA==</HostId>"
        "<Endpoint>bucket.s3.eu-west-1.amazonaws.com</Endpoint><Region>eu-west-1</Region>"
        "</Error>"
    )
    options = options_of(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    assert message.endswith(
        "400 Bad Request: <Error><Code>ExpiredToken</Code>"
        "<Message>The provided token has expired.</Message>"
        "<RequestId>0123456789ABCDEF</RequestId><HostId>aG9zdC1pZA==</HostId>"
        "<Endpoint>bucket.s3.eu-west-1.amazonaws.com</Endpoint><Region>eu-west-1</Region>"
        "</Error> (4 more not shown)"
    )


def test_an_allowed_field_that_repeats_a_key_or_a_signed_url_is_redacted(
    scripted: Scripted, failure: Failure
) -> None:
    """`Message` is free text, and a server that is not S3 can put anything
    in it: the keys of the store and the URLs in it are still redacted. So
    are those in the other allowed fields."""
    scripted.body = (
        f"<Error><Code>{KEY_ID}</Code>"
        f"<Message>key {KEY_ID} with {SECRET} and {TOKEN} may not read "
        f"https://{USERINFO}@host.example/k{SIGNED}</Message>"
        f"<RequestId>{TOKEN}</RequestId><HostId>{SECRET}</HostId>"
        f"<Endpoint>https://{USERINFO}@host.example</Endpoint><Region>{KEY_ID}</Region></Error>"
    )
    options = _static(s3_endpoint(scripted))
    message = failure(lambda: _open(options))
    assert message.endswith(
        "<Error><Code><redacted></Code><Message>key <redacted> with <redacted> and <redacted> "
        "may not read https://<redacted>@host.example/k?<redacted></Message>"
        "<RequestId><redacted></RequestId><HostId><redacted></HostId>"
        "<Endpoint>https://<redacted>@host.example</Endpoint><Region><redacted></Region></Error>"
    )


# ---- (b): an endpoint with a userinfo (on main) ----------------------------


@pytest.mark.parametrize(
    ("failing", "credentials"),
    [
        ("open", "anonymous"),
        ("open", "static"),
        ("read", "anonymous"),
        ("read", "static"),
        # `object_store` tries a connection eleven times, for some seconds.
        ("connection", "static"),
    ],
)
def test_the_userinfo_of_an_endpoint_is_not_in_the_error_of_a_plain_store(
    s3: S3Stub,
    store: list[str],
    failing: str,
    credentials: str,
    failure: Failure,
) -> None:
    """On main: `object_store` prints the URL of the request that failed,
    with the userinfo of the endpoint, for a refusal and for a connection
    that fails (a DNS failure and a timeout print the same text)."""
    reached = f"http://127.0.0.1:{_closed_port()}" if failing == "connection" else s3_endpoint(s3)
    endpoint = _with_userinfo(reached)
    options = _static(endpoint) if credentials == "static" else _anonymous(endpoint)
    if failing == "read":
        tree = _open(options)
        s3.refused.update(dict.fromkeys(store, 403))
        message = failure(lambda: tree["t"].values)
    else:
        s3.refused[f"{PREFIX}/zarr.json"] = 403
        message = failure(lambda: _open(options))
    shown = endpoint.replace(USERINFO, "<redacted>")
    assert f"GET {shown}/{BUCKET}/{PREFIX}/" in message


@pytest.mark.parametrize("where", ["url", "endpoint"])
def test_a_password_with_a_slash_in_it_is_not_shown(
    s3: S3Stub, where: str, failure: Failure
) -> None:
    """Keys written into a URL, with the `/` of the secret key not encoded:
    the URL does not parse as meant, and the error that says so printed it.
    In the URL of the store, the part before the `/` is taken for the
    bucket; in the endpoint, a number before the `/` is taken for a port."""
    options = _anonymous(s3_endpoint(s3))
    if where == "url":
        url = f"s3://{KEY_ID}:{SECRET}@{BUCKET}/{PREFIX}"
        message = failure(lambda: _open(options, url))
        assert f"s3://<redacted>@{BUCKET}/{PREFIX}" in message
    else:
        port = _closed_port()
        options["endpoint"] = f"http://{KEY_ID}:123/{SECRET}@127.0.0.1:{port}"
        message = failure(lambda: _open(options))
        assert f"GET http://<redacted>@127.0.0.1:{port}/{BUCKET}/{PREFIX}/" in message


# ---- (f): a virtual chunk whose location is a signed URL (on main) --------


def _virtual_repository(path: Path, locations: dict[str, str]) -> icechunk.Repository:
    """A repository at `path` with a group `g` holding `v` and its dimension
    coordinate `x`, two chunks each; `locations` maps a chunk key to the URL
    of the object it is a reference to. No virtual chunk container is
    configured, so no such chunk can be read."""
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    group = zarr.create_group(store=session.store, zarr_format=3).create_group("g")
    for name in ("v", "x"):
        array = group.create_array(
            name, shape=(4,), chunks=(2,), dtype="f8", dimension_names=("x",), compressors=None
        )
        array[:] = np.arange(4.0)
    for key, location in locations.items():
        session.store.set_virtual_ref(key, location, offset=0, length=16, validate_container=False)
    session.commit("virtual")
    return repo


#: Locations no reader should print whole, with what is left of each.
_LOCATIONS = {
    "signed-s3": (f"s3://elsewhere/obj.bin{SIGNED}", "s3://elsewhere/obj.bin?<redacted>"),
    "signed-https": (
        f"https://host.example:8443/a/obj.bin{SIGNED}",
        "https://host.example:8443/a/obj.bin?<redacted>",
    ),
    "userinfo": (
        f"https://{USERINFO}@host.example/a/obj.bin",
        "https://<redacted>@host.example/a/obj.bin",
    ),
    "both": (
        f"https://{USERINFO}@[::1]:8443/a%20b/obj.bin{SIGNED}#frag",
        "https://<redacted>@[::1]:8443/a%20b/obj.bin?<redacted>",
    ),
}


@pytest.mark.parametrize("source", ["session", "path", "pickled"])
@pytest.mark.parametrize("location", list(_LOCATIONS))
def test_the_location_of_a_virtual_chunk_is_shown_without_its_secrets(
    tmp_path: Path,
    location: str,
    source: str,
    failure: Failure,
) -> None:
    """On main: icechunk prints the location of a virtual chunk that no
    container can read, on a read through a session, through an open by
    path, and through a handle that was pickled (as on a Dask worker)."""
    url, shown = _LOCATIONS[location]
    repo = _virtual_repository(tmp_path / "repo", {"g/v/c/1": url})
    if source == "path":
        tree = xr.open_datatree(str(tmp_path / "repo"), engine="rustytree", branch="main")
    else:
        tree = xr.open_datatree(repo.readonly_session("main").store, engine="rustytree")
    array = tree["g/v"]
    if source == "pickled":
        rustytree.clear_session_cache()
        array = pickle.loads(pickle.dumps(xr.DataArray(array.variable)))
    np.testing.assert_array_equal(array[:2].values, [0.0, 1.0])
    message = failure(lambda: array.values)
    assert message.startswith("zarrs read failed: no virtual chunk container can handle")
    assert f"({shown}" in message


def test_a_virtual_chunk_read_at_open_is_shown_without_its_secrets(
    tmp_path: Path, failure: Failure
) -> None:
    """On main: the open reads a dimension coordinate, so the same text
    comes from the open, as a `RuntimeError`."""
    url, shown = _LOCATIONS["both"]
    repo = _virtual_repository(tmp_path / "repo", {"g/x/c/0": url})
    store = repo.readonly_session("main").store
    message = failure(lambda: xr.open_datatree(store, engine="rustytree"))
    assert f"({shown}" in message, message
    # Left lazy, the coordinate fails when it is loaded.
    tree = xr.open_datatree(store, engine="rustytree", lazy_indexes=True)
    message = failure(lambda: tree["g"].to_dataset().indexes["x"])
    assert f"({shown}" in message, message


# ---- (g): the URL rustytree is asked to open (on main) --------------------


@pytest.mark.parametrize(
    ("url", "shown"),
    [
        (
            f"https://{USERINFO}@host.example/store.zarr{SIGNED}",
            "https://<redacted>@host.example/store.zarr?<redacted>",
        ),
        (f"gs://bucket/store.zarr{SIGNED}", "gs://bucket/store.zarr?<redacted>"),
        (f"s3://{BUCKET}/nothing{SIGNED}", f"s3://{BUCKET}/nothing?<redacted>"),
    ],
    ids=["https", "gs", "s3"],
)
def test_the_url_of_an_open_is_shown_without_its_secrets(
    s3: S3Stub,
    url: str,
    shown: str,
    failure: Failure,
) -> None:
    """On main: rustytree opens no `https://` store and says so, naming
    the URL it was given, a presigned one whole. An `s3://` URL has no query
    string (a `?` is part of the key), so the missing object was named whole
    too."""
    options = _anonymous(s3_endpoint(s3)) if url.startswith("s3://") else None
    message = failure(lambda: _open(options, url))
    assert shown in message


# ---- Guards: no secret in these today --------------------------------------


@pytest.fixture
def repository(s3: S3Stub, tmp_path: Path) -> list[str]:
    """An icechunk repository at `URL` on `s3`; its chunk and manifest keys."""
    path = tmp_path / "repo"
    repo = icechunk.Repository.create(icechunk.local_filesystem_storage(str(path)))
    session = repo.writable_session("main")
    xr.DataTree.from_dict({"/": _dataset()}).to_zarr(
        session.store, zarr_format=3, consolidated=False
    )
    session.commit("data")
    s3.put_tree(path, PREFIX)
    return [
        key for key in s3.objects if key.startswith((f"{PREFIX}/chunks/", f"{PREFIX}/manifests/"))
    ]


@pytest.mark.parametrize("failing", ["open", "read", "bad-endpoint"])
def test_an_icechunk_url_open_prints_no_url_and_no_body(
    s3: S3Stub,
    repository: list[str],
    failing: str,
    failure: Failure,
) -> None:
    """A guard (a, b, d, e for an icechunk repository): the AWS SDK that
    icechunk reads S3 with prints neither the URL of a request nor the body
    of its answer (`service error`, `dispatch failure`)."""
    s3.echo_credentials = True
    endpoint = _with_userinfo(s3_endpoint(s3))
    if failing == "bad-endpoint":
        endpoint = f"http://{USERINFO}@[::bad"
    options = _static(endpoint)

    def open_() -> xr.DataTree:
        return xr.open_datatree(
            URL, engine="rustytree", branch="main", storage_options=options, lazy_indexes=True
        )

    if failing == "read":
        # Refused before the open, which reads no manifest itself: its
        # manifest preload runs in the background, `t` is named like a
        # coordinate and its chunks are in its manifest, so a manifest the
        # preload was given would serve the read with no request.
        s3.refused.update(dict.fromkeys(repository, 403))
        tree = open_()
        s3.reads.clear()
        message = failure(lambda: tree["t"].values)
        assert {read.key for read in s3.reads} & set(repository), s3.reads
    else:
        s3.refused[f"{PREFIX}/repo"] = 403
        message = failure(open_)
    assert "object store error" in message


def test_a_session_with_static_keys_reopened_from_a_pickle_prints_none(
    s3: S3Stub,
    repository: list[str],
    failure: Failure,
) -> None:
    """A guard (a, d on a worker): a session of Python icechunk with static
    keys carries them in its bytes, icechunk's own, so the pickle of an
    array holds them (docs/usage/dask.md). The errors of a reopen and of a
    read through it do not."""
    s3.echo_credentials = True
    storage = icechunk.s3_storage(
        bucket=BUCKET,
        prefix=PREFIX,
        endpoint_url=_with_userinfo(s3_endpoint(s3)),
        allow_http=True,
        access_key_id=KEY_ID,
        secret_access_key=SECRET,
        session_token=TOKEN,
        force_path_style=True,
        region="us-east-1",
    )
    store = icechunk.Repository.open(storage).readonly_session("main").store
    tree = xr.open_datatree(store, engine="rustytree", chunks={})
    blob = pickle.dumps(tree["t"])
    assert KEY_ID.encode() in blob  # icechunk's serialization, not rustytree's

    s3.refused.update(dict.fromkeys(repository, 403))
    message = failure(lambda: pickle.loads(blob).values)
    assert message.startswith("zarrs read failed: ")
    # With the session gone from the cache, the reopen itself fails.
    rustytree.clear_session_cache()
    s3.refused.update(dict.fromkeys(list(s3.objects), 403))
    message = failure(lambda: pickle.loads(blob))
    assert "failed to reopen array" in message


def test_a_redirect_to_a_signed_url_is_not_printed(
    s3: S3Stub,
    scripted: Scripted,
    failure: Failure,
) -> None:
    """A guard (a, redirect): the error names the URL that was asked for,
    not the one the server redirected to, whether that one refuses, loops
    or is missing."""
    options = _anonymous(s3_endpoint(scripted))

    def open_() -> None:
        _open(options)

    scripted.status = 307
    s3.refused[f"{PREFIX}/zarr.json"] = 403
    targets = {
        "refused": f"{s3_endpoint(s3)}/{BUCKET}/{PREFIX}/zarr.json{SIGNED}",
        "loop": f"{s3_endpoint(scripted)}/loop{SIGNED}",
    }
    for what, target in targets.items():
        scripted.headers = {"Location": target}
        message = failure(open_)
        assert f"GET {s3_endpoint(scripted)}/{BUCKET}/{PREFIX}/zarr.json" in message, what
    assert any("X-Amz-Signature" in line for line in s3.requests), s3.requests
    scripted.headers = {}
    assert "redirect without LOCATION" in failure(open_)


@pytest.mark.parametrize(
    "broken",
    [
        {"access_key_id": KEY_ID, "secret_access_key": None, "session_token": None},
        {"secret_access_key": None},
        {"anon": SECRET},
        {"allow_http": TOKEN},
        {"region": None},
    ],
    ids=["only-key-id", "no-secret", "bad-anon", "bad-allow-http", "no-region"],
)
@pytest.mark.parametrize("kind", ["plain", "icechunk"])
def test_a_refused_configuration_names_no_value(
    s3: S3Stub,
    kind: str,
    broken: dict[str, object],
    failure: Failure,
) -> None:
    """A guard (c): an error of the store's configuration names the option,
    never a value. Nothing is stored at the URL, so an open that the
    configuration lets through fails too, for want of a store."""
    options = _static(_with_userinfo(s3_endpoint(s3))) | broken
    options = {key: value for key, value in options.items() if value is not None}
    version = {"branch": "main"} if kind == "icechunk" else {}
    failure(lambda: _open(options, **version))


def test_nothing_a_user_prints_of_a_plain_store_holds_a_key(s3: S3Stub, store: list[str]) -> None:
    """A guard (h): the reprs of what an open returns, and the refusal to
    pickle it."""
    options = _static(_with_userinfo(s3_endpoint(s3)))
    tree = _open(options, chunks={})
    lazy = _open(options)
    handle = handle_of(lazy["t"])
    shown = repr(tree) + repr(tree["t"]) + repr(lazy["t"].variable._data) + repr(handle)
    shown += repr([node.to_dataset().encoding for node in tree.subtree])
    shown += repr([var.encoding for node in tree.subtree for var in node.variables.values()])
    shown += repr(tree["t"].data.dask)
    _assert_no_marker(shown)
    for target in (tree, lazy["t"], handle):
        with pytest.raises(ValueError, match="not picklable") as excinfo:
            pickle.dumps(target)
        _assert_no_marker(all_text_of(excinfo.value))
    _assert_no_marker(pickle.dumps(tree.load()))


#: Fails two opens of the plain store at argv[1] (endpoint, with a userinfo),
#: with and without consolidated metadata, whose server repeats the keys, and
#: prints both errors.
_LOGGED = f"""
import sys
import xarray as xr

options = {{
    "endpoint": sys.argv[1], "allow_http": True, "region": "us-east-1",
    "access_key_id": {KEY_ID!r}, "secret_access_key": {SECRET!r}, "session_token": {TOKEN!r},
}}
for kwargs in ({{}}, {{"consolidated": False}}):
    try:
        xr.open_datatree({URL!r}, engine="rustytree", storage_options=options, **kwargs)
    except Exception as exc:
        print("failed", type(exc).__name__, exc)
print("ok")
"""


@pytest.mark.parametrize("level", ["trace", "debug,object_store=trace"])
def test_no_log_line_of_a_failing_plain_store_holds_a_secret(
    s3: S3Stub, store: list[str], level: str
) -> None:
    """With the logs at their most verbose and the timing lines on (on main
    the printed errors held the keys and the userinfo; the log lines of
    `object_store` hold neither)."""
    s3.echo_credentials = True
    s3.refused[f"{PREFIX}/zarr.json"] = 403
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTYTREE_LOG", "ICECHUNK_LOG")}
    env.update(RUSTYTREE_LOG=level, RUSTYTREE_TIMING="1")
    result = subprocess.run(
        [sys.executable, "-c", _LOGGED, _with_userinfo(s3_endpoint(s3))],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    failures = [line for line in result.stdout.splitlines() if line.startswith("failed ")]
    assert len(failures) == 2, result.stdout
    assert result.stdout.strip().endswith("ok"), result.stdout
    _assert_no_marker(result.stdout + result.stderr)


#: A credentials callback that fails once `CALLBACK_FAILS` is set, as a
#: token service that refuses would, naming the URL it was asked at.
_CALLBACK = f"""
import os
import icechunk

def credentials():
    if os.environ.get("CALLBACK_FAILS"):
        raise RuntimeError(
            "401 Client Error for url: https://{USERINFO}@sts.example/token{SIGNED} - Server "
            "returned non-2xx status code: 403 Forbidden: <html>{UNKNOWN_KEY}</html>"
        )
    return icechunk.S3StaticCredentials("id", "key")
"""

#: Opens the repository at argv[1] (endpoint) with the callback above, has
#: it fail, and reads through rustytree.
_REFRESHED = f"""
import os, sys
import icechunk
import xarray as xr
import callback_module

storage = icechunk.s3_storage(
    bucket={BUCKET!r}, prefix={PREFIX!r}, endpoint_url=sys.argv[1], allow_http=True,
    force_path_style=True, region="us-east-1",
    get_credentials=callback_module.credentials, scatter_initial_credentials=False,
)
store = icechunk.Repository.open(storage).readonly_session("main").store
os.environ["CALLBACK_FAILS"] = "1"
try:
    xr.open_datatree(store, engine="rustytree")
except Exception as exc:
    print("failed", type(exc).__name__, exc)
print("ok")
"""


def test_the_error_of_a_credentials_callback_is_logged_without_its_url(
    s3: S3Stub, repository: list[str], tmp_path: Path
) -> None:
    """On #316's first head: the exception of a session's credentials
    callback goes into the error rustytree hands to icechunk, which logs it
    (`Cannot load credentials`) when `RUSTYTREE_LOG` is set."""
    (tmp_path / "callback_module.py").write_text(_CALLBACK)
    env = {k: v for k, v in os.environ.items() if k not in ("RUSTYTREE_LOG", "ICECHUNK_LOG")}
    env.update(RUSTYTREE_LOG="error", PYTHONPATH=str(tmp_path))
    result = subprocess.run(
        [sys.executable, "-c", _REFRESHED, s3_endpoint(s3)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert result.stdout.strip().endswith("ok"), result.stdout
    assert "failed " in result.stdout, result.stdout
    assert "Cannot load credentials" in result.stderr, result.stderr[-2000:]
    assert "https://<redacted>@sts.example/token?<redacted>" in result.stderr
    # An answer of a server in the exception's text is cut down, as in an error.
    assert "403 Forbidden: <answer not shown: not an S3 error document>)" in result.stderr
    _assert_no_marker(result.stdout + result.stderr)


def test_values_read_with_redaction_on_are_the_stores(s3: S3Stub, store: list[str]) -> None:
    """The store that redacts its errors reads what the plain one reads, with
    the same requests."""
    plain = _open(_anonymous(s3_endpoint(s3))).load()
    sent = sorted(s3.requests)
    s3.requests.clear()
    keyed = _open(_static(s3_endpoint(s3))).load()
    assert sorted(s3.requests) == sent
    xr.testing.assert_identical(keyed, plain)
    assert {signer for _, signer in s3.signers} == {None, KEY_ID}
