"""Plain Zarr v3 stores read through `gs://` and `https://` URLs.

No real service here. Google Cloud Storage's XML API, which `object_store`
speaks, has the requests of S3's that the `s3` fixture of `conftest.py`
serves: `GET /bucket/key` and `ListObjectsV2`. The same stub stands for a web
server too, one that serves a directory and has no listing. Every open is
compared with `engine="zarr"` on the same directory.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import zarr
from conftest import S3_BUCKET as BUCKET
from conftest import S3Stub, s3_endpoint

SECRET = "fake-secret-0123456789"
#: A key whose JSON is given where a path is asked for.
KEY = json.dumps({"type": "service_account", "private_key": SECRET})


@pytest.fixture(autouse=True)
def no_google_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The developer's own Google credentials take no part."""
    for name in list(os.environ):
        if name.startswith("GOOGLE_") or name == "SERVICE_ACCOUNT":
            monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def gs_options(server: S3Stub, **options: object) -> dict[str, object]:
    return {"endpoint": s3_endpoint(server), "allow_http": True, **(options or {"anon": True})}


def _tree(path: Path, *, consolidated: bool = True) -> Path:
    data = xr.Dataset(
        {"t": ("x", np.arange(3.0)), "é #1": ("x", np.array([4, 5, 6]))},
        coords={"x": [10, 20, 30]},
        attrs={"title": "t"},
    )
    chunked = xr.Dataset({"v": ("y", np.arange(8.0))}, coords={"y": np.arange(8)}).chunk(y=2)
    tree = {"/": data, "/plain": chunked, "/plain/in %41": data}
    xr.DataTree.from_dict(tree).to_zarr(path, zarr_format=3, consolidated=consolidated)
    return path


def _objects_read(server: S3Stub) -> list[str]:
    """The paths of the object requests, decoded once as the service does
    (Google's client encodes the `/` of a key too)."""
    targets = [line.split()[1] for line in server.requests if "?" not in line]
    return [urllib.parse.unquote(target) for target in targets]


# ---- gs:// -------------------------------------------------------------------


@pytest.mark.parametrize("consolidated", [True, False], ids=["consolidated", "unconsolidated"])
@pytest.mark.parametrize(
    "url",
    [f"gs://{BUCKET}", f"gs://{BUCKET}/a/é [1].zarr/", f"gcs://{BUCKET}/store.zarr"],
    ids=["bucket-root", "special-prefix", "gcs-spelling"],
)
def test_gs_store_matches_engine_zarr(
    s3: S3Stub, tmp_path: Path, url: str, consolidated: bool
) -> None:
    path = _tree(tmp_path / "store.zarr", consolidated=consolidated)
    prefix = url.split("://", 1)[1].partition("/")[2].strip("/")
    s3.put_tree(path, prefix)

    expected = xr.open_datatree(path, engine="zarr", consolidated=consolidated)
    actual = xr.open_datatree(url, engine="rustytree", storage_options=gs_options(s3))
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())

    one = xr.open_dataset(url, engine="rustytree", group="plain", storage_options=gs_options(s3))
    xr.testing.assert_identical(
        one.load(), xr.open_dataset(path, engine="zarr", group="plain", consolidated=consolidated)
    )
    root = f"/{BUCKET}/{prefix}/" if prefix else f"/{BUCKET}/"
    assert f"{root}plain/v/c/3" in _objects_read(s3)


@pytest.mark.parametrize("option", [{"anon": True}, {"skip_signature": True}, {"token": "anon"}])
def test_gs_anonymous_open_sends_no_credentials(
    s3: S3Stub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, option: dict[str, object]
) -> None:
    """Nor does it look at those of the environment, broken ones included."""
    s3.put_tree(_tree(tmp_path / "store.zarr"), "store.zarr")
    monkeypatch.setenv("GOOGLE_BEARER_TOKEN", SECRET)
    monkeypatch.setenv("GOOGLE_SERVICE_ACCOUNT", "/nowhere.json")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/nowhere.json")
    url = f"gs://{BUCKET}/store.zarr"
    xr.open_datatree(url, engine="rustytree", storage_options=gs_options(s3, **option)).load()
    assert s3.authorizations and set(s3.authorizations) == {None}


def test_gs_credentials_of_the_options_win_over_the_environment(
    s3: S3Stub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s3.put_tree(_tree(tmp_path / "store.zarr"), "store.zarr")
    url = f"gs://{BUCKET}/store.zarr"
    monkeypatch.setenv("GOOGLE_BEARER_TOKEN", "from-environment")
    monkeypatch.setenv("GOOGLE_BASE_URL", s3_endpoint(s3))
    options = {"allow_http": True}
    xr.open_datatree(url, engine="rustytree", storage_options=options)
    assert set(s3.authorizations) == {"Bearer from-environment"}

    s3.authorizations.clear()
    monkeypatch.setenv("GOOGLE_SKIP_SIGNATURE", "true")
    options["bearer_token"] = "from-options"
    xr.open_datatree(url, engine="rustytree", storage_options=options)
    assert set(s3.authorizations) == {"Bearer from-options"}

    # A key file without OAuth (what an emulator is given) sends no token:
    # the one of the environment must not take its place.
    s3.authorizations.clear()
    key = {"client_email": "", "private_key": "", "private_key_id": "", "disable_oauth": True}
    del options["bearer_token"]
    options["service_account_key"] = json.dumps(key)
    xr.open_datatree(url, engine="rustytree", storage_options=options)
    assert "Bearer from-environment" not in s3.authorizations


def test_gs_http_endpoint_needs_allow_http(s3: S3Stub) -> None:
    options = {"endpoint": s3_endpoint(s3), "bearer_token": SECRET}
    with pytest.raises(RuntimeError) as caught:
        xr.open_datatree(f"gs://{BUCKET}/s.zarr", engine="rustytree", storage_options=options)
    assert SECRET not in str(caught.value)
    assert s3.requests == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"project": SECRET}, "unknown gs storage option: `project`"),
        ({"token": SECRET}, 'takes only "anon"'),
        ({"anon": SECRET}, "`anon` expects a boolean"),
        ({"bearer_token": SECRET, "service_account": SECRET}, "at most one"),
        ({"service_account_key": json.dumps(SECRET)}, "not the JSON of a service account key"),
        ({"service_account": "/nowhere.json"}, "/nowhere.json"),
        ({"service_account": KEY}, "takes the path of a file"),
        ({"application_credentials": KEY}, "takes the path of a file"),
    ],
    ids=["unknown", "token", "boolean", "two", "bad-key", "no-file", "key-as-path", "key-as-adc"],
)
def test_gs_bad_options_are_value_errors(options: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message) as caught:
        xr.open_datatree(f"gs://{BUCKET}/s.zarr", engine="rustytree", storage_options=options)
    assert SECRET not in str(caught.value)


def test_gs_errors_do_not_hold_the_token(s3: S3Stub) -> None:
    """A server that repeats the token of the request it refuses."""
    s3.refused["s.zarr/zarr.json"] = 403
    s3.echo_credentials = True
    options = gs_options(s3, bearer_token=SECRET)
    with pytest.raises(RuntimeError, match="403") as caught:
        xr.open_datatree(f"gs://{BUCKET}/s.zarr", engine="rustytree", storage_options=options)
    assert "Bearer <redacted>" in str(caught.value)
    assert SECRET not in str(caught.value)


def test_gs_open_without_credentials_hints_at_anon(
    s3: S3Stub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No credentials, and not a Google Cloud machine: the metadata server
    cannot be reached. The limit on the retries keeps this short."""
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{closed.getsockname()[1]}"
        monkeypatch.setenv("GCE_METADATA_HOST", address)
        monkeypatch.setenv("GCE_METADATA_IP", address)
        options = {"endpoint": s3_endpoint(s3), "allow_http": True}
        start = time.monotonic()
        with pytest.raises(RuntimeError, match='public bucket, pass .*"anon": True'):
            xr.open_datatree(f"gs://{BUCKET}/s.zarr", engine="rustytree", storage_options=options)
    assert time.monotonic() - start < 20
    assert s3.requests == []


def test_gs_missing_store_names_the_object(s3: S3Stub) -> None:
    url = f"gs://{BUCKET}/missing.zarr"
    with pytest.raises(KeyError, match=f"no object {url}/zarr.json.*`session.store`"):
        xr.open_datatree(url, engine="rustytree", storage_options=gs_options(s3))


# ---- https:// and http:// ----------------------------------------------------


def _web_url(server: S3Stub, path: str = "store.zarr") -> str:
    return f"{s3_endpoint(server)}/{BUCKET}/{urllib.parse.quote(path)}"


@pytest.mark.parametrize("prefix", ["store.zarr", "a/é [1].zarr"])
def test_web_store_matches_engine_zarr(s3: S3Stub, tmp_path: Path, prefix: str) -> None:
    path = _tree(tmp_path / "store.zarr")
    s3.put_tree(path, prefix)
    url = _web_url(s3, prefix)
    expected = xr.open_datatree(path, engine="zarr")
    actual = xr.open_datatree(f"{url}/", engine="rustytree")
    assert sorted(actual.groups) == sorted(expected.groups)
    xr.testing.assert_identical(actual.load(), expected.load())
    one = xr.open_dataset(url, engine="rustytree", group="/plain/in %41")
    xr.testing.assert_identical(
        one.load(), xr.open_dataset(path, engine="zarr", group="/plain/in %41")
    )
    assert f"/{BUCKET}/{prefix}/plain/v/c/3" in _objects_read(s3)
    assert all(line.startswith("GET ") and "?" not in line for line in s3.requests), s3.requests


def test_web_store_reads_part_of_a_shard_with_ranges(s3: S3Stub, tmp_path: Path) -> None:
    path = tmp_path / "store.zarr"
    data = xr.Dataset({"v": (("y", "x"), np.arange(64.0).reshape(8, 8))})
    data.to_zarr(path, zarr_format=3, encoding={"v": {"shards": (8, 8), "chunks": (2, 2)}})
    s3.put_tree(path, "store.zarr")
    opened = xr.open_dataset(_web_url(s3), engine="rustytree")
    s3.reads.clear()
    np.testing.assert_array_equal(opened["v"][3, 5].values, data["v"][3, 5].values)
    assert s3.reads and all(read.method == "GET" and read.range for read in s3.reads), s3.reads


@pytest.mark.parametrize("url", ["https://h h/s", "https://h:99999/s"])
def test_web_url_that_does_not_parse_does_not_show_its_query(url: str) -> None:
    with pytest.raises(ValueError, match="failed to build HTTP store") as caught:
        xr.open_datatree(f"{url}?a=b c&sig={SECRET}", engine="rustytree")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("secret", [SECRET, "hunter2"])
def test_web_store_sends_the_query_with_every_request(
    s3: S3Stub, tmp_path: Path, secret: str
) -> None:
    """A signed URL of a whole store (an Azure SAS): the signature applies to
    each object, and no error shows it."""
    path = _tree(tmp_path / "store.zarr")
    s3.put_tree(path, "store.zarr")
    url = f"{_web_url(s3)}?sv=1&sig={secret}"
    actual = xr.open_datatree(url, engine="rustytree")
    s3.refused["store.zarr/t/c/0"] = 403
    s3.refusal_body = f"<Error><Code>C</Code><Message>{secret}</Message></Error>".encode()
    with pytest.raises(Exception, match="403") as caught:
        actual["t"].load()
    assert secret not in str(caught.value)
    targets = [line.split()[1] for line in s3.requests]
    assert targets and all(target.endswith(f"?sv=1&sig={secret}") for target in targets), targets

    with pytest.raises(KeyError, match="no object") as missing:
        xr.open_datatree(f"{_web_url(s3, 'no.zarr')}?sig={secret}", engine="rustytree")
    assert secret not in str(missing.value)


@pytest.mark.parametrize(
    ("open_", "consolidated"),
    [
        (lambda url: xr.open_datatree(url, engine="rustytree"), False),
        (lambda url: xr.open_dataset(url, engine="rustytree", group="plain"), False),
        (lambda url: xr.open_datatree(url, engine="rustytree", consolidated=False), True),
    ],
    ids=["tree", "group", "consolidated=False"],
)
def test_web_store_without_consolidated_metadata_says_so(
    s3: S3Stub, tmp_path: Path, open_: Callable[[str], object], consolidated: bool
) -> None:
    """A web server has no listing, so no open can find the nodes: an error,
    with no request for a listing, never a tree with nodes missing."""
    path = _tree(tmp_path / "store.zarr", consolidated=consolidated)
    s3.put_tree(path, "store.zarr")
    with pytest.raises(RuntimeError, match="zarr.consolidate_metadata"):
        open_(_web_url(s3))
    assert all(line.startswith("GET ") and "?" not in line for line in s3.requests), s3.requests

    zarr.consolidate_metadata(path, zarr_format=3)
    s3.put_tree(path, "store.zarr")
    assert xr.open_datatree(_web_url(s3), engine="rustytree").groups


def test_web_url_takes_no_storage_options(s3: S3Stub) -> None:
    with pytest.raises(ValueError, match="unknown storage option: `anon`"):
        xr.open_datatree(_web_url(s3), engine="rustytree", storage_options={"anon": True})


@pytest.mark.parametrize("url", [f"https://user:{SECRET}@h/s.zarr", f"https://h/s?s={SECRET}#x"])
def test_web_url_with_a_password_or_a_fragment_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match="cannot open this https:// URL") as caught:
        xr.open_datatree(url, engine="rustytree")
    assert SECRET not in str(caught.value)


@pytest.mark.parametrize("version", [{"branch": "main"}, {"tag": "v1"}])
@pytest.mark.parametrize("url", ["gs://bucket/repo", "https://host/repo"])
def test_icechunk_version_of_a_cloud_url_is_refused(url: str, version: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="session.store"):
        xr.open_datatree(url, engine="rustytree", **version)
