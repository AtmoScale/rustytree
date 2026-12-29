"""The garbage collector is off while a tree is built, and only then (#311)."""

from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import xarray as xr
import zarr

from rustytree import backend
from rustytree._gc_pause import gc_paused


@pytest.fixture(autouse=True)
def _collector_as_found() -> Iterator[None]:
    was_enabled = gc.isenabled()
    gc.enable()
    yield
    (gc.enable if was_enabled else gc.disable)()


@pytest.fixture
def store(tmp_path: Path) -> str:
    root = zarr.open_group(str(tmp_path / "s.zarr"), mode="w", zarr_format=3)
    for name in "ab":
        root.create_group(name).create_array(
            "v", shape=(2,), chunks=(2,), dtype="int16", dimension_names=("x",)
        )
    return str(tmp_path / "s.zarr")


@pytest.mark.parametrize("opener", [xr.open_datatree, xr.open_groups])
@pytest.mark.parametrize("fails", [False, True])
def test_an_open_builds_with_the_collector_off_and_turns_it_back_on(
    store: str, monkeypatch: pytest.MonkeyPatch, opener: Any, fails: bool
) -> None:
    seen: list[tuple[str, bool]] = []
    walk, build = backend._walk_groups, backend._group_datasets

    def walking(*args: Any, **kwargs: Any) -> Any:
        seen.append(("walk", gc.isenabled()))
        return walk(*args, **kwargs)

    def building(*args: Any, **kwargs: Any) -> Any:
        seen.append(("build", gc.isenabled()))
        if fails:
            raise RuntimeError("the build failed")
        return build(*args, **kwargs)

    monkeypatch.setattr(backend, "_walk_groups", walking)
    monkeypatch.setattr(backend, "_group_datasets", building)
    if fails:
        with pytest.raises(RuntimeError, match="the build failed"):
            opener(store, engine="rustytree")
    else:
        opener(store, engine="rustytree")
    assert seen == [("walk", True), ("build", False)]
    assert gc.isenabled()


def test_a_collector_the_caller_turned_off_stays_off(store: str) -> None:
    gc.disable()
    xr.open_datatree(store, engine="rustytree")
    assert not gc.isenabled()


def test_overlapping_pauses_end_with_the_last() -> None:
    inside, leave = threading.Event(), threading.Event()

    def other() -> None:
        with gc_paused():
            inside.set()
            leave.wait(30)

    thread = threading.Thread(target=other, daemon=True)
    with gc_paused():
        thread.start()
        assert inside.wait(30)
    assert not gc.isenabled()  # the other thread is still building
    leave.set()
    thread.join(30)
    assert gc.isenabled()
