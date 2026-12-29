"""Let xarray's default-index pass return at once when it has nothing to do.

With ``create_default_indexes=True`` (its default) ``xr.open_datatree`` calls
``tree.map_over_datasets(_maybe_create_default_indexes)`` on the tree the
engine returns. That rebuilds every group and the tree, also when every
dimension coordinate has its index already, as after a ``lazy_indexes=True``
open: then the result is an equal tree (#311). An engine is not told the
keyword, and has no public way to say that its tree is indexed.

`indexed_tree` therefore marks the tree with a subclass of `DataTree` whose
``map_over_datasets`` returns the tree itself for that one function. The mark
is gone before the user gets the tree: the pass takes it off, and without the
pass (``create_default_indexes=False``) xarray's next step, reading
``tree.encoding``, does. The user always holds a plain `DataTree`.

It relies on one private name, ``xarray.backends.api._maybe_create_default_indexes``.
Where xarray lacks it, or passes another function, the pass runs as usual.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from xarray.core.dataset import Dataset
from xarray.core.datatree import DataTree

try:
    from xarray.backends.api import _maybe_create_default_indexes
except ImportError:  # pragma: no cover - depends on the installed xarray
    _maybe_create_default_indexes = None  # type: ignore[assignment]


class _IndexedTree(DataTree):
    """A tree fresh from the engine whose groups have all their indexes."""

    # No attribute of its own, so an instance can become a plain `DataTree`.
    __slots__ = ()

    def __new__(cls, *args: Any, **kwargs: Any) -> DataTree:  # type: ignore[misc]
        # Only `indexed_tree` marks a tree: what xarray builds with
        # `type(self)(...)`, a copy for example, is a plain one.
        return DataTree(*args, **kwargs)

    def _unmark(self) -> DataTree:
        self.__class__ = DataTree
        return self

    def map_over_datasets(self, func: Any, *args: Any, kwargs: Any = None) -> Any:
        tree = self._unmark()
        if func is _maybe_create_default_indexes and not args and not kwargs:
            return tree
        return tree.map_over_datasets(func, *args, kwargs=kwargs)

    @property
    def encoding(self) -> dict:
        return self._unmark().encoding

    @encoding.setter
    def encoding(self, value: Any) -> None:
        self._unmark().encoding = value

    def __reduce_ex__(self, protocol: Any) -> Any:
        return self._unmark().__reduce_ex__(protocol)


def _is_indexed(ds: Dataset) -> bool:
    """Whether the pass would find no coordinate of ``ds`` to index."""
    indexes = ds.xindexes
    return all(name in indexes for name, var in ds.variables.items() if var.dims == (name,))


def indexed_tree(tree: DataTree, groups: Iterable[Dataset]) -> DataTree:
    """``tree``, marked if every one of ``groups``, the Datasets it was built
    from, has an index on each of its dimension coordinates."""
    if (
        _maybe_create_default_indexes is not None
        and type(tree) is DataTree
        and all(map(_is_indexed, groups))
    ):
        tree.__class__ = _IndexedTree
    return tree
