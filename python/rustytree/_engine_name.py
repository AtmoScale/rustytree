"""Let xarray find ``engine="rustytree"`` without importing other packages.

For an engine it does not ship itself, xarray looks at the installed plugins:
the first open by name in a process imports every one of them, such as
rioxarray's or cfgrib's, which can take longer than the open (#290). The
engines of its own registry, ``xarray.backends.common.BACKEND_ENTRYPOINTS``,
are found without that. `register_engine`, called by ``import rustytree``, adds
rustytree to the registry, as xarray does for its own engines.

The entry point in ``pyproject.toml`` stays: it serves a process that has not
imported rustytree, and one whose xarray has another registry.

The registry is not public. Where it is missing, or its entries do not look as
they do today, nothing is added and the entry point serves every open: an
entry of the wrong shape would break the other engines too.
"""

from __future__ import annotations

from xarray.backends import common
from xarray.backends.common import BackendEntrypoint


def register_engine(name: str, backend: type[BackendEntrypoint]) -> None:
    """Add ``backend`` to xarray's registry as ``name``, if xarray has one."""
    registry = getattr(common, "BACKEND_ENTRYPOINTS", None)
    if isinstance(registry, dict) and registry and all(map(_is_entry, registry.values())):
        # The first item is the module the engine needs: None, it is imported.
        registry.setdefault(name, (None, backend))


def _is_entry(entry: object) -> bool:
    """Whether ``entry`` is a ``(module name or None, backend class)`` pair."""
    return (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[0], str | None)
        and isinstance(entry[1], type)
        and issubclass(entry[1], BackendEntrypoint)
    )
