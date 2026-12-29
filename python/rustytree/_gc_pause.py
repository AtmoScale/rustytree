"""Pause Python's cyclic garbage collector while a tree is built.

Building the tree of a store with hundreds of groups allocates hundreds of
thousands of objects that all stay alive. The collector runs again and again
on the way, each time walking them and everything else the process holds, and
finds nothing to free (#311).
"""

from __future__ import annotations

import gc
import threading
from collections.abc import Iterator
from contextlib import contextmanager

_lock = threading.Lock()
#: How many `gc_paused` blocks are running, in all threads.
_running = 0
#: Whether the first of them found the collector enabled.
_was_enabled = False


@contextmanager
def gc_paused() -> Iterator[None]:
    """Keep the collector off inside the block, and leave it as it was.

    The collector is one per process, so blocks that overlap in several
    threads share one pause: the first turns it off, the last turns it back
    on. A collector the caller had turned off stays off. Other threads run
    without the collector meanwhile, so the walk of the store, which waits for
    the network, stays outside the block.
    """
    global _running, _was_enabled
    with _lock:
        if _running == 0:
            _was_enabled = gc.isenabled()
            gc.disable()
        _running += 1
    try:
        yield
    finally:
        with _lock:
            _running -= 1
            if _running == 0 and _was_enabled:
                gc.enable()
