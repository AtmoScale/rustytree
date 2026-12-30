"""Decode chunks with zarr-python, for codecs that the Rust core does not have
(#340).

`src/python_codecs.rs` makes one `ChunkDecoder` for each array with such a
codec, at its first read, and calls it for each chunk (or each inner chunk of
a shard), from its own threads.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np


class ChunkDecoder:
    """Decodes the chunks of one array with zarr-python's codec pipeline."""

    __slots__ = ("_pipeline", "_spec")

    def __init__(self, document: str) -> None:
        """``document`` is the array's Zarr v3 metadata, as JSON. Raises what
        zarr-python raises for a codec it does not know (`_cannot_decode`)."""
        metadata = json.loads(document)
        names = ", ".join(codec["name"] for codec in metadata["codecs"])
        try:
            # `zarr` first, then the module that registers its codecs, as
            # `backend._zarr_is_importable` imports them.
            import zarr
            import zarr.codecs  # noqa: F401
            from zarr.core.array_spec import ArrayConfig, ArraySpec
            from zarr.core.buffer import default_buffer_prototype
            from zarr.core.metadata.v3 import ArrayV3Metadata
            from zarr.registry import get_pipeline_class
        except ImportError as exc:
            raise ImportError(
                f"rustytree has no decoder of its own for one of the codecs of this array "
                f"({names}), and reads it with the package zarr, which cannot be imported: {exc}"
            ) from exc
        try:
            parsed = ArrayV3Metadata.from_dict(metadata)
        except (KeyError, ValueError) as exc:
            # `UnknownCodecError` is a `ValueError`; older versions raised
            # `KeyError`.
            raise ValueError(
                f"rustytree has no decoder of its own for one of the codecs of this array "
                f"({names}), and zarr-python cannot make them either: "
                f"{type(exc).__name__}: {exc}. If a Python package has the codec, install or "
                f"import it, or register it with zarr.registry.register_codec"
            ) from exc
        self._pipeline = get_pipeline_class().from_codecs(parsed.codecs)
        self._spec = ArraySpec(
            shape=parsed.shape,
            dtype=parsed.data_type,
            fill_value=parsed.fill_value,
            config=ArrayConfig.from_dict({}),
            prototype=default_buffer_prototype(),
        )

    def decode(self, encoded: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, list[int] | None]:
        """The elements of the chunk of ``shape`` stored as ``encoded``, in
        row-major order: their native-endian bytes as a `uint8` array and
        None, or for elements of varying length (`str`, `bytes`) their bytes
        one after another and the offset of each, and the end."""
        from zarr.core.sync import sync

        spec = replace(self._spec, shape=shape)
        buffer = spec.prototype.buffer.from_bytes(encoded)
        # On zarr-python's own event loop thread, as its reads: this thread
        # can be one with a running loop (a Jupyter cell).
        (chunk,) = sync(self._pipeline.decode([(buffer, spec)]))
        dtype = spec.dtype.to_native_dtype()
        if dtype.kind != "T":  # `StringDType` has no byte order, and refuses one
            dtype = dtype.newbyteorder("=")
        if chunk is None:
            # A codec may say that a chunk holds nothing: zarr-python then
            # reads the fill value.
            values = np.full(shape, spec.fill_value, dtype=dtype)
        else:
            values = chunk.as_numpy_array()
            if values.shape != shape:
                # zarr-python takes the part that the chunk covers.
                values = values[tuple(slice(size) for size in shape)]
            if values.shape != shape:
                raise ValueError(
                    f"the codecs decoded a chunk of shape {chunk.shape}, expected {shape}"
                )
            values = values.astype(dtype, copy=False)
        if dtype.kind not in "OT":
            return np.ascontiguousarray(values).reshape(-1).view(np.uint8), None
        items = [item.encode() if isinstance(item, str) else bytes(item) for item in values.ravel()]
        offsets = np.cumsum([0, *map(len, items)]).tolist()
        return np.frombuffer(b"".join(items), np.uint8), offsets
