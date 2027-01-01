# Codecs

*`numcodecs.fixedscaleoffset`* (#281, #284, #285, #301, #302). An array with
this filter is decoded by `src/fixed_scale_offset.rs`, a codec that rustytree
registers at import and that zarrs then prefers to its own; encoding stays
zarrs's. It differs from zarrs 0.23.15 in three ways. For an integer dtype
numcodecs truncates `stored / scale + offset`, where zarrs rounds it.
zarr-python does not apply the filter to the fill value, where zarrs does:
with the filter before a sharding codec, an inner chunk that was left out is
decoded from the fill value, converted to the stored type. With several
filters in a chain that is one conversion, of the array's own fill value to
the last stored type (#301): zarrs hands each filter what the one before it
made of the fill value, so `with_fill_value` gives every filter of a sharded
array the array's fill value when the array is made from its metadata. An
array with a filter that zarrs is built without (`astype`, `delta`,
`quantize` and `bitround` of numcodecs, `cast_value`) is decoded by
zarr-python, alone or in a chain (*Codecs that only Python has*, below). And
zarrs appends
the decoded elements to a `Vec` one at a time, which is not vectorized. The
filter's `dtype` and `astype` may also be spelled as names (#302): zarr-python
writes `float32` where `dtype` was left out, and zarrs knows only type
strings such as `<f4`. rustytree takes the names and one-letter codes of
`numpy.dtype`. Still refused, so that the array and its group fail to open,
are `long` and `ulong`, also as `l` and `L` (their size depends on the
platform; `l` is what `np.dtype("int64").char` gives on Linux), a letter with
a byte order (`>h`) and a type string padded with zeros (`i04`). zarrs does
not have this filter for `bool`, `float16`, `complex64` and `complex128`:
by name, letter or type string, the group opens and a read of the array fails.
An array that is itself `float16` or complex is read by zarr-python instead.
One difference from `engine="zarr"` is deliberate: for a big-endian `dtype`
(`>i2`, `>f4`) without `astype`, rustytree returns the values that were
written, and zarr-python 3.5.0 with numcodecs 0.18.0, once the array is
reopened, swaps the bytes of the stored values before it decodes them (20
written as `>i2` with offset 0 and scale 1 reads 5120). As
in NumPy, `float32` stored values are computed in `float32` and all others
in `float64`. A value that does not fit an integer dtype is converted as
NumPy converts it on x86-64, except one past the upper end of a `uint32` (or
below -2^31): rustytree takes the low 32 bits, where NumPy's vector loop
gives 0 (or 2^31). That conversion checks the range of each element and is
not vectorized either, so integer dtypes decode more slowly than float ones.
A float fill value that the stored type cannot hold is converted in the same
way, which gives what zarr-python reads for an unsigned stored type (300 is
44 as `uint8`) and for a float one (1e300 is infinity as `float32`). For a
signed one (NaN, or 300 for `int8`) zarr-python fails to read an inner chunk
that was left out, and rustytree reads it from the converted value;
zarr-python itself never leaves out such a chunk.

*`numcodecs.pcodec`* (#335). zarrs decodes it, with its cargo feature
`pcodec`. `src/pcodec.rs` is registered at import, like the codec above, and
only changes the `delta_spec` `no_op`, which numcodecs writes, to `none`, the
older name of the same setting and the only one zarrs 0.23.15 knows. Reads do
not use it.

*`numcodecs.zlib`* (#350). `src/zlib.rs` does the same for the `level` of this
codec, which zarrs 0.23.15 requires, from 0 to 9. numcodecs leaves it out when
the writer gives none, and also takes -1. Reads do not use it either.

*`scale_offset`*. zarrs 0.23.15 does not have this filter of Zarr v3, so
`src/scale_offset.rs` is registered in the same way. It decodes
`stored / scale + offset` in the dtype of the array and, as zarr-python
does, raises where an integer is not exact or out of range (`int64` wraps
around, as there). It also encodes the fill value for what comes after it, so the array's own fill value, which
`with_fill_value` gives to `fixedscaleoffset`, would be wrong behind it: in a
chain with both, `fixedscaleoffset` takes what zarrs hands it. A sharded array
with a `scale_offset` and two `fixedscaleoffset` raises on a read.

*`gribberish`*. Each chunk is one GRIB message. The crate `gribberish` holds
the codec and registers it with zarrs at link time (`use gribberish as _;` in
`src/lib.rs`). Without it zarr-python would decode these arrays, slower and
only with the Python package gribberish installed. It decodes a chunk whole,
on one thread. An array of an integer dtype, which zarr-python casts to, opens
and raises on a read.

*Codecs that only Python has* (#340). zarrs makes the codecs of every array
when a group is opened, so one codec it does not know failed the whole open.
`src/python_codecs.rs` looks at the codec names first, and puts a codec of its
own in the place of a chain that holds an unknown one. That codec makes nothing
at open. At the first read of the array it has zarr-python make the codecs
(`_python_codecs.py`), and hands it each chunk, fetched by Rust. A chain goes to
zarr-python whole, also when only one codec is unknown: zarrs has to know
whether a codec is a filter, a serializer or a compressor, and which dtype a
filter leaves, and only the Python class says so. The codecs within a shard
are a chain of their own, so zarrs still reads a shard whose inner codecs are
unknown, and a read of a part of it fetches only the inner chunks it needs. An
unknown codec before or after the sharding codec, or for the shard index, makes
each read take whole shards. A decode runs on zarr-python's event loop thread
while the Rust thread waits without the GIL, so these reads are as parallel as
zarr-python makes its codec. `codec_metadata` and `sig` hold the stored codecs,
so `encoding` is as with `engine="zarr"`. An unknown codec marked
`must_understand: false` goes to zarr-python too, which does not look at the
mark, where zarrs would skip it. A codec zarrs knows with a
configuration it does not take still fails the open.

*`transpose`* (#288). `src/transpose.rs` is registered in the same way and
replaces zarrs's decode of a fixed-size dtype. zarrs 0.23.15 copies a chunk
through ndarray's iterator over a dynamic number of dimensions, one element
at a time (timings in #292). rustytree drops the axes of length 1, joins
neighbours that stay neighbours, and hands the bytes over without a copy if
nothing is left to move. Else it copies elements, or the runs of elements
that stay together: those of 1, 2, 4, 8, 12 or 16 bytes in tiles as long
as a cache line, and those of another size one at a time. Encoding, partial
decoders, and dtypes of a variable size or optional ones are zarrs's. To be
removed once zarrs decodes as fast (zarrs/zarrs#529).
