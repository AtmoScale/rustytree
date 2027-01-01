//! Codecs that only Python has (#340).
//!
//! zarrs makes the codecs of every array when it is opened, and has no way to
//! use a codec registered in Python, so one array with such a codec failed
//! the open of the whole tree. [`with_python_codecs`] puts one codec of our
//! own, [`PythonCodecs`], in the place of a codec chain that holds a codec
//! zarrs does not know. It makes nothing at open, and decodes each chunk with
//! zarr-python (`python/rustytree/_python_codecs.py`), which finds the codec
//! in its registry. When zarr-python does not know it either, that read
//! raises, not the open.
//!
//! The whole chain goes to zarr-python, not the unknown codec alone: only
//! zarr-python can say whether that codec is a filter, a serializer or a
//! compressor, and which dtype and shape it leaves for the next one. The
//! codecs within a shard are a chain of their own: when only they hold an
//! unknown codec, zarrs still reads the shard, and a read of a part of it
//! fetches only the inner chunks it needs.

use std::borrow::Cow;
use std::collections::HashSet;
use std::num::NonZeroU64;
use std::sync::{Arc, LazyLock, Once, RwLock};

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyKeyboardInterrupt;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyTuple};
use serde_json::Value;
use zarrs::array::codec::FixedScaleOffsetCodec;
use zarrs::array::codec::api::{
    ArrayBytes, ArrayBytesOffsets, ArrayBytesRaw, ArrayCodecTraits, ArrayToBytesCodecTraits,
    BytesRepresentation, Codec, CodecError, CodecMetadataOptions, CodecOptions,
    CodecRuntimePluginV3, CodecTraits, PartialDecoderCapability, PartialEncoderCapability,
    RecommendedConcurrency, register_codec_v3,
};
use zarrs::array::{ArrayMetadata, ArrayMetadataV3, ChunkShapeTraits, DataType, FillValue};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionAliasesV3, PluginCreateError, ZarrVersion};

use crate::array::{SHARDING_CODEC, codec_metadata_json};

/// The name [`PythonCodecs`] has in the metadata zarrs builds an array from.
/// It is in no store: [`stored_codecs`] gives the stored codecs back.
const NAME: &str = "rustytree.python_codecs";

/// The key of its configuration that holds the codecs it stands for.
const CODECS: &str = "codecs";

/// The key of a sharding codec's configuration that holds the codecs of the
/// shard index.
const INDEX_CODECS: &str = "index_codecs";

/// The key of its configuration that holds the path of the array.
const PATH: &str = "path";

/// The key of its configuration that holds the metadata zarr-python makes
/// them from, as a JSON string.
const DOCUMENT: &str = "document";

zarrs::plugin::impl_extension_aliases!(PythonCodecs, v3: NAME);

/// Make zarrs create [`PythonCodecs`]. Once per process, before the first
/// array that needs it.
fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(|name: &str| name == NAME, create));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let text = |key: &str| {
        metadata
            .configuration()
            .and_then(|configuration| configuration.get(key)?.as_str())
            .map(str::to_owned)
            .ok_or_else(|| PluginCreateError::from(format!("{NAME} has no {key}")))
    };
    Ok(Codec::ArrayToBytes(Arc::new(PythonCodecs {
        path: text(PATH)?,
        document: text(DOCUMENT)?,
        decoder: PyOnceLock::new(),
    })))
}

/// Whether zarrs has a codec called `name`, whatever its configuration. A
/// name of the store's own that is ours is one it does not have.
fn zarrs_knows(name: &str) -> bool {
    /// The names found so far: an open asks for the same few for every array.
    static KNOWN: LazyLock<RwLock<HashSet<String>>> = LazyLock::new(RwLock::default);
    if name == NAME {
        return false;
    }
    if KNOWN.read().is_ok_and(|known| known.contains(name)) {
        return true;
    }
    // zarrs looks the name up first: any other error is about the
    // configuration, left out here.
    let known = !matches!(
        Codec::from_metadata(&MetadataV3::new(name)),
        Err(PluginCreateError::Unsupported(_))
    );
    if known && let Ok(mut names) = KNOWN.write() {
        names.insert(name.to_owned());
    }
    known
}

/// Whether zarrs can make `codec`, as far as the names say: its own, and
/// those of the codecs within its shards and of their index. One marked
/// `must_understand: false` counts too: zarrs would skip it, and read other
/// values than zarr-python, which does not look at the mark.
fn zarrs_can_make(codec: &MetadataV3) -> bool {
    zarrs_knows(codec.name())
        && (codec.name() != SHARDING_CODEC
            || codec.configuration().is_none_or(|configuration| {
                [CODECS, INDEX_CODECS]
                    .iter()
                    .all(|key| all_known(configuration.get(*key)))
            }))
}

/// [`zarrs_can_make`] for the codecs of a sharding codec's configuration:
/// each a name, or an object with one. Read as they are, with no copy: this
/// runs for every sharded array of an open.
fn all_known(codecs: Option<&Value>) -> bool {
    codecs
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .all(|codec| {
            let Some(name) = codec.as_str().or_else(|| codec["name"].as_str()) else {
                return true; // not a codec: zarrs says so
            };
            zarrs_knows(name)
                && (name != SHARDING_CODEC
                    || [CODECS, INDEX_CODECS]
                        .iter()
                        .all(|key| all_known(codec["configuration"].get(*key))))
        })
}

/// The codecs in the configuration of `codec`: those within the shards of a
/// sharding codec, or those [`PythonCodecs`] stands for.
fn inner_codecs(codec: &MetadataV3) -> Option<Vec<MetadataV3>> {
    serde_json::from_value(codec.configuration()?.get(CODECS)?.clone()).ok()
}

/// `codec`, a sharding codec, with `codecs` within its shards.
fn with_inner_codecs(codec: &MetadataV3, codecs: &[MetadataV3]) -> Option<MetadataV3> {
    let mut configuration: serde_json::Map<_, _> = (**codec.configuration()?).clone();
    configuration.insert(CODECS.to_owned(), serde_json::to_value(codecs).ok()?);
    Some(
        MetadataV3::new_with_configuration(codec.name(), configuration)
            .with_must_understand(codec.must_understand()),
    )
}

/// `metadata` with [`PythonCodecs`] in the place of each codec chain that
/// holds a codec zarrs does not know; most often `metadata` as it is. Every
/// array has to be made from what this returns. `path` is the array's, for the
/// errors of its reads.
pub(crate) fn with_python_codecs(metadata: ArrayMetadata, path: &str) -> ArrayMetadata {
    let ArrayMetadata::V3(mut metadata) = metadata else {
        return metadata;
    };
    if let Some(codecs) = replaced(&metadata, path) {
        metadata.codecs = codecs;
    }
    ArrayMetadata::V3(metadata)
}

/// The codecs [`with_python_codecs`] gives `metadata`, when they are not its
/// own.
fn replaced(metadata: &ArrayMetadataV3, path: &str) -> Option<Vec<MetadataV3>> {
    if metadata.codecs.iter().all(zarrs_can_make) && !has_unsupported_filter(metadata) {
        return None;
    }
    if let Some(sharding) = with_inner_codecs_replaced(metadata, path) {
        return Some(vec![sharding]);
    }
    Some(vec![python_codecs(metadata, path)?])
}

/// Whether `metadata` has the filter `numcodecs.fixedscaleoffset`, also within
/// its shards, on a dtype that zarrs does not have it for.
fn has_unsupported_filter(metadata: &ArrayMetadataV3) -> bool {
    fn holds(codec: &MetadataV3) -> bool {
        FixedScaleOffsetCodec::matches_name_v3(codec.name())
            || (codec.name() == SHARDING_CODEC
                && inner_codecs(codec).is_some_and(|inner| inner.iter().any(holds)))
    }
    ["float16", "complex64", "complex128"].contains(&metadata.data_type.name())
        && metadata.codecs.iter().any(holds)
}

/// The sharding codec of `metadata` with only the codecs within its shards
/// replaced, when zarrs can still read its shards. `None` for shards with
/// another codec around them: a filter before the sharding codec can change
/// the dtype its inner codecs get, and every read takes whole shards anyway.
fn with_inner_codecs_replaced(metadata: &ArrayMetadataV3, path: &str) -> Option<MetadataV3> {
    let [sharding] = metadata.codecs.as_slice() else {
        return None;
    };
    let configuration = sharding.configuration()?;
    if sharding.name() != SHARDING_CODEC || !all_known(configuration.get(INDEX_CODECS)) {
        return None;
    }
    // An inner chunk, as an array of one chunk.
    let inner_shape = configuration.get("chunk_shape")?.clone();
    let mut inner = metadata.clone();
    inner.shape = serde_json::from_value(inner_shape.clone()).ok()?;
    inner.chunk_grid = MetadataV3::new_with_configuration(
        "regular",
        serde_json::Map::from_iter([("chunk_shape".to_owned(), inner_shape)]),
    );
    inner.codecs = inner_codecs(sharding)?;
    with_inner_codecs(sharding, &replaced(&inner, path)?)
}

/// [`PythonCodecs`] for the codecs of `metadata`.
fn python_codecs(metadata: &ArrayMetadataV3, path: &str) -> Option<MetadataV3> {
    let mut document: serde_json::Map<String, Value> =
        serde_json::from_str(&codec_metadata_json(metadata).ok()?).ok()?;
    // zarr-python shows each codec the array's shape and chunk grid. A grid
    // that is not regular stays the placeholder: zarr-python refuses one
    // unless its config allows it.
    document.insert("shape".into(), metadata.shape.clone().into());
    if metadata.chunk_grid.name() == "regular" {
        document.insert(
            "chunk_grid".into(),
            serde_json::to_value(&metadata.chunk_grid).ok()?,
        );
    }
    register();
    let configuration = serde_json::Map::from_iter([
        (PATH.to_owned(), path.into()),
        (
            CODECS.to_owned(),
            serde_json::to_value(&metadata.codecs).ok()?,
        ),
        (
            DOCUMENT.to_owned(),
            serde_json::to_string(&document).ok()?.into(),
        ),
    ]);
    Some(MetadataV3::new_with_configuration(NAME, configuration))
}

/// The codecs of an array as its store has them, from the `codecs` of its
/// zarrs metadata: what [`with_python_codecs`] replaced is put back.
pub(crate) fn stored_codecs(codecs: &[MetadataV3]) -> Cow<'_, [MetadataV3]> {
    // `with_python_codecs` leaves an array it changes with one codec.
    let stored = match codecs {
        [codec] if codec.name() == NAME => inner_codecs(codec),
        [codec] if codec.name() == SHARDING_CODEC => inner_codecs(codec)
            .and_then(|inner| match stored_codecs(&inner) {
                Cow::Borrowed(_) => None,
                Cow::Owned(inner) => with_inner_codecs(codec, &inner),
            })
            .map(|codec| vec![codec]),
        _ => None,
    };
    stored.map_or(Cow::Borrowed(codecs), Cow::Owned)
}

/// A codec chain that zarr-python decodes, whole chunk by whole chunk.
struct PythonCodecs {
    /// The path of the array.
    path: String,
    /// Zarr v3 metadata of an array with these codecs, for zarr-python.
    document: String,
    /// The `ChunkDecoder` of `rustytree._python_codecs`, made by the first
    /// decode. One that could not be made is tried again by the next: the
    /// codec may have been registered since.
    decoder: PyOnceLock<Py<PyAny>>,
}

impl std::fmt::Debug for PythonCodecs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PythonCodecs")
            .field("path", &self.path)
            .field("document", &self.document)
            .finish_non_exhaustive()
    }
}

/// Leave a Ctrl-C pending that a decode took: the errors of zarrs carry no
/// Python exception, so `read_subset` raises it when it looks for signals.
/// Not done in Python, where the next bytecode would raise it.
fn interrupt_again(py: Python<'_>) {
    // It fails only where the signal has no handler to run.
    let _ = py
        .import("_thread")
        .and_then(|thread| thread.call_method0("interrupt_main"));
}

/// What Python returns for a chunk: the bytes of its elements, and the
/// offsets of each in them when their length varies.
type PythonChunk<'py> = (PyReadonlyArray1<'py, u8>, Option<Vec<usize>>);

impl PythonCodecs {
    fn decode_in_python(
        &self,
        py: Python<'_>,
        encoded: &[u8],
        shape: &[NonZeroU64],
    ) -> PyResult<(Vec<u8>, Option<Vec<usize>>)> {
        let decoder = self.decoder.get_or_try_init(py, || {
            py.import("rustytree._python_codecs")?
                .getattr("ChunkDecoder")?
                .call1((self.document.as_str(),))
                .map(Bound::unbind)
        })?;
        let shape: Vec<u64> = shape.iter().map(|n| n.get()).collect();
        let chunk = decoder.bind(py).call_method1(
            "decode",
            (PyBytes::new(py, encoded), PyTuple::new(py, shape)?),
        )?;
        let (bytes, offsets): PythonChunk<'_> = chunk.extract()?;
        Ok((bytes.as_slice()?.to_vec(), offsets))
    }
}

impl CodecTraits for PythonCodecs {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        // Asked for only to write metadata, which rustytree never does.
        None
    }

    fn partial_decoder_capability(&self) -> PartialDecoderCapability {
        PartialDecoderCapability {
            partial_read: false,
            partial_decode: false,
        }
    }

    fn partial_encoder_capability(&self) -> PartialEncoderCapability {
        PartialEncoderCapability {
            partial_encode: false,
        }
    }
}

impl ArrayCodecTraits for PythonCodecs {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToBytesCodecTraits for PythonCodecs {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToBytesCodecTraits> {
        self as Arc<dyn ArrayToBytesCodecTraits>
    }

    fn encoded_representation(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
        _fill_value: &FillValue,
    ) -> Result<BytesRepresentation, CodecError> {
        Ok(BytesRepresentation::UnboundedSize)
    }

    fn encode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytesRaw<'a>, CodecError> {
        Err(CodecError::Other("rustytree only reads".to_owned()))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytesRaw<'a>,
        shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        // Every read releases the GIL before it waits for its chunks, so this
        // thread can take it. `None`: Python is shutting down.
        let (bytes, offsets) = Python::try_attach(|py| {
            self.decode_in_python(py, &bytes, shape).map_err(|err| {
                let message = format!("array {}: {err}", self.path);
                // Last: anything that runs Python code would raise it here.
                if err.is_instance_of::<PyKeyboardInterrupt>(py) {
                    interrupt_again(py);
                }
                CodecError::Other(message)
            })
        })
        .ok_or_else(|| CodecError::Other("Python is shutting down".to_owned()))??;
        let bytes = match offsets {
            None => ArrayBytes::new_flen(bytes),
            Some(offsets) => {
                let offsets = ArrayBytesOffsets::new(offsets)
                    .map_err(|err| CodecError::Other(err.to_string()))?;
                ArrayBytes::new_vlen(bytes, offsets)?
            }
        };
        // zarrs writes them into the output of a read.
        bytes.validate(shape.num_elements_u64(), data_type)?;
        Ok(bytes)
    }
}
