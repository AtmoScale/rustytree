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
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyTuple};
use zarrs::array::codec::api::{
    ArrayBytes, ArrayBytesOffsets, ArrayBytesRaw, ArrayCodecTraits, ArrayToBytesCodecTraits,
    BytesRepresentation, Codec, CodecError, CodecMetadataOptions, CodecOptions,
    CodecRuntimePluginV3, CodecTraits, PartialDecoderCapability, PartialEncoderCapability,
    RecommendedConcurrency, register_codec_v3,
};
use zarrs::array::{ArrayMetadata, ArrayMetadataV3, ChunkShapeTraits, DataType, FillValue};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{PluginCreateError, ZarrVersion};

use crate::array::{SHARDING_CODEC, codec_metadata_json};

/// The name [`PythonCodecs`] has in the metadata zarrs builds an array from.
/// It is in no store: [`stored_codecs`] gives the stored codecs back.
const NAME: &str = "rustytree.python_codecs";

/// The key of its configuration that holds the codecs it stands for.
const CODECS: &str = "codecs";

/// The key of its configuration that holds the metadata zarr-python makes
/// them from, as a JSON string.
const DOCUMENT: &str = "document";

zarrs::plugin::impl_extension_aliases!(PythonCodecs, v3: NAME);

/// Make zarrs create [`PythonCodecs`]. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(|name: &str| name == NAME, create));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let document = metadata
        .configuration()
        .and_then(|configuration| configuration.get(DOCUMENT)?.as_str())
        .ok_or_else(|| PluginCreateError::from("no array metadata for zarr-python"))?;
    Ok(Codec::ArrayToBytes(Arc::new(PythonCodecs {
        document: document.to_owned(),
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

/// Whether zarrs can make `codecs`, as far as their names say. One marked
/// `must_understand: false` counts too: zarrs would skip it, and read other
/// values than zarr-python, which does not look at the mark.
fn zarrs_knows_all(codecs: &[MetadataV3]) -> bool {
    codecs.iter().all(|codec| zarrs_knows(codec.name()))
}

/// The codecs in `configuration` of a sharding codec under `key`.
fn nested(codec: &MetadataV3, key: &str) -> Option<Vec<MetadataV3>> {
    serde_json::from_value(codec.configuration()?.get(key)?.clone()).ok()
}

/// `codec`, a sharding codec, with `codecs` within its shards.
fn with_nested(codec: &MetadataV3, codecs: &[MetadataV3]) -> Option<MetadataV3> {
    let mut configuration: serde_json::Map<_, _> = (**codec.configuration()?).clone();
    configuration.insert(CODECS.to_owned(), serde_json::to_value(codecs).ok()?);
    Some(
        MetadataV3::new_with_configuration(codec.name(), configuration)
            .with_must_understand(codec.must_understand()),
    )
}

/// `metadata` with [`PythonCodecs`] in the place of each codec chain that
/// holds a codec zarrs does not know; most often `metadata` as it is. Every
/// array has to be made from what this returns.
pub(crate) fn with_python_codecs(metadata: ArrayMetadata) -> ArrayMetadata {
    let ArrayMetadata::V3(mut metadata) = metadata else {
        return metadata;
    };
    if let Some(codecs) = replaced(&metadata) {
        metadata.codecs = codecs;
    }
    ArrayMetadata::V3(metadata)
}

/// The codecs [`with_python_codecs`] gives `metadata`, when they are not its
/// own.
fn replaced(metadata: &ArrayMetadataV3) -> Option<Vec<MetadataV3>> {
    if !zarrs_knows_all(&metadata.codecs) {
        return Some(vec![python_codecs(metadata)?]);
    }
    // Only for shards with no codec around them: a filter before the
    // sharding codec can change the dtype its inner codecs get.
    let [sharding] = metadata.codecs.as_slice() else {
        return None;
    };
    if sharding.name() != SHARDING_CODEC {
        return None;
    }
    if !zarrs_knows_all(&nested(sharding, "index_codecs")?) {
        return Some(vec![python_codecs(metadata)?]);
    }
    // An inner chunk, as an array of one chunk.
    let inner_shape = sharding.configuration()?.get("chunk_shape")?.clone();
    let mut inner = metadata.clone();
    inner.shape = serde_json::from_value(inner_shape.clone()).ok()?;
    inner.chunk_grid = MetadataV3::new_with_configuration(
        "regular",
        serde_json::Map::from_iter([("chunk_shape".to_owned(), inner_shape)]),
    );
    inner.codecs = nested(sharding, CODECS)?;
    Some(vec![with_nested(sharding, &replaced(&inner)?)?])
}

/// [`PythonCodecs`] for the codecs of `metadata`.
fn python_codecs(metadata: &ArrayMetadataV3) -> Option<MetadataV3> {
    let mut document: serde_json::Map<String, serde_json::Value> =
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
    let configuration = serde_json::Map::from_iter([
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
        [codec] if codec.name() == NAME => nested(codec, CODECS),
        [codec] if codec.name() == SHARDING_CODEC => nested(codec, CODECS)
            .and_then(|inner| match stored_codecs(&inner) {
                Cow::Borrowed(_) => None,
                Cow::Owned(inner) => with_nested(codec, &inner),
            })
            .map(|codec| vec![codec]),
        _ => None,
    };
    stored.map_or(Cow::Borrowed(codecs), Cow::Owned)
}

/// A codec chain that zarr-python decodes, whole chunk by whole chunk.
struct PythonCodecs {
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
            .field("document", &self.document)
            .finish_non_exhaustive()
    }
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
        let (bytes, offsets) = Python::try_attach(|py| self.decode_in_python(py, &bytes, shape))
            .ok_or_else(|| CodecError::Other("Python is shutting down".to_owned()))?
            .map_err(|err| CodecError::Other(err.to_string()))?;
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
