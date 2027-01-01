//! The `numcodecs.zlib` codec, with every setting numcodecs writes (#350).
//!
//! zarrs decodes it, with its cargo feature `zlib`. [`register`] puts
//! [`create`] in front of it for one reason: numcodecs leaves `level` out when
//! the writer does not give one, and takes -1 for zlib's own default, and
//! zarrs 0.23.15 wants a level from 0 to 9, so such an array failed to open.
//! The setting says how to compress; decoding does not use it.
//!
//! Remove it once zarrs takes both.

use std::sync::{Arc, Once};

use zarrs::array::codec::api::{Codec, CodecRuntimePluginV3, register_codec_v3};
use zarrs::array::codec::{ZlibCodec, ZlibCodecConfiguration};
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionAliasesV3, PluginCreateError};

/// Make zarrs create `numcodecs.zlib` with [`create`]: a codec registered at
/// run time goes before the ones compiled into zarrs. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(
            ZlibCodec::matches_name_v3,
            create,
        ));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let mut configuration = metadata
        .configuration()
        .map_or_else(serde_json::Map::new, |x| (**x).clone());
    // Absent or -1: numcodecs' own default, which no read looks at.
    if configuration.get("level").is_none_or(|level| *level == -1) {
        configuration.insert("level".to_owned(), 1.into());
    }
    let metadata = MetadataV3::new_with_configuration(metadata.name(), configuration);
    let configuration: ZlibCodecConfiguration = metadata.to_typed_configuration()?;
    Ok(Codec::BytesToBytes(Arc::new(
        ZlibCodec::new_with_configuration(&configuration)?,
    )))
}
