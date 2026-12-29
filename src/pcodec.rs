//! The `numcodecs.pcodec` codec, with every setting numcodecs writes (#335).
//!
//! zarrs decodes it, with its cargo feature `pcodec`. [`register`] puts
//! [`create`] in front of it for one reason: numcodecs has renamed the
//! `delta_spec` `none` to `no_op`, and zarrs 0.23.15 knows only the old name,
//! so an array written with the new one failed to open. The setting says how
//! to compress; decoding does not use it.
//!
//! Remove it once zarrs takes `no_op`.

use std::sync::{Arc, Once};

use zarrs::array::codec::api::{Codec, CodecRuntimePluginV3, register_codec_v3};
use zarrs::array::codec::{PcodecCodec, PcodecCodecConfiguration};
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionAliasesV3, PluginCreateError};

/// Make zarrs create `numcodecs.pcodec` with [`create`]: a codec registered at
/// run time goes before the ones compiled into zarrs. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(
            PcodecCodec::matches_name_v3,
            create,
        ));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let mut configuration = metadata
        .configuration()
        .map_or_else(serde_json::Map::new, |x| (**x).clone());
    if let Some(delta_spec) = configuration.get_mut("delta_spec")
        && *delta_spec == "no_op"
    {
        *delta_spec = "none".into();
    }
    let metadata = MetadataV3::new_with_configuration(metadata.name(), configuration);
    let configuration: PcodecCodecConfiguration = metadata.to_typed_configuration()?;
    Ok(Codec::ArrayToBytes(Arc::new(
        PcodecCodec::new_with_configuration(&configuration)?,
    )))
}
