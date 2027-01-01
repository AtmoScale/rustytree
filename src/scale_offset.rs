//! The `scale_offset` filter of Zarr v3, which zarrs 0.23.15 does not have.
//!
//! An element is stored as `(x - offset) * scale` and decoded as
//! `stored / scale + offset`, in the array's own dtype: the filter keeps it.
//! An integer that does not come out exactly, or that the dtype cannot hold,
//! is an error, as the specification asks and zarr-python does; `int64` wraps
//! around instead, as it does there.
//!
//! Read only: rustytree writes no store.
//!
//! Remove it once zarrs has the codec, after comparing the two.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::{Arc, Once};

use half::f16;
use serde_json::Value;
use zarrs::array::codec::api::{
    ArrayBytes, ArrayCodecTraits, ArrayToArrayCodecTraits, Codec, CodecError, CodecMetadataOptions,
    CodecOptions, CodecRuntimePluginV3, CodecTraits, PartialDecoderCapability,
    PartialEncoderCapability, RecommendedConcurrency, register_codec_v3,
};
use zarrs::array::data_type::{
    Float16DataType, Float32DataType, Float64DataType, Int8DataType, Int16DataType, Int32DataType,
    Int64DataType, UInt8DataType, UInt16DataType, UInt32DataType, UInt64DataType,
};
use zarrs::array::{DataType, FillValue};
use zarrs::metadata::Configuration;
use zarrs::metadata::v3::MetadataV3;
use zarrs::plugin::{ExtensionName, PluginCreateError, ZarrVersion};

pub(crate) const NAME: &str = "scale_offset";

/// Make zarrs create this module's codec for [`NAME`]. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_codec_v3(CodecRuntimePluginV3::new(|name: &str| name == NAME, create));
    });
}

fn create(metadata: &MetadataV3) -> Result<Codec, PluginCreateError> {
    let configuration = metadata.configuration().cloned().unwrap_or_default();
    if let Some(key) = configuration
        .keys()
        .find(|key| !["offset", "scale"].contains(&key.as_str()))
    {
        return Err(PluginCreateError::Other(format!(
            "{NAME}: unknown setting {key}"
        )));
    }
    let parameter = |key, default: i32| match configuration.get(key) {
        None => Ok(default.into()),
        Some(value @ (Value::Number(_) | Value::String(_))) => Ok(value.clone()),
        Some(value) => Err(PluginCreateError::Other(format!(
            "{NAME}: {key} is not a number or string: {value}"
        ))),
    };
    Ok(Codec::ArrayToArray(Arc::new(ScaleOffset {
        offset: parameter("offset", 0)?,
        scale: parameter("scale", 1)?,
        configuration,
    })))
}

/// The parameters are kept as JSON: their type is the array's, which a codec
/// gets with each call.
#[derive(Clone, Debug)]
struct ScaleOffset {
    offset: Value,
    scale: Value,
    configuration: Configuration,
}

impl ScaleOffset {
    fn parameters<T: Element>(&self, data_type: &DataType) -> Result<(T, T), CodecError> {
        let parameter = |name: &str, value: &Value| {
            T::from_json(value).ok_or_else(|| {
                CodecError::Other(format!("{NAME}: {name} {value} is not a {data_type}"))
            })
        };
        let scale = parameter("scale", &self.scale)?;
        if scale == T::default() {
            return Err(CodecError::Other(format!("{NAME}: scale is zero")));
        }
        Ok((parameter("offset", &self.offset)?, scale))
    }
}

trait Element: Copy + Default + PartialEq {
    /// A parameter, or `None` if it is not one of this type.
    fn from_json(value: &Value) -> Option<Self>;

    /// `fill_value` as this filter stores it, in place.
    fn encode_fill_value(fill_value: &mut [u8], offset: Self, scale: Self);

    /// Decode each element of `bytes` in place: false if this type cannot hold
    /// one of the results exactly.
    fn decode(bytes: &mut [u8], offset: Self, scale: Self) -> bool;
}

/// A number, or a string of one. Hexadecimal digits are the bits of a float
/// whose width is theirs, whatever the dtype of the array, as in zarr-python.
fn float_from_json(value: &Value) -> Option<f64> {
    let Some(string) = value.as_str() else {
        return value.as_f64();
    };
    let Some(digits) = string.strip_prefix("0x") else {
        return string.trim().parse().ok();
    };
    match digits.len() {
        4 => Some(f16::from_bits(u16::from_str_radix(digits, 16).ok()?).into()),
        8 => Some(f32::from_bits(u32::from_str_radix(digits, 16).ok()?).into()),
        16 => Some(f64::from_bits(u64::from_str_radix(digits, 16).ok()?)),
        _ => None,
    }
}

/// Each step is rounded to the type, as in `NumPy`.
macro_rules! float {
    ($type:ty, $from_f64:expr) => {
        impl Element for $type {
            fn from_json(value: &Value) -> Option<Self> {
                float_from_json(value).map($from_f64)
            }

            fn encode_fill_value(fill_value: &mut [u8], offset: Self, scale: Self) {
                for bytes in fill_value.as_chunks_mut().0 {
                    *bytes = ((Self::from_ne_bytes(*bytes) - offset) * scale).to_ne_bytes();
                }
            }

            fn decode(bytes: &mut [u8], offset: Self, scale: Self) -> bool {
                for bytes in bytes.as_chunks_mut().0 {
                    *bytes = (Self::from_ne_bytes(*bytes) / scale + offset).to_ne_bytes();
                }
                true
            }
        }
    };
}
#[expect(clippy::cast_possible_truncation, reason = "NumPy rounds it so")]
const fn to_f32(x: f64) -> f32 {
    x as f32
}
float!(f64, |x: f64| x);
float!(f32, to_f32);
float!(f16, crate::numpy_types::to_f16);

/// Computed in `$wide`, as zarr-python does. That holds every value of a
/// decode, but for `int64`: there the arithmetic wraps around, in the encode
/// and back in the decode, so that a value such as the lowest `int64`, for
/// missing data, reads as it was written.
macro_rules! integer {
    ($wide:ty, $mul:expr; $($type:ty),*) => {$(
        impl Element for $type {
            fn from_json(value: &Value) -> Option<Self> {
                let integer: i128 = match value {
                    Value::String(string) => string.trim().parse().ok()?,
                    value => match (value.as_i64(), value.as_u64()) {
                        (Some(x), _) => x.into(),
                        (_, Some(x)) => x.into(),
                        // 2.0 is an integer, for zarr-python too.
                        _ => value.as_f64().filter(|x| x.fract() == 0.0).map(to_i128)?,
                    },
                };
                integer.try_into().ok()
            }

            /// zarr-python does not read an array whose encoded fill value the
            /// type cannot hold. An error here would refuse too much: zarrs
            /// also asks for that of a dummy 0. So it becomes a value that
            /// fails to decode, for the inner chunks that were left out. There
            /// always is one of these three: 1 if `scale` is not 1 or -1, and
            /// else an end of the range, as `offset` moves it out.
            fn encode_fill_value(fill_value: &mut [u8], offset: Self, scale: Self) {
                let (wide_offset, wide_scale) = (<$wide>::from(offset), <$wide>::from(scale));
                for bytes in fill_value.as_chunks_mut().0 {
                    let encoded = $mul(<$wide>::from(Self::from_ne_bytes(*bytes)).wrapping_sub(wide_offset), wide_scale)
                        .and_then(|x| Self::try_from(x).ok())
                        .or_else(|| {
                            [1, Self::MIN, Self::MAX]
                                .into_iter()
                                .find(|x| !Self::decode(&mut x.to_ne_bytes(), offset, scale))
                        });
                    *bytes = encoded.unwrap_or_default().to_ne_bytes();
                }
            }

            fn decode(bytes: &mut [u8], offset: Self, scale: Self) -> bool {
                let (offset, scale) = (<$wide>::from(offset), <$wide>::from(scale));
                for bytes in bytes.as_chunks_mut().0 {
                    let x = <$wide>::from(Self::from_ne_bytes(*bytes));
                    let decoded = (x.wrapping_rem(scale) == 0)
                        .then(|| x.wrapping_div(scale).wrapping_add(offset));
                    let Some(decoded) = decoded.and_then(|x| Self::try_from(x).ok()) else {
                        return false;
                    };
                    *bytes = decoded.to_ne_bytes();
                }
                true
            }
        }
    )*};
}
integer!(i64, |x: i64, y| Some(x.wrapping_mul(y)); i8, i16, i32, i64, u8, u16, u32);
// The product can pass even an `i128`.
integer!(i128, i128::checked_mul; u64);

/// A whole `x`; past the range of an `i128` its nearest, which no element type
/// holds either.
#[expect(clippy::cast_possible_truncation, reason = "whole, and saturating")]
const fn to_i128(x: f64) -> i128 {
    x as i128
}

/// `$body` with `$element` the Rust type of `$data_type`, or an error for a
/// type that this filter is not for.
macro_rules! with_element {
    ($data_type:expr, $element:ident => $body:expr) => {
        with_element!(@ $data_type, $element, $body,
            Float64DataType f64, Float32DataType f32, Float16DataType f16,
            Int8DataType i8, Int16DataType i16, Int32DataType i32, Int64DataType i64,
            UInt8DataType u8, UInt16DataType u16, UInt32DataType u32, UInt64DataType u64)
    };
    (@ $data_type:expr, $element:ident, $body:expr, $($marker:ident $type:ty),*) => {
        $(if $data_type.is::<$marker>() {
            type $element = $type;
            $body
        } else)* {
            Err(CodecError::UnsupportedDataType($data_type.clone(), NAME.to_owned()))
        }
    };
}

impl ExtensionName for ScaleOffset {
    fn name(&self, _version: ZarrVersion) -> Option<Cow<'static, str>> {
        Some(NAME.into())
    }
}

impl CodecTraits for ScaleOffset {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn configuration(
        &self,
        _version: ZarrVersion,
        _options: &CodecMetadataOptions,
    ) -> Option<Configuration> {
        Some(self.configuration.clone())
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

impl ArrayCodecTraits for ScaleOffset {
    fn recommended_concurrency(
        &self,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
    ) -> Result<RecommendedConcurrency, CodecError> {
        Ok(RecommendedConcurrency::new_maximum(1))
    }
}

impl ArrayToArrayCodecTraits for ScaleOffset {
    fn into_dyn(self: Arc<Self>) -> Arc<dyn ArrayToArrayCodecTraits> {
        self
    }

    fn encoded_data_type(&self, decoded_data_type: &DataType) -> Result<DataType, CodecError> {
        Ok(decoded_data_type.clone())
    }

    /// Encoded like an element: an inner chunk left out of a shard behind this
    /// filter holds this value.
    fn encoded_fill_value(
        &self,
        data_type: &DataType,
        fill_value: &FillValue,
    ) -> Result<FillValue, CodecError> {
        let mut bytes = fill_value.as_ne_bytes().to_vec();
        with_element!(data_type, T => {
            let (offset, scale) = self.parameters::<T>(data_type)?;
            T::encode_fill_value(&mut bytes, offset, scale);
            Ok(FillValue::new(bytes))
        })
    }

    fn encode<'a>(
        &self,
        _bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        _data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        Err(CodecError::Other(format!("{NAME}: rustytree only reads")))
    }

    fn decode<'a>(
        &self,
        bytes: ArrayBytes<'a>,
        _shape: &[NonZeroU64],
        data_type: &DataType,
        _fill_value: &FillValue,
        _options: &CodecOptions,
    ) -> Result<ArrayBytes<'a>, CodecError> {
        let mut bytes = bytes.into_fixed()?.into_owned();
        with_element!(data_type, T => {
            let (offset, scale) = self.parameters::<T>(data_type)?;
            if T::decode(&mut bytes, offset, scale) {
                Ok(bytes.into())
            } else {
                Err(CodecError::Other(format!(
                    "{NAME}: a stored value with offset {} and scale {} is not exactly a \
                     {data_type}",
                    self.offset, self.scale
                )))
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fill value that the type cannot hold encoded never reads as another.
    #[test]
    fn an_impossible_fill_value_fails_to_decode() {
        fn check<T: Element, const N: usize>(fill: [u8; N], offset: T, scale: T) {
            let mut bytes = fill;
            T::encode_fill_value(&mut bytes, offset, scale);
            assert!(!T::decode(&mut bytes, offset, scale));
        }
        check::<u8, 1>([0], 10, 1);
        check::<u8, 1>([0], 10, 3);
        check::<u8, 1>([255], 0, 2);
        check::<i8, 1>((-128i8).to_ne_bytes(), 0, -1);
        check::<i8, 1>((-128i8).to_ne_bytes(), 1, 1);
        check::<i8, 1>((100i8).to_ne_bytes(), -100, -1);

        check::<u64, 8>(u64::MAX.to_ne_bytes(), 0, u64::MAX);
    }
}
