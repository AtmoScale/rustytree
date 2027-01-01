//! The data types that zarr-python reads and zarrs has no name or no element
//! type for.
//!
//! Two things are here. [`NumpyDataType`] gives zarrs the data types it does
//! not know, without which an array of one failed the open of the whole tree:
//! `null_terminated_bytes` (numpy `S`), `raw_bytes` (numpy `V`) and `struct`
//! (a structured dtype; zarr-python wrote it as `structured` before).
//! [`RawElement`] reads the elements of those, and of `float16`, `complex64`,
//! `complex128`, `numpy.datetime64` and `numpy.timedelta64`, as the bytes they
//! are: every bit pattern is a value, so `NumPy` takes a view of the bytes read
//! as the array's dtype ([`numpy_dtype`]).

use std::borrow::Cow;
use std::num::NonZeroU32;
use std::sync::{Arc, Once};

use base64::Engine;
use base64::prelude::BASE64_STANDARD;
use half::f16;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use serde_json::Value;
use zarrs::array::data_type::api::codec_traits::bytes::{
    BytesCodecEndiannessMissingError, BytesDataTypePlugin, BytesDataTypeTraits,
};
use zarrs::array::data_type::api::{
    DataTypeFillValueError, DataTypeFillValueMetadataError, DataTypeRuntimePluginV3,
    DataTypeTraits, register_data_type_extension_codec, register_data_type_v3,
};
use zarrs::array::data_type::{self, NumpyTimeUnit};
use zarrs::array::{
    ArrayBytes, ArrayMetadataV3, DataType, DataTypeSize, Element, ElementError, ElementOwned,
    FillValue, FillValueMetadata,
};
use zarrs::metadata::v3::MetadataV3;
use zarrs::metadata::{Configuration, Endianness};
use zarrs::plugin::{ExtensionName, PluginCreateError, ZarrVersion};

const NULL_TERMINATED_BYTES: &str = "null_terminated_bytes";
const RAW_BYTES: &str = "raw_bytes";
const STRUCT: &str = "struct";
/// What zarr-python called [`STRUCT`] before the data type had a
/// specification.
const STRUCTURED: &str = "structured";

/// The most bytes one element of a `NumPy` array can take.
const MAX_ITEM_SIZE: usize = i32::MAX as usize;

/// Make zarrs create [`NumpyDataType`] for the names above. Once per process.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        register_data_type_v3(DataTypeRuntimePluginV3::new(
            |name: &str| [NULL_TERMINATED_BYTES, RAW_BYTES, STRUCT, STRUCTURED].contains(&name),
            create,
        ));
    });
}

fn create(metadata: &MetadataV3) -> Result<DataType, PluginCreateError> {
    let invalid =
        |what: &str| PluginCreateError::Other(format!("data type {}: {what}", metadata.name()));
    let configuration = metadata.configuration().cloned().unwrap_or_default();
    let mut size = 0;
    let mut swapped = Vec::new();
    let mut fields = Vec::new();
    let name = metadata.name();
    let descr = if [NULL_TERMINATED_BYTES, RAW_BYTES].contains(&name) {
        size = configuration
            .get("length_bytes")
            .and_then(Value::as_u64)
            .and_then(|length| usize::try_from(length).ok())
            .ok_or_else(|| invalid("length_bytes is not a number of bytes"))?;
        let kind = if name == RAW_BYTES { 'V' } else { 'S' };
        format!("{kind}{size}").into()
    } else {
        let listed = configuration
            .get("fields")
            .and_then(Value::as_array)
            .ok_or_else(|| invalid("fields is not a list"))?;
        let mut descrs = Vec::with_capacity(listed.len());
        for field in listed {
            let (name, data_type) =
                parse_field(field).ok_or_else(|| invalid(&format!("{field} is not a field")))?;
            let data_type = DataType::from_metadata(&data_type)?;
            let (Some(descr), Some(field_size)) = (descr(&data_type), data_type.fixed_size())
            else {
                return Err(invalid(&format!("a field cannot be a {data_type}")));
            };
            swapped.extend(
                multi_byte_parts(&data_type)
                    .into_iter()
                    .map(|(offset, width)| (size + offset, width)),
            );
            size = size
                .checked_add(field_size)
                .filter(|size| *size <= MAX_ITEM_SIZE)
                .ok_or_else(|| invalid("its elements are too long"))?;
            descrs.push(serde_json::json!([name, descr]));
            fields.push((name, data_type));
        }
        descrs.into()
    };
    if size == 0 || size > MAX_ITEM_SIZE {
        return Err(invalid(&format!("its elements cannot be {size} bytes")));
    }
    Ok(DataType::new(NumpyDataType {
        name: metadata.name().to_owned(),
        configuration,
        size,
        descr,
        multi_byte_parts: swapped,
        fields,
    }))
}

/// The name and the data type of a field: `{"name": .., "data_type": ..}`, or
/// `[name, data_type]` as zarr-python wrote it before.
fn parse_field(field: &Value) -> Option<(String, MetadataV3)> {
    let (name, data_type) = match field {
        Value::Array(pair) => match pair.as_slice() {
            [name, data_type] => (name, data_type),
            _ => return None,
        },
        field => (field.get("name")?, field.get("data_type")?),
    };
    Some((
        name.as_str()?.to_owned(),
        serde_json::from_value(data_type.clone()).ok()?,
    ))
}

/// `x` rounded to the nearest `float16`, as `NumPy` rounds it: once. The crate
/// `half` goes through an `f32`, and rounds a second time.
#[expect(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "asks whether the cast was exact, and corrects it if not"
)]
pub(crate) fn to_f16(x: f64) -> f16 {
    let near = x as f32;
    let mut bits = near.to_bits();
    // An inexact `f32` gets an odd last bit: it is then never half way between
    // two `f16`, and the rounding to one goes to the side `x` is on.
    if !x.is_nan() && f64::from(near) != x && bits.is_multiple_of(2) {
        bits = if f64::from(near).abs() < x.abs() {
            bits + 1
        } else {
            bits - 1
        };
    }
    f16::from_f32(f32::from_bits(bits))
}

/// `value` as the fill value of a field of `data_type`.
fn field_fill_value(
    data_type: &DataType,
    value: &FillValueMetadata,
    version: ZarrVersion,
) -> Result<FillValue, DataTypeFillValueMetadataError> {
    if data_type.is::<data_type::Float16DataType>()
        && let Some(x) = value.as_f64()
    {
        return Ok(FillValue::from(to_f16(x)));
    }
    data_type.fill_value(value, version)
}

/// Write a `float16` fill value that zarrs would round otherwise than `NumPy`
/// as the hexadecimal digits of its bits, which both take.
pub(crate) fn with_exact_fill_value(metadata: &mut ArrayMetadataV3) {
    if metadata.data_type.name() == "float16"
        && let Some(x) = metadata.fill_value.as_f64()
        && f16::from_f64(x) != to_f16(x)
    {
        metadata.fill_value = format!("0x{:04x}", to_f16(x).to_bits()).into();
    }
}

/// A data type of fixed size that zarrs does not have, as `NumPy` lays it out.
#[derive(Debug)]
pub(crate) struct NumpyDataType {
    /// Its name and configuration in the store.
    name: String,
    configuration: Configuration,
    /// The bytes of an element.
    size: usize,
    /// See [`descr`].
    descr: Value,
    /// See [`multi_byte_parts`].
    multi_byte_parts: Vec<(usize, usize)>,
    /// The fields of a structured data type, one after another with no gap.
    fields: Vec<(String, DataType)>,
}

impl NumpyDataType {
    /// Turn each element between native and big or little endian, in place.
    fn swap_bytes(&self, bytes: &mut [u8]) {
        for element in bytes.chunks_exact_mut(self.size) {
            for &(offset, width) in &self.multi_byte_parts {
                element[offset..offset + width].reverse();
            }
        }
    }

    /// Whether elements stored as `endianness` are swapped. Without one,
    /// zarr-python takes a structured data type as little endian.
    fn is_swapped(&self, endianness: Option<Endianness>) -> bool {
        !self.multi_byte_parts.is_empty() && !endianness.unwrap_or(Endianness::Little).is_native()
    }

    fn with_endianness<'a>(
        &self,
        bytes: Cow<'a, [u8]>,
        endianness: Option<Endianness>,
    ) -> Cow<'a, [u8]> {
        if !self.is_swapped(endianness) {
            return bytes;
        }
        let mut bytes = bytes.into_owned();
        self.swap_bytes(&mut bytes);
        bytes.into()
    }
}

impl ExtensionName for NumpyDataType {
    fn name(&self, version: ZarrVersion) -> Option<Cow<'static, str>> {
        matches!(version, ZarrVersion::V3).then(|| self.name.clone().into())
    }
}

impl DataTypeTraits for NumpyDataType {
    fn configuration(&self, _version: ZarrVersion) -> Configuration {
        self.configuration.clone()
    }

    fn size(&self) -> DataTypeSize {
        DataTypeSize::Fixed(self.size)
    }

    /// As zarr-python reads it: base64 of the bytes, which one of fixed-length
    /// bytes need not fill; for raw bytes also a list of them; for a
    /// structured data type also an object with the fill value of each field.
    fn fill_value(
        &self,
        metadata: &FillValueMetadata,
        version: ZarrVersion,
    ) -> Result<FillValue, DataTypeFillValueMetadataError> {
        let invalid = || DataTypeFillValueMetadataError;
        let is_struct = !self.fields.is_empty();
        if let Some(text) = metadata.as_str() {
            let mut bytes = BASE64_STANDARD.decode(text).map_err(|_| invalid())?;
            if is_struct {
                if bytes.len() != self.size {
                    return Err(invalid());
                }
                // The bytes have no byte order of their own: little endian.
                bytes = self
                    .with_endianness(bytes.into(), Some(Endianness::Little))
                    .into_owned();
            }
            bytes.resize(self.size, 0);
            return Ok(FillValue::new(bytes));
        }
        if let Some(values) = metadata.as_object()
            && is_struct
        {
            let mut bytes = Vec::with_capacity(self.size);
            for (name, data_type) in &self.fields {
                match values.get(name) {
                    Some(value) => {
                        bytes.extend_from_slice(
                            field_fill_value(data_type, value, version)?.as_ne_bytes(),
                        );
                    }
                    None => bytes.extend(default_bytes(data_type)),
                }
            }
            return Ok(FillValue::new(bytes));
        }
        if let Some(values) = metadata.as_array()
            && self.name == RAW_BYTES
            && values.len() == self.size
        {
            return values
                .iter()
                .map(|value| value.as_u64().and_then(|byte| u8::try_from(byte).ok()))
                .collect::<Option<Vec<u8>>>()
                .map(FillValue::new)
                .ok_or_else(invalid);
        }
        Err(invalid())
    }

    fn metadata_fill_value(
        &self,
        fill_value: &FillValue,
    ) -> Result<FillValueMetadata, DataTypeFillValueError> {
        if fill_value.size() != self.size {
            return Err(DataTypeFillValueError);
        }
        let bytes = self.with_endianness(fill_value.as_ne_bytes().into(), Some(Endianness::Little));
        Ok(BASE64_STANDARD.encode(bytes).into())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl BytesDataTypeTraits for NumpyDataType {
    fn is_decode_passthrough(&self, endianness: Option<Endianness>) -> bool {
        !self.is_swapped(endianness)
    }

    fn encode<'a>(
        &self,
        bytes: Cow<'a, [u8]>,
        endianness: Option<Endianness>,
    ) -> Result<Cow<'a, [u8]>, BytesCodecEndiannessMissingError> {
        Ok(self.with_endianness(bytes, endianness))
    }

    fn decode<'a>(
        &self,
        bytes: Cow<'a, [u8]>,
        endianness: Option<Endianness>,
    ) -> Result<Cow<'a, [u8]>, BytesCodecEndiannessMissingError> {
        Ok(self.with_endianness(bytes, endianness))
    }
}

register_data_type_extension_codec!(NumpyDataType, BytesDataTypePlugin, BytesDataTypeTraits);

/// The fill value zarr-python gives a field that the fill value of its
/// structured data type leaves out: zero, or `NaT`.
fn default_bytes(data_type: &DataType) -> Vec<u8> {
    if let Some(numpy) = data_type.downcast_ref::<NumpyDataType>()
        && !numpy.fields.is_empty()
    {
        // Zero in every field, also for a time.
        return vec![0; numpy.size];
    }
    if time_dtype(data_type).is_some() {
        return i64::MIN.to_ne_bytes().to_vec();
    }
    vec![0; data_type.fixed_size().unwrap_or(0)]
}

/// The offset and width of each part of an element of `data_type` whose bytes
/// have an order.
fn multi_byte_parts(data_type: &DataType) -> Vec<(usize, usize)> {
    if let Some(numpy) = data_type.downcast_ref::<NumpyDataType>() {
        return numpy.multi_byte_parts.clone();
    }
    let size = data_type.fixed_size().unwrap_or(0);
    let width = if data_type.is::<data_type::FixedLengthUTF32DataType>() {
        4
    } else if is_complex(data_type) {
        size / 2
    } else {
        size
    };
    if width < 2 {
        return Vec::new();
    }
    (0..size).step_by(width).map(|at| (at, width)).collect()
}

fn is_complex(data_type: &DataType) -> bool {
    data_type.is::<data_type::Complex64DataType>()
        || data_type.is::<data_type::Complex128DataType>()
}

/// The `NumPy` dtype string of a stored `datetime64` or `timedelta64`.
fn time_dtype(data_type: &DataType) -> Option<String> {
    let (kind, unit, scale) =
        if let Some(time) = data_type.downcast_ref::<data_type::NumpyDateTime64DataType>() {
            ("datetime64", time.unit, time.scale_factor)
        } else {
            let delta = data_type.downcast_ref::<data_type::NumpyTimeDelta64DataType>()?;
            ("timedelta64", delta.unit, delta.scale_factor)
        };
    Some(format!(
        "{kind}[{}{}]",
        scale_prefix(scale),
        unit_name(unit)
    ))
}

/// `NumPy` refuses a number before the unit `generic`, and needs no 1.
fn scale_prefix(scale: NonZeroU32) -> String {
    match scale.get() {
        1 => String::new(),
        scale => scale.to_string(),
    }
}

fn unit_name(unit: NumpyTimeUnit) -> &'static str {
    match unit {
        NumpyTimeUnit::Generic => "generic",
        NumpyTimeUnit::Year => "Y",
        NumpyTimeUnit::Month => "M",
        NumpyTimeUnit::Week => "W",
        NumpyTimeUnit::Day => "D",
        NumpyTimeUnit::Hour => "h",
        NumpyTimeUnit::Minute => "m",
        NumpyTimeUnit::Second => "s",
        NumpyTimeUnit::Millisecond => "ms",
        NumpyTimeUnit::Microsecond => "us",
        NumpyTimeUnit::Nanosecond => "ns",
        NumpyTimeUnit::Picosecond => "ps",
        NumpyTimeUnit::Femtosecond => "fs",
        NumpyTimeUnit::Attosecond => "as",
    }
}

/// The `NumPy` dtype of a data type of fixed size, as JSON: its string, or for
/// a structured one a list of `[name, dtype]`. `None` for one that `NumPy`
/// has no dtype for.
pub(crate) fn descr(data_type: &DataType) -> Option<Value> {
    if let Some(numpy) = data_type.downcast_ref::<NumpyDataType>() {
        return Some(numpy.descr.clone());
    }
    if let Some(utf32) = data_type.downcast_ref::<data_type::FixedLengthUTF32DataType>() {
        return Some(format!("<U{}", utf32.capacity_code_points()).into());
    }
    if let Some(time) = time_dtype(data_type) {
        return Some(time.into());
    }
    let is_number = is_complex(data_type)
        || data_type.is::<data_type::Float16DataType>()
        || crate::dtype_dispatch::for_each_supported_dtype!(
            data_type, _T => { true }, _other => { false }
        );
    is_number.then(|| crate::array::zarrs_dtype_zarr_name(data_type).into())
}

/// `descr` as an argument of `numpy.dtype`: a string, or a list of tuples.
pub(crate) fn numpy_dtype<'py>(py: Python<'py>, descr: &Value) -> PyResult<Bound<'py, PyAny>> {
    let Value::Array(fields) = descr else {
        return descr.as_str().unwrap_or_default().into_bound_py_any(py);
    };
    let fields = fields
        .iter()
        .map(|field| {
            let name = field[0].as_str().unwrap_or_default();
            PyTuple::new(
                py,
                [name.into_bound_py_any(py)?, numpy_dtype(py, &field[1])?],
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, fields)?.into_bound_py_any(py)
}

/// The bytes of an element of a data type that is read as [`RawElement`]s;
/// `None` for any other.
pub(crate) fn raw_element_size(data_type: &DataType) -> Option<usize> {
    let is_raw = data_type.is::<NumpyDataType>()
        || data_type.is::<data_type::Float16DataType>()
        || is_complex(data_type)
        || data_type.is::<data_type::NumpyDateTime64DataType>()
        || data_type.is::<data_type::NumpyTimeDelta64DataType>();
    data_type.fixed_size().filter(|_| is_raw)
}

/// An element read as its bytes.
pub(crate) trait RawElement: ElementOwned + Send + Sync + 'static {
    /// The bytes of `elements`, one after another.
    fn concat(elements: Vec<Self>) -> Vec<u8>;
}

/// An element of `N` bytes.
#[derive(Clone, Copy)]
pub(crate) struct Raw<const N: usize>([u8; N]);

/// An element of a size that has no [`Raw`] in [`for_raw_element`]. Shared, so
/// that a selection copies a pointer: most are of chunks or fill values.
#[derive(Clone)]
pub(crate) struct RawSlice(Arc<[u8]>);

impl<const N: usize> RawElement for Raw<N> {
    fn concat(elements: Vec<Self>) -> Vec<u8> {
        // The standard library collects in place, with no second buffer.
        let arrays: Vec<[u8; N]> = elements.into_iter().map(|element| element.0).collect();
        arrays.into_flattened()
    }
}

impl RawElement for RawSlice {
    fn concat(elements: Vec<Self>) -> Vec<u8> {
        let size = elements.first().map_or(0, |element| element.0.len());
        let mut bytes = Vec::with_capacity(size * elements.len());
        for element in elements {
            bytes.extend_from_slice(&element.0);
        }
        bytes
    }
}

impl<const N: usize> ElementOwned for Raw<N> {
    fn from_array_bytes(
        data_type: &DataType,
        bytes: ArrayBytes<'_>,
    ) -> Result<Vec<Self>, ElementError> {
        Self::validate_data_type(data_type)?;
        let bytes = bytes.into_fixed()?;
        Ok(bytes.as_chunks().0.iter().copied().map(Self).collect())
    }
}

impl ElementOwned for RawSlice {
    fn from_array_bytes(
        data_type: &DataType,
        bytes: ArrayBytes<'_>,
    ) -> Result<Vec<Self>, ElementError> {
        let size = raw_element_size(data_type).ok_or(ElementError::IncompatibleElementType)?;
        let bytes = bytes.into_fixed()?;
        Ok(bytes.chunks_exact(size).map(|x| Self(x.into())).collect())
    }
}

/// zarrs asks an element type it reads for the way to write it too.
macro_rules! impl_element {
    ([$($generics:tt)*] $element:ty, $size:expr) => {
        impl $($generics)* Element for $element {
            fn validate_data_type(data_type: &DataType) -> Result<(), ElementError> {
                let expected: Option<usize> = $size;
                match raw_element_size(data_type) {
                    Some(size) if expected.is_none_or(|expected| expected == size) => Ok(()),
                    _ => Err(ElementError::IncompatibleElementType),
                }
            }

            fn to_array_bytes<'a>(
                data_type: &DataType,
                elements: &'a [Self],
            ) -> Result<ArrayBytes<'a>, ElementError> {
                Self::into_array_bytes(data_type, elements.to_vec())
            }

            fn into_array_bytes(
                data_type: &DataType,
                elements: Vec<Self>,
            ) -> Result<ArrayBytes<'static>, ElementError> {
                Self::validate_data_type(data_type)?;
                Ok(ArrayBytes::new_flen(Self::concat(elements)))
            }
        }
    };
}

impl_element!([<const N: usize>] Raw<N>, Some(N));
impl_element!([] RawSlice, None);

/// Run `body` with `E` bound to the [`RawElement`] for elements of `size`
/// bytes: the sizes of the numbers and times have one of their own, which
/// takes no more memory than the element.
macro_rules! for_raw_element {
    ($size:expr, $E:ident => $body:expr) => {
        match $size {
            1 => {
                type $E = $crate::numpy_types::Raw<1>;
                $body
            }
            2 => {
                type $E = $crate::numpy_types::Raw<2>;
                $body
            }
            4 => {
                type $E = $crate::numpy_types::Raw<4>;
                $body
            }
            8 => {
                type $E = $crate::numpy_types::Raw<8>;
                $body
            }
            16 => {
                type $E = $crate::numpy_types::Raw<16>;
                $body
            }
            _ => {
                type $E = $crate::numpy_types::RawSlice;
                $body
            }
        }
    };
}

pub(crate) use for_raw_element;
