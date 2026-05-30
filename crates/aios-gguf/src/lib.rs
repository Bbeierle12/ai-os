#![forbid(unsafe_code)]

use core::{ops::Range, str};

use aios_tensor::{TensorCatalog, TensorDType, TensorDescriptor, TensorError};

#[cfg(any(test, feature = "fixture"))]
pub mod fixture;

/// Minimum GGUF header size: magic, version, tensor count, metadata count.
pub const GGUF_HEADER_LEN: usize = 24;
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const SUPPORTED_GGUF_VERSION: u32 = 3;

const METADATA_RECORD_MIN_LEN: u64 = 12;
const TENSOR_INFO_MIN_LEN: u64 = 28;

const VALUE_TYPE_UINT8: u32 = 0;
const VALUE_TYPE_INT8: u32 = 1;
const VALUE_TYPE_UINT16: u32 = 2;
const VALUE_TYPE_INT16: u32 = 3;
const VALUE_TYPE_UINT32: u32 = 4;
const VALUE_TYPE_INT32: u32 = 5;
const VALUE_TYPE_FLOAT32: u32 = 6;
const VALUE_TYPE_BOOL: u32 = 7;
const VALUE_TYPE_STRING: u32 = 8;
const VALUE_TYPE_ARRAY: u32 = 9;
const VALUE_TYPE_UINT64: u32 = 10;
const VALUE_TYPE_INT64: u32 = 11;
const VALUE_TYPE_FLOAT64: u32 = 12;

const TENSOR_TYPE_F32: u32 = 0;
const TENSOR_TYPE_F16: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct GgufSummary {
    pub header: GgufHeader,
    pub metadata: GgufMetadata,
    pub metadata_end: usize,
    pub tensor_info_end: usize,
    pub tensor_data_start: usize,
    pub tensors: Vec<GgufTensorDescriptor>,
}

impl GgufSummary {
    pub fn tensor_catalog(&self) -> Result<TensorCatalog, TensorError> {
        let mut tensors = Vec::with_capacity(self.tensors.len());
        for tensor in &self.tensors {
            tensors.push(tensor.to_tensor_descriptor()?);
        }
        TensorCatalog::new(tensors)
    }
}

/// A single typed GGUF metadata value. Arrays are kept as a flat `Vec` of
/// values; nested arrays (array-of-array) are rejected at parse time, so a
/// `GgufValue::Array` never contains another `Array`.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
}

impl GgufValue {
    /// A short static label for the value's kind, used in type-mismatch
    /// diagnostics.
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::U8(_) => "u8",
            Self::I8(_) => "i8",
            Self::U16(_) => "u16",
            Self::I16(_) => "i16",
            Self::U32(_) => "u32",
            Self::I32(_) => "i32",
            Self::F32(_) => "f32",
            Self::U64(_) => "u64",
            Self::I64(_) => "i64",
            Self::F64(_) => "f64",
            Self::Bool(_) => "bool",
            Self::String(_) => "string",
            Self::Array(_) => "array",
        }
    }
}

/// Ordered GGUF metadata: key/value pairs in file order, with fail-closed
/// typed accessors. Lookups are linear; metadata maps are small (tens of keys).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GgufMetadata {
    entries: Vec<(String, GgufValue)>,
}

impl GgufMetadata {
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.entries
            .iter()
            .find(|(entry_key, _)| entry_key == key)
            .map(|(_, value)| value)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &GgufValue)> {
        self.entries
            .iter()
            .map(|(key, value)| (key.as_str(), value))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn require<'a>(&'a self, key: &str) -> Result<&'a GgufValue, GgufError> {
        self.get(key).ok_or_else(|| GgufError::MetadataMissing {
            key: key.to_owned(),
        })
    }

    /// Read a `u32` metadata value, failing closed if missing or the wrong type.
    pub fn get_u32(&self, key: &str) -> Result<u32, GgufError> {
        match self.require(key)? {
            GgufValue::U32(value) => Ok(*value),
            other => Err(GgufError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "u32",
                found: other.kind(),
            }),
        }
    }

    /// Read an `f32` metadata value, failing closed if missing or the wrong type.
    pub fn get_f32(&self, key: &str) -> Result<f32, GgufError> {
        match self.require(key)? {
            GgufValue::F32(value) => Ok(*value),
            other => Err(GgufError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "f32",
                found: other.kind(),
            }),
        }
    }

    /// Read a string metadata value, failing closed if missing or the wrong type.
    pub fn get_string(&self, key: &str) -> Result<&str, GgufError> {
        match self.require(key)? {
            GgufValue::String(value) => Ok(value.as_str()),
            other => Err(GgufError::MetadataTypeMismatch {
                key: key.to_owned(),
                expected: "string",
                found: other.kind(),
            }),
        }
    }

    /// Read an array of strings (e.g. tokenizer vocab/merges), failing closed if
    /// missing, not an array, or any element is not a string.
    pub fn get_string_array(&self, key: &str) -> Result<Vec<&str>, GgufError> {
        let items = match self.require(key)? {
            GgufValue::Array(items) => items,
            other => {
                return Err(GgufError::MetadataTypeMismatch {
                    key: key.to_owned(),
                    expected: "array",
                    found: other.kind(),
                });
            }
        };

        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match item {
                GgufValue::String(value) => out.push(value.as_str()),
                other => {
                    return Err(GgufError::MetadataTypeMismatch {
                        key: key.to_owned(),
                        expected: "array<string>",
                        found: other.kind(),
                    });
                }
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorDescriptor {
    pub index: u64,
    pub name: String,
    pub dimensions: Vec<u64>,
    pub tensor_type: GgufTensorType,
    pub element_count: u64,
    pub byte_range: Range<usize>,
}

impl GgufTensorDescriptor {
    pub fn to_tensor_descriptor(&self) -> Result<TensorDescriptor, TensorError> {
        TensorDescriptor::new(
            self.name.clone(),
            self.tensor_type.into(),
            self.dimensions.clone(),
            self.byte_range.clone(),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufTensorType {
    F32,
    F16,
}

impl GgufTensorType {
    pub const fn bytes_per_element(self) -> u64 {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
        }
    }
}

impl From<GgufTensorType> for TensorDType {
    fn from(value: GgufTensorType) -> Self {
        match value {
            GgufTensorType::F32 => Self::F32,
            GgufTensorType::F16 => Self::F16,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    TooShort {
        actual_len: usize,
    },
    BadMagic {
        found: [u8; 4],
    },
    UnsupportedVersion {
        version: u32,
    },
    Truncated {
        context: &'static str,
        offset: usize,
        needed: usize,
        len: usize,
    },
    CountByteSizeOverflow {
        field: &'static str,
        count: u64,
        record_min_size: u64,
    },
    CountExceedsRemaining {
        field: &'static str,
        count: u64,
        record_min_size: u64,
        remaining: usize,
    },
    UnsupportedMetadataValueType {
        value_type: u32,
    },
    InvalidUtf8 {
        context: &'static str,
    },
    InvalidTensorDimensions {
        dimensions: u32,
    },
    ZeroTensorDimension {
        dimension_index: u32,
    },
    UnsupportedTensorType {
        tensor_type: u32,
    },
    OffsetOverflow {
        context: &'static str,
    },
    TensorDataOutOfBounds {
        tensor_index: u64,
        end: usize,
        len: usize,
    },
    TensorDataOverlap {
        first_tensor_index: u64,
        second_tensor_index: u64,
        first_start: usize,
        first_end: usize,
        second_start: usize,
        second_end: usize,
    },
    /// A GGUF array whose element type is itself `ARRAY`. Nested arrays are not
    /// supported; this fails closed rather than recursing.
    UnsupportedNestedArray,
    /// A typed metadata accessor was called for a key that is absent.
    MetadataMissing {
        key: String,
    },
    /// A typed metadata accessor found the key but the stored value had a
    /// different type than requested.
    MetadataTypeMismatch {
        key: String,
        expected: &'static str,
        found: &'static str,
    },
}

pub fn parse_header(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    if bytes.len() < GGUF_HEADER_LEN {
        return Err(GgufError::TooShort {
            actual_len: bytes.len(),
        });
    }

    let found_magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if found_magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic { found: found_magic });
    }

    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != SUPPORTED_GGUF_VERSION {
        return Err(GgufError::UnsupportedVersion { version });
    }

    let tensor_count = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let metadata_count = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);

    Ok(GgufHeader {
        version,
        tensor_count,
        metadata_count,
    })
}

pub fn validate_container(bytes: &[u8]) -> Result<GgufSummary, GgufError> {
    let header = parse_header(bytes)?;
    let mut cursor = GgufCursor::new(bytes, GGUF_HEADER_LEN);
    let mut tensor_infos = Vec::new();

    ensure_min_records_fit(
        "metadata_count",
        header.metadata_count,
        METADATA_RECORD_MIN_LEN,
        cursor.remaining_len(),
    )?;
    let mut metadata_entries = Vec::new();
    for _ in 0..header.metadata_count {
        metadata_entries.push(read_metadata_kv(&mut cursor)?);
    }
    let metadata = GgufMetadata {
        entries: metadata_entries,
    };
    let metadata_end = cursor.offset();

    ensure_min_records_fit(
        "tensor_count",
        header.tensor_count,
        TENSOR_INFO_MIN_LEN,
        cursor.remaining_len(),
    )?;
    for tensor_index in 0..header.tensor_count {
        tensor_infos.push(read_tensor_info(&mut cursor, tensor_index)?);
    }
    let tensor_info_end = cursor.offset();
    let tensors = validate_tensor_descriptors(bytes.len(), tensor_info_end, tensor_infos)?;

    Ok(GgufSummary {
        header,
        metadata,
        metadata_end,
        tensor_info_end,
        tensor_data_start: tensor_info_end,
        tensors,
    })
}

fn ensure_min_records_fit(
    field: &'static str,
    count: u64,
    record_min_size: u64,
    remaining: usize,
) -> Result<(), GgufError> {
    let min_byte_count =
        count
            .checked_mul(record_min_size)
            .ok_or(GgufError::CountByteSizeOverflow {
                field,
                count,
                record_min_size,
            })?;

    if min_byte_count > remaining as u64 {
        return Err(GgufError::CountExceedsRemaining {
            field,
            count,
            record_min_size,
            remaining,
        });
    }

    Ok(())
}

fn read_metadata_kv(cursor: &mut GgufCursor<'_>) -> Result<(String, GgufValue), GgufError> {
    let key = cursor.read_string("metadata key")?.to_owned();
    let value_type = cursor.read_u32("metadata value type")?;
    let value = read_metadata_value(cursor, value_type)?;
    Ok((key, value))
}

fn read_metadata_value(
    cursor: &mut GgufCursor<'_>,
    value_type: u32,
) -> Result<GgufValue, GgufError> {
    let value = match value_type {
        VALUE_TYPE_UINT8 => GgufValue::U8(cursor.read_u8("metadata u8")?),
        VALUE_TYPE_INT8 => GgufValue::I8(cursor.read_u8("metadata i8")? as i8),
        VALUE_TYPE_UINT16 => GgufValue::U16(cursor.read_u16("metadata u16")?),
        VALUE_TYPE_INT16 => GgufValue::I16(cursor.read_u16("metadata i16")? as i16),
        VALUE_TYPE_UINT32 => GgufValue::U32(cursor.read_u32("metadata u32")?),
        VALUE_TYPE_INT32 => GgufValue::I32(cursor.read_u32("metadata i32")? as i32),
        VALUE_TYPE_FLOAT32 => GgufValue::F32(f32::from_bits(cursor.read_u32("metadata f32")?)),
        VALUE_TYPE_UINT64 => GgufValue::U64(cursor.read_u64("metadata u64")?),
        VALUE_TYPE_INT64 => GgufValue::I64(cursor.read_u64("metadata i64")? as i64),
        VALUE_TYPE_FLOAT64 => GgufValue::F64(f64::from_bits(cursor.read_u64("metadata f64")?)),
        VALUE_TYPE_BOOL => GgufValue::Bool(cursor.read_u8("metadata bool")? != 0),
        VALUE_TYPE_STRING => GgufValue::String(cursor.read_string("metadata string")?.to_owned()),
        VALUE_TYPE_ARRAY => read_metadata_array(cursor)?,
        _ => return Err(GgufError::UnsupportedMetadataValueType { value_type }),
    };
    Ok(value)
}

fn read_metadata_array(cursor: &mut GgufCursor<'_>) -> Result<GgufValue, GgufError> {
    let element_type = cursor.read_u32("array element type")?;
    if element_type == VALUE_TYPE_ARRAY {
        return Err(GgufError::UnsupportedNestedArray);
    }

    let length = cursor.read_u64("array length")?;
    // No preallocation from the untrusted length: a malformed huge length is
    // caught element-by-element when the cursor runs past the buffer.
    let mut items = Vec::new();
    for _ in 0..length {
        items.push(read_metadata_value(cursor, element_type)?);
    }
    Ok(GgufValue::Array(items))
}

fn read_tensor_info(
    cursor: &mut GgufCursor<'_>,
    tensor_index: u64,
) -> Result<TensorInfo, GgufError> {
    let name = cursor.read_string("tensor name")?.to_owned();
    let dimensions = cursor.read_u32("tensor dimension count")?;
    if dimensions > 4 {
        return Err(GgufError::InvalidTensorDimensions { dimensions });
    }

    let mut shape = Vec::new();
    let mut element_count = 1_u64;
    for dimension_index in 0..dimensions {
        let dimension = cursor.read_u64("tensor dimension")?;
        if dimension == 0 {
            return Err(GgufError::ZeroTensorDimension { dimension_index });
        }
        shape.push(dimension);
        element_count = element_count
            .checked_mul(dimension)
            .ok_or(GgufError::OffsetOverflow {
                context: "tensor element count",
            })?;
    }

    let tensor_type = tensor_type_from_raw(cursor.read_u32("tensor type")?)?;
    let offset = cursor.read_u64("tensor offset")?;

    Ok(TensorInfo {
        tensor_index,
        name,
        dimensions: shape,
        tensor_type,
        element_count,
        offset,
    })
}

fn validate_tensor_descriptors(
    file_len: usize,
    tensor_data_start: usize,
    tensor_infos: Vec<TensorInfo>,
) -> Result<Vec<GgufTensorDescriptor>, GgufError> {
    let mut descriptors = Vec::new();
    for tensor_info in tensor_infos {
        descriptors.push(validate_tensor_data_range(
            file_len,
            tensor_data_start,
            tensor_info,
        )?);
    }
    validate_no_tensor_overlaps(&descriptors)?;
    Ok(descriptors)
}

fn validate_tensor_data_range(
    file_len: usize,
    tensor_data_start: usize,
    tensor_info: TensorInfo,
) -> Result<GgufTensorDescriptor, GgufError> {
    let relative_offset =
        usize::try_from(tensor_info.offset).map_err(|_| GgufError::OffsetOverflow {
            context: "tensor offset",
        })?;
    let tensor_byte_len = tensor_info
        .element_count
        .checked_mul(tensor_info.tensor_type.bytes_per_element())
        .ok_or(GgufError::OffsetOverflow {
            context: "tensor byte length",
        })?;
    let tensor_byte_len =
        usize::try_from(tensor_byte_len).map_err(|_| GgufError::OffsetOverflow {
            context: "tensor byte length",
        })?;
    let tensor_start =
        tensor_data_start
            .checked_add(relative_offset)
            .ok_or(GgufError::OffsetOverflow {
                context: "tensor start",
            })?;
    let tensor_end =
        tensor_start
            .checked_add(tensor_byte_len)
            .ok_or(GgufError::OffsetOverflow {
                context: "tensor end",
            })?;

    if tensor_end > file_len {
        return Err(GgufError::TensorDataOutOfBounds {
            tensor_index: tensor_info.tensor_index,
            end: tensor_end,
            len: file_len,
        });
    }

    Ok(GgufTensorDescriptor {
        index: tensor_info.tensor_index,
        name: tensor_info.name,
        dimensions: tensor_info.dimensions,
        tensor_type: tensor_info.tensor_type,
        element_count: tensor_info.element_count,
        byte_range: tensor_start..tensor_end,
    })
}

fn validate_no_tensor_overlaps(descriptors: &[GgufTensorDescriptor]) -> Result<(), GgufError> {
    for (first_position, first) in descriptors.iter().enumerate() {
        for second in &descriptors[first_position + 1..] {
            if first.byte_range.start < second.byte_range.end
                && second.byte_range.start < first.byte_range.end
            {
                return Err(GgufError::TensorDataOverlap {
                    first_tensor_index: first.index,
                    second_tensor_index: second.index,
                    first_start: first.byte_range.start,
                    first_end: first.byte_range.end,
                    second_start: second.byte_range.start,
                    second_end: second.byte_range.end,
                });
            }
        }
    }

    Ok(())
}

fn tensor_type_from_raw(tensor_type: u32) -> Result<GgufTensorType, GgufError> {
    match tensor_type {
        TENSOR_TYPE_F32 => Ok(GgufTensorType::F32),
        TENSOR_TYPE_F16 => Ok(GgufTensorType::F16),
        _ => Err(GgufError::UnsupportedTensorType { tensor_type }),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorInfo {
    tensor_index: u64,
    name: String,
    dimensions: Vec<u64>,
    tensor_type: GgufTensorType,
    element_count: u64,
    offset: u64,
}

#[derive(Debug, Clone, Copy)]
struct GgufCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> GgufCursor<'a> {
    const fn new(bytes: &'a [u8], offset: usize) -> Self {
        Self { bytes, offset }
    }

    const fn offset(self) -> usize {
        self.offset
    }

    const fn remaining_len(self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, GgufError> {
        let bytes = self.read_exact(1, context)?;
        Ok(bytes[0])
    }

    fn read_u16(&mut self, context: &'static str) -> Result<u16, GgufError> {
        let bytes = self.read_exact(2, context)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    fn read_u32(&mut self, context: &'static str) -> Result<u32, GgufError> {
        let bytes = self.read_exact(4, context)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn read_u64(&mut self, context: &'static str) -> Result<u64, GgufError> {
        let bytes = self.read_exact(8, context)?;
        Ok(u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]))
    }

    fn read_string(&mut self, context: &'static str) -> Result<&'a str, GgufError> {
        let len = self.read_u64(context)?;
        let len = usize::try_from(len).map_err(|_| GgufError::OffsetOverflow { context })?;
        let bytes = self.read_exact(len, context)?;
        str::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { context })
    }

    fn read_exact(&mut self, len: usize, context: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self
            .offset
            .checked_add(len)
            .ok_or(GgufError::OffsetOverflow { context })?;
        if end > self.bytes.len() {
            return Err(GgufError::Truncated {
                context,
                offset: self.offset,
                needed: len,
                len: self.bytes.len(),
            });
        }

        let start = self.offset;
        self.offset = end;
        Ok(&self.bytes[start..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_bytes(version: u32, tensor_count: u64, metadata_count: u64) -> [u8; GGUF_HEADER_LEN] {
        let mut bytes = [0_u8; GGUF_HEADER_LEN];
        bytes[0..4].copy_from_slice(&GGUF_MAGIC);
        bytes[4..8].copy_from_slice(&version.to_le_bytes());
        bytes[8..16].copy_from_slice(&tensor_count.to_le_bytes());
        bytes[16..24].copy_from_slice(&metadata_count.to_le_bytes());
        bytes
    }

    #[test]
    fn parses_valid_v3_header() {
        let bytes = header_bytes(3, 7, 11);

        let header = parse_header(&bytes).expect("valid header should parse");

        assert_eq!(
            header,
            GgufHeader {
                version: 3,
                tensor_count: 7,
                metadata_count: 11
            }
        );
    }

    #[test]
    fn rejects_too_short_file() {
        let err = parse_header(&[0_u8; GGUF_HEADER_LEN - 1]).expect_err("short file must fail");

        assert_eq!(
            err,
            GgufError::TooShort {
                actual_len: GGUF_HEADER_LEN - 1
            }
        );
    }

    #[test]
    fn rejects_bad_magic() {
        let mut bytes = header_bytes(3, 0, 0);
        bytes[0..4].copy_from_slice(b"NOPE");

        let err = parse_header(&bytes).expect_err("bad magic must fail");

        assert_eq!(err, GgufError::BadMagic { found: *b"NOPE" });
    }

    #[test]
    fn rejects_unsupported_version() {
        let bytes = header_bytes(2, 0, 0);

        let err = parse_header(&bytes).expect_err("unsupported version must fail");

        assert_eq!(err, GgufError::UnsupportedVersion { version: 2 });
    }

    #[test]
    fn validates_empty_v3_container() {
        let bytes = header_bytes(3, 0, 0);

        let summary = validate_container(&bytes).expect("empty v3 container should validate");

        assert_eq!(
            summary,
            GgufSummary {
                header: GgufHeader {
                    version: 3,
                    tensor_count: 0,
                    metadata_count: 0
                },
                metadata: GgufMetadata::default(),
                metadata_end: GGUF_HEADER_LEN,
                tensor_info_end: GGUF_HEADER_LEN,
                tensor_data_start: GGUF_HEADER_LEN,
                tensors: Vec::new()
            }
        );
    }

    #[test]
    fn validates_generated_tiny_f32_fixture() {
        let bytes = GgufFixtureWriter::new(1, 1)
            .push_string_metadata("general.name", "tiny-f32")
            .push_f32_tensor("blk.0.weight", &[2, 2], &[1.0, 2.0, 3.0, 4.0])
            .finish();

        let summary = validate_container(&bytes).expect("generated F32 fixture should validate");

        assert_eq!(
            summary.header,
            GgufHeader {
                version: 3,
                tensor_count: 1,
                metadata_count: 1
            }
        );
        assert!(summary.metadata_end > GGUF_HEADER_LEN);
        assert!(summary.tensor_info_end > summary.metadata_end);
        assert_eq!(summary.tensor_data_start, summary.tensor_info_end);
        assert_eq!(bytes.len(), summary.tensor_data_start + 16);
        assert_eq!(summary.metadata.len(), 1);
        assert_eq!(summary.metadata.get_string("general.name"), Ok("tiny-f32"));
        assert_eq!(
            summary.tensors,
            vec![GgufTensorDescriptor {
                index: 0,
                name: "blk.0.weight".to_owned(),
                dimensions: vec![2, 2],
                tensor_type: GgufTensorType::F32,
                element_count: 4,
                byte_range: summary.tensor_data_start..summary.tensor_data_start + 16
            }]
        );

        let catalog = summary
            .tensor_catalog()
            .expect("validated GGUF summary should convert to tensor catalog");
        let descriptor = catalog
            .get("blk.0.weight")
            .expect("generated tensor should be indexed by name");
        assert_eq!(descriptor.dtype(), TensorDType::F32);
        assert_eq!(descriptor.shape().dimensions(), &[2, 2]);
        assert_eq!(descriptor.shape().element_count(), 4);
        assert_eq!(
            descriptor.byte_range(),
            summary.tensor_data_start..summary.tensor_data_start + 16
        );
    }

    #[test]
    fn rejects_metadata_count_that_cannot_fit_minimum_record_bytes() {
        let bytes = header_bytes(3, 0, u64::MAX);

        let err = validate_container(&bytes).expect_err("huge metadata count must fail");

        assert_eq!(
            err,
            GgufError::CountByteSizeOverflow {
                field: "metadata_count",
                count: u64::MAX,
                record_min_size: METADATA_RECORD_MIN_LEN
            }
        );
    }

    #[test]
    fn rejects_truncated_metadata_key_length() {
        let mut bytes = header_bytes(3, 0, 1).to_vec();
        bytes.extend_from_slice(&16_u64.to_le_bytes());
        bytes.extend_from_slice(b"abcd");

        let err = validate_container(&bytes).expect_err("truncated metadata key must fail");

        assert_eq!(
            err,
            GgufError::Truncated {
                context: "metadata key",
                offset: 32,
                needed: 16,
                len: 36
            }
        );
    }

    #[test]
    fn rejects_unknown_metadata_value_type() {
        let mut bytes = header_bytes(3, 0, 1).to_vec();
        push_string(&mut bytes, "general.name");
        bytes.extend_from_slice(&99_u32.to_le_bytes());

        let err = validate_container(&bytes).expect_err("unknown value type is unsupported");

        assert_eq!(
            err,
            GgufError::UnsupportedMetadataValueType { value_type: 99 }
        );
    }

    #[test]
    fn captures_typed_metadata_including_arrays() {
        let mut bytes = header_bytes(3, 0, 4).to_vec();
        push_string(&mut bytes, "qwen3.block_count");
        bytes.extend_from_slice(&VALUE_TYPE_UINT32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());

        push_string(&mut bytes, "qwen3.rope.freq_base");
        bytes.extend_from_slice(&VALUE_TYPE_FLOAT32.to_le_bytes());
        bytes.extend_from_slice(&10_000.0_f32.to_le_bytes());

        push_string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend_from_slice(&VALUE_TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&VALUE_TYPE_STRING.to_le_bytes());
        bytes.extend_from_slice(&3_u64.to_le_bytes());
        push_string(&mut bytes, "<unk>");
        push_string(&mut bytes, "a");
        push_string(&mut bytes, "b");

        push_string(&mut bytes, "tokenizer.ggml.token_type");
        bytes.extend_from_slice(&VALUE_TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&VALUE_TYPE_INT32.to_le_bytes());
        bytes.extend_from_slice(&2_u64.to_le_bytes());
        bytes.extend_from_slice(&2_i32.to_le_bytes());
        bytes.extend_from_slice(&1_i32.to_le_bytes());

        let summary = validate_container(&bytes).expect("typed metadata should parse");
        let meta = &summary.metadata;

        assert_eq!(meta.len(), 4);
        assert_eq!(meta.get_u32("qwen3.block_count"), Ok(2));
        assert_eq!(meta.get_f32("qwen3.rope.freq_base"), Ok(10_000.0));
        assert_eq!(
            meta.get_string_array("tokenizer.ggml.tokens"),
            Ok(vec!["<unk>", "a", "b"])
        );
        assert_eq!(
            meta.get("tokenizer.ggml.token_type"),
            Some(&GgufValue::Array(vec![
                GgufValue::I32(2),
                GgufValue::I32(1)
            ]))
        );
    }

    #[test]
    fn metadata_accessor_reports_missing_and_type_mismatch() {
        let mut bytes = header_bytes(3, 0, 1).to_vec();
        push_string(&mut bytes, "qwen3.block_count");
        bytes.extend_from_slice(&VALUE_TYPE_UINT32.to_le_bytes());
        bytes.extend_from_slice(&2_u32.to_le_bytes());

        let summary = validate_container(&bytes).expect("valid container");
        let meta = &summary.metadata;

        assert_eq!(
            meta.get_u32("missing.key"),
            Err(GgufError::MetadataMissing {
                key: "missing.key".to_owned()
            })
        );
        assert_eq!(
            meta.get_f32("qwen3.block_count"),
            Err(GgufError::MetadataTypeMismatch {
                key: "qwen3.block_count".to_owned(),
                expected: "f32",
                found: "u32",
            })
        );
    }

    #[test]
    fn rejects_nested_metadata_array() {
        let mut bytes = header_bytes(3, 0, 1).to_vec();
        push_string(&mut bytes, "bad.nested");
        bytes.extend_from_slice(&VALUE_TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&VALUE_TYPE_ARRAY.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());

        let err = validate_container(&bytes).expect_err("nested array must fail");
        assert_eq!(err, GgufError::UnsupportedNestedArray);
    }

    #[test]
    fn rejects_tensor_dimension_count_greater_than_four() {
        let mut bytes = header_bytes(3, 1, 0).to_vec();
        push_string(&mut bytes, "bad_tensor");
        bytes.extend_from_slice(&5_u32.to_le_bytes());
        bytes.extend_from_slice(&[0_u8; 6]);

        let err = validate_container(&bytes).expect_err("too many dimensions must fail");

        assert_eq!(err, GgufError::InvalidTensorDimensions { dimensions: 5 });
    }

    #[test]
    fn rejects_tensor_data_out_of_bounds() {
        let mut bytes = header_bytes(3, 1, 0).to_vec();
        push_string(&mut bytes, "weight");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        bytes.extend_from_slice(&4_u64.to_le_bytes());
        bytes.extend_from_slice(&TENSOR_TYPE_F32.to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());

        let err = validate_container(&bytes).expect_err("missing tensor data must fail");

        assert_eq!(
            err,
            GgufError::TensorDataOutOfBounds {
                tensor_index: 0,
                end: bytes.len() + 16,
                len: bytes.len()
            }
        );
    }

    #[test]
    fn rejects_overlapping_tensor_data_ranges() {
        let mut bytes = header_bytes(3, 2, 0).to_vec();
        push_f32_tensor_info(&mut bytes, "weight.0", &[4], 0);
        push_f32_tensor_info(&mut bytes, "weight.1", &[4], 0);
        push_f32_values(&mut bytes, &[1.0, 2.0, 3.0, 4.0]);

        let err = validate_container(&bytes).expect_err("overlapping tensors must fail");
        let tensor_data_start = bytes.len() - 16;

        assert_eq!(
            err,
            GgufError::TensorDataOverlap {
                first_tensor_index: 0,
                second_tensor_index: 1,
                first_start: tensor_data_start,
                first_end: tensor_data_start + 16,
                second_start: tensor_data_start,
                second_end: tensor_data_start + 16
            }
        );
    }

    #[test]
    fn two_layer_toy_fixture_parses_with_config_and_roles() {
        use crate::fixture::*;
        use aios_tensor::TensorRole;

        let bytes = two_layer_toy_gguf();
        let summary = validate_container(&bytes).expect("toy fixture should validate");

        // 3 globals + 2 layers * 9 per-layer tensors = 21; 9 metadata keys.
        assert_eq!(summary.header.tensor_count, 21);
        assert_eq!(summary.header.metadata_count, 9);

        let meta = &summary.metadata;
        assert_eq!(meta.get_string(KEY_ARCHITECTURE), Ok("qwen3"));
        assert_eq!(meta.get_u32(KEY_BLOCK_COUNT), Ok(TOY_LAYERS as u32));
        assert_eq!(meta.get_u32(KEY_EMBEDDING_LENGTH), Ok(TOY_D_MODEL as u32));
        assert_eq!(meta.get_u32(KEY_HEAD_COUNT), Ok(TOY_HEADS as u32));
        assert_eq!(meta.get_u32(KEY_HEAD_COUNT_KV), Ok(TOY_KV_HEADS as u32));
        assert_eq!(meta.get_u32(KEY_HEAD_DIM), Ok(TOY_HEAD_DIM as u32));
        assert_eq!(meta.get_u32(KEY_FEED_FORWARD_LENGTH), Ok(TOY_FFN as u32));
        assert_eq!(meta.get_f32(KEY_ROPE_FREQ_BASE), Ok(TOY_ROPE_THETA));

        let catalog = summary.tensor_catalog().expect("catalog builds");
        assert_eq!(catalog.len(), 21);
        assert_eq!(
            catalog.by_role(TensorRole::AttentionQuery).count(),
            TOY_LAYERS
        );
        assert_eq!(
            catalog.by_role(TensorRole::FeedForwardDown).count(),
            TOY_LAYERS
        );
        assert_eq!(catalog.by_role(TensorRole::TokenEmbedding).count(), 1);
        assert_eq!(catalog.by_role(TensorRole::OutputProjection).count(), 1);

        let q0 = catalog
            .get("blk.0.attn_q.weight")
            .expect("blk.0 query present");
        assert_eq!(q0.layer_index(), Some(0));
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
        bytes.extend_from_slice(value.as_bytes());
    }

    fn push_f32_tensor_info(bytes: &mut Vec<u8>, name: &str, dimensions: &[u64], offset: u64) {
        push_string(bytes, name);
        bytes.extend_from_slice(&(dimensions.len() as u32).to_le_bytes());
        for dimension in dimensions {
            bytes.extend_from_slice(&dimension.to_le_bytes());
        }
        bytes.extend_from_slice(&TENSOR_TYPE_F32.to_le_bytes());
        bytes.extend_from_slice(&offset.to_le_bytes());
    }

    fn push_f32_values(bytes: &mut Vec<u8>, values: &[f32]) {
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }

    struct GgufFixtureWriter {
        bytes: Vec<u8>,
        tensor_data: Vec<u8>,
    }

    impl GgufFixtureWriter {
        fn new(tensor_count: u64, metadata_count: u64) -> Self {
            Self {
                bytes: header_bytes(3, tensor_count, metadata_count).to_vec(),
                tensor_data: Vec::new(),
            }
        }

        fn push_string_metadata(mut self, key: &str, value: &str) -> Self {
            push_string(&mut self.bytes, key);
            self.bytes
                .extend_from_slice(&VALUE_TYPE_STRING.to_le_bytes());
            push_string(&mut self.bytes, value);
            self
        }

        fn push_f32_tensor(mut self, name: &str, dimensions: &[u64], values: &[f32]) -> Self {
            push_f32_tensor_info(
                &mut self.bytes,
                name,
                dimensions,
                self.tensor_data.len() as u64,
            );
            push_f32_values(&mut self.tensor_data, values);
            self
        }

        fn finish(mut self) -> Vec<u8> {
            self.bytes.extend_from_slice(&self.tensor_data);
            self.bytes
        }
    }
}
