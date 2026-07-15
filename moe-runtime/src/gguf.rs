//! Safe GGUF header parsing and typed expert catalog.
//!
//! Tensor payloads are never mapped here.  The parser records exact file
//! spans so dense tensors can be copied into owned memory and expert tensors
//! can be fetched through `pread` under the cache budget.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

pub const GGUF_ALIGNMENT: u64 = 32;
const MAX_ITEMS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 1 << 26;
const MAX_ARRAY_ITEMS: u64 = 100_000_000;

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Copy)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug)]
pub struct ExpertMap {
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub n_layers: u32,
    pub n_expert: u32,
    /// Bytes of one expert across the layer's three `_exps` tensors.
    pub slice_bytes: u64,
    pub slices: BTreeMap<ExpertKey, Vec<Span>>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ScalarValue {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
}

impl ScalarValue {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(value) => Some(*value),
            Self::Signed(value) => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Unsigned(value) => Some(*value as f64),
            Self::Signed(value) => Some(*value as f64),
            Self::Float(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// GGML order: dimension 0 is the contiguous matrix input dimension.
    pub dims: Vec<u64>,
    pub type_code: u32,
    /// Absolute byte offset in the GGUF file.
    pub offset: u64,
    /// Exact encoded payload length, excluding alignment padding.
    pub len: u64,
    /// Space until the following tensor, including alignment padding.
    pub stored_len: u64,
}

impl TensorInfo {
    pub fn span(&self) -> Span {
        Span {
            offset: self.offset,
            len: self.len,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ExpertRole {
    Up,
    Gate,
    Down,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertWeights {
    pub up: Span,
    pub gate: Span,
    pub down: Span,
}

#[derive(Debug, Clone)]
pub struct Qwen3MoeConfig {
    pub layers: u32,
    pub context_length: u32,
    pub hidden_size: u32,
    pub feed_forward_size: u32,
    pub attention_heads: u32,
    pub kv_heads: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub expert_count: u32,
    pub experts_used: u32,
    pub expert_feed_forward_size: u32,
    pub vocab_size: u32,
    pub norm_epsilon: f32,
    pub rope_theta: f32,
}

#[derive(Debug)]
pub struct GgufCatalog {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, ScalarValue>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub expert_weights: BTreeMap<ExpertKey, ExpertWeights>,
    expert_slices: BTreeMap<ExpertKey, Vec<Span>>,
    dense_bytes: u64,
    expert_bytes: u64,
    n_layers: u32,
    n_expert: u32,
}

impl GgufCatalog {
    pub fn tensor(&self, name: &str) -> io::Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("GGUF is missing tensor {name}"),
            )
        })
    }

    pub fn expert_map(&self) -> ExpertMap {
        let slice_bytes = if self.expert_slices.is_empty() {
            0
        } else {
            self.expert_bytes / self.expert_slices.len() as u64
        };
        ExpertMap {
            dense_bytes: self.dense_bytes,
            expert_bytes: self.expert_bytes,
            n_layers: self.n_layers,
            n_expert: self.n_expert,
            slice_bytes,
            slices: self.expert_slices.clone(),
        }
    }

    pub fn qwen3_moe_config(&self) -> io::Result<Qwen3MoeConfig> {
        let architecture = self
            .metadata
            .get("general.architecture")
            .and_then(ScalarValue::as_str)
            .ok_or_else(|| invalid_data("GGUF has no general.architecture"))?;
        if architecture != "qwen3moe" {
            return Err(invalid_data(format!(
                "expected qwen3moe architecture, found {architecture}"
            )));
        }
        let prefix = "qwen3moe";
        let get_u32 = |suffix: &str| -> io::Result<u32> {
            let key = format!("{prefix}.{suffix}");
            let value = self
                .metadata
                .get(&key)
                .and_then(ScalarValue::as_u64)
                .ok_or_else(|| invalid_data(format!("GGUF is missing metadata {key}")))?;
            u32::try_from(value).map_err(|_| invalid_data(format!("metadata {key} exceeds u32")))
        };
        let get_f32 = |suffix: &str| -> io::Result<f32> {
            let key = format!("{prefix}.{suffix}");
            let value = self
                .metadata
                .get(&key)
                .and_then(ScalarValue::as_f64)
                .ok_or_else(|| invalid_data(format!("GGUF is missing metadata {key}")))?;
            let value = value as f32;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(invalid_data(format!("metadata {key} is not finite")))
            }
        };

        let token_embedding = self.tensor("token_embd.weight")?;
        let vocab_size = *token_embedding
            .dims
            .get(1)
            .ok_or_else(|| invalid_data("token_embd.weight is not a matrix"))?;
        let vocab_size = u32::try_from(vocab_size)
            .map_err(|_| invalid_data("token_embd.weight vocabulary exceeds u32"))?;
        let config = Qwen3MoeConfig {
            layers: get_u32("block_count")?,
            context_length: get_u32("context_length")?,
            hidden_size: get_u32("embedding_length")?,
            feed_forward_size: get_u32("feed_forward_length")?,
            attention_heads: get_u32("attention.head_count")?,
            kv_heads: get_u32("attention.head_count_kv")?,
            key_length: get_u32("attention.key_length")?,
            value_length: get_u32("attention.value_length")?,
            expert_count: get_u32("expert_count")?,
            experts_used: get_u32("expert_used_count")?,
            expert_feed_forward_size: get_u32("expert_feed_forward_length")?,
            vocab_size,
            norm_epsilon: get_f32("attention.layer_norm_rms_epsilon")?,
            rope_theta: get_f32("rope.freq_base")?,
        };
        config.validate()?;
        let expected_experts = u64::from(config.layers) * u64::from(config.expert_count);
        if self.expert_weights.len() as u64 != expected_experts {
            return Err(invalid_data(format!(
                "expected {expected_experts} complete expert slices, found {}",
                self.expert_weights.len()
            )));
        }
        Ok(config)
    }
}

impl Qwen3MoeConfig {
    fn validate(&self) -> io::Result<()> {
        if self.layers == 0
            || self.hidden_size == 0
            || self.attention_heads == 0
            || self.kv_heads == 0
            || self.key_length == 0
            || self.value_length == 0
            || self.expert_count == 0
            || self.experts_used == 0
            || self.experts_used > self.expert_count
            || !self.attention_heads.is_multiple_of(self.kv_heads)
            || self.key_length != self.value_length
            || !self.key_length.is_multiple_of(2)
        {
            return Err(invalid_data("inconsistent qwen3moe dimensions"));
        }
        Ok(())
    }
}

struct Reader<'a> {
    file: &'a mut File,
}

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut bytes = [0u8; N];
        self.file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.bytes::<1>()?[0])
    }

    fn i8(&mut self) -> io::Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }

    fn i16(&mut self) -> io::Result<i16> {
        Ok(i16::from_le_bytes(self.bytes()?))
    }

    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn i64(&mut self) -> io::Result<i64> {
        Ok(i64::from_le_bytes(self.bytes()?))
    }

    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_le_bytes(self.bytes()?))
    }

    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_le_bytes(self.bytes()?))
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.u64()?;
        if len > MAX_STRING_BYTES {
            return Err(invalid_data("GGUF string exceeds the safety limit"));
        }
        let len = usize::try_from(len).map_err(|_| invalid_data("string does not fit usize"))?;
        let mut bytes = vec![0u8; len];
        self.file.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|error| invalid_data(error.to_string()))
    }

    fn skip(&mut self, len: u64) -> io::Result<()> {
        let len = i64::try_from(len).map_err(|_| invalid_data("skip exceeds i64"))?;
        self.file.seek(SeekFrom::Current(len))?;
        Ok(())
    }

    fn scalar(&mut self, value_type: u32) -> io::Result<Option<ScalarValue>> {
        Ok(match value_type {
            0 => Some(ScalarValue::Unsigned(u64::from(self.u8()?))),
            1 => Some(ScalarValue::Signed(i64::from(self.i8()?))),
            2 => Some(ScalarValue::Unsigned(u64::from(self.u16()?))),
            3 => Some(ScalarValue::Signed(i64::from(self.i16()?))),
            4 => Some(ScalarValue::Unsigned(u64::from(self.u32()?))),
            5 => Some(ScalarValue::Signed(i64::from(self.i32()?))),
            6 => Some(ScalarValue::Float(f64::from(self.f32()?))),
            7 => Some(ScalarValue::Bool(self.u8()? != 0)),
            8 => Some(ScalarValue::String(self.string()?)),
            10 => Some(ScalarValue::Unsigned(self.u64()?)),
            11 => Some(ScalarValue::Signed(self.i64()?)),
            12 => Some(ScalarValue::Float(self.f64()?)),
            9 => None,
            other => return Err(invalid_data(format!("unknown GGUF metadata type {other}"))),
        })
    }

    fn skip_value(&mut self, value_type: u32, depth: u32) -> io::Result<()> {
        if depth > 16 {
            return Err(invalid_data("GGUF metadata nesting exceeds 16"));
        }
        match value_type {
            0 | 1 | 7 => self.skip(1),
            2 | 3 => self.skip(2),
            4..=6 => self.skip(4),
            10..=12 => self.skip(8),
            8 => self.string().map(|_| ()),
            9 => {
                let item_type = self.u32()?;
                let count = self.u64()?;
                if count > MAX_ARRAY_ITEMS {
                    return Err(invalid_data("GGUF array exceeds the safety limit"));
                }
                if let Some(width) = fixed_width(item_type) {
                    return self.skip(
                        count
                            .checked_mul(width)
                            .ok_or_else(|| invalid_data("GGUF array byte size overflows"))?,
                    );
                }
                for _ in 0..count {
                    self.skip_value(item_type, depth + 1)?;
                }
                Ok(())
            }
            other => Err(invalid_data(format!("unknown GGUF metadata type {other}"))),
        }
    }
}

fn fixed_width(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn align_up(value: u64, alignment: u64) -> io::Result<u64> {
    value
        .checked_add(alignment - 1)
        .map(|value| value / alignment * alignment)
        .ok_or_else(|| invalid_data("GGUF aligned offset overflows"))
}

/// Return encoded bytes/value block layout for supported GGML types.
pub fn type_layout(type_code: u32) -> Option<(u64, u64)> {
    match type_code {
        0 => Some((4, 1)),
        1 => Some((2, 1)),
        2 => Some((18, 32)),
        3 => Some((20, 32)),
        6 => Some((22, 32)),
        7 => Some((24, 32)),
        8 => Some((34, 32)),
        9 => Some((36, 32)),
        10 => Some((84, 256)),
        11 => Some((110, 256)),
        12 => Some((144, 256)),
        13 => Some((176, 256)),
        14 => Some((210, 256)),
        15 => Some((292, 256)),
        16 => Some((66, 256)),
        17 => Some((74, 256)),
        18 => Some((98, 256)),
        19 => Some((50, 256)),
        20 => Some((18, 32)),
        21 => Some((110, 256)),
        22 => Some((82, 256)),
        23 => Some((136, 256)),
        24 => Some((1, 1)),
        25 => Some((2, 1)),
        26 => Some((4, 1)),
        27 | 28 => Some((8, 1)),
        30 => Some((2, 1)),
        34 => Some((54, 256)),
        35 => Some((66, 256)),
        39 => Some((17, 32)),
        _ => None,
    }
}

fn tensor_len(dims: &[u64], type_code: u32) -> io::Result<u64> {
    let (block_bytes, block_values) = type_layout(type_code)
        .ok_or_else(|| invalid_data(format!("unsupported GGML tensor type {type_code}")))?;
    let first = dims
        .first()
        .copied()
        .ok_or_else(|| invalid_data("tensor has no dimensions"))?;
    if first == 0 || first % block_values != 0 {
        return Err(invalid_data(format!(
            "tensor primary dimension {first} is not aligned to block {block_values}"
        )));
    }
    let elements = dims.iter().try_fold(1u64, |total, dimension| {
        if *dimension == 0 {
            return Err(invalid_data("tensor has a zero dimension"));
        }
        total
            .checked_mul(*dimension)
            .ok_or_else(|| invalid_data("tensor element count overflows"))
    })?;
    elements
        .checked_div(block_values)
        .and_then(|blocks| blocks.checked_mul(block_bytes))
        .ok_or_else(|| invalid_data("tensor byte size overflows"))
}

fn parse_expert_name(name: &str) -> Option<(u32, ExpertRole)> {
    let mut parts = name.split('.');
    if parts.next()? != "blk" {
        return None;
    }
    let layer = parts.next()?.parse().ok()?;
    let role = match parts.next()? {
        "ffn_up_exps" => ExpertRole::Up,
        "ffn_gate_exps" => ExpertRole::Gate,
        "ffn_down_exps" => ExpertRole::Down,
        _ => return None,
    };
    (parts.next()? == "weight" && parts.next().is_none()).then_some((layer, role))
}

pub fn read_catalog(path: &Path) -> io::Result<GgufCatalog> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut reader = Reader { file: &mut file };
    if &reader.bytes::<4>()? != b"GGUF" {
        return Err(invalid_data("not a GGUF file"));
    }
    let version = reader.u32()?;
    if !matches!(version, 2 | 3) {
        return Err(invalid_data(format!("unsupported GGUF version {version}")));
    }
    let tensor_count = reader.u64()?;
    let metadata_count = reader.u64()?;
    if tensor_count > MAX_ITEMS || metadata_count > MAX_ITEMS {
        return Err(invalid_data("GGUF header exceeds the safety limit"));
    }

    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = reader.string()?;
        let value_type = reader.u32()?;
        if value_type == 9 {
            reader.skip_value(value_type, 0)?;
        } else {
            let value = reader
                .scalar(value_type)?
                .ok_or_else(|| invalid_data("unexpected array metadata"))?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(invalid_data(format!("duplicate metadata key {key}")));
            }
        }
    }
    let alignment = metadata
        .get("general.alignment")
        .and_then(ScalarValue::as_u64)
        .unwrap_or(GGUF_ALIGNMENT);
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 1 << 20 {
        return Err(invalid_data(format!("invalid GGUF alignment {alignment}")));
    }

    struct RawTensor {
        name: String,
        dims: Vec<u64>,
        type_code: u32,
        relative_offset: u64,
        len: u64,
    }
    let mut raw = Vec::with_capacity(tensor_count as usize);
    let mut names = BTreeSet::new();
    let mut offsets = BTreeSet::new();
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let dimensions = reader.u32()?;
        if dimensions == 0 || dimensions > 4 {
            return Err(invalid_data(format!(
                "tensor {name} has invalid dimension count {dimensions}"
            )));
        }
        let mut dims = Vec::with_capacity(dimensions as usize);
        for _ in 0..dimensions {
            dims.push(reader.u64()?);
        }
        let type_code = reader.u32()?;
        let relative_offset = reader.u64()?;
        if relative_offset % alignment != 0 {
            return Err(invalid_data(format!("tensor {name} is misaligned")));
        }
        if !names.insert(name.clone()) {
            return Err(invalid_data(format!("duplicate tensor {name}")));
        }
        if !offsets.insert(relative_offset) {
            return Err(invalid_data(format!(
                "tensor {name} overlaps another tensor offset"
            )));
        }
        let len = tensor_len(&dims, type_code)?;
        raw.push(RawTensor {
            name,
            dims,
            type_code,
            relative_offset,
            len,
        });
    }
    let data_offset = align_up(reader.file.stream_position()?, alignment)?;
    if data_offset > file_len {
        return Err(invalid_data("GGUF ends before its tensor data"));
    }
    let data_len = file_len - data_offset;

    let mut tensors = BTreeMap::new();
    for tensor in raw {
        if tensor.relative_offset >= data_len {
            return Err(invalid_data(format!(
                "tensor {} offset is outside the file",
                tensor.name
            )));
        }
        let following = offsets
            .range((
                std::ops::Bound::Excluded(tensor.relative_offset),
                std::ops::Bound::Unbounded,
            ))
            .next()
            .copied()
            .unwrap_or(data_len);
        let stored_len = following
            .checked_sub(tensor.relative_offset)
            .ok_or_else(|| invalid_data("tensor offsets are not monotone"))?;
        if tensor.len > stored_len {
            return Err(invalid_data(format!(
                "tensor {} needs {} bytes but only {stored_len} are stored",
                tensor.name, tensor.len
            )));
        }
        let offset = data_offset
            .checked_add(tensor.relative_offset)
            .ok_or_else(|| invalid_data("absolute tensor offset overflows"))?;
        offset
            .checked_add(tensor.len)
            .filter(|end| *end <= file_len)
            .ok_or_else(|| invalid_data(format!("tensor {} exceeds the file", tensor.name)))?;
        tensors.insert(
            tensor.name.clone(),
            TensorInfo {
                name: tensor.name,
                dims: tensor.dims,
                type_code: tensor.type_code,
                offset,
                len: tensor.len,
                stored_len,
            },
        );
    }

    let mut dense_bytes = 0u64;
    let mut expert_bytes = 0u64;
    let mut expert_slices: BTreeMap<ExpertKey, Vec<Span>> = BTreeMap::new();
    let mut roles: BTreeMap<ExpertKey, BTreeMap<ExpertRole, Span>> = BTreeMap::new();
    let mut layer_ids = BTreeSet::new();
    let mut n_expert = None;
    for tensor in tensors.values() {
        let Some((layer, role)) = parse_expert_name(&tensor.name) else {
            dense_bytes = dense_bytes
                .checked_add(tensor.len)
                .ok_or_else(|| invalid_data("dense byte count overflows"))?;
            continue;
        };
        let count = tensor
            .dims
            .last()
            .copied()
            .ok_or_else(|| invalid_data("expert tensor has no expert dimension"))?;
        let count = u32::try_from(count).map_err(|_| invalid_data("expert count exceeds u32"))?;
        if count == 0 || tensor.len % u64::from(count) != 0 {
            return Err(invalid_data(format!(
                "expert tensor {} cannot be sliced evenly",
                tensor.name
            )));
        }
        match n_expert {
            None => n_expert = Some(count),
            Some(expected) if expected != count => {
                return Err(invalid_data("inconsistent expert count across tensors"));
            }
            _ => {}
        }
        layer_ids.insert(layer);
        let per_expert = tensor.len / u64::from(count);
        for expert in 0..count {
            let key = ExpertKey { layer, expert };
            let span = Span {
                offset: tensor
                    .offset
                    .checked_add(u64::from(expert) * per_expert)
                    .ok_or_else(|| invalid_data("expert span offset overflows"))?,
                len: per_expert,
            };
            expert_slices.entry(key).or_default().push(span.clone());
            if roles.entry(key).or_default().insert(role, span).is_some() {
                return Err(invalid_data(format!(
                    "duplicate {role:?} tensor for layer {layer} expert {expert}"
                )));
            }
        }
        expert_bytes = expert_bytes
            .checked_add(tensor.len)
            .ok_or_else(|| invalid_data("expert byte count overflows"))?;
    }
    let expert_weights = roles
        .into_iter()
        .filter_map(|(key, mut roles)| {
            Some((
                key,
                ExpertWeights {
                    up: roles.remove(&ExpertRole::Up)?,
                    gate: roles.remove(&ExpertRole::Gate)?,
                    down: roles.remove(&ExpertRole::Down)?,
                },
            ))
        })
        .collect();

    Ok(GgufCatalog {
        version,
        alignment,
        data_offset,
        file_len,
        metadata,
        tensors,
        expert_weights,
        expert_slices,
        dense_bytes,
        expert_bytes,
        n_layers: layer_ids.len() as u32,
        n_expert: n_expert.unwrap_or(0),
    })
}

pub fn expert_map(path: &Path) -> io::Result<ExpertMap> {
    Ok(read_catalog(path)?.expert_map())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ggml_block_sizes_cover_the_correct_k_quant_types() {
        assert_eq!(type_layout(8), Some((34, 32)));
        assert_eq!(type_layout(12), Some((144, 256)));
        assert_eq!(type_layout(13), Some((176, 256)));
        assert_eq!(type_layout(14), Some((210, 256)));
    }

    #[test]
    fn expert_names_are_role_typed() {
        assert_eq!(
            parse_expert_name("blk.47.ffn_down_exps.weight"),
            Some((47, ExpertRole::Down))
        );
        assert_eq!(parse_expert_name("blk.0.ffn_gate_inp.weight"), None);
        assert_eq!(parse_expert_name("token_embd.weight"), None);
    }
}
