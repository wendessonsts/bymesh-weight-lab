//! Owned dense tensors and direct GGML matrix operations.

use std::collections::BTreeMap;
use std::io;

use rayon::prelude::*;

use crate::gguf::{GgufCatalog, TensorInfo};
use crate::io::IoPool;
use crate::q6;

#[derive(Debug)]
enum TensorPayload {
    Q6(Vec<u8>),
    F32(Vec<f32>),
}

#[derive(Debug)]
pub struct TensorData {
    pub info: TensorInfo,
    payload: TensorPayload,
}

impl TensorData {
    pub fn vector_f32(&self) -> io::Result<&[f32]> {
        if self.info.dims.len() != 1 {
            return Err(invalid_tensor(&self.info, "expected a vector"));
        }
        match &self.payload {
            TensorPayload::F32(values) => Ok(values),
            TensorPayload::Q6(_) => Err(invalid_tensor(&self.info, "expected F32 values")),
        }
    }

    /// GGML matrix-vector product: dims are `[input, output]`.
    pub fn matvec(&self, input: &[f32]) -> io::Result<Vec<f32>> {
        let (columns, rows) = matrix_shape(&self.info)?;
        if input.len() != columns {
            return Err(invalid_tensor(
                &self.info,
                format!("expected {columns} inputs, received {}", input.len()),
            ));
        }
        match &self.payload {
            // GGML's K-quant matmul quantizes f32 activations to Q8_K. This
            // is both the fast path and the numerical contract used by
            // llama.cpp for Q6_K weights.
            TensorPayload::Q6(bytes) => q6::matvec_q8_k_from_f32(bytes, rows, columns, input)
                .map_err(|error| invalid_tensor(&self.info, error.to_string())),
            TensorPayload::F32(values) => {
                if values.len() != rows * columns {
                    return Err(invalid_tensor(&self.info, "F32 payload size mismatch"));
                }
                let mut output = vec![0.0f32; rows];
                output
                    .par_iter_mut()
                    .zip(values.par_chunks_exact(columns))
                    .for_each(|(result, weights)| {
                        *result = weights
                            .iter()
                            .zip(input)
                            .map(|(weight, value)| weight * value)
                            .sum();
                    });
                Ok(output)
            }
        }
    }

    /// Multiply a Q6_K tensor by a Q8_K activation quantized by the caller.
    /// Reusing the activation avoids redundant quantization for projections
    /// with the same input (Q/K/V and expert gate/up).
    pub fn matvec_q8_k(&self, activation: &[q6::Q8KBlock]) -> io::Result<Vec<f32>> {
        let (columns, rows) = matrix_shape(&self.info)?;
        match &self.payload {
            TensorPayload::Q6(bytes) => q6::matvec_q8_k(bytes, rows, columns, activation)
                .map_err(|error| invalid_tensor(&self.info, error.to_string())),
            TensorPayload::F32(_) => Err(invalid_tensor(
                &self.info,
                "Q8_K activation is only valid for a Q6_K tensor",
            )),
        }
    }

    /// Decode one logical row, used for token embedding lookup.  At most one
    /// row is materialized; the complete quantized tensor remains Q6 bytes.
    pub fn row(&self, index: usize) -> io::Result<Vec<f32>> {
        let (columns, rows) = matrix_shape(&self.info)?;
        if index >= rows {
            return Err(invalid_tensor(&self.info, "row index is out of range"));
        }
        match &self.payload {
            TensorPayload::F32(values) => {
                Ok(values[index * columns..(index + 1) * columns].to_vec())
            }
            TensorPayload::Q6(bytes) => {
                if !columns.is_multiple_of(q6::BLOCK_VALUES) {
                    return Err(invalid_tensor(&self.info, "Q6 row is not block aligned"));
                }
                let row_bytes = columns / q6::BLOCK_VALUES * q6::BLOCK_BYTES;
                let encoded = &bytes[index * row_bytes..(index + 1) * row_bytes];
                let mut output = Vec::with_capacity(columns);
                for block in encoded.chunks_exact(q6::BLOCK_BYTES) {
                    output.extend_from_slice(
                        &q6::decode_block(block)
                            .map_err(|error| invalid_tensor(&self.info, error.to_string()))?,
                    );
                }
                Ok(output)
            }
        }
    }

    pub fn q6_bytes(&self) -> io::Result<&[u8]> {
        match &self.payload {
            TensorPayload::Q6(bytes) => Ok(bytes),
            TensorPayload::F32(_) => Err(invalid_tensor(&self.info, "expected Q6_K payload")),
        }
    }
}

#[derive(Debug)]
pub struct DenseStore {
    tensors: BTreeMap<String, TensorData>,
    resident_bytes: u64,
}

impl DenseStore {
    /// Copy every non-expert tensor through the configured `IoPool`.  With a
    /// nocache pool, the owned copy is the sole intended model residency.
    pub fn load(catalog: &GgufCatalog, pool: &IoPool) -> io::Result<Self> {
        let mut tensors = BTreeMap::new();
        let mut resident_bytes = 0u64;
        for info in catalog
            .tensors
            .values()
            .filter(|tensor| !tensor.name.contains("_exps."))
        {
            let bytes = pool.read_span(&info.span())?;
            if bytes.len() as u64 != info.len {
                return Err(invalid_tensor(info, "short dense tensor read"));
            }
            let payload = match info.type_code {
                0 => TensorPayload::F32(decode_f32(info, &bytes)?),
                14 => TensorPayload::Q6(bytes),
                other => {
                    return Err(invalid_tensor(
                        info,
                        format!("phase-3 decoder does not support GGML type {other}"),
                    ));
                }
            };
            resident_bytes = resident_bytes
                .checked_add(info.len)
                .ok_or_else(|| io::Error::other("dense residency byte count overflows"))?;
            tensors.insert(
                info.name.clone(),
                TensorData {
                    info: info.clone(),
                    payload,
                },
            );
        }
        Ok(Self {
            tensors,
            resident_bytes,
        })
    }

    pub fn get(&self, name: &str) -> io::Result<&TensorData> {
        self.tensors.get(name).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("dense tensor {name} was not loaded"),
            )
        })
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

fn matrix_shape(info: &TensorInfo) -> io::Result<(usize, usize)> {
    if info.dims.len() != 2 {
        return Err(invalid_tensor(info, "expected a rank-2 matrix"));
    }
    let columns = usize::try_from(info.dims[0])
        .map_err(|_| invalid_tensor(info, "input dimension exceeds usize"))?;
    let rows = usize::try_from(info.dims[1])
        .map_err(|_| invalid_tensor(info, "output dimension exceeds usize"))?;
    columns
        .checked_mul(rows)
        .ok_or_else(|| invalid_tensor(info, "matrix dimensions overflow usize"))?;
    Ok((columns, rows))
}

fn decode_f32(info: &TensorInfo, bytes: &[u8]) -> io::Result<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(invalid_tensor(info, "F32 payload is truncated"));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("four-byte chunk")))
        .collect())
}

fn invalid_tensor(info: &TensorInfo, message: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("tensor {}: {message}", info.name),
    )
}
