//! Q6_K decoding and matrix-vector kernels.
//!
//! A Q6_K block stores 256 values in 210 bytes:
//! 128 low-nibble bytes, 64 high-two-bit bytes, 16 signed sub-scales, and
//! one little-endian binary16 block scale. The dot and matvec paths dispatch
//! to NEON on aarch64 or AVX2 on x86_64 when the feature is available, with a
//! scalar implementation as the portability fallback and correctness oracle.
//! Every path decodes directly into the accumulator; none materializes a
//! dequantized weight row or matrix.

use rayon::prelude::*;
use std::error::Error;
use std::fmt;
use std::sync::OnceLock;

/// Number of values represented by one Q6_K super-block.
pub const BLOCK_VALUES: usize = 256;
/// Encoded size of one Q6_K super-block.
pub const BLOCK_BYTES: usize = 210;
/// In-memory size of one llama.cpp-compatible Q8_K activation block.
pub const Q8_K_BLOCK_BYTES: usize = 292;

const LOW_BYTES: usize = 128;
const HIGH_OFFSET: usize = LOW_BYTES;
const SCALES_OFFSET: usize = 192;
const SCALE_OFFSET: usize = 208;
const PARALLEL_MATVEC_MIN_ROWS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Backend {
    Scalar,
    #[cfg(target_arch = "aarch64")]
    Neon,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

/// Intermediate activation format used by llama.cpp for K-quant dot products.
///
/// The C-compatible layout is `d: f32`, `qs[256]: i8`, `bsums[16]: i16`.
/// `bsums` contains one sum per consecutive group of 16 quants and permits
/// SIMD kernels to correct the Q6_K unsigned-code zero point efficiently.
#[repr(C)]
#[derive(Clone, Debug, PartialEq)]
pub struct Q8KBlock {
    pub d: f32,
    pub qs: [i8; BLOCK_VALUES],
    pub bsums: [i16; BLOCK_VALUES / 16],
}

impl Default for Q8KBlock {
    fn default() -> Self {
        Self {
            d: 0.0,
            qs: [0; BLOCK_VALUES],
            bsums: [0; BLOCK_VALUES / 16],
        }
    }
}

const _: [(); Q8_K_BLOCK_BYTES] = [(); std::mem::size_of::<Q8KBlock>()];

/// Errors reported before any decoding or arithmetic is performed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q6Error {
    /// A byte or value slice does not have the required length.
    InvalidLength {
        what: &'static str,
        expected: usize,
        actual: usize,
    },
    /// Matrix dimensions must both be non-zero.
    ZeroDimension { rows: usize, columns: usize },
    /// A Q6_K row must contain a whole number of 256-value blocks.
    ColumnsNotBlockAligned { columns: usize },
    /// Computing an encoded matrix size overflowed `usize`.
    DimensionOverflow,
    /// The lossless x8 layout requires complete groups of eight output rows.
    RowsNotX8Aligned { rows: usize },
    /// llama.cpp defines only four- and eight-byte Q6_Kx8 interleaves.
    InvalidX8Interleave { interleave: usize },
    /// Q8_K quantization requires finite activations.
    NonFiniteActivation { index: usize },
}

impl fmt::Display for Q6Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength {
                what,
                expected,
                actual,
            } => write!(
                f,
                "invalid {what} length: expected {expected}, got {actual}"
            ),
            Self::ZeroDimension { rows, columns } => {
                write!(
                    f,
                    "matrix dimensions must be non-zero, got {rows}x{columns}"
                )
            }
            Self::ColumnsNotBlockAligned { columns } => write!(
                f,
                "Q6_K column count must be a multiple of {BLOCK_VALUES}, got {columns}"
            ),
            Self::DimensionOverflow => f.write_str("encoded matrix size overflows usize"),
            Self::RowsNotX8Aligned { rows } => write!(
                f,
                "Q6_K x8 repacking requires a multiple of 8 rows, got {rows}"
            ),
            Self::InvalidX8Interleave { interleave } => write!(
                f,
                "Q6_K x8 interleave must be 4 or 8 bytes, got {interleave}"
            ),
            Self::NonFiniteActivation { index } => {
                write!(f, "activation at index {index} is not finite")
            }
        }
    }
}

/// Repack a row-major Q6_K matrix into llama.cpp's lossless `Q6_Kx8` layout.
///
/// No quantized value is changed and the encoded byte count stays identical.
/// Eight rows are grouped so a SIMD kernel can reuse one Q8_K activation while
/// processing all eight outputs. `interleave` must match the selected GGML
/// kernel: 4 for `8x4`, or 8 for the i8mm-capable `8x8` variant.
pub fn repack_q6_k_x8_in_place(
    matrix: &mut [u8],
    rows: usize,
    columns: usize,
    interleave: usize,
) -> Result<(), Q6Error> {
    validate_q8_matvec(matrix, rows, columns, columns / BLOCK_VALUES, rows)?;
    if !rows.is_multiple_of(8) {
        return Err(Q6Error::RowsNotX8Aligned { rows });
    }
    if interleave != 4 && interleave != 8 {
        return Err(Q6Error::InvalidX8Interleave { interleave });
    }

    const ROWS_PER_GROUP: usize = 8;
    const SCALE_COUNT: usize = 16;
    const PACKED_D_OFFSET: usize = 0;
    const PACKED_SCALES_OFFSET: usize = 16;
    const PACKED_LOW_OFFSET: usize = PACKED_SCALES_OFFSET + SCALE_COUNT * ROWS_PER_GROUP;
    const PACKED_HIGH_OFFSET: usize = PACKED_LOW_OFFSET + LOW_BYTES * ROWS_PER_GROUP;
    const PACKED_BLOCK_BYTES: usize = BLOCK_BYTES * ROWS_PER_GROUP;

    let blocks_per_row = columns / BLOCK_VALUES;
    let row_bytes = blocks_per_row * BLOCK_BYTES;
    let group_bytes = ROWS_PER_GROUP * row_bytes;
    let mut source = vec![0u8; group_bytes];

    for group in matrix.chunks_exact_mut(group_bytes) {
        source.copy_from_slice(group);
        for block_index in 0..blocks_per_row {
            let destination = &mut group
                [block_index * PACKED_BLOCK_BYTES..(block_index + 1) * PACKED_BLOCK_BYTES];

            for row in 0..ROWS_PER_GROUP {
                let source_block = &source[row * row_bytes + block_index * BLOCK_BYTES
                    ..row * row_bytes + (block_index + 1) * BLOCK_BYTES];
                destination[PACKED_D_OFFSET + row * 2..PACKED_D_OFFSET + row * 2 + 2]
                    .copy_from_slice(&source_block[SCALE_OFFSET..SCALE_OFFSET + 2]);
                for scale in 0..SCALE_COUNT {
                    destination[PACKED_SCALES_OFFSET + scale * ROWS_PER_GROUP + row] =
                        source_block[SCALES_OFFSET + scale];
                }
            }

            for source_offset in (0..LOW_BYTES).step_by(interleave) {
                let chunk = source_offset / interleave;
                for row in 0..ROWS_PER_GROUP {
                    let source_block = &source[row * row_bytes + block_index * BLOCK_BYTES
                        ..row * row_bytes + (block_index + 1) * BLOCK_BYTES];
                    let destination_offset =
                        PACKED_LOW_OFFSET + (chunk * ROWS_PER_GROUP + row) * interleave;
                    destination[destination_offset..destination_offset + interleave]
                        .copy_from_slice(&source_block[source_offset..source_offset + interleave]);
                }
            }

            for source_offset in (0..(SCALES_OFFSET - HIGH_OFFSET)).step_by(interleave) {
                let chunk = source_offset / interleave;
                for row in 0..ROWS_PER_GROUP {
                    let source_block = &source[row * row_bytes + block_index * BLOCK_BYTES
                        ..row * row_bytes + (block_index + 1) * BLOCK_BYTES];
                    let destination_offset =
                        PACKED_HIGH_OFFSET + (chunk * ROWS_PER_GROUP + row) * interleave;
                    destination[destination_offset..destination_offset + interleave]
                        .copy_from_slice(
                            &source_block[HIGH_OFFSET + source_offset
                                ..HIGH_OFFSET + source_offset + interleave],
                        );
                }
            }
        }
    }
    Ok(())
}

impl Error for Q6Error {}

/// Decode one 210-byte Q6_K block into a stack-owned array.
///
/// This helper materializes only a single block.  [`dot_row`] and
/// [`matvec_into`] use the same layout directly and allocate no decoded
/// weights.
pub fn decode_block(block: &[u8]) -> Result<[f32; BLOCK_VALUES], Q6Error> {
    let mut output = [0.0; BLOCK_VALUES];
    decode_block_into(block, &mut output)?;
    Ok(output)
}

/// Decode one Q6_K block into `output`.
pub fn decode_block_into(block: &[u8], output: &mut [f32]) -> Result<(), Q6Error> {
    require_length("Q6_K block", block.len(), BLOCK_BYTES)?;
    require_length("decoded block output", output.len(), BLOCK_VALUES)?;

    decode_values(block, |column, value| output[column] = value);
    Ok(())
}

/// Quantize an f32 activation vector into llama.cpp-compatible Q8_K blocks.
///
/// The input length must be a non-zero multiple of 256. Quantization follows
/// `quantize_row_q8_K_ref`: the signed value with the first largest absolute
/// magnitude determines `d`, and values are rounded to nearest, ties-to-even.
pub fn quantize_q8_k(input: &[f32]) -> Result<Vec<Q8KBlock>, Q6Error> {
    validate_columns(input.len())?;
    let mut output = vec![Q8KBlock::default(); input.len() / BLOCK_VALUES];
    quantize_q8_k_into(input, &mut output)?;
    Ok(output)
}

/// Quantize an f32 activation vector into caller-provided Q8_K storage.
pub fn quantize_q8_k_into(input: &[f32], output: &mut [Q8KBlock]) -> Result<(), Q6Error> {
    validate_columns(input.len())?;
    require_length(
        "Q8_K activation output",
        output.len(),
        input.len() / BLOCK_VALUES,
    )?;
    if let Some(index) = input.iter().position(|value| !value.is_finite()) {
        return Err(Q6Error::NonFiniteActivation { index });
    }

    for (values, quantized) in input.chunks_exact(BLOCK_VALUES).zip(output) {
        *quantized = quantize_q8_k_block(values);
    }
    Ok(())
}

/// Dot one encoded Q6_K row with an already-quantized Q8_K activation.
pub fn dot_row_q8_k(row: &[u8], activation: &[Q8KBlock]) -> Result<f32, Q6Error> {
    if activation.is_empty() {
        return Err(Q6Error::ZeroDimension {
            rows: 1,
            columns: 0,
        });
    }
    let columns = activation
        .len()
        .checked_mul(BLOCK_VALUES)
        .ok_or(Q6Error::DimensionOverflow)?;
    let expected = encoded_row_bytes(columns)?;
    require_length("encoded Q6_K row", row.len(), expected)?;
    Ok(dot_row_q8_dispatched(row, activation, selected_backend()))
}

/// Fast Q6_K matrix-vector multiply using a reusable Q8_K activation.
///
/// Quantize once with [`quantize_q8_k`] and reuse the blocks for matrices that
/// consume the same activation (for example, MoE gate and up projections).
pub fn matvec_q8_k(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    activation: &[Q8KBlock],
) -> Result<Vec<f32>, Q6Error> {
    validate_q8_matvec(matrix, rows, columns, activation.len(), rows)?;
    let mut output = vec![0.0; rows];
    matvec_q8_validated(matrix, columns, activation, &mut output);
    Ok(output)
}

/// Fast Q6_K x Q8_K matvec without internal Rayon parallelism.
///
/// This is intended for callers that parallelize at a higher level, such as
/// across independent MoE experts. It uses the same SIMD kernels and performs
/// the same input validation as [`matvec_q8_k`].
pub fn matvec_q8_k_serial(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    activation: &[Q8KBlock],
) -> Result<Vec<f32>, Q6Error> {
    validate_q8_matvec(matrix, rows, columns, activation.len(), rows)?;
    let mut output = vec![0.0; rows];
    matvec_q8_serial_validated(matrix, columns, activation, &mut output);
    Ok(output)
}

/// Fast Q6_K x Q8_K matvec into caller-provided output storage.
pub fn matvec_q8_k_into(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    activation: &[Q8KBlock],
    output: &mut [f32],
) -> Result<(), Q6Error> {
    validate_q8_matvec(matrix, rows, columns, activation.len(), output.len())?;
    matvec_q8_validated(matrix, columns, activation, output);
    Ok(())
}

/// Convenience fast matvec that quantizes its f32 activation once per call.
/// Repeated consumers should prefer [`quantize_q8_k`] plus [`matvec_q8_k`].
pub fn matvec_q8_k_from_f32(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
) -> Result<Vec<f32>, Q6Error> {
    let activation = quantize_q8_k(input)?;
    matvec_q8_k(matrix, rows, columns, &activation)
}

/// Convenience Q8_K matvec into caller-provided output storage.
pub fn matvec_q8_k_from_f32_into(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), Q6Error> {
    let activation = quantize_q8_k(input)?;
    matvec_q8_k_into(matrix, rows, columns, &activation, output)
}

/// Compute the dot product of one encoded Q6_K row and an f32 vector.
///
/// `input.len()` is the logical number of columns and must be a non-zero
/// multiple of 256. `row` must contain exactly one 210-byte block per 256
/// input values.
pub fn dot_row(row: &[u8], input: &[f32]) -> Result<f32, Q6Error> {
    validate_columns(input.len())?;
    let expected = encoded_row_bytes(input.len())?;
    require_length("encoded Q6_K row", row.len(), expected)?;
    Ok(dot_row_dispatched(row, input, selected_backend()))
}

/// Multiply a row-major Q6_K matrix by an f32 vector.
///
/// The returned allocation contains only `rows` output values.  Encoded
/// weights are decoded directly into each row accumulator.
pub fn matvec(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
) -> Result<Vec<f32>, Q6Error> {
    validate_matvec(matrix, rows, columns, input, rows)?;
    let mut output = vec![0.0; rows];
    matvec_validated(matrix, columns, input, &mut output);
    Ok(output)
}

/// Multiply a row-major Q6_K matrix by an f32 vector into caller storage.
///
/// No f32 weight tensor is created. Independent rows are processed through
/// Rayon when the matrix is large enough to amortize scheduling overhead.
pub fn matvec_into(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
    output: &mut [f32],
) -> Result<(), Q6Error> {
    validate_matvec(matrix, rows, columns, input, output.len())?;
    matvec_validated(matrix, columns, input, output);
    Ok(())
}

fn require_length(what: &'static str, actual: usize, expected: usize) -> Result<(), Q6Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(Q6Error::InvalidLength {
            what,
            expected,
            actual,
        })
    }
}

fn validate_columns(columns: usize) -> Result<(), Q6Error> {
    if columns == 0 {
        return Err(Q6Error::ZeroDimension { rows: 1, columns });
    }
    if !columns.is_multiple_of(BLOCK_VALUES) {
        return Err(Q6Error::ColumnsNotBlockAligned { columns });
    }
    Ok(())
}

fn encoded_row_bytes(columns: usize) -> Result<usize, Q6Error> {
    (columns / BLOCK_VALUES)
        .checked_mul(BLOCK_BYTES)
        .ok_or(Q6Error::DimensionOverflow)
}

fn quantize_q8_k_block(input: &[f32]) -> Q8KBlock {
    debug_assert_eq!(input.len(), BLOCK_VALUES);
    let mut max = 0.0f32;
    let mut amax = 0.0f32;
    for &value in input {
        let absolute = value.abs();
        if absolute > amax {
            amax = absolute;
            max = value;
        }
    }

    if amax == 0.0 {
        return Q8KBlock::default();
    }

    let inverse_scale = -127.0 / max;
    let mut output = Q8KBlock {
        d: 1.0 / inverse_scale,
        ..Q8KBlock::default()
    };
    for (quant, &value) in output.qs.iter_mut().zip(input) {
        let rounded = nearest_int(inverse_scale * value).min(127);
        debug_assert!((-127..=127).contains(&rounded));
        *quant = rounded as i8;
    }
    for (sum, values) in output.bsums.iter_mut().zip(output.qs.chunks_exact(16)) {
        *sum = values.iter().map(|&value| i16::from(value)).sum();
    }
    output
}

/// llama.cpp's branch-free round-to-nearest, ties-to-even helper. Q8_K input
/// is bounded to [-127, 127], far inside the helper's exact range.
#[inline]
fn nearest_int(value: f32) -> i32 {
    let bits = (value + 12_582_912.0).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

fn validate_matvec(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    input: &[f32],
    output_len: usize,
) -> Result<(), Q6Error> {
    if rows == 0 || columns == 0 {
        return Err(Q6Error::ZeroDimension { rows, columns });
    }
    validate_columns(columns)?;
    require_length("matvec input", input.len(), columns)?;
    require_length("matvec output", output_len, rows)?;

    let row_bytes = encoded_row_bytes(columns)?;
    let matrix_bytes = rows
        .checked_mul(row_bytes)
        .ok_or(Q6Error::DimensionOverflow)?;
    require_length("encoded Q6_K matrix", matrix.len(), matrix_bytes)
}

fn validate_q8_matvec(
    matrix: &[u8],
    rows: usize,
    columns: usize,
    activation_blocks: usize,
    output_len: usize,
) -> Result<(), Q6Error> {
    if rows == 0 || columns == 0 {
        return Err(Q6Error::ZeroDimension { rows, columns });
    }
    validate_columns(columns)?;
    require_length(
        "Q8_K activation blocks",
        activation_blocks,
        columns / BLOCK_VALUES,
    )?;
    require_length("matvec output", output_len, rows)?;

    let row_bytes = encoded_row_bytes(columns)?;
    let matrix_bytes = rows
        .checked_mul(row_bytes)
        .ok_or(Q6Error::DimensionOverflow)?;
    require_length("encoded Q6_K matrix", matrix.len(), matrix_bytes)
}

fn matvec_validated(matrix: &[u8], columns: usize, input: &[f32], output: &mut [f32]) {
    let row_bytes = columns / BLOCK_VALUES * BLOCK_BYTES;
    let backend = selected_backend();

    if output.len() >= PARALLEL_MATVEC_MIN_ROWS && rayon::current_num_threads() > 1 {
        output
            .par_iter_mut()
            .zip(matrix.par_chunks_exact(row_bytes))
            .for_each(|(result, encoded_row)| {
                *result = dot_row_dispatched(encoded_row, input, backend);
            });
    } else {
        for (encoded_row, result) in matrix.chunks_exact(row_bytes).zip(output) {
            *result = dot_row_dispatched(encoded_row, input, backend);
        }
    }
}

fn matvec_q8_validated(matrix: &[u8], columns: usize, activation: &[Q8KBlock], output: &mut [f32]) {
    let row_bytes = columns / BLOCK_VALUES * BLOCK_BYTES;
    let backend = selected_backend();

    #[cfg(target_arch = "aarch64")]
    if backend == Backend::Neon
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("fp16")
        && output.len() >= 4
    {
        matvec_q8_neon_dotprod_tiled(matrix, row_bytes, activation, output, true);
        return;
    }

    if output.len() >= PARALLEL_MATVEC_MIN_ROWS && rayon::current_num_threads() > 1 {
        output
            .par_iter_mut()
            .zip(matrix.par_chunks_exact(row_bytes))
            .for_each(|(result, encoded_row)| {
                *result = dot_row_q8_dispatched(encoded_row, activation, backend);
            });
    } else {
        for (encoded_row, result) in matrix.chunks_exact(row_bytes).zip(output) {
            *result = dot_row_q8_dispatched(encoded_row, activation, backend);
        }
    }
}

fn matvec_q8_serial_validated(
    matrix: &[u8],
    columns: usize,
    activation: &[Q8KBlock],
    output: &mut [f32],
) {
    let row_bytes = columns / BLOCK_VALUES * BLOCK_BYTES;
    let backend = selected_backend();

    #[cfg(target_arch = "aarch64")]
    if backend == Backend::Neon
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("fp16")
        && output.len() >= 4
    {
        matvec_q8_neon_dotprod_tiled(matrix, row_bytes, activation, output, false);
        return;
    }

    for (encoded_row, result) in matrix.chunks_exact(row_bytes).zip(output) {
        *result = dot_row_q8_dispatched(encoded_row, activation, backend);
    }
}

#[cfg(target_arch = "aarch64")]
fn matvec_q8_neon_dotprod_tiled(
    matrix: &[u8],
    row_bytes: usize,
    activation: &[Q8KBlock],
    output: &mut [f32],
    parallel: bool,
) {
    // Four rows keep the integer accumulators and Q8 operands register-local
    // on Apple arm64. The previous eight-row tile spilled its accumulators to
    // the stack inside every Q6 half, adding substantial L1 traffic.
    const ROW_TILE: usize = 4;
    let tiled_rows = output.len() / ROW_TILE * ROW_TILE;
    let (tiled_output, remainder_output) = output.split_at_mut(tiled_rows);
    let (tiled_matrix, remainder_matrix) = matrix.split_at(tiled_rows * row_bytes);

    if parallel && rayon::current_num_threads() > 1 {
        tiled_output
            .par_chunks_exact_mut(ROW_TILE)
            .zip(tiled_matrix.par_chunks_exact(ROW_TILE * row_bytes))
            .for_each(|(results, rows)| {
                // SAFETY: runtime dispatch established dotprod and FP16. Each
                // Rayon job receives four complete, disjoint rows/outputs.
                unsafe { neon::dot_rows_4_q8_dotprod(rows, row_bytes, activation, results) };
            });
    } else {
        for (results, rows) in tiled_output
            .chunks_exact_mut(ROW_TILE)
            .zip(tiled_matrix.chunks_exact(ROW_TILE * row_bytes))
        {
            // SAFETY: same feature and slice invariants as the parallel path.
            unsafe { neon::dot_rows_4_q8_dotprod(rows, row_bytes, activation, results) };
        }
    }

    for (result, row) in remainder_output
        .iter_mut()
        .zip(remainder_matrix.chunks_exact(row_bytes))
    {
        // SAFETY: runtime dispatch established NEON and dotprod.
        *result = unsafe { neon::dot_row_q8_dotprod(row, activation) };
    }
}

fn selected_backend() -> Backend {
    static BACKEND: OnceLock<Backend> = OnceLock::new();
    *BACKEND.get_or_init(detect_backend)
}

fn detect_backend() -> Backend {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return Backend::Neon;
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return Backend::Avx2;
    }

    Backend::Scalar
}

#[inline]
fn dot_row_dispatched(row: &[u8], input: &[f32], backend: Backend) -> f32 {
    match backend {
        Backend::Scalar => dot_row_scalar(row, input),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => {
            debug_assert!(std::arch::is_aarch64_feature_detected!("neon"));
            // SAFETY: `Backend::Neon` is constructed only after runtime NEON
            // detection. Public callers have already validated both slices.
            unsafe { neon::dot_row(row, input) }
        }
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => {
            debug_assert!(std::arch::is_x86_feature_detected!("avx2"));
            // SAFETY: `Backend::Avx2` is constructed only after runtime AVX2
            // detection. Public callers have already validated both slices.
            unsafe { avx2::dot_row(row, input) }
        }
    }
}

#[inline]
fn dot_row_q8_dispatched(row: &[u8], activation: &[Q8KBlock], backend: Backend) -> f32 {
    match backend {
        Backend::Scalar => dot_row_q8_scalar(row, activation),
        #[cfg(target_arch = "aarch64")]
        Backend::Neon => {
            debug_assert!(std::arch::is_aarch64_feature_detected!("neon"));
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: both NEON and dot-product support were detected;
                // public callers validated matching complete block slices.
                unsafe { neon::dot_row_q8_dotprod(row, activation) }
            } else {
                // SAFETY: NEON support was detected and slices were validated.
                unsafe { neon::dot_row_q8(row, activation) }
            }
        }
        // AVX2 Q6_K x f32 remains available, while Q8_K uses its scalar
        // correctness kernel until a dedicated x86 integer kernel is added.
        #[cfg(target_arch = "x86_64")]
        Backend::Avx2 => dot_row_q8_scalar(row, activation),
    }
}

/// Scalar correctness oracle and fallback. Both slices are validated by the
/// public entry points before reaching this function.
fn dot_row_scalar(row: &[u8], input: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, input_block) in row
        .chunks_exact(BLOCK_BYTES)
        .zip(input.chunks_exact(BLOCK_VALUES))
    {
        decode_values(block, |column, value| {
            sum += value * input_block[column];
        });
    }
    sum
}

/// Scalar port of llama.cpp's generic Q6_K x Q8_K kernel. Eight independent
/// integer/float lanes intentionally preserve its accumulation order.
fn dot_row_q8_scalar(row: &[u8], activation: &[Q8KBlock]) -> f32 {
    let mut sums = [0.0f32; 8];
    for (block, q8) in row.chunks_exact(BLOCK_BYTES).zip(activation) {
        let mut integers = [0i32; 8];

        for half in 0..2 {
            let column_base = half * 128;
            let low_offset = half * 64;
            let high_offset = HIGH_OFFSET + half * 32;
            let scale_offset = half * 8;

            for group in 0..4 {
                for subblock in 0..2 {
                    let index_base = subblock * 16;
                    let scale =
                        i32::from(block[SCALES_OFFSET + scale_offset + group * 2 + subblock] as i8);
                    for index in 0..16 {
                        let column = column_base + group * 32 + index_base + index;
                        let code = i32::from(q6_code(
                            block,
                            low_offset,
                            high_offset,
                            group,
                            index_base + index,
                        )) - 32;
                        integers[index & 7] += scale * code * i32::from(q8.qs[column]);
                    }
                }
            }
        }

        let d = f16_to_f32(u16::from_le_bytes([
            block[SCALE_OFFSET],
            block[SCALE_OFFSET + 1],
        ])) * q8.d;
        for (sum, integer) in sums.iter_mut().zip(integers) {
            *sum += d * integer as f32;
        }
    }
    sums.into_iter().sum()
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{
        f16_to_f32, Q8KBlock, BLOCK_BYTES, BLOCK_VALUES, HIGH_OFFSET, SCALES_OFFSET, SCALE_OFFSET,
    };
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// The caller must have detected NEON and validated that `row` contains
    /// one full encoded block for every 256 values in `input`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_row(row: &[u8], input: &[f32]) -> f32 {
        let mut accumulators = [vdupq_n_f32(0.0); 4];
        let low_mask = vdupq_n_u8(0x0f);
        let high_mask = vdupq_n_u8(0x03);

        for (block, input_block) in row
            .chunks_exact(BLOCK_BYTES)
            .zip(input.chunks_exact(BLOCK_VALUES))
        {
            let d = f16_to_f32(u16::from_le_bytes([
                block[SCALE_OFFSET],
                block[SCALE_OFFSET + 1],
            ]));

            for half in 0..2 {
                let column_base = half * 128;
                let low_offset = half * 64;
                let high_offset = HIGH_OFFSET + half * 32;
                let scale_offset = half * 8;

                for group in 0..4 {
                    let group_low_offset = low_offset + (group & 1) * 32;
                    for subblock in 0..2 {
                        let index = subblock * 16;
                        // SAFETY: fixed offsets cover ql[0..128] and
                        // qh[128..192] in a validated 210-byte block.
                        let low = unsafe { vld1q_u8(block.as_ptr().add(group_low_offset + index)) };
                        let high = unsafe { vld1q_u8(block.as_ptr().add(high_offset + index)) };

                        let low_bits = if group < 2 {
                            vandq_u8(low, low_mask)
                        } else {
                            vshrq_n_u8::<4>(low)
                        };
                        let high_bits = match group {
                            0 => vandq_u8(high, high_mask),
                            1 => vandq_u8(vshrq_n_u8::<2>(high), high_mask),
                            2 => vandq_u8(vshrq_n_u8::<4>(high), high_mask),
                            3 => vshrq_n_u8::<6>(high),
                            _ => unreachable!("Q6_K group is in 0..4"),
                        };
                        let codes = vorrq_u8(low_bits, vshlq_n_u8::<4>(high_bits));
                        let scale =
                            block[SCALES_OFFSET + scale_offset + group * 2 + subblock] as i8 as f32;
                        let factor = d * scale;
                        let column = column_base + group * 32 + index;

                        // SAFETY: `column..column + 16` is inside the current
                        // validated 256-value input block; NEON is enabled.
                        unsafe {
                            accumulate_16(
                                codes,
                                input_block.as_ptr().add(column),
                                factor,
                                &mut accumulators,
                            );
                        }
                    }
                }
            }
        }

        let low = vaddq_f32(accumulators[0], accumulators[1]);
        let high = vaddq_f32(accumulators[2], accumulators[3]);
        vaddvq_f32(vaddq_f32(low, high))
    }

    /// Portable aarch64 NEON Q6_K x Q8_K kernel for CPUs without dotprod.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_row_q8(row: &[u8], activation: &[Q8KBlock]) -> f32 {
        let mut sum = 0.0f32;
        let low_mask = vdupq_n_u8(0x0f);
        let high_mask = vdupq_n_u8(0x03);

        for (block, q8) in row.chunks_exact(BLOCK_BYTES).zip(activation) {
            let mut integer_accumulator = vdupq_n_s32(0);
            // SAFETY: scales and bsums are complete 16-element arrays.
            let zero_point_sum = unsafe { q8_zero_point_sum(block.as_ptr(), q8) };

            for half in 0..2 {
                let column_base = half * 128;
                let low_offset = half * 64;
                let high_offset = HIGH_OFFSET + half * 32;
                let scale_offset = half * 8;

                for group in 0..4 {
                    for subblock in 0..2 {
                        let index = subblock * 16;
                        // SAFETY: all offsets are inside a validated Q6_K
                        // block and this function has NEON enabled.
                        let codes = unsafe {
                            load_q6_codes(
                                block,
                                low_offset,
                                high_offset,
                                group,
                                index,
                                low_mask,
                                high_mask,
                            )
                        };
                        let column = column_base + group * 32 + index;
                        // SAFETY: this reads exactly the corresponding 16
                        // values from a complete Q8_K block.
                        let q8_values = unsafe { vld1q_s8(q8.qs.as_ptr().add(column)) };
                        let products_low = vmull_s8(
                            vget_low_s8(vreinterpretq_s8_u8(codes)),
                            vget_low_s8(q8_values),
                        );
                        let products_high = vmull_high_s8(vreinterpretq_s8_u8(codes), q8_values);
                        let pair_sums =
                            vaddq_s32(vpaddlq_s16(products_low), vpaddlq_s16(products_high));
                        let scale = i32::from(
                            block[SCALES_OFFSET + scale_offset + group * 2 + subblock] as i8,
                        );
                        integer_accumulator = vmlaq_n_s32(integer_accumulator, pair_sums, scale);
                    }
                }
            }

            let integer = vaddvq_s32(integer_accumulator) - 32 * zero_point_sum;
            let d = f16_to_f32(u16::from_le_bytes([
                block[SCALE_OFFSET],
                block[SCALE_OFFSET + 1],
            ])) * q8.d;
            sum += d * integer as f32;
        }
        sum
    }

    /// Apple M4 and other ARMv8.2 dot-product CPUs take this path. Q6 codes
    /// remain unsigned (0..63); Q8_K `bsums` applies the exact -32 correction.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_row_q8_dotprod(row: &[u8], activation: &[Q8KBlock]) -> f32 {
        let mut sum = 0.0f32;
        let low_mask = vdupq_n_u8(0x0f);
        let high_mask = vdupq_n_u8(0x03);

        for (block, q8) in row.chunks_exact(BLOCK_BYTES).zip(activation) {
            let mut integer_accumulator = vdupq_n_s32(0);
            // SAFETY: scales and bsums are complete 16-element arrays.
            let zero_point_sum = unsafe { q8_zero_point_sum(block.as_ptr(), q8) };

            for half in 0..2 {
                let column_base = half * 128;
                let low_offset = half * 64;
                let high_offset = HIGH_OFFSET + half * 32;
                let scale_offset = half * 8;

                // Match llama.cpp's ARM kernel: qh x2 and ql x4 are loaded
                // once for 128 weights, then reused by both nibble waves.
                // SAFETY: these fixed ranges are ql[0..128], qh[128..192].
                let ql0 = unsafe { vld1q_u8(block.as_ptr().add(low_offset)) };
                let ql1 = unsafe { vld1q_u8(block.as_ptr().add(low_offset + 16)) };
                let ql2 = unsafe { vld1q_u8(block.as_ptr().add(low_offset + 32)) };
                let ql3 = unsafe { vld1q_u8(block.as_ptr().add(low_offset + 48)) };
                let qh0 = unsafe { vld1q_u8(block.as_ptr().add(high_offset)) };
                let qh1 = unsafe { vld1q_u8(block.as_ptr().add(high_offset + 16)) };

                let q80 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base)) };
                let q81 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 16)) };
                let q82 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 32)) };
                let q83 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 48)) };

                let c0 = vorrq_u8(
                    vandq_u8(ql0, low_mask),
                    vshlq_n_u8::<4>(vandq_u8(qh0, high_mask)),
                );
                let c1 = vorrq_u8(
                    vandq_u8(ql1, low_mask),
                    vshlq_n_u8::<4>(vandq_u8(qh1, high_mask)),
                );
                let c2 = vorrq_u8(
                    vandq_u8(ql2, low_mask),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), high_mask)),
                );
                let c3 = vorrq_u8(
                    vandq_u8(ql3, low_mask),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), high_mask)),
                );

                macro_rules! accumulate {
                    ($codes:expr, $values:expr, $scale:expr) => {{
                        // SAFETY: runtime dispatch established dotprod.
                        let products = unsafe { dot_i8x16(vreinterpretq_s8_u8($codes), $values) };
                        integer_accumulator = vmlaq_n_s32(
                            integer_accumulator,
                            products,
                            i32::from(block[SCALES_OFFSET + $scale] as i8),
                        );
                    }};
                }
                accumulate!(c0, q80, scale_offset);
                accumulate!(c1, q81, scale_offset + 1);
                accumulate!(c2, q82, scale_offset + 2);
                accumulate!(c3, q83, scale_offset + 3);

                let q84 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 64)) };
                let q85 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 80)) };
                let q86 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 96)) };
                let q87 = unsafe { vld1q_s8(q8.qs.as_ptr().add(column_base + 112)) };

                let c4 = vorrq_u8(
                    vshrq_n_u8::<4>(ql0),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), high_mask)),
                );
                let c5 = vorrq_u8(
                    vshrq_n_u8::<4>(ql1),
                    vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), high_mask)),
                );
                let c6 = vorrq_u8(vshrq_n_u8::<4>(ql2), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0)));
                let c7 = vorrq_u8(vshrq_n_u8::<4>(ql3), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1)));
                accumulate!(c4, q84, scale_offset + 4);
                accumulate!(c5, q85, scale_offset + 5);
                accumulate!(c6, q86, scale_offset + 6);
                accumulate!(c7, q87, scale_offset + 7);
            }

            let integer = vaddvq_s32(integer_accumulator) - 32 * zero_point_sum;
            let d = f16_to_f32(u16::from_le_bytes([
                block[SCALE_OFFSET],
                block[SCALE_OFFSET + 1],
            ])) * q8.d;
            sum += d * integer as f32;
        }
        sum
    }

    /// Four-row tile used by matvec. This deliberately trades one extra Q8
    /// load per eight output rows for enough register headroom to keep all
    /// integer accumulators off the stack on Apple arm64.
    #[target_feature(enable = "neon,dotprod,fp16")]
    pub(super) unsafe fn dot_rows_4_q8_dotprod(
        matrix: &[u8],
        row_bytes: usize,
        activation: &[Q8KBlock],
        output: &mut [f32],
    ) {
        debug_assert_eq!(matrix.len(), 4 * row_bytes);
        debug_assert_eq!(output.len(), 4);
        debug_assert_eq!(row_bytes, activation.len() * BLOCK_BYTES);

        let mut sums = vdupq_n_f32(0.0);
        for (block_index, q8) in activation.iter().enumerate() {
            let block_offset = block_index * BLOCK_BYTES;
            let blocks = [
                unsafe { matrix.as_ptr().add(block_offset) },
                unsafe { matrix.as_ptr().add(row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(2 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(3 * row_bytes + block_offset) },
            ];
            let q8_bsums0 = unsafe { vld1q_s16(q8.bsums.as_ptr()) };
            let q8_bsums1 = unsafe { vld1q_s16(q8.bsums.as_ptr().add(8)) };
            let q8_bsums = [
                vmovl_s16(vget_low_s16(q8_bsums0)),
                vmovl_high_s16(q8_bsums0),
                vmovl_s16(vget_low_s16(q8_bsums1)),
                vmovl_high_s16(q8_bsums1),
            ];
            let mut accumulators = [vdupq_n_s32(0); 4];

            for half in 0..2 {
                let q8_offset = half * 128;
                let q80 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset)) };
                let q81 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 16)) };
                let q82 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 32)) };
                let q83 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 48)) };
                let q84 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 64)) };
                let q85 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 80)) };
                let q86 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 96)) };
                let q87 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 112)) };

                for row in 0..4 {
                    accumulators[row] = unsafe {
                        dot_q6_half_with_q8(
                            blocks[row],
                            half,
                            q80,
                            q81,
                            q82,
                            q83,
                            q84,
                            q85,
                            q86,
                            q87,
                            q8_bsums[half * 2],
                            q8_bsums[half * 2 + 1],
                            accumulators[row],
                        )
                    };
                }
            }

            let mut integers = vdupq_n_s32(0);
            integers = vsetq_lane_s32::<0>(vaddvq_s32(accumulators[0]), integers);
            integers = vsetq_lane_s32::<1>(vaddvq_s32(accumulators[1]), integers);
            integers = vsetq_lane_s32::<2>(vaddvq_s32(accumulators[2]), integers);
            integers = vsetq_lane_s32::<3>(vaddvq_s32(accumulators[3]), integers);

            let mut d_bits = vdup_n_u16(0);
            d_bits = unsafe { vld1_lane_u16::<0>(blocks[0].add(SCALE_OFFSET).cast(), d_bits) };
            d_bits = unsafe { vld1_lane_u16::<1>(blocks[1].add(SCALE_OFFSET).cast(), d_bits) };
            d_bits = unsafe { vld1_lane_u16::<2>(blocks[2].add(SCALE_OFFSET).cast(), d_bits) };
            d_bits = unsafe { vld1_lane_u16::<3>(blocks[3].add(SCALE_OFFSET).cast(), d_bits) };
            let factors = vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(d_bits)), q8.d);
            sums = vaddq_f32(sums, vmulq_f32(factors, vcvtq_f32_s32(integers)));
        }
        unsafe { vst1q_f32(output.as_mut_ptr(), sums) };
    }

    /// Eight-row reference tile retained for direct A/B and future repacking.
    /// Q8 vectors are loaded once and reused across eight independent Q6 rows.
    #[target_feature(enable = "neon,dotprod,fp16")]
    #[allow(dead_code)]
    pub(super) unsafe fn dot_rows_8_q8_dotprod(
        matrix: &[u8],
        row_bytes: usize,
        activation: &[Q8KBlock],
        output: &mut [f32],
    ) {
        debug_assert_eq!(matrix.len(), 8 * row_bytes);
        debug_assert_eq!(output.len(), 8);
        debug_assert_eq!(row_bytes, activation.len() * BLOCK_BYTES);

        let mut sums_low = vdupq_n_f32(0.0);
        let mut sums_high = vdupq_n_f32(0.0);
        for (block_index, q8) in activation.iter().enumerate() {
            let block_offset = block_index * BLOCK_BYTES;
            let blocks = [
                unsafe { matrix.as_ptr().add(block_offset) },
                unsafe { matrix.as_ptr().add(row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(2 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(3 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(4 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(5 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(6 * row_bytes + block_offset) },
                unsafe { matrix.as_ptr().add(7 * row_bytes + block_offset) },
            ];
            // Reuse four groups of Q8 sums across all eight rows. The Q6
            // unsigned-code correction is applied inside each four-dot batch.
            let q8_bsums0 = unsafe { vld1q_s16(q8.bsums.as_ptr()) };
            let q8_bsums1 = unsafe { vld1q_s16(q8.bsums.as_ptr().add(8)) };
            let q8_bsums = [
                vmovl_s16(vget_low_s16(q8_bsums0)),
                vmovl_high_s16(q8_bsums0),
                vmovl_s16(vget_low_s16(q8_bsums1)),
                vmovl_high_s16(q8_bsums1),
            ];
            let mut accumulators = [vdupq_n_s32(0); 8];

            for half in 0..2 {
                let q8_offset = half * 128;
                // SAFETY: a Q8_K block contains 16 complete vectors.
                let q80 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset)) };
                let q81 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 16)) };
                let q82 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 32)) };
                let q83 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 48)) };
                let q84 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 64)) };
                let q85 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 80)) };
                let q86 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 96)) };
                let q87 = unsafe { vld1q_s8(q8.qs.as_ptr().add(q8_offset + 112)) };

                for row in 0..8 {
                    // SAFETY: each pointer addresses a complete Q6_K block;
                    // all eight Q8 vectors correspond to this half.
                    accumulators[row] = unsafe {
                        dot_q6_half_with_q8(
                            blocks[row],
                            half,
                            q80,
                            q81,
                            q82,
                            q83,
                            q84,
                            q85,
                            q86,
                            q87,
                            q8_bsums[half * 2],
                            q8_bsums[half * 2 + 1],
                            accumulators[row],
                        )
                    };
                }
            }

            let mut integers_low = vdupq_n_s32(0);
            let mut integers_high = vdupq_n_s32(0);
            integers_low = vsetq_lane_s32::<0>(vaddvq_s32(accumulators[0]), integers_low);
            integers_low = vsetq_lane_s32::<1>(vaddvq_s32(accumulators[1]), integers_low);
            integers_low = vsetq_lane_s32::<2>(vaddvq_s32(accumulators[2]), integers_low);
            integers_low = vsetq_lane_s32::<3>(vaddvq_s32(accumulators[3]), integers_low);
            integers_high = vsetq_lane_s32::<0>(vaddvq_s32(accumulators[4]), integers_high);
            integers_high = vsetq_lane_s32::<1>(vaddvq_s32(accumulators[5]), integers_high);
            integers_high = vsetq_lane_s32::<2>(vaddvq_s32(accumulators[6]), integers_high);
            integers_high = vsetq_lane_s32::<3>(vaddvq_s32(accumulators[7]), integers_high);

            // Gather the strided binary16 block scales into two vectors and
            // convert them with native FP16 instructions. The generic scalar
            // converter is intentionally retained for non-FP16 backends.
            let mut d_bits_low = vdup_n_u16(0);
            let mut d_bits_high = vdup_n_u16(0);
            d_bits_low =
                unsafe { vld1_lane_u16::<0>(blocks[0].add(SCALE_OFFSET).cast(), d_bits_low) };
            d_bits_low =
                unsafe { vld1_lane_u16::<1>(blocks[1].add(SCALE_OFFSET).cast(), d_bits_low) };
            d_bits_low =
                unsafe { vld1_lane_u16::<2>(blocks[2].add(SCALE_OFFSET).cast(), d_bits_low) };
            d_bits_low =
                unsafe { vld1_lane_u16::<3>(blocks[3].add(SCALE_OFFSET).cast(), d_bits_low) };
            d_bits_high =
                unsafe { vld1_lane_u16::<0>(blocks[4].add(SCALE_OFFSET).cast(), d_bits_high) };
            d_bits_high =
                unsafe { vld1_lane_u16::<1>(blocks[5].add(SCALE_OFFSET).cast(), d_bits_high) };
            d_bits_high =
                unsafe { vld1_lane_u16::<2>(blocks[6].add(SCALE_OFFSET).cast(), d_bits_high) };
            d_bits_high =
                unsafe { vld1_lane_u16::<3>(blocks[7].add(SCALE_OFFSET).cast(), d_bits_high) };
            let d_low = vcvt_f32_f16(vreinterpret_f16_u16(d_bits_low));
            let d_high = vcvt_f32_f16(vreinterpret_f16_u16(d_bits_high));
            let factors_low = vmulq_n_f32(d_low, q8.d);
            let factors_high = vmulq_n_f32(d_high, q8.d);
            sums_low = vaddq_f32(
                sums_low,
                vmulq_f32(factors_low, vcvtq_f32_s32(integers_low)),
            );
            sums_high = vaddq_f32(
                sums_high,
                vmulq_f32(factors_high, vcvtq_f32_s32(integers_high)),
            );
        }
        // SAFETY: the output tile has exactly eight writable elements.
        unsafe {
            vst1q_f32(output.as_mut_ptr(), sums_low);
            vst1q_f32(output.as_mut_ptr().add(4), sums_high);
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn dot_q6_half_with_q8(
        block: *const u8,
        half: usize,
        q80: int8x16_t,
        q81: int8x16_t,
        q82: int8x16_t,
        q83: int8x16_t,
        q84: int8x16_t,
        q85: int8x16_t,
        q86: int8x16_t,
        q87: int8x16_t,
        q8_bsums_low: int32x4_t,
        q8_bsums_high: int32x4_t,
        mut accumulator: int32x4_t,
    ) -> int32x4_t {
        let low_offset = half * 64;
        let high_offset = HIGH_OFFSET + half * 32;
        let scale_offset = SCALES_OFFSET + half * 8;
        let code_mask = vdupq_n_u8(0x3f);

        // SAFETY: offsets cover exactly one 128-value half of the block.
        let ql0 = unsafe { vld1q_u8(block.add(low_offset)) };
        let ql1 = unsafe { vld1q_u8(block.add(low_offset + 16)) };
        let ql2 = unsafe { vld1q_u8(block.add(low_offset + 32)) };
        let ql3 = unsafe { vld1q_u8(block.add(low_offset + 48)) };
        let qh0 = unsafe { vld1q_u8(block.add(high_offset)) };
        let qh1 = unsafe { vld1q_u8(block.add(high_offset + 16)) };
        let packed_scales = unsafe { vld1_s8(block.add(scale_offset).cast()) };
        let scales16 = vmovl_s8(packed_scales);
        let scales_low = vmovl_s16(vget_low_s16(scales16));
        let scales_high = vmovl_high_s16(scales16);

        let c0 = vandq_u8(unsafe { shift_left_insert_4(ql0, qh0) }, code_mask);
        let c1 = vandq_u8(unsafe { shift_left_insert_4(ql1, qh1) }, code_mask);
        let c2 = vandq_u8(
            unsafe { shift_left_insert_4(ql2, vshrq_n_u8::<2>(qh0)) },
            code_mask,
        );
        let c3 = vandq_u8(
            unsafe { shift_left_insert_4(ql3, vshrq_n_u8::<2>(qh1)) },
            code_mask,
        );

        let p0 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c0), q80) };
        let p1 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c1), q81) };
        let p2 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c2), q82) };
        let p3 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c3), q83) };
        let low_dots = unsafe { reduce_four_dots(p0, p1, p2, p3) };
        let low_corrected = vsubq_s32(low_dots, vshlq_n_s32::<5>(q8_bsums_low));
        accumulator = vmlaq_s32(accumulator, low_corrected, scales_low);

        let c4 = vandq_u8(unsafe { shift_right_insert_4(qh0, ql0) }, code_mask);
        let c5 = vandq_u8(unsafe { shift_right_insert_4(qh1, ql1) }, code_mask);
        let c6 = vandq_u8(
            unsafe { shift_right_insert_4(vshrq_n_u8::<2>(qh0), ql2) },
            code_mask,
        );
        let c7 = vandq_u8(
            unsafe { shift_right_insert_4(vshrq_n_u8::<2>(qh1), ql3) },
            code_mask,
        );
        let p4 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c4), q84) };
        let p5 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c5), q85) };
        let p6 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c6), q86) };
        let p7 = unsafe { dot_i8x16(vreinterpretq_s8_u8(c7), q87) };
        let high_dots = unsafe { reduce_four_dots(p4, p5, p6, p7) };
        let high_corrected = vsubq_s32(high_dots, vshlq_n_s32::<5>(q8_bsums_high));
        accumulator = vmlaq_s32(accumulator, high_corrected, scales_high);
        accumulator
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn q8_zero_point_sum(block: *const u8, q8: &Q8KBlock) -> i32 {
        // SAFETY: Q6 scales and Q8 bsums each hold exactly 16 values.
        let scales = unsafe { vld1q_s8(block.add(SCALES_OFFSET).cast()) };
        let sums0 = unsafe { vld1q_s16(q8.bsums.as_ptr()) };
        let sums1 = unsafe { vld1q_s16(q8.bsums.as_ptr().add(8)) };
        let scales0 = vmovl_s8(vget_low_s8(scales));
        let scales1 = vmovl_high_s8(scales);
        let products = vaddq_s32(
            vaddq_s32(
                vmull_s16(vget_low_s16(sums0), vget_low_s16(scales0)),
                vmull_high_s16(sums0, scales0),
            ),
            vaddq_s32(
                vmull_s16(vget_low_s16(sums1), vget_low_s16(scales1)),
                vmull_high_s16(sums1, scales1),
            ),
        );
        vaddvq_s32(products)
    }

    /// `vdotq_s32` is not stable in stdarch yet. This one-instruction wrapper
    /// uses stable inline assembly and is reachable only after dotprod runtime
    /// detection.
    #[target_feature(enable = "neon,dotprod")]
    #[inline]
    unsafe fn dot_i8x16(lhs: int8x16_t, rhs: int8x16_t) -> int32x4_t {
        let mut accumulator = vdupq_n_s32(0);
        // SAFETY: target_feature and the caller guarantee dotprod support;
        // operands and output are entirely register-local.
        unsafe {
            asm!(
                "sdot {acc:v}.4s, {lhs:v}.16b, {rhs:v}.16b",
                acc = inout(vreg) accumulator,
                lhs = in(vreg) lhs,
                rhs = in(vreg) rhs,
                options(pure, nomem, nostack)
            );
        }
        accumulator
    }

    /// Horizontally sum four independent SDOT result vectors into four lanes.
    /// The final pairwise add is forced because LLVM otherwise expands this
    /// exact operation into two unzips plus an add on aarch64.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn reduce_four_dots(
        dot0: int32x4_t,
        dot1: int32x4_t,
        dot2: int32x4_t,
        dot3: int32x4_t,
    ) -> int32x4_t {
        let pair01 = vpaddq_s32(dot0, dot1);
        let pair23 = vpaddq_s32(dot2, dot3);
        let result: int32x4_t;
        // SAFETY: all operands are register-local and ADDP has no side effects.
        unsafe {
            asm!(
                "addp {result:v}.4s, {pair01:v}.4s, {pair23:v}.4s",
                result = out(vreg) result,
                pair01 = in(vreg) pair01,
                pair23 = in(vreg) pair23,
                options(pure, nomem, nostack),
            );
        }
        result
    }

    /// Preserve the destination low nibble and insert the source low nibble
    /// into its high nibble. Callers retain only the six Q6 code bits.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn shift_left_insert_4(mut destination: uint8x16_t, source: uint8x16_t) -> uint8x16_t {
        unsafe {
            asm!(
                "sli {destination:v}.16b, {source:v}.16b, #4",
                destination = inout(vreg) destination,
                source = in(vreg) source,
                options(pure, nomem, nostack),
            );
        }
        destination
    }

    /// Preserve the destination high nibble and insert the source high nibble
    /// into its low nibble. Callers retain only the six Q6 code bits.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn shift_right_insert_4(mut destination: uint8x16_t, source: uint8x16_t) -> uint8x16_t {
        unsafe {
            asm!(
                "sri {destination:v}.16b, {source:v}.16b, #4",
                destination = inout(vreg) destination,
                source = in(vreg) source,
                options(pure, nomem, nostack),
            );
        }
        destination
    }

    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn load_q6_codes(
        block: &[u8],
        low_offset: usize,
        high_offset: usize,
        group: usize,
        index: usize,
        low_mask: uint8x16_t,
        high_mask: uint8x16_t,
    ) -> uint8x16_t {
        let group_low_offset = low_offset + (group & 1) * 32;
        // SAFETY: callers supply offsets within ql[0..128] and qh[128..192].
        let low = unsafe { vld1q_u8(block.as_ptr().add(group_low_offset + index)) };
        let high = unsafe { vld1q_u8(block.as_ptr().add(high_offset + index)) };
        let low_bits = if group < 2 {
            vandq_u8(low, low_mask)
        } else {
            vshrq_n_u8::<4>(low)
        };
        let high_bits = match group {
            0 => vandq_u8(high, high_mask),
            1 => vandq_u8(vshrq_n_u8::<2>(high), high_mask),
            2 => vandq_u8(vshrq_n_u8::<4>(high), high_mask),
            3 => vshrq_n_u8::<6>(high),
            _ => unreachable!("Q6_K group is in 0..4"),
        };
        vorrq_u8(low_bits, vshlq_n_u8::<4>(high_bits))
    }

    #[target_feature(enable = "neon")]
    unsafe fn accumulate_16(
        codes: uint8x16_t,
        input: *const f32,
        factor: f32,
        accumulators: &mut [float32x4_t; 4],
    ) {
        let signed = vreinterpretq_s8_u8(vsubq_u8(codes, vdupq_n_u8(32)));
        let q16_low = vmovl_s8(vget_low_s8(signed));
        let q16_high = vmovl_high_s8(signed);
        let q0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_low)));
        let q1 = vcvtq_f32_s32(vmovl_high_s16(q16_low));
        let q2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_high)));
        let q3 = vcvtq_f32_s32(vmovl_high_s16(q16_high));

        // SAFETY: the caller guarantees 16 readable f32 values.
        let x0 = unsafe { vld1q_f32(input) };
        let x1 = unsafe { vld1q_f32(input.add(4)) };
        let x2 = unsafe { vld1q_f32(input.add(8)) };
        let x3 = unsafe { vld1q_f32(input.add(12)) };

        accumulators[0] = vfmaq_f32(accumulators[0], vmulq_n_f32(q0, factor), x0);
        accumulators[1] = vfmaq_f32(accumulators[1], vmulq_n_f32(q1, factor), x1);
        accumulators[2] = vfmaq_f32(accumulators[2], vmulq_n_f32(q2, factor), x2);
        accumulators[3] = vfmaq_f32(accumulators[3], vmulq_n_f32(q3, factor), x3);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{f16_to_f32, BLOCK_BYTES, BLOCK_VALUES, HIGH_OFFSET, SCALES_OFFSET, SCALE_OFFSET};
    use std::arch::x86_64::*;

    /// The caller must have detected AVX2 and validated that `row` contains
    /// one full encoded block for every 256 values in `input`.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_row(row: &[u8], input: &[f32]) -> f32 {
        let mut accumulator_low = _mm256_setzero_ps();
        let mut accumulator_high = _mm256_setzero_ps();
        let low_mask = _mm_set1_epi8(0x0f);
        let high_mask = _mm_set1_epi8(0x03);

        for (block, input_block) in row
            .chunks_exact(BLOCK_BYTES)
            .zip(input.chunks_exact(BLOCK_VALUES))
        {
            let d = f16_to_f32(u16::from_le_bytes([
                block[SCALE_OFFSET],
                block[SCALE_OFFSET + 1],
            ]));

            for half in 0..2 {
                let column_base = half * 128;
                let low_offset = half * 64;
                let high_offset = HIGH_OFFSET + half * 32;
                let scale_offset = half * 8;

                for group in 0..4 {
                    let group_low_offset = low_offset + (group & 1) * 32;
                    for subblock in 0..2 {
                        let index = subblock * 16;
                        // SAFETY: fixed offsets cover ql[0..128] and
                        // qh[128..192] in a validated 210-byte block.
                        let low = unsafe {
                            _mm_loadu_si128(block.as_ptr().add(group_low_offset + index).cast())
                        };
                        let high = unsafe {
                            _mm_loadu_si128(block.as_ptr().add(high_offset + index).cast())
                        };

                        let low_bits = if group < 2 {
                            _mm_and_si128(low, low_mask)
                        } else {
                            _mm_and_si128(_mm_srli_epi16::<4>(low), low_mask)
                        };
                        let high_bits = match group {
                            0 => _mm_and_si128(high, high_mask),
                            1 => _mm_and_si128(_mm_srli_epi16::<2>(high), high_mask),
                            2 => _mm_and_si128(_mm_srli_epi16::<4>(high), high_mask),
                            3 => _mm_and_si128(_mm_srli_epi16::<6>(high), high_mask),
                            _ => unreachable!("Q6_K group is in 0..4"),
                        };
                        let codes = _mm_or_si128(low_bits, _mm_slli_epi16::<4>(high_bits));
                        let signed = _mm_sub_epi8(codes, _mm_set1_epi8(32));
                        let q_low = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(signed));
                        let q_high =
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(signed)));
                        let factor = _mm256_set1_ps(
                            d * block[SCALES_OFFSET + scale_offset + group * 2 + subblock] as i8
                                as f32,
                        );
                        let column = column_base + group * 32 + index;

                        // SAFETY: `column..column + 16` is inside the current
                        // validated 256-value input block.
                        let x_low = unsafe { _mm256_loadu_ps(input_block.as_ptr().add(column)) };
                        let x_high =
                            unsafe { _mm256_loadu_ps(input_block.as_ptr().add(column + 8)) };
                        accumulator_low = _mm256_add_ps(
                            accumulator_low,
                            _mm256_mul_ps(_mm256_mul_ps(q_low, factor), x_low),
                        );
                        accumulator_high = _mm256_add_ps(
                            accumulator_high,
                            _mm256_mul_ps(_mm256_mul_ps(q_high, factor), x_high),
                        );
                    }
                }
            }
        }

        let mut lanes = [0.0f32; 8];
        // SAFETY: `lanes` has space for one complete AVX register.
        unsafe {
            _mm256_storeu_ps(
                lanes.as_mut_ptr(),
                _mm256_add_ps(accumulator_low, accumulator_high),
            )
        };
        lanes.into_iter().sum()
    }
}

/// Visit decoded values in logical column order. The caller has already
/// established that `block.len() == BLOCK_BYTES`.
#[inline]
fn decode_values(mut block: &[u8], mut visit: impl FnMut(usize, f32)) {
    // Slicing to the exact size lets bounds-check elimination see all fixed
    // offsets below while retaining a safe public API.
    block = &block[..BLOCK_BYTES];
    let d = f16_to_f32(u16::from_le_bytes([
        block[SCALE_OFFSET],
        block[SCALE_OFFSET + 1],
    ]));

    for half in 0..2 {
        let column_base = half * 128;
        let low_offset = half * 64;
        let high_offset = HIGH_OFFSET + half * 32;
        let scale_offset = half * 8;

        for group in 0..4 {
            for index in 0..32 {
                let code = q6_code(block, low_offset, high_offset, group, index) as i32 - 32;
                let scale = block[SCALES_OFFSET + scale_offset + group * 2 + index / 16] as i8;
                let value = d * scale as f32 * code as f32;
                visit(column_base + group * 32 + index, value);
            }
        }
    }
}

#[inline(always)]
fn q6_code(block: &[u8], low_offset: usize, high_offset: usize, group: usize, index: usize) -> u8 {
    let high = block[high_offset + index];
    match group {
        0 => (block[low_offset + index] & 0x0f) | ((high & 0x03) << 4),
        1 => (block[low_offset + 32 + index] & 0x0f) | (((high >> 2) & 0x03) << 4),
        2 => (block[low_offset + index] >> 4) | (((high >> 4) & 0x03) << 4),
        3 => (block[low_offset + 32 + index] >> 4) | (((high >> 6) & 0x03) << 4),
        _ => unreachable!("Q6_K group is in 0..4"),
    }
}

/// Convert IEEE-754 binary16 bits to binary32 without an external dependency.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut normalized = mantissa;
            let mut unbiased_exponent = -14i32;
            while normalized & 0x0400 == 0 {
                normalized <<= 1;
                unbiased_exponent -= 1;
            }
            sign | (((unbiased_exponent + 127) as u32) << 23) | ((normalized & 0x03ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | (u32::from(exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_block(codes: &[u8; BLOCK_VALUES], scales: &[i8; 16], d: u16) -> [u8; BLOCK_BYTES] {
        let mut block = [0u8; BLOCK_BYTES];
        for half in 0..2 {
            let column_base = half * 128;
            let low_offset = half * 64;
            let high_offset = HIGH_OFFSET + half * 32;
            for index in 0..32 {
                let q1 = codes[column_base + index] & 63;
                let q2 = codes[column_base + 32 + index] & 63;
                let q3 = codes[column_base + 64 + index] & 63;
                let q4 = codes[column_base + 96 + index] & 63;

                block[low_offset + index] = (q1 & 15) | ((q3 & 15) << 4);
                block[low_offset + 32 + index] = (q2 & 15) | ((q4 & 15) << 4);
                block[high_offset + index] =
                    (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6);
            }
        }
        for (destination, scale) in block[SCALES_OFFSET..SCALE_OFFSET].iter_mut().zip(scales) {
            *destination = *scale as u8;
        }
        block[SCALE_OFFSET..].copy_from_slice(&d.to_le_bytes());
        block
    }

    /// Deliberately indexed by logical output position rather than mirroring
    /// the production decoder's half/group loops.
    fn reference_decode(block: &[u8; BLOCK_BYTES]) -> [f32; BLOCK_VALUES] {
        let mut output = [0.0; BLOCK_VALUES];
        let d = f16_to_f32(u16::from_le_bytes([
            block[SCALE_OFFSET],
            block[SCALE_OFFSET + 1],
        ]));
        for (column, output_value) in output.iter_mut().enumerate() {
            let half = column / 128;
            let within_half = column % 128;
            let group = within_half / 32;
            let index = within_half % 32;
            let low_offset = half * 64;
            let high = block[HIGH_OFFSET + half * 32 + index];
            let code = match group {
                0 => (block[low_offset + index] & 15) | ((high & 3) << 4),
                1 => (block[low_offset + 32 + index] & 15) | (((high >> 2) & 3) << 4),
                2 => (block[low_offset + index] >> 4) | (((high >> 4) & 3) << 4),
                3 => (block[low_offset + 32 + index] >> 4) | (((high >> 6) & 3) << 4),
                _ => unreachable!(),
            };
            let scale = block[SCALES_OFFSET + column / 16] as i8;
            *output_value = d * scale as f32 * (i32::from(code) - 32) as f32;
        }
        output
    }

    fn next_random(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state
    }

    fn assert_close(actual: f32, expected: f32) {
        let tolerance = 2.0e-5 * expected.abs().max(1.0);
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual:?}, expected={expected:?}, tolerance={tolerance:?}"
        );
    }

    fn assert_simd_close(actual: f32, scalar: f32) {
        const ABSOLUTE_TOLERANCE: f32 = 2.0e-3;
        const RELATIVE_TOLERANCE: f32 = 5.0e-5;
        let tolerance = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * scalar.abs();
        assert!(
            (actual - scalar).abs() <= tolerance,
            "SIMD={actual:?}, scalar={scalar:?}, abs_tolerance={ABSOLUTE_TOLERANCE:?}, \
             rel_tolerance={RELATIVE_TOLERANCE:?}, effective_tolerance={tolerance:?}"
        );
    }

    fn assert_q8_simd_close(actual: f32, scalar: f32) {
        const ABSOLUTE_TOLERANCE: f32 = 5.0e-2;
        const RELATIVE_TOLERANCE: f32 = 5.0e-5;
        let tolerance = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * scalar.abs();
        assert!(
            (actual - scalar).abs() <= tolerance,
            "Q8 SIMD={actual:?}, scalar={scalar:?}, abs_tolerance={ABSOLUTE_TOLERANCE:?}, \
             rel_tolerance={RELATIVE_TOLERANCE:?}, effective_tolerance={tolerance:?}"
        );
    }

    fn unpack_q6_k_x8(packed: &[u8], rows: usize, columns: usize, interleave: usize) -> Vec<u8> {
        const ROWS_PER_GROUP: usize = 8;
        const PACKED_SCALES_OFFSET: usize = 16;
        const PACKED_LOW_OFFSET: usize = PACKED_SCALES_OFFSET + 16 * ROWS_PER_GROUP;
        const PACKED_HIGH_OFFSET: usize = PACKED_LOW_OFFSET + LOW_BYTES * ROWS_PER_GROUP;
        const PACKED_BLOCK_BYTES: usize = BLOCK_BYTES * ROWS_PER_GROUP;

        let blocks_per_row = columns / BLOCK_VALUES;
        let row_bytes = blocks_per_row * BLOCK_BYTES;
        assert_eq!(packed.len(), rows * row_bytes);
        let group_bytes = ROWS_PER_GROUP * row_bytes;
        let mut row_major = vec![0u8; packed.len()];
        for (group_index, group) in packed.chunks_exact(group_bytes).enumerate() {
            for block_index in 0..blocks_per_row {
                let packed_block = &group
                    [block_index * PACKED_BLOCK_BYTES..(block_index + 1) * PACKED_BLOCK_BYTES];
                for row in 0..ROWS_PER_GROUP {
                    let destination_offset =
                        group_index * group_bytes + row * row_bytes + block_index * BLOCK_BYTES;
                    let destination =
                        &mut row_major[destination_offset..destination_offset + BLOCK_BYTES];
                    destination[SCALE_OFFSET..SCALE_OFFSET + 2]
                        .copy_from_slice(&packed_block[row * 2..row * 2 + 2]);
                    for scale in 0..16 {
                        destination[SCALES_OFFSET + scale] =
                            packed_block[PACKED_SCALES_OFFSET + scale * ROWS_PER_GROUP + row];
                    }
                    for source_offset in (0..LOW_BYTES).step_by(interleave) {
                        let chunk = source_offset / interleave;
                        let packed_offset =
                            PACKED_LOW_OFFSET + (chunk * ROWS_PER_GROUP + row) * interleave;
                        destination[source_offset..source_offset + interleave].copy_from_slice(
                            &packed_block[packed_offset..packed_offset + interleave],
                        );
                    }
                    for source_offset in (0..(SCALES_OFFSET - HIGH_OFFSET)).step_by(interleave) {
                        let chunk = source_offset / interleave;
                        let packed_offset =
                            PACKED_HIGH_OFFSET + (chunk * ROWS_PER_GROUP + row) * interleave;
                        destination
                            [HIGH_OFFSET + source_offset..HIGH_OFFSET + source_offset + interleave]
                            .copy_from_slice(
                                &packed_block[packed_offset..packed_offset + interleave],
                            );
                    }
                }
            }
        }
        row_major
    }

    fn random_row(blocks: usize, state: &mut u64) -> (Vec<u8>, Vec<f32>) {
        let mut row = Vec::with_capacity(blocks * BLOCK_BYTES);
        let mut input = Vec::with_capacity(blocks * BLOCK_VALUES);
        for block_index in 0..blocks {
            let mut codes = [0u8; BLOCK_VALUES];
            let mut scales = [0i8; 16];
            for code in &mut codes {
                *code = (next_random(state) & 63) as u8;
            }
            for scale in &mut scales {
                *scale = ((next_random(state) % 63) as i8) - 31;
            }
            let d = [0x3000, 0x3400, 0x3800, 0x3c00][block_index & 3];
            row.extend_from_slice(&pack_block(&codes, &scales, d));
            input.extend((0..BLOCK_VALUES).map(|_| {
                let bits = (next_random(state) >> 40) as i32 - 8_388_608;
                bits as f32 / 8_388_608.0
            }));
        }
        (row, input)
    }

    /// Uses the standard `round_ties_even` operation instead of the bit trick
    /// in production, providing an independent quantizer reference.
    fn reference_quantize_q8(input: &[f32]) -> Vec<Q8KBlock> {
        input
            .chunks_exact(BLOCK_VALUES)
            .map(|values| {
                let mut max = 0.0f32;
                let mut amax = 0.0f32;
                for &value in values {
                    if value.abs() > amax {
                        amax = value.abs();
                        max = value;
                    }
                }
                if amax == 0.0 {
                    return Q8KBlock::default();
                }
                let inverse_scale = -127.0 / max;
                let mut block = Q8KBlock {
                    d: 1.0 / inverse_scale,
                    ..Q8KBlock::default()
                };
                for (quant, &value) in block.qs.iter_mut().zip(values) {
                    *quant = ((inverse_scale * value).round_ties_even() as i32).min(127) as i8;
                }
                for (sum, quants) in block.bsums.iter_mut().zip(block.qs.chunks_exact(16)) {
                    *sum = quants.iter().map(|&quant| i16::from(quant)).sum();
                }
                block
            })
            .collect()
    }

    #[test]
    fn deterministic_layout_decodes_all_codes_and_signed_scales() {
        let mut codes = [0u8; BLOCK_VALUES];
        for (index, code) in codes.iter_mut().enumerate() {
            *code = (index % 64) as u8;
        }
        let scales = [-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
        let block = pack_block(&codes, &scales, 0x3c00); // d = 1
        let decoded = decode_block(&block).unwrap();

        for column in 0..BLOCK_VALUES {
            let expected = scales[column / 16] as f32 * (i32::from(codes[column]) - 32) as f32;
            assert_eq!(decoded[column], expected, "column {column}");
        }
    }

    #[test]
    fn q8_k_layout_and_golden_ties_match_llama_cpp() {
        assert_eq!(std::mem::size_of::<Q8KBlock>(), Q8_K_BLOCK_BYTES);
        assert_eq!(std::mem::align_of::<Q8KBlock>(), 4);
        assert_eq!(std::mem::offset_of!(Q8KBlock, d), 0);
        assert_eq!(std::mem::offset_of!(Q8KBlock, qs), 4);
        assert_eq!(std::mem::offset_of!(Q8KBlock, bsums), 260);

        let mut input = [0.0f32; BLOCK_VALUES];
        input[0] = 1.0;
        input[1] = 0.5; // -63.5 -> -64 (ties-to-even)
        input[2] = -0.5; //  63.5 ->  64 (ties-to-even)
        input[3] = 1.0 / 127.0;
        let block = quantize_q8_k(&input).unwrap().remove(0);

        assert_eq!(block.d.to_bits(), (-1.0f32 / 127.0).to_bits());
        assert_eq!(&block.qs[..4], &[-127, -64, 64, -1]);
        assert!(block.qs[4..].iter().all(|&value| value == 0));
        assert_eq!(block.bsums[0], -128);
        assert!(block.bsums[1..].iter().all(|&value| value == 0));
    }

    #[test]
    fn q8_k_random_quantization_matches_independent_reference_bit_exactly() {
        let mut state = 0xa409_3822_299f_31d0;
        for case in 0..64 {
            let mut input = vec![0.0f32; 3 * BLOCK_VALUES];
            if case % 11 != 0 {
                for value in &mut input {
                    let signed = (next_random(&mut state) >> 40) as i32 - 8_388_608;
                    *value = signed as f32 / 131_072.0;
                }
            }
            assert_eq!(
                quantize_q8_k(&input).unwrap(),
                reference_quantize_q8(&input)
            );
        }
    }

    #[test]
    fn q6_q8_integer_dot_has_exact_zero_point_correction() {
        let mut codes = [0u8; BLOCK_VALUES];
        for (index, code) in codes.iter_mut().enumerate() {
            *code = (index % 64) as u8;
        }
        let scales = [-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8];
        let row = pack_block(&codes, &scales, 0x3c00); // Q6 d = 1
        let mut input = [0.0f32; BLOCK_VALUES];
        input[0] = -127.0; // first signed maximum => Q8 d = 1
        for (index, value) in input.iter_mut().enumerate().skip(1) {
            *value = (index as i32 % 127 - 63) as f32;
        }
        let q8 = quantize_q8_k(&input).unwrap();
        assert_eq!(q8[0].d, 1.0);
        assert_eq!(q8[0].qs[0], -127);

        let expected: i32 = (0..BLOCK_VALUES)
            .map(|column| {
                i32::from(scales[column / 16])
                    * (i32::from(codes[column]) - 32)
                    * i32::from(q8[0].qs[column])
            })
            .sum();
        assert_eq!(dot_row_q8_scalar(&row, &q8), expected as f32);
        assert_eq!(dot_row_q8_k(&row, &q8).unwrap(), expected as f32);
    }

    #[test]
    fn random_blocks_match_independently_indexed_reference() {
        let finite_half_scales = [
            0x0001, 0x0200, 0x1400, 0x2e66, 0x3555, 0x3c00, 0x4000, 0x57ff, 0xbc00,
        ];
        let mut state = 0x51a7_8d32_0bad_f00d;
        for case in 0..128 {
            let mut codes = [0u8; BLOCK_VALUES];
            let mut scales = [0i8; 16];
            for code in &mut codes {
                *code = (next_random(&mut state) & 63) as u8;
            }
            for scale in &mut scales {
                *scale = next_random(&mut state) as i8;
            }
            let d = finite_half_scales[case % finite_half_scales.len()];
            let block = pack_block(&codes, &scales, d);
            let actual = decode_block(&block).unwrap();
            let expected = reference_decode(&block);
            assert_eq!(actual, expected, "random block case {case}");
        }
    }

    #[test]
    fn direct_row_dot_matches_reference_without_decoded_row() {
        let mut state = 0xd07f_00d5_cafe_babe;
        let mut row = Vec::new();
        let mut input = Vec::new();
        let mut expected = 0.0f32;

        for block_index in 0..3 {
            let mut codes = [0u8; BLOCK_VALUES];
            let mut scales = [0i8; 16];
            for code in &mut codes {
                *code = (next_random(&mut state) & 63) as u8;
            }
            for scale in &mut scales {
                *scale = ((next_random(&mut state) % 31) as i8) - 15;
            }
            let block = pack_block(&codes, &scales, 0x3400 + block_index as u16 * 0x0200);
            let decoded = reference_decode(&block);
            for value in decoded {
                let x = ((next_random(&mut state) >> 40) as i32 - 8_388_608) as f32 / 8_388_608.0;
                expected += value * x;
                input.push(x);
            }
            row.extend_from_slice(&block);
        }

        assert_close(dot_row(&row, &input).unwrap(), expected);
    }

    #[test]
    fn available_simd_dot_matches_scalar_oracle_with_explicit_tolerance() {
        let mut state = 0x243f_6a88_85a3_08d3;
        for blocks in 1..=12 {
            let (row, input) = random_row(blocks, &mut state);
            let scalar = dot_row_scalar(&row, &input);

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                assert_eq!(selected_backend(), Backend::Neon);
                // SAFETY: this branch is guarded by runtime NEON detection;
                // `random_row` creates matching complete block slices.
                let simd = unsafe { neon::dot_row(&row, &input) };
                assert_simd_close(simd, scalar);
                assert_simd_close(dot_row(&row, &input).unwrap(), scalar);
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                assert_eq!(selected_backend(), Backend::Avx2);
                // SAFETY: this branch is guarded by runtime AVX2 detection;
                // `random_row` creates matching complete block slices.
                let simd = unsafe { avx2::dot_row(&row, &input) };
                assert_simd_close(simd, scalar);
                assert_simd_close(dot_row(&row, &input).unwrap(), scalar);
            }

            if selected_backend() == Backend::Scalar {
                assert_eq!(dot_row(&row, &input).unwrap(), scalar);
            }
        }
    }

    #[test]
    fn available_neon_q8_dot_matches_llama_scalar_oracle() {
        let mut state = 0x082e_fa98_ec4e_6c89;
        for blocks in 1..=12 {
            let (row, input) = random_row(blocks, &mut state);
            let activation = quantize_q8_k(&input).unwrap();
            let scalar = dot_row_q8_scalar(&row, &activation);

            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: runtime NEON detection and matching complete blocks.
                let base_neon = unsafe { neon::dot_row_q8(&row, &activation) };
                assert_q8_simd_close(base_neon, scalar);

                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: runtime dotprod detection and validated blocks.
                    let dotprod = unsafe { neon::dot_row_q8_dotprod(&row, &activation) };
                    assert_q8_simd_close(dotprod, scalar);
                    assert_eq!(dotprod, base_neon, "integer NEON paths must agree");
                }
                assert_q8_simd_close(dot_row_q8_k(&row, &activation).unwrap(), scalar);
            }

            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(dot_row_q8_k(&row, &activation).unwrap(), scalar);
        }
    }

    #[test]
    fn direct_matvec_matches_reference_for_multiple_rows_and_blocks() {
        let rows = 5;
        let columns = 2 * BLOCK_VALUES;
        let mut state = 0x6a09_e667_f3bc_c909;
        let input: Vec<f32> = (0..columns)
            .map(|_| ((next_random(&mut state) >> 48) as i16 as f32) / 32_768.0)
            .collect();
        let mut matrix = Vec::new();
        let mut expected = vec![0.0f32; rows];

        for expected_row in &mut expected {
            for block_index in 0..columns / BLOCK_VALUES {
                let mut codes = [0u8; BLOCK_VALUES];
                let mut scales = [0i8; 16];
                for code in &mut codes {
                    *code = (next_random(&mut state) & 63) as u8;
                }
                for scale in &mut scales {
                    *scale = ((next_random(&mut state) % 41) as i8) - 20;
                }
                let block = pack_block(&codes, &scales, 0x3800);
                let decoded = reference_decode(&block);
                for column in 0..BLOCK_VALUES {
                    *expected_row += decoded[column] * input[block_index * BLOCK_VALUES + column];
                }
                matrix.extend_from_slice(&block);
            }
        }

        let actual = matvec(&matrix, rows, columns, &input).unwrap();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert_close(actual, expected);
        }

        let mut into = vec![f32::NAN; rows];
        matvec_into(&matrix, rows, columns, &input, &mut into).unwrap();
        for (actual, expected) in into
            .into_iter()
            .zip(matvec(&matrix, rows, columns, &input).unwrap())
        {
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn q6_x8_repack_is_lossless_and_same_size() {
        let rows = 16;
        let columns = 3 * BLOCK_VALUES;
        let mut state = 0x8d12_6774_1c98_2e5b;
        let mut matrix = Vec::with_capacity(rows * 3 * BLOCK_BYTES);
        for _ in 0..rows {
            let (row, _) = random_row(3, &mut state);
            matrix.extend_from_slice(&row);
        }
        let original = matrix;
        for interleave in [4, 8] {
            let mut repacked = original.clone();
            repack_q6_k_x8_in_place(&mut repacked, rows, columns, interleave).unwrap();
            assert_eq!(repacked.len(), original.len());
            assert_eq!(
                unpack_q6_k_x8(&repacked, rows, columns, interleave),
                original
            );
        }
    }

    #[test]
    fn q6_x8_repack_rejects_partial_row_group_without_mutation() {
        let rows = 9;
        let columns = BLOCK_VALUES;
        let mut matrix = vec![0x5au8; rows * BLOCK_BYTES];
        let original = matrix.clone();
        assert_eq!(
            repack_q6_k_x8_in_place(&mut matrix, rows, columns, 8),
            Err(Q6Error::RowsNotX8Aligned { rows })
        );
        assert_eq!(matrix, original);

        let mut aligned = vec![0u8; 8 * BLOCK_BYTES];
        assert_eq!(
            repack_q6_k_x8_in_place(&mut aligned, 8, columns, 16),
            Err(Q6Error::InvalidX8Interleave { interleave: 16 })
        );
    }

    #[test]
    fn parallel_dispatched_matvec_matches_scalar_rows() {
        let rows = 9;
        let blocks = 4;
        let columns = blocks * BLOCK_VALUES;
        let mut state = 0x1319_8a2e_0370_7344;
        let (_, input) = random_row(blocks, &mut state);
        let mut matrix = Vec::with_capacity(rows * blocks * BLOCK_BYTES);
        let mut scalar = Vec::with_capacity(rows);

        for _ in 0..rows {
            let (row, _) = random_row(blocks, &mut state);
            scalar.push(dot_row_scalar(&row, &input));
            matrix.extend_from_slice(&row);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let dispatched = pool
            .install(|| matvec(&matrix, rows, columns, &input))
            .unwrap();
        for (simd, scalar) in dispatched.into_iter().zip(scalar) {
            assert_simd_close(simd, scalar);
        }
    }

    #[test]
    fn fast_q8_matvec_reuses_activation_and_matches_scalar_rows() {
        let rows = 9;
        let blocks = 5;
        let columns = blocks * BLOCK_VALUES;
        let mut state = 0x4528_21e6_38d0_1377;
        let (_, input) = random_row(blocks, &mut state);
        let activation = quantize_q8_k(&input).unwrap();
        let mut matrix = Vec::with_capacity(rows * blocks * BLOCK_BYTES);
        let mut scalar = Vec::with_capacity(rows);
        for _ in 0..rows {
            let (row, _) = random_row(blocks, &mut state);
            scalar.push(dot_row_q8_scalar(&row, &activation));
            matrix.extend_from_slice(&row);
        }

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let dispatched = pool
            .install(|| matvec_q8_k(&matrix, rows, columns, &activation))
            .unwrap();
        let from_f32 = pool
            .install(|| matvec_q8_k_from_f32(&matrix, rows, columns, &input))
            .unwrap();
        let serial = matvec_q8_k_serial(&matrix, rows, columns, &activation).unwrap();
        for (((dispatched, from_f32), serial), scalar) in
            dispatched.into_iter().zip(from_f32).zip(serial).zip(scalar)
        {
            assert_q8_simd_close(dispatched, scalar);
            assert_eq!(dispatched, from_f32);
            assert_eq!(dispatched, serial);
        }

        let mut into = vec![f32::NAN; rows];
        matvec_q8_k_into(&matrix, rows, columns, &activation, &mut into).unwrap();
        for (actual, expected) in into
            .into_iter()
            .zip(matvec_q8_k(&matrix, rows, columns, &activation).unwrap())
        {
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn invalid_block_and_row_dimensions_are_rejected() {
        let mut decoded = [0.0; BLOCK_VALUES];
        assert_eq!(
            decode_block_into(&[0; BLOCK_BYTES - 1], &mut decoded),
            Err(Q6Error::InvalidLength {
                what: "Q6_K block",
                expected: BLOCK_BYTES,
                actual: BLOCK_BYTES - 1,
            })
        );
        assert!(matches!(
            decode_block_into(&[0; BLOCK_BYTES], &mut decoded[..BLOCK_VALUES - 1]),
            Err(Q6Error::InvalidLength {
                what: "decoded block output",
                ..
            })
        ));
        assert_eq!(
            dot_row(&[0; BLOCK_BYTES], &[0.0; BLOCK_VALUES - 1]),
            Err(Q6Error::ColumnsNotBlockAligned {
                columns: BLOCK_VALUES - 1
            })
        );
        assert!(matches!(
            dot_row(&[0; BLOCK_BYTES - 1], &[0.0; BLOCK_VALUES]),
            Err(Q6Error::InvalidLength {
                what: "encoded Q6_K row",
                ..
            })
        ));
    }

    #[test]
    fn invalid_matvec_dimensions_are_rejected() {
        let block = [0u8; BLOCK_BYTES];
        let input = [0.0f32; BLOCK_VALUES];

        assert_eq!(
            matvec(&[], 0, BLOCK_VALUES, &input),
            Err(Q6Error::ZeroDimension {
                rows: 0,
                columns: BLOCK_VALUES
            })
        );
        assert_eq!(
            matvec(&block, 1, BLOCK_VALUES - 1, &input[..BLOCK_VALUES - 1]),
            Err(Q6Error::ColumnsNotBlockAligned {
                columns: BLOCK_VALUES - 1
            })
        );
        assert!(matches!(
            matvec(&block, 1, BLOCK_VALUES, &input[..BLOCK_VALUES - 1]),
            Err(Q6Error::InvalidLength {
                what: "matvec input",
                ..
            })
        ));
        assert!(matches!(
            matvec(&block[..BLOCK_BYTES - 1], 1, BLOCK_VALUES, &input),
            Err(Q6Error::InvalidLength {
                what: "encoded Q6_K matrix",
                ..
            })
        ));
        let mut output = [0.0; 2];
        assert!(matches!(
            matvec_into(&block, 1, BLOCK_VALUES, &input, &mut output),
            Err(Q6Error::InvalidLength {
                what: "matvec output",
                ..
            })
        ));
        assert_eq!(
            matvec(&[], usize::MAX, BLOCK_VALUES, &input),
            Err(Q6Error::DimensionOverflow)
        );
    }

    #[test]
    fn invalid_q8_quantization_and_matvec_inputs_are_rejected() {
        let block = [0u8; BLOCK_BYTES];
        let input = [0.0f32; BLOCK_VALUES];
        assert!(matches!(
            quantize_q8_k(&input[..BLOCK_VALUES - 1]),
            Err(Q6Error::ColumnsNotBlockAligned { .. })
        ));

        let mut output = vec![Q8KBlock::default(); 2];
        assert!(matches!(
            quantize_q8_k_into(&input, &mut output),
            Err(Q6Error::InvalidLength {
                what: "Q8_K activation output",
                ..
            })
        ));
        output[0].d = 123.0;
        let mut non_finite = input;
        non_finite[73] = f32::NAN;
        assert_eq!(
            quantize_q8_k_into(&non_finite, &mut output[..1]),
            Err(Q6Error::NonFiniteActivation { index: 73 })
        );
        assert_eq!(
            output[0].d, 123.0,
            "error must not partially overwrite output"
        );

        assert!(matches!(
            dot_row_q8_k(&block, &[]),
            Err(Q6Error::ZeroDimension { .. })
        ));
        assert!(matches!(
            matvec_q8_k(&block, 1, BLOCK_VALUES * 2, &[Q8KBlock::default()]),
            Err(Q6Error::InvalidLength {
                what: "Q8_K activation blocks",
                ..
            })
        ));
        assert!(matches!(
            matvec_q8_k(
                &block[..BLOCK_BYTES - 1],
                1,
                BLOCK_VALUES,
                &[Q8KBlock::default()]
            ),
            Err(Q6Error::InvalidLength {
                what: "encoded Q6_K matrix",
                ..
            })
        ));
    }

    #[test]
    #[ignore = "release-mode microbenchmark; run with --ignored --nocapture"]
    fn benchmark_q8_k_matvec_against_f32_activation_path() {
        use std::hint::black_box;
        use std::time::Instant;

        const ROWS: usize = 512;
        const COLUMNS: usize = 4096;
        const BLOCKS: usize = COLUMNS / BLOCK_VALUES;
        const ITERATIONS: u32 = 40;

        let mut state = 0xbe54_66cf_34e9_0c6c;
        let (_, input) = random_row(BLOCKS, &mut state);
        let activation = quantize_q8_k(&input).unwrap();
        let mut matrix = Vec::with_capacity(ROWS * BLOCKS * BLOCK_BYTES);
        for _ in 0..ROWS {
            let (row, _) = random_row(BLOCKS, &mut state);
            matrix.extend_from_slice(&row);
        }
        let mut q8_output = vec![0.0; ROWS];
        let mut f32_output = vec![0.0; ROWS];
        let mut quantized_scratch = vec![Q8KBlock::default(); BLOCKS];

        matvec_q8_k_into(&matrix, ROWS, COLUMNS, &activation, &mut q8_output).unwrap();
        matvec_into(&matrix, ROWS, COLUMNS, &input, &mut f32_output).unwrap();

        let started = Instant::now();
        for _ in 0..ITERATIONS {
            matvec_q8_k_into(
                black_box(&matrix),
                ROWS,
                COLUMNS,
                black_box(&activation),
                black_box(&mut q8_output),
            )
            .unwrap();
        }
        let q8_elapsed = started.elapsed();

        let started = Instant::now();
        for _ in 0..ITERATIONS {
            matvec_into(
                black_box(&matrix),
                ROWS,
                COLUMNS,
                black_box(&input),
                black_box(&mut f32_output),
            )
            .unwrap();
        }
        let f32_elapsed = started.elapsed();

        let quantize_iterations = ITERATIONS * 10;
        let started = Instant::now();
        for _ in 0..quantize_iterations {
            quantize_q8_k_into(black_box(&input), black_box(&mut quantized_scratch)).unwrap();
        }
        let quantize_elapsed = started.elapsed();

        let q8_us = q8_elapsed.as_secs_f64() * 1e6 / f64::from(ITERATIONS);
        let f32_us = f32_elapsed.as_secs_f64() * 1e6 / f64::from(ITERATIONS);
        let quantize_us = quantize_elapsed.as_secs_f64() * 1e6 / f64::from(quantize_iterations);
        eprintln!(
            "Q6_K matvec {ROWS}x{COLUMNS}: Q8_K={q8_us:.1} us, f32={f32_us:.1} us, \
             kernel speedup={:.2}x, Q8 quantize={quantize_us:.1} us",
            f32_us / q8_us,
        );
        black_box((&q8_output, &f32_output));
    }

    #[test]
    fn half_conversion_covers_zero_subnormal_normal_and_special_values() {
        assert_eq!(f16_to_f32(0x0000).to_bits(), 0.0f32.to_bits());
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0.0f32).to_bits());
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
    }
}
