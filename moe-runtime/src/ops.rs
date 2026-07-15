//! Numerically simple single-token operators used by the phase-3 decoder.
//!
//! These operators deliberately keep the Qwen3-MoE layout explicit.  In
//! particular, Qwen3 uses 128-wide Q/K heads even though `hidden / n_head`
//! is 64, per-head RMS normalization, and NeoX (split-half) RoPE.

use std::fmt;

use rayon::prelude::*;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpsError {
    InvalidShape(&'static str),
    EmptyInput(&'static str),
}

impl fmt::Display for OpsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(name) => write!(formatter, "invalid shape for {name}"),
            Self::EmptyInput(name) => write!(formatter, "empty input for {name}"),
        }
    }
}

impl std::error::Error for OpsError {}

pub fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Result<Vec<f32>, OpsError> {
    if input.is_empty() {
        return Err(OpsError::EmptyInput("rms_norm"));
    }
    if input.len() != weight.len() {
        return Err(OpsError::InvalidShape("rms_norm"));
    }
    // ggml accumulates the already-rounded f32 products in `ggml_float`
    // (double) and only then rounds the mean back to f32.
    let sum_square = input
        .iter()
        .map(|value| f64::from(*value * *value))
        .sum::<f64>();
    let mean_square = (sum_square / input.len() as f64) as f32;
    let inverse = (mean_square + epsilon).sqrt().recip();
    Ok(input
        .iter()
        .zip(weight)
        .map(|(value, scale)| value * inverse * scale)
        .collect())
}

/// Apply the same RMS scale vector independently to every attention head.
pub fn rms_norm_heads_in_place(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<(), OpsError> {
    if heads == 0 || head_dim == 0 || values.len() != heads * head_dim || weight.len() != head_dim {
        return Err(OpsError::InvalidShape("rms_norm_heads"));
    }
    for head in values.chunks_exact_mut(head_dim) {
        let sum_square = head
            .iter()
            .map(|value| f64::from(*value * *value))
            .sum::<f64>();
        let mean_square = (sum_square / head_dim as f64) as f32;
        let inverse = (mean_square + epsilon).sqrt().recip();
        for (value, scale) in head.iter_mut().zip(weight) {
            *value *= inverse * scale;
        }
    }
    Ok(())
}

/// Qwen3's NeoX rotary layout pairs the first and second halves of each head.
pub fn rope_neox_in_place(
    values: &mut [f32],
    heads: usize,
    head_dim: usize,
    position: usize,
    theta: f32,
) -> Result<(), OpsError> {
    if heads == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || values.len() != heads * head_dim
        || !theta.is_finite()
        || theta <= 0.0
    {
        return Err(OpsError::InvalidShape("rope_neox"));
    }
    let half = head_dim / 2;
    // Match ggml's RoPE cache construction: compute one scale and advance
    // theta by repeated f32 multiplication. Re-evaluating powf for every
    // pair drifts measurably over many decoder layers.
    let theta_scale = theta.powf(-2.0 / head_dim as f32);
    for head in values.chunks_exact_mut(head_dim) {
        let mut frequency = 1.0f32;
        for pair in 0..half {
            let (sin, cos) = (position as f32 * frequency).sin_cos();
            let left = head[pair];
            let right = head[pair + half];
            head[pair] = left * cos - right * sin;
            head[pair + half] = left * sin + right * cos;
            frequency *= theta_scale;
        }
    }
    Ok(())
}

pub fn softmax_in_place(values: &mut [f32]) -> Result<(), OpsError> {
    if values.is_empty() {
        return Err(OpsError::EmptyInput("softmax"));
    }
    let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline. The implementation
        // handles arbitrary slice lengths and uses only in-bounds loads.
        unsafe { neon::softmax_in_place(values, maximum) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut total = 0.0f64;
        for value in values.iter_mut() {
            *value = (*value - maximum).exp();
            total += f64::from(*value);
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(OpsError::InvalidShape("softmax"));
        }
        let inverse = total.recip() as f32;
        for value in values {
            *value *= inverse;
        }
        Ok(())
    }
}

/// Select experts by the router probability and normalize the selected mass.
pub fn top_k_softmax(logits: &[f32], count: usize) -> Result<Vec<(usize, f32)>, OpsError> {
    if logits.is_empty() || count == 0 || count > logits.len() {
        return Err(OpsError::InvalidShape("top_k_softmax"));
    }
    // Qwen3-MoE applies softmax to all router logits, selects top-k, and
    // normalizes the selected mass once more. Keep those two explicit stages
    // so this follows the reference graph instead of relying on algebraic
    // cancellation that changes floating-point rounding.
    let mut probabilities = logits.to_vec();
    softmax_in_place(&mut probabilities)?;
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    order.sort_unstable_by(|left, right| {
        probabilities[*right]
            .total_cmp(&probabilities[*left])
            .then_with(|| left.cmp(right))
    });
    order.truncate(count);
    let mut weights: Vec<f32> = order.iter().map(|index| probabilities[*index]).collect();
    // ggml's SUM_ROWS uses vDSP_sve in Accelerate builds (the reference
    // llama.cpp configuration on macOS), and a double accumulator elsewhere.
    // Matching that reduction matters because the normalized router weights
    // are multiplied into every expert output for every layer.
    let total = ggml_sum_f32(&weights);
    if !total.is_finite() || total <= 0.0 {
        return Err(OpsError::InvalidShape("top_k_softmax"));
    }
    for weight in &mut weights {
        *weight /= total;
    }
    Ok(order.into_iter().zip(weights).collect())
}

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn vDSP_sve(input: *const f32, stride: isize, result: *mut f32, length: usize);
}

fn ggml_sum_f32(values: &[f32]) -> f32 {
    #[cfg(target_os = "macos")]
    {
        let mut result = 0.0f32;
        // SAFETY: `values` is a valid contiguous slice, the output points to
        // one writable f32, and the stride/length describe the whole slice.
        unsafe { vDSP_sve(values.as_ptr(), 1, &mut result, values.len()) };
        result
    }
    #[cfg(not(target_os = "macos"))]
    {
        values.iter().map(|value| f64::from(*value)).sum::<f64>() as f32
    }
}

#[inline]
pub fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// Fused SiLU(gate) * up, matching ggml's vectorized SWIGLU primitive.
pub fn swiglu(gate: &[f32], up: &[f32]) -> Result<Vec<f32>, OpsError> {
    if gate.is_empty() {
        return Err(OpsError::EmptyInput("swiglu"));
    }
    if gate.len() != up.len() {
        return Err(OpsError::InvalidShape("swiglu"));
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64; all vector loads stay within
        // the equal-length slices checked above.
        Ok(unsafe { neon::swiglu(gate, up) })
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        Ok(gate
            .iter()
            .zip(up)
            .map(|(gate, up)| silu(*gate) * *up)
            .collect())
    }
}

#[inline]
fn attention_dot_f32(left: &[f32], right: &[f32]) -> f32 {
    debug_assert_eq!(left.len(), right.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline and both slices have
        // the same length. This mirrors ggml_vec_dot_f32's active Apple ARM
        // path, including its four independent accumulators and reduction.
        unsafe { neon::dot_f32(left, right) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        left.iter()
            .zip(right)
            .map(|(left, right)| left * right)
            .sum::<f32>()
    }
}

#[inline]
fn attention_dot_pair_f32(left: &[f32], right: &[f32], shared: &[f32]) -> (f32, f32) {
    debug_assert_eq!(left.len(), right.len());
    debug_assert_eq!(left.len(), shared.len());
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is part of the aarch64 baseline and all three slices
        // have equal lengths. Each result retains ggml's four-accumulator
        // reduction order while the shared K vector is loaded only once.
        unsafe { neon::dot_pair_f32(left, right, shared) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        (
            attention_dot_f32(left, shared),
            attention_dot_f32(right, shared),
        )
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[inline]
    unsafe fn exp_f32x4(x: float32x4_t) -> float32x4_t {
        // Exact Rust transcription of ggml-cpu/vec.h::ggml_v_expf for NEON.
        let r = vdupq_n_f32(f32::from_bits(0x4b40_0000));
        let z = vfmaq_f32(r, x, vdupq_n_f32(f32::from_bits(0x3fb8_aa3b)));
        let n = vsubq_f32(z, r);
        let b = vfmsq_f32(
            vfmsq_f32(x, n, vdupq_n_f32(f32::from_bits(0x3f31_7200))),
            n,
            vdupq_n_f32(f32::from_bits(0x35bf_be8e)),
        );
        let e = vshlq_n_u32::<23>(vreinterpretq_u32_f32(z));
        let k = vreinterpretq_f32_u32(vaddq_u32(e, vdupq_n_u32(1.0f32.to_bits())));
        let c = vcgtq_f32(vabsq_f32(n), vdupq_n_f32(126.0));
        let u = vmulq_f32(b, b);
        let j = vfmaq_f32(
            vmulq_f32(vdupq_n_f32(f32::from_bits(0x3f7f_fff6)), b),
            vfmaq_f32(
                vfmaq_f32(
                    vdupq_n_f32(f32::from_bits(0x3eff_fedb)),
                    vdupq_n_f32(f32::from_bits(0x3e2a_af33)),
                    b,
                ),
                vfmaq_f32(
                    vdupq_n_f32(f32::from_bits(0x3d2b_9f17)),
                    vdupq_n_f32(f32::from_bits(0x3c07_2010)),
                    b,
                ),
                u,
            ),
            u,
        );
        if vmaxvq_u32(c) == 0 {
            return vfmaq_f32(k, j, k);
        }
        let non_positive = vcleq_f32(n, vdupq_n_f32(0.0));
        let d = vandq_u32(non_positive, vdupq_n_u32(0x8200_0000));
        let s1 = vreinterpretq_f32_u32(vaddq_u32(d, vdupq_n_u32(0x7f00_0000)));
        let s2 = vreinterpretq_f32_u32(vsubq_u32(e, d));
        vbslq_f32(
            vcgtq_f32(vabsq_f32(n), vdupq_n_f32(192.0)),
            vmulq_f32(s1, s1),
            vbslq_f32(c, vmulq_f32(vfmaq_f32(s2, s2, j), s1), vfmaq_f32(k, k, j)),
        )
    }

    pub(super) unsafe fn softmax_in_place(
        values: &mut [f32],
        maximum: f32,
    ) -> Result<(), super::OpsError> {
        let vector_len = values.len() / 4 * 4;
        let mut total = 0.0f64;
        for index in (0..vector_len).step_by(4) {
            // SAFETY: `vector_len` is rounded down to a multiple of four.
            let input = unsafe { vld1q_f32(values.as_ptr().add(index)) };
            let exponent = unsafe { exp_f32x4(vsubq_f32(input, vdupq_n_f32(maximum))) };
            unsafe { vst1q_f32(values.as_mut_ptr().add(index), exponent) };
            total += f64::from(vaddvq_f32(exponent));
        }
        for value in &mut values[vector_len..] {
            *value = (*value - maximum).exp();
            total += f64::from(*value);
        }
        if !total.is_finite() || total <= 0.0 {
            return Err(super::OpsError::InvalidShape("softmax"));
        }
        let inverse = total.recip() as f32;
        for index in (0..vector_len).step_by(4) {
            let value = unsafe { vld1q_f32(values.as_ptr().add(index)) };
            unsafe { vst1q_f32(values.as_mut_ptr().add(index), vmulq_n_f32(value, inverse)) };
        }
        for value in &mut values[vector_len..] {
            *value *= inverse;
        }
        Ok(())
    }

    pub(super) unsafe fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0f32; gate.len()];
        let vector_len = gate.len() / 4 * 4;
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        for index in (0..vector_len).step_by(4) {
            let x = unsafe { vld1q_f32(gate.as_ptr().add(index)) };
            let up = unsafe { vld1q_f32(up.as_ptr().add(index)) };
            let exp_neg = unsafe { exp_f32x4(vsubq_f32(zero, x)) };
            let activated = vdivq_f32(x, vaddq_f32(one, exp_neg));
            unsafe { vst1q_f32(output.as_mut_ptr().add(index), vmulq_f32(activated, up)) };
        }
        for index in vector_len..gate.len() {
            output[index] = super::silu(gate[index]) * up[index];
        }
        output
    }

    pub(super) unsafe fn dot_f32(left: &[f32], right: &[f32]) -> f32 {
        debug_assert_eq!(left.len(), right.len());
        const STEP: usize = 16;
        let vector_len = left.len() / STEP * STEP;
        let zero = vdupq_n_f32(0.0);
        let mut sums = [zero; 4];

        for index in (0..vector_len).step_by(STEP) {
            for (lane, sum) in sums.iter_mut().enumerate() {
                let offset = index + lane * 4;
                // SAFETY: `vector_len` is rounded down to a multiple of 16,
                // and each load covers one of the four in-bounds vectors.
                let x = unsafe { vld1q_f32(left.as_ptr().add(offset)) };
                let y = unsafe { vld1q_f32(right.as_ptr().add(offset)) };
                *sum = vfmaq_f32(*sum, x, y);
            }
        }

        // Keep ggml's exact tree: (s0 + s2) + (s1 + s3), then the NEON
        // pairwise horizontal reduction performed by vaddvq_f32.
        sums[0] = vaddq_f32(sums[0], sums[2]);
        sums[1] = vaddq_f32(sums[1], sums[3]);
        sums[0] = vaddq_f32(sums[0], sums[1]);
        let mut result = vaddvq_f32(sums[0]);
        for index in vector_len..left.len() {
            result += left[index] * right[index];
        }
        result
    }

    pub(super) unsafe fn dot_pair_f32(left: &[f32], right: &[f32], shared: &[f32]) -> (f32, f32) {
        debug_assert_eq!(left.len(), right.len());
        debug_assert_eq!(left.len(), shared.len());
        const STEP: usize = 16;
        let vector_len = left.len() / STEP * STEP;
        let zero = vdupq_n_f32(0.0);
        let mut left_sums = [zero; 4];
        let mut right_sums = [zero; 4];

        for index in (0..vector_len).step_by(STEP) {
            for lane in 0..4 {
                let offset = index + lane * 4;
                let y = unsafe { vld1q_f32(shared.as_ptr().add(offset)) };
                let x_left = unsafe { vld1q_f32(left.as_ptr().add(offset)) };
                let x_right = unsafe { vld1q_f32(right.as_ptr().add(offset)) };
                left_sums[lane] = vfmaq_f32(left_sums[lane], x_left, y);
                right_sums[lane] = vfmaq_f32(right_sums[lane], x_right, y);
            }
        }

        #[inline]
        unsafe fn reduce(mut sums: [float32x4_t; 4]) -> f32 {
            sums[0] = vaddq_f32(sums[0], sums[2]);
            sums[1] = vaddq_f32(sums[1], sums[3]);
            vaddvq_f32(vaddq_f32(sums[0], sums[1]))
        }
        let mut left_result = unsafe { reduce(left_sums) };
        let mut right_result = unsafe { reduce(right_sums) };
        for index in vector_len..left.len() {
            left_result += left[index] * shared[index];
            right_result += right[index] * shared[index];
        }
        (left_result, right_result)
    }
}

#[derive(Debug, Default, Clone)]
pub struct LayerKv {
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl LayerKv {
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }

    pub fn truncate(&mut self, length: usize) {
        self.keys.truncate(length);
        self.values.truncate(length);
    }
}

/// Causal, single-token grouped-query attention. Q and K must already have
/// per-head RMS normalization and RoPE applied.
pub fn attention_single(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    cache: &mut LayerKv,
) -> Result<Vec<f32>, OpsError> {
    if query_heads == 0
        || kv_heads == 0
        || head_dim == 0
        || !query_heads.is_multiple_of(kv_heads)
        || query.len() != query_heads * head_dim
        || key.len() != kv_heads * head_dim
        || value.len() != kv_heads * head_dim
    {
        return Err(OpsError::InvalidShape("attention"));
    }
    cache.keys.push(key.to_vec());
    cache.values.push(value.to_vec());
    let mut output = vec![0.0f32; query.len()];
    let group = query_heads / kv_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let dot_work = query_heads
        .saturating_mul(cache.len())
        .saturating_mul(head_dim);
    // One parallel region is entered per decoder layer. Below roughly 64
    // tokens for Qwen3-30B-A3B (32 heads x 128 dimensions), Rayon overhead is
    // larger than the work saved. Rayon reuses its global pool, so this does
    // not create another set of threads when the decoder already uses Rayon.
    const PARALLEL_MIN_DOT_WORK: usize = 1 << 18;
    if dot_work >= PARALLEL_MIN_DOT_WORK && rayon::current_num_threads() > 1 {
        if group.is_multiple_of(2) {
            output
                .par_chunks_exact_mut(2 * head_dim)
                .enumerate()
                .try_for_each(|(pair, output_pair)| {
                    attention_head_pair(
                        query,
                        pair * 2,
                        group,
                        head_dim,
                        scale,
                        &cache.keys,
                        &cache.values,
                        output_pair,
                    )
                })?;
        } else {
            output
                .par_chunks_exact_mut(head_dim)
                .enumerate()
                .try_for_each(|(query_head, output_head)| {
                    attention_head(
                        query,
                        query_head,
                        group,
                        head_dim,
                        scale,
                        &cache.keys,
                        &cache.values,
                        output_head,
                    )
                })?;
        }
    } else {
        for (query_head, output_head) in output.chunks_exact_mut(head_dim).enumerate() {
            attention_head(
                query,
                query_head,
                group,
                head_dim,
                scale,
                &cache.keys,
                &cache.values,
                output_head,
            )?;
        }
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
fn attention_head_pair(
    query: &[f32],
    first_query_head: usize,
    group: usize,
    head_dim: usize,
    scale: f32,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    output_pair: &mut [f32],
) -> Result<(), OpsError> {
    debug_assert_eq!(output_pair.len(), 2 * head_dim);
    let second_query_head = first_query_head + 1;
    let kv_head = first_query_head / group;
    debug_assert_eq!(second_query_head / group, kv_head);
    let first_start = first_query_head * head_dim;
    let second_start = second_query_head * head_dim;
    let kv_start = kv_head * head_dim;
    let first_query = &query[first_start..first_start + head_dim];
    let second_query = &query[second_start..second_start + head_dim];
    let mut first_scores = Vec::with_capacity(keys.len());
    let mut second_scores = Vec::with_capacity(keys.len());
    for cached_key in keys {
        let (first, second) = attention_dot_pair_f32(
            first_query,
            second_query,
            &cached_key[kv_start..kv_start + head_dim],
        );
        first_scores.push(first * scale);
        second_scores.push(second * scale);
    }
    softmax_in_place(&mut first_scores)?;
    softmax_in_place(&mut second_scores)?;
    let (first_output, second_output) = output_pair.split_at_mut(head_dim);
    for position in 0..keys.len() {
        let cached_value = &values[position][kv_start..kv_start + head_dim];
        let first_probability = first_scores[position];
        let second_probability = second_scores[position];
        for dimension in 0..head_dim {
            let value = cached_value[dimension];
            first_output[dimension] += first_probability * value;
            second_output[dimension] += second_probability * value;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn attention_head(
    query: &[f32],
    query_head: usize,
    group: usize,
    head_dim: usize,
    scale: f32,
    keys: &[Vec<f32>],
    values: &[Vec<f32>],
    output: &mut [f32],
) -> Result<(), OpsError> {
    let kv_head = query_head / group;
    let q_start = query_head * head_dim;
    let kv_start = kv_head * head_dim;
    let query_slice = &query[q_start..q_start + head_dim];
    let mut scores = Vec::with_capacity(keys.len());
    for cached_key in keys {
        let dot = attention_dot_f32(query_slice, &cached_key[kv_start..kv_start + head_dim]);
        scores.push(dot * scale);
    }
    softmax_in_place(&mut scores)?;
    for (position, probability) in scores.into_iter().enumerate() {
        let cached_value = &values[position][kv_start..kv_start + head_dim];
        for dimension in 0..head_dim {
            output[dimension] += probability * cached_value[dimension];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::hint::black_box;
    use std::time::Instant;

    #[test]
    fn per_head_norm_is_independent() {
        let mut values = vec![3.0, 4.0, 0.0, 5.0];
        rms_norm_heads_in_place(&mut values, 2, 2, &[1.0, 1.0], 0.0).unwrap();
        let expected = 2.0f32.sqrt();
        assert!((values[0] - 0.6 * expected).abs() < 1e-6);
        assert!((values[1] - 0.8 * expected).abs() < 1e-6);
        assert_eq!(values[2], 0.0);
        assert!((values[3] - expected).abs() < 1e-6);
    }

    #[test]
    fn neox_rope_position_zero_is_identity() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0];
        let original = values.clone();
        rope_neox_in_place(&mut values, 1, 4, 0, 1_000_000.0).unwrap();
        assert_eq!(values, original);
    }

    #[test]
    fn router_selection_is_unique_normalized_and_stable_on_ties() {
        let selected = top_k_softmax(&[2.0, 3.0, 3.0, -1.0], 2).unwrap();
        assert_eq!(selected[0].0, 1);
        assert_eq!(selected[1].0, 2);
        assert!((selected.iter().map(|(_, weight)| weight).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn grouped_query_attention_uses_the_matching_kv_head() {
        let mut cache = LayerKv::default();
        let query = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let key = [1.0, 0.0, 0.0, 1.0];
        let value = [2.0, 3.0, 5.0, 7.0];
        let output = attention_single(&query, &key, &value, 4, 2, 2, &mut cache).unwrap();
        assert_eq!(output, vec![2.0, 3.0, 2.0, 3.0, 5.0, 7.0, 5.0, 7.0]);
    }

    #[test]
    fn attention_rejects_zero_head_dimension() {
        let mut cache = LayerKv::default();
        assert_eq!(
            attention_single(&[], &[], &[], 1, 1, 0, &mut cache),
            Err(OpsError::InvalidShape("attention"))
        );
        assert!(cache.is_empty());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn attention_dot_matches_llama_cpp_neon_reduction() {
        let left = (0..128)
            .map(|index| (((index * 17 + 31) % 257) as f32 - 128.0) / 37.0)
            .collect::<Vec<_>>();
        let right = (0..128)
            .map(|index| (((index * 29 + 47) % 263) as f32 - 131.0) / 41.0)
            .collect::<Vec<_>>();

        // Produced by this checkout's exported ggml_vec_dot_f32 symbol.
        assert_eq!(attention_dot_f32(&left, &right).to_bits(), 0xc1af_b5c0);
    }

    #[test]
    fn parallel_attention_is_bit_exact_to_serial_head_order() {
        const QUERY_HEADS: usize = 32;
        const KV_HEADS: usize = 4;
        const HEAD_DIM: usize = 128;
        const CONTEXT: usize = 64;

        let vector = |length: usize, seed: usize| {
            (0..length)
                .map(|index| (((index * 17 + seed * 31) % 257) as f32 - 128.0) / 128.0)
                .collect::<Vec<_>>()
        };
        let query = vector(QUERY_HEADS * HEAD_DIM, 1);
        let key = vector(KV_HEADS * HEAD_DIM, 2);
        let value = vector(KV_HEADS * HEAD_DIM, 3);
        let cache = LayerKv {
            keys: (0..CONTEXT)
                .map(|position| vector(KV_HEADS * HEAD_DIM, position + 4))
                .collect(),
            values: (0..CONTEXT)
                .map(|position| vector(KV_HEADS * HEAD_DIM, position + CONTEXT + 4))
                .collect(),
        };
        let mut parallel_cache = cache.clone();
        let parallel = attention_single(
            &query,
            &key,
            &value,
            QUERY_HEADS,
            KV_HEADS,
            HEAD_DIM,
            &mut parallel_cache,
        )
        .unwrap();

        let mut serial_cache = cache;
        serial_cache.keys.push(key);
        serial_cache.values.push(value);
        let group = QUERY_HEADS / KV_HEADS;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let mut serial = vec![0.0f32; query.len()];
        for (query_head, output_head) in serial.chunks_exact_mut(HEAD_DIM).enumerate() {
            attention_head(
                &query,
                query_head,
                group,
                HEAD_DIM,
                scale,
                &serial_cache.keys,
                &serial_cache.values,
                output_head,
            )
            .unwrap();
        }

        assert_eq!(parallel, serial);
    }

    #[test]
    #[ignore = "microbenchmark; run explicitly with --release --ignored --nocapture"]
    fn benchmark_attention_context_512() {
        const QUERY_HEADS: usize = 32;
        const KV_HEADS: usize = 4;
        const HEAD_DIM: usize = 128;
        const CONTEXT: usize = 512;
        const RUNS: usize = 40;

        let vector = |length: usize, seed: usize| {
            (0..length)
                .map(|index| (((index * 17 + seed * 31) % 257) as f32 - 128.0) / 128.0)
                .collect::<Vec<_>>()
        };
        let query = vector(QUERY_HEADS * HEAD_DIM, 1);
        let key = vector(KV_HEADS * HEAD_DIM, 2);
        let value = vector(KV_HEADS * HEAD_DIM, 3);
        let mut cache = LayerKv {
            keys: (0..CONTEXT)
                .map(|position| vector(KV_HEADS * HEAD_DIM, position + 4))
                .collect(),
            values: (0..CONTEXT)
                .map(|position| vector(KV_HEADS * HEAD_DIM, position + CONTEXT + 4))
                .collect(),
        };

        let started = Instant::now();
        let mut checksum = 0.0f32;
        for _ in 0..RUNS {
            let output = attention_single(
                black_box(&query),
                black_box(&key),
                black_box(&value),
                QUERY_HEADS,
                KV_HEADS,
                HEAD_DIM,
                black_box(&mut cache),
            )
            .unwrap();
            checksum += output[0];
        }
        let elapsed = started.elapsed();
        eprintln!(
            "attention context~512: {:.3} ms/call (checksum={checksum})",
            elapsed.as_secs_f64() * 1_000.0 / RUNS as f64
        );
    }
}
