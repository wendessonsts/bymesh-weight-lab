//! Lossless single-stream Qwen3-MoE decoder (phase 3).
//!
//! Dense tensors are owned by [`DenseStore`]. Expert Q6_K bytes remain in the
//! GGUF until the router selects them, then flow through [`ExpertCache`] into
//! the SIMD kernel without conversion or rewriting.

use std::io;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use crate::cache::{ExpertCache, DEFAULT_PIN_WARMUP_TOKENS};
use crate::gguf::{ExpertKey, ExpertMap, GgufCatalog, Qwen3MoeConfig, Span, TensorInfo};
use crate::io::IoPool;
use crate::ops::{
    attention_single, rms_norm, rms_norm_heads_in_place, rope_neox_in_place, swiglu, top_k_softmax,
    LayerKv,
};
use crate::q6;
use crate::tensor::DenseStore;
use crate::trace::TraceWriter;

const ACTIVATION_RESERVE_BYTES: u64 = 64_000_000;

type ExpertOutput = (f32, Vec<f32>);
type IndexedExpertOutputs = Vec<Option<ExpertOutput>>;
type SharedExpertBuffers = Arc<[Vec<u8>]>;
type IndexedExpertBuffers = Vec<(usize, SharedExpertBuffers)>;

#[derive(Debug, Clone)]
pub struct DecoderOptions {
    pub total_budget_bytes: u64,
    pub overhead_bytes: u64,
    pub pinned_fraction: f64,
    pub rerank_every: u64,
    pub pin_warmup_tokens: u64,
    /// Submit current-layer misses first and compute already-resident routed
    /// experts while the SSD workers fill them.
    pub overlap_demand_io: bool,
    /// Overlap the current layer's expert compute with speculative reads for
    /// the desired pinned experts of the next layer.
    pub prefetch_pinned: bool,
    /// Experimental top-k schedule with separate input-projection and down
    /// waves. It is opt-in because controlled A/B made expert compute slower.
    pub staged_experts: bool,
    /// Experimental dependency-driven expert schedule: input projections are
    /// individual jobs and each down projection is released as soon as its
    /// own up/gate pair completes.
    pub dag_experts: bool,
    /// Capture compact numerical fingerprints for one layer. This is off in
    /// normal decode and exists to compare the lossless path with llama.cpp.
    pub probe_layer: Option<usize>,
}

impl Default for DecoderOptions {
    fn default() -> Self {
        Self {
            total_budget_bytes: 15_000_000_000,
            overhead_bytes: 1_500_000_000,
            pinned_fraction: 0.75,
            rerank_every: 64,
            pin_warmup_tokens: DEFAULT_PIN_WARMUP_TOKENS,
            overlap_demand_io: true,
            // The real 513-token trace already has a 95% demand hit rate and
            // showed no repeatable throughput gain from eager pinned reads.
            // Keep speculation opt-in until a workload demonstrates benefit.
            prefetch_pinned: false,
            staged_experts: false,
            dag_experts: true,
            probe_layer: None,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TokenTimings {
    pub attention_compute: Duration,
    /// Reservation and asynchronous submission cost for current-layer misses.
    pub expert_io_submit: Duration,
    /// Wall time from demand submission until all current-layer misses are
    /// installed. It overlaps `expert_stage` when overlap is enabled and must
    /// not be added to it when interpreting a token timeline.
    pub expert_io_wall: Duration,
    /// Wall time of the expert stage. With overlap enabled this includes the
    /// useful compute and any residual demand wait on the critical path.
    pub expert_stage: Duration,
    /// Candidate selection, eviction/reservation and enqueue cost before the
    /// asynchronous workers can overlap with expert compute.
    pub prefetch_submit: Duration,
    /// Residual wait after useful expert compute has already overlapped a
    /// speculative next-layer read.
    pub prefetch_wait: Duration,
    pub logits_compute: Duration,
}

#[derive(Debug)]
pub struct DecodeOutput {
    pub logits: Option<Vec<f32>>,
    pub routes: Vec<Vec<ExpertKey>>,
    pub timings: TokenTimings,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub demand_bytes_faulted: u64,
    pub prefetch_bytes_faulted: u64,
    pub bytes_faulted: u64,
    pub probe: Option<DecodeProbe>,
}

#[derive(Debug, Clone)]
pub struct VectorFingerprint {
    pub len: usize,
    pub first: [f32; 3],
    pub last: [f32; 3],
    pub sum: f64,
}

#[derive(Debug, Clone)]
pub struct DecodeProbe {
    pub layer: usize,
    pub embedding: VectorFingerprint,
    pub attention_norm: VectorFingerprint,
    pub query: VectorFingerprint,
    pub key: VectorFingerprint,
    pub value: VectorFingerprint,
    pub attention_output: VectorFingerprint,
    pub ffn_input: VectorFingerprint,
    pub ffn_norm: VectorFingerprint,
    pub router_logits: VectorFingerprint,
    pub selected: Vec<(usize, f32)>,
    pub moe_output: VectorFingerprint,
    pub layer_output: VectorFingerprint,
    pub final_hidden: Option<VectorFingerprint>,
    pub final_norm: Option<VectorFingerprint>,
}

pub struct Qwen3MoeDecoder<'a> {
    catalog: &'a GgufCatalog,
    map: &'a ExpertMap,
    config: Qwen3MoeConfig,
    dense: DenseStore,
    cache: ExpertCache<'a>,
    kv: Vec<LayerKv>,
    position: usize,
    overhead_bytes: u64,
    trace: Option<TraceWriter>,
    prefetch_pinned: bool,
    overlap_demand_io: bool,
    staged_experts: bool,
    dag_experts: bool,
    prefetched_pin_generation: Vec<u64>,
    probe_layer: Option<usize>,
}

impl<'a> Qwen3MoeDecoder<'a> {
    pub fn load(
        catalog: &'a GgufCatalog,
        map: &'a ExpertMap,
        pool: &'a IoPool,
        options: DecoderOptions,
    ) -> io::Result<Self> {
        validate_options(&options)?;
        let config = catalog.qwen3_moe_config()?;
        validate_model(catalog, map, &config)?;
        let dense = DenseStore::load(catalog, pool)?;
        if dense.resident_bytes() != map.dense_bytes {
            return Err(invalid_data(format!(
                "dense catalog is {} bytes but ExpertMap reports {}",
                dense.resident_bytes(),
                map.dense_bytes
            )));
        }
        let reserved = dense
            .resident_bytes()
            .checked_add(options.overhead_bytes)
            .ok_or_else(|| invalid_input("decoder budget overflows"))?;
        let cache_budget = options
            .total_budget_bytes
            .checked_sub(reserved)
            .ok_or_else(|| invalid_input("budget does not cover dense weights and overhead"))?;
        let minimum_working_set = map
            .slice_bytes
            .checked_mul(u64::from(config.experts_used))
            .ok_or_else(|| invalid_input("expert working set overflows"))?;
        if cache_budget < minimum_working_set {
            return Err(invalid_input(format!(
                "expert cache {cache_budget} is smaller than one routed layer ({minimum_working_set})"
            )));
        }
        if options
            .probe_layer
            .is_some_and(|layer| layer >= config.layers as usize)
        {
            return Err(invalid_input("probe layer is outside the model"));
        }
        let layers = config.layers as usize;
        Ok(Self {
            catalog,
            map,
            config,
            dense,
            cache: ExpertCache::new_with_warmup(
                map,
                pool,
                cache_budget,
                options.pinned_fraction,
                options.rerank_every,
                options.pin_warmup_tokens,
            ),
            kv: vec![LayerKv::default(); layers],
            position: 0,
            overhead_bytes: options.overhead_bytes,
            trace: None,
            prefetch_pinned: options.prefetch_pinned,
            overlap_demand_io: options.overlap_demand_io,
            staged_experts: options.staged_experts,
            dag_experts: options.dag_experts,
            prefetched_pin_generation: vec![0; layers],
            probe_layer: options.probe_layer,
        })
    }

    pub fn config(&self) -> &Qwen3MoeConfig {
        &self.config
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn dense_bytes(&self) -> u64 {
        self.dense.resident_bytes()
    }

    pub fn cache(&self) -> &ExpertCache<'a> {
        &self.cache
    }

    pub fn set_trace_path(&mut self, path: &Path) -> io::Result<()> {
        self.trace = Some(TraceWriter::create(path)?);
        Ok(())
    }

    pub fn flush_trace(&mut self) -> io::Result<()> {
        if let Some(trace) = &mut self.trace {
            trace.flush()?;
        }
        Ok(())
    }

    pub fn clear(&mut self) {
        for layer in &mut self.kv {
            layer.clear();
        }
        self.position = 0;
    }

    /// Decode one token. `with_logits = false` skips the 255 MB vocabulary
    /// projection, which is useful for all but the last token during prefill.
    pub fn decode_token(&mut self, token: u32, with_logits: bool) -> io::Result<DecodeOutput> {
        if token >= self.config.vocab_size {
            return Err(invalid_input(format!(
                "token {token} is outside vocabulary {}",
                self.config.vocab_size
            )));
        }
        self.ensure_context_budget()?;
        let checkpoint = self.position;
        let hits_before = self.cache.stats.hits;
        let misses_before = self.cache.stats.misses;
        let bytes_before = self.cache.stats.bytes_faulted;
        let prefetch_bytes_before = self.cache.prefetch_stats.bytes_faulted;
        let result = self.decode_token_inner(token, with_logits);
        match result {
            Ok(mut output) => {
                if let Some(trace) = &mut self.trace {
                    if let Err(error) = trace.write_token(&output.routes) {
                        self.rollback(checkpoint);
                        return Err(error);
                    }
                }
                self.cache.end_token();
                self.position += 1;
                output.cache_hits = self.cache.stats.hits - hits_before;
                output.cache_misses = self.cache.stats.misses - misses_before;
                output.demand_bytes_faulted = self.cache.stats.bytes_faulted - bytes_before;
                output.prefetch_bytes_faulted =
                    self.cache.prefetch_stats.bytes_faulted - prefetch_bytes_before;
                output.bytes_faulted = output
                    .demand_bytes_faulted
                    .saturating_add(output.prefetch_bytes_faulted);
                Ok(output)
            }
            Err(error) => {
                self.rollback(checkpoint);
                Err(error)
            }
        }
    }

    fn decode_token_inner(&mut self, token: u32, with_logits: bool) -> io::Result<DecodeOutput> {
        let mut hidden = self.dense.get("token_embd.weight")?.row(token as usize)?;
        let embedding_fingerprint = self.probe_layer.map(|_| fingerprint(&hidden));
        let mut routes = Vec::with_capacity(self.config.layers as usize);
        let mut timings = TokenTimings::default();
        let mut probe = None;

        for layer in 0..self.config.layers as usize {
            let attention_started = Instant::now();
            let prefix = format!("blk.{layer}");
            let normalized = rms_norm(
                &hidden,
                self.dense
                    .get(&format!("{prefix}.attn_norm.weight"))?
                    .vector_f32()?,
                self.config.norm_epsilon,
            )
            .map_err(operator_error)?;
            let normalized_q8 = q6::quantize_q8_k(&normalized)
                .map_err(|error| invalid_data(format!("attention Q8_K activation: {error}")))?;

            let q_name = format!("{prefix}.attn_q.weight");
            let k_name = format!("{prefix}.attn_k.weight");
            let v_name = format!("{prefix}.attn_v.weight");
            let (q_result, (k_result, v_result)) = rayon::join(
                || {
                    self.dense
                        .get(&q_name)
                        .and_then(|tensor| tensor.matvec_q8_k(&normalized_q8))
                },
                || {
                    rayon::join(
                        || {
                            self.dense
                                .get(&k_name)
                                .and_then(|tensor| tensor.matvec_q8_k(&normalized_q8))
                        },
                        || {
                            self.dense
                                .get(&v_name)
                                .and_then(|tensor| tensor.matvec_q8_k(&normalized_q8))
                        },
                    )
                },
            );
            let mut query = q_result?;
            let mut key = k_result?;
            let value = v_result?;
            let probe_attention_norm =
                (self.probe_layer == Some(layer)).then(|| fingerprint(&normalized));
            let probe_query = (self.probe_layer == Some(layer)).then(|| fingerprint(&query));
            let probe_key = (self.probe_layer == Some(layer)).then(|| fingerprint(&key));
            let probe_value = (self.probe_layer == Some(layer)).then(|| fingerprint(&value));
            let head_dim = self.config.key_length as usize;
            rms_norm_heads_in_place(
                &mut query,
                self.config.attention_heads as usize,
                head_dim,
                self.dense
                    .get(&format!("{prefix}.attn_q_norm.weight"))?
                    .vector_f32()?,
                self.config.norm_epsilon,
            )
            .map_err(operator_error)?;
            rms_norm_heads_in_place(
                &mut key,
                self.config.kv_heads as usize,
                head_dim,
                self.dense
                    .get(&format!("{prefix}.attn_k_norm.weight"))?
                    .vector_f32()?,
                self.config.norm_epsilon,
            )
            .map_err(operator_error)?;
            rope_neox_in_place(
                &mut query,
                self.config.attention_heads as usize,
                head_dim,
                self.position,
                self.config.rope_theta,
            )
            .map_err(operator_error)?;
            rope_neox_in_place(
                &mut key,
                self.config.kv_heads as usize,
                head_dim,
                self.position,
                self.config.rope_theta,
            )
            .map_err(operator_error)?;
            let attended = attention_single(
                &query,
                &key,
                &value,
                self.config.attention_heads as usize,
                self.config.kv_heads as usize,
                head_dim,
                &mut self.kv[layer],
            )
            .map_err(operator_error)?;
            let attended_q8 = q6::quantize_q8_k(&attended)
                .map_err(|error| invalid_data(format!("attention output Q8_K: {error}")))?;
            let attention_output = self
                .dense
                .get(&format!("{prefix}.attn_output.weight"))?
                .matvec_q8_k(&attended_q8)?;
            let probe_attention_output =
                (self.probe_layer == Some(layer)).then(|| fingerprint(&attention_output));
            add_in_place(&mut hidden, &attention_output)?;
            let probe_ffn_input = (self.probe_layer == Some(layer)).then(|| fingerprint(&hidden));
            timings.attention_compute += attention_started.elapsed();

            let ffn_input = rms_norm(
                &hidden,
                self.dense
                    .get(&format!("{prefix}.ffn_norm.weight"))?
                    .vector_f32()?,
                self.config.norm_epsilon,
            )
            .map_err(operator_error)?;
            let router = self
                .dense
                .get(&format!("{prefix}.ffn_gate_inp.weight"))?
                .matvec(&ffn_input)?;
            let probe_ffn_norm = (self.probe_layer == Some(layer)).then(|| fingerprint(&ffn_input));
            let probe_router = (self.probe_layer == Some(layer)).then(|| fingerprint(&router));
            let ffn_input_q8 = q6::quantize_q8_k(&ffn_input)
                .map_err(|error| invalid_data(format!("expert input Q8_K: {error}")))?;
            let selected = top_k_softmax(&router, self.config.experts_used as usize)
                .map_err(operator_error)?;
            let keys: Vec<ExpertKey> = selected
                .iter()
                .map(|(expert, _)| ExpertKey {
                    layer: layer as u32,
                    expert: *expert as u32,
                })
                .collect();

            let mut overlapped_outputs: Option<IndexedExpertOutputs> = None;
            let mut overlapped_moe_output = None;
            // A blocking channel coordinator needs at least one other Rayon
            // worker. Fall back to the barrier-free path in a one-thread pool
            // instead of waiting on jobs that cannot be scheduled.
            let use_dag_experts = self.dag_experts && dag_schedule_available();
            if self.overlap_demand_io && use_dag_experts {
                overlapped_moe_output = Some(compute_experts_dag_overlapped(
                    self.catalog,
                    self.map,
                    &mut self.cache,
                    &self.config,
                    &selected,
                    &keys,
                    &ffn_input_q8,
                    &mut timings,
                )?);
            } else if self.overlap_demand_io && !self.staged_experts {
                let submit_started = Instant::now();
                let mut demand = self.cache.begin_fetch_layer(&keys)?;
                timings.expert_io_submit += submit_started.elapsed();
                let io_wall_started = Instant::now();
                let missing: Vec<bool> = keys.iter().map(|key| demand.is_missing(key)).collect();
                let resident_buffers: io::Result<IndexedExpertBuffers> = (0..keys.len())
                    .filter(|index| !missing[*index])
                    .map(|index| {
                        demand
                            .get_owned(&keys[index])
                            .map(|buffers| (index, buffers))
                            .ok_or_else(|| {
                                invalid_data(format!(
                                    "resident expert {:?} disappeared before overlap",
                                    keys[index]
                                ))
                            })
                    })
                    .collect();
                let resident_buffers = match resident_buffers {
                    Ok(buffers) => buffers,
                    Err(error) => {
                        let _ = demand.cancel();
                        return Err(error);
                    }
                };

                let (sender, receiver) = std::sync::mpsc::channel();
                let catalog = self.catalog;
                let map = self.map;
                let config = &self.config;
                let input = &ffn_input_q8;
                let stage_started = Instant::now();
                let finish_result = rayon::scope_fifo(|scope| -> io::Result<()> {
                    for (index, buffers) in resident_buffers {
                        let sender = sender.clone();
                        let key = keys[index];
                        let (_, route_weight) = selected[index];
                        scope.spawn_fifo(move |_| {
                            let result = compute_selected_expert_from_buffers(
                                catalog,
                                map,
                                config,
                                &key,
                                route_weight,
                                input,
                                buffers.as_ref(),
                            );
                            let _ = sender.send((index, result));
                        });
                    }

                    let finish = demand.finish();
                    timings.expert_io_wall += io_wall_started.elapsed();
                    finish?;

                    for index in (0..keys.len()).filter(|index| missing[*index]) {
                        let buffers = demand.get_owned(&keys[index]).ok_or_else(|| {
                            invalid_data(format!(
                                "loaded expert {:?} is not resident after demand fetch",
                                keys[index]
                            ))
                        })?;
                        let sender = sender.clone();
                        let key = keys[index];
                        let (_, route_weight) = selected[index];
                        scope.spawn_fifo(move |_| {
                            let result = compute_selected_expert_from_buffers(
                                catalog,
                                map,
                                config,
                                &key,
                                route_weight,
                                input,
                                buffers.as_ref(),
                            );
                            let _ = sender.send((index, result));
                        });
                    }
                    Ok(())
                });
                timings.expert_stage += stage_started.elapsed();
                drop(sender);
                finish_result?;

                let mut indexed: Vec<Option<(f32, Vec<f32>)>> =
                    (0..keys.len()).map(|_| None).collect();
                for (index, result) in receiver {
                    indexed[index] = Some(result?);
                }
                overlapped_outputs = Some(indexed);
            } else {
                let io_started = Instant::now();
                self.cache.fetch_layer(&keys)?;
                timings.expert_io_wall += io_started.elapsed();
            }

            // At the end of warmup the cache's desired pinned set is known.
            // Submit L+1 now, before doing L's expensive expert matvecs, so
            // persistent pread workers and Rayon compute can make progress at
            // the same time. Layer 47 wraps to layer 0 of the next token.
            let prefetch_handle = if self.prefetch_pinned {
                let next_layer = (layer + 1) % self.config.layers as usize;
                let generation = self.cache.pin_generation();
                if generation == 0 || self.prefetched_pin_generation[next_layer] == generation {
                    None
                } else {
                    let submit_started = Instant::now();
                    let candidates = self.cache.pinned_keys_for_layer(next_layer as u32);
                    let handle = if candidates.is_empty() {
                        self.prefetched_pin_generation[next_layer] = generation;
                        None
                    } else {
                        match self.cache.begin_prefetch(&candidates) {
                            Ok(handle) => Some((handle, next_layer, generation)),
                            Err(_) => {
                                // Speculation is never required for correctness.
                                // Record the rejected attempt and let a later
                                // synchronous demand fetch decide whether IO is
                                // actually needed and whether an error is fatal.
                                self.cache.prefetch_stats.errors =
                                    self.cache.prefetch_stats.errors.saturating_add(1);
                                None
                            }
                        }
                    };
                    timings.prefetch_submit += submit_started.elapsed();
                    handle
                }
            } else {
                None
            };

            let expert_started = Instant::now();
            let expert_result = if let Some(output) = overlapped_moe_output {
                Ok(output)
            } else if let Some(indexed) = overlapped_outputs {
                (|| -> io::Result<Vec<f32>> {
                    let mut moe_output = vec![0.0f32; self.config.hidden_size as usize];
                    for output in indexed {
                        let (route_weight, down) = output.ok_or_else(|| {
                            invalid_data("overlapped expert output slot was not filled")
                        })?;
                        for (destination, value) in moe_output.iter_mut().zip(down) {
                            *destination += route_weight * value;
                        }
                    }
                    Ok(moe_output)
                })()
            } else if use_dag_experts {
                compute_experts_dag(
                    self.catalog,
                    self.map,
                    &self.cache,
                    &self.config,
                    &selected,
                    &keys,
                    &ffn_input_q8,
                )
            } else if self.staged_experts {
                (|| -> io::Result<Vec<f32>> {
                    let mut moe_output = vec![0.0f32; self.config.hidden_size as usize];
                    // Top-8 on six workers is poorly balanced when each task owns
                    // up + gate + down: two workers must execute a second complete
                    // expert while the other four are already idle. Split the 16
                    // independent input projections into indexed jobs, materialize
                    // every SwiGLU/Q8 activation, and only then schedule the eight
                    // down projections as a second balanced wave.
                    //
                    // Results stay indexed as [up0, gate0, up1, gate1, ...]. We
                    // collect per-job Results before propagating an error so error
                    // selection and the final f32 reduction are deterministic in
                    // router order rather than completion order.
                    let projection_results: Vec<io::Result<Vec<f32>>> = (0..keys.len() * 2)
                        .into_par_iter()
                        .map(|projection_index| {
                            let selected_index = projection_index / 2;
                            let key = &keys[selected_index];
                            let (expert, _) = selected[selected_index];
                            debug_assert_eq!(expert as u32, key.expert);
                            let weights =
                                self.catalog.expert_weights.get(key).ok_or_else(|| {
                                    invalid_data(format!("missing expert weights for {key:?}"))
                                })?;
                            let buffers = self.cache.get(key).ok_or_else(|| {
                                invalid_data(format!("expert {key:?} is not resident"))
                            })?;
                            let wanted = if projection_index % 2 == 0 {
                                &weights.up
                            } else {
                                &weights.gate
                            };
                            let bytes = expert_buffer(self.map, key, buffers, wanted)?;
                            q6_matvec(
                                bytes,
                                self.config.expert_feed_forward_size as usize,
                                self.config.hidden_size as usize,
                                &ffn_input_q8,
                            )
                        })
                        .collect();
                    let projections: Vec<Vec<f32>> =
                        projection_results.into_iter().collect::<io::Result<_>>()?;

                    struct StagedExpert {
                        key: ExpertKey,
                        route_weight: f32,
                        activated_q8: Vec<q6::Q8KBlock>,
                    }

                    let activation_results: Vec<io::Result<StagedExpert>> = projections
                        .par_chunks_exact(2)
                        .enumerate()
                        .map(|(selected_index, pair)| {
                            let key = keys[selected_index];
                            let (expert, route_weight) = selected[selected_index];
                            debug_assert_eq!(expert as u32, key.expert);
                            let activated = swiglu(&pair[1], &pair[0]).map_err(operator_error)?;
                            let activated_q8 = q6::quantize_q8_k(&activated).map_err(|error| {
                                invalid_data(format!("expert down Q8_K: {error}"))
                            })?;
                            Ok(StagedExpert {
                                key,
                                route_weight,
                                activated_q8,
                            })
                        })
                        .collect();
                    let staged: Vec<StagedExpert> =
                        activation_results.into_iter().collect::<io::Result<_>>()?;

                    let down_results: Vec<io::Result<(f32, Vec<f32>)>> = staged
                        .into_par_iter()
                        .map(|staged| {
                            let key = &staged.key;
                            let weights =
                                self.catalog.expert_weights.get(key).ok_or_else(|| {
                                    invalid_data(format!("missing expert weights for {key:?}"))
                                })?;
                            let buffers = self.cache.get(key).ok_or_else(|| {
                                invalid_data(format!("expert {key:?} is not resident"))
                            })?;
                            let down_bytes = expert_buffer(self.map, key, buffers, &weights.down)?;
                            let down = q6_matvec(
                                down_bytes,
                                self.config.hidden_size as usize,
                                self.config.expert_feed_forward_size as usize,
                                &staged.activated_q8,
                            )?;
                            Ok((staged.route_weight, down))
                        })
                        .collect();
                    let expert_outputs: Vec<(f32, Vec<f32>)> =
                        down_results.into_iter().collect::<io::Result<_>>()?;
                    // Indexed parallel collect preserves router order, so the f32
                    // reduction remains deterministic and matches the serial path.
                    for (route_weight, down) in expert_outputs {
                        for (output, value) in moe_output.iter_mut().zip(down) {
                            *output += route_weight * value;
                        }
                    }
                    Ok(moe_output)
                })()
            } else {
                (|| -> io::Result<Vec<f32>> {
                    let mut moe_output = vec![0.0f32; self.config.hidden_size as usize];
                    let expert_outputs: io::Result<Vec<(f32, Vec<f32>)>> = selected
                        .par_iter()
                        .zip(keys.par_iter())
                        .map(|((_, route_weight), key)| {
                            compute_selected_expert(
                                self.catalog,
                                self.map,
                                &self.cache,
                                &self.config,
                                key,
                                *route_weight,
                                &ffn_input_q8,
                            )
                        })
                        .collect();
                    // Indexed collect and this serial accumulation preserve the
                    // exact legacy router/reduction order for A/B comparison.
                    for (route_weight, down) in expert_outputs? {
                        for (output, value) in moe_output.iter_mut().zip(down) {
                            *output += route_weight * value;
                        }
                    }
                    Ok(moe_output)
                })()
            };
            timings.expert_stage += expert_started.elapsed();

            // A failed current-layer computation cannot use speculative data,
            // but the positional reads must still be drained before their hard
            // budget reservation is released. Prefetch itself is best-effort:
            // a failed speculative read must not invalidate otherwise-correct
            // current-layer output.
            if let Some((mut handle, target_layer, generation)) = prefetch_handle {
                let wait_started = Instant::now();
                let completed = if expert_result.is_ok() {
                    self.cache.finish_prefetch(&mut handle).is_ok()
                } else {
                    let _ = self.cache.cancel_prefetch(&mut handle);
                    false
                };
                timings.prefetch_wait += wait_started.elapsed();
                if completed {
                    self.prefetched_pin_generation[target_layer] = generation;
                }
            }
            let moe_output = expert_result?;
            add_in_place(&mut hidden, &moe_output)?;
            if self.probe_layer == Some(layer) {
                probe = Some(DecodeProbe {
                    layer,
                    embedding: embedding_fingerprint
                        .clone()
                        .expect("a requested probe captured the embedding"),
                    attention_norm: probe_attention_norm
                        .expect("a requested probe captured attention norm"),
                    query: probe_query.expect("a requested probe captured query"),
                    key: probe_key.expect("a requested probe captured key"),
                    value: probe_value.expect("a requested probe captured value"),
                    attention_output: probe_attention_output
                        .expect("a requested probe captured attention output"),
                    ffn_input: probe_ffn_input.expect("a requested probe captured FFN input"),
                    ffn_norm: probe_ffn_norm.expect("a requested probe captured FFN norm"),
                    router_logits: probe_router.expect("a requested probe captured router"),
                    selected: selected.clone(),
                    moe_output: fingerprint(&moe_output),
                    layer_output: fingerprint(&hidden),
                    final_hidden: None,
                    final_norm: None,
                });
            }
            routes.push(keys);
        }

        let logits = if with_logits {
            let started = Instant::now();
            let normalized = rms_norm(
                &hidden,
                self.dense.get("output_norm.weight")?.vector_f32()?,
                self.config.norm_epsilon,
            )
            .map_err(operator_error)?;
            if let Some(probe) = &mut probe {
                probe.final_hidden = Some(fingerprint(&hidden));
                probe.final_norm = Some(fingerprint(&normalized));
            }
            let normalized_q8 = q6::quantize_q8_k(&normalized)
                .map_err(|error| invalid_data(format!("output Q8_K activation: {error}")))?;
            let logits = self
                .dense
                .get("output.weight")?
                .matvec_q8_k(&normalized_q8)?;
            timings.logits_compute = started.elapsed();
            Some(logits)
        } else {
            None
        };
        Ok(DecodeOutput {
            logits,
            routes,
            timings,
            cache_hits: 0,
            cache_misses: 0,
            demand_bytes_faulted: 0,
            prefetch_bytes_faulted: 0,
            bytes_faulted: 0,
            probe,
        })
    }

    fn ensure_context_budget(&self) -> io::Result<()> {
        if self.position >= self.config.context_length as usize {
            return Err(invalid_input("model context length is exhausted"));
        }
        let kv_per_token = u64::from(self.config.layers)
            .checked_mul(u64::from(self.config.kv_heads))
            .and_then(|value| value.checked_mul(u64::from(self.config.key_length)))
            .and_then(|value| value.checked_mul(2 * std::mem::size_of::<f32>() as u64))
            .ok_or_else(|| invalid_input("KV byte count overflows"))?;
        let kv_after = kv_per_token
            .checked_mul((self.position + 1) as u64)
            .ok_or_else(|| invalid_input("KV residency overflows"))?;
        if kv_after.saturating_add(ACTIVATION_RESERVE_BYTES) > self.overhead_bytes {
            return Err(invalid_input(format!(
                "KV cache at position {} exceeds the reserved decoder overhead",
                self.position
            )));
        }
        Ok(())
    }

    fn rollback(&mut self, position: usize) {
        for layer in &mut self.kv {
            layer.truncate(position);
        }
        self.position = position;
    }
}

fn validate_options(options: &DecoderOptions) -> io::Result<()> {
    if options.total_budget_bytes == 0
        || options.overhead_bytes < ACTIVATION_RESERVE_BYTES
        || !options.pinned_fraction.is_finite()
        || !(0.0..=1.0).contains(&options.pinned_fraction)
    {
        return Err(invalid_input("invalid decoder budget or pinning options"));
    }
    Ok(())
}

fn validate_model(
    catalog: &GgufCatalog,
    map: &ExpertMap,
    config: &Qwen3MoeConfig,
) -> io::Result<()> {
    if map.n_layers != config.layers || map.n_expert != config.expert_count {
        return Err(invalid_data("ExpertMap and Qwen3 metadata disagree"));
    }
    validate_tensor(
        catalog,
        "token_embd.weight",
        14,
        &[config.hidden_size, config.vocab_size],
    )?;
    validate_tensor(
        catalog,
        "output.weight",
        14,
        &[config.hidden_size, config.vocab_size],
    )?;
    validate_tensor(catalog, "output_norm.weight", 0, &[config.hidden_size])?;
    let query_width = config
        .attention_heads
        .checked_mul(config.key_length)
        .ok_or_else(|| invalid_data("query width overflows"))?;
    let kv_width = config
        .kv_heads
        .checked_mul(config.key_length)
        .ok_or_else(|| invalid_data("KV width overflows"))?;
    for layer in 0..config.layers {
        let prefix = format!("blk.{layer}");
        validate_tensor(
            catalog,
            &format!("{prefix}.attn_norm.weight"),
            0,
            &[config.hidden_size],
        )?;
        validate_tensor(
            catalog,
            &format!("{prefix}.attn_q.weight"),
            14,
            &[config.hidden_size, query_width],
        )?;
        for projection in ["attn_k", "attn_v"] {
            validate_tensor(
                catalog,
                &format!("{prefix}.{projection}.weight"),
                14,
                &[config.hidden_size, kv_width],
            )?;
        }
        validate_tensor(
            catalog,
            &format!("{prefix}.attn_output.weight"),
            14,
            &[query_width, config.hidden_size],
        )?;
        for norm in ["attn_q_norm", "attn_k_norm"] {
            validate_tensor(
                catalog,
                &format!("{prefix}.{norm}.weight"),
                0,
                &[config.key_length],
            )?;
        }
        validate_tensor(
            catalog,
            &format!("{prefix}.ffn_norm.weight"),
            0,
            &[config.hidden_size],
        )?;
        validate_tensor(
            catalog,
            &format!("{prefix}.ffn_gate_inp.weight"),
            0,
            &[config.hidden_size, config.expert_count],
        )?;
    }
    Ok(())
}

fn validate_tensor(
    catalog: &GgufCatalog,
    name: &str,
    type_code: u32,
    dims: &[u32],
) -> io::Result<()> {
    let tensor = catalog.tensor(name)?;
    let expected_dims: Vec<u64> = dims.iter().map(|value| u64::from(*value)).collect();
    if tensor.type_code != type_code || tensor.dims != expected_dims {
        return Err(invalid_data(format!(
            "tensor {name} has type/dims {}/{:?}, expected {type_code}/{expected_dims:?}",
            tensor.type_code, tensor.dims
        )));
    }
    Ok(())
}

fn expert_buffer<'a>(
    map: &ExpertMap,
    key: &ExpertKey,
    buffers: &'a [Vec<u8>],
    wanted: &Span,
) -> io::Result<&'a [u8]> {
    let spans = map
        .slices
        .get(key)
        .ok_or_else(|| invalid_data(format!("unknown expert {key:?}")))?;
    if spans.len() != buffers.len() {
        return Err(invalid_data(format!(
            "expert {key:?} span/buffer count differs"
        )));
    }
    spans
        .iter()
        .zip(buffers)
        .find(|(span, _)| *span == wanted)
        .map(|(_, buffer)| buffer.as_slice())
        .ok_or_else(|| invalid_data(format!("expert {key:?} is missing span {wanted:?}")))
}

fn q6_matvec(
    bytes: &[u8],
    rows: usize,
    columns: usize,
    input: &[q6::Q8KBlock],
) -> io::Result<Vec<f32>> {
    // Experts are already parallelized at the outer top-k level. Keeping the
    // row kernel serial avoids nested Rayon barriers and oversubscription.
    q6::matvec_q8_k_serial(bytes, rows, columns, input)
        .map_err(|error| invalid_data(format!("expert Q6_K matvec: {error}")))
}

fn catch_expert_worker<T>(work: impl FnOnce() -> io::Result<T>) -> io::Result<T> {
    catch_unwind(AssertUnwindSafe(work))
        .unwrap_or_else(|_| Err(io::Error::other("expert DAG worker panicked")))
}

fn dag_schedule_available() -> bool {
    rayon::current_num_threads() > 1
}

fn compute_selected_expert(
    catalog: &GgufCatalog,
    map: &ExpertMap,
    cache: &ExpertCache<'_>,
    config: &Qwen3MoeConfig,
    key: &ExpertKey,
    route_weight: f32,
    ffn_input_q8: &[q6::Q8KBlock],
) -> io::Result<(f32, Vec<f32>)> {
    let buffers = cache
        .get(key)
        .ok_or_else(|| invalid_data(format!("expert {key:?} is not resident")))?;
    compute_selected_expert_from_buffers(
        catalog,
        map,
        config,
        key,
        route_weight,
        ffn_input_q8,
        buffers,
    )
}

fn compute_selected_expert_from_buffers(
    catalog: &GgufCatalog,
    map: &ExpertMap,
    config: &Qwen3MoeConfig,
    key: &ExpertKey,
    route_weight: f32,
    ffn_input_q8: &[q6::Q8KBlock],
    buffers: &[Vec<u8>],
) -> io::Result<(f32, Vec<f32>)> {
    let weights = catalog
        .expert_weights
        .get(key)
        .ok_or_else(|| invalid_data(format!("missing expert weights for {key:?}")))?;
    let up_bytes = expert_buffer(map, key, buffers, &weights.up)?;
    let gate_bytes = expert_buffer(map, key, buffers, &weights.gate)?;
    let down_bytes = expert_buffer(map, key, buffers, &weights.down)?;
    let hidden_size = config.hidden_size as usize;
    let expert_ff = config.expert_feed_forward_size as usize;
    let up = q6_matvec(up_bytes, expert_ff, hidden_size, ffn_input_q8)?;
    let gate = q6_matvec(gate_bytes, expert_ff, hidden_size, ffn_input_q8)?;
    let activated = swiglu(&gate, &up).map_err(operator_error)?;
    let activated_q8 = q6::quantize_q8_k(&activated)
        .map_err(|error| invalid_data(format!("expert down Q8_K: {error}")))?;
    let down = q6_matvec(down_bytes, hidden_size, expert_ff, &activated_q8)?;
    Ok((route_weight, down))
}

fn compute_experts_dag(
    catalog: &GgufCatalog,
    map: &ExpertMap,
    cache: &ExpertCache<'_>,
    config: &Qwen3MoeConfig,
    selected: &[(usize, f32)],
    keys: &[ExpertKey],
    ffn_input_q8: &[q6::Q8KBlock],
) -> io::Result<Vec<f32>> {
    if selected.len() != keys.len() {
        return Err(invalid_data("expert DAG route/key length differs"));
    }
    let buffers: io::Result<Vec<std::sync::Arc<[Vec<u8>]>>> = keys
        .iter()
        .map(|key| {
            cache
                .get_owned(key)
                .ok_or_else(|| invalid_data(format!("expert {key:?} is not resident")))
        })
        .collect();
    let buffers = buffers?;
    let (projection_sender, projection_receiver) = std::sync::mpsc::channel();
    let (down_sender, down_receiver) = std::sync::mpsc::channel();
    let hidden_size = config.hidden_size as usize;
    let expert_ff = config.expert_feed_forward_size as usize;

    let schedule_result = rayon::scope_fifo(move |scope| -> io::Result<()> {
        for index in 0..keys.len() {
            for role in 0..2usize {
                let sender = projection_sender.clone();
                let buffers = std::sync::Arc::clone(&buffers[index]);
                let key = keys[index];
                scope.spawn_fifo(move |_| {
                    let result = catch_expert_worker(|| -> io::Result<Vec<f32>> {
                        let weights = catalog.expert_weights.get(&key).ok_or_else(|| {
                            invalid_data(format!("missing expert weights for {key:?}"))
                        })?;
                        let wanted = if role == 0 {
                            &weights.up
                        } else {
                            &weights.gate
                        };
                        let bytes = expert_buffer(map, &key, buffers.as_ref(), wanted)?;
                        q6_matvec(bytes, expert_ff, hidden_size, ffn_input_q8)
                    });
                    let _ = sender.send((index, role, result));
                });
            }
        }

        let mut up: Vec<Option<Vec<f32>>> = (0..keys.len()).map(|_| None).collect();
        let mut gate: Vec<Option<Vec<f32>>> = (0..keys.len()).map(|_| None).collect();
        let mut errors: Vec<[Option<io::Error>; 2]> =
            (0..keys.len()).map(|_| [None, None]).collect();
        for _ in 0..keys.len() * 2 {
            let (index, role, result) = projection_receiver
                .recv()
                .map_err(|_| io::Error::other("expert projection worker disconnected"))?;
            match result {
                Ok(values) if role == 0 => up[index] = Some(values),
                Ok(values) => gate[index] = Some(values),
                Err(error) => errors[index][role] = Some(error),
            }
            if up[index].is_some() && gate[index].is_some() {
                let up = up[index].take().expect("checked up projection");
                let gate = gate[index].take().expect("checked gate projection");
                let sender = down_sender.clone();
                let buffers = std::sync::Arc::clone(&buffers[index]);
                let key = keys[index];
                let (expert, route_weight) = selected[index];
                debug_assert_eq!(expert as u32, key.expert);
                scope.spawn_fifo(move |_| {
                    let result = catch_expert_worker(|| -> io::Result<ExpertOutput> {
                        let activated = swiglu(&gate, &up).map_err(operator_error)?;
                        let activated_q8 = q6::quantize_q8_k(&activated)
                            .map_err(|error| invalid_data(format!("expert down Q8_K: {error}")))?;
                        let weights = catalog.expert_weights.get(&key).ok_or_else(|| {
                            invalid_data(format!("missing expert weights for {key:?}"))
                        })?;
                        let down_bytes = expert_buffer(map, &key, buffers.as_ref(), &weights.down)?;
                        let down = q6_matvec(down_bytes, hidden_size, expert_ff, &activated_q8)?;
                        Ok((route_weight, down))
                    });
                    let _ = sender.send((index, result));
                });
            }
        }

        for per_expert in &mut errors {
            for error in per_expert {
                if let Some(error) = error.take() {
                    return Err(error);
                }
            }
        }
        Ok(())
    });
    schedule_result?;

    let mut outputs: Vec<Option<(f32, Vec<f32>)>> = (0..keys.len()).map(|_| None).collect();
    for _ in 0..keys.len() {
        let (index, result) = down_receiver
            .recv()
            .map_err(|_| io::Error::other("expert down worker disconnected"))?;
        outputs[index] = Some(result?);
    }
    let mut moe_output = vec![0.0f32; hidden_size];
    for output in outputs {
        let (route_weight, down) =
            output.ok_or_else(|| invalid_data("expert DAG output slot was not filled"))?;
        for (destination, value) in moe_output.iter_mut().zip(down) {
            *destination += route_weight * value;
        }
    }
    Ok(moe_output)
}

#[allow(clippy::too_many_arguments)]
fn compute_experts_dag_overlapped(
    catalog: &GgufCatalog,
    map: &ExpertMap,
    cache: &mut ExpertCache<'_>,
    config: &Qwen3MoeConfig,
    selected: &[(usize, f32)],
    keys: &[ExpertKey],
    ffn_input_q8: &[q6::Q8KBlock],
    timings: &mut TokenTimings,
) -> io::Result<Vec<f32>> {
    if selected.len() != keys.len() {
        return Err(invalid_data(
            "overlapped expert DAG route/key length differs",
        ));
    }

    let submit_started = Instant::now();
    let mut demand = cache.begin_fetch_layer(keys)?;
    timings.expert_io_submit += submit_started.elapsed();
    let io_wall_started = Instant::now();
    let missing: Vec<bool> = keys.iter().map(|key| demand.is_missing(key)).collect();
    let mut initial_buffers: Vec<Option<SharedExpertBuffers>> =
        (0..keys.len()).map(|_| None).collect();
    for index in (0..keys.len()).filter(|index| !missing[*index]) {
        let Some(buffers) = demand.get_owned(&keys[index]) else {
            let error = invalid_data(format!(
                "resident expert {:?} disappeared before DAG overlap",
                keys[index]
            ));
            let _ = demand.cancel();
            return Err(error);
        };
        initial_buffers[index] = Some(buffers);
    }

    enum DagEvent {
        Projection {
            index: usize,
            role: usize,
            result: io::Result<Vec<f32>>,
        },
        Down {
            index: usize,
            result: io::Result<(f32, Vec<f32>)>,
        },
    }

    let hidden_size = config.hidden_size as usize;
    let expert_ff = config.expert_feed_forward_size as usize;
    let (sender, receiver) = std::sync::mpsc::channel();
    let stage_started = Instant::now();
    let indexed = rayon::scope_fifo(
        move |scope| -> io::Result<(IndexedExpertOutputs, Duration)> {
            let mut buffers = initial_buffers;
            for index in (0..keys.len()).filter(|index| !missing[*index]) {
                for role in 0..2usize {
                    let sender = sender.clone();
                    let expert_buffers = std::sync::Arc::clone(
                        buffers[index]
                            .as_ref()
                            .expect("resident DAG buffer was resolved"),
                    );
                    let key = keys[index];
                    scope.spawn_fifo(move |_| {
                        let result = catch_expert_worker(|| -> io::Result<Vec<f32>> {
                            let weights = catalog.expert_weights.get(&key).ok_or_else(|| {
                                invalid_data(format!("missing expert weights for {key:?}"))
                            })?;
                            let wanted = if role == 0 {
                                &weights.up
                            } else {
                                &weights.gate
                            };
                            let bytes = expert_buffer(map, &key, expert_buffers.as_ref(), wanted)?;
                            q6_matvec(bytes, expert_ff, hidden_size, ffn_input_q8)
                        });
                        let _ = sender.send(DagEvent::Projection {
                            index,
                            role,
                            result,
                        });
                    });
                }
            }

            let missing_total = missing.iter().filter(|missing| **missing).count();
            let mut installed_missing = 0usize;
            let mut io_wall = None;
            if missing_total == 0 {
                io_wall = Some(io_wall_started.elapsed());
            }
            let mut projection_count = vec![0u8; keys.len()];
            let mut terminal = vec![false; keys.len()];
            let mut terminal_count = 0usize;
            let mut up: Vec<Option<Vec<f32>>> = (0..keys.len()).map(|_| None).collect();
            let mut gate: Vec<Option<Vec<f32>>> = (0..keys.len()).map(|_| None).collect();
            let mut errors: Vec<[Option<io::Error>; 3]> =
                (0..keys.len()).map(|_| [None, None, None]).collect();
            let mut outputs: Vec<Option<(f32, Vec<f32>)>> = (0..keys.len()).map(|_| None).collect();

            while terminal_count < keys.len() {
                if installed_missing < missing_total {
                    // Install each miss the moment its own spans land, so a
                    // fast read is never held hostage by the layer's slowest.
                    for ready_key in demand.try_install_ready()? {
                        let index =
                            keys.iter()
                                .position(|key| *key == ready_key)
                                .ok_or_else(|| {
                                    invalid_data(format!(
                                    "installed expert {ready_key:?} is not routed in this layer"
                                ))
                                })?;
                        let expert_buffers = demand.get_owned(&ready_key).ok_or_else(|| {
                            invalid_data(format!(
                                "loaded expert {ready_key:?} is absent after DAG demand fetch"
                            ))
                        })?;
                        buffers[index] = Some(std::sync::Arc::clone(&expert_buffers));
                        installed_missing += 1;
                        if installed_missing == missing_total {
                            io_wall = Some(io_wall_started.elapsed());
                        }
                        for role in 0..2usize {
                            let sender = sender.clone();
                            let expert_buffers = std::sync::Arc::clone(&expert_buffers);
                            let key = ready_key;
                            scope.spawn_fifo(move |_| {
                                let result = catch_expert_worker(|| -> io::Result<Vec<f32>> {
                                    let weights =
                                        catalog.expert_weights.get(&key).ok_or_else(|| {
                                            invalid_data(format!(
                                                "missing expert weights for {key:?}"
                                            ))
                                        })?;
                                    let wanted = if role == 0 {
                                        &weights.up
                                    } else {
                                        &weights.gate
                                    };
                                    let bytes =
                                        expert_buffer(map, &key, expert_buffers.as_ref(), wanted)?;
                                    q6_matvec(bytes, expert_ff, hidden_size, ffn_input_q8)
                                });
                                let _ = sender.send(DagEvent::Projection {
                                    index,
                                    role,
                                    result,
                                });
                            });
                        }
                    }
                }

                match receiver.recv_timeout(Duration::from_micros(50)) {
                    Ok(DagEvent::Projection {
                        index,
                        role,
                        result,
                    }) => {
                        projection_count[index] += 1;
                        match result {
                            Ok(values) if role == 0 => up[index] = Some(values),
                            Ok(values) => gate[index] = Some(values),
                            Err(error) => errors[index][role] = Some(error),
                        }
                        if up[index].is_some() && gate[index].is_some() {
                            let up = up[index].take().expect("checked DAG up projection");
                            let gate = gate[index].take().expect("checked DAG gate projection");
                            let sender = sender.clone();
                            let expert_buffers = std::sync::Arc::clone(
                                buffers[index]
                                    .as_ref()
                                    .expect("DAG expert has buffers before down"),
                            );
                            let key = keys[index];
                            let (expert, route_weight) = selected[index];
                            debug_assert_eq!(expert as u32, key.expert);
                            scope.spawn_fifo(move |_| {
                                let result = catch_expert_worker(|| -> io::Result<ExpertOutput> {
                                    let activated = swiglu(&gate, &up).map_err(operator_error)?;
                                    let activated_q8 =
                                        q6::quantize_q8_k(&activated).map_err(|error| {
                                            invalid_data(format!("expert down Q8_K: {error}"))
                                        })?;
                                    let weights =
                                        catalog.expert_weights.get(&key).ok_or_else(|| {
                                            invalid_data(format!(
                                                "missing expert weights for {key:?}"
                                            ))
                                        })?;
                                    let down_bytes = expert_buffer(
                                        map,
                                        &key,
                                        expert_buffers.as_ref(),
                                        &weights.down,
                                    )?;
                                    let down = q6_matvec(
                                        down_bytes,
                                        hidden_size,
                                        expert_ff,
                                        &activated_q8,
                                    )?;
                                    Ok((route_weight, down))
                                });
                                let _ = sender.send(DagEvent::Down { index, result });
                            });
                        } else if projection_count[index] == 2
                            && errors[index].iter().any(Option::is_some)
                            && !terminal[index]
                        {
                            terminal[index] = true;
                            terminal_count += 1;
                        }
                    }
                    Ok(DagEvent::Down { index, result }) => {
                        match result {
                            Ok(output) => outputs[index] = Some(output),
                            Err(error) => errors[index][2] = Some(error),
                        }
                        if !terminal[index] {
                            terminal[index] = true;
                            terminal_count += 1;
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(io::Error::other("expert DAG workers disconnected"));
                    }
                }
            }

            // All misses were installed incrementally; finish() releases the
            // reservation and the working-set protection without re-waiting.
            demand.finish()?;
            if io_wall.is_none() {
                io_wall = Some(io_wall_started.elapsed());
            }
            for per_expert in &mut errors {
                for error in per_expert {
                    if let Some(error) = error.take() {
                        return Err(error);
                    }
                }
            }
            Ok((
                outputs,
                io_wall.expect("demand fetch is installed before DAG completion"),
            ))
        },
    );
    timings.expert_stage += stage_started.elapsed();
    let (indexed, io_wall) = indexed?;
    timings.expert_io_wall += io_wall;

    let mut moe_output = vec![0.0f32; hidden_size];
    for output in indexed {
        let (route_weight, down) =
            output.ok_or_else(|| invalid_data("overlapped DAG output slot was not filled"))?;
        for (destination, value) in moe_output.iter_mut().zip(down) {
            *destination += route_weight * value;
        }
    }
    Ok(moe_output)
}

fn add_in_place(left: &mut [f32], right: &[f32]) -> io::Result<()> {
    if left.len() != right.len() {
        return Err(invalid_data("residual vectors have different lengths"));
    }
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
    Ok(())
}

fn fingerprint(values: &[f32]) -> VectorFingerprint {
    debug_assert!(values.len() >= 3);
    VectorFingerprint {
        len: values.len(),
        first: [values[0], values[1], values[2]],
        last: [
            values[values.len() - 3],
            values[values.len() - 2],
            values[values.len() - 1],
        ],
        sum: values.iter().map(|value| f64::from(*value)).sum(),
    }
}

fn operator_error(error: impl std::fmt::Display) -> io::Error {
    invalid_data(format!("decoder operator: {error}"))
}

fn invalid_data(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[allow(dead_code)]
fn _tensor_description(tensor: &TensorInfo) -> String {
    format!(
        "{} {:?} type {}",
        tensor.name, tensor.dims, tensor.type_code
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_worker_panic_becomes_an_error_event() {
        let error = catch_expert_worker::<()>(|| panic!("synthetic worker panic")).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert_eq!(error.to_string(), "expert DAG worker panicked");
    }

    #[test]
    fn one_thread_pool_disables_blocking_dag_coordinator() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(|| assert!(!dag_schedule_available()));
    }
}
