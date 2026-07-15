//! ExpertCache (fase 2): byte-budgeted pinned+LRU cache with owned buffers.
//!
//! Two zones, as specified by the study:
//! - pinned: the globally best expert/layer pairs by observed use count, re-ranked
//!   every `rerank_every` tokens (static top-m beats plain LRU by ~5 pp
//!   under Zipf routing);
//! - lru: everything else, evicted strictly by recency.
//!
//! Buffers are plain Vec<u8>: dropping one is a hard RSS release. The cache
//! never exceeds `budget` bytes of payload.

use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::gguf::{ExpertKey, ExpertMap, Span};
use crate::io::{IoPool, ReadBatch};

/// Number of observed tokens before the default constructor enables pinning.
pub const DEFAULT_PIN_WARMUP_TOKENS: u64 = 500;

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Default)]
pub struct FetchStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_faulted: u64,
}

/// Statistics produced only by speculative prefetches.
///
/// Keeping these counters separate from [`FetchStats`] means speculative
/// attempts cannot inflate the demand hit rate or the routing popularity used
/// to select pinned experts.
#[derive(Debug, Default)]
pub struct PrefetchStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_faulted: u64,
    pub completed: u64,
    pub errors: u64,
    pub cancelled: u64,
}

pub struct ExpertCache<'a> {
    map: &'a ExpertMap,
    pool: &'a IoPool,
    budget: u64,
    entries: HashMap<ExpertKey, Entry>,
    resident_bytes: u64,
    in_flight_bytes: u64,
    peak_owned_bytes: u64,
    clock: u64,
    tokens_seen: u64,
    use_counts: HashMap<ExpertKey, u64>,
    current_working_set: HashSet<ExpertKey>,
    /// Desired pinned population, independent of current residency. Keeping
    /// this set is essential: a top expert that was absent during a rerank
    /// must enter the pinned zone as soon as it is faulted back in.
    pinned_keys: HashSet<ExpertKey>,
    pinned_total: usize,
    rerank_every: u64,
    pin_warmup_tokens: u64,
    pinning_active: bool,
    last_rerank_token: u64,
    cache_id: u64,
    next_prefetch_id: u64,
    active_prefetches: HashMap<u64, ActivePrefetch>,
    prefetch_keys: HashSet<ExpertKey>,
    pub stats: FetchStats,
    pub prefetch_stats: PrefetchStats,
}

struct Entry {
    buffers: Arc<[Vec<u8>]>,
    bytes: u64,
    last_use: u64,
    pinned: bool,
}

struct MissingExpert {
    key: ExpertKey,
    span_count: usize,
    bytes: u64,
}

struct ActivePrefetch {
    bytes: u64,
    keys: Vec<ExpertKey>,
}

/// In-flight speculative expert reads.
///
/// A handle must be passed mutably to the originating cache through
/// [`ExpertCache::finish_prefetch`] or [`ExpertCache::cancel_prefetch`].
/// Dropping it cannot release the cache-side byte reservation; this is
/// deliberately conservative (the hard cap remains valid), but future loads
/// may remain blocked by that reservation.
#[must_use = "prefetch handles must be finished or cancelled on their originating cache"]
pub struct PrefetchHandle {
    cache_id: u64,
    id: u64,
    batch: Option<ReadBatch>,
    missing: Vec<MissingExpert>,
    spans: Vec<Span>,
    reserved_bytes: u64,
    requested_experts: usize,
}

impl PrefetchHandle {
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }

    pub fn requested_experts(&self) -> usize {
        self.requested_experts
    }

    pub fn completed_span_count(&mut self) -> io::Result<usize> {
        self.batch_mut()?.completed_count()
    }

    pub fn is_finished(&mut self) -> io::Result<bool> {
        self.batch_mut()?.is_finished()
    }

    fn batch_mut(&mut self) -> io::Result<&mut ReadBatch> {
        self.batch.as_mut().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefetch handle has already been finished or cancelled",
            )
        })
    }
}

/// Internal state of an in-flight demand fetch. The public [`LayerFetch`]
/// guard owns this state together with an exclusive cache borrow, so dropping
/// an unfinished operation can always drain it and release its reservation.
/// One missing expert's in-flight reads. Each miss owns its own batch so it
/// can be installed and computed as soon as *its* spans land, instead of
/// waiting for the slowest miss of the layer.
struct PendingMiss {
    miss: MissingExpert,
    spans: Vec<Span>,
    batch: Option<ReadBatch>,
}

struct LayerFetchHandle {
    cache_id: u64,
    id: u64,
    pending: Vec<PendingMiss>,
    missing_keys: HashSet<ExpertKey>,
    reserved_bytes: u64,
    installed_bytes: u64,
    installed_spans: usize,
    working_set: HashSet<ExpertKey>,
    done: bool,
}

impl LayerFetchHandle {
    /// Whether this expert was absent when the fetch began.
    pub fn is_missing(&self, key: &ExpertKey) -> bool {
        self.missing_keys.contains(key)
    }

    pub fn missing_experts(&self) -> usize {
        self.missing_keys.len()
    }

    pub fn completed_span_count(&mut self) -> io::Result<usize> {
        self.ensure_active()?;
        let mut completed = self.installed_spans;
        for pending in &mut self.pending {
            if let Some(batch) = pending.batch.as_mut() {
                completed += batch.completed_count()?;
            }
        }
        Ok(completed)
    }

    pub fn is_finished(&mut self) -> io::Result<bool> {
        self.ensure_active()?;
        for pending in &mut self.pending {
            if let Some(batch) = pending.batch.as_mut() {
                if !batch.is_finished()? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn ensure_active(&self) -> io::Result<()> {
        if self.done {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer fetch handle has already been finished or cancelled",
            ));
        }
        Ok(())
    }
}

/// RAII guard for one routed layer's asynchronous demand fetch.
///
/// Resident experts remain usable while missing experts are read. The guard
/// holds the cache borrow for the whole overlap window, which prevents a new
/// eviction while compute tasks own cloned payload headers. Dropping an
/// unfinished guard drains the positional reads and releases every protected
/// key and in-flight byte reservation.
#[must_use = "layer fetch guards must remain alive for the overlap window"]
pub struct LayerFetch<'cache, 'model> {
    cache: &'cache mut ExpertCache<'model>,
    handle: Option<LayerFetchHandle>,
}

impl LayerFetch<'_, '_> {
    fn handle(&self) -> io::Result<&LayerFetchHandle> {
        self.handle.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer fetch has already been finished or cancelled",
            )
        })
    }

    fn handle_mut(&mut self) -> io::Result<&mut LayerFetchHandle> {
        self.handle.as_mut().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer fetch has already been finished or cancelled",
            )
        })
    }

    pub fn is_missing(&self, key: &ExpertKey) -> bool {
        self.handle
            .as_ref()
            .is_some_and(|handle| handle.is_missing(key))
    }

    pub fn missing_experts(&self) -> usize {
        self.handle
            .as_ref()
            .map_or(0, LayerFetchHandle::missing_experts)
    }

    pub fn completed_span_count(&mut self) -> io::Result<usize> {
        self.handle_mut()?.completed_span_count()
    }

    pub fn is_finished(&mut self) -> io::Result<bool> {
        self.handle_mut()?.is_finished()
    }

    pub fn get(&self, key: &ExpertKey) -> Option<&[Vec<u8>]> {
        self.cache.get(key)
    }

    pub(crate) fn get_owned(&self, key: &ExpertKey) -> Option<Arc<[Vec<u8>]>> {
        self.cache.get_owned(key)
    }

    pub fn owned_bytes(&self) -> u64 {
        self.cache.owned_bytes()
    }

    /// Install every miss whose reads already completed, without blocking.
    /// Returns the keys that became resident in this call.
    pub fn try_install_ready(&mut self) -> io::Result<Vec<ExpertKey>> {
        self.handle()?;
        let handle = self
            .handle
            .as_mut()
            .expect("a validated layer fetch still owns its handle");
        self.cache.try_install_ready_handle(handle)
    }

    pub fn finish(&mut self) -> io::Result<()> {
        self.handle()?;
        let result = {
            let handle = self
                .handle
                .as_mut()
                .expect("a validated layer fetch still owns its handle");
            self.cache.finish_fetch_layer_handle(handle)
        };
        if self.handle.as_ref().is_some_and(|handle| handle.done) {
            self.handle = None;
        }
        result
    }

    pub fn cancel(&mut self) -> io::Result<()> {
        self.handle()?;
        let result = {
            let handle = self
                .handle
                .as_mut()
                .expect("a validated layer fetch still owns its handle");
            self.cache.cancel_fetch_layer_handle(handle)
        };
        if self.handle.as_ref().is_some_and(|handle| handle.done) {
            self.handle = None;
        }
        result
    }
}

impl Drop for LayerFetch<'_, '_> {
    fn drop(&mut self) {
        if let Some(mut handle) = self.handle.take() {
            let _ = self.cache.cancel_fetch_layer_handle(&mut handle);
        }
    }
}

impl<'a> ExpertCache<'a> {
    pub fn new(
        map: &'a ExpertMap,
        pool: &'a IoPool,
        budget: u64,
        pinned_fraction: f64,
        rerank_every: u64,
    ) -> Self {
        Self::new_with_warmup(
            map,
            pool,
            budget,
            pinned_fraction,
            rerank_every,
            DEFAULT_PIN_WARMUP_TOKENS,
        )
    }

    /// Construct a cache with an explicit pinning warm-up period.
    ///
    /// `new` remains source-compatible and uses
    /// [`DEFAULT_PIN_WARMUP_TOKENS`]. A value of zero here enables pinning at
    /// the first `end_token`; `rerank_every == 0` still disables pinning.
    pub fn new_with_warmup(
        map: &'a ExpertMap,
        pool: &'a IoPool,
        budget: u64,
        pinned_fraction: f64,
        rerank_every: u64,
        pin_warmup_tokens: u64,
    ) -> Self {
        let budget_slices = budget / map.slice_bytes.max(1);
        Self {
            map,
            pool,
            budget,
            entries: HashMap::new(),
            resident_bytes: 0,
            in_flight_bytes: 0,
            peak_owned_bytes: 0,
            clock: 0,
            tokens_seen: 0,
            use_counts: HashMap::new(),
            current_working_set: HashSet::new(),
            pinned_keys: HashSet::new(),
            pinned_total: ((budget_slices as f64 * pinned_fraction) as usize).min(map.slices.len()),
            rerank_every,
            pin_warmup_tokens,
            pinning_active: false,
            last_rerank_token: 0,
            cache_id: NEXT_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            next_prefetch_id: 1,
            active_prefetches: HashMap::new(),
            prefetch_keys: HashSet::new(),
            stats: FetchStats::default(),
            prefetch_stats: PrefetchStats::default(),
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// Bytes reserved for demand reads and speculative prefetches that have
    /// not yet transferred ownership into resident entries.
    pub fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes
    }

    /// Bytes currently owned by resident entries plus reads in progress.
    pub fn owned_bytes(&self) -> u64 {
        self.resident_bytes
            .checked_add(self.in_flight_bytes)
            .expect("cache byte accounting overflow")
    }

    /// Highest value observed for [`Self::owned_bytes`].
    pub fn peak_owned_bytes(&self) -> u64 {
        self.peak_owned_bytes
    }

    /// Whether a currently resident entry belongs to the pinned zone.
    pub fn is_pinned(&self, key: &ExpertKey) -> bool {
        self.entries.get(key).is_some_and(|entry| entry.pinned)
    }

    /// Fetch all experts of one layer step and wait until every miss is ready.
    pub fn fetch_layer(&mut self, keys: &[ExpertKey]) -> io::Result<()> {
        let mut handle = self.begin_fetch_layer(keys)?;
        handle.finish()
    }

    /// Start the demand reads for a layer without waiting for misses.
    ///
    /// Experts for which [`LayerFetch::is_missing`] is false remain resident
    /// and may be computed before [`LayerFetch::finish`].
    pub fn begin_fetch_layer<'cache>(
        &'cache mut self,
        keys: &[ExpertKey],
    ) -> io::Result<LayerFetch<'cache, 'a>> {
        let handle = self.begin_fetch_layer_handle(keys)?;
        Ok(LayerFetch {
            cache: self,
            handle: Some(handle),
        })
    }

    fn begin_fetch_layer_handle(&mut self, keys: &[ExpertKey]) -> io::Result<LayerFetchHandle> {
        // Keep the first occurrence so malformed/replayed traces cannot load
        // and account the same expert more than once in a single fetch.
        let mut seen = HashSet::with_capacity(keys.len());
        let unique_keys: Vec<ExpertKey> = keys
            .iter()
            .copied()
            .filter(|key| seen.insert(*key))
            .collect();

        if let Some(key) = unique_keys
            .iter()
            .find(|key| self.prefetch_keys.contains(key))
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "expert ({}, {}) has an unfinished prefetch; finish or cancel it first",
                    key.layer, key.expert
                ),
            ));
        }

        // Validate the complete requested working set before changing cache
        // state. Every requested expert must remain resident when this method
        // returns, so a set larger than the budget is impossible to satisfy.
        let mut working_set_bytes = 0u64;
        let mut missing = Vec::new();
        let mut missing_bytes = 0u64;
        for key in &unique_keys {
            let spans = self.map.slices.get(key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown expert ({}, {})", key.layer, key.expert),
                )
            })?;
            let bytes = spans.iter().try_fold(0u64, |total, span| {
                total.checked_add(span.len).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "expert span size overflows u64")
                })
            })?;
            working_set_bytes = working_set_bytes.checked_add(bytes).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "working set size overflows u64",
                )
            })?;
            if !self.entries.contains_key(key) {
                missing_bytes = missing_bytes.checked_add(bytes).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "miss size overflows u64")
                })?;
                missing.push(MissingExpert {
                    key: *key,
                    span_count: spans.len(),
                    bytes,
                });
            }
        }
        if working_set_bytes > self.budget {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "requested working set ({working_set_bytes} bytes) exceeds cache budget ({} bytes)",
                    self.budget
                ),
            ));
        }

        self.clock = self.clock.saturating_add(1);
        for key in &unique_keys {
            let count = self.use_counts.entry(*key).or_insert(0);
            *count = count.saturating_add(1);
            if let Some(entry) = self.entries.get_mut(key) {
                entry.last_use = self.clock;
                self.stats.hits = self.stats.hits.saturating_add(1);
            }
        }
        self.stats.misses = self.stats.misses.saturating_add(missing.len() as u64);
        let id = self.next_prefetch_id;
        self.next_prefetch_id = self
            .next_prefetch_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("load identifier overflow"))?;

        // Open enough room before IoPool allocates any payload. Hits from this
        // request are protected; pinned entries are preferred but are still
        // eligible when evicting them is necessary to enforce the ceiling.
        self.reserve_for_load(missing_bytes, &seen, "demand fetch")?;
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_add(missing_bytes)
            .expect("in-flight byte accounting overflow");
        self.record_peak();

        // One batch per missing expert: each miss becomes computable the
        // moment its own spans complete, independent of the other misses.
        let mut pending: Vec<PendingMiss> = Vec::with_capacity(missing.len());
        for miss in missing {
            let spans: Vec<Span> = self.map.slices[&miss.key].to_vec();
            match self.pool.submit_spans(&spans) {
                Ok(batch) => pending.push(PendingMiss {
                    miss,
                    spans,
                    batch: Some(batch),
                }),
                Err(error) => {
                    // Drain what was already submitted, then release.
                    for started in &mut pending {
                        if let Some(batch) = started.batch.take() {
                            let _ = batch.wait();
                        }
                    }
                    self.release_in_flight(missing_bytes);
                    return Err(error);
                }
            }
        }
        self.prefetch_keys.extend(unique_keys.iter().copied());
        let previous = self.active_prefetches.insert(
            id,
            ActivePrefetch {
                bytes: missing_bytes,
                keys: unique_keys,
            },
        );
        debug_assert!(previous.is_none());
        let missing_keys = pending.iter().map(|pending| pending.miss.key).collect();
        Ok(LayerFetchHandle {
            cache_id: self.cache_id,
            id,
            pending,
            missing_keys,
            reserved_bytes: missing_bytes,
            installed_bytes: 0,
            installed_spans: 0,
            working_set: seen,
            done: false,
        })
    }

    /// Move one completed miss into the resident set. The caller guarantees
    /// its batch finished; `loaded` are the buffers in span order.
    fn install_layer_miss(
        &mut self,
        miss: &MissingExpert,
        spans: &[Span],
        loaded: Vec<Vec<u8>>,
    ) -> io::Result<()> {
        let invalid_layout = loaded.len() != spans.len()
            || loaded
                .iter()
                .zip(spans)
                .any(|(buffer, span)| buffer.len() as u64 != span.len)
            || self.entries.contains_key(&miss.key);
        if invalid_layout {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "demand fetch returned duplicate or incorrectly sized expert buffers",
            ));
        }
        self.resident_bytes = self
            .resident_bytes
            .checked_add(miss.bytes)
            .expect("resident byte accounting overflow");
        self.release_in_flight(miss.bytes);
        let previous = self.entries.insert(
            miss.key,
            Entry {
                buffers: loaded.into(),
                bytes: miss.bytes,
                last_use: self.clock,
                pinned: self.pinned_keys.contains(&miss.key),
            },
        );
        debug_assert!(previous.is_none(), "a cache miss replaced a resident entry");
        self.stats.bytes_faulted = self.stats.bytes_faulted.saturating_add(miss.bytes);
        debug_assert!(self.owned_bytes() <= self.budget);
        Ok(())
    }

    /// Install every miss whose own reads completed, without blocking on the
    /// ones still in flight. Returns the newly resident keys.
    fn try_install_ready_handle(
        &mut self,
        handle: &mut LayerFetchHandle,
    ) -> io::Result<Vec<ExpertKey>> {
        self.validate_layer_fetch_handle(handle)?;
        let mut ready = Vec::new();
        for pending in &mut handle.pending {
            let Some(batch) = pending.batch.as_mut() else {
                continue;
            };
            if !batch.is_finished()? {
                continue;
            }
            let batch = pending
                .batch
                .take()
                .expect("finished pending miss still owns its batch");
            let loaded = batch.wait()?;
            self.install_layer_miss(&pending.miss, &pending.spans, loaded)?;
            handle.installed_bytes += pending.miss.bytes;
            handle.installed_spans += pending.spans.len();
            ready.push(pending.miss.key);
        }
        Ok(ready)
    }

    /// Wait for a demand batch and make every routed expert resident.
    fn finish_fetch_layer_handle(&mut self, handle: &mut LayerFetchHandle) -> io::Result<()> {
        self.validate_layer_fetch_handle(handle)?;
        let id = handle.id;
        let reserved_bytes = handle.reserved_bytes;
        for index in 0..handle.pending.len() {
            let Some(batch) = handle.pending[index].batch.take() else {
                continue;
            };
            let outcome = batch.wait().and_then(|loaded| {
                self.install_layer_miss(
                    &handle.pending[index].miss,
                    &handle.pending[index].spans,
                    loaded,
                )
            });
            match outcome {
                Ok(()) => {
                    handle.installed_bytes += handle.pending[index].miss.bytes;
                    handle.installed_spans += handle.pending[index].spans.len();
                }
                Err(error) => {
                    // Drain the misses still in flight before releasing the
                    // reservation, so no worker writes into freed accounting.
                    for rest in &mut handle.pending[index + 1..] {
                        if let Some(batch) = rest.batch.take() {
                            let _ = batch.wait();
                        }
                    }
                    self.abandon_layer_fetch(handle, id, reserved_bytes);
                    return Err(error);
                }
            }
        }
        self.remove_prefetch_protection(id, reserved_bytes);
        self.current_working_set = std::mem::take(&mut handle.working_set);
        handle.done = true;
        debug_assert_eq!(handle.installed_bytes, reserved_bytes);
        debug_assert!(self.owned_bytes() <= self.budget);
        Ok(())
    }

    /// Drain a failed demand batch and release its hard-budget reservation.
    /// Misses already installed incrementally stay resident; only the bytes
    /// still in flight are released.
    fn cancel_fetch_layer_handle(&mut self, handle: &mut LayerFetchHandle) -> io::Result<()> {
        self.validate_layer_fetch_handle(handle)?;
        let id = handle.id;
        let reserved_bytes = handle.reserved_bytes;
        let mut result = Ok(());
        for pending in &mut handle.pending {
            if let Some(batch) = pending.batch.take() {
                if let Err(error) = batch.wait() {
                    result = Err(error);
                }
            }
        }
        self.abandon_layer_fetch(handle, id, reserved_bytes);
        result
    }

    /// Release the reservation of a fetch that will not complete normally.
    fn abandon_layer_fetch(&mut self, handle: &mut LayerFetchHandle, id: u64, reserved: u64) {
        self.remove_prefetch_protection(id, reserved);
        self.release_in_flight(reserved - handle.installed_bytes);
        handle.done = true;
    }

    /// Borrow the resident buffers of an expert (must have been fetched).
    pub fn get(&self, key: &ExpertKey) -> Option<&[Vec<u8>]> {
        self.entries.get(key).map(|entry| entry.buffers.as_ref())
    }

    /// Clone only the small ownership header, never the expert payload.
    /// Current-layer entries remain protected in the cache while this handle
    /// is used, so hard-budget accounting continues to include their bytes.
    pub(crate) fn get_owned(&self, key: &ExpertKey) -> Option<Arc<[Vec<u8>]>> {
        self.entries
            .get(key)
            .map(|entry| Arc::clone(&entry.buffers))
    }

    /// Begin speculative reads without waiting for them.
    ///
    /// The most recently fetched demand working set is protected while space
    /// is reserved. Resident hits are also protected until the returned
    /// handle is finished or cancelled. Prefetch does not update demand
    /// counters or routing popularity.
    pub fn begin_prefetch(&mut self, keys: &[ExpertKey]) -> io::Result<PrefetchHandle> {
        let mut seen = HashSet::with_capacity(keys.len());
        let unique_keys: Vec<ExpertKey> = keys
            .iter()
            .copied()
            .filter(|key| seen.insert(*key))
            .collect();
        if let Some(key) = unique_keys
            .iter()
            .find(|key| self.prefetch_keys.contains(key))
        {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "expert ({}, {}) already belongs to an unfinished prefetch",
                    key.layer, key.expert
                ),
            ));
        }

        let mut missing = Vec::new();
        let mut missing_bytes = 0u64;
        let mut hit_count = 0u64;
        for key in &unique_keys {
            let spans = self.map.slices.get(key).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown expert ({}, {})", key.layer, key.expert),
                )
            })?;
            if self.entries.contains_key(key) {
                hit_count = hit_count.saturating_add(1);
                continue;
            }
            let bytes = spans.iter().try_fold(0u64, |total, span| {
                total.checked_add(span.len).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "expert span size overflows u64")
                })
            })?;
            missing_bytes = missing_bytes.checked_add(bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "prefetch size overflows u64")
            })?;
            missing.push(MissingExpert {
                key: *key,
                span_count: spans.len(),
                bytes,
            });
        }

        let id = self.next_prefetch_id;
        self.next_prefetch_id = self
            .next_prefetch_id
            .checked_add(1)
            .ok_or_else(|| io::Error::other("prefetch identifier overflow"))?;
        let mut protected = self.current_working_set.clone();
        protected.extend(unique_keys.iter().copied());
        self.reserve_for_load(missing_bytes, &protected, "speculative prefetch")?;
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_add(missing_bytes)
            .expect("in-flight byte accounting overflow");
        self.record_peak();

        let mut spans = Vec::new();
        for miss in &missing {
            spans.extend(self.map.slices[&miss.key].iter().cloned());
        }
        let batch = match self.pool.submit_spans(&spans) {
            Ok(batch) => batch,
            Err(error) => {
                self.release_in_flight(missing_bytes);
                return Err(error);
            }
        };

        self.prefetch_keys.extend(unique_keys.iter().copied());
        let previous = self.active_prefetches.insert(
            id,
            ActivePrefetch {
                bytes: missing_bytes,
                keys: unique_keys.clone(),
            },
        );
        debug_assert!(previous.is_none());
        self.prefetch_stats.hits = self.prefetch_stats.hits.saturating_add(hit_count);
        self.prefetch_stats.misses = self
            .prefetch_stats
            .misses
            .saturating_add(missing.len() as u64);

        Ok(PrefetchHandle {
            cache_id: self.cache_id,
            id,
            batch: Some(batch),
            missing,
            spans,
            reserved_bytes: missing_bytes,
            requested_experts: unique_keys.len(),
        })
    }

    /// Wait for a speculative batch and install its experts atomically with
    /// respect to the byte reservation.
    pub fn finish_prefetch(&mut self, handle: &mut PrefetchHandle) -> io::Result<()> {
        self.validate_prefetch_handle(handle)?;
        // Validation happens before the one-shot fields are taken. If a caller
        // accidentally presents this handle to another cache, it remains
        // usable on its origin instead of leaking the origin's reservation.
        let id = handle.id;
        let reserved_bytes = handle.reserved_bytes;
        let batch = handle
            .batch
            .take()
            .expect("an active prefetch handle owns its read batch");
        let missing = std::mem::take(&mut handle.missing);
        let spans = std::mem::take(&mut handle.spans);
        let loaded = match batch.wait() {
            Ok(loaded) => loaded,
            Err(error) => {
                self.release_prefetch(id, reserved_bytes);
                self.prefetch_stats.errors = self.prefetch_stats.errors.saturating_add(1);
                return Err(error);
            }
        };
        let invalid_layout = loaded.len() != spans.len()
            || loaded
                .iter()
                .zip(&spans)
                .any(|(buffer, span)| buffer.len() as u64 != span.len)
            || missing
                .iter()
                .any(|miss| self.entries.contains_key(&miss.key));
        if invalid_layout {
            self.release_prefetch(id, reserved_bytes);
            self.prefetch_stats.errors = self.prefetch_stats.errors.saturating_add(1);
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "prefetch returned duplicate or incorrectly sized expert buffers",
            ));
        }

        self.remove_prefetch_protection(id, reserved_bytes);
        let mut buffers = loaded.into_iter();
        for miss in missing {
            let expert_buffers: Vec<Vec<u8>> = (&mut buffers).take(miss.span_count).collect();
            self.resident_bytes = self
                .resident_bytes
                .checked_add(miss.bytes)
                .expect("resident byte accounting overflow");
            self.release_in_flight(miss.bytes);
            let previous = self.entries.insert(
                miss.key,
                Entry {
                    buffers: expert_buffers.into(),
                    bytes: miss.bytes,
                    // Speculation must not make an expert artificially hot.
                    last_use: 0,
                    pinned: self.pinned_keys.contains(&miss.key),
                },
            );
            debug_assert!(previous.is_none());
        }
        debug_assert!(buffers.next().is_none());
        self.prefetch_stats.bytes_faulted = self
            .prefetch_stats
            .bytes_faulted
            .saturating_add(reserved_bytes);
        if reserved_bytes > 0 {
            self.prefetch_stats.completed = self.prefetch_stats.completed.saturating_add(1);
        }
        debug_assert!(self.owned_bytes() <= self.budget);
        Ok(())
    }

    /// Cancel a speculative batch and release its reservation.
    ///
    /// Positional reads already running cannot be interrupted, so cancellation
    /// waits for the worker batch and discards its buffers before releasing
    /// bytes. This preserves the hard cap for subsequent loads.
    pub fn cancel_prefetch(&mut self, handle: &mut PrefetchHandle) -> io::Result<()> {
        self.validate_prefetch_handle(handle)?;
        let id = handle.id;
        let reserved_bytes = handle.reserved_bytes;
        let batch = handle
            .batch
            .take()
            .expect("an active prefetch handle owns its read batch");
        let result = batch.wait().map(|_| ());
        self.release_prefetch(id, reserved_bytes);
        self.prefetch_stats.cancelled = self.prefetch_stats.cancelled.saturating_add(1);
        if result.is_err() {
            self.prefetch_stats.errors = self.prefetch_stats.errors.saturating_add(1);
        }
        result
    }

    /// Desired pinned experts for `layer`, hottest first with `ExpertKey` as
    /// a deterministic tie-breaker. Candidates remain visible even while not
    /// resident, which makes this suitable for speculative prefetch planning.
    pub fn pinned_keys_for_layer(&self, layer: u32) -> Vec<ExpertKey> {
        let mut keys: Vec<ExpertKey> = self
            .pinned_keys
            .iter()
            .copied()
            .filter(|key| key.layer == layer)
            .collect();
        keys.sort_by_key(|key| {
            (
                Reverse(self.use_counts.get(key).copied().unwrap_or(0)),
                *key,
            )
        });
        keys
    }

    /// Monotonic identifier of the currently desired pinned population.
    /// Zero means pinning has not completed its warmup yet. A decoder can use
    /// this to avoid resubmitting already-resident candidates on every token.
    pub fn pin_generation(&self) -> u64 {
        if self.pinning_active {
            self.last_rerank_token
        } else {
            0
        }
    }

    pub fn end_token(&mut self) {
        self.tokens_seen = self.tokens_seen.saturating_add(1);
        if self.rerank_every == 0 || self.pinned_total == 0 {
            return;
        }
        if !self.pinning_active {
            if self.tokens_seen < self.pin_warmup_tokens {
                return;
            }
            self.pinning_active = true;
            self.last_rerank_token = self.tokens_seen;
            self.rerank_pins();
            return;
        }
        if self.tokens_seen.saturating_sub(self.last_rerank_token) >= self.rerank_every {
            self.last_rerank_token = self.tokens_seen;
            self.rerank_pins();
        }
    }

    fn record_peak(&mut self) {
        let owned = self.owned_bytes();
        self.peak_owned_bytes = self.peak_owned_bytes.max(owned);
        debug_assert!(owned <= self.budget);
    }

    fn release_in_flight(&mut self, bytes: u64) {
        self.in_flight_bytes = self
            .in_flight_bytes
            .checked_sub(bytes)
            .expect("in-flight byte accounting underflow");
    }

    fn validate_prefetch_handle(&self, handle: &PrefetchHandle) -> io::Result<()> {
        let active = self.active_prefetches.get(&handle.id);
        if handle.cache_id != self.cache_id
            || active.is_none_or(|prefetch| prefetch.bytes != handle.reserved_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "prefetch handle does not belong to this cache or is no longer active",
            ));
        }
        Ok(())
    }

    fn validate_layer_fetch_handle(&self, handle: &LayerFetchHandle) -> io::Result<()> {
        let active = self.active_prefetches.get(&handle.id);
        if handle.cache_id != self.cache_id
            || handle.done
            || active.is_none_or(|load| load.bytes != handle.reserved_bytes)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "layer fetch handle does not belong to this cache or is no longer active",
            ));
        }
        Ok(())
    }

    fn remove_prefetch_protection(&mut self, id: u64, expected_bytes: u64) {
        let active = self
            .active_prefetches
            .remove(&id)
            .expect("validated prefetch reservation disappeared");
        debug_assert_eq!(active.bytes, expected_bytes);
        for key in active.keys {
            let removed = self.prefetch_keys.remove(&key);
            debug_assert!(removed);
        }
    }

    fn release_prefetch(&mut self, id: u64, bytes: u64) {
        self.remove_prefetch_protection(id, bytes);
        self.release_in_flight(bytes);
    }

    fn reserve_for_load(
        &mut self,
        missing_bytes: u64,
        requested: &HashSet<ExpertKey>,
        operation: &str,
    ) -> io::Result<()> {
        let resident_limit = self
            .budget
            .checked_sub(self.in_flight_bytes)
            .and_then(|available| available.checked_sub(missing_bytes))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::WouldBlock,
                    format!(
                        "{operation} cannot fit beside {} in-flight bytes under the {} byte budget",
                        self.in_flight_bytes, self.budget
                    ),
                )
            })?;
        let bytes_to_free = self.resident_bytes.saturating_sub(resident_limit);
        if bytes_to_free == 0 {
            return Ok(());
        }

        let mut candidates: Vec<(ExpertKey, bool, u64, u64)> = self
            .entries
            .iter()
            .filter(|(key, entry)| {
                !requested.contains(key)
                    && !self.prefetch_keys.contains(key)
                    && Arc::strong_count(&entry.buffers) == 1
            })
            .map(|(key, entry)| (*key, entry.pinned, entry.last_use, entry.bytes))
            .collect();
        // `false < true`: evict LRU entries first, then pinned LRU entries if
        // pinning would otherwise violate the hard cap.
        candidates.sort_by_key(|(key, pinned, last_use, _)| (*pinned, *last_use, *key));
        let mut victims = Vec::new();
        let mut reclaimable = 0u64;
        for (key, _, _, bytes) in candidates {
            victims.push(key);
            reclaimable = reclaimable.checked_add(bytes).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "eviction bytes overflow u64")
            })?;
            if reclaimable >= bytes_to_free {
                break;
            }
        }
        if reclaimable < bytes_to_free {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                format!(
                    "{operation} needs {bytes_to_free} eviction bytes, but the current working set leaves only {reclaimable} bytes reclaimable"
                ),
            ));
        }

        for key in victims {
            let entry = self
                .entries
                .remove(&key)
                .expect("selected eviction victim disappeared");
            self.resident_bytes = self
                .resident_bytes
                .checked_sub(entry.bytes)
                .expect("resident byte accounting underflow");
            // Dropping `entry` here releases all of its owned Vec buffers
            // before any miss buffer is allocated.
        }
        Ok(())
    }

    /// Re-rank the pinned zone globally by marginal observed benefit.
    ///
    /// Every expert slice has the same encoded size in this model, so taking
    /// the global top-N is the exact static knapsack solution. A fixed quota
    /// per layer wastes slots on flatter layers while excluding more valuable
    /// experts from skewed layers.
    fn rerank_pins(&mut self) {
        if self.pinned_total == 0 {
            return;
        }
        let mut experts: Vec<(ExpertKey, u64)> = self
            .use_counts
            .iter()
            .map(|(key, count)| (*key, *count))
            .collect();
        experts.sort_by_key(|(key, count)| (Reverse(*count), *key));
        let pinned_set: HashSet<ExpertKey> = experts
            .into_iter()
            .take(self.pinned_total)
            .map(|(key, _)| key)
            .collect();
        for (key, entry) in self.entries.iter_mut() {
            entry.pinned = pinned_set.contains(key);
        }
        self.pinned_keys = pinned_set;
    }
}

#[cfg(test)]
mod lease_tests {
    use std::collections::BTreeMap;
    use std::fs;

    use super::*;

    #[test]
    fn cloned_payload_is_not_evicted_or_subtracted_until_released() {
        let path = std::env::temp_dir().join(format!(
            "moe-cache-lease-{}-{}.bin",
            std::process::id(),
            NEXT_CACHE_ID.load(Ordering::Relaxed)
        ));
        fs::write(&path, (0u8..16).collect::<Vec<_>>()).unwrap();
        let first = ExpertKey {
            layer: 0,
            expert: 0,
        };
        let second = ExpertKey {
            layer: 0,
            expert: 1,
        };
        let map = ExpertMap {
            dense_bytes: 0,
            expert_bytes: 16,
            n_layers: 1,
            n_expert: 2,
            slice_bytes: 8,
            slices: BTreeMap::from([
                (first, vec![Span { offset: 0, len: 8 }]),
                (second, vec![Span { offset: 8, len: 8 }]),
            ]),
        };
        let pool = IoPool::open(&path, 1, false).unwrap();
        let mut cache = ExpertCache::new(&map, &pool, 8, 0.0, 0);
        cache.fetch_layer(&[first]).unwrap();

        let lease = cache.get_owned(&first).unwrap();
        let error = cache.fetch_layer(&[second]).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
        assert_eq!(cache.resident_bytes(), 8);
        assert!(cache.get(&first).is_some());

        drop(lease);
        cache.fetch_layer(&[second]).unwrap();
        assert!(cache.get(&first).is_none());
        assert!(cache.get(&second).is_some());
        assert_eq!(cache.owned_bytes(), 8);
        fs::remove_file(path).ok();
    }
}
