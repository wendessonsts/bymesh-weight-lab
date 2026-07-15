use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use bymesh_moe_runtime::cache::{ExpertCache, DEFAULT_PIN_WARMUP_TOKENS};
use bymesh_moe_runtime::gguf::{ExpertKey, ExpertMap, Span};
use bymesh_moe_runtime::io::IoPool;

const EXPERT_BYTES: u64 = 16;
const SPAN_BYTES: u64 = 8;

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    dir: PathBuf,
    path: PathBuf,
    map: ExpertMap,
    payload: Vec<u8>,
}

impl Fixture {
    fn new(experts: u32) -> Self {
        let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "moe-cache-hardening-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("experts.bin");
        let payload: Vec<u8> = (0..experts as u64 * EXPERT_BYTES)
            .map(|index| (index.wrapping_mul(37).wrapping_add(11) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &payload).unwrap();

        let mut slices = BTreeMap::new();
        for expert in 0..experts {
            let offset = expert as u64 * EXPERT_BYTES;
            slices.insert(
                ExpertKey { layer: 0, expert },
                vec![
                    Span {
                        offset,
                        len: SPAN_BYTES,
                    },
                    Span {
                        offset: offset + SPAN_BYTES,
                        len: SPAN_BYTES,
                    },
                ],
            );
        }
        let expert_bytes = experts as u64 * EXPERT_BYTES;
        let map = ExpertMap {
            dense_bytes: 0,
            expert_bytes,
            n_layers: 1,
            n_expert: experts,
            slice_bytes: EXPERT_BYTES,
            slices,
        };

        Self {
            dir,
            path,
            map,
            payload,
        }
    }

    fn key(expert: u32) -> ExpertKey {
        ExpertKey { layer: 0, expert }
    }

    fn expected(&self, expert: u32) -> &[u8] {
        let start = expert as usize * EXPERT_BYTES as usize;
        &self.payload[start..start + EXPERT_BYTES as usize]
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

#[test]
fn reusable_pread_buffer_is_exact_and_empty_after_short_read() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let key = Fixture::key(2);
    let span = &fixture.map.slices[&key][0];
    let mut buffer = vec![0xff; 3];

    pool.read_span_into(span, &mut buffer).unwrap();
    assert_eq!(buffer, fixture.expected(2)[..SPAN_BYTES as usize]);

    let short = Span {
        offset: fixture.payload.len() as u64 - 4,
        len: 8,
    };
    let error = pool.read_span_into(&short, &mut buffer).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(
        buffer.is_empty(),
        "partially initialized bytes became visible"
    );
}

#[test]
fn duplicate_keys_are_counted_and_loaded_once() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let key = Fixture::key(0);
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);

    cache.fetch_layer(&[key, key, key]).unwrap();
    assert_eq!(cache.stats.misses, 1);
    assert_eq!(cache.stats.bytes_faulted, EXPERT_BYTES);
    assert_eq!(cache.resident_bytes(), EXPERT_BYTES);
    assert_eq!(cache.peak_owned_bytes(), EXPERT_BYTES);
    assert_eq!(cache.get(&key).unwrap().concat(), fixture.expected(0));

    cache.fetch_layer(&[key, key]).unwrap();
    assert_eq!(
        cache.stats.hits, 1,
        "duplicate hits must be deduplicated too"
    );
    assert_eq!(cache.stats.misses, 1);
}

#[test]
fn oversized_working_set_is_rejected_before_cache_mutation() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let first = Fixture::key(0);
    let second = Fixture::key(1);
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);
    cache.fetch_layer(&[first]).unwrap();
    let misses_before = cache.stats.misses;
    let faulted_before = cache.stats.bytes_faulted;

    let error = cache.fetch_layer(&[first, second]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert!(error.to_string().contains("working set"));
    assert_eq!(cache.stats.misses, misses_before);
    assert_eq!(cache.stats.bytes_faulted, faulted_before);
    assert!(cache.get(&first).is_some());
    assert!(cache.get(&second).is_none());
    assert_eq!(cache.resident_bytes(), EXPERT_BYTES);
    assert_eq!(cache.peak_owned_bytes(), EXPERT_BYTES);
}

#[test]
fn misses_are_reserved_before_io_and_peak_includes_in_flight_bytes() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let first = Fixture::key(0);
    let retained = Fixture::key(1);
    let replacement = Fixture::key(2);
    let budget = 2 * EXPERT_BYTES;
    let mut cache = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);

    cache.fetch_layer(&[first, retained]).unwrap();
    cache.fetch_layer(&[retained, replacement]).unwrap();

    assert!(
        cache.get(&first).is_none(),
        "old LRU entry was not evicted first"
    );
    assert!(cache.get(&retained).is_some());
    assert!(cache.get(&replacement).is_some());
    assert_eq!(cache.resident_bytes(), budget);
    assert_eq!(cache.owned_bytes(), budget);
    assert_eq!(cache.peak_owned_bytes(), budget);
}

#[test]
fn asynchronous_demand_keeps_hits_usable_and_installs_misses_under_cap() {
    let fixture = Fixture::new(3);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let hit = Fixture::key(0);
    let missing = Fixture::key(1);
    let budget = 2 * EXPERT_BYTES;
    let mut cache = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);
    cache.fetch_layer(&[hit]).unwrap();

    let mut handle = cache.begin_fetch_layer(&[hit, missing]).unwrap();
    assert!(!handle.is_missing(&hit));
    assert!(handle.is_missing(&missing));
    assert_eq!(handle.missing_experts(), 1);
    assert_eq!(
        handle.get(&hit).expect("hit remains borrowable").concat(),
        fixture.expected(0)
    );
    assert_eq!(handle.owned_bytes(), budget);
    assert!(handle.get(&missing).is_none());

    handle.finish().unwrap();
    assert_eq!(handle.get(&missing).unwrap().concat(), fixture.expected(1));
    drop(handle);
    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.resident_bytes(), budget);
    assert!(cache.peak_owned_bytes() <= budget);
}

#[test]
fn dropping_asynchronous_demand_releases_reservation_and_protection() {
    let fixture = Fixture::new(3);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let hit = Fixture::key(0);
    let cancelled = Fixture::key(1);
    let replacement = Fixture::key(2);
    let mut cache = ExpertCache::new(&fixture.map, &pool, 2 * EXPERT_BYTES, 0.0, 0);
    cache.fetch_layer(&[hit]).unwrap();

    let handle = cache.begin_fetch_layer(&[hit, cancelled]).unwrap();
    assert_eq!(handle.owned_bytes(), 2 * EXPERT_BYTES);
    drop(handle);

    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.resident_bytes(), EXPERT_BYTES);
    cache.fetch_layer(&[cancelled, replacement]).unwrap();
    assert!(cache.get(&cancelled).is_some());
    assert!(cache.get(&replacement).is_some());
    assert!(cache.owned_bytes() <= 2 * EXPERT_BYTES);
}

#[test]
fn dropping_all_hit_demand_does_not_leave_key_permanently_protected() {
    let fixture = Fixture::new(2);
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let first = Fixture::key(0);
    let second = Fixture::key(1);
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);
    cache.fetch_layer(&[first]).unwrap();

    let handle = cache.begin_fetch_layer(&[first]).unwrap();
    assert_eq!(handle.missing_experts(), 0);
    drop(handle);

    cache.fetch_layer(&[second]).unwrap();
    assert!(cache.get(&first).is_none());
    assert!(cache.get(&second).is_some());
    assert_eq!(cache.owned_bytes(), EXPERT_BYTES);
}

#[test]
fn failed_io_releases_the_in_flight_reservation() {
    let mut fixture = Fixture::new(1);
    let missing = Fixture::key(1);
    fixture.map.slices.insert(
        missing,
        vec![Span {
            offset: fixture.payload.len() as u64 - 2,
            len: 8,
        }],
    );
    fixture.map.n_expert = 2;
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let mut cache = ExpertCache::new(&fixture.map, &pool, 8, 0.0, 0);

    let error = cache.fetch_layer(&[missing]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(cache.owned_bytes(), 0);
    assert_eq!(cache.peak_owned_bytes(), 8);
    assert_eq!(cache.stats.bytes_faulted, 0);
    assert!(cache.get(&missing).is_none());
}

#[test]
fn pinning_waits_for_warmup_and_never_blocks_the_hard_ceiling() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let first = Fixture::key(0);
    let second = Fixture::key(1);
    let replacement = Fixture::key(2);
    let budget = 2 * EXPERT_BYTES;
    let mut cache = ExpertCache::new_with_warmup(&fixture.map, &pool, budget, 1.0, 1, 2);

    cache.fetch_layer(&[first, second]).unwrap();
    cache.end_token();
    assert!(!cache.is_pinned(&first));
    assert!(!cache.is_pinned(&second));

    cache.fetch_layer(&[first]).unwrap();
    cache.end_token();
    assert!(cache.is_pinned(&first));
    assert!(cache.is_pinned(&second));

    // Both residents are pinned. The colder pinned entry must still be
    // evicted before allocating the replacement.
    cache.fetch_layer(&[replacement]).unwrap();
    assert!(cache.get(&replacement).is_some());
    assert!(cache.get(&first).is_some());
    assert!(cache.get(&second).is_none());
    assert_eq!(cache.resident_bytes(), budget);
    assert!(cache.peak_owned_bytes() <= budget);
}

#[test]
fn compatible_constructor_uses_the_default_500_token_warmup() {
    assert_eq!(DEFAULT_PIN_WARMUP_TOKENS, 500);
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let key = Fixture::key(0);
    let mut cache = ExpertCache::new(&fixture.map, &pool, 4 * EXPERT_BYTES, 1.0, 1);
    cache.fetch_layer(&[key]).unwrap();
    assert_eq!(cache.pin_generation(), 0);

    for _ in 0..DEFAULT_PIN_WARMUP_TOKENS - 1 {
        cache.end_token();
    }
    assert!(!cache.is_pinned(&key));
    cache.end_token();
    assert!(cache.is_pinned(&key));
    assert_eq!(cache.pin_generation(), DEFAULT_PIN_WARMUP_TOKENS);
    cache.end_token();
    assert_eq!(cache.pin_generation(), DEFAULT_PIN_WARMUP_TOKENS + 1);
}

#[test]
fn resident_only_prefetch_is_a_hit_not_a_completed_read_batch() {
    let fixture = Fixture::new(1);
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let key = Fixture::key(0);
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);

    cache.fetch_layer(&[key]).unwrap();
    let mut handle = cache.begin_prefetch(&[key]).unwrap();
    assert_eq!(handle.reserved_bytes(), 0);
    cache.finish_prefetch(&mut handle).unwrap();

    assert_eq!(cache.prefetch_stats.hits, 1);
    assert_eq!(cache.prefetch_stats.misses, 0);
    assert_eq!(cache.prefetch_stats.bytes_faulted, 0);
    assert_eq!(cache.prefetch_stats.completed, 0);
}

#[test]
fn wrong_cache_rejection_preserves_handle_for_origin_recovery() {
    let fixture = Fixture::new(2);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let budget = 2 * EXPERT_BYTES;
    let mut origin = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);
    let mut other = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);

    let mut finish_handle = origin.begin_prefetch(&[Fixture::key(0)]).unwrap();
    let finish_error = other.finish_prefetch(&mut finish_handle).unwrap_err();
    assert_eq!(finish_error.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(origin.in_flight_bytes(), EXPERT_BYTES);
    origin.finish_prefetch(&mut finish_handle).unwrap();
    assert_eq!(origin.in_flight_bytes(), 0);

    let mut cancel_handle = origin.begin_prefetch(&[Fixture::key(1)]).unwrap();
    let cancel_error = other.cancel_prefetch(&mut cancel_handle).unwrap_err();
    assert_eq!(cancel_error.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(origin.in_flight_bytes(), EXPERT_BYTES);
    origin.cancel_prefetch(&mut cancel_handle).unwrap();
    assert_eq!(origin.in_flight_bytes(), 0);
    assert_eq!(origin.resident_bytes(), EXPERT_BYTES);
    assert_eq!(other.owned_bytes(), 0);
}

#[test]
fn reranked_expert_is_pinned_when_it_returns_to_residency() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let hot = Fixture::key(0);
    let first_cold = Fixture::key(1);
    let second_cold = Fixture::key(2);
    let mut cache = ExpertCache::new_with_warmup(&fixture.map, &pool, 2 * EXPERT_BYTES, 0.5, 1, 2);

    // Establish `hot` as the leader, but evict it before pinning activates.
    for _ in 0..3 {
        cache.fetch_layer(&[hot]).unwrap();
    }
    cache.end_token();
    cache.fetch_layer(&[first_cold]).unwrap();
    cache.fetch_layer(&[second_cold]).unwrap();
    assert!(cache.get(&hot).is_none());
    cache.end_token();

    // The desired pinned set survives independently of residency.
    cache.fetch_layer(&[hot]).unwrap();
    assert!(cache.is_pinned(&hot));
    assert!(cache.peak_owned_bytes() <= 2 * EXPERT_BYTES);
}

#[test]
fn prefetch_reserves_bytes_and_protects_the_current_working_set() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let current = Fixture::key(0);
    let evictable = Fixture::key(1);
    let prefetched = Fixture::key(2);
    let budget = 2 * EXPERT_BYTES;
    let mut cache = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);

    cache.fetch_layer(&[current, evictable]).unwrap();
    // Narrow the demand working set while keeping the second entry resident.
    cache.fetch_layer(&[current]).unwrap();
    let demand_before = (
        cache.stats.hits,
        cache.stats.misses,
        cache.stats.bytes_faulted,
    );
    let mut handle = cache.begin_prefetch(&[prefetched]).unwrap();

    assert_eq!(handle.reserved_bytes(), EXPERT_BYTES);
    assert_eq!(cache.resident_bytes(), EXPERT_BYTES);
    assert_eq!(cache.in_flight_bytes(), EXPERT_BYTES);
    assert_eq!(cache.owned_bytes(), budget);
    assert!(
        cache.get(&current).is_some(),
        "current demand entry was evicted"
    );
    assert!(cache.get(&evictable).is_none());
    assert!(cache.get(&prefetched).is_none());

    cache.finish_prefetch(&mut handle).unwrap();
    assert_eq!(cache.resident_bytes(), budget);
    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.owned_bytes(), budget);
    assert!(cache.get(&current).is_some());
    assert_eq!(
        cache.get(&prefetched).unwrap().concat(),
        fixture.expected(2)
    );
    assert_eq!(
        (
            cache.stats.hits,
            cache.stats.misses,
            cache.stats.bytes_faulted,
        ),
        demand_before,
        "speculation changed demand hit-rate counters"
    );
    assert_eq!(cache.prefetch_stats.hits, 0);
    assert_eq!(cache.prefetch_stats.misses, 1);
    assert_eq!(cache.prefetch_stats.bytes_faulted, EXPERT_BYTES);
    assert_eq!(cache.prefetch_stats.completed, 1);
    assert!(cache.peak_owned_bytes() <= budget);
}

#[test]
fn concurrent_prefetch_reservations_enforce_the_hard_cap() {
    let fixture = Fixture::new(3);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let budget = 2 * EXPERT_BYTES;
    let mut cache = ExpertCache::new(&fixture.map, &pool, budget, 0.0, 0);

    let mut first = cache.begin_prefetch(&[Fixture::key(0)]).unwrap();
    let mut second = cache.begin_prefetch(&[Fixture::key(1)]).unwrap();
    assert_eq!(cache.in_flight_bytes(), budget);
    assert_eq!(cache.owned_bytes(), budget);
    let error = match cache.begin_prefetch(&[Fixture::key(2)]) {
        Ok(mut handle) => {
            cache.cancel_prefetch(&mut handle).unwrap();
            panic!("prefetch unexpectedly exceeded the hard cap")
        }
        Err(error) => error,
    };
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(cache.owned_bytes(), budget);

    // Handles may complete out of submission order without losing their
    // independent reservations.
    cache.finish_prefetch(&mut second).unwrap();
    assert_eq!(cache.owned_bytes(), budget);
    cache.finish_prefetch(&mut first).unwrap();
    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.resident_bytes(), budget);
    assert!(cache.peak_owned_bytes() <= budget);
}

#[test]
fn pinned_candidates_are_deterministic_and_ignore_prefetch_activity() {
    let fixture = Fixture::new(4);
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let hot = Fixture::key(2);
    let runner_up = Fixture::key(0);
    let cold = Fixture::key(1);
    let speculative = Fixture::key(3);
    let mut cache = ExpertCache::new_with_warmup(&fixture.map, &pool, 4 * EXPERT_BYTES, 0.5, 1, 0);

    for _ in 0..3 {
        cache.fetch_layer(&[hot]).unwrap();
    }
    for _ in 0..2 {
        cache.fetch_layer(&[runner_up]).unwrap();
    }
    cache.fetch_layer(&[cold]).unwrap();
    cache.end_token();
    assert_eq!(cache.pinned_keys_for_layer(0), vec![hot, runner_up]);
    assert!(cache.pinned_keys_for_layer(1).is_empty());

    let demand_before = (
        cache.stats.hits,
        cache.stats.misses,
        cache.stats.bytes_faulted,
    );
    let mut handle = cache.begin_prefetch(&[speculative]).unwrap();
    cache.finish_prefetch(&mut handle).unwrap();
    cache.end_token();
    assert_eq!(cache.pinned_keys_for_layer(0), vec![hot, runner_up]);
    assert_eq!(
        (
            cache.stats.hits,
            cache.stats.misses,
            cache.stats.bytes_faulted,
        ),
        demand_before
    );
}

#[test]
fn global_pinning_spends_equal_size_slots_where_counts_are_highest() {
    let mut fixture = Fixture::new(4);
    let layer_one_first = ExpertKey {
        layer: 1,
        expert: 0,
    };
    let layer_one_second = ExpertKey {
        layer: 1,
        expert: 1,
    };
    let first_spans = fixture.map.slices.remove(&Fixture::key(2)).unwrap();
    let second_spans = fixture.map.slices.remove(&Fixture::key(3)).unwrap();
    fixture.map.slices.insert(layer_one_first, first_spans);
    fixture.map.slices.insert(layer_one_second, second_spans);
    fixture.map.n_layers = 2;
    fixture.map.n_expert = 2;

    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let hottest = Fixture::key(0);
    let runner_up = Fixture::key(1);
    let mut cache = ExpertCache::new_with_warmup(&fixture.map, &pool, 4 * EXPERT_BYTES, 0.5, 1, 0);
    for _ in 0..10 {
        cache.fetch_layer(&[hottest]).unwrap();
    }
    for _ in 0..8 {
        cache.fetch_layer(&[runner_up]).unwrap();
    }
    cache.fetch_layer(&[layer_one_first]).unwrap();
    cache.fetch_layer(&[layer_one_second]).unwrap();
    cache.end_token();

    assert_eq!(cache.pinned_keys_for_layer(0), vec![hottest, runner_up]);
    assert!(cache.pinned_keys_for_layer(1).is_empty());
}

#[test]
fn failed_prefetch_releases_reservation_and_cache_recovers() {
    let mut fixture = Fixture::new(1);
    let broken = Fixture::key(1);
    fixture.map.slices.insert(
        broken,
        vec![Span {
            offset: fixture.payload.len() as u64 - 2,
            len: 8,
        }],
    );
    fixture.map.n_expert = 2;
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);

    let mut handle = cache.begin_prefetch(&[broken]).unwrap();
    assert_eq!(cache.in_flight_bytes(), 8);
    let error = cache.finish_prefetch(&mut handle).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.owned_bytes(), 0);
    assert_eq!(cache.prefetch_stats.errors, 1);
    assert_eq!(cache.prefetch_stats.bytes_faulted, 0);
    assert_eq!(cache.prefetch_stats.completed, 0);

    let valid = Fixture::key(0);
    cache.fetch_layer(&[valid]).unwrap();
    assert_eq!(cache.get(&valid).unwrap().concat(), fixture.expected(0));
    assert!(cache.owned_bytes() <= EXPERT_BYTES);
}

#[test]
fn cancelling_prefetch_waits_then_releases_its_reservation() {
    let fixture = Fixture::new(2);
    let pool = IoPool::open(&fixture.path, 1, false).unwrap();
    let mut cache = ExpertCache::new(&fixture.map, &pool, EXPERT_BYTES, 0.0, 0);

    let mut handle = cache.begin_prefetch(&[Fixture::key(0)]).unwrap();
    assert_eq!(cache.owned_bytes(), EXPERT_BYTES);
    cache.cancel_prefetch(&mut handle).unwrap();
    assert_eq!(cache.in_flight_bytes(), 0);
    assert_eq!(cache.resident_bytes(), 0);
    assert_eq!(cache.prefetch_stats.cancelled, 1);

    cache.fetch_layer(&[Fixture::key(1)]).unwrap();
    assert_eq!(cache.resident_bytes(), EXPERT_BYTES);
}
