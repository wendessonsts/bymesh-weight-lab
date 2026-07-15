//! Union-aware microbatch scheduling for autoregressive MoE streams.
//!
//! The scheduler owns only queueing metadata and opaque request payloads.  It
//! deliberately does not call the decoder: integration can submit one ready
//! decode step per stream, poll a [`MicroBatch`], execute it, and then enqueue
//! that stream's next step.  Route hints are sets so the planner can minimize
//! the exact union of `(layer, expert)` identities (or any other ordered key).
//! The scheduler does not predict routes itself; an empty hint is therefore
//! treated as a known zero-cost route, not as an unknown route estimate.

use std::cmp::Reverse;
use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::time::{Duration, Instant};

pub type StreamId = u64;

/// Scheduler policy.  Durations are measured against the `Instant` supplied
/// by the caller, which keeps tests deterministic and avoids a hidden clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// Maximum number of distinct streams dispatched in one microbatch.
    pub max_batch_size: usize,
    /// Backpressure limit for waiting streams.
    pub max_queue_len: usize,
    /// How long the oldest request may wait while the batch is being formed.
    pub max_batch_delay: Duration,
    /// Applied when a request does not provide an earlier explicit deadline.
    pub default_timeout: Option<Duration>,
    /// Dispatch early when a deadline is this close.
    pub deadline_guard: Duration,
    /// Number of oldest requests considered by the union optimizer.  Urgent
    /// or fairness-forced requests are considered even outside this window.
    pub route_lookahead: usize,
    /// After this many emitted batches, a waiting request becomes mandatory.
    /// Zero disables reordering and therefore behaves as FIFO/EDF.
    pub max_bypass_batches: u32,
    /// Optional hard target for distinct route keys.  Deadlines and fairness
    /// take precedence; such a dispatch reports `union_limit_exceeded`.
    pub max_union_experts: Option<usize>,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 16,
            max_queue_len: 1_024,
            max_batch_delay: Duration::from_millis(2),
            default_timeout: Some(Duration::from_millis(100)),
            deadline_guard: Duration::from_millis(1),
            route_lookahead: 64,
            max_bypass_batches: 3,
            max_union_experts: None,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.max_batch_size == 0 {
            return Err(ConfigError::ZeroBatchSize);
        }
        if self.max_queue_len == 0 {
            return Err(ConfigError::ZeroQueueLength);
        }
        if self.route_lookahead == 0 {
            return Err(ConfigError::ZeroLookahead);
        }
        if self.default_timeout == Some(Duration::ZERO) {
            return Err(ConfigError::ZeroDefaultTimeout);
        }
        if self.max_union_experts == Some(0) {
            return Err(ConfigError::ZeroUnionLimit);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigError {
    ZeroBatchSize,
    ZeroQueueLength,
    ZeroLookahead,
    ZeroDefaultTimeout,
    ZeroUnionLimit,
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::ZeroBatchSize => "max_batch_size must be greater than zero",
            Self::ZeroQueueLength => "max_queue_len must be greater than zero",
            Self::ZeroLookahead => "route_lookahead must be greater than zero",
            Self::ZeroDefaultTimeout => "default_timeout must be non-zero",
            Self::ZeroUnionLimit => "max_union_experts must be non-zero",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for ConfigError {}

/// One ready decode step.  `route_hint` should contain unique identities such
/// as `ExpertKey { layer, expert }`; duplicate input keys are normalized.
#[derive(Debug)]
pub struct BatchRequest<T, E> {
    pub stream_id: StreamId,
    pub payload: T,
    pub route_hint: BTreeSet<E>,
    pub deadline: Option<Instant>,
}

impl<T, E: Ord> BatchRequest<T, E> {
    pub fn new(stream_id: StreamId, payload: T, route_hint: impl IntoIterator<Item = E>) -> Self {
        Self {
            stream_id,
            payload,
            route_hint: route_hint.into_iter().collect(),
            deadline: None,
        }
    }

    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueErrorKind {
    DuplicateStream,
    QueueFull,
    DeadlineElapsed,
}

/// An enqueue failure retains ownership of the opaque request.
#[derive(Debug)]
pub struct EnqueueError<T, E> {
    pub kind: EnqueueErrorKind,
    request: BatchRequest<T, E>,
}

impl<T, E> EnqueueError<T, E> {
    pub fn request(&self) -> &BatchRequest<T, E> {
        &self.request
    }

    pub fn into_request(self) -> BatchRequest<T, E> {
        self.request
    }
}

impl<T, E> fmt::Display for EnqueueError<T, E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            EnqueueErrorKind::DuplicateStream => {
                formatter.write_str("stream already has a pending decode step")
            }
            EnqueueErrorKind::QueueFull => formatter.write_str("scheduler queue is full"),
            EnqueueErrorKind::DeadlineElapsed => {
                formatter.write_str("request deadline has already elapsed")
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeadlineSource {
    Explicit,
    DefaultTimeout,
}

#[derive(Debug)]
struct QueueEntry<T, E> {
    request: BatchRequest<T, E>,
    sequence: u64,
    enqueued_at: Instant,
    effective_deadline: Option<Instant>,
    deadline_source: Option<DeadlineSource>,
    bypassed_batches: u32,
}

/// Request metadata returned with a dispatch.
#[derive(Debug)]
pub struct ScheduledRequest<T, E> {
    pub request: BatchRequest<T, E>,
    pub enqueued_at: Instant,
    pub queued_for: Duration,
    pub effective_deadline: Option<Instant>,
    pub deadline_source: Option<DeadlineSource>,
    pub bypassed_batches: u32,
}

#[derive(Debug)]
pub struct ExpiredRequest<T, E> {
    pub request: BatchRequest<T, E>,
    pub enqueued_at: Instant,
    pub effective_deadline: Instant,
    pub deadline_source: DeadlineSource,
    pub bypassed_batches: u32,
}

/// A concrete plan.  The route union is available for both telemetry and a
/// downstream cache prefetch plan.
#[derive(Debug)]
pub struct MicroBatch<T, E> {
    pub requests: Vec<ScheduledRequest<T, E>>,
    pub route_union: BTreeSet<E>,
    pub union_limit_exceeded: bool,
    pub planned_at: Instant,
}

impl<T, E> MicroBatch<T, E> {
    pub fn len(&self) -> usize {
        self.requests.len()
    }

    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }
}

#[derive(Debug)]
pub enum PollDecision<T, E> {
    Idle,
    WaitUntil(Instant),
    Dispatch(MicroBatch<T, E>),
}

/// Expirations are returned even when another microbatch is ready in the same
/// poll, so callers never lose timeout notifications.
#[derive(Debug)]
pub struct PollOutcome<T, E> {
    pub expired: Vec<ExpiredRequest<T, E>>,
    pub decision: PollDecision<T, E>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SchedulerMetrics {
    pub enqueued: u64,
    pub dispatched_batches: u64,
    pub dispatched_requests: u64,
    pub expired: u64,
    pub cancelled: u64,
    pub accumulated_union_experts: u64,
    pub union_limit_violations: u64,
}

/// Queue and planner for one ready step per autoregressive stream.
pub struct MicroBatchScheduler<T, E> {
    config: SchedulerConfig,
    queue: Vec<QueueEntry<T, E>>,
    pending_streams: HashSet<StreamId>,
    next_sequence: u64,
    metrics: SchedulerMetrics,
}

impl<T, E: Ord + Clone> MicroBatchScheduler<T, E> {
    pub fn new(config: SchedulerConfig) -> Result<Self, ConfigError> {
        config.validate()?;
        Ok(Self {
            config,
            queue: Vec::new(),
            pending_streams: HashSet::new(),
            next_sequence: 0,
            metrics: SchedulerMetrics::default(),
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn metrics(&self) -> SchedulerMetrics {
        self.metrics
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn contains_stream(&self, stream_id: StreamId) -> bool {
        self.pending_streams.contains(&stream_id)
    }

    pub fn enqueue(
        &mut self,
        now: Instant,
        request: BatchRequest<T, E>,
    ) -> Result<(), EnqueueError<T, E>> {
        let error_kind = if self.pending_streams.contains(&request.stream_id) {
            Some(EnqueueErrorKind::DuplicateStream)
        } else if self.queue.len() >= self.config.max_queue_len {
            Some(EnqueueErrorKind::QueueFull)
        } else if request.deadline.is_some_and(|deadline| deadline <= now) {
            Some(EnqueueErrorKind::DeadlineElapsed)
        } else {
            None
        };
        if let Some(kind) = error_kind {
            return Err(EnqueueError { kind, request });
        }

        let timeout_deadline = self
            .config
            .default_timeout
            .and_then(|timeout| now.checked_add(timeout));
        let (effective_deadline, deadline_source) =
            effective_deadline(request.deadline, timeout_deadline);
        self.pending_streams.insert(request.stream_id);
        self.queue.push(QueueEntry {
            request,
            sequence: self.next_sequence,
            enqueued_at: now,
            effective_deadline,
            deadline_source,
            bypassed_batches: 0,
        });
        self.next_sequence = self.next_sequence.wrapping_add(1);
        self.metrics.enqueued = self.metrics.enqueued.saturating_add(1);
        Ok(())
    }

    /// Remove a waiting stream, returning its opaque request to the caller.
    pub fn cancel(&mut self, stream_id: StreamId) -> Option<BatchRequest<T, E>> {
        let index = self
            .queue
            .iter()
            .position(|entry| entry.request.stream_id == stream_id)?;
        let entry = self.queue.remove(index);
        self.pending_streams.remove(&stream_id);
        self.metrics.cancelled = self.metrics.cancelled.saturating_add(1);
        Some(entry.request)
    }

    pub fn poll(&mut self, now: Instant) -> PollOutcome<T, E> {
        let expired = self.remove_expired(now);
        if self.queue.is_empty() {
            return PollOutcome {
                expired,
                decision: PollDecision::Idle,
            };
        }

        if !self.should_dispatch(now) {
            return PollOutcome {
                expired,
                decision: PollDecision::WaitUntil(self.next_wakeup(now)),
            };
        }

        let batch = self.plan_batch(now);
        PollOutcome {
            expired,
            decision: PollDecision::Dispatch(batch),
        }
    }

    fn remove_expired(&mut self, now: Instant) -> Vec<ExpiredRequest<T, E>> {
        let mut expired = Vec::new();
        let mut index = 0;
        while index < self.queue.len() {
            let deadline = self.queue[index].effective_deadline;
            if deadline.is_none_or(|deadline| deadline > now) {
                index += 1;
                continue;
            }
            let entry = self.queue.remove(index);
            self.pending_streams.remove(&entry.request.stream_id);
            expired.push(ExpiredRequest {
                request: entry.request,
                enqueued_at: entry.enqueued_at,
                effective_deadline: entry
                    .effective_deadline
                    .expect("expired entry has an effective deadline"),
                deadline_source: entry
                    .deadline_source
                    .expect("effective deadline records its source"),
                bypassed_batches: entry.bypassed_batches,
            });
        }
        self.metrics.expired = self.metrics.expired.saturating_add(expired.len() as u64);
        expired
    }

    fn should_dispatch(&self, now: Instant) -> bool {
        if self.queue.len() >= self.config.max_batch_size
            || self.queue.len() >= self.config.max_queue_len
        {
            return true;
        }
        let oldest_due = self.queue[0]
            .enqueued_at
            .checked_add(self.config.max_batch_delay)
            .is_none_or(|due| due <= now);
        oldest_due
            || self.queue.iter().any(|entry| {
                entry.effective_deadline.is_some_and(|deadline| {
                    deadline.saturating_duration_since(now) <= self.config.deadline_guard
                })
            })
    }

    fn next_wakeup(&self, now: Instant) -> Instant {
        let batch_due = self.queue[0]
            .enqueued_at
            .checked_add(self.config.max_batch_delay)
            .unwrap_or(now);
        self.queue
            .iter()
            .filter_map(|entry| entry.effective_deadline)
            .map(|deadline| {
                deadline
                    .checked_sub(self.config.deadline_guard)
                    .unwrap_or(deadline)
            })
            .fold(batch_due, Instant::min)
            .max(now)
    }

    fn plan_batch(&mut self, now: Instant) -> MicroBatch<T, E> {
        let mut selected = Vec::with_capacity(self.config.max_batch_size);
        let mut route_union = BTreeSet::new();
        let mut union_limit_exceeded = false;

        while selected.len() < self.config.max_batch_size && !self.queue.is_empty() {
            let forced = self.forced_candidate(now, selected.is_empty());
            let candidate = forced.map(|index| (index, true)).or_else(|| {
                self.best_union_candidate(&route_union)
                    .map(|index| (index, false))
            });
            let Some((index, is_forced)) = candidate else {
                break;
            };

            let marginal = marginal_union(&route_union, &self.queue[index].request.route_hint);
            let prospective_union = route_union.len().saturating_add(marginal);
            let exceeds_limit = self
                .config
                .max_union_experts
                .is_some_and(|limit| prospective_union > limit);
            if exceeds_limit && !is_forced {
                break;
            }
            union_limit_exceeded |= exceeds_limit;

            let entry = self.queue.remove(index);
            route_union.extend(entry.request.route_hint.iter().cloned());
            self.pending_streams.remove(&entry.request.stream_id);
            selected.push(ScheduledRequest {
                request: entry.request,
                enqueued_at: entry.enqueued_at,
                queued_for: now.saturating_duration_since(entry.enqueued_at),
                effective_deadline: entry.effective_deadline,
                deadline_source: entry.deadline_source,
                bypassed_batches: entry.bypassed_batches,
            });
        }

        // Counting emitted batches rather than individual skips gives a clear
        // upper bound independent of batch size and route lookahead.
        for entry in &mut self.queue {
            entry.bypassed_batches = entry.bypassed_batches.saturating_add(1);
        }

        self.metrics.dispatched_batches = self.metrics.dispatched_batches.saturating_add(1);
        self.metrics.dispatched_requests = self
            .metrics
            .dispatched_requests
            .saturating_add(selected.len() as u64);
        self.metrics.accumulated_union_experts = self
            .metrics
            .accumulated_union_experts
            .saturating_add(route_union.len() as u64);
        if union_limit_exceeded {
            self.metrics.union_limit_violations =
                self.metrics.union_limit_violations.saturating_add(1);
        }

        MicroBatch {
            requests: selected,
            route_union,
            union_limit_exceeded,
            planned_at: now,
        }
    }

    /// Urgent deadlines come first.  Fairness-forced entries come next; if no
    /// request is forced, the oldest entry anchors every new microbatch.
    fn forced_candidate(&self, now: Instant, first: bool) -> Option<usize> {
        let urgent = self
            .queue
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.effective_deadline.is_some_and(|deadline| {
                    deadline.saturating_duration_since(now) <= self.config.deadline_guard
                })
            })
            .min_by_key(|(_, entry)| (entry.effective_deadline, entry.sequence))
            .map(|(index, _)| index);
        if urgent.is_some() {
            return urgent;
        }

        let fairness_forced = self
            .queue
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.bypassed_batches >= self.config.max_bypass_batches)
            .min_by_key(|(_, entry)| (Reverse(entry.bypassed_batches), entry.sequence))
            .map(|(index, _)| index);
        if fairness_forced.is_some() {
            return fairness_forced;
        }
        first.then_some(0)
    }

    fn best_union_candidate(&self, route_union: &BTreeSet<E>) -> Option<usize> {
        self.queue
            .iter()
            .enumerate()
            .take(self.config.route_lookahead)
            .min_by_key(|(_, entry)| {
                (
                    marginal_union(route_union, &entry.request.route_hint),
                    Reverse(entry.bypassed_batches),
                    entry.effective_deadline.is_none(),
                    entry.effective_deadline,
                    entry.sequence,
                )
            })
            .map(|(index, _)| index)
    }
}

fn effective_deadline(
    explicit: Option<Instant>,
    timeout: Option<Instant>,
) -> (Option<Instant>, Option<DeadlineSource>) {
    match (explicit, timeout) {
        (Some(explicit), Some(timeout)) if explicit <= timeout => {
            (Some(explicit), Some(DeadlineSource::Explicit))
        }
        (Some(_), Some(timeout)) => (Some(timeout), Some(DeadlineSource::DefaultTimeout)),
        (Some(explicit), None) => (Some(explicit), Some(DeadlineSource::Explicit)),
        (None, Some(timeout)) => (Some(timeout), Some(DeadlineSource::DefaultTimeout)),
        (None, None) => (None, None),
    }
}

fn marginal_union<E: Ord>(union: &BTreeSet<E>, route: &BTreeSet<E>) -> usize {
    route
        .iter()
        .filter(|expert| !union.contains(*expert))
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn immediate_config(batch: usize) -> SchedulerConfig {
        SchedulerConfig {
            max_batch_size: batch,
            max_queue_len: 32,
            max_batch_delay: Duration::ZERO,
            default_timeout: None,
            deadline_guard: Duration::from_millis(1),
            route_lookahead: 32,
            max_bypass_batches: 3,
            max_union_experts: None,
        }
    }

    fn request(stream: StreamId, route: &[u16]) -> BatchRequest<&'static str, u16> {
        BatchRequest::new(stream, "payload", route.iter().copied())
    }

    fn dispatched<T: fmt::Debug, E: fmt::Debug>(outcome: PollOutcome<T, E>) -> MicroBatch<T, E> {
        match outcome.decision {
            PollDecision::Dispatch(batch) => batch,
            other => panic!("expected dispatch, got {other:?}"),
        }
    }

    #[test]
    fn waits_for_collection_window_and_reports_wakeup() {
        let start = Instant::now();
        let mut config = immediate_config(4);
        config.max_batch_delay = Duration::from_millis(5);
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(1, &[1, 2])).unwrap();

        let outcome = scheduler.poll(start + Duration::from_millis(1));
        assert!(outcome.expired.is_empty());
        assert!(matches!(
            outcome.decision,
            PollDecision::WaitUntil(wake) if wake == start + Duration::from_millis(5)
        ));

        let batch = dispatched(scheduler.poll(start + Duration::from_millis(5)));
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.requests[0].request.stream_id, 1);
    }

    #[test]
    fn optimizer_prefers_the_smallest_expert_union() {
        let start = Instant::now();
        let mut scheduler = MicroBatchScheduler::new(immediate_config(2)).unwrap();
        scheduler.enqueue(start, request(1, &[1, 2])).unwrap();
        scheduler.enqueue(start, request(2, &[10, 11])).unwrap();
        scheduler.enqueue(start, request(3, &[2, 3])).unwrap();

        let batch = dispatched(scheduler.poll(start));
        let streams: Vec<_> = batch
            .requests
            .iter()
            .map(|item| item.request.stream_id)
            .collect();
        assert_eq!(streams, vec![1, 3]);
        assert_eq!(batch.route_union, BTreeSet::from([1, 2, 3]));
        assert!(scheduler.contains_stream(2));
    }

    #[test]
    fn bypass_limit_forces_old_work_ahead_of_better_overlap() {
        let start = Instant::now();
        let mut config = immediate_config(2);
        config.max_bypass_batches = 1;
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(1, &[1])).unwrap();
        scheduler.enqueue(start, request(2, &[9])).unwrap();
        scheduler.enqueue(start, request(3, &[8])).unwrap();
        scheduler.enqueue(start, request(4, &[1])).unwrap();

        let first = dispatched(scheduler.poll(start));
        assert_eq!(
            first
                .requests
                .iter()
                .map(|item| item.request.stream_id)
                .collect::<Vec<_>>(),
            vec![1, 4]
        );

        scheduler.enqueue(start, request(5, &[100])).unwrap();
        let second = dispatched(scheduler.poll(start));
        assert_eq!(
            second
                .requests
                .iter()
                .map(|item| item.request.stream_id)
                .collect::<Vec<_>>(),
            vec![2, 3]
        );
    }

    #[test]
    fn urgent_deadline_can_preempt_fifo_anchor() {
        let start = Instant::now();
        let mut config = immediate_config(1);
        config.max_batch_delay = Duration::from_secs(1);
        config.deadline_guard = Duration::from_millis(10);
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(1, &[1])).unwrap();
        scheduler
            .enqueue(
                start,
                request(2, &[2]).with_deadline(start + Duration::from_millis(5)),
            )
            .unwrap();

        let batch = dispatched(scheduler.poll(start));
        assert_eq!(batch.requests[0].request.stream_id, 2);
        assert!(scheduler.contains_stream(1));
    }

    #[test]
    fn timeout_is_observable_and_releases_the_stream() {
        let start = Instant::now();
        let mut config = immediate_config(4);
        config.max_batch_delay = Duration::from_secs(1);
        config.default_timeout = Some(Duration::from_millis(5));
        config.deadline_guard = Duration::ZERO;
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(7, &[1])).unwrap();

        let outcome = scheduler.poll(start + Duration::from_millis(5));
        assert!(matches!(outcome.decision, PollDecision::Idle));
        assert_eq!(outcome.expired.len(), 1);
        assert_eq!(outcome.expired[0].request.stream_id, 7);
        assert_eq!(
            outcome.expired[0].deadline_source,
            DeadlineSource::DefaultTimeout
        );
        assert!(!scheduler.contains_stream(7));
        assert_eq!(scheduler.metrics().expired, 1);
    }

    #[test]
    fn union_limit_caps_optional_fill_but_never_blocks_progress() {
        let start = Instant::now();
        let mut config = immediate_config(3);
        config.max_union_experts = Some(2);
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(1, &[1, 2])).unwrap();
        scheduler.enqueue(start, request(2, &[2])).unwrap();
        scheduler.enqueue(start, request(3, &[3])).unwrap();

        let batch = dispatched(scheduler.poll(start));
        assert_eq!(batch.len(), 2);
        assert_eq!(batch.route_union, BTreeSet::from([1, 2]));
        assert!(!batch.union_limit_exceeded);

        let mut forced_config = immediate_config(1);
        forced_config.max_union_experts = Some(1);
        let mut forced = MicroBatchScheduler::new(forced_config).unwrap();
        forced.enqueue(start, request(9, &[1, 2])).unwrap();
        let batch = dispatched(forced.poll(start));
        assert_eq!(batch.len(), 1);
        assert!(batch.union_limit_exceeded);
        assert_eq!(forced.metrics().union_limit_violations, 1);
    }

    #[test]
    fn duplicate_queue_full_and_cancel_preserve_ownership() {
        let start = Instant::now();
        let mut config = immediate_config(1);
        config.max_queue_len = 1;
        config.max_batch_delay = Duration::from_secs(1);
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler.enqueue(start, request(1, &[1])).unwrap();

        let duplicate = scheduler.enqueue(start, request(1, &[2])).unwrap_err();
        assert_eq!(duplicate.kind, EnqueueErrorKind::DuplicateStream);
        assert_eq!(duplicate.into_request().stream_id, 1);

        let full = scheduler.enqueue(start, request(2, &[2])).unwrap_err();
        assert_eq!(full.kind, EnqueueErrorKind::QueueFull);
        assert_eq!(full.into_request().stream_id, 2);

        assert_eq!(scheduler.cancel(1).unwrap().stream_id, 1);
        assert!(scheduler.is_empty());
        assert_eq!(scheduler.metrics().cancelled, 1);
    }

    #[test]
    fn explicit_deadline_wins_when_earlier_than_default_timeout() {
        let start = Instant::now();
        let mut config = immediate_config(4);
        config.max_batch_delay = Duration::from_secs(1);
        config.default_timeout = Some(Duration::from_secs(1));
        config.deadline_guard = Duration::ZERO;
        let mut scheduler = MicroBatchScheduler::new(config).unwrap();
        scheduler
            .enqueue(
                start,
                request(1, &[1]).with_deadline(start + Duration::from_millis(5)),
            )
            .unwrap();

        let outcome = scheduler.poll(start + Duration::from_millis(5));
        assert_eq!(outcome.expired.len(), 1);
        assert_eq!(outcome.expired[0].deadline_source, DeadlineSource::Explicit);
    }

    #[test]
    fn rejects_invalid_configuration_and_elapsed_deadline() {
        let config = SchedulerConfig {
            max_batch_size: 0,
            ..SchedulerConfig::default()
        };
        assert_eq!(
            MicroBatchScheduler::<(), u8>::new(config).err(),
            Some(ConfigError::ZeroBatchSize)
        );

        let start = Instant::now();
        let mut scheduler = MicroBatchScheduler::new(immediate_config(1)).unwrap();
        let error = scheduler
            .enqueue(start, request(1, &[1]).with_deadline(start))
            .unwrap_err();
        assert_eq!(error.kind, EnqueueErrorKind::DeadlineElapsed);
    }
}
