use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use bymesh_moe_runtime::gguf::Span;
use bymesh_moe_runtime::io::IoPool;

static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture {
    dir: PathBuf,
    path: PathBuf,
    payload: Vec<u8>,
}

impl Fixture {
    fn new() -> Self {
        let sequence = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "moe-persistent-io-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("payload.bin");
        let payload: Vec<u8> = (0..256 * 1024)
            .map(|index| ((index as u64 * 131 + index as u64 / 17 + 29) & 0xff) as u8)
            .collect();
        std::fs::write(&path, &payload).unwrap();
        Self { dir, path, payload }
    }

    fn expected(&self, span: &Span) -> &[u8] {
        let start = span.offset as usize;
        &self.payload[start..start + span.len as usize]
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn spans() -> Vec<Span> {
    vec![
        Span {
            offset: 91,
            len: 31,
        },
        Span {
            offset: 64 * 1024,
            len: 16 * 1024,
        },
        Span {
            offset: 4096,
            len: 8192,
        },
        Span {
            offset: 180 * 1024,
            len: 23 * 1024,
        },
        Span {
            offset: 128 * 1024 + 7,
            len: 7777,
        },
        Span {
            offset: 220 * 1024,
            len: 4096,
        },
    ]
}

#[test]
fn persistent_workers_preserve_result_order_across_many_batches() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 4, false).unwrap();
    assert_eq!(pool.workers, 4);
    let mut requested = spans();

    for iteration in 0..64 {
        let requested_len = requested.len();
        requested.rotate_left(iteration % requested_len);
        let buffers = pool.read_spans(&requested).unwrap();
        assert_eq!(buffers.len(), requested.len());
        for (buffer, span) in buffers.iter().zip(&requested) {
            assert_eq!(buffer, fixture.expected(span));
        }
    }
}

#[test]
fn read_error_is_propagated_without_killing_the_pool() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 3, false).unwrap();
    let valid = Span {
        offset: 32 * 1024,
        len: 4096,
    };
    let short = Span {
        offset: fixture.payload.len() as u64 - 8,
        len: 32,
    };

    let error = pool
        .read_spans(&[valid.clone(), short.clone(), valid.clone()])
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);

    let recovered = pool.read_span(&valid).unwrap();
    assert_eq!(recovered, fixture.expected(&valid));

    let mut reusable = vec![0xaa; 128];
    let error = pool.read_span_into(&short, &mut reusable).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
    assert!(reusable.is_empty());
    pool.read_span_into(&valid, &mut reusable).unwrap();
    assert_eq!(reusable, fixture.expected(&valid));
}

#[test]
fn concurrent_callers_receive_only_their_own_ordered_results() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 4, false).unwrap();
    let requested = spans();

    std::thread::scope(|scope| {
        for caller in 0..8 {
            let pool = &pool;
            let fixture = &fixture;
            let mut caller_spans = requested.clone();
            let caller_span_count = caller_spans.len();
            caller_spans.rotate_left(caller % caller_span_count);
            scope.spawn(move || {
                for _ in 0..16 {
                    let buffers = pool.read_spans(&caller_spans).unwrap();
                    for (buffer, span) in buffers.iter().zip(&caller_spans) {
                        assert_eq!(buffer, fixture.expected(span));
                    }
                }
            });
        }
    });
}

#[test]
fn dropping_idle_pools_wakes_and_joins_all_workers() {
    let fixture = Fixture::new();
    for _ in 0..12 {
        let pool = IoPool::open(&fixture.path, 4, false).unwrap();
        assert_eq!(pool.workers, 4);
        drop(pool);
    }
}

#[test]
fn submitted_work_progresses_before_wait_and_keeps_order() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 4, false).unwrap();
    let requested = spans();
    let mut batch = pool.submit_spans(&requested).unwrap();

    assert_eq!(batch.len(), requested.len());
    assert!(!batch.is_empty());
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while batch.completed_count().unwrap() == 0 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    assert!(
        batch.completed_count().unwrap() > 0,
        "persistent workers made no progress before wait"
    );

    let buffers = batch.wait().unwrap();
    for (buffer, span) in buffers.iter().zip(&requested) {
        assert_eq!(buffer, fixture.expected(span));
    }
}

#[test]
fn multiple_batches_can_be_outstanding_and_waited_out_of_order() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 4, false).unwrap();
    let first_spans = spans();
    let mut second_spans = first_spans.clone();
    second_spans.reverse();

    let mut first = pool.submit_spans(&first_spans).unwrap();
    let mut second = pool.submit_spans(&second_spans).unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while (first.completed_count().unwrap() == 0 || second.completed_count().unwrap() == 0)
        && std::time::Instant::now() < deadline
    {
        std::thread::yield_now();
    }
    assert!(first.completed_count().unwrap() > 0);
    assert!(second.completed_count().unwrap() > 0);

    let second_buffers = second.wait().unwrap();
    let first_buffers = first.wait().unwrap();
    for (buffer, span) in second_buffers.iter().zip(&second_spans) {
        assert_eq!(buffer, fixture.expected(span));
    }
    for (buffer, span) in first_buffers.iter().zip(&first_spans) {
        assert_eq!(buffer, fixture.expected(span));
    }
}

#[test]
fn asynchronous_read_error_does_not_poison_later_batches() {
    let fixture = Fixture::new();
    let pool = IoPool::open(&fixture.path, 2, false).unwrap();
    let valid = Span {
        offset: 8192,
        len: 4096,
    };
    let short = Span {
        offset: fixture.payload.len() as u64 - 4,
        len: 64,
    };

    let failed = pool
        .submit_spans(&[valid.clone(), short, valid.clone()])
        .unwrap();
    let recovery = pool.submit_spans(std::slice::from_ref(&valid)).unwrap();
    assert_eq!(
        failed.wait().unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(recovery.wait().unwrap()[0], fixture.expected(&valid));
}
