//! IoPool (fase 1): persistent parallel positional reads into owned buffers.
//!
//! Design decisions anchored in the controlled study revalidation:
//! - persistent positional reads at depth 8 sustain about 4.7 GB/s on fresh
//!   APFS clones; the older 8.6 GB/s figure included cached pages;
//! - owned buffers (never mmap) are the only hard RSS guarantee on macOS;
//! - F_NOCACHE keeps reads honest and stops the page cache from competing
//!   with the expert cache for RAM.

use std::collections::VecDeque;
use std::fs::File;
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::sync::{mpsc, Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

use crate::gguf::Span;

fn invalid_input(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

fn span_len(span: &Span) -> io::Result<usize> {
    usize::try_from(span.len).map_err(|_| invalid_input("span does not fit in address space"))
}

/// Fill a `Vec` with positional reads without first zeroing it.
///
/// The vector deliberately stays at length zero while `pread` writes through
/// its allocation pointer. Its length is published only after every byte was
/// initialized. On any error (including a short file) it remains empty, so no
/// Rust reference can observe partially initialized storage.
fn pread_exact_vec(file: &File, buffer: &mut Vec<u8>, len: usize, offset: u64) -> io::Result<()> {
    let len_u64 = u64::try_from(len).map_err(|_| invalid_input("buffer length is too large"))?;
    if len_u64 > 0 {
        let last_offset = offset
            .checked_add(len_u64 - 1)
            .ok_or_else(|| invalid_input("span offset overflows"))?;
        let _: libc::off_t = last_offset
            .try_into()
            .map_err(|_| invalid_input("span offset exceeds pread range"))?;
    }

    buffer.clear();
    buffer
        .try_reserve_exact(len)
        .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;

    let mut initialized = 0usize;
    while initialized < len {
        let read_offset = offset
            .checked_add(initialized as u64)
            .ok_or_else(|| invalid_input("span offset overflows"))?;
        let read_offset: libc::off_t = read_offset
            .try_into()
            .map_err(|_| invalid_input("span offset exceeds pread range"))?;
        let remaining = len - initialized;
        let count = remaining.min(isize::MAX as usize);

        // SAFETY: `try_reserve_exact` guarantees writable allocation for
        // `len` bytes. `initialized < len`, and `count` stays inside that
        // allocation. `pread` completes before this pointer is used again.
        // The Vec length remains zero until the entire range is initialized.
        let read = unsafe {
            libc::pread(
                file.as_raw_fd(),
                buffer.as_mut_ptr().add(initialized).cast::<libc::c_void>(),
                count,
                read_offset,
            )
        };
        if read == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "pread reached EOF before filling the buffer",
            ));
        }
        if read < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(error);
        }
        let read = usize::try_from(read)
            .map_err(|_| io::Error::other("pread returned an invalid byte count"))?;
        if read > count {
            return Err(io::Error::other("pread returned more bytes than requested"));
        }
        initialized += read;
    }

    // SAFETY: the loop above returned successfully only after `pread`
    // initialized every byte in `0..len`, and u8 has no invalid values.
    unsafe { buffer.set_len(len) };
    Ok(())
}

fn read_span_from(file: &File, span: &Span, buffer: &mut Vec<u8>) -> io::Result<()> {
    buffer.clear();
    pread_exact_vec(file, buffer, span_len(span)?, span.offset)
}

fn worker_unavailable() -> io::Error {
    io::Error::new(
        io::ErrorKind::BrokenPipe,
        "IoPool worker queue is unavailable",
    )
}

struct ReadJob {
    index: usize,
    span: Span,
    buffer: Vec<u8>,
    reply: mpsc::Sender<ReadCompletion>,
}

struct ReadCompletion {
    index: usize,
    buffer: Vec<u8>,
    result: io::Result<()>,
}

/// A submitted batch of positional reads.
///
/// Work starts as soon as [`IoPool::submit_spans`] enqueues the jobs. The
/// handle owns only the completion channel and result slots: it does not own
/// a worker thread and it does not borrow the pool, so callers may overlap
/// other compute (or another submitted batch) before calling [`Self::wait`].
#[must_use = "submitted reads keep running; call wait() to observe their results"]
pub struct ReadBatch {
    receiver: mpsc::Receiver<ReadCompletion>,
    slots: Vec<Option<ReadCompletion>>,
    completed: usize,
}

/// Descriptive alias for callers that prefer to name the returned value as a
/// handle.
pub type ReadBatchHandle = ReadBatch;

impl ReadBatch {
    /// Number of spans in this batch.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    fn record(&mut self, completion: ReadCompletion) -> io::Result<()> {
        let index = completion.index;
        if index >= self.slots.len() || self.slots[index].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "IoPool worker returned a duplicate or out-of-range result index",
            ));
        }
        self.slots[index] = Some(completion);
        self.completed += 1;
        Ok(())
    }

    fn receive_ready(&mut self) -> io::Result<()> {
        loop {
            match self.receiver.try_recv() {
                Ok(completion) => self.record(completion)?,
                Err(mpsc::TryRecvError::Empty) => return Ok(()),
                Err(mpsc::TryRecvError::Disconnected) if self.completed == self.slots.len() => {
                    return Ok(())
                }
                Err(mpsc::TryRecvError::Disconnected) => return Err(worker_unavailable()),
            }
        }
    }

    /// Poll completed reads without waiting for unfinished ones.
    ///
    /// This is primarily useful for progress/telemetry; `wait` remains the
    /// operation that returns the ordered buffers and propagates read errors.
    pub fn completed_count(&mut self) -> io::Result<usize> {
        self.receive_ready()?;
        Ok(self.completed)
    }

    /// Whether every read has completed, without blocking.
    pub fn is_finished(&mut self) -> io::Result<bool> {
        self.receive_ready()?;
        Ok(self.completed == self.slots.len())
    }

    /// Wait for all submitted reads and return buffers in submission order.
    ///
    /// All completions are collected before the first per-span error is
    /// returned. This keeps the persistent queue healthy and makes a failed
    /// batch independent from batches submitted before or after it.
    pub fn wait(mut self) -> io::Result<Vec<Vec<u8>>> {
        while self.completed < self.slots.len() {
            let completion = self.receiver.recv().map_err(|_| worker_unavailable())?;
            self.record(completion)?;
        }

        self.slots
            .into_iter()
            .map(|slot| {
                let completion = slot.expect("every submitted IO job returned one result");
                completion.result?;
                Ok(completion.buffer)
            })
            .collect()
    }
}

#[derive(Default)]
struct QueueState {
    jobs: VecDeque<ReadJob>,
    closed: bool,
}

#[derive(Default)]
struct WorkQueue {
    state: Mutex<QueueState>,
    ready: Condvar,
}

impl WorkQueue {
    fn lock(&self) -> MutexGuard<'_, QueueState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn push(&self, job: ReadJob) -> Result<(), ReadJob> {
        let mut state = self.lock();
        if state.closed {
            return Err(job);
        }
        state.jobs.push_back(job);
        drop(state);
        self.ready.notify_one();
        Ok(())
    }

    fn push_batch(&self, jobs: Vec<ReadJob>) -> Result<(), Vec<ReadJob>> {
        let mut state = self.lock();
        if state.closed {
            return Err(jobs);
        }
        state.jobs.extend(jobs);
        drop(state);
        self.ready.notify_all();
        Ok(())
    }

    fn pop(&self) -> Option<ReadJob> {
        let mut state = self.lock();
        loop {
            if let Some(job) = state.jobs.pop_front() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .ready
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Stop accepting jobs and let workers drain everything already queued.
    fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        drop(state);
        self.ready.notify_all();
    }

    /// Stop the whole pool after an unexpected worker panic. Pending jobs are
    /// dropped so their reply channels disconnect instead of blocking callers.
    fn abort(&self) {
        let pending = {
            let mut state = self.lock();
            state.closed = true;
            std::mem::take(&mut state.jobs)
        };
        self.ready.notify_all();
        drop(pending);
    }
}

fn worker_loop(file: File, queue: &WorkQueue) {
    while let Some(job) = queue.pop() {
        let ReadJob {
            index,
            span,
            mut buffer,
            reply,
        } = job;
        let result = read_span_from(&file, &span, &mut buffer);
        let _ = reply.send(ReadCompletion {
            index,
            buffer,
            result,
        });
    }
}

pub struct IoPool {
    /// Persistent workers own one descriptor each so positional reads do not
    /// contend on shared descriptor state under `F_NOCACHE`.
    queue: Arc<WorkQueue>,
    worker_threads: Vec<JoinHandle<()>>,
    pub workers: usize,
}

impl IoPool {
    pub fn open(path: &Path, workers: usize, nocache: bool) -> io::Result<Self> {
        let workers = workers.max(1);
        let mut files = Vec::with_capacity(workers);
        for _ in 0..workers {
            let file = File::open(path)?;
            if nocache {
                #[cfg(target_os = "macos")]
                unsafe {
                    if libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) == -1 {
                        return Err(io::Error::last_os_error());
                    }
                }
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
            files.push(file);
        }
        let queue = Arc::new(WorkQueue::default());
        let mut worker_threads: Vec<JoinHandle<()>> = Vec::with_capacity(workers);
        for (worker_index, file) in files.into_iter().enumerate() {
            let worker_queue = Arc::clone(&queue);
            let panic_queue = Arc::clone(&queue);
            let spawn_result = std::thread::Builder::new()
                .name(format!("moe-io-{worker_index}"))
                .spawn(move || {
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        worker_loop(file, &worker_queue);
                    }));
                    if outcome.is_err() {
                        panic_queue.abort();
                    }
                });
            match spawn_result {
                Ok(thread) => worker_threads.push(thread),
                Err(error) => {
                    queue.close();
                    for thread in worker_threads {
                        let _ = thread.join();
                    }
                    return Err(error);
                }
            }
        }
        Ok(Self {
            queue,
            worker_threads,
            workers,
        })
    }

    /// Read one span into a fresh buffer.
    pub fn read_span(&self, span: &Span) -> io::Result<Vec<u8>> {
        let (buffer, result) = self.dispatch_read(span, Vec::new());
        result.map(|()| buffer)
    }

    /// Read one span into a caller-owned reusable buffer.
    ///
    /// Existing contents are discarded. If the read fails, `buffer` is left
    /// empty; its capacity is retained for a later read.
    pub fn read_span_into(&self, span: &Span, buffer: &mut Vec<u8>) -> io::Result<()> {
        let owned_buffer = std::mem::take(buffer);
        let (returned_buffer, result) = self.dispatch_read(span, owned_buffer);
        *buffer = returned_buffer;
        result
    }

    fn dispatch_read(&self, span: &Span, buffer: Vec<u8>) -> (Vec<u8>, io::Result<()>) {
        let (reply, receiver) = mpsc::channel();
        let job = ReadJob {
            index: 0,
            span: span.clone(),
            buffer,
            reply,
        };
        if let Err(mut rejected) = self.queue.push(job) {
            rejected.buffer.clear();
            return (rejected.buffer, Err(worker_unavailable()));
        }
        match receiver.recv() {
            Ok(completion) if completion.index == 0 => (completion.buffer, completion.result),
            Ok(mut completion) => {
                completion.buffer.clear();
                (
                    completion.buffer,
                    Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "IoPool worker returned an invalid result index",
                    )),
                )
            }
            Err(_) => (Vec::new(), Err(worker_unavailable())),
        }
    }

    /// Submit many positional reads to the persistent worker pool.
    ///
    /// The returned handle may be waited later, after overlapping useful
    /// caller work. No thread is spawned by this method; jobs are consumed by
    /// the workers created once in [`Self::open`].
    pub fn submit_spans(&self, spans: &[Span]) -> io::Result<ReadBatch> {
        let (reply, receiver) = mpsc::channel();
        let jobs: Vec<ReadJob> = spans
            .iter()
            .enumerate()
            .map(|(index, span)| ReadJob {
                index,
                span: span.clone(),
                buffer: Vec::new(),
                reply: reply.clone(),
            })
            .collect();
        drop(reply);
        self.queue
            .push_batch(jobs)
            .map_err(|_| worker_unavailable())?;

        Ok(ReadBatch {
            receiver,
            slots: (0..spans.len()).map(|_| None).collect(),
            completed: 0,
        })
    }

    /// Read many spans concurrently on the persistent worker pool.
    /// Returns buffers in the same order as `spans`.
    pub fn read_spans(&self, spans: &[Span]) -> io::Result<Vec<Vec<u8>>> {
        self.submit_spans(spans)?.wait()
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        self.queue.close();
        for thread in self.worker_threads.drain(..) {
            let _ = thread.join();
        }
    }
}
