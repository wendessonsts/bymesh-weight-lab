//! `moe-bench`: acceptance and decode CLI for phases 0–6.

use std::collections::BTreeSet;
#[cfg(target_os = "macos")]
use std::ffi::{CStr, CString};
use std::io;
#[cfg(target_os = "macos")]
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{Duration, Instant};

use bymesh_moe_runtime::cache::ExpertCache;
use bymesh_moe_runtime::decoder::{
    DecodeProbe, DecoderOptions, Qwen3MoeDecoder, TokenTimings, VectorFingerprint,
};
use bymesh_moe_runtime::gguf::{expert_map, read_catalog, ExpertKey, Span};
use bymesh_moe_runtime::io::IoPool;
use bymesh_moe_runtime::q6;
use bymesh_moe_runtime::scheduler::{
    BatchRequest, MicroBatchScheduler, PollDecision, SchedulerConfig,
};
use bymesh_moe_runtime::trace::{load_jsonl, trace_stats, Rng, ZipfTrace};
#[cfg(target_os = "macos")]
use rayon::prelude::*;

#[cfg(target_os = "macos")]
type GgmlQ6Gemv = unsafe extern "C" fn(
    libc::c_int,
    *mut f32,
    usize,
    *const libc::c_void,
    *const libc::c_void,
    libc::c_int,
    libc::c_int,
);

/// Runtime-loaded, commit-pinned llama.cpp internal kernel used to validate the lossless Q6_Kx8
/// layout before the kernel is made a permanent backend. Loading is explicit:
/// normal runtime commands retain no dependency on llama.cpp's dylibs.
#[cfg(target_os = "macos")]
struct GgmlQ6Kernel {
    handle: *mut libc::c_void,
    gemv: GgmlQ6Gemv,
}

#[cfg(target_os = "macos")]
unsafe impl Send for GgmlQ6Kernel {}
#[cfg(target_os = "macos")]
unsafe impl Sync for GgmlQ6Kernel {}

#[cfg(target_os = "macos")]
impl GgmlQ6Kernel {
    fn load(path: &Path, interleave: usize) -> io::Result<Self> {
        let path = CString::new(path.as_os_str().as_bytes()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "dylib path contains a NUL byte",
            )
        })?;
        // SAFETY: `path` is a live C string; dlopen owns its returned handle.
        let handle = unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(io::Error::other(dl_error("could not load ggml dylib")));
        }
        let symbol = match interleave {
            4 => c"ggml_gemv_q6_K_8x4_q8_K",
            8 => c"ggml_gemv_q6_K_8x8_q8_K",
            _ => {
                // SAFETY: handle came from the successful dlopen above.
                unsafe { libc::dlclose(handle) };
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("GGML Q6_Kx8 interleave must be 4 or 8, got {interleave}"),
                ));
            }
        };
        // SAFETY: clear a prior loader error, then resolve a symbol with the
        // exact public signature declared in ggml-cpu/repack.h.
        unsafe { libc::dlerror() };
        let address = unsafe { libc::dlsym(handle, symbol.as_ptr()) };
        if address.is_null() {
            let message = dl_error("could not resolve Q6_Kx8 kernel");
            // SAFETY: handle came from the successful dlopen above.
            unsafe { libc::dlclose(handle) };
            return Err(io::Error::other(message));
        }
        // SAFETY: dlsym returned the named C function, whose declaration is
        // mirrored by `GgmlQ6Gemv` above.
        let gemv = unsafe { std::mem::transmute::<*mut libc::c_void, GgmlQ6Gemv>(address) };
        Ok(Self { handle, gemv })
    }

    fn matvec(
        &self,
        repacked: &[u8],
        rows: usize,
        columns: usize,
        activation: &[q6::Q8KBlock],
    ) -> io::Result<Vec<f32>> {
        if rows == 0
            || columns == 0
            || !rows.is_multiple_of(8)
            || !columns.is_multiple_of(q6::BLOCK_VALUES)
            || activation.len() != columns / q6::BLOCK_VALUES
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid Q6_Kx8 matvec dimensions",
            ));
        }
        let expected = rows
            .checked_mul(columns / q6::BLOCK_VALUES)
            .and_then(|blocks| blocks.checked_mul(q6::BLOCK_BYTES))
            .ok_or_else(|| io::Error::other("Q6_Kx8 matrix size overflow"))?;
        if repacked.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expected {expected} repacked bytes, got {}", repacked.len()),
            ));
        }
        if !(repacked.as_ptr() as usize).is_multiple_of(std::mem::align_of::<u16>())
            || !(activation.as_ptr() as usize).is_multiple_of(std::mem::align_of::<q6::Q8KBlock>())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Q6_Kx8 or Q8_K storage does not meet the C ABI alignment",
            ));
        }
        let n = libc::c_int::try_from(columns)
            .map_err(|_| io::Error::other("Q6_K column count exceeds C int"))?;
        libc::c_int::try_from(rows)
            .map_err(|_| io::Error::other("Q6_K row count exceeds C int"))?;
        let groups = rows / 8;
        let group_bytes = 8 * (columns / q6::BLOCK_VALUES) * q6::BLOCK_BYTES;
        let groups_per_job = groups.div_ceil(rayon::current_num_threads().max(1));
        let rows_per_job = groups_per_job * 8;
        let bytes_per_job = groups_per_job * group_bytes;
        let mut output = vec![0.0f32; rows];
        output
            .par_chunks_mut(rows_per_job)
            .zip(repacked.par_chunks(bytes_per_job))
            .for_each(|(destination, weights)| {
                let nc = libc::c_int::try_from(destination.len()).expect("row chunk fits C int");
                // SAFETY: repacking and all lengths were validated above;
                // chunks begin at complete x8 groups and outputs are disjoint.
                unsafe {
                    (self.gemv)(
                        n,
                        destination.as_mut_ptr(),
                        destination.len(),
                        weights.as_ptr().cast(),
                        activation.as_ptr().cast(),
                        1,
                        nc,
                    );
                }
            });
        Ok(output)
    }
}

#[cfg(target_os = "macos")]
impl Drop for GgmlQ6Kernel {
    fn drop(&mut self) {
        // SAFETY: this object uniquely owns the live dlopen handle.
        unsafe { libc::dlclose(self.handle) };
    }
}

#[cfg(target_os = "macos")]
fn dl_error(context: &str) -> String {
    // SAFETY: dlerror returns either NULL or a process-owned NUL-terminated
    // diagnostic that remains valid until the next loader operation.
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        context.to_owned()
    } else {
        // SAFETY: non-NULL dlerror values are valid C strings.
        format!(
            "{context}: {}",
            unsafe { CStr::from_ptr(error) }.to_string_lossy()
        )
    }
}

fn arg_value<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|argument| argument == name)
        .and_then(|index| args.get(index + 1))
        .map(String::as_str)
}

fn parse_arg<T>(args: &[String], name: &str, default: T) -> io::Result<T>
where
    T: FromStr,
    T::Err: std::fmt::Display,
{
    match arg_value(args, name) {
        Some(value) => value.parse().map_err(|error| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid {name} value {value:?}: {error}"),
            )
        }),
        None => Ok(default),
    }
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|argument| argument == name)
}

fn decimal_gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

fn bytes_from_gb(value: f64, name: &str) -> io::Result<u64> {
    if !value.is_finite() || value <= 0.0 || value > u64::MAX as f64 / 1e9 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{name} must be a positive finite decimal GB value"),
        ));
    }
    Ok((value * 1e9) as u64)
}

fn rss_gb() -> f64 {
    let output = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &std::process::id().to_string()])
        .output();
    output
        .ok()
        .and_then(|output| {
            String::from_utf8_lossy(&output.stdout)
                .trim()
                .parse::<f64>()
                .ok()
        })
        .unwrap_or(0.0)
        * 1024.0
        / 1e9
}

fn peak_rss_gb() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: getrusage initializes the supplied structure on success.
    let result = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
    if result != 0 {
        return 0.0;
    }
    // SAFETY: the successful call above initialized `usage`.
    let maximum = unsafe { usage.assume_init() }.ru_maxrss as f64;
    #[cfg(target_os = "macos")]
    return maximum / 1e9;
    #[cfg(not(target_os = "macos"))]
    return maximum * 1024.0 / 1e9;
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (command, path) = match (args.first(), args.get(1)) {
        (Some(command), Some(path)) => (command.as_str(), PathBuf::from(path)),
        _ => {
            usage();
            std::process::exit(2);
        }
    };
    if let Some(threads) = arg_value(&args, "--threads") {
        let threads: usize = match threads.parse() {
            Ok(value) if value > 0 => value,
            _ => {
                eprintln!("error: --threads must be a positive integer");
                std::process::exit(2);
            }
        };
        if let Err(error) = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
        {
            eprintln!("error: could not configure compute threads: {error}");
            std::process::exit(2);
        }
    }
    let result = match command {
        "expert-map" => cmd_expert_map(&path),
        "catalog" => cmd_catalog(&path),
        "iostress" => cmd_iostress(&path, &args),
        "replay" => cmd_replay(&path, &args),
        "verify" => cmd_verify(&path, &args),
        "q6-bench" => cmd_q6_bench(&path, &args),
        "decode" => cmd_decode(&path, &args),
        "generate" => cmd_generate(&path, &args),
        "chat" => cmd_chat(&path, &args),
        "perplexity" => cmd_perplexity(&path, &args),
        "trace-stats" => cmd_trace_stats(&path, &args),
        "scheduler-plan" => cmd_scheduler_plan(&path, &args),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown command {other}"),
        )),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

fn usage() {
    eprintln!(
        "usage: moe-bench <expert-map|catalog|iostress|replay|verify|q6-bench|decode|generate|perplexity|trace-stats|scheduler-plan> <path> [flags]"
    );
}

fn cmd_expert_map(path: &Path) -> io::Result<()> {
    let map = expert_map(path)?;
    println!(
        "{{\n  \"dense_gb\": {:.3},\n  \"expert_gb\": {:.3},\n  \"layers\": {},\n  \"experts_per_layer\": {},\n  \"slice_mb\": {:.4},\n  \"slices\": {}\n}}",
        decimal_gb(map.dense_bytes),
        decimal_gb(map.expert_bytes),
        map.n_layers,
        map.n_expert,
        map.slice_bytes as f64 / 1e6,
        map.slices.len()
    );
    Ok(())
}

fn cmd_catalog(path: &Path) -> io::Result<()> {
    let catalog = read_catalog(path)?;
    let config = catalog.qwen3_moe_config()?;
    println!(
        "{{\n  \"version\": {},\n  \"data_offset\": {},\n  \"tensors\": {},\n  \"complete_experts\": {},\n  \"layers\": {},\n  \"hidden\": {},\n  \"attention_heads\": {},\n  \"kv_heads\": {},\n  \"head_dim\": {},\n  \"expert_ff\": {},\n  \"experts\": {},\n  \"experts_used\": {},\n  \"vocab\": {}\n}}",
        catalog.version,
        catalog.data_offset,
        catalog.tensors.len(),
        catalog.expert_weights.len(),
        config.layers,
        config.hidden_size,
        config.attention_heads,
        config.kv_heads,
        config.key_length,
        config.expert_feed_forward_size,
        config.expert_count,
        config.experts_used,
        config.vocab_size
    );
    Ok(())
}

fn cmd_iostress(path: &Path, args: &[String]) -> io::Result<()> {
    let depth: usize = parse_arg(args, "--depth", 8)?;
    let seconds: f64 = parse_arg(args, "--seconds", 5.0)?;
    if depth == 0 || !seconds.is_finite() || seconds <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "depth and seconds must be positive",
        ));
    }
    let map = expert_map(path)?;
    let pool = IoPool::open(path, depth, !has_flag(args, "--cached"))?;
    let all_spans: Vec<_> = map.slices.values().flatten().cloned().collect();
    let mut rng = Rng::new(7);
    let started = Instant::now();
    let mut total_bytes = 0u64;
    let mut reads = 0u64;
    while started.elapsed().as_secs_f64() < seconds {
        let batch: Vec<_> = (0..depth * 16)
            .map(|_| all_spans[(rng.next_u64() % all_spans.len() as u64) as usize].clone())
            .collect();
        let buffers = pool.read_spans(&batch)?;
        total_bytes += buffers
            .iter()
            .map(|buffer| buffer.len() as u64)
            .sum::<u64>();
        reads += buffers.len() as u64;
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{{\"depth\": {depth}, \"gbps\": {:.2}, \"reads_per_second\": {:.0}, \"gb_read\": {:.2}}}",
        total_bytes as f64 / elapsed / 1e9,
        reads as f64 / elapsed,
        decimal_gb(total_bytes)
    );
    Ok(())
}

fn cmd_replay(path: &Path, args: &[String]) -> io::Result<()> {
    let budget_gb: f64 = parse_arg(args, "--budget-gb", 15.0)?;
    let overhead_gb: f64 = parse_arg(args, "--overhead-gb", 1.5)?;
    let tokens: usize = parse_arg(args, "--tokens", 64)?;
    let zipf: f64 = parse_arg(args, "--zipf", 1.0)?;
    let workers: usize = parse_arg(args, "--workers", 8)?;
    // Phase 2 is deliberately LRU-only unless pinning is requested.
    let pinned_fraction: f64 = parse_arg(args, "--pinned-frac", 0.0)?;
    let rerank_every: u64 = parse_arg(args, "--rerank-every", 64)?;
    let pin_warmup: u64 = parse_arg(args, "--pin-warmup", 500)?;
    if tokens == 0 || workers == 0 || !(0.0..=1.0).contains(&pinned_fraction) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "tokens/workers/pinned fraction are invalid",
        ));
    }

    let map = expert_map(path)?;
    let total_budget = bytes_from_gb(budget_gb, "--budget-gb")?;
    let overhead = bytes_from_gb(overhead_gb, "--overhead-gb")?;
    let cache_budget = total_budget
        .checked_sub(map.dense_bytes)
        .and_then(|value| value.checked_sub(overhead))
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "budget does not cover dense weights plus overhead",
            )
        })?;
    let pool = IoPool::open(path, workers, !has_flag(args, "--cached"))?;
    let mut cache = ExpertCache::new_with_warmup(
        &map,
        &pool,
        cache_budget,
        pinned_fraction,
        rerank_every,
        pin_warmup,
    );

    let steps: Vec<Vec<Vec<ExpertKey>>> = match arg_value(args, "--trace-in") {
        Some(trace_path) => load_jsonl(Path::new(trace_path))?,
        None => {
            let mut generator = ZipfTrace::new(map.n_layers, map.n_expert, 8, zipf, 0);
            (0..tokens).map(|_| generator.next_token()).collect()
        }
    };
    if steps.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "trace is empty",
        ));
    }

    let started = Instant::now();
    let mut per_token = Vec::with_capacity(steps.len());
    for step in &steps {
        let token_started = Instant::now();
        for layer_keys in step {
            cache.fetch_layer(layer_keys)?;
        }
        cache.end_token();
        per_token.push(token_started.elapsed().as_secs_f64());
    }
    let elapsed = started.elapsed().as_secs_f64();
    let warm = &per_token[per_token.len() / 2..];
    let warm_mean = warm.iter().sum::<f64>() / warm.len() as f64;
    let accesses = cache.stats.hits + cache.stats.misses;
    println!(
        "{{\n  \"tokens\": {},\n  \"hit_rate\": {:.4},\n  \"gb_faulted_total\": {:.2},\n  \"gb_faulted_per_token\": {:.3},\n  \"seconds_total\": {:.2},\n  \"warm_ms_per_token\": {:.1},\n  \"io_bound_tokens_per_second\": {:.2},\n  \"cache_budget_gb\": {:.3},\n  \"cache_resident_gb\": {:.3},\n  \"cache_peak_owned_gb\": {:.3},\n  \"process_rss_gb\": {:.2},\n  \"process_peak_rss_gb\": {:.2}\n}}",
        steps.len(),
        cache.stats.hits as f64 / accesses.max(1) as f64,
        decimal_gb(cache.stats.bytes_faulted),
        decimal_gb(cache.stats.bytes_faulted) / steps.len() as f64,
        elapsed,
        warm_mean * 1e3,
        1.0 / warm_mean,
        decimal_gb(cache_budget),
        decimal_gb(cache.resident_bytes()),
        decimal_gb(cache.peak_owned_bytes()),
        rss_gb(),
        peak_rss_gb()
    );
    Ok(())
}

fn cmd_verify(path: &Path, args: &[String]) -> io::Result<()> {
    let samples: usize = parse_arg(args, "--samples", 64)?;
    let map = expert_map(path)?;
    let pool = IoPool::open(path, 8, false)?;
    let keys: Vec<ExpertKey> = map.slices.keys().copied().collect();
    let mut rng = Rng::new(11);
    let mut cache = ExpertCache::new(&map, &pool, u64::MAX, 0.0, 0);
    let direct = IoPool::open(path, 1, false)?;
    for _ in 0..samples {
        let key = keys[(rng.next_u64() % keys.len() as u64) as usize];
        cache.fetch_layer(&[key])?;
        let cached = cache.get(&key).expect("resident after fetch");
        for (buffer, span) in cached.iter().zip(&map.slices[&key]) {
            if *buffer != direct.read_span(span)? {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("mismatch at layer {} expert {}", key.layer, key.expert),
                ));
            }
        }
    }
    println!("{{\"verified_experts\": {samples}, \"bit_exact\": true}}");
    Ok(())
}

fn cmd_q6_bench(path: &Path, args: &[String]) -> io::Result<()> {
    let tensor_name = arg_value(args, "--tensor").unwrap_or("blk.0.attn_q.weight");
    let seconds: f64 = parse_arg(args, "--seconds", 2.0)?;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--seconds must be positive",
        ));
    }
    let catalog = read_catalog(path)?;
    let tensor = catalog.tensor(tensor_name)?;
    if tensor.type_code != 14 || !(tensor.dims.len() == 2 || tensor.dims.len() == 3) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "q6-bench tensor must be a rank-2 Q6_K matrix or rank-3 expert stack",
        ));
    }
    let columns = tensor.dims[0] as usize;
    let rows = tensor.dims[1] as usize;
    let (span, expert) = if tensor.dims.len() == 3 {
        let expert_count = tensor.dims[2] as usize;
        let expert: usize = parse_arg(args, "--expert", 0)?;
        if expert >= expert_count || tensor.len % expert_count as u64 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expert {expert} is outside 0..{expert_count}"),
            ));
        }
        let len = tensor.len / expert_count as u64;
        (
            Span {
                offset: tensor.offset + expert as u64 * len,
                len,
            },
            Some(expert),
        )
    } else {
        (tensor.span(), None)
    };
    let pool = IoPool::open(path, 1, false)?;
    let bytes = pool.read_span(&span)?;
    let input: Vec<f32> = (0..columns)
        .map(|index| ((index as f32 * 0.013_579).sin() * 0.25) + 0.01)
        .collect();
    let activation = q6::quantize_q8_k(&input)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let warmup = q6::matvec_q8_k(&bytes, rows, columns, &activation)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
    let mut checksum: f64 = warmup.iter().map(|value| f64::from(*value)).sum();
    let started = Instant::now();
    let mut iterations = 0u64;
    while started.elapsed().as_secs_f64() < seconds {
        let output = q6::matvec_q8_k(&bytes, rows, columns, &activation)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        checksum += output.iter().map(|value| f64::from(*value)).sum::<f64>();
        iterations += 1;
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{{\n  \"tensor\": \"{}\",\n  \"expert\": {},\n  \"kernel\": \"rust-row-major-tile4\",\n  \"activation\": \"Q8_K\",\n  \"rows\": {rows},\n  \"columns\": {columns},\n  \"encoded_mb\": {:.3},\n  \"iterations\": {iterations},\n  \"seconds\": {:.3},\n  \"effective_gbps\": {:.2},\n  \"checksum\": {:.7e}\n}}",
        tensor.name,
        expert.map_or_else(|| "null".to_owned(), |value| value.to_string()),
        span.len as f64 / 1e6,
        elapsed,
        span.len as f64 * iterations as f64 / elapsed / 1e9,
        checksum
    );

    if let Some(library) = arg_value(args, "--ggml-lib") {
        #[cfg(target_os = "macos")]
        {
            let interleave: usize = parse_arg(args, "--ggml-interleave", 8)?;
            let repack_started = Instant::now();
            let mut repacked = bytes.clone();
            q6::repack_q6_k_x8_in_place(&mut repacked, rows, columns, interleave)
                .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
            let repack_ms = repack_started.elapsed().as_secs_f64() * 1e3;
            let kernel = GgmlQ6Kernel::load(Path::new(library), interleave)?;
            let packed_warmup = kernel.matvec(&repacked, rows, columns, &activation)?;
            let mut max_abs_error = 0.0f32;
            let mut max_rel_error = 0.0f32;
            let mut mismatches = 0usize;
            for (&packed, &reference) in packed_warmup.iter().zip(&warmup) {
                if !packed.is_finite() || !reference.is_finite() {
                    mismatches += 1;
                    continue;
                }
                let absolute = (packed - reference).abs();
                let relative = absolute / reference.abs().max(1.0e-6);
                max_abs_error = max_abs_error.max(absolute);
                max_rel_error = max_rel_error.max(relative);
                if absolute > 0.05 + 5.0e-5 * reference.abs() {
                    mismatches += 1;
                }
            }
            if mismatches != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "GGML Q6_Kx8 output failed numerical validation in {mismatches}/{rows} rows"
                    ),
                ));
            }

            let mut packed_checksum: f64 =
                packed_warmup.iter().map(|value| f64::from(*value)).sum();
            let packed_started = Instant::now();
            let mut packed_iterations = 0u64;
            while packed_started.elapsed().as_secs_f64() < seconds {
                let output = kernel.matvec(&repacked, rows, columns, &activation)?;
                packed_checksum += output.iter().map(|value| f64::from(*value)).sum::<f64>();
                packed_iterations += 1;
            }
            let packed_elapsed = packed_started.elapsed().as_secs_f64();
            println!(
                "{{\n  \"tensor\": \"{}\",\n  \"expert\": {},\n  \"kernel\": \"ggml-q6-k-x8x{interleave}\",\n  \"activation\": \"Q8_K\",\n  \"rows\": {rows},\n  \"columns\": {columns},\n  \"encoded_mb\": {:.3},\n  \"repack_ms\": {:.3},\n  \"iterations\": {packed_iterations},\n  \"seconds\": {:.3},\n  \"effective_gbps\": {:.2},\n  \"max_abs_error\": {:.7e},\n  \"max_rel_error\": {:.7e},\n  \"tolerance_mismatches\": {mismatches},\n  \"checksum\": {:.7e}\n}}",
                tensor.name,
                expert.map_or_else(|| "null".to_owned(), |value| value.to_string()),
                span.len as f64 / 1e6,
                repack_ms,
                packed_elapsed,
                span.len as f64 * packed_iterations as f64 / packed_elapsed / 1e9,
                max_abs_error,
                max_rel_error,
                packed_checksum
            );
        }
        #[cfg(not(target_os = "macos"))]
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            format!("--ggml-lib is only supported on macOS, received {library}"),
        ));
    }
    Ok(())
}

fn decoder_from_args<'a>(
    path: &Path,
    args: &[String],
    catalog: &'a bymesh_moe_runtime::gguf::GgufCatalog,
    map: &'a bymesh_moe_runtime::gguf::ExpertMap,
    pool: &'a IoPool,
) -> io::Result<Qwen3MoeDecoder<'a>> {
    let budget_gb: f64 = parse_arg(args, "--budget-gb", 15.0)?;
    let overhead_gb: f64 = parse_arg(args, "--overhead-gb", 1.5)?;
    let pinned_fraction: f64 = parse_arg(args, "--pinned-frac", 0.75)?;
    let rerank_every: u64 = parse_arg(args, "--rerank-every", 64)?;
    let pin_warmup_tokens: u64 = parse_arg(args, "--pin-warmup", 500)?;
    let probe_layer = arg_value(args, "--probe-layer")
        .map(|value| {
            value.parse::<usize>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid --probe-layer value {value:?}: {error}"),
                )
            })
        })
        .transpose()?;
    let _ = path;
    Qwen3MoeDecoder::load(
        catalog,
        map,
        pool,
        DecoderOptions {
            total_budget_bytes: bytes_from_gb(budget_gb, "--budget-gb")?,
            overhead_bytes: bytes_from_gb(overhead_gb, "--overhead-gb")?,
            pinned_fraction,
            rerank_every,
            pin_warmup_tokens,
            overlap_demand_io: !has_flag(args, "--no-overlap-demand"),
            prefetch_pinned: has_flag(args, "--prefetch") && !has_flag(args, "--no-prefetch"),
            staged_experts: has_flag(args, "--staged-expert-schedule"),
            dag_experts: !has_flag(args, "--no-dag-expert-schedule")
                && !has_flag(args, "--staged-expert-schedule"),
            probe_layer,
        },
    )
}

fn cmd_decode(path: &Path, args: &[String]) -> io::Result<()> {
    let tokens = match (
        arg_value(args, "--token-ids"),
        arg_value(args, "--tokens-file"),
    ) {
        (Some(text), None) => parse_tokens(text)?,
        (None, Some(token_path)) => parse_tokens(&std::fs::read_to_string(token_path)?)?,
        (Some(_), Some(_)) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "decode accepts only one of --token-ids and --tokens-file",
            ));
        }
        (None, None) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "decode requires --token-ids ID,ID,... or --tokens-file FILE",
            ));
        }
    };
    if tokens.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "no tokens"));
    }
    let workers: usize = parse_arg(args, "--workers", 8)?;
    let catalog = read_catalog(path)?;
    let map = catalog.expert_map();
    let pool = IoPool::open(path, workers, !has_flag(args, "--cached"))?;
    let load_started = Instant::now();
    let mut decoder = decoder_from_args(path, args, &catalog, &map, &pool)?;
    let load_seconds = load_started.elapsed().as_secs_f64();
    if let Some(trace_path) = arg_value(args, "--trace-out") {
        decoder.set_trace_path(Path::new(trace_path))?;
    }
    let decode_started = Instant::now();
    let mut last = None;
    let mut faulted = 0u64;
    let mut demand_faulted = 0u64;
    let mut prefetched = 0u64;
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut timings = TokenTimings::default();
    for (index, token) in tokens.iter().copied().enumerate() {
        let output = decoder.decode_token(token, index + 1 == tokens.len())?;
        faulted += output.bytes_faulted;
        demand_faulted += output.demand_bytes_faulted;
        prefetched += output.prefetch_bytes_faulted;
        hits += output.cache_hits;
        misses += output.cache_misses;
        add_timings(&mut timings, &output.timings);
        last = Some(output);
    }
    decoder.flush_trace()?;
    let elapsed = decode_started.elapsed().as_secs_f64();
    let last = last.expect("token list is non-empty");
    let logits = last.logits.as_ref().expect("last token requested logits");
    let top = top_logits(logits, 10);
    let probe = last
        .probe
        .as_ref()
        .map(format_decode_probe)
        .unwrap_or_else(|| "null".to_string());
    println!(
        "{{\n  \"tokens\": {},\n  \"load_seconds\": {:.3},\n  \"decode_seconds\": {:.3},\n  \"tokens_per_second\": {:.3},\n  \"routes_per_token\": {},\n  \"cache_hits\": {hits},\n  \"cache_misses\": {misses},\n  \"hit_rate\": {:.5},\n  \"gb_faulted_total\": {:.3},\n  \"gb_faulted_demand\": {:.3},\n  \"gb_prefetched\": {:.3},\n  \"attention_ms_per_token\": {:.3},\n  \"expert_io_submit_ms_per_token\": {:.3},\n  \"expert_io_wall_ms_per_token\": {:.3},\n  \"expert_stage_wall_ms_per_token\": {:.3},\n  \"prefetch_submit_ms_per_token\": {:.3},\n  \"prefetch_wait_ms_per_token\": {:.3},\n  \"logits_ms_per_token\": {:.3},\n  \"prefetch_batches_completed\": {},\n  \"prefetch_errors\": {},\n  \"dense_gb\": {:.3},\n  \"cache_resident_gb\": {:.3},\n  \"cache_peak_owned_gb\": {:.3},\n  \"rss_gb\": {:.3},\n  \"peak_rss_gb\": {:.3},\n  \"top_logits\": {},\n  \"probe\": {}\n}}",
        tokens.len(),
        load_seconds,
        elapsed,
        tokens.len() as f64 / elapsed,
        last.routes.iter().map(Vec::len).sum::<usize>(),
        hits as f64 / (hits + misses).max(1) as f64,
        decimal_gb(faulted),
        decimal_gb(demand_faulted),
        decimal_gb(prefetched),
        duration_ms_per_token(timings.attention_compute, tokens.len()),
        duration_ms_per_token(timings.expert_io_submit, tokens.len()),
        duration_ms_per_token(timings.expert_io_wall, tokens.len()),
        duration_ms_per_token(timings.expert_stage, tokens.len()),
        duration_ms_per_token(timings.prefetch_submit, tokens.len()),
        duration_ms_per_token(timings.prefetch_wait, tokens.len()),
        duration_ms_per_token(timings.logits_compute, tokens.len()),
        decoder.cache().prefetch_stats.completed,
        decoder.cache().prefetch_stats.errors,
        decimal_gb(decoder.dense_bytes()),
        decimal_gb(decoder.cache().resident_bytes()),
        decimal_gb(decoder.cache().peak_owned_bytes()),
        rss_gb(),
        peak_rss_gb(),
        format_top_logits(&top),
        probe,
    );
    Ok(())
}

fn cmd_generate(path: &Path, args: &[String]) -> io::Result<()> {
    let prompt_text = arg_value(args, "--token-ids").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "generate requires --token-ids ID,ID,...",
        )
    })?;
    let prompt = parse_tokens(prompt_text)?;
    let n_predict: usize = parse_arg(args, "--n-predict", 16)?;
    let workers: usize = parse_arg(args, "--workers", 8)?;
    let eos_id: i64 = parse_arg(args, "--eos-id", -1)?;
    if prompt.is_empty() || n_predict == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "prompt and --n-predict must be non-empty",
        ));
    }

    let catalog = read_catalog(path)?;
    let map = catalog.expert_map();
    let pool = IoPool::open(path, workers, !has_flag(args, "--cached"))?;
    let mut decoder = decoder_from_args(path, args, &catalog, &map, &pool)?;
    if let Some(trace_path) = arg_value(args, "--trace-out") {
        decoder.set_trace_path(Path::new(trace_path))?;
    }

    let mut last_prompt = None;
    for (index, token) in prompt.iter().copied().enumerate() {
        last_prompt = Some(decoder.decode_token(token, index + 1 == prompt.len())?);
    }
    let prefetch_completed_before = decoder.cache().prefetch_stats.completed;
    let prefetch_errors_before = decoder.cache().prefetch_stats.errors;
    let mut next = argmax(
        last_prompt
            .as_ref()
            .and_then(|output| output.logits.as_deref())
            .expect("last prompt token requested logits"),
    );
    let started = Instant::now();
    let mut generated = Vec::with_capacity(n_predict);
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut faulted = 0u64;
    let mut demand_faulted = 0u64;
    let mut prefetched = 0u64;
    let mut timings = TokenTimings::default();
    for _ in 0..n_predict {
        if eos_id >= 0 && next as i64 == eos_id {
            break;
        }
        generated.push(next as u32);
        let output = decoder.decode_token(next as u32, true)?;
        hits += output.cache_hits;
        misses += output.cache_misses;
        faulted += output.bytes_faulted;
        demand_faulted += output.demand_bytes_faulted;
        prefetched += output.prefetch_bytes_faulted;
        add_timings(&mut timings, &output.timings);
        next = argmax(
            output
                .logits
                .as_deref()
                .expect("generation requests logits"),
        );
    }
    decoder.flush_trace()?;
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{{\n  \"prompt_tokens\": {},\n  \"generated_tokens\": {},\n  \"seconds\": {:.3},\n  \"tokens_per_second\": {:.3},\n  \"cache_hits\": {hits},\n  \"cache_misses\": {misses},\n  \"hit_rate\": {:.5},\n  \"gb_faulted_total\": {:.3},\n  \"gb_faulted_demand\": {:.3},\n  \"gb_prefetched\": {:.3},\n  \"attention_ms_per_token\": {:.3},\n  \"expert_io_submit_ms_per_token\": {:.3},\n  \"expert_io_wall_ms_per_token\": {:.3},\n  \"expert_stage_wall_ms_per_token\": {:.3},\n  \"prefetch_submit_ms_per_token\": {:.3},\n  \"prefetch_wait_ms_per_token\": {:.3},\n  \"logits_ms_per_token\": {:.3},\n  \"prefetch_batches_completed\": {},\n  \"prefetch_errors\": {},\n  \"cache_peak_owned_gb\": {:.3},\n  \"peak_rss_gb\": {:.3},\n  \"token_ids\": {}\n}}",
        prompt.len(),
        generated.len(),
        elapsed,
        generated.len() as f64 / elapsed,
        hits as f64 / (hits + misses).max(1) as f64,
        decimal_gb(faulted),
        decimal_gb(demand_faulted),
        decimal_gb(prefetched),
        duration_ms_per_token(timings.attention_compute, generated.len()),
        duration_ms_per_token(timings.expert_io_submit, generated.len()),
        duration_ms_per_token(timings.expert_io_wall, generated.len()),
        duration_ms_per_token(timings.expert_stage, generated.len()),
        duration_ms_per_token(timings.prefetch_submit, generated.len()),
        duration_ms_per_token(timings.prefetch_wait, generated.len()),
        duration_ms_per_token(timings.logits_compute, generated.len()),
        decoder
            .cache()
            .prefetch_stats
            .completed
            .saturating_sub(prefetch_completed_before),
        decoder
            .cache()
            .prefetch_stats
            .errors
            .saturating_sub(prefetch_errors_before),
        decimal_gb(decoder.cache().peak_owned_bytes()),
        peak_rss_gb(),
        format_token_ids(&generated),
    );
    Ok(())
}

fn cmd_perplexity(path: &Path, args: &[String]) -> io::Result<()> {
    let token_path = arg_value(args, "--tokens-file").ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "perplexity requires --tokens-file FILE",
        )
    })?;
    let tokens = parse_tokens(&std::fs::read_to_string(token_path)?)?;
    if tokens.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "perplexity needs at least two token IDs",
        ));
    }
    let workers: usize = parse_arg(args, "--workers", 8)?;
    let catalog = read_catalog(path)?;
    let map = catalog.expert_map();
    let pool = IoPool::open(path, workers, !has_flag(args, "--cached"))?;
    let mut decoder = decoder_from_args(path, args, &catalog, &map, &pool)?;
    if let Some(trace_path) = arg_value(args, "--trace-out") {
        decoder.set_trace_path(Path::new(trace_path))?;
    }
    let started = Instant::now();
    let mut negative_log_likelihood = 0.0f64;
    let mut timings = TokenTimings::default();
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut demand_bytes = 0u64;
    let mut prefetched_bytes = 0u64;
    for window in tokens.windows(2) {
        let output = decoder.decode_token(window[0], true)?;
        add_timings(&mut timings, &output.timings);
        hits = hits.saturating_add(output.cache_hits);
        misses = misses.saturating_add(output.cache_misses);
        demand_bytes = demand_bytes.saturating_add(output.demand_bytes_faulted);
        prefetched_bytes = prefetched_bytes.saturating_add(output.prefetch_bytes_faulted);
        let logits = output.logits.expect("perplexity requests logits");
        let target = window[1] as usize;
        if target >= logits.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "target token is outside logits",
            ));
        }
        negative_log_likelihood += logsumexp(&logits) - f64::from(logits[target]);
    }
    decoder.flush_trace()?;
    let scored = tokens.len() - 1;
    let mean = negative_log_likelihood / scored as f64;
    let elapsed = started.elapsed().as_secs_f64();
    let accesses = hits.saturating_add(misses);
    println!(
        "{{\n  \"scored_tokens\": {scored},\n  \"negative_log_likelihood\": {:.9},\n  \"perplexity\": {:.9},\n  \"seconds\": {:.3},\n  \"tokens_per_second\": {:.3},\n  \"cache_hits\": {hits},\n  \"cache_misses\": {misses},\n  \"hit_rate\": {:.5},\n  \"gb_faulted_demand\": {:.3},\n  \"gb_prefetched\": {:.3},\n  \"attention_ms_per_token\": {:.3},\n  \"expert_io_submit_ms_per_token\": {:.3},\n  \"expert_io_wall_ms_per_token\": {:.3},\n  \"expert_stage_wall_ms_per_token\": {:.3},\n  \"prefetch_submit_ms_per_token\": {:.3},\n  \"prefetch_wait_ms_per_token\": {:.3},\n  \"logits_ms_per_token\": {:.3},\n  \"cache_peak_owned_gb\": {:.3},\n  \"peak_rss_gb\": {:.3}\n}}",
        negative_log_likelihood,
        mean.exp(),
        elapsed,
        scored as f64 / elapsed,
        hits as f64 / accesses.max(1) as f64,
        decimal_gb(demand_bytes),
        decimal_gb(prefetched_bytes),
        duration_ms_per_token(timings.attention_compute, scored),
        duration_ms_per_token(timings.expert_io_submit, scored),
        duration_ms_per_token(timings.expert_io_wall, scored),
        duration_ms_per_token(timings.expert_stage, scored),
        duration_ms_per_token(timings.prefetch_submit, scored),
        duration_ms_per_token(timings.prefetch_wait, scored),
        duration_ms_per_token(timings.logits_compute, scored),
        decimal_gb(decoder.cache().peak_owned_bytes()),
        peak_rss_gb()
    );
    Ok(())
}

fn cmd_trace_stats(path: &Path, args: &[String]) -> io::Result<()> {
    let experts: u32 = parse_arg(args, "--experts", 128)?;
    let cache_per_layer: f64 = parse_arg(args, "--cache-per-layer", 65.0)?;
    let tokens = load_jsonl(path)?;
    let stats = trace_stats(&tokens, experts, cache_per_layer)?;
    let mean_zipf = stats.layers.iter().map(|layer| layer.zipf_s).sum::<f64>()
        / stats.layers.len().max(1) as f64;
    let mean_static = stats
        .layers
        .iter()
        .map(|layer| layer.static_hit)
        .sum::<f64>()
        / stats.layers.len().max(1) as f64;
    let mean_che = stats.layers.iter().map(|layer| layer.che_hit).sum::<f64>()
        / stats.layers.len().max(1) as f64;
    println!(
        "{{\n  \"tokens\": {},\n  \"accesses\": {},\n  \"layers\": {},\n  \"mean_zipf_s\": {:.5},\n  \"mean_static_hit\": {:.5},\n  \"mean_che_hit\": {:.5}\n}}",
        stats.tokens,
        stats.accesses,
        stats.layers.len(),
        mean_zipf,
        mean_static,
        mean_che
    );
    Ok(())
}

fn cmd_scheduler_plan(path: &Path, args: &[String]) -> io::Result<()> {
    let batch_size: usize = parse_arg(args, "--batch", 16)?;
    let lookahead: usize = parse_arg(args, "--lookahead", 64)?;
    let max_bypass_batches: u32 = parse_arg(args, "--max-bypass", 3)?;
    if batch_size == 0 || lookahead == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--batch and --lookahead must be positive",
        ));
    }
    let tokens = load_jsonl(path)?;
    if tokens.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "trace is empty",
        ));
    }
    let routes: Vec<BTreeSet<ExpertKey>> = tokens
        .iter()
        .map(|token| token.iter().flatten().copied().collect())
        .collect();
    let fifo_unions: Vec<usize> = routes
        .chunks(batch_size)
        .map(|chunk| {
            chunk
                .iter()
                .flat_map(BTreeSet::iter)
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
        })
        .collect();

    let config = SchedulerConfig {
        max_batch_size: batch_size,
        max_queue_len: routes.len(),
        max_batch_delay: Duration::ZERO,
        default_timeout: None,
        deadline_guard: Duration::ZERO,
        route_lookahead: lookahead,
        max_bypass_batches,
        max_union_experts: None,
    };
    let mut scheduler = MicroBatchScheduler::new(config)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    let now = Instant::now();
    for (stream_id, route) in routes.iter().cloned().enumerate() {
        scheduler
            .enqueue(now, BatchRequest::new(stream_id as u64, stream_id, route))
            .map_err(|error| io::Error::other(error.to_string()))?;
    }
    let mut planned_unions = Vec::new();
    while !scheduler.is_empty() {
        let outcome = scheduler.poll(now);
        if !outcome.expired.is_empty() {
            return Err(io::Error::other(
                "scheduler unexpectedly expired trace work",
            ));
        }
        match outcome.decision {
            PollDecision::Dispatch(batch) => planned_unions.push(batch.route_union.len()),
            PollDecision::Idle => break,
            PollDecision::WaitUntil(_) => {
                return Err(io::Error::other(
                    "zero-delay scheduler unexpectedly requested a wait",
                ));
            }
        }
    }
    let fifo_total: usize = fifo_unions.iter().sum();
    let planned_total: usize = planned_unions.iter().sum();
    let reduction = if fifo_total == 0 {
        0.0
    } else {
        1.0 - planned_total as f64 / fifo_total as f64
    };
    println!(
        "{{\n  \"requests\": {},\n  \"batch_size\": {batch_size},\n  \"batches\": {},\n  \"lookahead\": {lookahead},\n  \"fifo_union_total\": {fifo_total},\n  \"planned_union_total\": {planned_total},\n  \"union_reduction\": {:.5},\n  \"fifo_mean_union\": {:.3},\n  \"planned_mean_union\": {:.3},\n  \"planned_max_union\": {}\n}}",
        routes.len(),
        planned_unions.len(),
        reduction,
        fifo_total as f64 / fifo_unions.len().max(1) as f64,
        planned_total as f64 / planned_unions.len().max(1) as f64,
        planned_unions.iter().copied().max().unwrap_or(0),
    );
    Ok(())
}

fn parse_tokens(text: &str) -> io::Result<Vec<u32>> {
    text.split(|character: char| character.is_whitespace() || matches!(character, ',' | '[' | ']'))
        .filter(|part| !part.is_empty())
        .map(|part| {
            part.parse::<u32>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("invalid token ID {part:?}: {error}"),
                )
            })
        })
        .collect()
}

fn top_logits(logits: &[f32], count: usize) -> Vec<(usize, f32)> {
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_unstable_by(|left, right| logits[*right].total_cmp(&logits[*left]));
    indices
        .into_iter()
        .take(count)
        .map(|index| (index, logits[index]))
        .collect()
}

fn format_top_logits(values: &[(usize, f32)]) -> String {
    let body = values
        .iter()
        .map(|(token, value)| format!("[{token},{value:.7}]"))
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn format_fingerprint(value: &VectorFingerprint) -> String {
    format!(
        "{{\"len\":{},\"first\":[{:.9},{:.9},{:.9}],\"last\":[{:.9},{:.9},{:.9}],\"sum\":{:.9}}}",
        value.len,
        value.first[0],
        value.first[1],
        value.first[2],
        value.last[0],
        value.last[1],
        value.last[2],
        value.sum,
    )
}

fn format_optional_fingerprint(value: Option<&VectorFingerprint>) -> String {
    value
        .map(format_fingerprint)
        .unwrap_or_else(|| "null".to_string())
}

fn format_decode_probe(probe: &DecodeProbe) -> String {
    let selected = probe
        .selected
        .iter()
        .map(|(expert, weight)| format!("[{expert},{weight:.9}]"))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        concat!(
            "{{\"layer\":{},",
            "\"embedding\":{},\"attention_norm\":{},",
            "\"query\":{},\"key\":{},\"value\":{},",
            "\"attention_output\":{},\"ffn_input\":{},\"ffn_norm\":{},",
            "\"router_logits\":{},\"selected\":[{}],",
            "\"moe_output\":{},\"layer_output\":{},",
            "\"final_hidden\":{},\"final_norm\":{}}}"
        ),
        probe.layer,
        format_fingerprint(&probe.embedding),
        format_fingerprint(&probe.attention_norm),
        format_fingerprint(&probe.query),
        format_fingerprint(&probe.key),
        format_fingerprint(&probe.value),
        format_fingerprint(&probe.attention_output),
        format_fingerprint(&probe.ffn_input),
        format_fingerprint(&probe.ffn_norm),
        format_fingerprint(&probe.router_logits),
        selected,
        format_fingerprint(&probe.moe_output),
        format_fingerprint(&probe.layer_output),
        format_optional_fingerprint(probe.final_hidden.as_ref()),
        format_optional_fingerprint(probe.final_norm.as_ref()),
    )
}

fn argmax(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .expect("model logits are non-empty")
}

/// Temperature + top-k + top-p (nucleus) sampling. `temperature <= 0` is
/// greedy. Candidates are truncated to top-k before the softmax, then to the
/// smallest set whose cumulative probability reaches top-p.
fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Rng,
) -> usize {
    if temperature <= 0.0 {
        return argmax(logits);
    }
    let mut candidates: Vec<(usize, f32)> = if top_k > 0 && top_k < logits.len() {
        let mut indexes: Vec<usize> = (0..logits.len()).collect();
        indexes.select_nth_unstable_by(top_k - 1, |&left, &right| {
            logits[right].total_cmp(&logits[left])
        });
        indexes[..top_k]
            .iter()
            .map(|&index| (index, logits[index]))
            .collect()
    } else {
        logits.iter().copied().enumerate().collect()
    };
    candidates.sort_by(|left, right| right.1.total_cmp(&left.1));
    let reference = candidates[0].1;
    let mut weights: Vec<f64> = candidates
        .iter()
        .map(|(_, logit)| (f64::from((logit - reference) / temperature)).exp())
        .collect();
    if top_p > 0.0 && top_p < 1.0 {
        let total: f64 = weights.iter().sum();
        let mut cumulative = 0.0;
        let mut keep = weights.len();
        for (index, weight) in weights.iter().enumerate() {
            cumulative += weight / total;
            if cumulative >= f64::from(top_p) {
                keep = index + 1;
                break;
            }
        }
        weights.truncate(keep);
        candidates.truncate(keep);
    }
    let total: f64 = weights.iter().sum();
    let mut draw = rng.next_f64() * total;
    for (weight, candidate) in weights.iter().zip(&candidates) {
        draw -= weight;
        if draw <= 0.0 {
            return candidate.0;
        }
    }
    candidates
        .last()
        .expect("sampling candidates are non-empty")
        .0
}

/// Interactive serving loop: keeps the decoder (KV + expert cache) warm
/// across turns and streams sampled tokens as JSON lines on stdout.
///
/// Line protocol on stdin (fields are space-separated):
///   GEN <n_predict> <temperature> <top_p> <top_k> <seed> <eos> <id,id,...>
///   RESET
///   QUIT
///
/// Responses: {"ready":...} once, then per GEN a stream of {"t":ID} lines,
/// optionally {"eos":true}, and a final {"done":true,...} stats line.
/// Recoverable errors emit {"error":"..."} and the loop keeps serving.
fn cmd_chat(path: &Path, args: &[String]) -> io::Result<()> {
    use std::io::{BufRead, Write};

    let workers: usize = parse_arg(args, "--workers", 8)?;
    let ctx: usize = parse_arg(args, "--ctx", 4096)?;
    let budget_gb: f64 = parse_arg(args, "--budget-gb", 15.0)?;
    let overhead_gb: f64 = parse_arg(args, "--overhead-gb", 1.5)?;

    let catalog = read_catalog(path)?;
    let config = catalog.qwen3_moe_config()?;
    if ctx == 0 || ctx as u64 > u64::from(config.context_length) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "--ctx must be within the model context (1..={})",
                config.context_length
            ),
        ));
    }
    // KV is f32 keys+values per layer per kv-head; the decoder enforces this
    // budget, so --ctx works by guaranteeing enough overhead for it.
    let kv_per_token = u64::from(config.layers)
        * u64::from(config.kv_heads)
        * u64::from(config.key_length)
        * 2
        * std::mem::size_of::<f32>() as u64;
    let ctx_overhead = kv_per_token * ctx as u64 + 160_000_000;
    let overhead_bytes = bytes_from_gb(overhead_gb, "--overhead-gb")?.max(ctx_overhead);

    let map = catalog.expert_map();
    let pool = IoPool::open(path, workers, !has_flag(args, "--cached"))?;
    let mut decoder = Qwen3MoeDecoder::load(
        &catalog,
        &map,
        &pool,
        DecoderOptions {
            total_budget_bytes: bytes_from_gb(budget_gb, "--budget-gb")?,
            overhead_bytes,
            pinned_fraction: parse_arg(args, "--pinned-frac", 0.75)?,
            rerank_every: parse_arg(args, "--rerank-every", 64)?,
            pin_warmup_tokens: parse_arg(args, "--pin-warmup", 64)?,
            overlap_demand_io: !has_flag(args, "--no-overlap-demand"),
            prefetch_pinned: has_flag(args, "--prefetch"),
            staged_experts: false,
            dag_experts: true,
            probe_layer: None,
        },
    )?;

    let stdout = io::stdout();
    let mut out = stdout.lock();
    writeln!(
        out,
        "{{\"ready\":true,\"ctx\":{ctx},\"overhead_gb\":{:.3},\"expert_cache_gb\":{:.3}}}",
        overhead_bytes as f64 / 1e9,
        (bytes_from_gb(budget_gb, "--budget-gb")? - map.dense_bytes - overhead_bytes) as f64 / 1e9,
    )?;
    out.flush()?;

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "QUIT" {
            break;
        }
        if line == "RESET" {
            decoder.clear();
            writeln!(out, "{{\"done\":true,\"reset\":true,\"position\":0}}")?;
            out.flush()?;
            continue;
        }
        let Some(request) = line.strip_prefix("GEN ") else {
            writeln!(out, "{{\"error\":\"unknown command\"}}")?;
            out.flush()?;
            continue;
        };
        let fields: Vec<&str> = request.split_whitespace().collect();
        if fields.len() != 7 {
            writeln!(
                out,
                "{{\"error\":\"GEN needs n_predict temperature top_p top_k seed eos ids\"}}"
            )?;
            out.flush()?;
            continue;
        }
        let parse_error =
            |name: &str| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid GEN {name}"));
        let n_predict: usize = fields[0].parse().map_err(|_| parse_error("n_predict"))?;
        let temperature: f32 = fields[1].parse().map_err(|_| parse_error("temperature"))?;
        let top_p: f32 = fields[2].parse().map_err(|_| parse_error("top_p"))?;
        let top_k: usize = fields[3].parse().map_err(|_| parse_error("top_k"))?;
        let seed: u64 = fields[4].parse().map_err(|_| parse_error("seed"))?;
        let eos: i64 = fields[5].parse().map_err(|_| parse_error("eos"))?;
        let prompt = match parse_tokens(fields[6]) {
            Ok(prompt) if !prompt.is_empty() => prompt,
            _ => {
                writeln!(out, "{{\"error\":\"empty or invalid prompt ids\"}}")?;
                out.flush()?;
                continue;
            }
        };
        if decoder.position() + prompt.len() + 1 > ctx {
            writeln!(
                out,
                "{{\"error\":\"context window exhausted\",\"position\":{},\"ctx\":{ctx}}}",
                decoder.position()
            )?;
            out.flush()?;
            continue;
        }

        let mut rng = Rng::new(seed);
        let mut failed = false;
        let mut last_logits: Option<Vec<f32>> = None;
        for (index, token) in prompt.iter().copied().enumerate() {
            match decoder.decode_token(token, index + 1 == prompt.len()) {
                Ok(output) => last_logits = output.logits,
                Err(error) => {
                    writeln!(out, "{{\"error\":{:?}}}", error.to_string())?;
                    out.flush()?;
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            continue;
        }
        let mut logits = last_logits.expect("prompt tail requested logits");
        let started = Instant::now();
        let mut generated = 0usize;
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut saw_eos = false;
        while generated < n_predict && decoder.position() < ctx {
            let next = sample_logits(&logits, temperature, top_k, top_p, &mut rng);
            if eos >= 0 && next as i64 == eos {
                saw_eos = true;
                break;
            }
            writeln!(out, "{{\"t\":{next}}}")?;
            out.flush()?;
            match decoder.decode_token(next as u32, true) {
                Ok(output) => {
                    generated += 1;
                    hits += output.cache_hits;
                    misses += output.cache_misses;
                    logits = output.logits.expect("generation requests logits");
                }
                Err(error) => {
                    writeln!(out, "{{\"error\":{:?}}}", error.to_string())?;
                    out.flush()?;
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            continue;
        }
        let seconds = started.elapsed().as_secs_f64();
        writeln!(
            out,
            "{{\"done\":true,\"eos\":{saw_eos},\"generated\":{generated},\"seconds\":{seconds:.3},\"tokens_per_second\":{:.3},\"hit_rate\":{:.5},\"position\":{},\"peak_rss_gb\":{:.3}}}",
            generated as f64 / seconds.max(1e-9),
            hits as f64 / (hits + misses).max(1) as f64,
            decoder.position(),
            peak_rss_gb(),
        )?;
        out.flush()?;
    }
    Ok(())
}

fn format_token_ids(values: &[u32]) -> String {
    let body = values
        .iter()
        .map(u32::to_string)
        .collect::<Vec<_>>()
        .join(",");
    format!("[{body}]")
}

fn add_timings(total: &mut TokenTimings, value: &TokenTimings) {
    total.attention_compute += value.attention_compute;
    total.expert_io_submit += value.expert_io_submit;
    total.expert_io_wall += value.expert_io_wall;
    total.expert_stage += value.expert_stage;
    total.prefetch_submit += value.prefetch_submit;
    total.prefetch_wait += value.prefetch_wait;
    total.logits_compute += value.logits_compute;
}

fn duration_ms_per_token(duration: std::time::Duration, tokens: usize) -> f64 {
    duration.as_secs_f64() * 1e3 / tokens.max(1) as f64
}

fn logsumexp(logits: &[f32]) -> f64 {
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    f64::from(maximum)
        + logits
            .iter()
            .map(|value| f64::from(*value - maximum).exp())
            .sum::<f64>()
            .ln()
}
