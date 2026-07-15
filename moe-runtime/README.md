# bymesh-moe-runtime

A lossless Qwen3-MoE Q6_K runtime with **expert-granular memory residency**:
it serves a 25 GB model under a hard RAM budget (default 15 GB) by keeping the
dense weights resident and caching expert slices — the bytes consumed by the
kernels are exactly the bytes stored in the GGUF, never requantized or
rewritten.

Built in Rust, no ML framework dependencies. CPU (NEON) kernels, parallel
positional I/O, pinned+LRU expert cache with hard byte accounting, token
streaming, temperature/top-k/top-p sampling, and an interactive chat client.

## Interactive chat

```bash
brew install llama.cpp        # used only for its tokenizer CLI
cargo build --release
export BYMESH_GGUF=/path/to/qwen3-30b-a3b-q6.gguf   # or pass --gguf

python3 chat.py                          # multi-turn REPL
python3 chat.py "a single question"
python3 chat.py --stats --ctx 8192 --temperature 0.7 --top-p 0.8 --top-k 20
python3 chat.py --temperature 0          # deterministic greedy
python3 chat.py --think                  # keep Qwen3's <think> reasoning block
```

REPL commands: `/reset` (new conversation), `/stats` (toggle telemetry),
`/exit`. The Rust process persists across turns, so the KV cache and the
expert cache stay warm — a measured session went 15.4 tok/s on the cold first
turn to 20.3 tok/s on the second, with correct cross-turn coreference
(the KV cache carries the conversation; only new tokens are processed).

| Flag | Default | Meaning |
|---|---|---|
| `--n-predict` | 512 | max tokens per reply |
| `--ctx` | 4096 | context window; KV is reserved inside the budget, so a larger context means a smaller expert cache |
| `--temperature` | 0.7 (0.6 with `--think`) | 0 = greedy |
| `--top-p` / `--top-k` | 0.8 / 20 (0.95/20 with `--think`) | nucleus / top-k sampling |
| `--seed` | random per turn | reproducible sampling |
| `--budget-gb` | 15 | hard total memory budget |
| `--threads` / `--workers` | 6 / 8 | compute threads / I/O workers |

### Serving protocol

`moe-bench chat` is a line-protocol server, easy to wrap with any UI:

```
stdin:   GEN <n_predict> <temperature> <top_p> <top_k> <seed> <eos_id> <id,id,...>
         RESET
         QUIT
stdout:  {"ready":true,"ctx":...,"expert_cache_gb":...}     (once, at start)
         {"t":TOKEN_ID}                                     (streamed per token)
         {"done":true,"generated":N,"tokens_per_second":...,"hit_rate":...,
          "position":...,"peak_rss_gb":...}                 (per request)
         {"error":"..."}                                    (recoverable; keeps serving)
```

`chat.py` is the reference client: it applies the Qwen chat template,
tokenizes with `llama-tokenize` (the exact tokenizer stored in the GGUF),
streams the reply with an incremental UTF-8 decoder, and reads the vocabulary
for detokenization directly from the GGUF metadata.

## Measured results (Apple M4 Pro, 24 GB, 15 GB budget)

| Workload | Speed | Hit rate | Peak RSS |
|---|---:|---:|---:|
| Real chat, warm cache | **20–23 tok/s** | 96–98% | ≤ 13.8 GB |
| 513-token acceptance fixture (adversarially diverse) | 17.5–18.5 tok/s | 95.2% | ≤ 14.5 GB |
| Worst case (uniform random routing, synthetic) | ~4.7 tok/s I/O-bound | 44% | ≤ 12.4 GB |

Quality gate: perplexity on 513 fixed token IDs with all 512 logits computed,
compared against llama.cpp on identical IDs — **+0.32%** PPL difference
(≤0.5% gate), and the runtime reproduces its own NLL exactly
(1392.507918995) across schedule changes. See [BENCHMARKS.md](../BENCHMARKS.md)
for the same-prompt head-to-head against llama.cpp on this machine.

## How it works

```
GGUF (25 GB, untouched on disk)
 ├── dense weights (1.3 GB)  → loaded once, always resident
 └── 6,144 expert slices (3.87 MB each, 23.8 GB)
      └── ExpertCache (hard byte budget, e.g. 12.2 GB)
           ├── pinned zone: most-used experts per popularity, re-ranked online
           ├── LRU zone: everything else, evicted by recency
           └── misses: parallel pread, one ReadBatch per expert —
               each miss becomes computable the moment its own spans land
Decode pipeline (per layer): attention → router → async demand fetch
 → DAG expert schedule (up/gate jobs released per expert, down released
   as soon as its pair completes) overlapped with the in-flight reads
```

Design rules, each anchored to a measurement (see the lab's study docs):

- **`pread` into owned buffers, never mmap** for experts: page faults are
  serial (~3.2 GB/s on the reference SSD) while parallel positional reads
  reach the disk's real cold bandwidth; and dropping a `Vec` is the only hard
  RSS release on macOS — `madvise(MADV_DONTNEED)` on file-backed pages is
  advisory and was measured being ignored.
- **Hard budget accounting includes in-flight bytes**: a fetch reserves its
  bytes before the reads are submitted, so the cache can never overshoot the
  ceiling, even transiently.
- **Popularity pinning beats plain LRU** under the measured routing skew
  (Zipf s≈1.38 on the real trace; static top-m hit 95.1% vs Che-LRU 91.6%).
- **Per-expert incremental installs**: a fast miss is never held hostage by
  the layer's slowest miss (NLL-neutral, verified).

## moe-bench commands

```bash
GGUF=/path/to/qwen3-30b-a3b-q6.gguf

# phase gates
./target/release/moe-bench expert-map "$GGUF"        # inventory (must match the lab)
./target/release/moe-bench verify "$GGUF" --samples 128   # bit-exact expert reads
./target/release/moe-bench iostress "$GGUF" --depth 8     # cold parallel-read GB/s

# acceptance: perplexity + throughput under budget (513-token fixture)
./target/release/moe-bench perplexity "$GGUF" \
  --tokens-file fixtures/study_tokens_513.txt \
  --budget-gb 15 --overhead-gb 1.5 --pin-warmup 64 --threads 6 --workers 8

# raw generation (token IDs in/out, greedy, optional --eos-id)
./target/release/moe-bench generate "$GGUF" --token-ids 151644,872,… \
  --n-predict 100 --eos-id 151645

# interactive server (what chat.py drives)
./target/release/moe-bench chat "$GGUF" --budget-gb 15 --ctx 4096

# A/B switches for the scheduler experiments
#   --no-overlap-demand --no-dag-expert-schedule --staged-expert-schedule --prefetch
```

The acceptance fixture has SHA-256
`69634ebe2ee0d2221e4c7f82fe9ce412c6a652b91c484d65ac60c1162acff009`; the exact
token-ID comparator for llama.cpp lives in `tools/llama_token_ppl.cpp`.

## Development

```bash
cargo fmt --all -- --check
cargo test --release          # 71 tests: tiling, bit-exactness, budgets, kernels, ops
cargo clippy --all-targets --all-features -- -D warnings
```

| Module | Role |
|---|---|
| `gguf` | GGUF catalog/config parser and the 6,144-expert map |
| `io` | persistent pread pool, one fd per worker, async batch submission |
| `cache` | hard-budget expert cache: pinning, LRU, in-flight reservations, per-expert installs |
| `q6` | Q6_K decode, Q8_K activation quantization, NEON kernels + scalar references |
| `tensor`, `ops`, `decoder` | dense store, attention/RoPE/RMS ops, the Qwen3-MoE decoder |
| `trace` | routing-trace JSONL, replay, Zipf models, hit-rate estimators |
| `scheduler` | union-law micro-batch planner (multi-stream serving groundwork) |

## Known limits and next steps

Single-stream only today; the measured kernel ceiling on the reference
machine is ~29 tok/s (attention ~14.5 ms + MoE compute ~14.8 ms + logits
~1.4 ms), so the next large gains are fused/Metal kernels, then the
multi-stream batch scheduler for aggregate throughput. A 40 tok/s single
stream on this machine would need those kernel-level wins; the memory-residency
side is no longer the bottleneck.
