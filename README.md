# bymesh-weight-lab

**Run a 25 GB Q6 Mixture-of-Experts LLM in 15 GB of RAM — bit-exact, no quality
loss — at interactive speed.**

This repository contains two things:

1. **A research lab** (Python) that answers, with measurements instead of
   guesses, the question *"can a 25 GB Q6_K GGUF be served in 15 GB of RAM
   without losing a single bit?"* — including the proof that lossless
   *compression* cannot do it (3.2% ceiling, measured) and that managed
   *residency* can.
2. **A runtime prototype** (Rust, [`moe-runtime/`](moe-runtime/)) that puts the
   answer into practice: a lossless Qwen3-30B-A3B Q6_K decoder with a
   hard memory budget, expert-granular caching, parallel positional I/O,
   token streaming, sampling, and an interactive chat client.

Reference model: **Qwen3-30B-A3B, Q6_K** (25.09 GB on disk, 30.5 B parameters,
48 layers × 128 experts, 8 active per token). Reference machine: Apple M4 Pro,
24 GB unified RAM.

## Headline results

| Scenario (same model, same machine) | Speed | Peak RSS |
|---|---:|---:|
| llama.cpp, default settings (Metal GPU) | **fails to run** — `Insufficient Memory` | — |
| llama.cpp, CPU (`-ngl 0`), OS-managed mmap paging | see [BENCHMARKS.md](BENCHMARKS.md) | ~full RAM |
| **this runtime, hard 15 GB budget** | **17–22 tok/s** sustained chat | **≤ 14 GB** |

Quality is not merely "close": the weight bytes fed to the kernels are the
same bytes stored in the GGUF, and the decoder's perplexity gate against
llama.cpp on identical token IDs passes at **+0.32%** (both runtimes compute
the same lossless math in different execution orders; the runtime's own NLL is
reproduced exactly, run after run).

## Quick start (chat)

```bash
# prerequisites: Rust toolchain, and llama.cpp for its tokenizer CLI
brew install llama.cpp

cd moe-runtime
cargo build --release
export BYMESH_GGUF=/path/to/qwen3-30b-a3b-q6.gguf

# interactive multi-turn chat under a hard 15 GB budget
python3 chat.py
# single question
python3 chat.py "Explain what a mixture-of-experts model is."
# sampling and context controls
python3 chat.py --stats --temperature 0.7 --top-p 0.8 --top-k 20 --ctx 8192
```

The Rust process stays alive between turns: the KV cache and the expert cache
stay warm, so the second answer is faster than the first. See
[`moe-runtime/README.md`](moe-runtime/README.md) for the full CLI, the serving
protocol, benchmarks and acceptance gates.

## Why this works: residency, not compression

The lab measured (stage 2, `predictors.py`) that Q6_K weights are effectively
incompressible: across 2.5 M super-blocks of the real model, a per-block
competition of exact invertible predictors + Rice/rANS coding can save at most
**3.2%**. Quantization already removed the redundancy. So the 40% reduction
needed for a 15 GB footprint cannot come from encoding.

It comes from the MoE anatomy instead (stage 3, `residency.py`):

- 94.8% of the file (23.78 GB) is expert weights — 6,144 slices of 3.87 MB;
- each decoded token touches only 8 of 128 experts per layer (~1.49 GB);
- so the runtime keeps the dense 1.3 GB resident, gives experts a
  byte-budgeted cache (pinned-by-popularity + LRU), reads misses with
  parallel `pread` at expert granularity, and overlaps that I/O with compute.

Routing locality makes the cache effective: measured hit rates are ~95% on a
hard 513-token fixture and 96–98% in real chat, which is why the throughput
lands near the machine's compute ceiling instead of collapsing into paging.

Every design rule in the runtime is anchored to a measurement made here —
including the negative results (macOS ignores `madvise(MADV_DONTNEED)` on
file-backed pages, so hard RSS guarantees require owned buffers; speculative
prefetch of recently-used experts is useless because LRU already holds them;
in MoE, speculative decoding loses to plain batching because verification
activates the *union* of experts).

## Repository layout

```
bymesh-weight-lab/
├── README.md              ← you are here
├── BENCHMARKS.md          ← head-to-head vs llama.cpp, same prompt/params
├── docs/
│   ├── research-notes.pt.md   ← full study log (Portuguese, historical)
│   └── validation.pt.md       ← stage-2 validation notes (Portuguese)
├── analyze.py             ← GGUF walker, Q6_K structure, entropy budgets
├── predictors.py          ← stage 2: per-block predictor competition (the 3.2% proof)
├── residency.py           ← stage 3: expert map + cache-hit / throughput math
├── interceptor.py         ← mmap/pread RAM-budget proof-of-concept on the real file
├── iostress.py            ← cold random-read bandwidth at expert granularity
├── simulate.py, plan40.py ← hardware planners (batch law, speculation, 40 tok/s targets)
├── test_*.py              ← 24 lab tests (bit-exactness, budgets, math)
└── moe-runtime/           ← the Rust runtime + interactive chat (see its README)
```

## Reproducing the study

```bash
# 1. compression ceiling on your own GGUF (the "3.2%" experiment)
python3 predictors.py /path/to/model.gguf --max-bands 16

# 2. residency math for a RAM budget
python3 residency.py /path/to/model.gguf --budget-gb 15

# 3. your machine's cold random-read bandwidth at expert granularity
python3 iostress.py /path/to/model.gguf --depths 1,2,4,8

# 4. RAM-interceptor proof on the real file (no model math, pure memory behavior)
python3 interceptor.py /path/to/model.gguf --budget-gb 15 --loader pread --workers 8 --nocache

# 5. hardware planner: what does 40 tok/s require on a given machine?
python3 plan40.py --zipf 1.0

# lab tests
python3 -m unittest discover -s . -p 'test_*.py'
```

The Portuguese research notes in [`docs/`](docs/) preserve the full
measurement log and the honest dead ends; the English summaries above and the
runtime README carry everything needed to use or extend the code.

## Status and roadmap

Working today: lossless single-stream decode under a hard budget, interactive
chat with sampling, per-expert incremental demand I/O, popularity pinning,
routing-trace telemetry. Measured next steps, in order of expected gain:
fused/Metal kernels for attention and the Q6 matvec (the current kernel
ceiling is ~29 tok/s on the reference machine), deeper cross-layer I/O
overlap, and a multi-stream batch scheduler (union-law planner already in
`scheduler.rs`) for aggregate-throughput serving.
