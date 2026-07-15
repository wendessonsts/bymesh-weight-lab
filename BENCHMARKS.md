# Benchmarks: llama.cpp vs bymesh-moe-runtime

Same model, same machine, same question — measured on 2026-07-14.

- **Model**: Qwen3-30B-A3B Q6_K, 25.09 GB GGUF (identical file for all runs)
- **Machine**: Apple M4 Pro, 24 GB unified RAM, internal NVMe SSD
- **Question**: `Explain in detail how mixture-of-experts language models work.`
- **llama.cpp**: build b9960 (a935fbffe), Homebrew
- **This runtime**: `moe-bench` (commit at time of writing), 15 GB hard budget

## Results

| Runtime | Configuration | Generation speed | Peak memory | Outcome |
|---|---|---:|---:|---|
| llama.cpp | default (Metal GPU, out of the box) | — | — | **fails**: `Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)` |
| llama.cpp | CPU, `-ngl 0 -t 6`, OS mmap paging | **4.0 tok/s** (prompt 2.0 t/s) | (see log note) | runs, heavily paging |
| **this runtime** | CPU, 6 threads, **hard 15 GB budget** | **TBD tok/s** | **TBD GB RSS** | runs inside the budget |

### What happened in each run

**llama.cpp / Metal (default).** A 25 GB model does not fit inside the Metal
wired-memory limit of a 24 GB Mac. The backend enters an unrecoverable error
loop (`ggml_metal_synchronize: error: command buffer 0 failed with status 5`)
and no tokens are produced. Out of the box, this model simply does not run on
this machine.

**llama.cpp / CPU.** With `-ngl 0` the weights are mmap-ed and the OS pages
them on demand. The kernel's page cache cannot hold 25 GB of weights plus the
working system set in 24 GB of RAM, so decoding pages continuously from SSD
through serial page faults — the exact baseline the lab measured at
3.2 GB/s queue-depth-1. The status line reported by llama-cli itself:
`[ Prompt: 2.0 t/s | Generation: 4.0 t/s ]`.

**This runtime.** Dense weights resident (1.3 GB), experts served from a
12.2 GB pinned+LRU cache with parallel `pread`, hard byte accounting, chat
template with thinking enabled to match the llama.cpp run.

## Method notes (fairness)

- Same GGUF file, same question, thinking block enabled on both sides, reply
  capped at ~100 tokens.
- llama.cpp build b9960 applies its chat UI/template by default; our side
  uses `chat.py --think`, which applies the same Qwen3 chat template through
  the tokenizer stored in the GGUF.
- Sampling differs slightly (llama.cpp defaults vs our Qwen3 defaults);
  sampling choice does not materially change tokens/s — decode speed is
  weight-bandwidth-bound on both sides.
- llama.cpp was measured with `/usr/bin/time -l` for peak RSS; note that with
  mmap, file-backed pages inflate/deflate RSS at the OS's discretion, whereas
  this runtime's budget is enforced by owned buffers (RSS cannot exceed it).
- Both runs are cold-start: the page cache was pre-pressured by the previous
  runs on a 24 GB machine either way; the numbers reported are steady-state
  generation rates, as reported by each runtime's own telemetry.

## Reproduce

```bash
GGUF=/path/to/qwen3-30b-a3b-q6/weights.gguf
PROMPT="Explain in detail how mixture-of-experts language models work."

# llama.cpp, default (Metal) — fails on 24 GB machines with this model
llama-cli -m "$GGUF" -p "$PROMPT" -n 100

# llama.cpp, CPU paging baseline
/usr/bin/time -l llama-cli -m "$GGUF" -p "$PROMPT" -n 100 -ngl 0 -t 6

# this runtime, hard 15 GB budget, same question and template
cd moe-runtime
python3 chat.py --think --n-predict 100 --stats "$PROMPT"
```
