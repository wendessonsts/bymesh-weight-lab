#!/usr/bin/env python3
"""Interactive chat over bymesh-moe-runtime (lossless Q6, hard RAM budget).

The Rust process (`moe-bench chat`) stays alive between turns: the KV cache
and the expert cache stay warm, so the second answer already runs at steady
speed. Tokens are streamed one by one.

Usage:
  python3 chat.py                          # interactive REPL
  python3 chat.py "a single question"      # single-shot mode
  python3 chat.py --temperature 0.7 --top-p 0.8 --top-k 20 --ctx 8192
  python3 chat.py --think                  # keep the <think> reasoning block

REPL commands: /reset (new conversation), /stats (toggle telemetry), /exit.
Requires llama-tokenize (brew install llama.cpp) and a built moe-bench.
Point --gguf (or the BYMESH_GGUF env var) at a Qwen3-MoE Q6_K file.
"""

from __future__ import annotations

import argparse
import codecs
import json
import os
import random
import struct
import subprocess
import sys
from pathlib import Path

DEFAULT_GGUF = os.environ.get("BYMESH_GGUF", "")
MOE_BENCH = Path(__file__).resolve().parent / "target/release/moe-bench"
VOCAB_CACHE = Path(__file__).resolve().parent / ".vocab_cache.json"


# ---------------------------------------------------------------- tokenizer

def read_gguf_tokenizer(path: Path) -> dict:
    """Vocab and special ids straight from the GGUF metadata (locally cached)."""
    if VOCAB_CACHE.exists():
        cached = json.loads(VOCAB_CACHE.read_text())
        if cached.get("source") == str(path):
            return cached

    def u32(f):
        return struct.unpack("<I", f.read(4))[0]

    def u64(f):
        return struct.unpack("<Q", f.read(8))[0]

    def string(f):
        return f.read(u64(f)).decode("utf-8", errors="replace")

    scalar = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_value(f, vtype):
        if vtype in scalar:
            raw = f.read(scalar[vtype])
            if vtype == 4:
                return struct.unpack("<I", raw)[0]
            if vtype == 7:
                return raw[0] != 0
            return None
        if vtype == 8:
            return string(f)
        if vtype == 9:
            item = u32(f)
            return [read_value(f, item) for _ in range(u64(f))]
        raise ValueError(f"unknown metadata type: {vtype}")

    wanted = {"tokenizer.ggml.tokens", "tokenizer.ggml.eos_token_id"}
    result: dict = {"source": str(path)}
    with path.open("rb") as f:
        assert f.read(4) == b"GGUF"
        u32(f)
        u64(f)
        for _ in range(u64(f)):
            key = string(f)
            vtype = u32(f)
            value = read_value(f, vtype)
            if key in wanted:
                result[key] = value
    VOCAB_CACHE.write_text(json.dumps(result))
    return result


def byte_decoder() -> dict[str, int]:
    printable = (list(range(ord("!"), ord("~") + 1))
                 + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100)))
    mapping = {}
    extra = 0
    for byte in range(256):
        if byte in printable:
            mapping[chr(byte)] = byte
        else:
            mapping[chr(0x100 + extra)] = byte
            extra += 1
    return mapping


BYTE_DECODER = byte_decoder()


def token_bytes(piece: str) -> bytes:
    data = bytearray()
    for ch in piece:
        byte = BYTE_DECODER.get(ch)
        if byte is None:
            data.extend(ch.encode("utf-8"))
        else:
            data.append(byte)
    return bytes(data)


def tokenize(gguf: str, text: str) -> list[int]:
    out = subprocess.run(
        ["llama-tokenize", "-m", gguf, "-p", text, "--ids", "--no-bos"],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip())


# ---------------------------------------------------------------- runtime

class Runtime:
    """Client for the persistent `moe-bench chat` process."""

    def __init__(self, args):
        command = [str(MOE_BENCH), "chat", args.gguf,
                   "--budget-gb", str(args.budget_gb),
                   "--threads", str(args.threads),
                   "--workers", str(args.workers),
                   "--ctx", str(args.ctx)]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        ready = json.loads(self.process.stdout.readline())
        if not ready.get("ready"):
            raise RuntimeError(f"runtime did not start: {ready}")
        self.info = ready

    def generate(self, ids, n_predict, temperature, top_p, top_k, seed, eos):
        request = (f"GEN {n_predict} {temperature} {top_p} {top_k} {seed} {eos} "
                   + ",".join(map(str, ids)))
        self.process.stdin.write(request + "\n")
        self.process.stdin.flush()
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("runtime exited unexpectedly")
            event = json.loads(line)
            yield event
            if "done" in event or "error" in event:
                return

    def reset(self):
        self.process.stdin.write("RESET\n")
        self.process.stdin.flush()
        json.loads(self.process.stdout.readline())

    def close(self):
        try:
            self.process.stdin.write("QUIT\n")
            self.process.stdin.flush()
        except (BrokenPipeError, ValueError):
            pass
        self.process.wait(timeout=10)


# ---------------------------------------------------------------- chat loop

def turn_text(question: str, first: bool, think: bool) -> str:
    prefix = "" if first else "<|im_end|>\n"
    text = f"{prefix}<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    if not think:
        text += "<think>\n\n</think>\n\n"
    return text


def run_turn(runtime, tokens, args, ids, seed, show_stats):
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    stats = None
    for event in runtime.generate(ids, args.n_predict, args.temperature,
                                  args.top_p, args.top_k, seed, args.eos):
        if "t" in event:
            sys.stdout.write(decoder.decode(token_bytes(tokens[event["t"]])))
            sys.stdout.flush()
        elif "error" in event:
            print(f"\n[runtime error: {event['error']}]", file=sys.stderr)
            return event
        elif "done" in event:
            stats = event
    tail = decoder.decode(b"", True)
    if tail:
        sys.stdout.write(tail)
    print()
    if show_stats and stats:
        print(f"[{stats['generated']} tokens | {stats['tokens_per_second']:.1f} tok/s | "
              f"hit {stats['hit_rate']*100:.1f}% | context {stats['position']}/"
              f"{runtime.info['ctx']} | peak RSS {stats['peak_rss_gb']:.1f} GB]",
              file=sys.stderr)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="*", help="single question (skip the REPL)")
    parser.add_argument("--gguf", default=DEFAULT_GGUF,
                        help="path to the Q6_K GGUF (or set BYMESH_GGUF)")
    parser.add_argument("--n-predict", type=int, default=512,
                        help="max tokens per reply")
    parser.add_argument("--ctx", type=int, default=4096,
                        help="context window in tokens (KV reserved in the budget)")
    parser.add_argument("--temperature", type=float, default=None,
                        help="0 = greedy (default: 0.7; with --think: 0.6)")
    parser.add_argument("--top-p", type=float, default=None,
                        help="nucleus sampling (default: 0.8; with --think: 0.95)")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=None,
                        help="sampler seed (default: random per turn)")
    parser.add_argument("--budget-gb", type=float, default=15.0)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--think", action="store_true",
                        help="keep Qwen3's <think> reasoning block")
    parser.add_argument("--stats", action="store_true",
                        help="per-reply telemetry")
    args = parser.parse_args()
    if not args.gguf:
        parser.error("--gguf is required (or set the BYMESH_GGUF env var)")

    # Qwen3 recommended sampling defaults.
    if args.temperature is None:
        args.temperature = 0.6 if args.think else 0.7
    if args.top_p is None:
        args.top_p = 0.95 if args.think else 0.8

    meta = read_gguf_tokenizer(Path(args.gguf))
    tokens = meta["tokenizer.ggml.tokens"]
    args.eos = meta.get("tokenizer.ggml.eos_token_id", 151645)

    print("[loading model… the first reply warms the expert cache]",
          file=sys.stderr)
    runtime = Runtime(args)
    print(f"[ready | ctx {runtime.info['ctx']} tokens | expert cache "
          f"{runtime.info['expert_cache_gb']:.1f} GB | temperature {args.temperature} | "
          f"top-p {args.top_p} | top-k {args.top_k}]", file=sys.stderr)

    single_shot = " ".join(args.prompt) if args.prompt else None
    show_stats = args.stats
    first = True
    try:
        while True:
            if single_shot:
                question = single_shot
            else:
                try:
                    question = input("\nyou> " if not first else "you> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not question:
                    continue
                if question in ("/exit", "/quit"):
                    break
                if question == "/stats":
                    show_stats = not show_stats
                    print(f"[stats {'on' if show_stats else 'off'}]", file=sys.stderr)
                    continue
                if question == "/reset":
                    runtime.reset()
                    first = True
                    print("[conversation reset]", file=sys.stderr)
                    continue

            ids = tokenize(args.gguf, turn_text(question, first, args.think))
            seed = args.seed if args.seed is not None else random.getrandbits(32)
            result = run_turn(runtime, tokens, args, ids, seed, show_stats)
            first = False
            if result and result.get("error") == "context window exhausted":
                print("[context window full: use /reset to start a new conversation]",
                      file=sys.stderr)
            if single_shot:
                break
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
