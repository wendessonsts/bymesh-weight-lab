#!/usr/bin/env python3
"""RAM interceptor proof-of-concept: run a 25 GB MoE GGUF under a fixed
RAM budget by managing expert residency over mmap, with zero quality loss.

The file is mapped read-only; expert slices are faulted in on demand and
evicted with madvise(MADV_DONTNEED) when an explicit LRU cache exceeds the
byte budget. The kernel is the interceptor: evicted pages cost nothing to
drop (they are clean, file-backed) and cost one SSD read to bring back.

This measures, on the real file and the real disk:
  * enforced RSS versus the requested budget;
  * LRU hit rate for a chosen routing skew (or a recorded trace);
  * bytes faulted per token and the resulting tokens/s ceiling.

It does not run the transformer math; it reproduces its exact memory
access pattern (top-k experts per layer per token), which is the quantity
that decides whether a 16 GB machine can serve the model.

Usage:
  python3 interceptor.py weights.gguf --budget-gb 15 --tokens 32 --zipf 1.0
  python3 interceptor.py weights.gguf --trace-in routing.jsonl
Trace format: one JSON array per token: [[layer, expert], ...].
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import resource
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import residency  # noqa: E402

PAGE = mmap.PAGESIZE


def rss_bytes() -> int:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])
    return int(out) * 1024


def fault_pages(view: memoryview, offset: int, size: int) -> int:
    """Touch one byte per page so the kernel faults the span in."""
    return sum(view[offset:offset + size:PAGE])


class ExpertCache:
    """Byte-budgeted LRU over (layer, expert) slices of a GGUF file.

    Each expert is mapped with its own mmap and released with munmap on
    eviction. munmap is the only portable hard guarantee that RSS drops:
    on macOS, madvise(MADV_DONTNEED) on clean file-backed pages is advisory
    and the kernel keeps them resident until memory pressure (measured here
    before switching designs).
    """

    def __init__(self, fd: int, slices: dict, budget_bytes: int):
        self.fd = fd
        self.slices = slices
        self.budget = budget_bytes
        self.resident: OrderedDict[tuple[int, int],
                                   tuple[list[mmap.mmap], int]] = OrderedDict()
        self.resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.faulted_bytes = 0

    def access(self, key: tuple[int, int]) -> None:
        if key in self.resident:
            self.resident.move_to_end(key)
            self.hits += 1
            return
        self.misses += 1
        maps: list[mmap.mmap] = []
        size = 0
        for span_offset, span_size in self.slices[key]:
            aligned = span_offset - (span_offset % PAGE)
            length = span_size + (span_offset - aligned)
            mm = mmap.mmap(self.fd, length, prot=mmap.PROT_READ, offset=aligned)
            view = memoryview(mm)
            fault_pages(view, 0, length)
            view.release()
            maps.append(mm)
            size += span_size
        self.faulted_bytes += size
        self.resident[key] = (maps, size)
        self.resident_bytes += size
        while self.resident_bytes > self.budget and len(self.resident) > 1:
            _, (victim_maps, victim_size) = self.resident.popitem(last=False)
            self.resident_bytes -= victim_size
            for mm in victim_maps:
                mm.close()  # munmap: hard RSS release

    def close(self) -> None:
        for maps, _ in self.resident.values():
            for mm in maps:
                mm.close()
        self.resident.clear()


class PreadExpertCache:
    """LRU cache that copies expert bytes into RAM with parallel os.pread.

    Models the IO path a real runtime should use: the router emits the
    top-k experts of a layer at once, so all misses of that layer are
    fetched concurrently (os.pread releases the GIL). With F_NOCACHE the
    reads are honest cold SSD reads and the page cache cannot hide RSS.
    """

    def __init__(self, fd: int, slices: dict, budget_bytes: int, pool):
        self.fd = fd
        self.slices = slices
        self.budget = budget_bytes
        self.pool = pool
        self.resident: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.data: dict[tuple[int, int], list[bytes]] = {}
        self.resident_bytes = 0
        self.hits = 0
        self.misses = 0
        self.faulted_bytes = 0

    def _read_key(self, key: tuple[int, int]) -> list[bytes]:
        return [os.pread(self.fd, size, offset)
                for offset, size in self.slices[key]]

    def access_layer(self, keys: list[tuple[int, int]]) -> None:
        missing = []
        for key in keys:
            if key in self.resident:
                self.resident.move_to_end(key)
                self.hits += 1
            else:
                missing.append(key)
        if not missing:
            return
        self.misses += len(missing)
        for key, spans in zip(missing, self.pool.map(self._read_key, missing)):
            size = sum(len(s) for s in spans)
            self.faulted_bytes += size
            self.data[key] = spans
            self.resident[key] = size
            self.resident_bytes += size
        while self.resident_bytes > self.budget and len(self.resident) > len(missing):
            victim, victim_size = self.resident.popitem(last=False)
            self.resident_bytes -= victim_size
            del self.data[victim]

    def close(self) -> None:
        self.resident.clear()
        self.data.clear()


def synthetic_trace(layers: int, n_expert: int, top_k: int, tokens: int,
                    zipf_s: float, seed: int):
    import numpy as np
    rng = np.random.default_rng(seed)
    p = np.array(residency.zipf_masses(n_expert, zipf_s))
    # Each layer gets its own random popularity ranking so the skew is not
    # aligned across layers (matches observed MoE behavior).
    orders = [rng.permutation(n_expert) for _ in range(layers)]
    for _ in range(tokens):
        step = []
        for layer in range(layers):
            picks = rng.choice(n_expert, size=top_k, replace=False, p=p)
            step.extend((layer, int(orders[layer][e])) for e in picks)
        yield step


def load_trace(path: Path):
    with path.open() as file:
        for line in file:
            if line.strip():
                yield [(int(l), int(e)) for l, e in json.loads(line)]


def run(args: argparse.Namespace) -> dict[str, object]:
    info = residency.expert_map(args.path)
    slices = info["slices"]
    dense = info["dense_bytes"]
    cache_budget = int(args.budget_gb * 1e9 - dense - args.overhead_gb * 1e9)
    if cache_budget <= 0:
        raise ValueError("budget does not cover dense weights + overhead")

    file = args.path.open("rb")
    pool = None
    if args.loader == "pread":
        import fcntl
        from concurrent.futures import ThreadPoolExecutor
        if args.nocache and hasattr(fcntl, "F_NOCACHE"):
            fcntl.fcntl(file.fileno(), fcntl.F_NOCACHE, 1)
        pool = ThreadPoolExecutor(max_workers=args.workers)
        cache = PreadExpertCache(file.fileno(), slices, cache_budget, pool)
    else:
        cache = ExpertCache(file.fileno(), slices, cache_budget)

    if args.trace_in:
        trace = load_trace(args.trace_in)
    else:
        trace = synthetic_trace(info["n_layers"], info["n_expert"], args.top_k,
                                args.tokens, args.zipf, args.seed)

    rss_start = rss_bytes()
    started = time.time()
    tokens = 0
    per_token_seconds = []
    compute_seconds = args.compute_us_per_layer / 1e6
    for step in trace:
        t0 = time.time()
        if args.loader == "pread":
            by_layer: dict[int, list[tuple[int, int]]] = {}
            for key in step:
                by_layer.setdefault(key[0], []).append(key)
            layers_sorted = sorted(by_layer)
            if args.pipeline:
                # Overlap: while "computing" layer L, the pool already fetches
                # layer L+1 (models router-ahead prefetch / speculation).
                pending = cache.pool.submit(
                    cache.access_layer, by_layer[layers_sorted[0]])
                for index, layer in enumerate(layers_sorted):
                    pending.result()  # layer L resident before its matmul
                    if index + 1 < len(layers_sorted):
                        pending = cache.pool.submit(
                            cache.access_layer,
                            by_layer[layers_sorted[index + 1]])
                    if compute_seconds:
                        time.sleep(compute_seconds)  # simulated matmul window
            else:
                for layer in layers_sorted:
                    cache.access_layer(by_layer[layer])
                    if compute_seconds:
                        time.sleep(compute_seconds)
        else:
            for key in step:
                cache.access(key)
        per_token_seconds.append(time.time() - t0)
        tokens += 1
    elapsed = time.time() - started
    rss_end = rss_bytes()

    accesses = cache.hits + cache.misses
    warm = per_token_seconds[len(per_token_seconds) // 2:]
    touched_per_token = info["n_layers"] * args.top_k * info["slice_bytes"]
    result = {
        "model": {"dense_gb": dense / 1e9, "expert_gb": info["expert_bytes"] / 1e9,
                  "layers": info["n_layers"], "experts_per_layer": info["n_expert"],
                  "slice_mb": info["slice_bytes"] / 1e6},
        "budget": {"ram_budget_gb": args.budget_gb,
                   "expert_cache_gb": cache_budget / 1e9},
        "tokens": tokens,
        "hit_rate": cache.hits / max(accesses, 1),
        "gb_touched_per_token": touched_per_token / 1e9,
        "gb_faulted_total": cache.faulted_bytes / 1e9,
        "gb_faulted_per_token": cache.faulted_bytes / max(tokens, 1) / 1e9,
        "seconds_total": elapsed,
        "warm_seconds_per_token": sum(warm) / max(len(warm), 1),
        "io_bound_tokens_per_second": (len(warm) / sum(warm)) if sum(warm) else None,
        "rss_start_gb": rss_start / 1e9,
        "rss_end_gb": rss_end / 1e9,
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
        "note": ("io_bound_tokens_per_second counts only weight residency IO; "
                 "real decode adds matmul time. RSS proves the budget is "
                 "enforced losslessly on the real file."),
    }
    cache.close()
    if pool is not None:
        pool.shutdown()
    file.close()
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--budget-gb", type=float, default=15.0)
    parser.add_argument("--overhead-gb", type=float, default=1.5)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--zipf", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trace-in", type=Path, default=None)
    parser.add_argument("--loader", choices=("mmap", "pread"), default="mmap")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--nocache", action="store_true",
                        help="bypass page cache (F_NOCACHE) for honest cold reads")
    parser.add_argument("--compute-us-per-layer", type=float, default=0.0,
                        help="simulated matmul time per layer in microseconds")
    parser.add_argument("--pipeline", action="store_true",
                        help="prefetch layer L+1 while computing layer L")
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
