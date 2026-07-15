#!/usr/bin/env python3
"""Measure the real random-read bandwidth of expert-sized IO on this disk.

The residency equation needs BW_ssd for *this* access pattern: random reads
of ~1.3 MB spans (one expert inside one tensor) at various queue depths.
Page cache is bypassed with F_NOCACHE (macOS) / O_DIRECT-like behavior so
the numbers are honest cold-read figures. os.pread releases the GIL, so
threads model a parallel Rust reader.

Usage:
  python3 iostress.py weights.gguf --seconds 6 --depths 1,2,4,8,16
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import residency  # noqa: E402


def open_nocache(path: Path) -> int:
    fd = os.open(path, os.O_RDONLY)
    if hasattr(fcntl, "F_NOCACHE"):
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
    return fd


def run_depth(path: Path, spans: list[tuple[int, int]], depth: int,
              seconds: float, seed: int) -> dict[str, float]:
    stop = time.time() + seconds
    totals = [0] * depth
    counts = [0] * depth

    def worker(slot: int) -> None:
        fd = open_nocache(path)
        rng = random.Random(seed + slot)
        try:
            while time.time() < stop:
                offset, size = rng.choice(spans)
                data = os.pread(fd, size, offset)
                totals[slot] += len(data)
                counts[slot] += 1
        finally:
            os.close(fd)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(depth)]
    started = time.time()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.time() - started
    total = sum(totals)
    return {
        "queue_depth": depth,
        "gbps": total / elapsed / 1e9,
        "reads_per_second": sum(counts) / elapsed,
        "gb_read": total / 1e9,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--depths", type=str, default="1,2,4,8,16")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    info = residency.expert_map(args.path)
    spans = [span for slices in info["slices"].values() for span in slices]
    results = []
    for depth in (int(d) for d in args.depths.split(",")):
        results.append(run_depth(args.path, spans, depth, args.seconds, args.seed))
        print(json.dumps(results[-1]), file=sys.stderr)
    span_mb = sum(s for _, s in spans) / len(spans) / 1e6
    print(json.dumps({
        "span_mb_mean": span_mb,
        "nocache": hasattr(fcntl, "F_NOCACHE"),
        "results": results,
        "note": "gbps at the best depth is the BW_ssd to plug into residency.py",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
