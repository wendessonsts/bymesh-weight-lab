#!/usr/bin/env python3
"""Memory-residency math for MoE GGUF models: run 25 GB in 15 GB of RAM.

Lossless compression of Q6_K is capped at ~3% (measured by predictors.py),
so the only exact route to a 15 GB footprint is controlling *residency*:
which bytes are in RAM at each moment. For a MoE model this is governed by
three quantities this tool derives from the GGUF header:

  D  = dense bytes (attention, norms, embeddings)   -> always resident
  E  = expert bytes, split into n_expert slices per layer
  W  = bytes touched per token = layers * top_k * expert_slice_bytes

Given a RAM budget B, the expert cache holds C = B - D - overhead bytes.
The decode speed is bounded by:

  tok/s <= 1 / ( W_hit / BW_ram + W_miss / BW_ssd )
  W_miss = W * (1 - hit_rate(C))

hit_rate is modeled three ways:
  * uniform routing (worst case): hit = C / E
  * Zipf(s) routing with a static top-m cache: hit = sum of top-m masses
  * LRU under the independent reference model via Che's approximation:
      solve  sum_i (1 - exp(-p_i * T)) = m   ->   hit = sum_i p_i (1 - e^{-p_i T})

Real routing locality sits between uniform and Zipf(~1); feed a measured
routing trace to interceptor.py to replace the model with data.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze  # noqa: E402

TYPE_BYTES = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32),
              6: (22, 32), 7: (24, 32), 8: (34, 32), 9: (36, 32),
              10: (84, 256), 11: (110, 256), 12: (144, 256),
              13: (176, 256), 14: (210, 256), 15: (292, 256),
              30: (2, 1)}


def read_header(path: Path) -> tuple[list[tuple[str, list[int], int, int]], int]:
    with path.open("rb") as file:
        if analyze._read_exact(file, 4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = analyze._u32(file)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count = analyze._u64(file)
        metadata_count = analyze._u64(file)
        metadata = analyze._metadata(file, metadata_count)
        tensors = []
        for _ in range(tensor_count):
            name = analyze._string(file)
            dims = [analyze._u64(file) for _ in range(analyze._u32(file))]
            type_code = analyze._u32(file)
            offset = analyze._u64(file)
            tensors.append((name, dims, type_code, offset))
        alignment = int(metadata.get("general.alignment", analyze.GGUF_ALIGNMENT))
        data_offset = (file.tell() + alignment - 1) // alignment * alignment
    return tensors, data_offset


def tensor_bytes(dims: list[int], type_code: int) -> int:
    size, block = TYPE_BYTES[type_code]
    return math.prod(dims) // block * size


def expert_map(path: Path) -> dict[str, object]:
    """Split the model into dense bytes and per-(layer, expert) slices."""
    tensors, data_offset = read_header(path)
    dense = 0
    experts: dict[tuple[int, int], list[tuple[int, int]]] = {}
    layers = set()
    n_expert = None
    for name, dims, type_code, offset in tensors:
        size = tensor_bytes(dims, type_code)
        if "_exps" not in name:
            dense += size
            continue
        layer = int(name.split(".")[1])
        layers.add(layer)
        count = dims[-1]
        n_expert = count if n_expert is None else n_expert
        if count != n_expert:
            raise ValueError(f"inconsistent expert count in {name}")
        per_expert = size // count
        for e in range(count):
            experts.setdefault((layer, e), []).append(
                (data_offset + offset + e * per_expert, per_expert))
    expert_bytes = sum(sz for spans in experts.values() for _, sz in spans)
    slice_bytes = expert_bytes // len(experts) if experts else 0
    return {
        "dense_bytes": dense,
        "expert_bytes": expert_bytes,
        "n_layers": len(layers),
        "n_expert": n_expert or 0,
        "slice_bytes": slice_bytes,  # bytes of one expert in one layer
        "slices": experts,           # (layer, expert) -> [(file_offset, size)]
    }


def zipf_masses(n: int, s: float) -> list[float]:
    weights = [1.0 / (i + 1) ** s for i in range(n)]
    total = sum(weights)
    return [w / total for w in weights]


def che_lru_hit(masses: list[float], cache_items: float) -> float:
    """Che's approximation for LRU hit rate under IRM."""
    if cache_items >= len(masses):
        return 1.0
    if cache_items <= 0:
        return 0.0
    lo, hi = 0.0, 1e12
    for _ in range(200):
        mid = (lo + hi) / 2
        filled = sum(1 - math.exp(-p * mid) for p in masses)
        if filled < cache_items:
            lo = mid
        else:
            hi = mid
    t = (lo + hi) / 2
    return sum(p * (1 - math.exp(-p * t)) for p in masses)


def plan(path: Path, budget_gb: float, top_k: int, overhead_gb: float,
         ram_gbps: float, ssd_gbps: float,
         zipf_values: list[float]) -> dict[str, object]:
    info = expert_map(path)
    dense = info["dense_bytes"]
    expert_total = info["expert_bytes"]
    layers = info["n_layers"]
    n_expert = info["n_expert"]
    slice_bytes = info["slice_bytes"]

    budget = budget_gb * 1e9
    cache_bytes = budget - dense - overhead_gb * 1e9
    if cache_bytes <= 0:
        raise ValueError("budget does not even cover dense weights + overhead")
    cache_per_layer = cache_bytes / layers / slice_bytes  # experts per layer

    touched = layers * top_k * slice_bytes  # bytes needed per decoded token
    scenarios = []
    for s in zipf_values:
        masses = zipf_masses(n_expert, s)
        static_hit = sum(sorted(masses, reverse=True)[:int(cache_per_layer)])
        lru_hit = che_lru_hit(masses, cache_per_layer)
        hit = max(static_hit, lru_hit)
        miss_bytes = touched * (1 - hit)
        hit_bytes = touched * hit
        seconds = hit_bytes / (ram_gbps * 1e9) + miss_bytes / (ssd_gbps * 1e9)
        scenarios.append({
            "zipf_s": s,
            "hit_rate_static_topm": static_hit,
            "hit_rate_lru_che": lru_hit,
            "ssd_bytes_per_token": miss_bytes,
            "tokens_per_second_upper_bound": 1 / seconds if seconds > 0 else float("inf"),
        })
    return {
        "model": {
            "dense_gb": dense / 1e9,
            "expert_gb": expert_total / 1e9,
            "layers": layers,
            "experts_per_layer": n_expert,
            "expert_slice_mb": slice_bytes / 1e6,
            "top_k": top_k,
        },
        "budget": {
            "ram_budget_gb": budget_gb,
            "runtime_overhead_gb": overhead_gb,
            "expert_cache_gb": cache_bytes / 1e9,
            "cache_fraction_of_experts": cache_bytes / expert_total,
            "cached_experts_per_layer": cache_per_layer,
        },
        "per_token": {
            "bytes_touched": touched,
            "gb_touched": touched / 1e9,
        },
        "bandwidth_assumptions": {"ram_gbps": ram_gbps, "ssd_gbps": ssd_gbps},
        "scenarios": scenarios,
        "note": ("Exact/lossless: bytes are unchanged Q6_K, only residency is "
                 "managed. Zipf s is the routing-skew unknown; measure it with "
                 "interceptor.py --trace to replace the model with data."),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--budget-gb", type=float, default=15.0)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--overhead-gb", type=float, default=1.5,
                        help="KV cache, activations, decoder state")
    parser.add_argument("--ram-gbps", type=float, default=60.0)
    parser.add_argument("--ssd-gbps", type=float, default=2.5)
    parser.add_argument("--zipf", type=str, default="0,0.5,0.8,1.0,1.2")
    args = parser.parse_args(argv)
    try:
        zipf_values = [float(v) for v in args.zipf.split(",")]
        result = plan(args.path, args.budget_gb, args.top_k, args.overhead_gb,
                      args.ram_gbps, args.ssd_gbps, zipf_values)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    result.pop("slices", None)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
