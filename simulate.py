#!/usr/bin/env python3
"""Decode-speed simulator: what does 40 tok/s lossless-Q6-in-15GB require?

Combines every quantity measured by this lab into the pipeline equation

  T_step   = max(T_compute, T_io) + T_sync          (with overlap)
  T_compute = bytes_read_per_step / BW_ram
  T_io      = miss_bytes_per_step / BW_ssd
  tok/s     = batch / T_step

Batch decoding shares the weight reads of a step among B streams, so both
T_compute and T_io are amortized by B (conservative: assumes the B streams
activate the same experts; distinct experts raise bytes but also raise IO
parallelism, roughly cancelling for small B).

Hardware profiles mix measured numbers (M4 Pro: 188.5 GB/s effective BLAS
matvec, 4.7 GB/s on controlled fresh APFS clones after the July/2026
revalidation) with datasheet-realistic
figures for a mid-range desktop i5 (dual-channel DDR4/DDR5, NVMe gen3/4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import residency  # noqa: E402

# Qwen3-30B-A3B Q6 facts (from the GGUF header, residency.py).
EXPERT_ACTIVE_BYTES = 48 * 8 * 3.87072e6      # 1.486 GB per token
DENSE_READ_BYTES = 0.794e9                    # attn + norms actually read
BYTES_PER_STEP = EXPERT_ACTIVE_BYTES + DENSE_READ_BYTES
CACHE_EXPERTS_PER_LAYER = 65.6                # 15 GB budget -> 12.2 GB cache

PROFILES = {
    "m4-pro-24gb": {"ram_gbps": 188.5, "ssd_gbps": 4.7,
                    "source": "medido neste estudo"},
    "i5-ddr5-24gb": {"ram_gbps": 60.0, "ssd_gbps": 6.0,
                     "source": "dual-channel DDR5-5600 efetivo, NVMe gen4"},
    "i5-ddr4-24gb": {"ram_gbps": 35.0, "ssd_gbps": 3.0,
                     "source": "dual-channel DDR4-3200 efetivo, NVMe gen3"},
}

HIT_SCENARIOS = {
    "uniforme (pior caso)": 0.51,
    "zipf 1.0 LRU": None,        # computed via Che below
    "zipf 1.0 pinning": None,    # static top-m
    "zipf 1.2 pinning": None,
}


def hit_rates() -> dict[str, float]:
    out = {}
    for label in HIT_SCENARIOS:
        if HIT_SCENARIOS[label] is not None:
            out[label] = HIT_SCENARIOS[label]
        elif "LRU" in label:
            masses = residency.zipf_masses(128, 1.0)
            out[label] = residency.che_lru_hit(masses, CACHE_EXPERTS_PER_LAYER)
        else:
            s = 1.0 if "1.0" in label else 1.2
            masses = residency.zipf_masses(128, s)
            out[label] = sum(sorted(masses, reverse=True)
                             [:int(CACHE_EXPERTS_PER_LAYER)])
    return out


def tokens_per_second(ram_gbps: float, ssd_gbps: float, hit: float,
                      batch: int, sync_ms: float, overlap: bool) -> float:
    t_compute = BYTES_PER_STEP / (ram_gbps * 1e9)
    t_io = EXPERT_ACTIVE_BYTES * (1 - hit) / (ssd_gbps * 1e9)
    if overlap:
        t_step = max(t_compute, t_io) + sync_ms / 1e3
    else:
        t_step = t_compute + t_io + sync_ms / 1e3
    return batch / t_step


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=40.0)
    parser.add_argument("--sync-ms", type=float, default=2.0,
                        help="per-token orchestration overhead (Rust-level)")
    parser.add_argument("--batches", type=str, default="1,2,4")
    args = parser.parse_args(argv)
    batches = [int(b) for b in args.batches.split(",")]
    hits = hit_rates()

    report = {"target_tokens_per_second": args.target, "profiles": {}}
    for name, profile in PROFILES.items():
        rows = []
        for hit_label, hit in hits.items():
            for batch in batches:
                tps = tokens_per_second(profile["ram_gbps"],
                                        profile["ssd_gbps"], hit, batch,
                                        args.sync_ms, overlap=True)
                rows.append({"hit_scenario": hit_label,
                             "hit": round(hit, 3), "batch": batch,
                             "tokens_per_second": round(tps, 1),
                             "reaches_target": tps >= args.target})
        compute_ceiling = tokens_per_second(profile["ram_gbps"], 1e9, 1.0, 1,
                                            args.sync_ms, overlap=True)
        report["profiles"][name] = {
            **profile,
            "single_stream_compute_ceiling": round(compute_ceiling, 1),
            "scenarios": rows,
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
