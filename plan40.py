#!/usr/bin/env python3
"""Lossless 40 tok/s planner for MoE Q6 under a hard RAM budget.

All levers here are mathematically exact (zero quality loss):

1. Expert residency (measured): dense weights resident, expert cache of
   C bytes with popularity pinning; hit rate h from Zipf mass.

2. MoE-correct batching: B tokens in one step activate the UNION of their
   experts. With n experts, k active per token:
       U(B) = n * (1 - (1 - k/n)^B)   experts touched per layer
   Only the dense read (0.79 GB) is shared for free; expert bytes grow
   sublinearly, unlike a dense model. Step time with IO/compute overlap:
       T(B) = max( (D + U*s*L) / BW_ram , U*s*L*(1-h) / BW_ssd ) + T_sync
       tok/s = B / T(B)

3. Speculative decoding: a small dense draft (bytes d per token) proposes
   g tokens; the Q6 target verifies g+1 in ONE batched step. Accepted per
   step (acceptance a):  tau = (1 - a^(g+1)) / (1 - a)
       tok/s = tau / ( g*d/BW_ram + T(g+1) )
   Exact by construction (speculative sampling theorem, Leviathan 2023).

The planner sweeps B and g per hardware profile and reports the cheapest
configuration reaching the target, or the ceiling if unreachable.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import residency  # noqa: E402

N_EXPERT = 128
TOP_K = 8
LAYERS = 48
SLICE = 3.87072e6          # bytes of one expert in one layer
DENSE_READ = 0.794e9       # attn + norms read per step
DENSE_RESIDENT = 1.305e9   # dense weights held in RAM
EXPERT_TOTAL = LAYERS * N_EXPERT * SLICE
DRAFT_BYTES = 0.5e9        # Qwen3-0.6B Q6 read per draft token
DRAFT_RESIDENT = 0.5e9

PROFILES = {
    # Controlled fresh-clone revalidation in July/2026. The former 8.6 GB/s
    # (and later 5.5 GB/s erratum) still included warm-page effects.
    "m4-pro-24gb": {"ram_gbps": 188.5, "ssd_gbps": 4.7, "ram_gb": 24},
    "i5-ddr5-24gb": {"ram_gbps": 60.0, "ssd_gbps": 6.0, "ram_gb": 24},
    "i5-ddr4-24gb": {"ram_gbps": 35.0, "ssd_gbps": 3.0, "ram_gb": 24},
    "i5-ddr5-16gb": {"ram_gbps": 60.0, "ssd_gbps": 6.0, "ram_gb": 16},
    "i5-ddr4-16gb": {"ram_gbps": 35.0, "ssd_gbps": 3.0, "ram_gb": 16},
}


def cache_bytes(ram_gb: float, overhead_gb: float, draft: bool) -> float:
    budget = (ram_gb - (2.0 if ram_gb <= 16 else 9.0)) * 1e9  # leave OS room
    c = budget - DENSE_RESIDENT - overhead_gb * 1e9
    if draft:
        c -= DRAFT_RESIDENT
    return c


def pin_hit(cache: float, zipf_s: float) -> float:
    per_layer = cache / LAYERS / SLICE
    masses = residency.zipf_masses(N_EXPERT, zipf_s)
    return sum(sorted(masses, reverse=True)[:int(per_layer)])


def union_experts(batch: int) -> float:
    return N_EXPERT * (1 - (1 - TOP_K / N_EXPERT) ** batch)


def step_seconds(batch: int, hit: float, ram_gbps: float, ssd_gbps: float,
                 sync_ms: float) -> float:
    expert_bytes = union_experts(batch) * SLICE * LAYERS
    t_compute = (DENSE_READ + expert_bytes) / (ram_gbps * 1e9)
    t_io = expert_bytes * (1 - hit) / (ssd_gbps * 1e9)
    return max(t_compute, t_io) + sync_ms / 1e3


def batch_tps(batch: int, hit: float, p: dict, sync_ms: float) -> float:
    return batch / step_seconds(batch, hit, p["ram_gbps"], p["ssd_gbps"], sync_ms)


def spec_tps(gamma: int, accept: float, hit: float, p: dict,
             sync_ms: float) -> float:
    tau = (1 - accept ** (gamma + 1)) / (1 - accept)
    draft_time = gamma * DRAFT_BYTES / (p["ram_gbps"] * 1e9)
    verify_time = step_seconds(gamma + 1, hit, p["ram_gbps"], p["ssd_gbps"],
                               sync_ms)
    return tau / (draft_time + verify_time)


def plan(target: float, zipf_s: float, accept: float, overhead_gb: float,
         sync_ms: float) -> dict[str, object]:
    report: dict[str, object] = {
        "target": target, "zipf_s": zipf_s, "spec_acceptance": accept,
        "profiles": {},
    }
    for name, p in PROFILES.items():
        cache_plain = cache_bytes(p["ram_gb"], overhead_gb, draft=False)
        cache_spec = cache_bytes(p["ram_gb"], overhead_gb, draft=True)
        hit_plain = pin_hit(cache_plain, zipf_s)
        hit_spec = pin_hit(cache_spec, zipf_s)
        rows = []
        for batch in (1, 2, 4, 8, 16, 32):
            rows.append({"mode": f"batch={batch}", "hit": round(hit_plain, 3),
                         "tps": round(batch_tps(batch, hit_plain, p, sync_ms), 1)})
        for gamma in (2, 4, 6, 8):
            rows.append({"mode": f"spec g={gamma}", "hit": round(hit_spec, 3),
                         "tps": round(spec_tps(gamma, accept, hit_spec, p,
                                               sync_ms), 1)})
        for gamma in (4, 6):
            for batch_mult in (2, 4):
                eff = (gamma + 1) * batch_mult
                tau = (1 - accept ** (gamma + 1)) / (1 - accept) * batch_mult
                draft_time = gamma * batch_mult * DRAFT_BYTES / (p["ram_gbps"] * 1e9)
                t = draft_time + step_seconds(eff, hit_spec, p["ram_gbps"],
                                              p["ssd_gbps"], sync_ms)
                rows.append({"mode": f"spec g={gamma} x batch={batch_mult}",
                             "hit": round(hit_spec, 3), "tps": round(tau / t, 1)})
        reaching = [r for r in rows if r["tps"] >= target]
        report["profiles"][name] = {
            **p,
            "expert_cache_gb": round(cache_plain / 1e9, 2),
            "cache_fraction": round(cache_plain / EXPERT_TOTAL, 3),
            "best": max(rows, key=lambda r: r["tps"]),
            "cheapest_reaching_target": min(
                reaching, key=lambda r: r["tps"]) if reaching else None,
            "rows": rows,
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, default=40.0)
    parser.add_argument("--zipf", type=float, default=1.0)
    parser.add_argument("--accept", type=float, default=0.75,
                        help="speculative acceptance rate (0.7-0.85 typical)")
    parser.add_argument("--overhead-gb", type=float, default=1.5)
    parser.add_argument("--sync-ms", type=float, default=2.0)
    args = parser.parse_args(argv)
    print(json.dumps(plan(args.target, args.zipf, args.accept,
                          args.overhead_gb, args.sync_ms),
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
