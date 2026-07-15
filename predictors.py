#!/usr/bin/env python3
"""Per-block predictor competition for exact Q6_K recompression.

For every Q6_K super-block (256 codes) this tool competes several exact,
invertible predictors and charges each block the *achievable* cost of a
Rice-coded modular residual, plus the header bits the decoder would need
(predictor id + Rice parameter). It also models the side data (16 int8
sub-scales + 1 fp16 scale per block) with delta coding.

The output is therefore an upper bound on what a real codec can reach
(a real rANS codec with static tables can only do better than Rice), and
a lower bound is reported alongside (empirical entropy of the residuals).
Reconstruction is exact by construction: every predictor is invertible in
Z_64 and no residual is discarded.

Predictors per 256-code block (arranged as a row segment of the matrix):
  0 raw     : 6 bits/code (always available, caps the loss)
  1 prev    : e = (w - w_left) mod 64        (first col predicted by 32)
  2 up      : e = (w - w_up)   mod 64        (first row predicted by 32)
  3 avg     : e = (w - floor((left+up)/2)) mod 64
  4 submean : 16 sub-block means stored at 6 bits, residual vs mean

Costs charged per block: min over predictors of
  rice(residual) + 3 bits (predictor id) + 3 bits (Rice k).

Side data per block: fp16 scale delta-coded against the previous block
(byte entropy), int8 sub-scales delta-coded within the block (Rice).

Requires numpy. Reuses the GGUF walker from analyze.py.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analyze  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("error: predictors.py requires numpy (pip install numpy)", file=sys.stderr)
    raise

Q6_K_VALUES = analyze.Q6_K_VALUES
Q6_K_BYTES = analyze.Q6_K_BYTES
PREDICTOR_NAMES = ["raw", "prev", "up", "avg", "submean"]
HEADER_BITS = 6  # 3 bits predictor id + 3 bits Rice k per block
SUBMEAN_SIDE_BITS = 16 * 6  # sixteen 6-bit sub-block means
MAX_RICE_K = 6


def decode_codes(blocks: "np.ndarray") -> "np.ndarray":
    """Vectorized Q6_K code extraction, (n, 210) uint8 -> (n, 256) uint8.

    Mirrors decode_q6_k in crates/bymesh-worker/src/transformer/quant.rs.
    """
    ql = blocks[:, :128]
    qh = blocks[:, 128:192]
    out = np.empty((blocks.shape[0], Q6_K_VALUES), np.uint8)
    for low_offset, high_offset, out_base in ((0, 0, 0), (64, 32, 128)):
        l1 = ql[:, low_offset:low_offset + 32]
        l2 = ql[:, low_offset + 32:low_offset + 64]
        h = qh[:, high_offset:high_offset + 32]
        out[:, out_base:out_base + 32] = (l1 & 15) | ((h & 3) << 4)
        out[:, out_base + 32:out_base + 64] = (l2 & 15) | (((h >> 2) & 3) << 4)
        out[:, out_base + 64:out_base + 96] = (l1 >> 4) | (((h >> 4) & 3) << 4)
        out[:, out_base + 96:out_base + 128] = (l2 >> 4) | (((h >> 6) & 3) << 4)
    return out


def modular_residual(codes: "np.ndarray", prediction: "np.ndarray") -> "np.ndarray":
    """Signed circular residual in [-32, 31]; exact inverse is
    (prediction + e) mod 64."""
    return ((codes.astype(np.int16) - prediction.astype(np.int16) + 32) % 64) - 32


def zigzag(residual: "np.ndarray") -> "np.ndarray":
    e = residual.astype(np.int32)
    return np.where(e >= 0, 2 * e, -2 * e - 1).astype(np.uint32)


def rice_cost_per_block(residual_blocks: "np.ndarray") -> "np.ndarray":
    """Best Rice cost in bits for each row of a (blocks, 256) residual array."""
    u = zigzag(residual_blocks)
    n = residual_blocks.shape[1]
    costs = np.stack([
        n * (k + 1) + (u >> k).sum(axis=1, dtype=np.int64)
        for k in range(MAX_RICE_K)
    ])
    return costs.min(axis=0)


def entropy_bits(counts: "np.ndarray") -> float:
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


class TensorAccumulator:
    """Streams one Q6_K tensor row-band by row-band and competes predictors."""

    def __init__(self, row_len: int):
        if row_len % Q6_K_VALUES:
            raise ValueError("row length must be a multiple of 256")
        self.row_len = row_len
        self.blocks_per_row = row_len // Q6_K_VALUES
        self.prev_row: "np.ndarray | None" = None
        self.prev_scale_bytes: "np.ndarray | None" = None
        self.blocks = 0
        self.values = 0
        self.chosen_bits = 0
        self.predictor_wins = np.zeros(len(PREDICTOR_NAMES), np.int64)
        self.residual_hist = np.zeros(64, np.int64)  # winner residuals, offset +32
        self.code_hist = np.zeros(64, np.int64)
        self.side_bits = 0
        self.scale_delta_hist = np.zeros(256, np.int64)

    def _predict_costs(self, codes: "np.ndarray") -> tuple["np.ndarray", "np.ndarray"]:
        """codes: (rows, row_len) uint8. Returns (costs, residuals) where costs
        is (n_predictors, n_blocks) and residuals holds the winner residuals."""
        rows, row_len = codes.shape
        c16 = codes.astype(np.int16)
        left = np.empty_like(c16)
        left[:, 1:] = c16[:, :-1]
        left[:, 0] = 32
        up = np.empty_like(c16)
        if self.prev_row is not None:
            up[0] = self.prev_row
        else:
            up[0] = 32
        up[1:] = c16[:-1]
        avg = (left + up) >> 1

        def block_view(residual: "np.ndarray") -> "np.ndarray":
            return residual.reshape(-1, Q6_K_VALUES)

        res_prev = block_view(modular_residual(c16, left))
        res_up = block_view(modular_residual(c16, up))
        res_avg = block_view(modular_residual(c16, avg))

        blocks = block_view(c16)
        sub = blocks.reshape(-1, 16, 16)
        means = np.rint(sub.mean(axis=2)).astype(np.int16)
        res_sub = block_view(modular_residual(sub, means[:, :, None]))

        n_blocks = blocks.shape[0]
        costs = np.empty((len(PREDICTOR_NAMES), n_blocks), np.int64)
        costs[0] = Q6_K_VALUES * 6
        costs[1] = rice_cost_per_block(res_prev) + HEADER_BITS
        costs[2] = rice_cost_per_block(res_up) + HEADER_BITS
        costs[3] = rice_cost_per_block(res_avg) + HEADER_BITS
        costs[4] = rice_cost_per_block(res_sub) + HEADER_BITS + SUBMEAN_SIDE_BITS

        winners = costs.argmin(axis=0)
        residual_stack = np.stack([blocks - 32, res_prev, res_up, res_avg, res_sub])
        winner_res = residual_stack[winners, np.arange(n_blocks)]
        self.prev_row = c16[-1].copy()
        return costs, (winners, winner_res)

    def consume(self, raw_blocks: "np.ndarray") -> None:
        """raw_blocks: (n, 210) uint8 covering whole matrix rows."""
        n = raw_blocks.shape[0]
        if n % self.blocks_per_row:
            raise ValueError("band must cover whole rows")
        codes = decode_codes(raw_blocks).reshape(-1, self.row_len)
        costs, (winners, winner_res) = self._predict_costs(codes)
        best = costs.min(axis=0)
        self.chosen_bits += int(best.sum())
        self.blocks += n
        self.values += n * Q6_K_VALUES
        self.predictor_wins += np.bincount(winners, minlength=len(PREDICTOR_NAMES))
        self.residual_hist += np.bincount(
            (winner_res.astype(np.int32) + 32).ravel(), minlength=64)[:64]
        self.code_hist += np.bincount(codes.ravel(), minlength=64)[:64]
        # Side data: sub-scales delta-coded within the block (Rice), fp16 scale
        # delta-coded against the previous block (byte-level entropy proxy).
        subscales = raw_blocks[:, 192:208].astype(np.int16).view()
        subscales = ((subscales + 128) % 256) - 128  # reinterpret as int8
        sub_delta = np.empty_like(subscales)
        sub_delta[:, 1:] = subscales[:, 1:] - subscales[:, :-1]
        sub_delta[:, 0] = subscales[:, 0]
        u = zigzag(sub_delta)
        sub_costs = np.stack([
            16 * (k + 1) + (u >> k).sum(axis=1, dtype=np.int64)
            for k in range(MAX_RICE_K)
        ])
        self.side_bits += int(sub_costs.min(axis=0).sum()) + 3 * n  # +k header
        scale_bytes = raw_blocks[:, 208:210]
        flat = scale_bytes.reshape(-1).astype(np.uint8)
        prev = np.empty_like(flat)
        prev[2:] = flat[:-2]
        if self.prev_scale_bytes is not None:
            prev[:2] = self.prev_scale_bytes
        else:
            prev[:2] = 0
        self.scale_delta_hist += np.bincount(
            (flat.astype(np.int16) - prev.astype(np.int16)) & 0xFF, minlength=256)
        self.prev_scale_bytes = flat[-2:].copy()

    def summary(self) -> dict[str, object]:
        scale_bits = entropy_bits(self.scale_delta_hist) * 2 * self.blocks
        total_bits = self.chosen_bits + self.side_bits + scale_bits
        return {
            "blocks": int(self.blocks),
            "values": int(self.values),
            "code_bits_per_weight": self.chosen_bits / max(self.values, 1),
            "side_bits_per_weight": (self.side_bits + scale_bits) / max(self.values, 1),
            "achievable_bits_per_weight": total_bits / max(self.values, 1),
            "residual_entropy_bits": entropy_bits(self.residual_hist),
            "code_entropy_bits": entropy_bits(self.code_hist),
            "predictor_wins": dict(zip(PREDICTOR_NAMES,
                                       (int(w) for w in self.predictor_wins))),
        }


def analyze_gguf_predictors(path: Path, band_rows: int = 64,
                            max_bands_per_tensor: int | None = None) -> dict[str, object]:
    file_size = path.stat().st_size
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
            dimensions_count = analyze._u32(file)
            dimensions = [analyze._u64(file) for _ in range(dimensions_count)]
            type_code = analyze._u32(file)
            offset = analyze._u64(file)
            tensors.append((name, dimensions, type_code, offset))
        alignment = int(metadata.get("general.alignment", analyze.GGUF_ALIGNMENT))
        data_offset = (file.tell() + alignment - 1) // alignment * alignment

        per_tensor: list[dict[str, object]] = []
        total_values = 0
        total_bits = 0.0
        total_raw_bytes = 0
        for name, dimensions, type_code, offset in tensors:
            if type_code != analyze.Q6_K_TYPE:
                continue
            row_len = dimensions[0]
            rows = math.prod(dimensions[1:]) if len(dimensions) > 1 else 1
            expected = rows * row_len // Q6_K_VALUES * Q6_K_BYTES
            if data_offset + offset + expected > file_size:
                raise ValueError(f"tensor exceeds file: {name}")
            acc = TensorAccumulator(row_len)
            file.seek(data_offset + offset)
            blocks_per_row = row_len // Q6_K_VALUES
            bands = 0
            row_cursor = 0
            while row_cursor < rows:
                take = min(band_rows, rows - row_cursor)
                raw = np.frombuffer(
                    analyze._read_exact(file, take * blocks_per_row * Q6_K_BYTES),
                    dtype=np.uint8).reshape(-1, Q6_K_BYTES)
                acc.consume(raw)
                row_cursor += take
                bands += 1
                if max_bands_per_tensor is not None and bands >= max_bands_per_tensor:
                    break
            summary = acc.summary()
            summary["name"] = name
            summary["dimensions"] = dimensions
            summary["sampled_rows"] = row_cursor
            summary["total_rows"] = rows
            per_tensor.append(summary)
            # Project sampled bits/weight over the full tensor.
            full_values = rows * row_len
            total_values += full_values
            total_bits += summary["achievable_bits_per_weight"] * full_values
            total_raw_bytes += expected

        projected_bytes = total_bits / 8
        return {
            "input": {"kind": "gguf", "path": str(path), "file_bytes": file_size},
            "q6_k_totals": {
                "values": total_values,
                "raw_bytes": total_raw_bytes,
                "raw_bits_per_weight": total_raw_bytes * 8 / max(total_values, 1),
                "achievable_bits_per_weight": total_bits / max(total_values, 1),
                "projected_bytes": projected_bytes,
                "projected_decimal_gb": projected_bytes / 1e9,
                "reduction_vs_raw": 1 - projected_bytes / max(total_raw_bytes, 1),
                "note": ("achievable = Rice-coded winner per block + headers + "
                         "delta-coded side data; a static rANS codec can only "
                         "do better. Sampling projects band results linearly."),
            },
            "tensors": per_tensor,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--band-rows", type=int, default=64,
                        help="matrix rows decoded per band (memory/speed knob)")
    parser.add_argument("--max-bands", type=int, default=None,
                        help="sample only the first N bands per tensor")
    args = parser.parse_args(argv)
    try:
        result = analyze_gguf_predictors(args.path, args.band_rows, args.max_bands)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
