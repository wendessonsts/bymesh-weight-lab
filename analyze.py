#!/usr/bin/env python3
"""Measure exact-compression budgets and Q6_K structure.

This is deliberately dependency-free. It reads GGUF descriptors and streams
Q6_K tensor payloads; it never materializes a full model in memory.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import BinaryIO, Iterable, Sequence


Q6_K_TYPE = 14
Q6_K_VALUES = 256
Q6_K_BYTES = 210
Q6_K_SIDE_BYTES = 18  # 16 int8 subscales + 1 fp16 scale (2 bytes)
GGUF_ALIGNMENT = 32


def entropy(symbols: Iterable[int]) -> float:
    return _entropy_counts(Counter(symbols))


def _entropy_counts(counts: Counter[int]) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def modular_residual(values: Sequence[int], modulus: int = 64) -> list[int]:
    if len(values) < 2:
        return []
    half = modulus // 2
    return [((current - previous + half) % modulus) - half
            for previous, current in zip(values, values[1:])]


def q6_k_codes(block: bytes) -> list[int]:
    """Extract the 256 unsigned six-bit Q6_K codes in ByMesh order."""
    if len(block) != Q6_K_BYTES:
        raise ValueError(f"Q6_K block must be {Q6_K_BYTES} bytes")
    low = block[:128]
    high = block[128:192]
    output: list[int] = []
    for base in (0, 128):
        low_offset = base // 2
        high_offset = base // 4
        groups = [[], [], [], []]
        for index in range(32):
            groups[0].append((low[low_offset + index] & 0x0F) |
                             ((high[high_offset + index] & 0x03) << 4))
            groups[1].append((low[low_offset + 32 + index] & 0x0F) |
                             (((high[high_offset + index] >> 2) & 0x03) << 4))
            groups[2].append((low[low_offset + index] >> 4) |
                             (((high[high_offset + index] >> 4) & 0x03) << 4))
            groups[3].append((low[low_offset + 32 + index] >> 4) |
                             (((high[high_offset + index] >> 6) & 0x03) << 4))
        # Match quant.rs: q1[0..32], q2[32..64], q3[64..96], q4[96..128].
        for group in groups:
            output.extend(group)
    if len(output) != Q6_K_VALUES:
        raise AssertionError("Q6_K decoder produced the wrong number of values")
    return output


def _format_bytes(value: int) -> dict[str, float | int]:
    return {"bytes": value, "decimal_gb": value / 1_000_000_000,
            "gib": value / (1024 ** 3)}


def budget(source_bytes: int, target_bytes: int, parameters: int) -> dict[str, object]:
    if min(source_bytes, target_bytes, parameters) <= 0:
        raise ValueError("source, target and parameters must be positive")
    return {
        "source": _format_bytes(source_bytes),
        "target": _format_bytes(target_bytes),
        "saved": _format_bytes(max(source_bytes - target_bytes, 0)),
        "target_fraction_of_source": target_bytes / source_bytes,
        "required_reduction": 1 - target_bytes / source_bytes,
        "source_bits_per_parameter": source_bytes * 8 / parameters,
        "target_bits_per_parameter": target_bytes * 8 / parameters,
        "q6_k_raw_bits_per_value": Q6_K_BYTES * 8 / Q6_K_VALUES,
        "q6_k_side_bits_per_value": Q6_K_SIDE_BYTES * 8 / Q6_K_VALUES,
        "q6_k_packed_code_bits_per_value": (Q6_K_BYTES - Q6_K_SIDE_BYTES) * 8 / Q6_K_VALUES,
    }


def _stats_for_codes(codes: list[int], blocks: int, side_bytes: list[int]) -> dict[str, object]:
    code_counts = Counter(codes)
    residual = modular_residual(codes)
    return _stats_from_counts(code_counts, len(codes), Counter(residual),
                              Counter(side_bytes), blocks)


def _stats_from_counts(code_counts: Counter[int], values: int,
                       residual_counts: Counter[int], side_counts: Counter[int],
                       blocks: int) -> dict[str, object]:
    code_entropy = _entropy_counts(code_counts)
    residual_entropy = _entropy_counts(residual_counts)
    side_entropy = _entropy_counts(side_counts)
    # Lower-bound estimate only: code symbols plus independent side-byte model.
    estimated_bits = code_entropy + side_entropy * Q6_K_SIDE_BYTES / Q6_K_VALUES
    return {
        "values": values,
        "blocks": blocks,
        "raw_q6_bits_per_weight": Q6_K_BYTES * 8 / Q6_K_VALUES,
        "code_symbol_entropy_bits": code_entropy,
        "previous_code_residual_entropy_bits": residual_entropy,
        "side_byte_entropy_bits": side_entropy,
        "estimated_structural_lower_bound_bits_per_weight": estimated_bits,
        "note": "lower bound; excludes codec tables, indexes, alignment, decoder buffers and exact block metadata",
    }


def analyze_synthetic(rows: int, cols: int, seed: int) -> dict[str, object]:
    # Deterministic linear-congruential generator keeps this dependency-free.
    state = seed & 0xFFFFFFFF
    codes: list[int] = []
    side: list[int] = []
    blocks = (rows * cols) // Q6_K_VALUES
    for block_index in range(blocks):
        block_codes: list[int] = []
        for _ in range(Q6_K_VALUES):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            block_codes.append((state >> 26) & 0x3F)
        # A structured code stream is useful as a positive control. It is not
        # presented as a model measurement.
        if block_index % 2 == 0:
            block_codes = [(index // 16 + block_index) % 8 + 28
                           for index in range(Q6_K_VALUES)]
        codes.extend(block_codes)
        side.extend([(block_index * 7 + i) & 0xFF for i in range(Q6_K_SIDE_BYTES)])
    result = _stats_for_codes(codes, blocks, side)
    result["input"] = {"kind": "synthetic", "rows": rows, "cols": cols, "seed": seed}
    return result


def _read_exact(file: BinaryIO, size: int) -> bytes:
    value = file.read(size)
    if len(value) != size:
        raise ValueError("GGUF is truncated")
    return value


def _u32(file: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(file, 4))[0]


def _u64(file: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(file, 8))[0]


def _string(file: BinaryIO) -> str:
    size = _u64(file)
    if size > 1 << 20:
        raise ValueError("GGUF string exceeds safety limit")
    return _read_exact(file, size).decode("utf-8")


def _skip_value(file: BinaryIO, value_type: int, depth: int = 0) -> None:
    if depth > 16:
        raise ValueError("GGUF array nesting is too deep")
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if value_type in sizes:
        _read_exact(file, sizes[value_type])
    elif value_type == 8:
        _string(file)
    elif value_type == 9:
        item_type = _u32(file)
        count = _u64(file)
        if count > 10_000_000:
            raise ValueError("GGUF array exceeds safety limit")
        for _ in range(count):
            _skip_value(file, item_type, depth + 1)
    else:
        raise ValueError(f"unknown GGUF metadata type: {value_type}")


def _metadata(file: BinaryIO, count: int) -> dict[str, object]:
    values: dict[str, object] = {}
    for _ in range(count):
        key = _string(file)
        value_type = _u32(file)
        if key == "general.alignment" and value_type in (4, 10):
            values[key] = _u32(file) if value_type == 4 else _u64(file)
        else:
            _skip_value(file, value_type)
    return values


def _tensor_byte_size(dimensions: list[int], type_code: int) -> int | None:
    elements = math.prod(dimensions)
    formats = {0: (4, 1), 1: (2, 1), 14: (210, 256)}
    item_bytes = formats.get(type_code)
    if item_bytes is None:
        return None
    size, block = item_bytes
    if elements % block:
        raise ValueError(f"tensor dimensions are not aligned for type {type_code}")
    return elements // block * size


def analyze_gguf(path: Path) -> dict[str, object]:
    file_size = path.stat().st_size
    with path.open("rb") as file:
        if _read_exact(file, 4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = _u32(file)
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count = _u64(file)
        metadata_count = _u64(file)
        metadata = _metadata(file, metadata_count)
        tensors: list[dict[str, object]] = []
        for _ in range(tensor_count):
            name = _string(file)
            dimensions_count = _u32(file)
            if dimensions_count > 4:
                raise ValueError(f"tensor {name} has too many dimensions")
            dimensions = [_u64(file) for _ in range(dimensions_count)]
            type_code = _u32(file)
            offset = _u64(file)
            tensors.append({"name": name, "dimensions": dimensions,
                            "type_code": type_code, "offset": offset})
        alignment = int(metadata.get("general.alignment", GGUF_ALIGNMENT))
        data_offset = (file.tell() + alignment - 1) // alignment * alignment
        if data_offset > file_size:
            raise ValueError("GGUF is truncated before tensor data")
        data_size = file_size - data_offset
        offsets = [int(t["offset"]) for t in tensors]
        if len(offsets) != len(set(offsets)):
            raise ValueError("GGUF contains duplicate tensor offsets")
        q6_values = 0
        q6_blocks = 0
        q6_code_counts: Counter[int] = Counter()
        q6_residual_counts: Counter[int] = Counter()
        q6_side_counts: Counter[int] = Counter()
        previous_code: int | None = None
        for index, tensor in enumerate(tensors):
            offset = int(tensor["offset"])
            if offset >= data_size:
                raise ValueError(f"tensor offset is outside file: {tensor['name']}")
            following = [other for other in offsets if other > offset]
            stored_size = (min(following) if following else data_size) - offset
            expected = _tensor_byte_size(list(tensor["dimensions"]), int(tensor["type_code"]))
            if expected is not None and expected > stored_size:
                raise ValueError(f"tensor exceeds file space: {tensor['name']}")
            tensor["stored_size"] = stored_size
            tensor["expected_bytes"] = expected
            if int(tensor["type_code"]) != Q6_K_TYPE:
                continue
            elements = math.prod(tensor["dimensions"])
            if expected is None or expected % Q6_K_BYTES:
                raise ValueError(f"invalid Q6_K tensor size: {tensor['name']}")
            file.seek(data_offset + offset)
            for _ in range(expected // Q6_K_BYTES):
                block = _read_exact(file, Q6_K_BYTES)
                codes = q6_k_codes(block)
                q6_code_counts.update(codes)
                for code in codes:
                    if previous_code is not None:
                        q6_residual_counts[((code - previous_code + 32) % 64) - 32] += 1
                    previous_code = code
                q6_side_counts.update(block[192:210])
            q6_values += elements
            q6_blocks += expected // Q6_K_BYTES
        stats = _stats_from_counts(q6_code_counts, q6_values,
                                   q6_residual_counts, q6_side_counts, q6_blocks)
        return {
            "input": {"kind": "gguf", "path": str(path), "file_bytes": file_size},
            "header": {"version": version, "tensor_count": tensor_count,
                       "metadata_count": metadata_count, "data_offset": data_offset,
                       "alignment": alignment},
            "tensors": tensors,
            "q6_k": stats,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    budget_parser = subparsers.add_parser("budget")
    budget_parser.add_argument("--source-bytes", type=int, required=True)
    budget_parser.add_argument("--target-bytes", type=int, required=True)
    budget_parser.add_argument("--parameters", type=int, required=True)
    synthetic_parser = subparsers.add_parser("synthetic")
    synthetic_parser.add_argument("--rows", type=int, default=256)
    synthetic_parser.add_argument("--cols", type=int, default=256)
    synthetic_parser.add_argument("--seed", type=int, default=7)
    gguf_parser = subparsers.add_parser("gguf")
    gguf_parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "budget":
            result = budget(args.source_bytes, args.target_bytes, args.parameters)
        elif args.command == "synthetic":
            if args.rows <= 0 or args.cols <= 0 or (args.rows * args.cols) % Q6_K_VALUES:
                raise ValueError("rows * cols must be a positive multiple of 256")
            result = analyze_synthetic(args.rows, args.cols, args.seed)
        else:
            result = analyze_gguf(args.path)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
