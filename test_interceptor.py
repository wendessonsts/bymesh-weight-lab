import io
import math
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

import interceptor
import residency


def build_tiny_moe_gguf(path: Path, layers=2, n_expert=4, rows=256, cols=256,
                        seed=5) -> dict:
    """Minimal GGUF with per-layer ffn_up_exps Q6_K tensors plus one dense
    f32 tensor, returning the raw expert payloads for bit-exact checks."""
    rng = np.random.default_rng(seed)
    tensors = []
    payloads = []
    expected = {}
    offset = 0

    def add(name, dims, type_code, payload):
        nonlocal offset
        tensors.append((name, dims, type_code, offset))
        payloads.append(payload)
        offset += len(payload)

    dense = rng.standard_normal(64).astype(np.float32).tobytes()
    add("token_embd.weight", [64], 0, dense)
    blocks_per_expert = rows * cols // 256
    for layer in range(layers):
        payload = rng.integers(0, 256, blocks_per_expert * 210 * n_expert,
                               dtype=np.uint8).tobytes()
        add(f"blk.{layer}.ffn_up_exps.weight", [cols, rows, n_expert], 14, payload)
        per_expert = blocks_per_expert * 210
        for e in range(n_expert):
            expected[(layer, e)] = payload[e * per_expert:(e + 1) * per_expert]

    buffer = io.BytesIO()
    buffer.write(b"GGUF")
    buffer.write(struct.pack("<I", 3))
    buffer.write(struct.pack("<Q", len(tensors)))
    buffer.write(struct.pack("<Q", 0))
    for name, dims, type_code, toffset in tensors:
        encoded = name.encode()
        buffer.write(struct.pack("<Q", len(encoded)))
        buffer.write(encoded)
        buffer.write(struct.pack("<I", len(dims)))
        for d in dims:
            buffer.write(struct.pack("<Q", d))
        buffer.write(struct.pack("<I", type_code))
        buffer.write(struct.pack("<Q", toffset))
    padding = (-buffer.tell()) % 32
    buffer.write(b"\0" * padding)
    for payload in payloads:
        buffer.write(payload)
    path.write_bytes(buffer.getvalue())
    return expected


class ExpertMapTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "tiny.gguf"
        self.expected = build_tiny_moe_gguf(self.path)

    def tearDown(self):
        self.dir.cleanup()

    def test_slices_tile_each_tensor_exactly(self):
        info = residency.expert_map(self.path)
        self.assertEqual(info["n_layers"], 2)
        self.assertEqual(info["n_expert"], 4)
        spans = sorted((off, size) for slices in info["slices"].values()
                       for off, size in slices)
        # Contiguous, no gaps and no overlaps inside the expert region.
        for (a_off, a_size), (b_off, _) in zip(spans, spans[1:]):
            self.assertEqual(a_off + a_size, b_off)
        total = sum(size for _, size in spans)
        self.assertEqual(total, info["expert_bytes"])

    def test_cache_reads_are_bit_exact(self):
        info = residency.expert_map(self.path)
        with self.path.open("rb") as file:
            cache = interceptor.ExpertCache(file.fileno(), info["slices"],
                                            budget_bytes=1 << 30)
            for key, payload in self.expected.items():
                cache.access(key)
                maps, size = cache.resident[key]
                self.assertEqual(size, len(payload))
                got = b"".join(
                    bytes(mm)[span_off % interceptor.PAGE:
                              span_off % interceptor.PAGE + span_size]
                    for mm, (span_off, span_size)
                    in zip(maps, info["slices"][key]))
                self.assertEqual(got, payload)
            cache.close()

    def test_lru_budget_is_enforced_by_eviction(self):
        info = residency.expert_map(self.path)
        slice_bytes = info["slice_bytes"]
        with self.path.open("rb") as file:
            cache = interceptor.ExpertCache(file.fileno(), info["slices"],
                                            budget_bytes=2 * slice_bytes)
            for key in info["slices"]:
                cache.access(key)
                self.assertLessEqual(cache.resident_bytes, 2 * slice_bytes)
            self.assertEqual(len(cache.resident), 2)
            # Reaccessing the newest entry is a hit; the oldest was evicted.
            newest = next(reversed(cache.resident))
            hits_before = cache.hits
            cache.access(newest)
            self.assertEqual(cache.hits, hits_before + 1)
            cache.close()


if __name__ == "__main__":
    unittest.main()
