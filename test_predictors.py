import unittest

import numpy as np

import analyze
import predictors


def random_block(rng: np.random.Generator) -> bytes:
    return rng.integers(0, 256, predictors.Q6_K_BYTES, dtype=np.uint8).tobytes()


class DecodeTests(unittest.TestCase):
    def test_vectorized_decode_matches_scalar_extractor(self):
        rng = np.random.default_rng(42)
        raw = np.stack([np.frombuffer(random_block(rng), np.uint8)
                        for _ in range(8)])
        vectorized = predictors.decode_codes(raw)
        for i in range(raw.shape[0]):
            scalar = analyze.q6_k_codes(raw[i].tobytes())
            self.assertEqual(vectorized[i].tolist(), scalar)


class ExactnessTests(unittest.TestCase):
    """Every predictor must reconstruct codes bit-exactly: w = (pred + e) mod 64."""

    def test_modular_residual_roundtrip(self):
        rng = np.random.default_rng(7)
        codes = rng.integers(0, 64, (4, 512), dtype=np.int16)
        pred = rng.integers(0, 64, (4, 512), dtype=np.int16)
        e = predictors.modular_residual(codes, pred)
        self.assertTrue((e >= -32).all() and (e <= 31).all())
        rebuilt = (pred + e) % 64
        np.testing.assert_array_equal(rebuilt, codes)

    def test_zigzag_is_bijective(self):
        e = np.arange(-32, 32, dtype=np.int32)
        u = predictors.zigzag(e)
        self.assertEqual(len(set(u.tolist())), 64)
        back = np.where(u % 2 == 0, u // 2, -(u.astype(np.int64) + 1) // 2)
        np.testing.assert_array_equal(back, e)

    def test_rice_cost_matches_manual_encoding(self):
        # Rice code with parameter k: unary(q) + k remainder bits,
        # where q = u >> k, so cost = q + 1 + k bits per symbol.
        residual = np.array([[0, -1, 1, -2, 5, 0, 0, -32]], dtype=np.int16)
        u = predictors.zigzag(residual)
        expected = min(
            int((u >> k).sum() + u.size * (k + 1))
            for k in range(predictors.MAX_RICE_K)
        )
        self.assertEqual(predictors.rice_cost_per_block(residual)[0], expected)


class CompetitionTests(unittest.TestCase):
    def test_smooth_data_beats_raw_and_random_data_falls_back_to_raw(self):
        rng = np.random.default_rng(3)
        acc = predictors.TensorAccumulator(row_len=256)
        # Smooth rows: neighbor predictors should win and beat 6 bits/weight.
        smooth = (np.arange(256) // 16 + 28).astype(np.int16) % 64
        raw = encode_codes_to_blocks(np.tile(smooth, (16, 1)))
        acc.consume(raw)
        summary = acc.summary()
        self.assertLess(summary["code_bits_per_weight"], 6.0)
        self.assertEqual(summary["predictor_wins"]["raw"], 0)
        # Uniform random codes: raw (6 bits) must cap the cost.
        acc2 = predictors.TensorAccumulator(row_len=256)
        noise = rng.integers(0, 64, (16, 256), dtype=np.int16)
        acc2.consume(encode_codes_to_blocks(noise))
        s2 = acc2.summary()
        self.assertLessEqual(s2["code_bits_per_weight"], 6.0 + 1e-9)

    def test_side_data_costs_are_counted(self):
        acc = predictors.TensorAccumulator(row_len=256)
        acc.consume(encode_codes_to_blocks(np.zeros((4, 256), np.int16)))
        summary = acc.summary()
        self.assertGreater(summary["side_bits_per_weight"], 0.0)
        self.assertEqual(summary["values"], 4 * 256)


def encode_codes_to_blocks(codes: np.ndarray) -> np.ndarray:
    """Inverse of decode_codes for tests: pack (rows, 256) codes into
    (rows, 210) Q6_K blocks with zeroed scales."""
    rows = codes.shape[0]
    out = np.zeros((rows, predictors.Q6_K_BYTES), np.uint8)
    c = codes.astype(np.uint8)
    for low_offset, high_offset, base in ((0, 0, 0), (64, 32, 128)):
        q1 = c[:, base:base + 32]
        q2 = c[:, base + 32:base + 64]
        q3 = c[:, base + 64:base + 96]
        q4 = c[:, base + 96:base + 128]
        out[:, low_offset:low_offset + 32] = (q1 & 15) | ((q3 & 15) << 4)
        out[:, low_offset + 32:low_offset + 64] = (q2 & 15) | ((q4 & 15) << 4)
        out[:, 128 + high_offset:128 + high_offset + 32] = (
            (q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6))
    return out


class PackerTests(unittest.TestCase):
    def test_packer_roundtrips_through_decoder(self):
        rng = np.random.default_rng(11)
        codes = rng.integers(0, 64, (8, 256), dtype=np.int16)
        raw = encode_codes_to_blocks(codes)
        np.testing.assert_array_equal(predictors.decode_codes(raw), codes)


if __name__ == "__main__":
    unittest.main()
