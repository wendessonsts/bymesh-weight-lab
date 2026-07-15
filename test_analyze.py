import importlib.util
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).with_name("analyze.py")
SPEC = importlib.util.spec_from_file_location("bymesh_weight_lab_analyze", MODULE_PATH)
assert SPEC and SPEC.loader
analyze = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyze)


class AnalyzerTests(unittest.TestCase):
    def test_budget_for_reported_model(self):
        result = analyze.budget(25_086_562_304, 15_000_000_000, 30_532_122_624)
        self.assertAlmostEqual(result["target_fraction_of_source"], 0.598
                               , places=2)
        self.assertAlmostEqual(result["source_bits_per_parameter"], 6.574, places=2)
        self.assertAlmostEqual(result["target_bits_per_parameter"], 3.929, places=2)
        self.assertAlmostEqual(result["q6_k_raw_bits_per_value"], 6.5625)

    def test_zero_q6_block_has_256_zero_centered_codes(self):
        codes = analyze.q6_k_codes(bytes(analyze.Q6_K_BYTES))
        self.assertEqual(len(codes), 256)
        self.assertEqual(set(codes), {0})

    def test_modular_residual_wraps_at_q6_boundary(self):
        self.assertEqual(analyze.modular_residual([63, 0, 1]), [1, 1])

    def test_synthetic_analysis_is_exactly_sized(self):
        result = analyze.analyze_synthetic(256, 256, 7)
        self.assertEqual(result["values"], 256 * 256)
        self.assertEqual(result["blocks"], 256)
        self.assertLess(result["estimated_structural_lower_bound_bits_per_weight"],
                         result["raw_q6_bits_per_weight"])

    def test_minimal_gguf_q6_is_read_without_loading_whole_file(self):
        # One Q6_K tensor with one zero block. This exercises the same header
        # shape used by the Rust GGUF reader in the main project.
        data = bytearray()
        data += b"GGUF"
        data += (3).to_bytes(4, "little")
        data += (1).to_bytes(8, "little")
        data += (0).to_bytes(8, "little")
        name = b"blk.0.weight"
        data += len(name).to_bytes(8, "little") + name
        data += (1).to_bytes(4, "little")
        data += (256).to_bytes(8, "little")
        data += (analyze.Q6_K_TYPE).to_bytes(4, "little")
        data += (0).to_bytes(8, "little")
        while len(data) % 32:
            data.append(0)
        data += bytes(analyze.Q6_K_BYTES)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one-block.gguf"
            path.write_bytes(data)
            result = analyze.analyze_gguf(path)
        self.assertEqual(result["q6_k"]["values"], 256)
        self.assertEqual(result["q6_k"]["blocks"], 1)
        self.assertEqual(result["q6_k"]["code_symbol_entropy_bits"], 0.0)


if __name__ == "__main__":
    unittest.main()
