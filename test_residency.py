import math
import unittest

import residency


class ZipfTests(unittest.TestCase):
    def test_masses_form_a_distribution(self):
        for s in (0.0, 0.5, 1.0, 1.7):
            masses = residency.zipf_masses(128, s)
            self.assertAlmostEqual(sum(masses), 1.0, places=12)
            self.assertEqual(masses, sorted(masses, reverse=True))

    def test_s_zero_is_uniform(self):
        masses = residency.zipf_masses(64, 0.0)
        for p in masses:
            self.assertAlmostEqual(p, 1 / 64)


class CheApproximationTests(unittest.TestCase):
    def test_uniform_hit_rate_equals_cache_fraction(self):
        masses = residency.zipf_masses(128, 0.0)
        # Under uniform popularity, LRU hit rate converges to m/n.
        self.assertAlmostEqual(residency.che_lru_hit(masses, 64), 0.5, places=2)

    def test_hit_rate_is_monotone_in_cache_size(self):
        masses = residency.zipf_masses(128, 1.0)
        hits = [residency.che_lru_hit(masses, m) for m in (0, 16, 64, 128)]
        self.assertEqual(hits[0], 0.0)
        self.assertEqual(hits[-1], 1.0)
        self.assertEqual(hits, sorted(hits))

    def test_skew_improves_hit_rate(self):
        cache = 32
        uniform = residency.che_lru_hit(residency.zipf_masses(128, 0.0), cache)
        skewed = residency.che_lru_hit(residency.zipf_masses(128, 1.2), cache)
        self.assertGreater(skewed, uniform + 0.2)


class ThroughputModelTests(unittest.TestCase):
    def test_ggml_block_sizes_match_the_format(self):
        self.assertEqual(residency.TYPE_BYTES[8], (34, 32))   # Q8_0
        self.assertEqual(residency.TYPE_BYTES[12], (144, 256))  # Q4_K
        self.assertEqual(residency.TYPE_BYTES[13], (176, 256))  # Q5_K

    def test_tokens_per_second_formula(self):
        # 1.486 GB touched, 50% hit, 60 GB/s RAM, 2.5 GB/s SSD.
        touched = 1.486e9
        hit = 0.5
        seconds = touched * hit / 60e9 + touched * (1 - hit) / 2.5e9
        self.assertAlmostEqual(1 / seconds, 3.25, delta=0.05)


if __name__ == "__main__":
    unittest.main()


class Plan40Tests(unittest.TestCase):
    def test_m4_profile_uses_revalidated_cold_ssd_bandwidth(self):
        import plan40
        self.assertEqual(plan40.PROFILES["m4-pro-24gb"]["ssd_gbps"], 4.7)

    def test_union_law_limits(self):
        import plan40
        # 1 token activates exactly top_k experts; infinity saturates at n.
        self.assertAlmostEqual(plan40.union_experts(1), plan40.TOP_K)
        self.assertAlmostEqual(plan40.union_experts(10_000), plan40.N_EXPERT,
                               places=3)
        # Sublinear: union of 4 tokens < 4x the experts of one.
        self.assertLess(plan40.union_experts(4), 4 * plan40.TOP_K)

    def test_speculative_tau_bounds(self):
        # tau = (1 - a^(g+1)) / (1 - a) must lie in [1, g+1].
        for a in (0.1, 0.5, 0.75, 0.95):
            for g in (1, 4, 8):
                tau = (1 - a ** (g + 1)) / (1 - a)
                self.assertGreaterEqual(tau, 1.0)
                self.assertLessEqual(tau, g + 1)

    def test_overlap_step_never_beats_both_bounds(self):
        import plan40
        p = {"ram_gbps": 60.0, "ssd_gbps": 6.0}
        t = plan40.step_seconds(4, hit=0.86, ram_gbps=60, ssd_gbps=6, sync_ms=0)
        expert_bytes = plan40.union_experts(4) * plan40.SLICE * plan40.LAYERS
        self.assertGreaterEqual(t, (plan40.DENSE_READ + expert_bytes) / 60e9)
        self.assertGreaterEqual(t, expert_bytes * 0.14 / 6e9)
