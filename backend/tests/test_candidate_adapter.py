import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from strategy_candidate_adapter import unwrap_candidate


class AdapterTests(unittest.TestCase):
    def test_unwrap_is_lossless(self):
        original = {"params": {"window": 40}, "rationale": "existing model explanation"}
        self.assertEqual(unwrap_candidate(original, {"window"}), {"window": 40})
        self.assertIn("rationale", original)

    def test_flat_unchanged(self):
        self.assertEqual(unwrap_candidate({"window": 20}, {"window"}), {"window": 20})

    def test_no_silent_default_for_unknown_fields(self):
        for item in ({}, {"explanation": "none"}, {"params": {}, "rationale": "none"},
                     {"params": {"window": 20}, "window": 40}):
            with self.assertRaises(ValueError):
                unwrap_candidate(item, {"window"})


if __name__ == "__main__":
    unittest.main()
