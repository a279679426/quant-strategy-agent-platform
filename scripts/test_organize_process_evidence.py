"""Unit checks for the offline audit; never invoke the experiment application."""
import copy
import unittest

from organize_process_evidence import candidate_issues, objective, prompt_value, replay, required_fields


class ProcessEvidenceTests(unittest.TestCase):
    def test_joint_context_does_not_require_unprompted_internal_keys(self):
        self.assertEqual(required_fields({"intent": {}, "retrieval": {}, "risk": {}}, "context"), [])
        self.assertTrue(required_fields({"intent": [], "retrieval": {}, "risk": {}}, "context"))

    def test_raw_envelope_is_not_counted_as_flat_success(self):
        issues = candidate_issues({"params": {"top_n": 10}}, {"top_n": [10]}, "momentum")
        self.assertEqual(issues, ["extra_keys", "missing_keys"])

    def test_invalid_numeric_and_window_order(self):
        for bad in (True, "10", float("nan"), float("inf"), 11):
            self.assertIn("not_allowed_numeric_value", candidate_issues({"top_n": bad}, {"top_n": [10]}, "momentum"))
        allowed = {"short_window": [10], "long_window": [10]}
        self.assertIn("invalid_window_order", candidate_issues({"short_window": 10, "long_window": 10}, allowed, "moving_average"))

    def test_weights_checked_before_normalization(self):
        keys = ("quality_weight", "value_weight", "size_weight")
        allowed = {key: [.2, .4, .6] for key in keys}
        self.assertEqual(candidate_issues(dict(zip(keys, [.4, .4, .2])), allowed, "fama_french"), [])
        self.assertIn("weights_not_sum_one", candidate_issues(dict.fromkeys(keys, .4), allowed, "fama_french"))

    def test_prompt_extraction(self):
        call = {"request": {"messages": [{"content": 'text\nallowed_ranges={"x": [1, 2]}\nnext=3'}]}}
        self.assertEqual(prompt_value(call, "allowed_ranges"), {"x": [1, 2]})
        self.assertIsNone(prompt_value(call, "absent"))

    def record(self):
        before = {"return_rate": 10, "sharpe_ratio": 1, "max_drawdown": 10}
        after = {"return_rate": 12, "sharpe_ratio": 1, "max_drawdown": 8}
        return {"base_params": {"x": 1}, "base_metrics": before,
                "candidates": [{"round_id": 1, "params": {"x": 2}, "score": objective(after), "train_metrics": after}],
                "reviews": [{"decision": "accept", "accepted_rank": 1}],
                "selection_audit": [{"decision": "accept", "accepted_rank": 1, "applied": True,
                                     "previous_score": objective(before), "candidate_params": {"x": 2}}],
                "selected_params": {"x": 2}, "selected_metrics": after}

    def test_replay_and_tampering(self):
        record = self.record()
        self.assertEqual(replay(record), ([], 1))
        changed = copy.deepcopy(record)
        changed["selection_audit"][0]["previous_score"] = -100
        self.assertIn("round1:previous_objective_mismatch", replay(changed)[0])
        changed = copy.deepcopy(record)
        changed["selected_params"] = {"x": 3}
        self.assertIn("final_selection_mismatch", replay(changed)[0])

    def test_rejected_candidate_cannot_silently_replace_incumbent(self):
        record = self.record()
        record["reviews"][0] = {"decision": "stop", "accepted_rank": None}
        self.assertIn("final_selection_mismatch", replay(record)[0])


if __name__ == "__main__":
    unittest.main()
