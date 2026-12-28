import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_hs300_formal_experiments as experiment


def metrics(value):
    return {"return_rate": value, "sharpe_ratio": 1.0, "max_drawdown": 5.0}


def candidate(value):
    return experiment.CandidateResult("test_fixture", 1, {"window": value},
                                      metrics(value), experiment.objective_score(metrics(value)))


class CandidateReviewTests(unittest.TestCase):
    def test_no_review_runs_without_calling_model_reviewer(self):
        with patch.object(experiment, "strict_llm_call", return_value={}), \
             patch.object(experiment, "propose_candidates", return_value=([{"window": 20}], {})), \
             patch.object(experiment, "evaluate_candidates", return_value=[candidate(20)]), \
             patch.object(experiment, "review_round") as review:
            state = experiment.run_langgraph_optimization(
                None, "momentum", "test", {"window": 10}, metrics(10), [], mode="no_review")
        review.assert_not_called()
        self.assertEqual(len(state["selection_audit"]), 2)
        self.assertEqual(state["current_params"], {"window": 20})

    def test_single_has_one_context_call_not_three_roles(self):
        with patch.object(experiment, "strict_llm_call", return_value={"intent": {}, "retrieval": {}, "risk": {}}) as call, \
             patch.object(experiment, "propose_candidates", return_value=([{"window": 20}], {})), \
             patch.object(experiment, "evaluate_candidates", return_value=[candidate(20)]), \
             patch.object(experiment, "review_round", return_value={"decision": "accept", "accepted_rank": 1}):
            state = experiment.run_langgraph_optimization(
                None, "momentum", "test", {"window": 10}, metrics(10), [], mode="single")
        self.assertEqual(call.call_count, 1)
        self.assertEqual(state["current_params"], {"window": 20})

    def test_rejection_preserves_incumbent_even_with_higher_scoring_candidate(self):
        params, _, audit = experiment.apply_candidate_review(
            {"window": 10}, metrics(10), [candidate(20)],
            {"decision": "stop", "accepted_rank": None})
        self.assertEqual(params, {"window": 10})
        self.assertFalse(audit["applied"])

    def test_explicit_rank_is_used_instead_of_automatic_best(self):
        params, _, audit = experiment.apply_candidate_review(
            {"window": 10}, metrics(10), [candidate(30), candidate(20)],
            {"decision": "accept", "accepted_rank": 2})
        self.assertEqual(params, {"window": 20})
        self.assertTrue(audit["applied"])

    def test_invalid_rank_fails_instead_of_silent_fallback(self):
        with self.assertRaises(ValueError):
            experiment.apply_candidate_review({"window": 10}, metrics(10), [candidate(20)],
                                              {"decision": "accept", "accepted_rank": 9})

    def test_inferior_candidate_cannot_replace_incumbent(self):
        params, _, audit = experiment.apply_candidate_review(
            {"window": 10}, metrics(10), [candidate(5)],
            {"decision": "accept", "accepted_rank": 1})
        self.assertEqual(params, {"window": 10})
        self.assertFalse(audit["applied"])

    def test_graph_feedback_keeps_state_and_passes_review_to_second_round(self):
        reviews = [
            {"decision": "optimize", "accepted_rank": None, "next_round_focus": "revise"},
            {"decision": "accept", "accepted_rank": 1},
        ]
        with patch.object(experiment, "strict_llm_call", return_value={}), \
             patch.object(experiment, "propose_candidates", return_value=([{"window": 20}], {})) as propose, \
             patch.object(experiment, "evaluate_candidates", return_value=[candidate(20)]), \
             patch.object(experiment, "review_round", side_effect=reviews):
            state = experiment.run_langgraph_optimization(
                None, "momentum", "test", {"window": 10}, metrics(10), [])
        self.assertEqual(propose.call_count, 2)
        self.assertEqual(propose.call_args_list[1].args[2], {"window": 10})
        self.assertEqual(propose.call_args_list[1].kwargs["review"], reviews[0])
        self.assertEqual(state["current_params"], {"window": 20})
        self.assertEqual([a["applied"] for a in state["selection_audit"]], [False, True])


if __name__ == "__main__":
    unittest.main()
