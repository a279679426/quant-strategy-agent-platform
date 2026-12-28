import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import run_research_budgeted as runner
from research_call_budget import BudgetBlocked


class TransportTests(unittest.TestCase):
    def test_transient_error_keeps_diagnostics_and_grants_only_one_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = {"RESEARCH_BUDGET_DB": str(root / "budget.db"), "RESEARCH_ADDITIONAL_TOKENS": "30000"}
            response = SimpleNamespace(status_code=550, json=lambda: {},
                                       headers={"server": "test-gateway", "content-type": "text/html"},
                                       text="temporary upstream error")
            with patch.dict(os.environ, env), \
                 patch.multiple(runner.experiment, OUT=root, TASK_DIR=root / "task"), \
                 patch.object(runner, "ORIGINAL_POST", return_value=response) as post, \
                 patch.object(runner.time, "sleep") as sleep:
                body = {"messages": [], "max_tokens": 8192}
                runner.guarded_post("test", json=body)
                self.assertEqual(runner.budget().snapshot()["halted"], "")
                runner.guarded_post("test", json=body)
                self.assertTrue(runner.budget().snapshot()["halted"])
                with self.assertRaises(BudgetBlocked):
                    runner.guarded_post("test", json=body)
                self.assertEqual(post.call_count, 2)
                self.assertEqual(sleep.call_count, 1)
                saved = runner.experiment.read(next((root / "budget_http").glob("*.json")))
                self.assertEqual(saved["response_headers"]["server"], "test-gateway")
                self.assertEqual(saved["error_text_excerpt"], "temporary upstream error")

    def test_live_call_preserves_configuration_and_resumes_without_paid_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok":true}'}}],
                       "usage": {"total_tokens": 120}}
            response = SimpleNamespace(status_code=200, json=lambda: payload, raise_for_status=lambda: None)
            env = {"RESEARCH_BUDGET_DB": str(root / "budget.db"), "RESEARCH_ADDITIONAL_TOKENS": "30000"}
            with patch.dict(os.environ, env), \
                 patch.multiple(runner.experiment, OUT=root, TASK_DIR=root / "task", MODE="full", PROTOCOL={"fingerprint": "fixture"}), \
                 patch.object(runner.experiment.core, "research_llm", SimpleNamespace(model="test-model", base_url="https://example.invalid", api_key="test-only")), \
                 patch.object(runner, "ORIGINAL_POST", return_value=response) as post, \
                 patch.object(runner.experiment.requests, "post", runner.guarded_post):
                first = runner.guarded_live_call("optimizer", "unchanged prompt", "unchanged role")
                second = runner.guarded_live_call("optimizer", "unchanged prompt", "unchanged role")
                self.assertEqual(first, second)
                self.assertEqual(post.call_count, 1)
                body = post.call_args.kwargs["json"]
                self.assertEqual(body["max_tokens"], 8192)
                self.assertEqual(body["temperature"], .2)
                self.assertEqual(body["messages"][1]["content"], "unchanged prompt")
                self.assertEqual(runner.budget().snapshot()["charged_or_reserved_tokens"], 120)

    def test_billing_failure_stops_other_task_admission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            env = {"RESEARCH_BUDGET_DB": str(root / "budget.db"), "RESEARCH_ADDITIONAL_TOKENS": "30000"}
            response = SimpleNamespace(status_code=402, json=lambda: {"error": "insufficient balance"})
            with patch.dict(os.environ, env), \
                 patch.multiple(runner.experiment, OUT=root, TASK_DIR=root / "task"), \
                 patch.object(runner, "ORIGINAL_POST", return_value=response) as post:
                runner.guarded_post("test", json={"messages": [], "max_tokens": 8192})
                with self.assertRaises(BudgetBlocked):
                    runner.guarded_post("test", json={"messages": ["different"], "max_tokens": 8192})
                self.assertEqual(post.call_count, 1)


if __name__ == "__main__":
    unittest.main()
