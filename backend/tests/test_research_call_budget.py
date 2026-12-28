import concurrent.futures
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from research_call_budget import BudgetBlocked, CallBudget, CallCapacityBusy


class BudgetTests(unittest.TestCase):
    def test_http_550_retry_preserves_charge_and_is_bounded(self):
        guard = CallBudget(self.path, 10000)
        first = guard.reserve("request", self.body)
        guard.finish(first, status="http_error", details={"http_status": 550}, halt="HTTP 550: stopped")
        before = guard.snapshot()["charged_or_reserved_tokens"]
        guard.authorize_http_retry(first, "Inspected nonstandard gateway response", release_batch_stop=True)
        self.assertEqual(guard.snapshot()["charged_or_reserved_tokens"], before)
        second = guard.reserve("request", self.body)
        guard.finish(second, status="http_error", details={"http_status": 550})
        with self.assertRaises(BudgetBlocked):
            guard.authorize_http_retry(second, "No third request")

    def test_http_retry_cannot_clear_account_stop(self):
        guard = CallBudget(self.path, 10000)
        first = guard.reserve("request", self.body)
        guard.finish(first, status="http_error", details={"http_status": 550}, halt="HTTP 402: account unavailable")
        with self.assertRaises(BudgetBlocked):
            guard.authorize_http_retry(first, "Do not hide account failure", release_batch_stop=True)

    def test_api_concurrency_limit_does_not_reserve_for_waiters(self):
        guard = CallBudget(self.path, 10000)
        first = guard.reserve("one", self.body, max_inflight=1)
        with self.assertRaises(CallCapacityBusy):
            guard.reserve("two", self.body, max_inflight=1)
        self.assertEqual(guard.snapshot()["http_attempts"], 1)
        guard.finish(first, usage={"total_tokens": 10})
        self.assertIsNotNone(guard.reserve("two", self.body, max_inflight=1))

    def test_inspected_invalid_output_gets_only_one_retry_and_keeps_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard = CallBudget(Path(tmp) / "ledger.db", 5000)
            body = {"messages": [], "max_tokens": 100}
            first = guard.reserve("task", body)
            guard.finish(first, usage={"total_tokens": 90}, status="invalid_output",
                         halt="Model output invalid or truncated; inspect saved response instead of paid retry")
            guard.authorize_invalid_retry(first, "Inspected empty final answer")
            self.assertEqual(guard.snapshot()["charged_or_reserved_tokens"], 90)
            retry = guard.reserve("task", body)
            guard.finish(retry, usage={"total_tokens": 100})
            self.assertEqual(guard.snapshot()["charged_or_reserved_tokens"], 190)
            with self.assertRaises(BudgetBlocked):
                guard.authorize_invalid_retry(first, "Cannot authorize twice")
            with self.assertRaises(BudgetBlocked):
                guard.reserve("task", body)

    def test_uncertain_call_cannot_use_invalid_output_retry(self):
        guard = CallBudget(self.path, 5000)
        first = guard.reserve("task", self.body)
        guard.finish(first, status="uncertain", halt="Transport failure")
        with self.assertRaises(ValueError):
            guard.authorize_invalid_retry(first, "No known response")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "budget.sqlite3"
        self.body = {"messages": [{"role": "user", "content": "test"}], "max_tokens": 100}

    def test_reservation_blocks_parallel_oversubscription(self):
        guard = CallBudget(self.path, 2000)
        def request(index):
            try:
                return guard.reserve(str(index), self.body)
            except BudgetBlocked:
                return None
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            ids = list(pool.map(request, range(3)))
        self.assertEqual(sum(x is not None for x in ids), 1)

    def test_actual_usage_releases_unused_reservation(self):
        guard = CallBudget(self.path, 2000)
        first = guard.reserve("first", self.body)
        guard.finish(first, usage={"total_tokens": 100})
        self.assertIsNotNone(guard.reserve("second", self.body))

    def test_uncertain_request_is_not_retried_or_released(self):
        guard = CallBudget(self.path, 5000)
        first = guard.reserve("first", self.body)
        guard.finish(first, status="uncertain", halt="timeout")
        with self.assertRaises(BudgetBlocked):
            guard.reserve("second", self.body)
        self.assertGreater(guard.snapshot()["charged_or_reserved_tokens"], 100)

    def test_completed_call_cannot_be_silently_repeated(self):
        guard = CallBudget(self.path, 5000)
        first = guard.reserve("first", self.body)
        guard.finish(first, usage={"total_tokens": 100})
        with self.assertRaises(BudgetBlocked):
            guard.reserve("first", self.body)

    def test_independent_repeats_are_not_merged(self):
        guard = CallBudget(self.path, 5000)
        first = guard.reserve("rep1", self.body)
        guard.finish(first, usage={"total_tokens": 100})
        self.assertIsNotNone(guard.reserve("rep2", self.body))

    def test_limit_cannot_reset_on_resume(self):
        CallBudget(self.path, 5000)
        with self.assertRaises(ValueError):
            CallBudget(self.path, 6000)


if __name__ == "__main__":
    unittest.main()
