from copy import deepcopy
import unittest

from app.services.strategy_allocator import (
    HierarchicalSelectionConfig,
    choose_candidate,
    select_active_strategies,
)


CONFIG = HierarchicalSelectionConfig(
    recent_period="recent",
    recent_weight=0.8,
    robust_weight=0.2,
    sharpe_weight=4.0,
    drawdown_weight=0.35,
    stability_penalty=0.1,
    min_recent_excess_return=0.0,
    min_recent_sharpe=0.0,
    max_recent_drawdown=25.0,
    active_strategy_count=1,
)


def metrics(excess: float, sharpe: float, drawdown: float) -> dict:
    return {
        "return_rate": excess + 5,
        "baseline_return_rate": 5,
        "excess_return_rate": excess,
        "max_drawdown": drawdown,
        "sharpe_ratio": sharpe,
    }


class StrategyAllocatorTests(unittest.TestCase):
    def test_candidate_must_not_trade_recent_performance_for_backtest_fit(self) -> None:
        base = {"params": {"window": 20}, "metrics_by_period": {"old": metrics(-5, 0.2, 10), "recent": metrics(8, 1.2, 12)}}
        unstable = {"params": {"window": 60}, "metrics_by_period": {"old": metrics(10, 1.5, 8), "recent": metrics(2, 0.8, 8)}}
        selected = choose_candidate([base, unstable], base["params"], CONFIG)
        self.assertEqual(selected["decision"], "retain_base")
        self.assertEqual(selected["params"], base["params"])

    def test_strategy_selection_ignores_test_metrics(self) -> None:
        strategies = [
            {
                "strategy_id": "a",
                "combined_score": 3.0,
                "metrics_by_period": {"recent": metrics(4, 1.0, 8)},
                "test_metrics": metrics(-100, -5, 90),
            },
            {
                "strategy_id": "b",
                "combined_score": 2.0,
                "metrics_by_period": {"recent": metrics(3, 0.8, 9)},
                "test_metrics": metrics(100, 5, 1),
            },
        ]
        original = select_active_strategies(strategies, CONFIG)
        changed = deepcopy(strategies)
        changed[0]["test_metrics"], changed[1]["test_metrics"] = changed[1]["test_metrics"], changed[0]["test_metrics"]
        self.assertEqual([item["strategy_id"] for item in original], ["a"])
        self.assertEqual(
            [item["strategy_id"] for item in select_active_strategies(changed, CONFIG)],
            ["a"],
        )


if __name__ == "__main__":
    unittest.main()
