import unittest

import pandas as pd

from scripts.run_positive_portfolio_experiment import combine_series


class PortfolioCombinationTests(unittest.TestCase):
    def test_first_evaluation_day_return_is_preserved(self) -> None:
        dates = pd.to_datetime(["2026-01-05", "2026-01-06"])
        benchmark = pd.DataFrame({"date": dates, "baseline_nav": [0.01, 0.02]})
        sleeve = [
            {"date": "2026-01-05", "strategy_nav": 0.10},
            {"date": "2026-01-06", "strategy_nav": 0.21},
        ]
        metrics, series = combine_series(benchmark, {"momentum": (1.0, sleeve)})
        self.assertEqual(metrics["return_rate"], 21.0)
        self.assertAlmostEqual(series[0]["strategy_nav"], 0.10)


if __name__ == "__main__":
    unittest.main()
