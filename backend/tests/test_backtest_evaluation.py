import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.backtest import BacktestEngine, _nav_metrics


class EvaluationTests(unittest.TestCase):
    def test_first_day_loss_counts_in_drawdown_and_daily_metrics(self):
        result = _nav_metrics(pd.Series([-.10, -.05]), pd.Series([0., 0.]))
        self.assertEqual(result["max_drawdown"], 10.)
        self.assertEqual(result["win_rate"], 50.)

    def test_invalid_wealth_not_clipped(self):
        with self.assertRaises(ValueError):
            _nav_metrics(pd.Series([-.1, -1.1]), pd.Series([0., 0.]))

    def test_warmup_has_no_positions_and_dates_do_not_read_future(self):
        dates = pd.bdate_range("2024-01-01", periods=80)
        prices = np.arange(100., 180.)
        frame = pd.DataFrame({"date": dates, "stock_code": "sh.600000",
                              "open": prices, "close": prices, "high": prices,
                              "low": prices, "volume": 1000000., "turnover_rate": 1.,
                              "total_market_value": 1e9, "book_to_market": .2,
                              "profitability": .05, "active_member": 1})
        baseline = pd.DataFrame({"date": dates, "close": prices,
                                 "baseline_nav": prices / prices[0] - 1.})
        start = str(dates[40].date())
        engine = BacktestEngine(frame, baseline, evaluation_start=start, trade_start=start)
        params = {"short_window": 3, "long_window": 20, "max_positions": 1,
                  "max_single_weight": .5, "rebalance_interval": 5}
        _, series = engine.run("moving_average", params)
        self.assertEqual(len(series), 40)
        self.assertEqual(series[0]["strategy_nav"], 0.)
        self.assertAlmostEqual(series[0]["baseline_nav"], prices[40] / prices[39] - 1, places=7)
        prefix = BacktestEngine(frame.iloc[:60], baseline.iloc[:60],
                               evaluation_start=start, trade_start=start)
        _, short_series = prefix.run("moving_average", params)
        self.assertEqual(short_series, series[:20])


if __name__ == "__main__":
    unittest.main()
