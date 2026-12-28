from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.core.config import settings

try:
    import backtrader as bt
except Exception:  # pragma: no cover - optional dependency fallback
    bt = None


def _nav_metrics(nav: pd.Series, baseline_nav: pd.Series) -> dict:
    if nav.empty or baseline_nav.empty or not np.isfinite(nav).all():
        raise ValueError("NAV series must be nonempty and finite")
    wealth = nav + 1
    if (wealth <= 0).any():
        raise ValueError("Nonpositive portfolio wealth cannot be scored as a valid backtest")
    daily = wealth.pct_change().replace([np.inf, -np.inf], 0.0).fillna(0.0)
    daily.iloc[0] = wealth.iloc[0] - 1.0
    return_rate = float(nav.iloc[-1] * 100)
    baseline_return = float(baseline_nav.iloc[-1] * 100)
    excess_return = return_rate - baseline_return
    peak = wealth.cummax().clip(lower=1.0)
    drawdown = (peak - wealth) / peak.replace(0, np.nan)
    max_drawdown = float(drawdown.fillna(0.0).max() * 100)
    sharpe = float((daily.mean() / daily.std()) * math.sqrt(252)) if daily.std() > 1e-9 else 0.0
    win_rate = float((daily > 0).sum() / max(len(daily), 1) * 100)
    profit = daily[daily > 0].sum()
    loss = abs(daily[daily < 0].sum())
    profit_loss_ratio = float(profit / loss) if loss > 1e-9 else 0.0
    return {
        "return_rate": round(return_rate, 2),
        "baseline_return_rate": round(baseline_return, 2),
        "excess_return_rate": round(excess_return, 2),
        "max_drawdown": round(max_drawdown, 2),
        "sharpe_ratio": round(sharpe, 2),
        "win_rate": round(win_rate, 2),
        "profit_loss_ratio": round(profit_loss_ratio, 2),
    }


def _clamp(value, lower, upper):
    return max(lower, min(value, upper))


def _sanitize_strategy_params(strategy_id: str, params: dict, max_bars: int) -> dict:
    safe = dict(params or {})
    max_window = max(5, min(int(max_bars) - 2, 120))

    if strategy_id == "moving_average":
        short_window = int(round(float(safe.get("short_window", 5))))
        long_window = int(round(float(safe.get("long_window", 20))))
        short_window = _clamp(short_window, 2, max(3, max_window - 2))
        long_window = _clamp(long_window, short_window + 2, max_window)
        safe["short_window"] = short_window
        safe["long_window"] = long_window
    elif strategy_id == "bollinger":
        safe["window"] = _clamp(int(round(float(safe.get("window", 20)))), 5, max_window)
        safe["num_std"] = round(float(_clamp(float(safe.get("num_std", 2.0)), 0.8, 4.0)), 4)
    elif strategy_id in {"momentum", "four_price"}:
        safe["lookback_window"] = _clamp(int(round(float(safe.get("lookback_window", 20)))), 2, max_window)

    if "top_n" in safe:
        safe["top_n"] = _clamp(int(round(float(safe["top_n"]))), 1, 20)
    if "max_positions" in safe:
        safe["max_positions"] = _clamp(int(round(float(safe["max_positions"]))), 1, 20)
    if "rebalance_interval" in safe:
        safe["rebalance_interval"] = _clamp(int(round(float(safe["rebalance_interval"]))), 1, 60)
    if "max_holding_days" in safe:
        safe["max_holding_days"] = _clamp(int(round(float(safe["max_holding_days"]))), 1, 120)
    if "max_single_weight" in safe:
        safe["max_single_weight"] = round(float(_clamp(float(safe["max_single_weight"]), 0.02, 0.5)), 4)
    if "min_turnover_rate" in safe:
        safe["min_turnover_rate"] = round(float(_clamp(float(safe["min_turnover_rate"]), 0.0, 20.0)), 4)
    if "stop_loss" in safe:
        safe["stop_loss"] = round(float(_clamp(float(safe["stop_loss"]), 0.01, 0.5)), 4)
    if "take_profit" in safe:
        safe["take_profit"] = round(float(_clamp(float(safe["take_profit"]), 0.02, 1.5)), 4)
    if "market_filter_window" in safe:
        safe["market_filter_window"] = _clamp(
            int(round(float(safe["market_filter_window"]))), 0, max_window
        )
    if "market_filter_buffer" in safe:
        safe["market_filter_buffer"] = round(
            float(_clamp(float(safe["market_filter_buffer"]), -0.05, 0.05)), 4
        )

    if strategy_id == "fama_french":
        weights = ["quality_weight", "value_weight", "size_weight"]
        total = sum(max(float(safe.get(key, 0.0)), 0.0) for key in weights)
        if total <= 1e-9:
            safe.update({"quality_weight": 0.4, "value_weight": 0.35, "size_weight": 0.25})
        else:
            for key in weights:
                safe[key] = round(max(float(safe.get(key, 0.0)), 0.0) / total, 4)
    return safe


if bt is not None:

    class InstitutionalPandasData(bt.feeds.PandasData):
        lines = ("turnover_rate", "total_market_value", "book_to_market", "profitability", "active_member")
        params = (
            ("datetime", None),
            ("open", "open"),
            ("high", "high"),
            ("low", "low"),
            ("close", "close"),
            ("volume", "volume"),
            ("openinterest", None),
            ("turnover_rate", "turnover_rate"),
            ("total_market_value", "total_market_value"),
            ("book_to_market", "book_to_market"),
            ("profitability", "profitability"),
            ("active_member", "active_member"),
        )


    class InstitutionalResearchStrategy(bt.Strategy):
        params = dict(strategy_id="moving_average", strategy_params=None, trade_start=None)

        def __init__(self):
            self.strategy_params = dict(self.p.strategy_params or {})
            self.bar_count = 0
            self.nav_records: list[dict] = []
            self.indicators: dict[str, dict] = {}
            self.last_selection: list[str] = []
            self.holding_days: dict[str, int] = {}
            self.pending_orders = {}
            market_filter_window = int(self.strategy_params.get("market_filter_window", 0))
            self.market_filter = (
                bt.indicators.SimpleMovingAverage(self.datas[0].close, period=market_filter_window)
                if market_filter_window >= 2
                else None
            )
            for data in self.datas:
                indicators: dict[str, object] = {}
                if self.p.strategy_id == "moving_average":
                    indicators["short_ma"] = bt.indicators.SimpleMovingAverage(
                        data.close, period=int(self.strategy_params.get("short_window", 5))
                    )
                    indicators["long_ma"] = bt.indicators.SimpleMovingAverage(
                        data.close, period=int(self.strategy_params.get("long_window", 20))
                    )
                elif self.p.strategy_id == "bollinger":
                    indicators["bb"] = bt.indicators.BollingerBands(
                        data.close,
                        period=int(self.strategy_params.get("window", 20)),
                        devfactor=float(self.strategy_params.get("num_std", 2.0)),
                    )
                self.indicators[data._name] = indicators

        def next(self):
            if self.p.trade_start and self.datas[0].datetime.date(0) < self.p.trade_start:
                return
            self.bar_count += 1
            self._apply_risk_controls()
            market_active = self._market_is_active()
            selection = self._select_datas() if market_active else []
            if not market_active:
                self._rebalance([])
                self.last_selection = []
            elif self._should_rebalance():
                self._rebalance(selection)
                self.last_selection = [data._name for data in selection]
            self._update_holding_days()

            self.nav_records.append(
                {
                    "date": self.datas[0].datetime.date(0).strftime("%Y-%m-%d"),
                    "portfolio_value": float(self.broker.getvalue()),
                    "cash": float(self.broker.getcash()),
                    "positions": ",".join(self.last_selection),
                }
            )

        def prenext(self):
            # A dynamic index universe contains securities with different listing histories.
            self.next()

        def nextstart(self):
            self.next()

        def _should_rebalance(self) -> bool:
            interval = int(self.strategy_params.get("rebalance_interval", 1))
            return self.bar_count == 1 or self.bar_count % max(interval, 1) == 0

        def _market_is_active(self) -> bool:
            if self.market_filter is None:
                return True
            window = int(self.strategy_params.get("market_filter_window", 0))
            if len(self.datas[0]) < window or np.isnan(self.market_filter[0]):
                return False
            buffer_ratio = float(self.strategy_params.get("market_filter_buffer", 0.0))
            return float(self.datas[0].close[0]) >= float(self.market_filter[0]) * (1 + buffer_ratio)

        def _rebalance(self, selection: list[bt.feeds.PandasData]) -> None:
            max_positions = int(self.strategy_params.get("max_positions", len(self.datas) or 1))
            chosen = selection[:max_positions]
            max_single_weight = float(self.strategy_params.get("max_single_weight", 0.2))
            target_weight = min(0.95 / max(len(chosen), 1), max_single_weight) if chosen else 0.0
            selected_names = {data._name for data in chosen}
            for data in self.datas:
                if not len(data) or data.datetime.date(0) != self.datas[0].datetime.date(0):
                    continue
                if data._name in selected_names:
                    self._target(data, target_weight)
                elif self.getposition(data).size:
                    self._target(data, 0.0)
                    self.holding_days[data._name] = 0

        def _target(self, data, target):
            # A risk exit and rebalance must never place duplicate orders on one bar.
            pending = self.pending_orders.get(data._name)
            if pending is not None and pending.alive():
                return
            order = self.order_target_percent(data=data, target=target)
            if order is not None:
                self.pending_orders[data._name] = order

        def notify_order(self, order):
            if not order.alive():
                pending = self.pending_orders.get(order.data._name)
                if pending is not None and pending.ref == order.ref:
                    self.pending_orders.pop(order.data._name, None)

        def _select_datas(self) -> list[bt.feeds.PandasData]:
            strategy_id = self.p.strategy_id
            if strategy_id == "moving_average":
                return [
                    data
                    for data in self.datas
                    if self._is_eligible(data)
                    and len(data) >= int(self.strategy_params.get("long_window", 20))
                    and data.turnover_rate[0] >= float(self.strategy_params.get("min_turnover_rate", 0.0))
                    and self.indicators[data._name]["short_ma"][0] > self.indicators[data._name]["long_ma"][0]
                ]
            if strategy_id == "bollinger":
                return [
                    data
                    for data in self.datas
                    if self._is_eligible(data)
                    and len(data) >= int(self.strategy_params.get("window", 20))
                    and data.turnover_rate[0] >= float(self.strategy_params.get("min_turnover_rate", 0.0))
                    and data.close[0] < self.indicators[data._name]["bb"].bot[0]
                ]
            if strategy_id == "four_price":
                return self._select_four_price()
            if strategy_id == "small_cap":
                return self._select_small_cap()
            if strategy_id == "momentum":
                return self._select_momentum()
            if strategy_id == "fama_french":
                return self._select_multi_factor()
            raise ValueError(f"Unsupported strategy_id: {strategy_id}")

        def _is_eligible(self, data) -> bool:
            if not len(data):
                return False
            return (
                data.datetime.date(0) == self.datas[0].datetime.date(0)
                and not np.isnan(data.close[0])
                and data.close[0] > 0
                and data.volume[0] > 0
                and (not hasattr(data, "active_member") or data.active_member[0] >= 0.5)
            )

        def _select_four_price(self) -> list[bt.feeds.PandasData]:
            window = int(self.strategy_params.get("lookback_window", 20))
            buffer_ratio = float(self.strategy_params.get("breakout_buffer", 0.01))
            selected: list[bt.feeds.PandasData] = []
            for data in self.datas:
                if not self._is_eligible(data) or len(data) <= window:
                    continue
                history = list(data.high.get(size=window + 1))
                if len(history) <= window:
                    continue
                previous_high = max(history[:-1])
                if data.close[0] > previous_high * (1 + buffer_ratio):
                    selected.append(data)
            return selected

        def _select_small_cap(self) -> list[bt.feeds.PandasData]:
            top_n = int(self.strategy_params.get("top_n", 10))
            ranking = sorted(
                [
                    data
                    for data in self.datas
                    if self._is_eligible(data)
                    and not np.isnan(data.total_market_value[0])
                    and data.volume[0] > 0
                    and data.turnover_rate[0] >= float(self.strategy_params.get("min_turnover_rate", 0.0))
                ],
                key=lambda data: float(data.total_market_value[0]),
            )
            return ranking[:top_n]

        def _select_momentum(self) -> list[bt.feeds.PandasData]:
            top_n = int(self.strategy_params.get("top_n", 8))
            lookback = int(self.strategy_params.get("lookback_window", 20))
            scored: list[tuple[bt.feeds.PandasData, float]] = []
            for data in self.datas:
                if (
                    not self._is_eligible(data)
                    or len(data) <= lookback
                    or data.close[-lookback] <= 0
                    or data.turnover_rate[0] < float(self.strategy_params.get("min_turnover_rate", 0.0))
                ):
                    continue
                momentum = float(data.close[0] / data.close[-lookback] - 1)
                scored.append((data, momentum))
            scored.sort(key=lambda item: item[1], reverse=True)
            return [item[0] for item in scored[:top_n]]

        def _select_multi_factor(self) -> list[bt.feeds.PandasData]:
            top_n = int(self.strategy_params.get("top_n", 10))
            quality_weight = float(self.strategy_params.get("quality_weight", 0.4))
            value_weight = float(self.strategy_params.get("value_weight", 0.35))
            size_weight = float(self.strategy_params.get("size_weight", 0.25))
            candidates = [
                data
                for data in self.datas
                if self._is_eligible(data)
                and not np.isnan(data.total_market_value[0])
                and not np.isnan(data.book_to_market[0])
                and not np.isnan(data.profitability[0])
                and data.turnover_rate[0] >= float(self.strategy_params.get("min_turnover_rate", 0.0))
            ]
            if not candidates:
                return []

            quality_rank = self._rank_map(candidates, key=lambda data: float(data.profitability[0]), reverse=True)
            value_rank = self._rank_map(candidates, key=lambda data: float(data.book_to_market[0]), reverse=True)
            size_rank = self._rank_map(candidates, key=lambda data: float(data.total_market_value[0]), reverse=False)

            scored = []
            total = max(len(candidates), 1)
            for data in candidates:
                quality_score = 1 - (quality_rank[data._name] - 1) / total
                value_score = 1 - (value_rank[data._name] - 1) / total
                size_score = 1 - (size_rank[data._name] - 1) / total
                score = quality_weight * quality_score + value_weight * value_score + size_weight * size_score
                scored.append((data, score))
            scored.sort(key=lambda item: item[1], reverse=True)
            return [item[0] for item in scored[:top_n]]

        @staticmethod
        def _rank_map(datas: list[bt.feeds.PandasData], key, reverse: bool) -> dict[str, int]:
            sorted_datas = sorted(datas, key=key, reverse=reverse)
            return {data._name: idx for idx, data in enumerate(sorted_datas, start=1)}

        def _apply_risk_controls(self) -> None:
            stop_loss = float(self.strategy_params.get("stop_loss", 0.08))
            take_profit = float(self.strategy_params.get("take_profit", 0.18))
            max_holding_days = int(self.strategy_params.get("max_holding_days", 20))
            for data in self.datas:
                position = self.getposition(data)
                if not position.size or not position.price:
                    continue
                if data.datetime.date(0) != self.datas[0].datetime.date(0):
                    continue
                if not self._is_eligible(data):
                    self._target(data, 0.0)
                    self.holding_days[data._name] = 0
                    continue
                price_change = float(data.close[0] / position.price - 1)
                held_days = self.holding_days.get(data._name, 0)
                if price_change <= -stop_loss or price_change >= take_profit or held_days >= max_holding_days:
                    self._target(data, 0.0)
                    self.holding_days[data._name] = 0

        def _update_holding_days(self) -> None:
            for data in self.datas:
                position = self.getposition(data)
                if position.size:
                    self.holding_days[data._name] = self.holding_days.get(data._name, 0) + 1
                else:
                    self.holding_days[data._name] = 0


@dataclass
class BacktestEngine:
    stock_df: pd.DataFrame
    baseline_df: pd.DataFrame
    initial_cash: float = settings.backtest_initial_cash
    commission: float = settings.backtest_commission
    slippage: float = settings.backtest_slippage
    evaluation_start: str | None = None
    trade_start: str | None = None

    def _select_universe(self, stock_pool: list[str] | None) -> pd.DataFrame:
        if stock_pool:
            return self.stock_df[self.stock_df["stock_code"].isin(stock_pool)].copy()
        return self.stock_df.copy()

    def run(self, strategy_id: str, params: dict, stock_pool: list[str] | None = None) -> tuple[dict, list[dict]]:
        if bt is None:
            raise RuntimeError("backtrader is not installed")

        df = self._select_universe(stock_pool).sort_values(["stock_code", "date"]).copy()
        if df.empty:
            raise ValueError("No stock data available for the selected universe.")
        max_bars = int(df.groupby("stock_code").size().max())
        safe_params = _sanitize_strategy_params(strategy_id, params, max_bars)

        cerebro = bt.Cerebro(stdstats=False)
        cerebro.broker.setcash(float(self.initial_cash))
        cerebro.broker.setcommission(commission=float(self.commission))
        if hasattr(cerebro.broker, "set_slippage_perc"):
            cerebro.broker.set_slippage_perc(float(self.slippage))

        if "active_member" not in df.columns:
            df["active_member"] = 1
        feed_order = sorted(df["stock_code"].unique())
        clock_df = self.baseline_df[["date"]].copy()
        if "close" in self.baseline_df.columns:
            clock_df["close"] = pd.to_numeric(self.baseline_df["close"], errors="coerce")
        else:
            clock_df["close"] = 1.0 + pd.to_numeric(self.baseline_df["baseline_nav"], errors="coerce")
        for column in ["open", "high", "low"]:
            clock_df[column] = clock_df["close"]
        clock_df["volume"] = 0.0
        clock_df["turnover_rate"] = 0.0
        clock_df["total_market_value"] = np.nan
        clock_df["book_to_market"] = np.nan
        clock_df["profitability"] = np.nan
        clock_df["active_member"] = 0.0
        clock_feed = InstitutionalPandasData(dataname=clock_df.set_index("date"))
        cerebro.adddata(clock_feed, name="__market_clock__")

        for code in feed_order:
            stock_df = df[df["stock_code"] == code]
            data_df = stock_df.copy()
            data_df["date"] = pd.to_datetime(data_df["date"])
            feed = InstitutionalPandasData(dataname=data_df.set_index("date"))
            cerebro.adddata(feed, name=str(code))

        cerebro.addstrategy(
            InstitutionalResearchStrategy, strategy_id=strategy_id, strategy_params=safe_params,
            trade_start=pd.Timestamp(self.trade_start).date() if self.trade_start else None,
        )
        # Dynamic index constituents have unequal history lengths. Event-driven
        # evaluation avoids Backtrader's vectorized SMA edge case on short feeds.
        results = cerebro.run(runonce=False)
        strategy = results[0]

        nav_df = pd.DataFrame(strategy.nav_records)
        if nav_df.empty:
            raise ValueError("Backtrader did not produce nav records.")

        nav_df["date"] = pd.to_datetime(nav_df["date"])
        nav_df["strategy_nav"] = nav_df["portfolio_value"] / float(self.initial_cash) - 1
        merged = nav_df.merge(self.baseline_df[["date", "baseline_nav"]], on="date", how="left")
        merged["baseline_nav"] = merged["baseline_nav"].ffill().fillna(0.0)
        if self.evaluation_start:
            evaluation_start = pd.Timestamp(self.evaluation_start)
            history = merged[merged["date"] < evaluation_start]
            evaluation = merged[merged["date"] >= evaluation_start].copy()
            if evaluation.empty:
                raise ValueError("No NAV records exist on or after evaluation_start.")
            if history.empty:
                strategy_base = 1.0
                prior_baseline = self.baseline_df[self.baseline_df["date"] < evaluation_start]
                baseline_base = 1.0 + float(prior_baseline["baseline_nav"].iloc[-1]) if not prior_baseline.empty else 1.0
            else:
                strategy_base = 1.0 + float(history["strategy_nav"].iloc[-1])
                baseline_base = 1.0 + float(history["baseline_nav"].iloc[-1])
            evaluation["strategy_nav"] = (
                (1.0 + evaluation["strategy_nav"]) / max(strategy_base, 1e-9) - 1.0
            )
            evaluation["baseline_nav"] = (
                (1.0 + evaluation["baseline_nav"]) / max(baseline_base, 1e-9) - 1.0
            )
            merged = evaluation
        merged["excess_nav"] = merged["strategy_nav"] - merged["baseline_nav"]

        metrics = _nav_metrics(merged["strategy_nav"], merged["baseline_nav"])
        series = [
            {
                "date": row.date.strftime("%Y-%m-%d"),
                "strategy_nav": round(float(row.strategy_nav), 8),
                "baseline_nav": round(float(row.baseline_nav), 8),
                "excess_nav": round(float(row.excess_nav), 8),
            }
            for row in merged.itertuples(index=False)
        ]
        return metrics, series
