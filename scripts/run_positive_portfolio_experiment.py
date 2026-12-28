from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
os.chdir(BACKEND_ROOT)

from app.services.backtest import BacktestEngine, _nav_metrics  # noqa: E402
from app.services.hs300_dataset import HS300Dataset, HS300DatasetBuilder  # noqa: E402


DATASET_DIR = BACKEND_ROOT / "data" / "hs300_formal_2024_2026"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "hs300-formal-experiments"
RAW_DIR = OUTPUT_DIR / "raw"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "figures"
CACHE_PATH = RAW_DIR / "positive_portfolio_backtest_cache_warmup_v2.json"
CALIBRATION_PERIODS = [
    ("H2_2024", "2024-07-01", "2024-12-31"),
    ("Y2025", "2025-01-01", "2025-12-31"),
]
TEST_PERIOD = ("2026-01-01", "2026-06-30")
MARKET_FILTER_WINDOWS = [0, 20, 60, 120]
INVESTABLE_WEIGHT = 0.90


def marker(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def period_dataset(
    dataset: HS300Dataset, start_date: str, end_date: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    warmup_start = max(dataset.stock_data["date"].min(), start - pd.Timedelta(days=240))
    stocks = dataset.stock_data[
        (dataset.stock_data["date"] >= warmup_start) & (dataset.stock_data["date"] <= end)
    ].copy()
    benchmark = dataset.baseline_data[
        (dataset.baseline_data["date"] >= warmup_start) & (dataset.baseline_data["date"] <= end)
    ].copy()
    benchmark["baseline_nav"] = benchmark["close"] / float(benchmark["close"].iloc[0]) - 1
    return stocks, benchmark


def run_backtest(
    dataset: HS300Dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    stocks, benchmark = period_dataset(dataset, start_date, end_date)
    return BacktestEngine(stocks, benchmark, evaluation_start=start_date).run(
        strategy_id, params, stock_pool=None
    )


def objective(metrics: dict[str, Any]) -> float:
    return (
        float(metrics["return_rate"])
        + 5.0 * float(metrics["sharpe_ratio"])
        - 0.5 * float(metrics["max_drawdown"])
    )


def robust_score(period_metrics: list[dict[str, Any]]) -> float:
    values = np.array([objective(item) for item in period_metrics], dtype=float)
    returns = np.array([float(item["return_rate"]) for item in period_metrics], dtype=float)
    return round(float(0.5 * values.min() + 0.5 * values.mean() - 0.1 * returns.std()), 6)


def load_cache() -> dict[str, dict[str, Any]]:
    if not CACHE_PATH.exists():
        return {}
    value = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


def cached_backtest(
    cache: dict[str, dict[str, Any]],
    dataset: HS300Dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    key = marker(
        {
            "strategy_id": strategy_id,
            "params": params,
            "start_date": start_date,
            "end_date": end_date,
        }
    )
    if key not in cache:
        metrics, series = run_backtest(dataset, strategy_id, params, start_date, end_date)
        cache[key] = {"metrics": metrics, "series": series}
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache[key]


def candidate_pool(formal: dict[str, Any]) -> list[dict[str, Any]]:
    raw_params = [formal["base_params"]] + [item["params"] for item in formal["candidate_results"]]
    candidates: dict[str, dict[str, Any]] = {}
    for params in raw_params:
        for window in MARKET_FILTER_WINDOWS:
            candidate = dict(params)
            candidate["market_filter_window"] = window
            candidate["market_filter_buffer"] = 0.0
            candidates[marker(candidate)] = candidate
    return list(candidates.values())


def candidate_is_eligible(metrics_by_period: dict[str, dict[str, Any]]) -> bool:
    values = list(metrics_by_period.values())
    return (
        all(float(item["return_rate"]) > 0 for item in values)
        and all(float(item["sharpe_ratio"]) > 0 for item in values)
        and max(float(item["max_drawdown"]) for item in values) <= 20.0
        and robust_score(values) > 0
    )


def capped_equal_weights(strategy_ids: list[str]) -> dict[str, float]:
    if not strategy_ids:
        return {}
    return {strategy_id: round(INVESTABLE_WEIGHT / len(strategy_ids), 6) for strategy_id in strategy_ids}


def combine_series(
    benchmark: pd.DataFrame,
    sleeves: dict[str, tuple[float, list[dict[str, Any]]]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    frame = benchmark[["date", "baseline_nav"]].copy().sort_values("date")
    for strategy_id, (weight, series) in sleeves.items():
        sleeve = pd.DataFrame(series)[["date", "strategy_nav"]].copy()
        sleeve["date"] = pd.to_datetime(sleeve["date"])
        sleeve = sleeve.rename(columns={"strategy_nav": f"nav_{strategy_id}"})
        frame = frame.merge(sleeve, on="date", how="left")
        frame[f"nav_{strategy_id}"] = frame[f"nav_{strategy_id}"].ffill().fillna(0.0)
        wealth = 1 + frame[f"nav_{strategy_id}"]
        daily_return = wealth.pct_change()
        daily_return.iloc[0] = wealth.iloc[0] - 1.0
        frame[f"ret_{strategy_id}"] = daily_return.fillna(0.0)
        frame[f"weighted_ret_{strategy_id}"] = weight * frame[f"ret_{strategy_id}"]
    weighted_columns = [column for column in frame.columns if column.startswith("weighted_ret_")]
    frame["portfolio_return"] = frame[weighted_columns].sum(axis=1) if weighted_columns else 0.0
    frame["strategy_nav"] = (1 + frame["portfolio_return"]).cumprod() - 1
    metrics = _nav_metrics(frame["strategy_nav"], frame["baseline_nav"])
    output = [
        {
            "date": row.date.strftime("%Y-%m-%d"),
            "strategy_nav": round(float(row.strategy_nav), 6),
            "baseline_nav": round(float(row.baseline_nav), 6),
        }
        for row in frame.itertuples(index=False)
    ]
    return metrics, output


def evaluation_benchmark(benchmark: pd.DataFrame, start_date: str) -> pd.DataFrame:
    """Rebase the benchmark at the last observable close before evaluation."""
    frame = benchmark.copy().sort_values("date")
    start = pd.Timestamp(start_date)
    anchors = frame.loc[frame["date"] < start, "close"]
    if anchors.empty:
        raise ValueError(f"benchmark warmup is missing before {start_date}")
    anchor_close = float(anchors.iloc[-1])
    frame = frame.loc[frame["date"] >= start].copy()
    frame["baseline_nav"] = frame["close"] / anchor_close - 1
    return frame


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build(
        "2024-01-01", "2026-06-30", force=False
    )
    cache = load_cache()
    strategy_records = []
    selected: dict[str, dict[str, Any]] = {}

    for formal_path in sorted(RAW_DIR.glob("formal_*.json")):
        formal = json.loads(formal_path.read_text(encoding="utf-8"))
        strategy_id = formal["strategy_id"]
        strategy_name = formal["strategy_name"]
        candidates = candidate_pool(formal)
        evaluated = []
        for index, params in enumerate(candidates, start=1):
            print(f"[positive-gate] {strategy_name} {index}/{len(candidates)}", flush=True)
            metrics_by_period = {
                period_id: cached_backtest(
                    cache, dataset, strategy_id, params, start_date, end_date
                )["metrics"]
                for period_id, start_date, end_date in CALIBRATION_PERIODS
            }
            evaluated.append(
                {
                    "params": params,
                    "metrics_by_period": metrics_by_period,
                    "robust_score": robust_score(list(metrics_by_period.values())),
                    "eligible": candidate_is_eligible(metrics_by_period),
                }
            )
        eligible = [item for item in evaluated if item["eligible"]]
        if eligible:
            choice = max(eligible, key=lambda item: item["robust_score"])
            selected[strategy_id] = choice
        else:
            choice = None
        strategy_records.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "candidate_count": len(evaluated),
                "eligible_count": len(eligible),
                "decision": "activate" if choice else "cash",
                "selected_params": None if choice is None else choice["params"],
                "selected_robust_score": None if choice is None else choice["robust_score"],
                "evaluated": evaluated,
            }
        )

    active_ids = sorted(selected)
    weights = capped_equal_weights(active_ids)
    _, benchmark = period_dataset(dataset, *TEST_PERIOD)
    benchmark = evaluation_benchmark(benchmark, TEST_PERIOD[0])
    sleeves: dict[str, tuple[float, list[dict[str, Any]]]] = {}
    test_rows = []
    for strategy_id in active_ids:
        payload = cached_backtest(
            cache,
            dataset,
            strategy_id,
            selected[strategy_id]["params"],
            *TEST_PERIOD,
        )
        sleeves[strategy_id] = (weights[strategy_id], payload["series"])
        test_rows.append(
            {
                "strategy_id": strategy_id,
                "weight": weights[strategy_id],
                **payload["metrics"],
            }
        )
    portfolio_metrics, portfolio_series = combine_series(benchmark, sleeves)
    result = {
        "protocol": {
            "candidate_source": "50 archived real deepseek-v4-pro calls",
            "candidate_generation": "original and two-round LangGraph agent candidates",
            "market_regime_filter": "CSI 300 close not below its causal moving average",
            "indicator_warmup": (
                "up to 240 calendar days before each evaluation period; "
                "warmup observations are excluded from metrics"
            ),
            "benchmark_rebasing": "last observable CSI 300 close before the evaluation period",
            "positive_gate": (
                "positive return and Sharpe in both 2024 and 2025, maximum drawdown <=20%, "
                "positive robust score"
            ),
            "test_period": TEST_PERIOD,
            "test_not_used_for_selection": True,
            "portfolio_weighting": "90% equally allocated to eligible strategy sleeves; 10% cash",
        },
        "data_sha256": dataset.manifest["sha256_core_observations"],
        "active_strategies": active_ids,
        "weights": weights,
        "cash_weight": round(1 - sum(weights.values()), 6),
        "strategy_records": strategy_records,
        "test_strategy_metrics": test_rows,
        "portfolio_metrics": portfolio_metrics,
        "portfolio_series": portfolio_series,
    }
    (RAW_DIR / "positive_portfolio_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(test_rows).to_csv(TABLE_DIR / "positive_portfolio_sleeves.csv", index=False)
    pd.DataFrame([portfolio_metrics]).to_csv(
        TABLE_DIR / "positive_portfolio_metrics.csv", index=False
    )
    pd.DataFrame(portfolio_series).to_csv(
        TABLE_DIR / "positive_portfolio_series.csv", index=False
    )
    print(json.dumps({"active": active_ids, "weights": weights, "metrics": portfolio_metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
