from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
os.chdir(BACKEND_ROOT)

from app.services.backtest import BacktestEngine  # noqa: E402
from app.services.hs300_dataset import HS300Dataset, HS300DatasetBuilder  # noqa: E402


DATASET_DIR = BACKEND_ROOT / "data" / "hs300_formal_2024_2026"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "hs300-formal-experiments"
RAW_DIR = OUTPUT_DIR / "raw"
TABLE_DIR = OUTPUT_DIR / "tables"
CALIBRATION_PERIODS = [
    ("C1", "2024-01-01", "2024-12-31"),
    ("C2", "2025-01-01", "2025-12-31"),
]
TEST_PERIOD = ("2026-01-01", "2026-06-30")


def period_dataset(
    dataset: HS300Dataset,
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    stock = dataset.stock_data[
        (dataset.stock_data["date"] >= start) & (dataset.stock_data["date"] <= end)
    ].copy()
    baseline = dataset.baseline_data[
        (dataset.baseline_data["date"] >= start) & (dataset.baseline_data["date"] <= end)
    ].copy()
    baseline["baseline_nav"] = baseline["close"] / float(baseline["close"].iloc[0]) - 1
    return stock, baseline


def run_backtest(
    dataset: HS300Dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    stock, baseline = period_dataset(dataset, start_date, end_date)
    metrics, _ = BacktestEngine(stock, baseline).run(strategy_id, params, stock_pool=None)
    return metrics


def period_score(metrics: dict[str, Any]) -> float:
    return (
        float(metrics["return_rate"])
        + 5.0 * float(metrics["sharpe_ratio"])
        - 0.5 * float(metrics["max_drawdown"])
    )


def robust_score(period_metrics: list[dict[str, Any]]) -> float:
    scores = np.array([period_score(metrics) for metrics in period_metrics], dtype=float)
    returns = np.array([float(metrics["return_rate"]) for metrics in period_metrics], dtype=float)
    return round(float(0.5 * scores.min() + 0.5 * scores.mean() - 0.1 * returns.std()), 6)


def candidate_marker(params: dict[str, Any]) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


def main() -> None:
    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build(
        "2024-01-01", "2026-06-30", force=False
    )
    summary_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []

    for formal_path in sorted(RAW_DIR.glob("formal_*.json")):
        record = json.loads(formal_path.read_text(encoding="utf-8"))
        strategy_id = record["strategy_id"]
        strategy_name = record["strategy_name"]
        base_params = record["base_params"]
        unique: dict[str, dict[str, Any]] = {candidate_marker(base_params): base_params}
        for item in record["candidate_results"]:
            unique[candidate_marker(item["params"])] = item["params"]

        evaluated = []
        for index, params in enumerate(unique.values(), start=1):
            print(
                f"[robust] {strategy_name} candidate {index}/{len(unique)}",
                flush=True,
            )
            started = time.perf_counter()
            metrics_by_period = {
                period_id: run_backtest(dataset, strategy_id, params, start_date, end_date)
                for period_id, start_date, end_date in CALIBRATION_PERIODS
            }
            score = robust_score(list(metrics_by_period.values()))
            evaluated.append(
                {
                    "params": params,
                    "is_base": candidate_marker(params) == candidate_marker(base_params),
                    "metrics_by_period": metrics_by_period,
                    "robust_score": score,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            )

        base = next(item for item in evaluated if item["is_base"])
        eligible = [
            item
            for item in evaluated
            if item["robust_score"] > base["robust_score"]
            and min(
                period_score(metrics) for metrics in item["metrics_by_period"].values()
            )
            >= min(period_score(metrics) for metrics in base["metrics_by_period"].values())
        ]
        selected = max(eligible, key=lambda item: item["robust_score"], default=base)
        base_test = run_backtest(dataset, strategy_id, base_params, *TEST_PERIOD)
        selected_test = run_backtest(dataset, strategy_id, selected["params"], *TEST_PERIOD)
        decision = "accept_candidate" if not selected["is_base"] else "retain_base"

        for item in evaluated:
            audit_rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "is_base": item["is_base"],
                    "selected": candidate_marker(item["params"])
                    == candidate_marker(selected["params"]),
                    "robust_score": item["robust_score"],
                    "c1_return": item["metrics_by_period"]["C1"]["return_rate"],
                    "c1_drawdown": item["metrics_by_period"]["C1"]["max_drawdown"],
                    "c1_sharpe": item["metrics_by_period"]["C1"]["sharpe_ratio"],
                    "c2_return": item["metrics_by_period"]["C2"]["return_rate"],
                    "c2_drawdown": item["metrics_by_period"]["C2"]["max_drawdown"],
                    "c2_sharpe": item["metrics_by_period"]["C2"]["sharpe_ratio"],
                    "params": candidate_marker(item["params"]),
                }
            )

        robust_record = {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "protocol": {
                "status": "formal-after-pilot",
                "candidate_source": "real DeepSeek outputs retained from the pilot graph run",
                "calibration_periods": CALIBRATION_PERIODS,
                "untouched_test_period": TEST_PERIOD,
                "selection_rule": (
                    "candidate robust score must exceed the base and its worst-period score "
                    "must be no lower than the base; otherwise retain base"
                ),
                "robust_score": (
                    "0.5*minimum(period objective)+0.5*mean(period objective)"
                    "-0.1*standard_deviation(period return)"
                ),
                "period_objective": "return+5*Sharpe-0.5*max_drawdown",
            },
            "evaluated_candidates": evaluated,
            "decision": decision,
            "base_params": base_params,
            "selected_params": selected["params"],
            "base_test_metrics": base_test,
            "selected_test_metrics": selected_test,
        }
        (RAW_DIR / f"robust_{strategy_id}.json").write_text(
            json.dumps(robust_record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        summary_rows.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "candidate_count_including_base": len(evaluated),
                "decision": decision,
                "base_robust_score": base["robust_score"],
                "selected_robust_score": selected["robust_score"],
                "base_test_return": base_test["return_rate"],
                "selected_test_return": selected_test["return_rate"],
                "test_return_improvement": round(
                    selected_test["return_rate"] - base_test["return_rate"], 2
                ),
                "base_test_drawdown": base_test["max_drawdown"],
                "selected_test_drawdown": selected_test["max_drawdown"],
                "base_test_sharpe": base_test["sharpe_ratio"],
                "selected_test_sharpe": selected_test["sharpe_ratio"],
            }
        )

    summary = pd.DataFrame(summary_rows)
    audit = pd.DataFrame(audit_rows)
    summary.to_csv(TABLE_DIR / "robust_selection_results.csv", index=False)
    audit.to_csv(TABLE_DIR / "robust_candidate_audit.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
