from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from run_robust_selection_experiment import (
    BACKEND_ROOT,
    DATASET_DIR,
    RAW_DIR,
    TABLE_DIR,
    candidate_marker,
    period_score,
    robust_score,
    run_backtest,
)
from app.services.hs300_dataset import HS300DatasetBuilder


WINDOWS = [
    (
        "W1",
        [("C1", "2024-01-01", "2024-03-31"), ("C2", "2024-04-01", "2024-06-30")],
        ("2024-07-01", "2024-12-31"),
    ),
    (
        "W2",
        [("C1", "2024-07-01", "2024-09-30"), ("C2", "2024-10-01", "2024-12-31")],
        ("2025-01-01", "2025-06-30"),
    ),
    (
        "W3",
        [("C1", "2025-01-01", "2025-03-31"), ("C2", "2025-04-01", "2025-06-30")],
        ("2025-07-01", "2025-12-31"),
    ),
    (
        "W4",
        [("C1", "2025-07-01", "2025-09-30"), ("C2", "2025-10-01", "2025-12-31")],
        ("2026-01-01", "2026-06-30"),
    ),
]


def normalized_candidates(response: dict[str, Any], base: dict[str, Any]) -> list[dict[str, Any]]:
    unique = {candidate_marker(base): base}
    for candidate in response.get("candidates", []):
        if isinstance(candidate, dict):
            merged = dict(base)
            merged.update(candidate)
            unique[candidate_marker(merged)] = merged
    return list(unique.values())


def main() -> None:
    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build(
        "2024-01-01", "2026-06-30", force=False
    )
    formal_records = {
        json.loads(path.read_text(encoding="utf-8"))["strategy_id"]: json.loads(
            path.read_text(encoding="utf-8")
        )
        for path in RAW_DIR.glob("formal_*.json")
    }
    rows: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []

    for strategy_id, formal in formal_records.items():
        strategy_name = formal["strategy_name"]
        base_params = formal["base_params"]
        for window_id, calibration_periods, test_period in WINDOWS:
            llm_path = RAW_DIR / f"llm_rolling_{window_id}_{strategy_id}_optimizer_r1.json"
            llm_record = json.loads(llm_path.read_text(encoding="utf-8"))
            candidates = normalized_candidates(llm_record["response"], base_params)
            evaluated = []
            for index, params in enumerate(candidates, start=1):
                print(
                    f"[robust-rolling] {strategy_name} {window_id} candidate "
                    f"{index}/{len(candidates)}",
                    flush=True,
                )
                metrics_by_period = {
                    period_id: run_backtest(dataset, strategy_id, params, start_date, end_date)
                    for period_id, start_date, end_date in calibration_periods
                }
                evaluated.append(
                    {
                        "params": params,
                        "is_base": candidate_marker(params) == candidate_marker(base_params),
                        "metrics_by_period": metrics_by_period,
                        "robust_score": robust_score(list(metrics_by_period.values())),
                    }
                )

            base = next(item for item in evaluated if item["is_base"])
            eligible = [
                item
                for item in evaluated
                if item["robust_score"] > base["robust_score"]
                and min(period_score(value) for value in item["metrics_by_period"].values())
                >= min(period_score(value) for value in base["metrics_by_period"].values())
            ]
            selected = max(eligible, key=lambda item: item["robust_score"], default=base)
            base_test = run_backtest(dataset, strategy_id, base_params, *test_period)
            selected_test = run_backtest(dataset, strategy_id, selected["params"], *test_period)

            rows.append(
                {
                    "window_id": window_id,
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "decision": "accept_candidate" if not selected["is_base"] else "retain_base",
                    "candidate_count_including_base": len(evaluated),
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
                    "selected_params": candidate_marker(selected["params"]),
                }
            )
            for item in evaluated:
                audit.append(
                    {
                        "window_id": window_id,
                        "strategy_id": strategy_id,
                        "strategy_name": strategy_name,
                        "is_base": item["is_base"],
                        "selected": candidate_marker(item["params"])
                        == candidate_marker(selected["params"]),
                        "robust_score": item["robust_score"],
                        "params": candidate_marker(item["params"]),
                    }
                )

    result = pd.DataFrame(rows).sort_values(["strategy_id", "window_id"])
    audit_frame = pd.DataFrame(audit).sort_values(["strategy_id", "window_id", "is_base"])
    result.to_csv(TABLE_DIR / "robust_rolling_results.csv", index=False)
    audit_frame.to_csv(TABLE_DIR / "robust_rolling_audit.csv", index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
