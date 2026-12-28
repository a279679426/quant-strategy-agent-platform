from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.hs300_dataset import HS300DatasetBuilder  # noqa: E402
from app.services.strategy_allocator import (  # noqa: E402
    choose_candidate,
    parameter_marker,
    select_active_strategies,
)
from run_hierarchical_selector_experiment import (  # noqa: E402
    PROTOCOL_PATH,
    base_with_market_filter,
    digest,
    load_protocol,
)
from run_positive_portfolio_experiment import (  # noqa: E402
    DATASET_DIR,
    RAW_DIR,
    TABLE_DIR,
    combine_series,
    evaluation_benchmark,
    period_dataset,
    run_backtest,
)


ROLLING_PROTOCOL_PATH = PROJECT_ROOT / "docs" / "hs300-formal-experiments" / "hierarchical_rolling_protocol.json"
CACHE_PATH = RAW_DIR / "hierarchical_rolling_cache.json"
RESULT_PATH = RAW_DIR / "hierarchical_rolling_result.json"
PROGRESS_PATH = PROJECT_ROOT / "docs" / "hs300-formal-experiments" / "hierarchical_rolling_progress.json"


def atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_cache() -> dict[str, dict[str, Any]]:
    if not CACHE_PATH.exists():
        return {}
    return json.loads(CACHE_PATH.read_text(encoding="utf-8"))


def cached_backtest(
    cache: dict[str, dict[str, Any]],
    dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    key = parameter_marker(
        {
            "strategy_id": strategy_id,
            "params": params,
            "start_date": start_date,
            "end_date": end_date,
            "warmup": True,
        }
    )
    if key not in cache:
        metrics, series = run_backtest(dataset, strategy_id, params, start_date, end_date)
        cache[key] = {"metrics": metrics, "series": series}
        atomic_json(CACHE_PATH, cache)
    return cache[key]


def normalized_candidates(response: dict[str, Any], base: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = {parameter_marker(base): base}
    for raw in response.get("candidates", []):
        if not isinstance(raw, dict):
            continue
        candidate = dict(base)
        candidate.update(raw)
        candidates[parameter_marker(candidate)] = candidate
    return list(candidates.values())


def combine_test(
    cache: dict[str, dict[str, Any]],
    dataset,
    selections: list[dict[str, Any]],
    test_period: list[str],
) -> dict[str, Any]:
    if not selections:
        return {
            "return_rate": 0.0,
            "baseline_return_rate": 0.0,
            "excess_return_rate": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "win_rate": 0.0,
            "profit_loss_ratio": 0.0,
        }
    weight = 1.0 / len(selections)
    sleeves = {}
    for item in selections:
        payload = cached_backtest(
            cache,
            dataset,
            item["strategy_id"],
            item["params"],
            test_period[0],
            test_period[1],
        )
        sleeves[item["strategy_id"]] = (weight, payload["series"])
    _, benchmark = period_dataset(dataset, test_period[0], test_period[1])
    benchmark = evaluation_benchmark(benchmark, test_period[0])
    metrics, _ = combine_series(benchmark, sleeves)
    return metrics


def main() -> None:
    selector_protocol, base_config = load_protocol()
    rolling_protocol = json.loads(ROLLING_PROTOCOL_PATH.read_text(encoding="utf-8"))
    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build("2024-01-01", "2026-06-30", force=False)
    cache = load_cache()
    formals = {
        record["strategy_id"]: record
        for path in RAW_DIR.glob("formal_*.json")
        for record in [json.loads(path.read_text(encoding="utf-8"))]
    }
    total_candidates = len(rolling_protocol["windows"]) * len(formals) * 4
    completed_candidates = 0
    rows = []
    audits = []

    for window in rolling_protocol["windows"]:
        config = replace(base_config, recent_period="C2")
        selections = []
        base_items = []
        for strategy_id, formal in sorted(formals.items()):
            base = base_with_market_filter(formal["base_params"])
            llm_path = RAW_DIR / f"llm_rolling_{window['candidate_evidence_window']}_{strategy_id}_optimizer_r1.json"
            llm_record = json.loads(llm_path.read_text(encoding="utf-8"))
            candidates = normalized_candidates(llm_record["response"], base)
            evaluated = []
            for params in candidates:
                metrics_by_period = {
                    period_id: cached_backtest(cache, dataset, strategy_id, params, start, end)["metrics"]
                    for period_id, start, end in window["calibration_periods"]
                }
                evaluated.append({"params": params, "metrics_by_period": metrics_by_period})
                completed_candidates += 1
                atomic_json(
                    PROGRESS_PATH,
                    {
                        "completed": completed_candidates,
                        "total": total_candidates,
                        "stage": f"{window['window_id']}:{strategy_id}",
                        "message": "calibration backtests",
                    },
                )
            selection = choose_candidate(evaluated, base, config)
            selection.update(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": formal["strategy_name"],
                    "llm_evidence_file": llm_path.name,
                }
            )
            selections.append(selection)
            base_items.append({"strategy_id": strategy_id, "strategy_name": formal["strategy_name"], "params": base})
            audits.append(
                {
                    "window_id": window["window_id"],
                    "strategy_id": strategy_id,
                    "decision": selection["decision"],
                    "accepted_candidate_count": selection["accepted_candidate_count"],
                    "recent_utility": selection["recent_utility"],
                    "robust_utility": selection["robust_utility"],
                    "combined_score": selection["combined_score"],
                    "selected_params": parameter_marker(selection["params"]),
                    "llm_evidence_file": llm_path.name,
                }
            )

        active = select_active_strategies(selections, config)
        base_metrics = combine_test(cache, dataset, base_items, window["test_period"])
        level_one_metrics = combine_test(cache, dataset, selections, window["test_period"])
        proposed_metrics = combine_test(cache, dataset, active, window["test_period"])
        rows.append(
            {
                "window_id": window["window_id"],
                "test_start": window["test_period"][0],
                "test_end": window["test_period"][1],
                "selected_strategy": active[0]["strategy_id"] if active else "cash",
                "benchmark_return": proposed_metrics["baseline_return_rate"],
                "base_equal_return": base_metrics["return_rate"],
                "level_one_equal_return": level_one_metrics["return_rate"],
                "proposed_return": proposed_metrics["return_rate"],
                "proposed_excess_return": proposed_metrics["excess_return_rate"],
                "proposed_drawdown": proposed_metrics["max_drawdown"],
                "proposed_sharpe": proposed_metrics["sharpe_ratio"],
                "beats_benchmark": proposed_metrics["excess_return_rate"] > 0,
                "beats_base_equal": proposed_metrics["return_rate"] > base_metrics["return_rate"],
            }
        )

    result_frame = pd.DataFrame(rows)
    audit_frame = pd.DataFrame(audits)
    summary = {
        "window_count": len(result_frame),
        "positive_return_windows": int((result_frame["proposed_return"] > 0).sum()),
        "beats_benchmark_windows": int(result_frame["beats_benchmark"].sum()),
        "beats_base_equal_windows": int(result_frame["beats_base_equal"].sum()),
        "mean_proposed_return": round(float(result_frame["proposed_return"].mean()), 4),
        "mean_benchmark_return": round(float(result_frame["benchmark_return"].mean()), 4),
        "mean_proposed_excess_return": round(float(result_frame["proposed_excess_return"].mean()), 4),
    }
    payload = {
        "selector_protocol_sha256": digest(selector_protocol),
        "rolling_protocol_sha256": digest(rolling_protocol),
        "data_sha256": dataset.manifest["sha256_core_observations"],
        "summary": summary,
        "windows": rows,
        "selection_audit": audits,
    }
    atomic_json(RESULT_PATH, payload)
    result_frame.to_csv(TABLE_DIR / "hierarchical_rolling_results.csv", index=False)
    audit_frame.to_csv(TABLE_DIR / "hierarchical_rolling_audit.csv", index=False)
    atomic_json(
        PROGRESS_PATH,
        {
            "completed": total_candidates,
            "total": total_candidates,
            "stage": "done",
            "message": "rolling validation completed",
        },
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

