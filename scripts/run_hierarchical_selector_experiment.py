from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.services.hs300_dataset import HS300DatasetBuilder  # noqa: E402
from app.services.strategy_allocator import (  # noqa: E402
    HierarchicalSelectionConfig,
    choose_candidate,
    parameter_marker,
    select_active_strategies,
)
from run_positive_portfolio_experiment import (  # noqa: E402
    CACHE_PATH,
    DATASET_DIR,
    RAW_DIR,
    TABLE_DIR,
    TEST_PERIOD,
    cached_backtest,
    combine_series,
    evaluation_benchmark,
    load_cache,
    period_dataset,
)


PROTOCOL_PATH = PROJECT_ROOT / "docs" / "hs300-formal-experiments" / "hierarchical_selector_protocol.json"
DECISION_PATH = RAW_DIR / "hierarchical_pretest_decision.json"
RESULT_PATH = RAW_DIR / "hierarchical_selector_result.json"


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def load_protocol() -> tuple[dict[str, Any], HierarchicalSelectionConfig]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    config_value = {
        **protocol["scoring"],
        "scoring": protocol["scoring"],
        "strategy_gate": protocol["strategy_gate"],
        "allocation": protocol["allocation"],
        "recent_period": protocol["data"]["recent_period"],
    }
    return protocol, HierarchicalSelectionConfig.from_dict(config_value)


def base_with_market_filter(base_params: dict[str, Any]) -> dict[str, Any]:
    value = dict(base_params)
    value.update({"market_filter_window": 0, "market_filter_buffer": 0.0})
    return value


def freeze_decision() -> dict[str, Any]:
    protocol, config = load_protocol()
    source = json.loads((RAW_DIR / "positive_portfolio_result.json").read_text(encoding="utf-8"))
    formals = {
        record["strategy_id"]: record
        for path in RAW_DIR.glob("formal_*.json")
        for record in [json.loads(path.read_text(encoding="utf-8"))]
    }
    if source["data_sha256"] != protocol["data"]["sha256"]:
        raise ValueError("dataset hash does not match the frozen protocol")

    selections = []
    calibration_input = []
    for record in source["strategy_records"]:
        strategy_id = record["strategy_id"]
        evaluated = [
            {"params": item["params"], "metrics_by_period": item["metrics_by_period"]}
            for item in record["evaluated"]
        ]
        base_params = base_with_market_filter(formals[strategy_id]["base_params"])
        selection = choose_candidate(evaluated, base_params, config)
        selection.update(
            {
                "strategy_id": strategy_id,
                "strategy_name": record["strategy_name"],
                "base_params": base_params,
            }
        )
        selections.append(selection)
        calibration_input.append(
            {"strategy_id": strategy_id, "base_params": base_params, "evaluated": evaluated}
        )

    active = select_active_strategies(selections, config)
    payload = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": digest(protocol),
        "calibration_input_sha256": digest(calibration_input),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_uses_test_metrics": False,
        "strategy_selections": selections,
        "active_strategy_ids": [item["strategy_id"] for item in active],
        "weights": {
            item["strategy_id"]: round(1.0 / len(active), 6) for item in active
        }
        if active
        else {},
    }
    payload["decision_sha256"] = digest(payload)
    DECISION_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def combine_payloads(
    dataset,
    cache: dict[str, dict[str, Any]],
    selected: list[dict[str, Any]],
    weights: dict[str, float],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    _, benchmark = period_dataset(dataset, *TEST_PERIOD)
    benchmark = evaluation_benchmark(benchmark, TEST_PERIOD[0])
    sleeves = {}
    rows = []
    for item in selected:
        strategy_id = item["strategy_id"]
        payload = cached_backtest(cache, dataset, strategy_id, item["params"], *TEST_PERIOD)
        weight = weights[strategy_id]
        sleeves[strategy_id] = (weight, payload["series"])
        rows.append({"strategy_id": strategy_id, "weight": weight, **payload["metrics"]})
    metrics, series = combine_series(benchmark, sleeves)
    return metrics, series, rows


def evaluate_decision() -> dict[str, Any]:
    protocol, _ = load_protocol()
    decision = json.loads(DECISION_PATH.read_text(encoding="utf-8"))
    if decision["protocol_sha256"] != digest(protocol):
        raise ValueError("protocol changed after the pretest decision was frozen")
    expected_hash = decision.pop("decision_sha256")
    if digest(decision) != expected_hash:
        raise ValueError("pretest decision file was modified")
    decision["decision_sha256"] = expected_hash

    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build("2024-01-01", "2026-06-30", force=False)
    cache = load_cache()
    by_id = {item["strategy_id"]: item for item in decision["strategy_selections"]}
    active = [by_id[strategy_id] for strategy_id in decision["active_strategy_ids"]]
    proposed_metrics, proposed_series, proposed_sleeves = combine_payloads(
        dataset, cache, active, decision["weights"]
    )

    all_level_one = list(by_id.values())
    equal_weights = {item["strategy_id"]: 1.0 / len(all_level_one) for item in all_level_one}
    level_one_metrics, _, level_one_sleeves = combine_payloads(
        dataset, cache, all_level_one, equal_weights
    )
    base_items = [
        {**item, "params": item["base_params"]}
        for item in all_level_one
    ]
    base_metrics, _, base_sleeves = combine_payloads(dataset, cache, base_items, equal_weights)
    CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    comparison = [
        {"method": "原始模板等权", **base_metrics},
        {"method": "仅策略内评审等权", **level_one_metrics},
        {"method": "两级智能体协同方法", **proposed_metrics},
    ]
    result = {
        "protocol": protocol,
        "protocol_sha256": decision["protocol_sha256"],
        "decision_sha256": decision["decision_sha256"],
        "pretest_decision": decision,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_metrics": comparison,
        "base_sleeves": base_sleeves,
        "level_one_sleeves": level_one_sleeves,
        "proposed_sleeves": proposed_sleeves,
        "proposed_series": proposed_series,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(comparison).to_csv(TABLE_DIR / "hierarchical_selector_comparison.csv", index=False)
    pd.DataFrame(proposed_sleeves).to_csv(TABLE_DIR / "hierarchical_selector_sleeves.csv", index=False)
    pd.DataFrame(proposed_series).to_csv(TABLE_DIR / "hierarchical_selector_series.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["freeze", "evaluate", "all"])
    args = parser.parse_args()
    if args.stage in {"freeze", "all"}:
        frozen = freeze_decision()
        print(json.dumps({"stage": "freeze", "active": frozen["active_strategy_ids"], "decision_sha256": frozen["decision_sha256"]}, ensure_ascii=False, indent=2))
    if args.stage in {"evaluate", "all"}:
        result = evaluate_decision()
        print(json.dumps({"stage": "evaluate", "comparison": result["comparison_metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

