from __future__ import annotations

import json
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Any


def parameter_marker(params: dict[str, Any]) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)


@dataclass(frozen=True)
class HierarchicalSelectionConfig:
    recent_period: str
    recent_weight: float
    robust_weight: float
    sharpe_weight: float
    drawdown_weight: float
    stability_penalty: float
    min_recent_excess_return: float
    min_recent_sharpe: float
    max_recent_drawdown: float
    active_strategy_count: int

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "HierarchicalSelectionConfig":
        scoring = value["scoring"]
        gate = value["strategy_gate"]
        allocation = value["allocation"]
        return cls(
            recent_period=value["recent_period"],
            recent_weight=float(scoring["recent_weight"]),
            robust_weight=float(scoring["robust_weight"]),
            sharpe_weight=float(scoring["sharpe_weight"]),
            drawdown_weight=float(scoring["drawdown_weight"]),
            stability_penalty=float(scoring["stability_penalty"]),
            min_recent_excess_return=float(gate["min_recent_excess_return"]),
            min_recent_sharpe=float(gate["min_recent_sharpe"]),
            max_recent_drawdown=float(gate["max_recent_drawdown"]),
            active_strategy_count=int(allocation["active_strategy_count"]),
        )


def period_utility(metrics: dict[str, Any], config: HierarchicalSelectionConfig) -> float:
    return (
        float(metrics["excess_return_rate"])
        + config.sharpe_weight * float(metrics["sharpe_ratio"])
        - config.drawdown_weight * float(metrics["max_drawdown"])
    )


def robust_utility(
    metrics_by_period: dict[str, dict[str, Any]], config: HierarchicalSelectionConfig
) -> float:
    metrics = list(metrics_by_period.values())
    utilities = [period_utility(item, config) for item in metrics]
    excess_returns = [float(item["excess_return_rate"]) for item in metrics]
    dispersion = pstdev(excess_returns) if len(excess_returns) > 1 else 0.0
    return 0.5 * min(utilities) + 0.5 * mean(utilities) - config.stability_penalty * dispersion


def combined_score(
    metrics_by_period: dict[str, dict[str, Any]], config: HierarchicalSelectionConfig
) -> float:
    recent = period_utility(metrics_by_period[config.recent_period], config)
    robust = robust_utility(metrics_by_period, config)
    return config.recent_weight * recent + config.robust_weight * robust


def choose_candidate(
    evaluated: list[dict[str, Any]],
    base_params: dict[str, Any],
    config: HierarchicalSelectionConfig,
) -> dict[str, Any]:
    base_marker = parameter_marker(base_params)
    base = next(item for item in evaluated if parameter_marker(item["params"]) == base_marker)
    base_recent = period_utility(base["metrics_by_period"][config.recent_period], config)
    base_robust = robust_utility(base["metrics_by_period"], config)

    accepted = []
    for item in evaluated:
        recent_metrics = item["metrics_by_period"][config.recent_period]
        recent = period_utility(recent_metrics, config)
        robust = robust_utility(item["metrics_by_period"], config)
        passes = (
            recent >= base_recent
            and robust >= base_robust
            and float(recent_metrics["excess_return_rate"]) >= config.min_recent_excess_return
            and float(recent_metrics["sharpe_ratio"]) >= config.min_recent_sharpe
            and float(recent_metrics["max_drawdown"]) <= config.max_recent_drawdown
        )
        if passes:
            accepted.append(
                {
                    "params": item["params"],
                    "metrics_by_period": item["metrics_by_period"],
                    "recent_utility": recent,
                    "robust_utility": robust,
                    "combined_score": combined_score(item["metrics_by_period"], config),
                }
            )

    if accepted:
        selected = max(accepted, key=lambda item: item["combined_score"])
        decision = "accept_candidate" if parameter_marker(selected["params"]) != base_marker else "retain_base"
    else:
        selected = {
            "params": base["params"],
            "metrics_by_period": base["metrics_by_period"],
            "recent_utility": base_recent,
            "robust_utility": base_robust,
            "combined_score": combined_score(base["metrics_by_period"], config),
        }
        decision = "retain_base"

    return {
        **selected,
        "decision": decision,
        "accepted_candidate_count": len(accepted),
        "base_recent_utility": base_recent,
        "base_robust_utility": base_robust,
    }


def strategy_passes_gate(selection: dict[str, Any], config: HierarchicalSelectionConfig) -> bool:
    recent = selection["metrics_by_period"][config.recent_period]
    return (
        float(recent["excess_return_rate"]) >= config.min_recent_excess_return
        and float(recent["sharpe_ratio"]) >= config.min_recent_sharpe
        and float(recent["max_drawdown"]) <= config.max_recent_drawdown
    )


def select_active_strategies(
    strategy_selections: list[dict[str, Any]], config: HierarchicalSelectionConfig
) -> list[dict[str, Any]]:
    eligible = [item for item in strategy_selections if strategy_passes_gate(item, config)]
    eligible.sort(key=lambda item: item["combined_score"], reverse=True)
    return eligible[: config.active_strategy_count]

