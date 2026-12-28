from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from run_hs300_formal_experiments import (
    PARAM_RANGES,
    STRATEGIES,
    configure_strict_model,
    normalize_candidate,
    propose_candidates,
    strict_llm_call,
)
from run_robust_selection_experiment import (
    CALIBRATION_PERIODS,
    DATASET_DIR,
    RAW_DIR,
    TABLE_DIR,
    TEST_PERIOD,
    candidate_marker,
    period_score,
    robust_score,
    run_backtest,
)
from app.services.hs300_dataset import HS300Dataset, HS300DatasetBuilder


CACHE_PATH = RAW_DIR / "robust_ablation_backtest_cache.json"


def load_cache() -> dict[str, dict[str, Any]]:
    if not CACHE_PATH.exists():
        return {}
    payload = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def cached_backtest(
    cache: dict[str, dict[str, Any]],
    dataset: HS300Dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    key = candidate_marker(
        {
            "strategy_id": strategy_id,
            "params": params,
            "start_date": start_date,
            "end_date": end_date,
        }
    )
    if key not in cache:
        cache[key] = run_backtest(dataset, strategy_id, params, start_date, end_date)
        CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache[key]


def dedupe_with_base(base: dict[str, Any], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    unique = {candidate_marker(base): base}
    for candidate in candidates:
        unique[candidate_marker(candidate)] = candidate
    return list(unique.values())


def single_agent_candidates(
    strategy_id: str,
    strategy_name: str,
    base: dict[str, Any],
    base_metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    stage = f"robust_ablation_{strategy_id}_single_agent"
    saved = RAW_DIR / f"llm_{stage}.json"
    if saved.exists():
        response = json.loads(saved.read_text(encoding="utf-8"))["response"]
    else:
        response = strict_llm_call(
            stage,
            "请由单个Agent一次完成需求理解、知识归纳、风险分析和参数候选生成。"
            "只返回JSON，字段为research_summary、evidence_summary、risk_flags、candidates。"
            "candidates必须包含8组不同参数，且只能使用给定参数范围；不得声称已有收益。\n"
            f"strategy={strategy_name}\nbase_params={json.dumps(base, ensure_ascii=False)}\n"
            f"base_metrics={json.dumps(base_metrics, ensure_ascii=False)}\n"
            f"allowed_ranges={json.dumps(PARAM_RANGES[strategy_id], ensure_ascii=False)}",
            "你是单智能体对照组，一次性完成研究任务，不调用其他Agent。",
        )
    normalized = []
    for candidate in response.get("candidates", []):
        item = normalize_candidate(strategy_id, base, candidate)
        if item is not None:
            normalized.append(item)
    return dedupe_with_base(base, normalized)


def select_variant(
    cache: dict[str, dict[str, Any]],
    dataset: HS300Dataset,
    strategy_id: str,
    base: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    evaluated = []
    for params in dedupe_with_base(base, candidates):
        metrics_by_period = {
            period_id: cached_backtest(
                cache, dataset, strategy_id, params, start_date, end_date
            )
            for period_id, start_date, end_date in CALIBRATION_PERIODS
        }
        evaluated.append(
            {
                "params": params,
                "is_base": candidate_marker(params) == candidate_marker(base),
                "metrics_by_period": metrics_by_period,
                "robust_score": robust_score(list(metrics_by_period.values())),
            }
        )
    base_result = next(item for item in evaluated if item["is_base"])
    eligible = [
        item
        for item in evaluated
        if item["robust_score"] > base_result["robust_score"]
        and min(period_score(value) for value in item["metrics_by_period"].values())
        >= min(period_score(value) for value in base_result["metrics_by_period"].values())
    ]
    selected = max(eligible, key=lambda item: item["robust_score"], default=base_result)
    test_metrics = cached_backtest(cache, dataset, strategy_id, selected["params"], *TEST_PERIOD)
    return base_result, selected, evaluated


def main() -> None:
    configure_strict_model()
    dataset = HS300DatasetBuilder(DATASET_DIR).load_or_build(
        "2024-01-01", "2026-06-30", force=False
    )
    cache = load_cache()
    rows: list[dict[str, Any]] = []
    raw_records: list[dict[str, Any]] = []

    for strategy_id, strategy_name in STRATEGIES.items():
        formal = json.loads((RAW_DIR / f"formal_{strategy_id}.json").read_text(encoding="utf-8"))
        base = formal["base_params"]
        base_metrics = formal["base_train_metrics"]
        context = formal["context"]
        full_candidates = [item["params"] for item in formal["candidate_results"]]

        variant_candidates: dict[str, list[dict[str, Any]]] = {
            "完整多智能体方法": dedupe_with_base(base, full_candidates),
            "无参数优化": [base],
        }
        contexts = {
            "无RAG": {"intent": context["intent"], "risk": context["risk"]},
            "无风险Agent": {"intent": context["intent"], "retrieval": context["retrieval"]},
            "无评审回流": context,
        }
        for variant_name, variant_context in contexts.items():
            stage = f"robust_ablation_{variant_name}_{strategy_id}_optimizer_r1"
            saved = RAW_DIR / f"llm_{stage}.json"
            if saved.exists():
                response = json.loads(saved.read_text(encoding="utf-8"))["response"]
                candidates = [
                    item
                    for item in (
                        normalize_candidate(strategy_id, base, candidate)
                        for candidate in response.get("candidates", [])
                    )
                    if item is not None
                ]
            else:
                candidates, _ = propose_candidates(
                    strategy_id,
                    strategy_name,
                    base,
                    base_metrics,
                    variant_context,
                    round_id=1,
                    stage_prefix="robust_ablation_" + variant_name,
                    candidate_count=8,
                )
            variant_candidates[variant_name] = dedupe_with_base(base, candidates)
        variant_candidates["单智能体基线"] = single_agent_candidates(
            strategy_id, strategy_name, base, base_metrics
        )

        base_test = cached_backtest(cache, dataset, strategy_id, base, *TEST_PERIOD)
        for variant_name, candidates in variant_candidates.items():
            print(f"[robust-ablation] {strategy_name} / {variant_name}", flush=True)
            base_result, selected, evaluated = select_variant(
                cache, dataset, strategy_id, base, candidates
            )
            selected_test = cached_backtest(
                cache, dataset, strategy_id, selected["params"], *TEST_PERIOD
            )
            rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "variant": variant_name,
                    "candidate_count_including_base": len(evaluated),
                    "decision": "retain_base" if selected["is_base"] else "accept_candidate",
                    "base_robust_score": base_result["robust_score"],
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
            raw_records.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "variant": variant_name,
                    "selected_params": selected["params"],
                    "evaluated": evaluated,
                    "test_metrics": selected_test,
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(TABLE_DIR / "robust_ablation_results.csv", index=False)
    (RAW_DIR / "robust_ablation_summary.json").write_text(
        json.dumps(raw_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
