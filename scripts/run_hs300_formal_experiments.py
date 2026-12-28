from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd
import yaml
from langgraph.graph import END, START, StateGraph


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))
os.chdir(BACKEND_ROOT)

from app.core.config import settings  # noqa: E402
from app.services.backtest import BacktestEngine  # noqa: E402
from app.services.hs300_dataset import HS300Dataset, HS300DatasetBuilder  # noqa: E402
from app.services.llm import research_llm  # noqa: E402
from app.services.rag import KnowledgeBase  # noqa: E402


DATASET_DIR = BACKEND_ROOT / "data" / "hs300_formal_2024_2026"
OUTPUT_DIR = PROJECT_ROOT / "docs" / "hs300-formal-experiments"
RAW_DIR = OUTPUT_DIR / "raw"
TABLE_DIR = OUTPUT_DIR / "tables"
START_DATE = "2024-01-01"
END_DATE = "2026-06-30"
TRAIN_START = "2024-01-01"
TRAIN_END = "2025-12-31"
TEST_START = "2026-01-01"
TEST_END = "2026-06-30"
MODEL = os.getenv("THESIS_LLM_MODEL", settings.deepseek_model)
MODEL_PROVIDER = os.getenv("THESIS_LLM_PROVIDER", "deepseek-official")

STRATEGIES = {
    "moving_average": "双均线策略",
    "momentum": "截面动量策略",
    "fama_french": "估值-盈利-规模多因子策略",
}

PARAM_RANGES: dict[str, dict[str, list[float | int]]] = {
    "moving_average": {
        "short_window": [3, 5, 8, 10, 15, 20],
        "long_window": [20, 30, 40, 60, 90, 120],
        "max_positions": [10, 15, 20],
        "rebalance_interval": [5, 10, 20],
        "max_single_weight": [0.05, 0.08, 0.10],
        "min_turnover_rate": [0.1, 0.3, 0.5],
        "stop_loss": [0.06, 0.08, 0.10, 0.12],
        "take_profit": [0.15, 0.20, 0.30, 0.40],
        "max_holding_days": [20, 40, 60, 90],
    },
    "momentum": {
        "lookback_window": [10, 20, 40, 60, 90, 120],
        "top_n": [10, 15, 20],
        "rebalance_interval": [5, 10, 20],
        "max_positions": [10, 15, 20],
        "max_single_weight": [0.05, 0.08, 0.10],
        "min_turnover_rate": [0.1, 0.3, 0.5],
        "stop_loss": [0.06, 0.08, 0.10, 0.12],
        "take_profit": [0.15, 0.20, 0.30, 0.40],
        "max_holding_days": [20, 40, 60, 90],
    },
    "fama_french": {
        "top_n": [10, 15, 20],
        "rebalance_interval": [10, 20, 40],
        "quality_weight": [0.2, 0.4, 0.6],
        "value_weight": [0.2, 0.4, 0.6],
        "size_weight": [0.1, 0.2, 0.4],
        "max_positions": [10, 15, 20],
        "max_single_weight": [0.05, 0.08, 0.10],
        "min_turnover_rate": [0.1, 0.3, 0.5],
        "stop_loss": [0.06, 0.08, 0.10, 0.12],
        "take_profit": [0.15, 0.20, 0.30, 0.40],
        "max_holding_days": [20, 40, 60, 90],
    },
}


@dataclass
class CandidateResult:
    source: str
    round_id: int
    params: dict[str, Any]
    train_metrics: dict[str, Any]
    score: float


class FormalGraphState(TypedDict, total=False):
    strategy_id: str
    strategy_name: str
    base_params: dict[str, Any]
    base_metrics: dict[str, Any]
    current_params: dict[str, Any]
    current_metrics: dict[str, Any]
    evidence: list[dict[str, Any]]
    intent: dict[str, Any]
    retrieval: dict[str, Any]
    risk: dict[str, Any]
    round_id: int
    optimizer_outputs: list[dict[str, Any]]
    review_outputs: list[dict[str, Any]]
    round_results: list[CandidateResult]
    all_results: list[CandidateResult]
    review: dict[str, Any]
    selection_audit: list[dict[str, Any]]


def ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_dataset() -> HS300Dataset:
    return HS300DatasetBuilder(DATASET_DIR).load_or_build(START_DATE, END_DATE, force=False)


def load_defaults() -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(settings.strategy_template_file.read_text(encoding="utf-8"))
    return {
        item["id"]: dict(item["default_params"])
        for item in payload["templates"]
        if item["id"] in STRATEGIES
    }


def period_dataset(dataset: HS300Dataset, start_date: str, end_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    stock = dataset.stock_data[(dataset.stock_data["date"] >= start) & (dataset.stock_data["date"] <= end)].copy()
    baseline = dataset.baseline_data[
        (dataset.baseline_data["date"] >= start) & (dataset.baseline_data["date"] <= end)
    ].copy()
    if stock.empty or baseline.empty:
        raise ValueError(f"empty period dataset: {start_date}~{end_date}")
    baseline["baseline_nav"] = baseline["close"] / float(baseline["close"].iloc[0]) - 1
    return stock, baseline


def run_backtest(
    dataset: HS300Dataset,
    strategy_id: str,
    params: dict[str, Any],
    start_date: str,
    end_date: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    stock, baseline = period_dataset(dataset, start_date, end_date)
    started = time.perf_counter()
    metrics, series = BacktestEngine(stock, baseline).run(strategy_id, params, stock_pool=None)
    return metrics, series, time.perf_counter() - started


def objective_score(metrics: dict[str, Any]) -> float:
    """Risk-adjusted objective fixed before model optimization."""
    return round(
        float(metrics["return_rate"])
        + 5.0 * float(metrics["sharpe_ratio"])
        - 0.5 * float(metrics["max_drawdown"]),
        6,
    )


def configure_strict_model() -> None:
    os.environ.pop("DISABLE_DEEPSEEK_LLM", None)
    os.environ["DEEPSEEK_BYPASS_CACHE"] = "1"
    os.environ["DEEPSEEK_JSON_MODE"] = "1"
    os.environ["DEEPSEEK_VERBOSE"] = "1"
    if MODEL_PROVIDER == "openrouter":
        env_path = PROJECT_ROOT.parent / "cryptocurrency.cv" / ".env.local"
        values: dict[str, str] = {}
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip('"').strip("'")
        openrouter_key = values.get("OPENROUTER_API_KEY", "")
        if not openrouter_key or openrouter_key.lstrip().startswith("#"):
            raise RuntimeError("OPENROUTER_API_KEY is not configured in cryptocurrency.cv/.env.local")
        research_llm.api_key = openrouter_key
        research_llm.base_url = "https://openrouter.ai/api/v1"
        research_llm.model = os.getenv("THESIS_LLM_MODEL", "deepseek/deepseek-v4-pro")
    else:
        research_llm.model = MODEL
    research_llm.cache_file = settings.experiment_dir.parent / "llm_cache" / f"{MODEL}_responses.json"
    research_llm.cache = research_llm._load_cache()


def strict_llm_call(stage: str, prompt: str, role: str, max_tokens: int = 3000) -> dict[str, Any]:
    started = time.perf_counter()
    failures = []
    result: dict[str, Any] | None = None
    for attempt in range(1, 4):
        try:
            candidate = research_llm._chat_json(prompt, role, timeout=180, max_tokens=max_tokens)
            if isinstance(candidate, dict) and candidate:
                result = candidate
                break
            raise RuntimeError("empty or non-object JSON payload")
        except Exception as exc:
            failures.append(
                {
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                }
            )
            print(
                json.dumps(
                    {"stage": stage, "attempt": attempt, "status": "retry", "error": str(exc)},
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if attempt < 3:
                time.sleep(2**attempt)
    if result is None:
        dump_json(
            RAW_DIR / f"llm_{stage}_failure.json",
            {
                "stage": stage,
                "provider": MODEL_PROVIDER,
                "model": research_llm.model,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "failures": failures,
            },
        )
        raise RuntimeError(f"DeepSeek failed after 3 attempts at stage={stage}: {failures[-1]['error']}")
    record = {
        "stage": stage,
        "provider": MODEL_PROVIDER,
        "model": research_llm.model,
        "called_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "attempt_count": len(failures) + 1,
        "recovered_failures": failures,
        "response": result,
    }
    dump_json(RAW_DIR / f"llm_{stage}.json", record)
    return result


def model_preflight() -> dict[str, Any]:
    configure_strict_model()
    return strict_llm_call(
        "preflight",
        '只返回JSON对象：{"ok":true,"provider":"DeepSeek","purpose":"HS300 formal thesis experiment"}',
        "你负责确认真实大模型接口可用，不得返回自然语言前缀。",
        max_tokens=160,
    )


def normalize_candidate(strategy_id: str, base: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any] | None:
    allowed = PARAM_RANGES[strategy_id]
    if not isinstance(candidate, dict):
        return None
    result = dict(base)
    for key, values in allowed.items():
        if key not in candidate:
            continue
        raw = candidate[key]
        try:
            nearest = min(values, key=lambda value: abs(float(value) - float(raw)))
        except (TypeError, ValueError):
            return None
        result[key] = nearest
    if strategy_id == "moving_average" and int(result["short_window"]) >= int(result["long_window"]):
        return None
    if strategy_id == "fama_french":
        total = sum(float(result[key]) for key in ["quality_weight", "value_weight", "size_weight"])
        if total <= 0:
            return None
        for key in ["quality_weight", "value_weight", "size_weight"]:
            result[key] = round(float(result[key]) / total, 4)
    return result


def dedupe_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        marker = json.dumps(candidate, ensure_ascii=False, sort_keys=True)
        if marker not in seen:
            seen.add(marker)
            result.append(candidate)
    return result


def run_pilot(dataset: HS300Dataset, defaults: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for strategy_id, strategy_name in STRATEGIES.items():
        print(f"[pilot] {strategy_name}", flush=True)
        full_metrics, series, elapsed = run_backtest(
            dataset, strategy_id, defaults[strategy_id], START_DATE, END_DATE
        )
        train_metrics, _, train_elapsed = run_backtest(
            dataset, strategy_id, defaults[strategy_id], TRAIN_START, TRAIN_END
        )
        test_metrics, _, test_elapsed = run_backtest(
            dataset, strategy_id, defaults[strategy_id], TEST_START, TEST_END
        )
        dump_json(
            RAW_DIR / f"pilot_{strategy_id}.json",
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "params": defaults[strategy_id],
                "full_metrics": full_metrics,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "series": series,
                "data_manifest": dataset.manifest,
            },
        )
        rows.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "full_return": full_metrics["return_rate"],
                "full_drawdown": full_metrics["max_drawdown"],
                "full_sharpe": full_metrics["sharpe_ratio"],
                "train_return": train_metrics["return_rate"],
                "test_return": test_metrics["return_rate"],
                "test_drawdown": test_metrics["max_drawdown"],
                "test_sharpe": test_metrics["sharpe_ratio"],
                "elapsed_seconds": round(elapsed + train_elapsed + test_elapsed, 3),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE_DIR / "pilot_results.csv", index=False)
    return result


def load_or_run_pilot(
    dataset: HS300Dataset,
    defaults: dict[str, dict[str, Any]],
    force: bool = False,
) -> pd.DataFrame:
    path = TABLE_DIR / "pilot_results.csv"
    if not force and path.exists():
        cached = pd.read_csv(path)
        if set(cached.get("strategy_id", [])) == set(STRATEGIES):
            print("[resume] reuse verified pilot results", flush=True)
            return cached
    return run_pilot(dataset, defaults)


def research_context(
    strategy_id: str,
    strategy_name: str,
    base_params: dict[str, Any],
    base_metrics: dict[str, Any],
    knowledge: list[dict[str, Any]],
) -> dict[str, Any]:
    common = (
        f"strategy_id={strategy_id}\nstrategy_name={strategy_name}\n"
        f"universe=历史时点沪深300动态成分股\ntrain_period={TRAIN_START}~{TRAIN_END}\n"
        f"base_params={json.dumps(base_params, ensure_ascii=False)}\n"
        f"base_metrics={json.dumps(base_metrics, ensure_ascii=False)}\n"
        f"allowed_ranges={json.dumps(PARAM_RANGES[strategy_id], ensure_ascii=False)}\n"
    )
    intent = strict_llm_call(
        f"{strategy_id}_intent",
        "请将量化策略研究需求拆解为结构化研究任务，只返回JSON，字段为"
        'research_objective、subtasks、constraints、evaluation_focus、query_rewrite。\n' + common,
        "你是需求理解Agent，负责结构化任务，不负责计算回测收益。",
    )
    retrieval = strict_llm_call(
        f"{strategy_id}_rag",
        "请根据检索证据形成参数研究摘要，只返回JSON，字段为"
        'evidence_ids、evidence_summary、parameter_implications、uncertainties。\n'
        + common
        + f"retrieved_evidence={json.dumps(knowledge, ensure_ascii=False)}",
        "你是知识检索总结Agent，只能依据提供的证据，不得虚构文献。",
    )
    risk = strict_llm_call(
        f"{strategy_id}_risk",
        "请对当前策略参数与样本设计做风险分析，只返回JSON，字段为"
        'risk_flags、hard_constraints、optimization_priorities、rejection_rules。\n' + common,
        "你是风险评审Agent，重点识别过拟合、集中度、换手和回撤风险。",
    )
    return {"intent": intent, "retrieval": retrieval, "risk": risk}


def propose_candidates(
    strategy_id: str,
    strategy_name: str,
    base_params: dict[str, Any],
    current_metrics: dict[str, Any],
    context: dict[str, Any],
    round_id: int,
    review: dict[str, Any] | None = None,
    stage_prefix: str = "main",
    candidate_count: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    prompt = (
        "请生成可由Backtrader验证的参数候选，只返回JSON，字段为"
        'objective、rationale、candidates，其中candidates是参数对象数组。\n'
        f"必须恰好生成{candidate_count}组；只能使用allowed_ranges中的键和值；"
        "不得声称候选已经获得收益；候选应体现不同的风险收益取向。\n"
        f"strategy_id={strategy_id}\nstrategy_name={strategy_name}\nround={round_id}\n"
        f"current_params={json.dumps(base_params, ensure_ascii=False)}\n"
        f"current_metrics={json.dumps(current_metrics, ensure_ascii=False)}\n"
        f"allowed_ranges={json.dumps(PARAM_RANGES[strategy_id], ensure_ascii=False)}\n"
        f"context={json.dumps(context, ensure_ascii=False)}\n"
        f"previous_review={json.dumps(review or {}, ensure_ascii=False)}"
    )
    response = strict_llm_call(
        f"{stage_prefix}_{strategy_id}_optimizer_r{round_id}",
        prompt,
        "你是参数优化Agent，负责提出有限候选，最终评价必须交给Backtrader。",
    )
    normalized = [
        item
        for item in (
            normalize_candidate(strategy_id, base_params, candidate)
            for candidate in response.get("candidates", [])
        )
        if item is not None
    ]
    normalized = dedupe_candidates(normalized)
    if len(normalized) < 2:
        raise RuntimeError(f"DeepSeek produced fewer than two valid candidates for {strategy_id} round {round_id}")
    return normalized[:candidate_count], response


def evaluate_candidates(
    dataset: HS300Dataset,
    strategy_id: str,
    candidates: list[dict[str, Any]],
    source: str,
    round_id: int,
    train_start: str = TRAIN_START,
    train_end: str = TRAIN_END,
) -> list[CandidateResult]:
    results = []
    for index, params in enumerate(candidates, start=1):
        print(f"[backtest] {strategy_id} {source} r{round_id} candidate {index}/{len(candidates)}", flush=True)
        metrics, _, _ = run_backtest(dataset, strategy_id, params, train_start, train_end)
        results.append(CandidateResult(source, round_id, params, metrics, objective_score(metrics)))
    return results


def review_round(
    strategy_id: str,
    strategy_name: str,
    base_metrics: dict[str, Any],
    results: list[CandidateResult],
    round_id: int,
    stage_prefix: str = "main",
) -> dict[str, Any]:
    ranked = sorted(results, key=lambda item: item.score, reverse=True)
    payload = [
        {"rank": index, "params": item.params, "metrics": item.train_metrics, "score": item.score}
        for index, item in enumerate(ranked, start=1)
    ]
    return strict_llm_call(
        f"{stage_prefix}_{strategy_id}_review_r{round_id}",
        "请评审Backtrader已经计算出的候选结果，只返回JSON，字段为"
        'decision、accepted_rank、summary、strengths、weaknesses、next_round_focus；'
        'decision只能是optimize、accept或stop。accepted_rank为接受的候选rank整数，'
        '不接受任何候选时为null。accept必须指定accepted_rank；stop必须为null；'
        'optimize可接受一个候选后继续，也可保持当前方案继续。'
        'base_metrics表示当前已接受方案，候选score须严格优于它的score才可接受。'
        "不得修改指标，不得把样本内结果描述为未来收益。\n"
        f"strategy={strategy_name}\nbase_metrics={json.dumps(base_metrics, ensure_ascii=False)}\n"
        f"current_score={objective_score(base_metrics)}\n"
        f"candidate_results={json.dumps(payload, ensure_ascii=False)}",
        "你是独立评审Agent，根据确定性回测指标给出是否继续优化的意见。",
    )


def apply_candidate_review(
    current_params: dict[str, Any],
    current_metrics: dict[str, Any],
    results: list[CandidateResult],
    review: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply the model's explicit choice; never silently promote a rejected candidate."""
    decision = review.get("decision")
    if decision not in {"accept", "optimize", "stop"}:
        raise ValueError("Reviewer returned an invalid decision")
    rank = review.get("accepted_rank")
    if decision == "accept" and rank is None:
        raise ValueError("Reviewer acceptance requires accepted_rank")
    if decision == "stop" and rank is not None:
        raise ValueError("Reviewer stop cannot accept a candidate")
    audit = {"decision": decision, "accepted_rank": rank, "applied": False,
             "reason": "retain_incumbent", "previous_score": objective_score(current_metrics)}
    if rank is None:
        return dict(current_params), dict(current_metrics), audit
    ranked = sorted(results, key=lambda item: item.score, reverse=True)
    if type(rank) is not int or not 1 <= rank <= len(ranked):
        raise ValueError("Reviewer accepted_rank is outside the evaluated candidate list")
    candidate = ranked[rank - 1]
    candidate_score = objective_score(candidate.train_metrics)
    audit.update(candidate_params=candidate.params, candidate_score=candidate_score)
    if candidate_score <= audit["previous_score"]:
        audit["reason"] = "candidate_did_not_improve_declared_objective"
        return dict(current_params), dict(current_metrics), audit
    audit.update(applied=True, reason="explicit_model_acceptance")
    return dict(candidate.params), dict(candidate.train_metrics), audit


def run_langgraph_optimization(
    dataset: HS300Dataset,
    strategy_id: str,
    strategy_name: str,
    base_params: dict[str, Any],
    base_metrics: dict[str, Any],
    evidence: list[dict[str, Any]],
    mode: str = "full",
) -> FormalGraphState:
    if mode not in {"full", "single", "no_review"}:
        raise ValueError(f"Unsupported experiment mode: {mode}")
    common = (
        f"strategy_id={strategy_id}\nstrategy_name={strategy_name}\n"
        f"universe=历史时点沪深300动态成分股\ntrain_period={TRAIN_START}~{TRAIN_END}\n"
        f"base_params={json.dumps(base_params, ensure_ascii=False)}\n"
        f"base_metrics={json.dumps(base_metrics, ensure_ascii=False)}\n"
        f"allowed_ranges={json.dumps(PARAM_RANGES[strategy_id], ensure_ascii=False)}\n"
    )

    def intent_node(state: FormalGraphState) -> dict[str, Any]:
        return {
            "intent": strict_llm_call(
                f"{strategy_id}_intent",
                "请将量化策略研究需求拆解为结构化研究任务，只返回JSON，字段为"
                'research_objective、subtasks、constraints、evaluation_focus、query_rewrite。\n' + common,
                "你是需求理解Agent，负责结构化任务，不负责计算回测收益。",
            )
        }

    def retrieval_node(state: FormalGraphState) -> dict[str, Any]:
        return {
            "retrieval": strict_llm_call(
                f"{strategy_id}_rag",
                "请根据检索证据形成参数研究摘要，只返回JSON，字段为"
                'evidence_ids、evidence_summary、parameter_implications、uncertainties。\n'
                + common
                + f"retrieved_evidence={json.dumps(evidence, ensure_ascii=False)}",
                "你是知识检索总结Agent，只能依据提供的证据，不得虚构文献。",
            )
        }

    def risk_node(state: FormalGraphState) -> dict[str, Any]:
        return {
            "risk": strict_llm_call(
                f"{strategy_id}_risk",
                "请对当前策略参数与样本设计做风险分析，只返回JSON，字段为"
                'risk_flags、hard_constraints、optimization_priorities、rejection_rules。\n' + common,
                "你是风险评审Agent，重点识别过拟合、集中度、换手和回撤风险。",
            )
        }

    def optimizer_node(state: FormalGraphState) -> dict[str, Any]:
        round_id = int(state.get("round_id", 1))
        context = {"intent": state["intent"], "retrieval": state["retrieval"], "risk": state["risk"]}
        candidates, output = propose_candidates(
            strategy_id,
            strategy_name,
            state.get("current_params", base_params),
            state.get("current_metrics", base_metrics),
            context,
            round_id=round_id,
            review=state.get("review"),
        )
        output = dict(output)
        output["normalized_candidates"] = candidates
        return {
            "optimizer_outputs": [*(state.get("optimizer_outputs") or []), output],
            "round_results": [
                CandidateResult("pending", round_id, params, {}, float("-inf")) for params in candidates
            ],
        }

    def backtest_node(state: FormalGraphState) -> dict[str, Any]:
        round_id = int(state.get("round_id", 1))
        candidates = [item.params for item in state["round_results"]]
        results = evaluate_candidates(dataset, strategy_id, candidates, "agent", round_id, TRAIN_START, TRAIN_END)
        return {"round_results": results, "all_results": [*(state.get("all_results") or []), *results]}

    def reviewer_node(state: FormalGraphState) -> dict[str, Any]:
        round_id = int(state.get("round_id", 1))
        if mode == "no_review":
            review = {"decision": "optimize", "accepted_rank": 1,
                      "summary": "Deterministic objective selection; no LLM reviewer."}
        else:
            review = review_round(strategy_id, strategy_name, state["current_metrics"], state["round_results"], round_id)
        params, metrics, audit = apply_candidate_review(
            state["current_params"], state["current_metrics"], state["round_results"], review
        )
        return {
            "review": review,
            "review_outputs": [*(state.get("review_outputs") or []), review],
            "current_params": params,
            "current_metrics": metrics,
            "selection_audit": [*(state.get("selection_audit") or []), {"round_id": round_id, **audit}],
            "round_id": round_id + 1,
        }

    def route_after_review(state: FormalGraphState) -> str:
        decision = str((state.get("review") or {}).get("decision", "optimize")).lower()
        return "continue" if int(state["round_id"]) <= 2 and decision == "optimize" else "finish"

    graph = StateGraph(FormalGraphState)
    graph.add_node("IntentAgent", intent_node)
    graph.add_node("RetrievalAgent", retrieval_node)
    graph.add_node("RiskAgent", risk_node)
    graph.add_node("OptimizerAgent", optimizer_node)
    graph.add_node("BacktestTool", backtest_node)
    graph.add_node("ReviewerAgent", reviewer_node)
    if mode == "single":
        def joint_node(state: FormalGraphState) -> dict[str, Any]:
            response = strict_llm_call(
                f"{strategy_id}_joint_context",
                "请独立完成需求拆解、知识总结及风险分析，只返回JSON对象，三个字段intent、retrieval、risk均为对象。\n"
                + common + f"retrieved_evidence={json.dumps(evidence, ensure_ascii=False)}",
                "你是独立完成所有研究环节的量化策略研究助手。",
            )
            if not all(isinstance(response.get(key), dict) for key in ["intent", "retrieval", "risk"]):
                raise ValueError("Single-agent context must contain three structured objects")
            return {key: response[key] for key in ["intent", "retrieval", "risk"]}
        graph.add_node("SingleResearcher", joint_node)
        graph.add_edge(START, "SingleResearcher")
        graph.add_edge("SingleResearcher", "OptimizerAgent")
    else:
        graph.add_edge(START, "IntentAgent")
        graph.add_edge(START, "RetrievalAgent")
        graph.add_edge(START, "RiskAgent")
        graph.add_edge(["IntentAgent", "RetrievalAgent", "RiskAgent"], "OptimizerAgent")
    graph.add_edge("OptimizerAgent", "BacktestTool")
    graph.add_edge("BacktestTool", "ReviewerAgent")
    graph.add_conditional_edges(
        "ReviewerAgent",
        route_after_review,
        {"continue": "OptimizerAgent", "finish": END},
    )
    app = graph.compile()
    return app.invoke(
        {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "base_params": base_params,
            "base_metrics": base_metrics,
            "current_params": base_params,
            "current_metrics": base_metrics,
            "evidence": evidence,
            "round_id": 1,
            "optimizer_outputs": [],
            "review_outputs": [],
            "all_results": [],
            "selection_audit": [],
        }
    )


def run_agent_optimization(
    dataset: HS300Dataset,
    defaults: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    knowledge_base = KnowledgeBase(settings.knowledge_corpus_file)
    rows = []
    selected: dict[str, dict[str, Any]] = {}
    for strategy_id, strategy_name in STRATEGIES.items():
        base_params = defaults[strategy_id]
        base_metrics, _, _ = run_backtest(dataset, strategy_id, base_params, TRAIN_START, TRAIN_END)
        evidence = knowledge_base.search(f"{strategy_name} 参数优化 回撤 稳健性", top_k=5)
        graph_state = run_langgraph_optimization(
            dataset, strategy_id, strategy_name, base_params, base_metrics, evidence
        )
        all_results = graph_state["all_results"]
        best = CandidateResult(
            "review_accepted_incumbent", int(graph_state["round_id"]) - 1,
            graph_state["current_params"], graph_state["current_metrics"],
            objective_score(graph_state["current_metrics"]),
        )
        test_base, _, _ = run_backtest(dataset, strategy_id, base_params, TEST_START, TEST_END)
        test_best, test_series, _ = run_backtest(dataset, strategy_id, best.params, TEST_START, TEST_END)
        selected[strategy_id] = best.params
        record = {
            "strategy_id": strategy_id,
            "strategy_name": strategy_name,
            "base_params": base_params,
            "base_train_metrics": base_metrics,
            "context": {
                "intent": graph_state["intent"],
                "retrieval": graph_state["retrieval"],
                "risk": graph_state["risk"],
            },
            "optimizer_outputs": graph_state["optimizer_outputs"],
            "review_outputs": graph_state["review_outputs"],
            "selection_audit": graph_state["selection_audit"],
            "langgraph_topology": (
                "START -> [IntentAgent || RetrievalAgent || RiskAgent] -> OptimizerAgent "
                "-> BacktestTool -> ReviewerAgent -> {OptimizerAgent | END}"
            ),
            "candidate_results": [item.__dict__ for item in all_results],
            "selected_params": best.params,
            "selected_train_metrics": best.train_metrics,
            "base_test_metrics": test_base,
            "selected_test_metrics": test_best,
            "selected_test_series": test_series,
        }
        dump_json(RAW_DIR / f"formal_{strategy_id}.json", record)
        rows.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "candidate_evaluations": len(all_results),
                "base_train_return": base_metrics["return_rate"],
                "optimized_train_return": best.train_metrics["return_rate"],
                "base_train_drawdown": base_metrics["max_drawdown"],
                "optimized_train_drawdown": best.train_metrics["max_drawdown"],
                "base_train_sharpe": base_metrics["sharpe_ratio"],
                "optimized_train_sharpe": best.train_metrics["sharpe_ratio"],
                "base_test_return": test_base["return_rate"],
                "optimized_test_return": test_best["return_rate"],
                "test_return_improvement": round(test_best["return_rate"] - test_base["return_rate"], 2),
                "base_test_drawdown": test_base["max_drawdown"],
                "optimized_test_drawdown": test_best["max_drawdown"],
                "base_test_sharpe": test_base["sharpe_ratio"],
                "optimized_test_sharpe": test_best["sharpe_ratio"],
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE_DIR / "agent_optimization_results.csv", index=False)
    return result, selected


def grid_candidates(strategy_id: str, base: dict[str, Any], budget: int) -> list[dict[str, Any]]:
    ranges = PARAM_RANGES[strategy_id]
    focus_keys = {
        "moving_average": ["short_window", "long_window", "rebalance_interval", "max_holding_days"],
        "momentum": ["lookback_window", "top_n", "rebalance_interval", "max_holding_days"],
        "fama_french": ["quality_weight", "value_weight", "size_weight", "rebalance_interval"],
    }[strategy_id]
    raw = []
    for values in product(*(ranges[key] for key in focus_keys)):
        candidate = dict(base)
        candidate.update(dict(zip(focus_keys, values)))
        normalized = normalize_candidate(strategy_id, base, candidate)
        if normalized:
            raw.append(normalized)
    if len(raw) <= budget:
        return dedupe_candidates(raw)
    positions = np.linspace(0, len(raw) - 1, budget, dtype=int)
    return dedupe_candidates([raw[int(position)] for position in positions])


def random_candidates(strategy_id: str, base: dict[str, Any], budget: int, seed: int = 2026) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    candidates = []
    while len(dedupe_candidates(candidates)) < budget:
        candidate = {key: values[int(rng.integers(0, len(values)))] for key, values in PARAM_RANGES[strategy_id].items()}
        normalized = normalize_candidate(strategy_id, base, candidate)
        if normalized:
            candidates.append(normalized)
    return dedupe_candidates(candidates)[:budget]


def run_search_baselines(
    dataset: HS300Dataset,
    defaults: dict[str, dict[str, Any]],
    agent_rows: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for strategy_id, strategy_name in STRATEGIES.items():
        budget = int(agent_rows.loc[agent_rows["strategy_id"] == strategy_id, "candidate_evaluations"].iloc[0])
        base = defaults[strategy_id]
        for method, candidates in [
            ("grid_search", grid_candidates(strategy_id, base, budget)),
            ("random_search", random_candidates(strategy_id, base, budget)),
        ]:
            results = evaluate_candidates(dataset, strategy_id, candidates, method, 0)
            best = max(results, key=lambda item: item.score)
            test_metrics, _, _ = run_backtest(dataset, strategy_id, best.params, TEST_START, TEST_END)
            rows.append(
                {
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "method": method,
                    "evaluation_budget": len(results),
                    "best_train_return": best.train_metrics["return_rate"],
                    "best_train_drawdown": best.train_metrics["max_drawdown"],
                    "best_train_sharpe": best.train_metrics["sharpe_ratio"],
                    "test_return": test_metrics["return_rate"],
                    "test_drawdown": test_metrics["max_drawdown"],
                    "test_sharpe": test_metrics["sharpe_ratio"],
                    "best_params": json.dumps(best.params, ensure_ascii=False),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE_DIR / "search_baseline_results.csv", index=False)
    return result


def run_rolling_validation(dataset: HS300Dataset, defaults: dict[str, dict[str, Any]]) -> pd.DataFrame:
    windows = [
        ("W1", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
        ("W2", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
        ("W3", "2025-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
        ("W4", "2025-07-01", "2025-12-31", "2026-01-01", "2026-06-30"),
    ]
    rows = []
    for strategy_id, strategy_name in STRATEGIES.items():
        for window_id, train_start, train_end, test_start, test_end in windows:
            base = defaults[strategy_id]
            train_metrics, _, _ = run_backtest(dataset, strategy_id, base, train_start, train_end)
            context = {
                "intent": "滚动窗口参数研究",
                "risk": "控制样本内过拟合并限制参数变化范围",
                "window": window_id,
            }
            candidates, response = propose_candidates(
                strategy_id,
                strategy_name,
                base,
                train_metrics,
                context,
                round_id=1,
                stage_prefix=f"rolling_{window_id}",
                candidate_count=3,
            )
            results = evaluate_candidates(
                dataset, strategy_id, candidates, f"rolling_{window_id}", 1, train_start, train_end
            )
            best = max(results, key=lambda item: item.score)
            base_test, _, _ = run_backtest(dataset, strategy_id, base, test_start, test_end)
            best_test, _, _ = run_backtest(dataset, strategy_id, best.params, test_start, test_end)
            rows.append(
                {
                    "window_id": window_id,
                    "strategy_id": strategy_id,
                    "strategy_name": strategy_name,
                    "train_start": train_start,
                    "train_end": train_end,
                    "test_start": test_start,
                    "test_end": test_end,
                    "candidate_count": len(results),
                    "base_test_return": base_test["return_rate"],
                    "optimized_test_return": best_test["return_rate"],
                    "test_return_improvement": round(best_test["return_rate"] - base_test["return_rate"], 2),
                    "base_test_drawdown": base_test["max_drawdown"],
                    "optimized_test_drawdown": best_test["max_drawdown"],
                    "base_test_sharpe": base_test["sharpe_ratio"],
                    "optimized_test_sharpe": best_test["sharpe_ratio"],
                    "llm_response": json.dumps(response, ensure_ascii=False),
                }
            )
    result = pd.DataFrame(rows)
    result.to_csv(TABLE_DIR / "rolling_validation_results.csv", index=False)
    return result


def run_ablation_experiment(
    dataset: HS300Dataset,
    defaults: dict[str, dict[str, Any]],
    selected: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Use momentum as the representative strategy for mechanism ablation."""
    strategy_id = "momentum"
    strategy_name = STRATEGIES[strategy_id]
    base = defaults[strategy_id]
    base_train, _, _ = run_backtest(dataset, strategy_id, base, TRAIN_START, TRAIN_END)
    formal = json.loads((RAW_DIR / f"formal_{strategy_id}.json").read_text(encoding="utf-8"))
    full_context = formal["context"]
    variants: list[dict[str, Any]] = []

    def evaluate_variant(
        name: str,
        params: dict[str, Any],
        candidate_count: int,
        has_rag: int,
        has_risk: int,
        has_review: int,
        agent_count: int,
        valid_candidate_rate: float,
    ) -> None:
        train_metrics, _, _ = run_backtest(dataset, strategy_id, params, TRAIN_START, TRAIN_END)
        test_metrics, _, _ = run_backtest(dataset, strategy_id, params, TEST_START, TEST_END)
        variants.append(
            {
                "variant": name,
                "strategy_id": strategy_id,
                "agent_count": agent_count,
                "has_rag": has_rag,
                "has_risk": has_risk,
                "has_review": has_review,
                "candidate_count": candidate_count,
                "valid_candidate_rate": round(valid_candidate_rate, 4),
                "train_return": train_metrics["return_rate"],
                "train_drawdown": train_metrics["max_drawdown"],
                "train_sharpe": train_metrics["sharpe_ratio"],
                "test_return": test_metrics["return_rate"],
                "test_drawdown": test_metrics["max_drawdown"],
                "test_sharpe": test_metrics["sharpe_ratio"],
                "params": json.dumps(params, ensure_ascii=False),
            }
        )

    evaluate_variant(
        "完整多智能体方法",
        selected[strategy_id],
        len(formal["candidate_results"]),
        1,
        1,
        1,
        5,
        1.0,
    )
    evaluate_variant("无优化回流", base, 0, 1, 1, 1, 4, 1.0)

    for name, context, has_rag, has_risk in [
        ("无RAG", {"intent": full_context["intent"], "risk": full_context["risk"]}, 0, 1),
        ("无风险Agent", {"intent": full_context["intent"], "retrieval": full_context["retrieval"]}, 1, 0),
        ("无评审回流", full_context, 1, 1),
    ]:
        candidates, raw_response = propose_candidates(
            strategy_id,
            strategy_name,
            base,
            base_train,
            context,
            round_id=1,
            stage_prefix="ablation_" + name,
            candidate_count=4,
        )
        results = evaluate_candidates(dataset, strategy_id, candidates, name, 1)
        best = max(results, key=lambda item: item.score)
        raw_count = max(len(raw_response.get("candidates", [])), 1)
        evaluate_variant(
            name,
            best.params,
            len(results),
            has_rag,
            has_risk,
            0 if name == "无评审回流" else 1,
            4,
            len(results) / raw_count,
        )

    single_response = strict_llm_call(
        "ablation_single_agent",
        "请由单个Agent一次完成需求理解、风险分析和参数候选生成，只返回JSON，字段为"
        'research_summary、evidence_summary、risk_flags、candidates。'
        "candidates必须包含4组，且只能使用给定参数范围。\n"
        f"strategy={strategy_name}\nbase_params={json.dumps(base, ensure_ascii=False)}\n"
        f"base_metrics={json.dumps(base_train, ensure_ascii=False)}\n"
        f"allowed_ranges={json.dumps(PARAM_RANGES[strategy_id], ensure_ascii=False)}",
        "你是单智能体基线，一次性完成全部研究任务。",
    )
    single_candidates = [
        item
        for item in (
            normalize_candidate(strategy_id, base, candidate)
            for candidate in single_response.get("candidates", [])
        )
        if item is not None
    ]
    single_candidates = dedupe_candidates(single_candidates)
    if len(single_candidates) < 2:
        raise RuntimeError("single-agent ablation produced fewer than two valid candidates")
    single_results = evaluate_candidates(dataset, strategy_id, single_candidates[:4], "single_agent", 1)
    single_best = max(single_results, key=lambda item: item.score)
    evaluate_variant(
        "单智能体基线",
        single_best.params,
        len(single_results),
        int(bool(single_response.get("evidence_summary"))),
        int(bool(single_response.get("risk_flags"))),
        0,
        1,
        len(single_results) / max(len(single_response.get("candidates", [])), 1),
    )

    result = pd.DataFrame(variants)
    result.to_csv(TABLE_DIR / "ablation_results.csv", index=False)
    dump_json(RAW_DIR / "ablation_summary.json", result.to_dict("records"))
    return result


def write_summary(
    dataset: HS300Dataset,
    pilot: pd.DataFrame,
    agent: pd.DataFrame | None = None,
    baselines: pd.DataFrame | None = None,
    rolling: pd.DataFrame | None = None,
    ablation: pd.DataFrame | None = None,
) -> None:
    summary = {
        "data_manifest": dataset.manifest,
        "pilot": pilot.to_dict("records"),
        "agent_optimization": [] if agent is None else agent.to_dict("records"),
        "search_baselines": [] if baselines is None else baselines.to_dict("records"),
        "rolling_validation": [] if rolling is None else rolling.to_dict("records"),
        "ablation": [] if ablation is None else ablation.to_dict("records"),
    }
    dump_json(OUTPUT_DIR / "experiment_summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--force-pilot", action="store_true")
    args = parser.parse_args()
    ensure_dirs()
    dataset = load_dataset()
    defaults = load_defaults()
    print(json.dumps({"dataset": dataset.manifest, "phase": args.phase}, ensure_ascii=False), flush=True)
    pilot = load_or_run_pilot(dataset, defaults, force=args.force_pilot)
    if args.phase == "pilot":
        write_summary(dataset, pilot)
        print(pilot.to_string(index=False), flush=True)
        return

    try:
        preflight = model_preflight()
    except Exception as exc:
        failure = {
            "ok": False,
            "provider": MODEL_PROVIDER,
            "model": MODEL,
            "stage": "preflight",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        dump_json(RAW_DIR / "llm_preflight_failure.json", failure)
        raise
    if preflight.get("ok") is not True:
        raise RuntimeError(f"DeepSeek preflight did not return ok=true: {preflight}")
    agent, selected = run_agent_optimization(dataset, defaults)
    baselines = run_search_baselines(dataset, defaults, agent)
    rolling = run_rolling_validation(dataset, defaults)
    ablation = run_ablation_experiment(dataset, defaults, selected)
    write_summary(dataset, pilot, agent, baselines, rolling, ablation)
    print(agent.to_string(index=False), flush=True)
    print(baselines.to_string(index=False), flush=True)
    print(rolling.to_string(index=False), flush=True)
    print(ablation.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
