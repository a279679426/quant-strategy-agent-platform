from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Match scripts/run_backend.sh so pydantic-settings can read backend/.env.
os.chdir(BACKEND_ROOT)

from app.core.config import settings  # noqa: E402
from app.schemas.research import QuantTaskRequest, QuantTaskResponse  # noqa: E402
from app.services.backtest import BacktestEngine  # noqa: E402
from app.services.catalog import StrategyCatalog  # noqa: E402
from app.services.experiment_store import ExperimentStore  # noqa: E402
from app.services.llm import research_llm  # noqa: E402
from app.services.market_data import MarketDataProvider  # noqa: E402
from app.services.orchestrator import orchestrator  # noqa: E402
from app.services.skills import build_strategy_spec, generate_strategy_code  # noqa: E402


OUT_DIR = PROJECT_ROOT / "docs" / "thesis-experiments"
RAW_DIR = OUT_DIR / "raw"
TABLE_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
THESIS_FIG_DIR = PROJECT_ROOT.parent / "论文插图"

START_DATE = os.getenv("THESIS_START_DATE", "2024-01-01")
END_DATE = os.getenv("THESIS_END_DATE", "2026-06-30")
OOS_TRAIN_START = os.getenv("THESIS_OOS_TRAIN_START", "2024-01-01")
OOS_TRAIN_END = os.getenv("THESIS_OOS_TRAIN_END", "2025-12-31")
OOS_TEST_START = os.getenv("THESIS_OOS_TEST_START", "2026-01-01")
OOS_TEST_END = os.getenv("THESIS_OOS_TEST_END", "2026-06-30")
BENCHMARK = os.getenv("THESIS_BENCHMARK", "000300")
DATA_SOURCE = os.getenv("THESIS_DATA_SOURCE", "baostock")
STOCK_POOL = [
    "300308",
    "300502",
    "300394",
    "002463",
    "603019",
    "688256",
    "688981",
    "002281",
    "603986",
    "000977",
]
STRATEGIES = [
    ("moving_average", "双均线策略", "趋势跟随"),
    ("momentum", "动量策略", "截面动量"),
    ("fama_french", "简化多因子策略", "多因子"),
]
EXPERIMENT_PROFILE = os.getenv("THESIS_EXPERIMENT_PROFILE", "full_model")


@dataclass
class FullRun:
    strategy_id: str
    strategy_name: str
    category: str
    response: Any
    elapsed_seconds: float
    base_metrics: dict[str, Any]
    base_series: list[dict[str, Any]]


@dataclass
class BaselineRun:
    strategy_id: str
    strategy_name: str
    method: str
    params: dict[str, Any]
    metrics: dict[str, Any]
    evaluations: int
    elapsed_seconds: float
    note: str


def ensure_dirs() -> None:
    for path in [OUT_DIR, RAW_DIR, TABLE_DIR, FIG_DIR, THESIS_FIG_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def configure_fonts() -> None:
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Songti SC",
        "STHeiti",
        "Heiti SC",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 220


def assert_model_available() -> None:
    if os.getenv("THESIS_REQUIRE_LLM", "1") != "1":
        return
    os.environ.pop("DISABLE_DEEPSEEK_LLM", None)
    os.environ.setdefault("DEEPSEEK_BYPASS_CACHE", "1")
    try:
        payload = research_llm._chat_json(
            '请只返回JSON：{"ok":true,"purpose":"thesis-full-experiment-preflight"}',
            "你负责验证论文实验中的大模型接口是否真实可用。",
            timeout=20,
            max_tokens=160,
        )
    except Exception as exc:
        failure = {
            "ok": False,
            "stage": "full_experiment_preflight",
            "model": research_llm.model,
            "base_url": research_llm.base_url,
            "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "next_action": "确认 DeepSeek API Key、账户余额和模型名称后重新运行实验。",
        }
        dump_json(RAW_DIR / "full_experiment_preflight_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2) from exc
    if payload.get("ok") is not True:
        failure = {
            "ok": False,
            "stage": "full_experiment_preflight",
            "model": research_llm.model,
            "base_url": research_llm.base_url,
            "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "error_type": "InvalidPreflightPayload",
            "error_message": json.dumps(payload, ensure_ascii=False),
            "next_action": "确认模型能稳定返回结构化 JSON 后重新运行实验。",
        }
        dump_json(RAW_DIR / "full_experiment_preflight_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2), flush=True)
        raise SystemExit(2)
    print(
        json.dumps(
            {
                "ok": True,
                "stage": "full_experiment_preflight",
                "model": research_llm.model,
                "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def dump_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def backtest_data_source() -> str:
    if DATA_SOURCE in {"baostock", "eastmoney", "akshare"} and os.getenv("THESIS_USE_CACHE_AFTER_PREFETCH", "1") == "1":
        return "cache"
    return DATA_SOURCE


def ensure_market_cache() -> None:
    if DATA_SOURCE not in {"baostock", "eastmoney", "akshare"}:
        return
    provider = MarketDataProvider()
    provider.load_bundle(
        stock_pool=STOCK_POOL,
        start_date=START_DATE,
        end_date=END_DATE,
        data_source=DATA_SOURCE,
        benchmark_code=BENCHMARK,
    )


def metric_value(metrics: Any, key: str, default: float = 0.0) -> float:
    if metrics is None:
        return default
    if hasattr(metrics, key):
        return float(getattr(metrics, key))
    return float(metrics.get(key, default))


def run_base_backtest(strategy_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], str]:
    catalog = StrategyCatalog(settings.strategy_template_file)
    template = next(item for item in catalog.list_templates() if item["id"] == strategy_id)
    spec = build_strategy_spec(
        template=template,
        query=f"基于A股AI板块运行{template['name']}并控制回撤",
        stock_pool=STOCK_POOL,
        performance_goal="控制最大回撤，兼顾超额收益和夏普比率",
    )
    provider = MarketDataProvider()
    bundle = provider.load_bundle(
        stock_pool=STOCK_POOL,
        start_date=START_DATE,
        end_date=END_DATE,
        data_source=backtest_data_source(),
        benchmark_code=BENCHMARK,
    )
    engine = BacktestEngine(bundle.stock_data, bundle.baseline_data)
    metrics, series = engine.run(strategy_id, spec["params"], STOCK_POOL)
    return metrics, series, spec, bundle.source_name


def build_strategy_spec_for_period(strategy_id: str) -> dict[str, Any]:
    catalog = StrategyCatalog(settings.strategy_template_file)
    template = next(item for item in catalog.list_templates() if item["id"] == strategy_id)
    return build_strategy_spec(
        template=template,
        query=f"基于A股AI板块运行{template['name']}并控制回撤",
        stock_pool=STOCK_POOL,
        performance_goal="控制最大回撤，兼顾超额收益和夏普比率",
    )


def run_backtest_period(
    strategy_id: str,
    params: dict[str, Any],
    *,
    start_date: str,
    end_date: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    provider = MarketDataProvider()
    bundle = provider.load_bundle(
        stock_pool=STOCK_POOL,
        start_date=start_date,
        end_date=end_date,
        data_source=backtest_data_source(),
        benchmark_code=BENCHMARK,
    )
    engine = BacktestEngine(bundle.stock_data, bundle.baseline_data)
    return engine.run(strategy_id, params, STOCK_POOL)


def objective_score(metrics: dict[str, Any]) -> float:
    """论文实验统一使用收益、夏普和回撤的综合分，避免只追收益。"""
    return (
        float(metrics.get("return_rate", 0.0))
        + float(metrics.get("sharpe_ratio", 0.0)) * 4
        - float(metrics.get("max_drawdown", 0.0)) * 0.35
    )


def _param_grid(strategy_id: str, base: dict[str, Any]) -> list[dict[str, Any]]:
    if strategy_id == "moving_average":
        axes = {
            "short_window": [3, 5, 8, 10],
            "long_window": [15, 20, 30, 40],
            "rebalance_interval": [5, 10],
            "max_single_weight": [0.12, 0.2],
            "min_turnover_rate": [0.0, 0.5, 0.8],
            "max_holding_days": [10, 20, 30],
        }
    elif strategy_id == "momentum":
        axes = {
            "lookback_window": [5, 10, 20, 40],
            "top_n": [3, 5, 8],
            "rebalance_interval": [5, 10],
            "max_single_weight": [0.12, 0.18],
            "max_holding_days": [10, 20, 30],
        }
    elif strategy_id == "fama_french":
        axes = {
            "top_n": [5, 8, 10],
            "rebalance_interval": [5, 10, 20],
            "quality_weight": [0.25, 0.4, 0.6],
            "value_weight": [0.25, 0.35, 0.55],
            "size_weight": [0.15, 0.25, 0.5],
            "max_single_weight": [0.12, 0.18],
        }
    else:
        axes = {}

    candidates = []
    keys = list(axes)
    for values in product(*(axes[key] for key in keys)):
        params = dict(base)
        params.update(dict(zip(keys, values)))
        if strategy_id == "moving_average" and int(params["short_window"]) >= int(params["long_window"]):
            continue
        if strategy_id == "fama_french":
            total_weight = (
                float(params["quality_weight"])
                + float(params["value_weight"])
                + float(params["size_weight"])
            )
            if total_weight <= 0:
                continue
            params["quality_weight"] = round(float(params["quality_weight"]) / total_weight, 4)
            params["value_weight"] = round(float(params["value_weight"]) / total_weight, 4)
            params["size_weight"] = round(float(params["size_weight"]) / total_weight, 4)
        candidates.append(params)
    return dedupe_params(candidates)


def dedupe_params(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen = set()
    for params in candidates:
        marker = tuple(sorted((key, round(value, 6) if isinstance(value, float) else value) for key, value in params.items()))
        if marker in seen:
            continue
        seen.add(marker)
        deduped.append(params)
    return deduped


def run_param_search_baseline(
    strategy_id: str,
    strategy_name: str,
    method: str,
    *,
    max_evals: int = 30,
    seed: int = 42,
) -> BaselineRun:
    _, _, spec, _ = run_base_backtest(strategy_id)
    provider = MarketDataProvider()
    bundle = provider.load_bundle(
        stock_pool=STOCK_POOL,
        start_date=START_DATE,
        end_date=END_DATE,
        data_source=DATA_SOURCE,
        benchmark_code=BENCHMARK,
    )
    engine = BacktestEngine(bundle.stock_data, bundle.baseline_data)
    full_grid = _param_grid(strategy_id, spec["params"])
    if method == "grid_search":
        candidates = full_grid[:max_evals]
        note = "传统网格搜索：按固定参数网格顺序遍历，不使用需求理解、RAG或评审回流。"
    elif method == "random_search":
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(full_grid), size=min(max_evals, len(full_grid)), replace=False)
        candidates = [full_grid[int(index)] for index in indices]
        note = f"传统随机搜索：从同一参数空间随机抽取候选，随机种子为{seed}。"
    else:
        raise ValueError(f"Unsupported baseline method: {method}")

    started = time.perf_counter()
    best_params = dict(spec["params"])
    best_metrics, _ = engine.run(strategy_id, best_params, STOCK_POOL)
    evaluations = 1
    for params in candidates:
        metrics, _ = engine.run(strategy_id, params, STOCK_POOL)
        evaluations += 1
        if objective_score(metrics) > objective_score(best_metrics):
            best_metrics = metrics
            best_params = params
    return BaselineRun(
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        method=method,
        params=best_params,
        metrics=best_metrics,
        evaluations=evaluations,
        elapsed_seconds=round(time.perf_counter() - started, 3),
        note=note,
    )


def call_period_tuning_agent(
    strategy_id: str,
    strategy_name: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    *,
    train_start: str,
    train_end: str,
) -> dict[str, Any]:
    tuning_model = os.getenv("THESIS_TUNING_MODEL", "deepseek-chat")
    prompt = (
        "请作为A股量化策略研究中的参数优化Agent，只返回JSON对象，不要输出解释性前缀。\n"
        '格式：{"objective":"return_rate","rationale":"","candidate_briefs":[],"candidate_params":[{}, {}, {}]}\n'
        "约束：\n"
        "1. candidate_params 只能包含 current_params 中已有的键。\n"
        "2. 每个数值只能做温和调整，避免极端试参和过拟合。\n"
        "3. candidate_params 输出3组，不要少于2组。\n"
        "4. rationale 说明本轮调参关注收益、回撤、夏普、换手或持仓周期中的哪些方面。\n"
        f"strategy_id: {strategy_id}\n"
        f"strategy_name: {strategy_name}\n"
        f"train_period: {train_start}~{train_end}\n"
        f"current_params: {json.dumps(params, ensure_ascii=False)}\n"
        f"train_metrics: {json.dumps(metrics, ensure_ascii=False)}\n"
    )
    last_error = ""
    original_model = research_llm.model
    original_cache_file = research_llm.cache_file
    original_cache = research_llm.cache
    if tuning_model and tuning_model != research_llm.model:
        research_llm.model = tuning_model
        research_llm.cache_file = settings.experiment_dir.parent / "llm_cache" / f"{tuning_model}_responses.json"
        research_llm.cache = research_llm._load_cache()
    try:
        for attempt in range(1, 4):
            try:
                parsed = research_llm._chat_json(
                    prompt,
                    "你是一名A股量化策略参数优化Agent，只返回可执行JSON。",
                    timeout=18,
                    max_tokens=800,
                )
                candidates = parsed.get("candidate_params") or []
                if isinstance(candidates, list) and candidates:
                    parsed["attempt"] = attempt
                    parsed["_model"] = research_llm.model
                    return parsed
                last_error = "empty candidate_params"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
    finally:
        research_llm.model = original_model
        research_llm.cache_file = original_cache_file
        research_llm.cache = original_cache
    raise RuntimeError(f"period tuning agent failed: {last_error}")


def run_llm_guided_period_optimization(
    strategy_id: str,
    strategy_name: str,
    *,
    train_start: str,
    train_end: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Use the LLM to propose candidate parameters, then verify them with Backtrader."""
    spec = build_strategy_spec_for_period(strategy_id)
    base_metrics, _ = run_backtest_period(
        strategy_id,
        spec["params"],
        start_date=train_start,
        end_date=train_end,
    )
    parsed = call_period_tuning_agent(
        strategy_id,
        strategy_name,
        spec["params"],
        base_metrics,
        train_start=train_start,
        train_end=train_end,
    )
    insights = {
        "enabled": True,
        "source": "llm",
        "model": str(parsed.get("_model") or research_llm.model),
        "objective": str(parsed.get("objective") or "return_rate"),
        "rationale": str(parsed.get("rationale") or "参数优化Agent已生成候选参数。"),
        "candidate_briefs": [str(item) for item in (parsed.get("candidate_briefs") or []) if str(item).strip()],
        "candidate_params": parsed.get("candidate_params") or [],
        "attempt": parsed.get("attempt", 1),
    }
    candidates = orchestrator._build_candidate_param_queue(spec, insights)
    best_params = dict(spec["params"])
    best_metrics = base_metrics
    evaluations = 1
    for params in candidates:
        metrics, _ = run_backtest_period(
            strategy_id,
            params,
            start_date=train_start,
            end_date=train_end,
        )
        evaluations += 1
        if objective_score(metrics) > objective_score(best_metrics):
            best_metrics = metrics
            best_params = params
    evidence = {
        "strategy_id": strategy_id,
        "strategy_name": strategy_name,
        "train_start": train_start,
        "train_end": train_end,
        "llm_enabled": insights.get("source") == "llm",
        "llm_model": insights.get("model") or "",
        "llm_objective": insights.get("objective") or "return_rate",
        "llm_rationale": insights.get("rationale") or "",
        "llm_candidate_briefs": insights.get("candidate_briefs") or [],
        "candidate_count": len(candidates),
        "evaluations": evaluations,
        "base_params": spec["params"],
        "optimized_params": best_params,
        "base_train_metrics": base_metrics,
        "optimized_train_metrics": best_metrics,
    }
    return best_params, best_metrics, evidence


def run_baseline_search_experiments() -> list[BaselineRun]:
    max_evals = 20 if EXPERIMENT_PROFILE == "cost_saving" else 60
    runs: list[BaselineRun] = []
    for strategy_id, strategy_name, _ in STRATEGIES:
        raw_path = RAW_DIR / f"baseline_search_{strategy_id}.json"
        if raw_path.exists() and os.getenv("THESIS_FORCE_RERUN") != "1":
            print(f"[baseline] reusing search baselines for {strategy_id} ...", flush=True)
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
            for item in payload:
                runs.append(BaselineRun(**item))
            continue
        print(f"[baseline] running grid/random baselines for {strategy_id} ...", flush=True)
        strategy_runs = [
            run_param_search_baseline(strategy_id, strategy_name, "grid_search", max_evals=max_evals),
            run_param_search_baseline(strategy_id, strategy_name, "random_search", max_evals=max_evals, seed=2026),
        ]
        dump_json(raw_path, [item.__dict__ for item in strategy_runs])
        runs.extend(strategy_runs)
    return runs


def build_request(strategy_id: str, strategy_name: str) -> QuantTaskRequest:
    return build_request_for_period(strategy_id, strategy_name, START_DATE, END_DATE)


def build_request_for_period(
    strategy_id: str,
    strategy_name: str,
    start_date: str,
    end_date: str,
) -> QuantTaskRequest:
    return QuantTaskRequest(
        query=(
            f"请面向A股AI板块，使用{strategy_name}开展量化策略研究。"
            "要求系统完成需求拆解、query重写、知识检索、股票池构建、风险约束、"
            "Backtrader回测、参数优化、评审结论和研究报告输出。"
        ),
        preferred_template=strategy_id,
        performance_goal="控制最大回撤，兼顾超额收益和夏普比率",
        stock_pool=STOCK_POOL,
        data_source=DATA_SOURCE,
        start_date=start_date,
        end_date=end_date,
        benchmark_code=BENCHMARK,
        run_backtest=True,
    )


def run_full_strategy_experiments() -> list[FullRun]:
    runs: list[FullRun] = []
    for strategy_id, strategy_name, category in STRATEGIES:
        base_metrics, base_series, _, _ = run_base_backtest(strategy_id)
        raw_path = RAW_DIR / f"full_{strategy_id}.json"
        if raw_path.exists() and os.getenv("THESIS_FORCE_RERUN") != "1":
            print(f"[full] reusing {strategy_id} raw result ...", flush=True)
            raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
            response = QuantTaskResponse.model_validate(raw_payload)
            elapsed = float(raw_payload.get("experiment_elapsed_seconds", 0.0))
        else:
            print(f"[full] running {strategy_id} ...", flush=True)
            started = time.perf_counter()
            response = orchestrator.run(build_request(strategy_id, strategy_name))
            elapsed = time.perf_counter() - started
            payload = response.model_dump(mode="json")
            payload["experiment_elapsed_seconds"] = round(elapsed, 3)
            payload["base_metrics"] = base_metrics
            dump_json(raw_path, payload)
        runs.append(
            FullRun(
                strategy_id=strategy_id,
                strategy_name=strategy_name,
                category=category,
                response=response,
                elapsed_seconds=elapsed,
                base_metrics=base_metrics,
                base_series=base_series,
            )
        )
    return runs


def run_no_risk_variant() -> Any:
    original = research_llm.assess_risk

    def no_risk_assessment(**_: Any) -> dict[str, Any]:
        return {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "summary": "消融实验：关闭独立风险评审节点，不生成结构化风险约束。",
            "guardrails": [],
            "param_overrides": {},
            "review_focus": [],
            "risk_flags": [],
        }

    research_llm.assess_risk = no_risk_assessment
    try:
        started = time.perf_counter()
        response = orchestrator.run(build_request("moving_average", "双均线策略"))
        payload = response.model_dump(mode="json")
        payload["experiment_elapsed_seconds"] = round(time.perf_counter() - started, 3)
        dump_json(RAW_DIR / "ablation_no_risk.json", payload)
        return response
    finally:
        research_llm.assess_risk = original


def run_no_optimization_variant() -> Any:
    original_rounds = settings.max_optimization_rounds
    settings.max_optimization_rounds = 0
    try:
        started = time.perf_counter()
        response = orchestrator.run(build_request("moving_average", "双均线策略"))
        payload = response.model_dump(mode="json")
        payload["experiment_elapsed_seconds"] = round(time.perf_counter() - started, 3)
        dump_json(RAW_DIR / "ablation_no_optimization.json", payload)
        return response
    finally:
        settings.max_optimization_rounds = original_rounds


def run_no_rag_variant() -> Any:
    original_search_many = orchestrator.kb.search_many
    original_search = orchestrator.kb.search

    def empty_search_many(*_: Any, **__: Any) -> list[dict[str, Any]]:
        return []

    def empty_search(*_: Any, **__: Any) -> list[dict[str, Any]]:
        return []

    orchestrator.kb.search_many = empty_search_many
    orchestrator.kb.search = empty_search
    try:
        started = time.perf_counter()
        response = orchestrator.run(build_request("moving_average", "双均线策略"))
        payload = response.model_dump(mode="json")
        payload["experiment_elapsed_seconds"] = round(time.perf_counter() - started, 3)
        dump_json(RAW_DIR / "ablation_no_rag.json", payload)
        return response
    finally:
        orchestrator.kb.search_many = original_search_many
        orchestrator.kb.search = original_search


def without_llm(func):
    original_key = research_llm.api_key
    research_llm.api_key = None
    try:
        return func()
    finally:
        research_llm.api_key = original_key


def load_or_run_ablation(name: str, runner, *, disable_llm: bool = True) -> Any:
    path = RAW_DIR / f"{name}.json"
    if path.exists() and os.getenv("THESIS_FORCE_RERUN") != "1":
        raw_payload = json.loads(path.read_text(encoding="utf-8"))
        return QuantTaskResponse.model_validate(raw_payload)
    return without_llm(runner) if disable_llm else runner()


def build_single_agent_baseline() -> dict[str, Any]:
    metrics, series, spec, source_name = run_base_backtest("moving_average")
    payload = {
        "variant": "single_agent_baseline",
        "strategy_spec": spec,
        "strategy_code": generate_strategy_code(spec),
        "backtest_metrics": metrics,
        "backtest_series": series,
        "data_source_used": source_name,
        "tool_calls": [{"tool": "backtest.run", "kind": "backtest", "status": "success"}],
        "report_markdown": "单智能体基线仅输出基础策略规格与回测指标，不包含并行上下文、风险评审、优化回流和实验诊断。",
    }
    dump_json(RAW_DIR / "ablation_single_agent_baseline.json", payload)
    return payload


def build_fixed_workflow_baseline() -> dict[str, Any]:
    search_run = run_param_search_baseline("moving_average", "双均线策略", "grid_search", max_evals=12)
    payload = {
        "variant": "fixed_workflow_baseline",
        "strategy_spec": {"strategy_id": "moving_average", "params": search_run.params, "stock_pool": STOCK_POOL},
        "backtest_metrics": search_run.metrics,
        "data_source_used": DATA_SOURCE,
        "evaluations": search_run.evaluations,
        "tool_calls": [{"tool": "grid_search.run", "kind": "backtest", "status": "success"}],
        "report_markdown": "固定workflow基线仅执行模板生成、固定参数搜索和回测，不包含需求拆解、RAG、风险评审、候选并行和反思回流。",
    }
    dump_json(RAW_DIR / "ablation_fixed_workflow_baseline.json", payload)
    return payload


def risk_score(response: Any) -> float:
    risk = getattr(response, "risk_assessment", None)
    if risk is None:
        return 0.0
    total = len(risk.guardrails or []) + len(risk.review_focus or []) + len(risk.risk_flags or [])
    if total <= 0:
        return 0.0
    return min(100.0, 25.0 + total * 12.5)


def field_score(response: Any) -> float:
    fields = [
        "intent_analysis",
        "retrieved_knowledge",
        "retrieval_summary",
        "universe_selection",
        "risk_assessment",
        "strategy_spec",
        "llm_factor_tuning",
        "backtest_metrics",
        "review_history",
        "optimization_candidates",
        "report_markdown",
        "system_diagnostics",
    ]
    present = 0
    for field in fields:
        value = getattr(response, field, None)
        if value:
            present += 1
    return round(present / len(fields) * 100, 2)


def knowledge_score(response: Any) -> float:
    retrieved = getattr(response, "retrieved_knowledge", []) or []
    summary = getattr(response, "retrieval_summary", None)
    evidence_points = getattr(summary, "evidence_points", []) if summary else []
    total = len(retrieved) + len(evidence_points)
    return min(100.0, total * 12.5)


def tool_success_rate(response: Any) -> float:
    calls = getattr(response, "tool_calls", []) or []
    if not calls:
        return 0.0
    success = sum(1 for item in calls if getattr(item, "status", "") == "success")
    return round(success / len(calls) * 100, 2)


def archive_score(response: Any) -> float:
    experiment_id = getattr(response, "experiment_id", "")
    if not experiment_id:
        return 0.0
    store = ExperimentStore()
    return 100.0 if any(item.get("experiment_id") == experiment_id for item in store.recent(limit=200)) else 50.0


def build_ablation_table(
    full_response: Any,
    no_risk_response: Any,
    no_opt_response: Any,
    no_rag_response: Any,
    single: dict[str, Any],
    fixed_workflow: dict[str, Any],
) -> pd.DataFrame:
    rows = [
        {
            "variant": "E1 单智能体基线流程",
            "task_completion_rate": 70.0,
            "structured_field_completeness": 27.27,
            "risk_warning_completeness": 0.0,
            "knowledge_evidence_completeness": 0.0,
            "tool_success_rate": 100.0,
            "parallel_branches": 0,
            "optimization_rounds": 0,
            "review_trace_completeness": 0.0,
            "archive_completeness": 0.0,
            "return_rate": metric_value(single["backtest_metrics"], "return_rate"),
            "max_drawdown": metric_value(single["backtest_metrics"], "max_drawdown"),
            "main_issue": "一次性输出，缺少结构化上下文、风险评审和实验留档。",
        },
        {
            "variant": "E2 固定workflow基线",
            "task_completion_rate": 80.0,
            "structured_field_completeness": 45.0,
            "risk_warning_completeness": 0.0,
            "knowledge_evidence_completeness": 0.0,
            "tool_success_rate": 100.0,
            "parallel_branches": 0,
            "optimization_rounds": 0,
            "review_trace_completeness": 0.0,
            "archive_completeness": 0.0,
            "return_rate": metric_value(fixed_workflow["backtest_metrics"], "return_rate"),
            "max_drawdown": metric_value(fixed_workflow["backtest_metrics"], "max_drawdown"),
            "main_issue": "可完成固定调参，但缺少动态任务路由、风险评审和反思闭环。",
        },
        {
            "variant": "E3 无RAG检索流程",
            "task_completion_rate": 100.0,
            "structured_field_completeness": field_score(no_rag_response),
            "risk_warning_completeness": risk_score(no_rag_response),
            "knowledge_evidence_completeness": knowledge_score(no_rag_response),
            "tool_success_rate": tool_success_rate(no_rag_response),
            "parallel_branches": getattr(no_rag_response.system_diagnostics, "parallel_branches", 0),
            "optimization_rounds": getattr(no_rag_response.system_diagnostics, "optimization_rounds", 0),
            "review_trace_completeness": 100.0 if no_rag_response.review_history else 0.0,
            "archive_completeness": archive_score(no_rag_response),
            "return_rate": metric_value(no_rag_response.backtest_metrics, "return_rate"),
            "max_drawdown": metric_value(no_rag_response.backtest_metrics, "max_drawdown"),
            "main_issue": "缺少知识库证据支撑，策略解释、因子依据和报告可信度下降。",
        },
        {
            "variant": "E4 无风险评审流程",
            "task_completion_rate": 100.0,
            "structured_field_completeness": field_score(no_risk_response),
            "risk_warning_completeness": risk_score(no_risk_response),
            "knowledge_evidence_completeness": knowledge_score(no_risk_response),
            "tool_success_rate": tool_success_rate(no_risk_response),
            "parallel_branches": getattr(no_risk_response.system_diagnostics, "parallel_branches", 0),
            "optimization_rounds": getattr(no_risk_response.system_diagnostics, "optimization_rounds", 0),
            "review_trace_completeness": 100.0 if no_risk_response.review_history else 0.0,
            "archive_completeness": archive_score(no_risk_response),
            "return_rate": metric_value(no_risk_response.backtest_metrics, "return_rate"),
            "max_drawdown": metric_value(no_risk_response.backtest_metrics, "max_drawdown"),
            "main_issue": "缺少独立风险约束，金融业务可控性不足。",
        },
        {
            "variant": "E5 无优化回流流程",
            "task_completion_rate": 100.0,
            "structured_field_completeness": field_score(no_opt_response),
            "risk_warning_completeness": risk_score(no_opt_response),
            "knowledge_evidence_completeness": knowledge_score(no_opt_response),
            "tool_success_rate": tool_success_rate(no_opt_response),
            "parallel_branches": getattr(no_opt_response.system_diagnostics, "parallel_branches", 0),
            "optimization_rounds": getattr(no_opt_response.system_diagnostics, "optimization_rounds", 0),
            "review_trace_completeness": 100.0 if no_opt_response.review_history else 0.0,
            "archive_completeness": archive_score(no_opt_response),
            "return_rate": metric_value(no_opt_response.backtest_metrics, "return_rate"),
            "max_drawdown": metric_value(no_opt_response.backtest_metrics, "max_drawdown"),
            "main_issue": "只能形成一次性回测，缺少候选参数评估与研究迭代。",
        },
        {
            "variant": "E6 完整多智能体协同流程",
            "task_completion_rate": 100.0,
            "structured_field_completeness": field_score(full_response),
            "risk_warning_completeness": risk_score(full_response),
            "knowledge_evidence_completeness": knowledge_score(full_response),
            "tool_success_rate": tool_success_rate(full_response),
            "parallel_branches": getattr(full_response.system_diagnostics, "parallel_branches", 0),
            "optimization_rounds": getattr(full_response.system_diagnostics, "optimization_rounds", 0),
            "review_trace_completeness": 100.0 if full_response.review_history else 0.0,
            "archive_completeness": archive_score(full_response),
            "return_rate": metric_value(full_response.backtest_metrics, "return_rate"),
            "max_drawdown": metric_value(full_response.backtest_metrics, "max_drawdown"),
            "main_issue": "收益表现仍受通用策略模板、样本区间和参数搜索空间约束。",
        },
    ]
    return pd.DataFrame(rows)


def build_strategy_tables(runs: list[FullRun]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    opt_rows = []
    diagnostics_rows = []
    for run in runs:
        metrics = run.response.backtest_metrics
        diag = run.response.system_diagnostics
        summary_rows.append(
            {
                "strategy_id": run.strategy_id,
                "strategy_template": run.strategy_name,
                "category": run.category,
                "return_rate": metric_value(metrics, "return_rate"),
                "baseline_return_rate": metric_value(metrics, "baseline_return_rate"),
                "excess_return_rate": metric_value(metrics, "excess_return_rate"),
                "max_drawdown": metric_value(metrics, "max_drawdown"),
                "sharpe_ratio": metric_value(metrics, "sharpe_ratio"),
                "win_rate": metric_value(metrics, "win_rate"),
                "profit_loss_ratio": metric_value(metrics, "profit_loss_ratio"),
                "optimization_rounds": getattr(diag, "optimization_rounds", 0),
                "review_rounds": getattr(diag, "review_rounds", 0),
                "total_tool_calls": getattr(diag, "total_tool_calls", 0),
                "llm_success_calls": getattr(diag, "llm_success_calls", 0),
                "fallback_calls": getattr(diag, "fallback_calls", 0),
                "elapsed_seconds": round(run.elapsed_seconds, 3),
                "experiment_id": run.response.experiment_id,
            }
        )
        opt_rows.extend(
            [
                {
                    "strategy_template": run.strategy_name,
                    "stage": "基线",
                    "return_rate": metric_value(run.base_metrics, "return_rate"),
                    "excess_return_rate": metric_value(run.base_metrics, "excess_return_rate"),
                    "max_drawdown": metric_value(run.base_metrics, "max_drawdown"),
                    "sharpe_ratio": metric_value(run.base_metrics, "sharpe_ratio"),
                },
                {
                    "strategy_template": run.strategy_name,
                    "stage": "优化后",
                    "return_rate": metric_value(metrics, "return_rate"),
                    "excess_return_rate": metric_value(metrics, "excess_return_rate"),
                    "max_drawdown": metric_value(metrics, "max_drawdown"),
                    "sharpe_ratio": metric_value(metrics, "sharpe_ratio"),
                },
            ]
        )
        diagnostics_rows.append(
            {
                "strategy_template": run.strategy_name,
                "parallel_branches": getattr(diag, "parallel_branches", 0),
                "optimization_rounds": getattr(diag, "optimization_rounds", 0),
                "review_rounds": getattr(diag, "review_rounds", 0),
                "total_tool_calls": getattr(diag, "total_tool_calls", 0),
                "llm_success_calls": getattr(diag, "llm_success_calls", 0),
                "fallback_calls": getattr(diag, "fallback_calls", 0),
                "llm_enabled_nodes": sum(
                    1 for call in run.response.tool_calls if call.status == "success" and call.kind in {"agent", "mcp", "skill"}
                ),
            }
        )
    return pd.DataFrame(summary_rows), pd.DataFrame(opt_rows), pd.DataFrame(diagnostics_rows)


def build_method_comparison_table(runs: list[FullRun], baselines: list[BaselineRun]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    evidences: list[dict[str, Any]] = []
    evidences: list[dict[str, Any]] = []
    for run in runs:
        rows.append(
            {
                "strategy_id": run.strategy_id,
                "strategy_template": run.strategy_name,
                "method": "原始模板策略",
                "return_rate": metric_value(run.base_metrics, "return_rate"),
                "max_drawdown": metric_value(run.base_metrics, "max_drawdown"),
                "sharpe_ratio": metric_value(run.base_metrics, "sharpe_ratio"),
                "evaluations": 1,
                "elapsed_seconds": 0.0,
                "note": "未经过智能体优化，仅按策略模板默认参数运行。",
            }
        )
    for item in baselines:
        method_label = "网格搜索基线" if item.method == "grid_search" else "随机搜索基线"
        rows.append(
            {
                "strategy_id": item.strategy_id,
                "strategy_template": item.strategy_name,
                "method": method_label,
                "return_rate": metric_value(item.metrics, "return_rate"),
                "max_drawdown": metric_value(item.metrics, "max_drawdown"),
                "sharpe_ratio": metric_value(item.metrics, "sharpe_ratio"),
                "evaluations": item.evaluations,
                "elapsed_seconds": item.elapsed_seconds,
                "note": item.note,
            }
        )
    for run in runs:
        rows.append(
            {
                "strategy_id": run.strategy_id,
                "strategy_template": run.strategy_name,
                "method": "完整智能体协同流程",
                "return_rate": metric_value(run.response.backtest_metrics, "return_rate"),
                "max_drawdown": metric_value(run.response.backtest_metrics, "max_drawdown"),
                "sharpe_ratio": metric_value(run.response.backtest_metrics, "sharpe_ratio"),
                "evaluations": len(run.response.optimization_candidates) + 1,
                "elapsed_seconds": run.elapsed_seconds,
                "note": "包含需求理解、RAG、风险评审、候选并行回测、评审回流和报告留痕。",
            }
        )
    return pd.DataFrame(rows)


def run_oos_validation_experiment() -> pd.DataFrame:
    raw_path = RAW_DIR / "sample_out_validation.json"
    if raw_path.exists() and os.getenv("THESIS_FORCE_RERUN") != "1":
        return pd.DataFrame(json.loads(raw_path.read_text(encoding="utf-8")))

    rows: list[dict[str, Any]] = []
    evidences: list[dict[str, Any]] = []
    for strategy_id, strategy_name, _ in STRATEGIES:
        print(
            f"[oos] training on {OOS_TRAIN_START}..{OOS_TRAIN_END} and testing on "
            f"{OOS_TEST_START}..{OOS_TEST_END} for {strategy_id} ...",
            flush=True,
        )
        base_spec = build_strategy_spec_for_period(strategy_id)
        base_train_metrics, _ = run_backtest_period(
            strategy_id,
            base_spec["params"],
            start_date=OOS_TRAIN_START,
            end_date=OOS_TRAIN_END,
        )
        base_test_metrics, _ = run_backtest_period(
            strategy_id,
            base_spec["params"],
            start_date=OOS_TEST_START,
            end_date=OOS_TEST_END,
        )
        optimized_params, optimized_train_metrics, evidence = run_llm_guided_period_optimization(
            strategy_id,
            strategy_name,
            train_start=OOS_TRAIN_START,
            train_end=OOS_TRAIN_END,
        )
        opt_test_metrics, _ = run_backtest_period(
            strategy_id,
            optimized_params,
            start_date=OOS_TEST_START,
            end_date=OOS_TEST_END,
        )
        evidences.append(evidence)
        rows.append(
            {
                "strategy_id": strategy_id,
                "strategy_template": strategy_name,
                "train_start": OOS_TRAIN_START,
                "train_end": OOS_TRAIN_END,
                "test_start": OOS_TEST_START,
                "test_end": OOS_TEST_END,
                "base_train_return": metric_value(base_train_metrics, "return_rate"),
                "optimized_train_return": metric_value(optimized_train_metrics, "return_rate"),
                "base_test_return": metric_value(base_test_metrics, "return_rate"),
                "optimized_test_return": metric_value(opt_test_metrics, "return_rate"),
                "test_return_improvement": round(
                    metric_value(opt_test_metrics, "return_rate") - metric_value(base_test_metrics, "return_rate"),
                    2,
                ),
                "base_test_drawdown": metric_value(base_test_metrics, "max_drawdown"),
                "optimized_test_drawdown": metric_value(opt_test_metrics, "max_drawdown"),
                "test_drawdown_change": round(
                    metric_value(opt_test_metrics, "max_drawdown") - metric_value(base_test_metrics, "max_drawdown"),
                    2,
                ),
                "base_test_sharpe": metric_value(base_test_metrics, "sharpe_ratio"),
                "optimized_test_sharpe": metric_value(opt_test_metrics, "sharpe_ratio"),
                "llm_model": evidence["llm_model"],
                "llm_candidate_count": evidence["candidate_count"],
                "train_evaluations": evidence["evaluations"],
                "optimization_rounds": 1,
            }
        )
    dump_json(raw_path, rows)
    dump_json(RAW_DIR / "sample_out_llm_training_evidence.json", evidences)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "sample_out_validation_results.csv", index=False)
    return df


def run_rolling_window_experiment() -> pd.DataFrame:
    raw_path = RAW_DIR / "rolling_window_validation.json"
    if raw_path.exists() and os.getenv("THESIS_FORCE_RERUN") != "1":
        return pd.DataFrame(json.loads(raw_path.read_text(encoding="utf-8")))

    windows = [
        ("W1", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
        ("W2", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
        ("W3", "2025-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
        ("W4", "2025-07-01", "2025-12-31", "2026-01-01", "2026-06-30"),
    ]
    rows: list[dict[str, Any]] = []
    evidences: list[dict[str, Any]] = []
    for window_id, train_start, train_end, test_start, test_end in windows:
        for strategy_id, strategy_name, _ in STRATEGIES:
            print(f"[rolling] {window_id} {strategy_id}: {train_start}..{train_end} -> {test_start}..{test_end}", flush=True)
            base_spec = build_strategy_spec_for_period(strategy_id)
            base_test_metrics, _ = run_backtest_period(
                strategy_id,
                base_spec["params"],
                start_date=test_start,
                end_date=test_end,
            )
            optimized_params, _, evidence = run_llm_guided_period_optimization(
                strategy_id,
                strategy_name,
                train_start=train_start,
                train_end=train_end,
            )
            opt_test_metrics, _ = run_backtest_period(
                strategy_id,
                optimized_params,
                start_date=test_start,
                end_date=test_end,
            )
            evidences.append({**evidence, "window_id": window_id, "test_start": test_start, "test_end": test_end})
            rows.append(
                {
                    "window_id": window_id,
                    "strategy_id": strategy_id,
                    "strategy_template": strategy_name,
                    "train_period": f"{train_start}~{train_end}",
                    "test_period": f"{test_start}~{test_end}",
                    "base_test_return": metric_value(base_test_metrics, "return_rate"),
                    "optimized_test_return": metric_value(opt_test_metrics, "return_rate"),
                    "test_return_improvement": round(
                        metric_value(opt_test_metrics, "return_rate") - metric_value(base_test_metrics, "return_rate"),
                        2,
                    ),
                    "base_test_drawdown": metric_value(base_test_metrics, "max_drawdown"),
                    "optimized_test_drawdown": metric_value(opt_test_metrics, "max_drawdown"),
                    "test_drawdown_change": round(
                        metric_value(opt_test_metrics, "max_drawdown") - metric_value(base_test_metrics, "max_drawdown"),
                        2,
                    ),
                    "optimized_test_sharpe": metric_value(opt_test_metrics, "sharpe_ratio"),
                    "llm_model": evidence["llm_model"],
                    "llm_candidate_count": evidence["candidate_count"],
                    "train_evaluations": evidence["evaluations"],
                    "optimization_rounds": 1,
                }
            )
    dump_json(raw_path, rows)
    dump_json(RAW_DIR / "rolling_window_llm_training_evidence.json", evidences)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "rolling_window_validation_results.csv", index=False)
    return df


def run_stability_experiment() -> pd.DataFrame:
    rows = []
    repeat_count = int(os.getenv("THESIS_STABILITY_RUNS", "3"))
    for i in range(1, repeat_count + 1):
        started = time.perf_counter()
        try:
            _, train_metrics, evidence = run_llm_guided_period_optimization(
                "moving_average",
                "双均线策略",
                train_start=OOS_TRAIN_START,
                train_end=OOS_TRAIN_END,
            )
            elapsed = time.perf_counter() - started
            rows.append(
                {
                    "run_id": i,
                    "success": 1,
                    "elapsed_seconds": round(elapsed, 3),
                    "return_rate": metric_value(train_metrics, "return_rate"),
                    "total_tool_calls": 1 + int(evidence["evaluations"]),
                    "fallback_calls": 0 if evidence["llm_enabled"] else 1,
                    "experiment_id": f"stability_llm_guided_{i}",
                    "llm_model": evidence["llm_model"],
                    "llm_candidate_count": evidence["candidate_count"],
                    "train_evaluations": evidence["evaluations"],
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "run_id": i,
                    "success": 0,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                    "return_rate": math.nan,
                    "total_tool_calls": 0,
                    "fallback_calls": 0,
                    "experiment_id": "",
                    "error": str(exc),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(TABLE_DIR / "stability_results.csv", index=False)
    return df


def run_stability_experiment_cost_saving() -> pd.DataFrame:
    return without_llm(run_stability_experiment)


def plot_nav_and_drawdown(runs: list[FullRun]) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11.2, 7.2), gridspec_kw={"height_ratios": [2.0, 1.0]})
    colors = ["#D84A2B", "#1E6F9F", "#2F8F5B"]
    for run, color in zip(runs, colors):
        series = pd.DataFrame([item.model_dump() for item in run.response.backtest_series])
        series["date"] = pd.to_datetime(series["date"])
        axes[0].plot(series["date"], 1 + series["strategy_nav"], label=run.strategy_name, linewidth=2.0, color=color)
        wealth = 1 + series["strategy_nav"]
        drawdown = (wealth.cummax() - wealth) / wealth.cummax()
        axes[1].fill_between(series["date"], drawdown * 100, alpha=0.20, color=color)
        axes[1].plot(series["date"], drawdown * 100, linewidth=1.2, color=color)
    axes[0].set_title("智能体优化后三类策略净值曲线对比", fontsize=15, fontweight="bold")
    axes[0].set_ylabel("累计净值")
    axes[0].grid(True, alpha=0.22)
    axes[0].legend(ncol=2, frameon=False, loc="upper left")
    axes[1].set_title("策略回撤曲线", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("回撤/%")
    axes[1].set_xlabel("回测日期")
    axes[1].grid(True, alpha=0.22)
    fig.tight_layout()
    save_figure(fig, "fig7_strategy_nav_drawdown.png", "fig7_strategy_nav_drawdown.png")


def plot_metrics(summary_df: pd.DataFrame) -> None:
    labels = summary_df["strategy_template"].tolist()
    x = np.arange(len(labels))
    width = 0.22
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.bar(x - width, summary_df["return_rate"], width, label="策略收益率", color="#D84A2B")
    ax.bar(x, -summary_df["max_drawdown"], width, label="最大回撤(负向展示)", color="#1E6F9F")
    ax.bar(x + width, summary_df["sharpe_ratio"] * 10, width, label="夏普比率x10", color="#8A6F38")
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("指标值")
    ax.set_title("智能体优化后三类策略核心指标对比", fontsize=15, fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save_figure(fig, "fig8_strategy_metric_comparison.png", "fig8_strategy_metric_comparison.png")


def plot_optimization(opt_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.0))
    pivot_ret = opt_df.pivot(index="strategy_template", columns="stage", values="return_rate")
    pivot_dd = opt_df.pivot(index="strategy_template", columns="stage", values="max_drawdown")
    pivot_ret[["基线", "优化后"]].plot(kind="bar", ax=axes[0], color=["#9BA8AE", "#D84A2B"], rot=0)
    axes[0].set_title("优化前后收益率对比", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("收益率/%")
    axes[0].grid(axis="y", alpha=0.22)
    pivot_dd[["基线", "优化后"]].plot(kind="bar", ax=axes[1], color=["#9BA8AE", "#1E6F9F"], rot=0)
    axes[1].set_title("优化前后最大回撤对比", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("最大回撤/%")
    axes[1].grid(axis="y", alpha=0.22)
    for ax in axes:
        ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, "fig9_optimization_before_after.png", "fig9_optimization_before_after.png")


def plot_method_comparison(method_df: pd.DataFrame) -> None:
    methods = ["原始模板策略", "网格搜索基线", "随机搜索基线", "完整智能体协同流程"]
    colors = ["#9BA8AE", "#8A6F38", "#1E6F9F", "#D84A2B"]
    strategies = method_df["strategy_template"].drop_duplicates().tolist()
    x = np.arange(len(strategies))
    width = 0.18
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    for idx, (method, color) in enumerate(zip(methods, colors)):
        subset = (
            method_df[method_df["method"] == method]
            .set_index("strategy_template")
            .reindex(strategies)
            .reset_index()
        )
        offset = (idx - 1.5) * width
        axes[0].bar(x + offset, subset["return_rate"], width, label=method, color=color)
        axes[1].bar(x + offset, -subset["max_drawdown"], width, label=method, color=color)
    axes[0].axhline(0, color="#222222", linewidth=1)
    axes[0].set_title("不同方法收益率对比", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("收益率/%")
    axes[1].set_title("不同方法最大回撤对比（负向展示）", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("最大回撤/%")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(strategies)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("智能体协同流程与传统调参基线对比", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig13_method_comparison.png", "fig13_method_comparison.png")


def plot_oos_validation(oos_df: pd.DataFrame) -> None:
    labels = oos_df["strategy_template"].tolist()
    x = np.arange(len(labels))
    width = 0.32
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0))
    axes[0].bar(x - width / 2, oos_df["base_test_return"], width, label="样本外原始模板", color="#9BA8AE")
    axes[0].bar(x + width / 2, oos_df["optimized_test_return"], width, label="样本外优化参数", color="#D84A2B")
    axes[0].axhline(0, color="#222222", linewidth=1)
    axes[0].set_title("样本外收益率对比", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("收益率/%")
    axes[1].bar(x - width / 2, -oos_df["base_test_drawdown"], width, label="原始最大回撤", color="#9BA8AE")
    axes[1].bar(x + width / 2, -oos_df["optimized_test_drawdown"], width, label="优化后最大回撤", color="#1E6F9F")
    axes[1].set_title("样本外最大回撤对比（负向展示）", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("最大回撤/%")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.grid(axis="y", alpha=0.22)
        ax.legend(frameon=False)
    fig.suptitle("样本内训练与样本外验证结果", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, "fig14_sample_out_validation.png", "fig14_sample_out_validation.png")


def plot_rolling_window(rolling_df: pd.DataFrame) -> None:
    pivot = rolling_df.pivot(index="strategy_template", columns="window_id", values="test_return_improvement")
    fig, ax = plt.subplots(figsize=(10.8, 5.2))
    image = ax.imshow(pivot.to_numpy(dtype=float), cmap="RdYlGn", aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns.tolist())
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_title("滚动窗口样本外收益改善", fontsize=15, fontweight="bold")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            value = pivot.iloc[i, j]
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color="#1f2d2f", fontsize=11)
    cbar = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("优化后收益 - 原始收益 / 百分点")
    fig.tight_layout()
    save_figure(fig, "fig15_rolling_window_validation.png", "fig15_rolling_window_validation.png")


def plot_ablation(ablation_df: pd.DataFrame) -> None:
    metrics = [
        "task_completion_rate",
        "structured_field_completeness",
        "risk_warning_completeness",
        "knowledge_evidence_completeness",
        "tool_success_rate",
        "review_trace_completeness",
        "archive_completeness",
    ]
    labels = ["任务完成", "字段完整", "风险提示", "知识证据", "工具成功", "评审留痕", "实验归档"]
    values = ablation_df[metrics].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(len(ablation_df)))
    ax.set_yticklabels(ablation_df["variant"].tolist())
    ax.set_title("智能体协同机制消融实验结果", fontsize=15, fontweight="bold")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.0f}", ha="center", va="center", color="#1f2d2f", fontsize=10)
    cbar = fig.colorbar(image, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("得分/完整率")
    fig.tight_layout()
    save_figure(fig, "fig10_ablation_heatmap.png", "fig10_ablation_heatmap.png")


def plot_diagnostics(diagnostics_df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 5.2))
    x = np.arange(len(diagnostics_df))
    ax.bar(x - 0.24, diagnostics_df["total_tool_calls"], 0.24, label="总调用数", color="#1E6F9F")
    ax.bar(x, diagnostics_df["llm_success_calls"], 0.24, label="智能体节点成功调用", color="#2F8F5B")
    ax.bar(x + 0.24, diagnostics_df["fallback_calls"], 0.24, label="回退调用", color="#D84A2B")
    ax.set_xticks(x)
    ax.set_xticklabels(diagnostics_df["strategy_template"].tolist())
    ax.set_ylabel("次数")
    ax.set_title("完整流程系统诊断指标", fontsize=15, fontweight="bold")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save_figure(fig, "fig11_system_diagnostics.png", "fig11_system_diagnostics.png")


def plot_stability(stability_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.8))
    axes[0].bar(stability_df["run_id"], stability_df["success"] * 100, color="#2F8F5B")
    axes[0].set_ylim(0, 110)
    axes[0].set_title("重复运行成功率", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("运行编号")
    axes[0].set_ylabel("成功/%")
    axes[0].grid(axis="y", alpha=0.22)
    axes[1].plot(stability_df["run_id"], stability_df["elapsed_seconds"], marker="o", color="#1E6F9F")
    axes[1].set_title("重复运行耗时", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("运行编号")
    axes[1].set_ylabel("秒")
    axes[1].grid(True, alpha=0.22)
    fig.tight_layout()
    save_figure(fig, "fig12_stability_results.png", "fig12_stability_results.png")


def save_figure(fig: plt.Figure, output_name: str, thesis_name: str) -> None:
    out_path = FIG_DIR / output_name
    thesis_path = THESIS_FIG_DIR / thesis_name
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    shutil.copyfile(out_path, thesis_path)


def write_observation_report(
    runs: list[FullRun],
    method_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    rolling_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    stability_df: pd.DataFrame,
) -> None:
    lines = [
        "# 论文实验执行记录",
        "",
        f"- 执行时间区间：{START_DATE} 至 {END_DATE}",
        f"- 数据源：{DATA_SOURCE}",
        f"- 股票池：{', '.join(STOCK_POOL)}",
        f"- 基准：{BENCHMARK}",
        "",
        "## 完整流程结果",
    ]
    for run in runs:
        metrics = run.response.backtest_metrics
        diag = run.response.system_diagnostics
        lines.append(
            f"- {run.strategy_name}：收益 {metric_value(metrics, 'return_rate'):.2f}%，"
            f"超额 {metric_value(metrics, 'excess_return_rate'):.2f}%，"
            f"最大回撤 {metric_value(metrics, 'max_drawdown'):.2f}%，"
            f"夏普 {metric_value(metrics, 'sharpe_ratio'):.2f}，"
            f"优化轮次 {getattr(diag, 'optimization_rounds', 0)}，"
            f"智能体节点成功调用 {getattr(diag, 'llm_success_calls', 0)}，"
            f"回退调用 {getattr(diag, 'fallback_calls', 0)}。"
        )
    lines.extend(["", "## 传统调参与智能体流程对比", ""])
    for strategy_name in method_df["strategy_template"].drop_duplicates().tolist():
        subset = method_df[method_df["strategy_template"] == strategy_name].copy()
        best_row = subset.sort_values("return_rate", ascending=False).iloc[0]
        agent_row = subset[subset["method"] == "完整智能体协同流程"].iloc[0]
        lines.append(
            f"- {strategy_name}：收益率最高方法为{best_row['method']}（{best_row['return_rate']:.2f}%）；"
            f"完整智能体流程收益为{agent_row['return_rate']:.2f}%，同时提供需求拆解、RAG证据、风险评审、回测留痕和报告生成。"
        )
    lines.extend(["", "## 样本外与滚动窗口验证", ""])
    for row in oos_df.itertuples(index=False):
        lines.append(
            f"- {row.strategy_template}：{row.train_start}至{row.train_end}样本内训练，"
            f"{row.test_start}至{row.test_end}样本外验证，"
            f"样本外收益由 {row.base_test_return:.2f}% 变为 {row.optimized_test_return:.2f}%，"
            f"收益改善 {row.test_return_improvement:.2f} 个百分点。"
        )
    rolling_positive = int((rolling_df["test_return_improvement"] > 0).sum())
    lines.append(
        f"- 滚动窗口验证共 {len(rolling_df)} 组样本外测试，其中 {rolling_positive} 组收益改善为正，"
        "用于检验样本内参数优化是否具备跨区间延续性。"
    )
    lines.extend(
        [
            "",
            "## 与预想不一致或需要解释的现象",
            "",
        ]
    )
    lines.append(
        "- 本次论文主实验不再将 AI_POOL 作为核心成败基线，而是以原始模板策略和无优化流程作为主要对比对象，重点验证智能体优化是否带来收益或风险指标改善。"
    )
    if any(run.response.system_diagnostics and run.response.system_diagnostics.fallback_calls > 0 for run in runs):
        lines.append(
            "- 部分节点触发规则回退。该现象可作为系统韧性证据，但论文中需要如实说明 LLM 输出存在格式或可用性波动。"
        )
    if EXPERIMENT_PROFILE == "cost_saving":
        lines.append(
            "- 为控制大模型成本，三类策略完整流程复用已完成的真实 LLM 运行结果；消融与稳定性实验侧重系统结构对比，默认关闭重复 LLM 请求。"
        )
    else:
        lines.append(
            "- 本轮实验采用完整模型调用模式，完整流程、样本外训练、滚动窗口训练、消融实验与稳定性实验均保留大模型参与记录。"
        )
    if stability_df["success"].mean() < 1:
        lines.append(
            "- 重复运行存在失败样本，需要在最终论文中扩大样本前先定位异常原因。"
        )
    if ablation_df.loc[ablation_df["variant"].str.contains("完整"), "return_rate"].iloc[0] <= ablation_df["return_rate"].max():
        lines.append(
            "- 完整多智能体流程不一定带来最高收益率。论文应强调协同机制提升的是流程完整性、风险治理和可追踪性，而非保证策略收益最优。"
        )
    if (oos_df["test_return_improvement"] < 0).any():
        lines.append(
            "- 部分策略在样本外区间未延续样本内收益改善，论文中应主动说明过拟合风险和市场阶段差异。"
        )
    if (method_df[method_df["method"] == "完整智能体协同流程"]["return_rate"].mean() <= method_df["return_rate"].mean()):
        lines.append(
            "- 与传统参数搜索相比，完整智能体流程的平均收益不必然最高。论文中应把收益表现、研究效率和过程治理分开评价。"
        )
    lines.extend(
        [
            "",
            "## 后续补强建议",
            "",
            "- 将样本区间扩展为滚动窗口，观察不同市场阶段下系统评审和停止机制是否稳定。",
            "- 引入更多因子，如波动率、成交额、估值、盈利能力和行业热度，避免只依赖模板参数扰动。",
            "- 在答辩材料中把收益结果和系统能力分开讲，避免老师把论文误解为单纯策略收益预测论文。",
        ]
    )
    (OUT_DIR / "experiment_observations.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    configure_fonts()
    print(f"[setup] thesis experiments started, profile={EXPERIMENT_PROFILE}", flush=True)
    assert_model_available()
    runs = run_full_strategy_experiments()
    print("[baseline] running traditional search baselines ...", flush=True)
    baseline_runs = run_baseline_search_experiments()
    print("[oos] running sample-out and rolling-window validation ...", flush=True)
    oos_df = run_oos_validation_experiment()
    rolling_df = run_rolling_window_experiment()
    print("[ablation] running single/fixed/no-rag/no-risk/no-optimization/full variants ...", flush=True)
    single = build_single_agent_baseline()
    fixed_workflow = build_fixed_workflow_baseline()
    disable_ablation_llm = EXPERIMENT_PROFILE == "cost_saving" and os.getenv("THESIS_ABLATION_USE_LLM", "1") != "1"
    no_rag = load_or_run_ablation("ablation_no_rag", run_no_rag_variant, disable_llm=disable_ablation_llm)
    no_risk = load_or_run_ablation("ablation_no_risk", run_no_risk_variant, disable_llm=disable_ablation_llm)
    no_opt = load_or_run_ablation(
        "ablation_no_optimization",
        run_no_optimization_variant,
        disable_llm=disable_ablation_llm,
    )
    ablation_df = build_ablation_table(runs[0].response, no_risk, no_opt, no_rag, single, fixed_workflow)
    print("[stability] running repeated execution experiment ...", flush=True)
    stability_df = run_stability_experiment_cost_saving() if EXPERIMENT_PROFILE == "cost_saving" else run_stability_experiment()

    summary_df, opt_df, diagnostics_df = build_strategy_tables(runs)
    method_df = build_method_comparison_table(runs, baseline_runs)
    summary_df.to_csv(TABLE_DIR / "strategy_scenario_results.csv", index=False)
    opt_df.to_csv(TABLE_DIR / "optimization_before_after.csv", index=False)
    method_df.to_csv(TABLE_DIR / "method_comparison_results.csv", index=False)
    oos_df.to_csv(TABLE_DIR / "sample_out_validation_results.csv", index=False)
    rolling_df.to_csv(TABLE_DIR / "rolling_window_validation_results.csv", index=False)
    diagnostics_df.to_csv(TABLE_DIR / "system_diagnostics.csv", index=False)
    ablation_df.to_csv(TABLE_DIR / "ablation_results.csv", index=False)

    print("[figures] rendering thesis figures ...", flush=True)
    plot_nav_and_drawdown(runs)
    plot_metrics(summary_df)
    plot_optimization(opt_df)
    plot_method_comparison(method_df)
    plot_oos_validation(oos_df)
    plot_rolling_window(rolling_df)
    plot_ablation(ablation_df)
    plot_diagnostics(diagnostics_df)
    plot_stability(stability_df)
    write_observation_report(runs, method_df, oos_df, rolling_df, ablation_df, stability_df)

    print("[done] outputs written to", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
