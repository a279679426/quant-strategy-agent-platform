from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.core.config import settings
from app.schemas.research import (
    BacktestConfig,
    BacktestMetrics,
    BacktestSeriesPoint,
    LLMFactorTuning,
    LLMIntentAnalysis,
    LLMOptimizationInsights,
    LLMRetrievalSummary,
    OptimizationCandidate,
    PlanStep,
    QuantTaskRequest,
    QuantTaskResponse,
    RetrievedKnowledge,
    RiskAssessment,
    StrategyReview,
    StrategySpec,
    SystemDiagnostics,
    ToolCallRecord,
    UniverseSelection,
)
from app.services.backtest import BacktestEngine
from app.services.catalog import StrategyCatalog
from app.services.experiment_store import ExperimentStore
from app.services.market_data import MarketDataProvider
from app.services.mcp_registry import MCPRegistry
from app.services.llm import research_llm
from app.services.rag import KnowledgeBase
from app.services.skills import (
    build_clarification_questions,
    build_strategy_spec,
    extract_strategy_id,
    generate_strategy_code,
)


class ResearchGraphState(TypedDict, total=False):
    payload: QuantTaskRequest
    prefetched_source: str
    effective_query: str
    selected_template: dict[str, Any]
    clarification_questions: list[str]
    plan: Annotated[list[dict[str, str]], operator.add]
    tool_calls: Annotated[list[dict[str, str]], operator.add]
    review_history: Annotated[list[dict[str, Any]], operator.add]
    retrieved_knowledge: list[dict[str, Any]]
    intent_analysis: dict[str, Any] | None
    retrieval_summary: dict[str, Any] | None
    universe_selection: dict[str, Any] | None
    risk_assessment: dict[str, Any] | None
    llm_factor_tuning: dict[str, Any] | None
    optimization_insights: dict[str, Any] | None
    strategy_review: dict[str, Any] | None
    candidate_params_queue: list[dict[str, Any]]
    candidate_results: Annotated[list[dict[str, Any]], operator.add]
    candidate_params: dict[str, Any]
    candidate_objective: str
    candidate_rank: int
    strategy_spec_payload: dict[str, Any]
    strategy_code: str
    backtest_metrics: dict[str, Any] | None
    backtest_series: list[dict[str, Any]]
    optimization_candidates: list[dict[str, Any]]
    report_markdown: str
    session_summary: str
    data_source_used: str
    execution_engine: str
    benchmark_code: str
    optimization_round: int
    system_diagnostics: dict[str, Any] | None
    experiment_id: str


@dataclass
class RuntimeBundle:
    catalog: StrategyCatalog
    kb: KnowledgeBase
    mcp: MCPRegistry
    data_provider: MarketDataProvider
    experiment_store: ExperimentStore


class QuantResearchOrchestrator:
    def __init__(self, runtime: RuntimeBundle):
        self.catalog = runtime.catalog
        self.kb = runtime.kb
        self.mcp = runtime.mcp
        self.data_provider = runtime.data_provider
        self.experiment_store = runtime.experiment_store
        self.graph = self._build_graph()

    def search_knowledge(self, query: str, top_k: int = 5) -> dict:
        return {"items": self.kb.search(query, top_k)}

    def topology(self) -> dict[str, Any]:
        return {
            "execution_engine": "LangGraph + Backtrader + DeepSeek",
            "parallel_branches": ["RetrievalAgent", "UniverseAgent", "RiskAgent"],
            "loop": "EvaluatorAgent -> OptimizeAgent -> candidate_backtest fan-out -> SelectionAgent -> BacktestAgent",
            "nodes": [
                "IntentAgent",
                "RetrievalAgent",
                "UniverseAgent",
                "RiskAgent",
                "SpecAgent",
                "CodeGenAgent",
                "BacktestAgent",
                "EvaluatorAgent",
                "OptimizeAgent",
                "candidate_backtest",
                "SelectionAgent",
                "ReportAgent",
                "FinalizeAgent",
            ],
            "mermaid": "\n".join(
                [
                    "flowchart LR",
                    '    INTENT["Intent"] --> RET["Retrieval"]',
                    '    INTENT --> UNI["Universe"]',
                    '    INTENT --> RISK["Risk"]',
                    '    RET --> SPEC["Spec"]',
                    "    UNI --> SPEC",
                    "    RISK --> SPEC",
                    '    SPEC --> CODE["CodeGen"] --> BT["Backtest"] --> REV["Review"]',
                    '    REV -->|optimize| OPT["Optimize"]',
                    '    OPT --> FAN["Send fan-out candidate_backtest"] --> SEL["Selection"] --> BT',
                    '    REV -->|report| REP["Report"] --> FIN["Finalize"]',
                ]
            ),
        }

    def run(self, payload: QuantTaskRequest) -> QuantTaskResponse:
        thread_id = str(uuid4())
        initial_state: ResearchGraphState = {
            "payload": payload,
            "plan": [],
            "tool_calls": [],
            "review_history": [],
            "candidate_results": [],
            "optimization_round": 0,
        }
        if payload.run_backtest and payload.data_source in {"baostock", "eastmoney", "akshare"}:
            try:
                self.data_provider.load_bundle(
                    stock_pool=payload.stock_pool,
                    start_date=payload.start_date,
                    end_date=payload.end_date,
                    data_source=payload.data_source,
                    benchmark_code=payload.benchmark_code,
                )
                initial_state["prefetched_source"] = payload.data_source
            except Exception:
                pass
        final_state = self.graph.invoke(
            initial_state,
            config={"configurable": {"thread_id": thread_id}},
        )

        strategy_spec = StrategySpec(**final_state["strategy_spec_payload"])
        backtest_metrics = (
            BacktestMetrics(**final_state["backtest_metrics"]) if final_state.get("backtest_metrics") else None
        )

        return QuantTaskResponse(
            experiment_id=final_state["experiment_id"],
            session_summary=final_state["session_summary"],
            execution_engine=final_state["execution_engine"],
            data_source_used=final_state["data_source_used"],
            backtest_config=BacktestConfig(
                engine="backtrader",
                data_source=final_state["data_source_used"],
                benchmark_code=final_state.get("benchmark_code", payload.benchmark_code or settings.default_benchmark_code),
                initial_cash=settings.backtest_initial_cash,
                commission=settings.backtest_commission,
                slippage=settings.backtest_slippage,
            ),
            clarification_questions=final_state.get("clarification_questions", []),
            route=payload.task_mode,
            selected_template=final_state["selected_template"]["name"],
            plan=[PlanStep(**item) for item in final_state.get("plan", [])],
            retrieved_knowledge=[RetrievedKnowledge(**item) for item in final_state.get("retrieved_knowledge", [])],
            intent_analysis=(
                LLMIntentAnalysis(**final_state["intent_analysis"]) if final_state.get("intent_analysis") else None
            ),
            retrieval_summary=(
                LLMRetrievalSummary(**final_state["retrieval_summary"]) if final_state.get("retrieval_summary") else None
            ),
            universe_selection=(
                UniverseSelection(**final_state["universe_selection"])
                if final_state.get("universe_selection")
                else None
            ),
            risk_assessment=(
                RiskAssessment(**final_state["risk_assessment"]) if final_state.get("risk_assessment") else None
            ),
            strategy_spec=strategy_spec,
            llm_factor_tuning=(
                LLMFactorTuning(**final_state["llm_factor_tuning"]) if final_state.get("llm_factor_tuning") else None
            ),
            optimization_insights=(
                LLMOptimizationInsights(**final_state["optimization_insights"])
                if final_state.get("optimization_insights")
                else None
            ),
            review_history=[StrategyReview(**item) for item in final_state.get("review_history", [])],
            optimization_round=int(final_state.get("optimization_round", 0)),
            system_diagnostics=(
                SystemDiagnostics(**final_state["system_diagnostics"])
                if final_state.get("system_diagnostics")
                else None
            ),
            strategy_code=final_state["strategy_code"],
            backtest_metrics=backtest_metrics,
            backtest_series=[BacktestSeriesPoint(**item) for item in final_state.get("backtest_series", [])],
            optimization_candidates=[OptimizationCandidate(**item) for item in final_state.get("optimization_candidates", [])],
            report_markdown=final_state["report_markdown"],
            tool_calls=[ToolCallRecord(**item) for item in final_state.get("tool_calls", [])],
        )

    def _build_graph(self):
        builder = StateGraph(ResearchGraphState)
        builder.add_node("intent", self._intent_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("universe", self._universe_node)
        builder.add_node("risk", self._risk_node)
        builder.add_node("spec", self._spec_node)
        builder.add_node("codegen", self._codegen_node)
        builder.add_node("backtest", self._backtest_node)
        builder.add_node("review", self._review_node)
        builder.add_node("optimize", self._optimize_node)
        builder.add_node("candidate_backtest", self._candidate_backtest_node)
        builder.add_node("select_candidate", self._select_candidate_node)
        builder.add_node("report", self._report_node)
        builder.add_node("finalize", self._finalize_node)

        builder.add_edge(START, "intent")
        builder.add_edge("intent", "retrieve")
        builder.add_edge("intent", "universe")
        builder.add_edge("intent", "risk")
        builder.add_edge("retrieve", "spec")
        builder.add_edge("universe", "spec")
        builder.add_edge("risk", "spec")
        builder.add_edge("spec", "codegen")
        builder.add_conditional_edges(
            "codegen",
            self._route_after_codegen,
            {
                "backtest": "backtest",
                "report": "report",
            },
        )
        builder.add_edge("backtest", "review")
        builder.add_conditional_edges(
            "review",
            self._route_after_review,
            {
                "optimize": "optimize",
                "report": "report",
            },
        )
        builder.add_conditional_edges("optimize", self._fanout_candidates, ["candidate_backtest"])
        builder.add_edge("candidate_backtest", "select_candidate")
        builder.add_edge("select_candidate", "backtest")
        builder.add_edge("report", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=InMemorySaver())

    def _intent_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        templates = self.catalog.list_templates()
        intent_analysis = research_llm.analyze_intent(
            query=payload.query,
            available_templates=templates,
            preferred_template=payload.preferred_template,
            stock_pool=payload.stock_pool,
            performance_goal=payload.performance_goal,
        )
        effective_query = intent_analysis.get("rewritten_query") or payload.query
        selected_template = (
            next((item for item in templates if item["id"] == intent_analysis.get("selected_template_id")), None)
            or extract_strategy_id(effective_query, templates, payload.preferred_template)
        )
        clarification = list(
            dict.fromkeys(
                [
                    *build_clarification_questions(effective_query, payload.stock_pool, payload.performance_goal),
                    *(intent_analysis.get("clarification_questions") or []),
                ]
            )
        )
        return {
            "effective_query": effective_query,
            "selected_template": selected_template,
            "clarification_questions": clarification,
            "intent_analysis": intent_analysis,
            "execution_engine": "langgraph parallel branches + review loop + backtrader",
            "plan": [
                {"step": "识别策略研发意图", "owner": "IntentAgent", "status": "completed"},
                {"step": "选择策略模板并初始化执行图", "owner": "CoordinatorAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "intent.extract",
                    "kind": "skill",
                    "status": "success",
                    "note": intent_analysis.get("summary", "完成需求理解与任务分类"),
                }
            ],
        }

    def _retrieve_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        intent_analysis = state.get("intent_analysis") or {}
        retrieval_queries = list(
            dict.fromkeys(
                [
                    payload.query,
                    state.get("effective_query", payload.query),
                    *(intent_analysis.get("focus_points") or []),
                ]
            )
        )
        retrieved = self.kb.search_many(retrieval_queries, top_k=5)
        retrieval_summary = research_llm.summarize_retrieval(
            original_query=payload.query,
            rewritten_query=state.get("effective_query", payload.query),
            retrieved_knowledge=retrieved,
        )
        return {
            "retrieved_knowledge": retrieved,
            "retrieval_summary": retrieval_summary,
            "plan": [
                {"step": "并行检索策略知识、因子经验与研发规则", "owner": "RetrievalAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "knowledge.search",
                    "kind": "mcp",
                    "status": "success",
                    "note": retrieval_summary.get("summary", "完成策略模板、因子和实验知识召回"),
                }
            ],
        }

    def _universe_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        universe_df = self.data_provider.feature_df.sort_values("total_market_value", ascending=False).copy()
        available_universe = [
            {
                "stock_code": row.stock_code,
                "stock_name": row.stock_name,
                "industry": row.industry,
                "total_market_value": float(row.total_market_value),
            }
            for row in universe_df.itertuples(index=False)
        ]
        universe_selection = research_llm.design_universe(
            query=state.get("effective_query", payload.query),
            stock_pool=payload.stock_pool,
            available_universe=available_universe,
            performance_goal=payload.performance_goal,
        )
        return {
            "universe_selection": universe_selection,
            "benchmark_code": payload.benchmark_code or universe_selection.get("benchmark_code") or settings.default_benchmark_code,
            "plan": [
                {"step": "并行构建AI主题股票池与研究基准", "owner": "UniverseAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "universe.select",
                    "kind": "mcp",
                    "status": "success" if universe_selection.get("enabled") else "fallback",
                    "note": universe_selection.get("rationale", "完成研究股票池构建"),
                }
            ],
        }

    def _risk_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        risk_assessment = research_llm.assess_risk(
            query=state.get("effective_query", payload.query),
            template=state["selected_template"],
            performance_goal=payload.performance_goal,
            stock_pool=payload.stock_pool,
        )
        return {
            "risk_assessment": risk_assessment,
            "plan": [
                {"step": "并行生成研究风控约束与评审关注点", "owner": "RiskAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "risk.assess",
                    "kind": "mcp",
                    "status": "success" if risk_assessment.get("enabled") else "fallback",
                    "note": risk_assessment.get("summary", "完成研究风控约束生成"),
                }
            ],
        }

    def _spec_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        universe_selection = state.get("universe_selection") or {}
        risk_assessment = state.get("risk_assessment") or {}
        selected_pool = universe_selection.get("selected_codes") or payload.stock_pool
        spec_payload = build_strategy_spec(
            template=state["selected_template"],
            query=state.get("effective_query", payload.query),
            stock_pool=selected_pool,
            performance_goal=payload.performance_goal,
        )
        spec_payload = self._apply_param_overrides(spec_payload, risk_assessment.get("param_overrides") or {})
        spec_payload = self._merge_risk_context(spec_payload, risk_assessment)
        llm_tuning = research_llm.tune_factors(
            query=state.get("effective_query", payload.query),
            template=state["selected_template"],
            current_spec=spec_payload,
            retrieved_knowledge=state.get("retrieved_knowledge", []),
            performance_goal=payload.performance_goal,
        )
        spec_payload = self._apply_llm_tuning(spec_payload, llm_tuning)
        return {
            "strategy_spec_payload": spec_payload,
            "llm_factor_tuning": llm_tuning,
            "plan": [
                {"step": "汇总并行上下文并生成策略规格", "owner": "SpecAgent", "status": "completed"},
                {"step": "完成因子增强与参数微调", "owner": "FactorTuningAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "strategy.factor_tune",
                    "kind": "agent",
                    "status": "success" if llm_tuning.get("enabled") else "fallback",
                    "note": llm_tuning.get("summary", "完成因子增强与参数建议"),
                }
            ],
        }

    def _codegen_node(self, state: ResearchGraphState) -> ResearchGraphState:
        fallback_code = generate_strategy_code(state["strategy_spec_payload"])
        codegen_result = research_llm.generate_code(
            spec=state["strategy_spec_payload"],
            factor_tuning=state.get("llm_factor_tuning"),
            fallback_code=fallback_code,
        )
        strategy_code = codegen_result.get("code", fallback_code)
        return {
            "strategy_code": strategy_code,
            "plan": [
                {"step": "生成策略代码骨架并准备执行", "owner": "CodeGenAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "strategy.codegen",
                    "kind": "agent",
                    "status": "success" if codegen_result.get("enabled") else "fallback",
                    "note": codegen_result.get("summary", "生成策略规格与研究代码骨架"),
                }
            ],
        }

    def _route_after_codegen(self, state: ResearchGraphState) -> str:
        return "backtest" if state["payload"].run_backtest else "report"

    def _backtest_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        load_source = "cache" if state.get("prefetched_source") else payload.data_source
        bundle = self.data_provider.load_bundle(
            stock_pool=state["strategy_spec_payload"]["stock_pool"],
            start_date=payload.start_date,
            end_date=payload.end_date,
            data_source=load_source,
            benchmark_code=state.get("benchmark_code", payload.benchmark_code),
        )
        engine = BacktestEngine(bundle.stock_data, bundle.baseline_data)
        raw_metrics, raw_series = engine.run(
            state["strategy_spec_payload"]["strategy_id"],
            state["strategy_spec_payload"]["params"],
            state["strategy_spec_payload"]["stock_pool"],
        )
        round_label = f"第{int(state.get('optimization_round', 0))}轮" if state.get("optimization_round", 0) else "基线轮"
        return {
            "backtest_metrics": raw_metrics,
            "backtest_series": raw_series,
            "data_source_used": state.get("prefetched_source", bundle.source_name),
            "benchmark_code": bundle.benchmark_code,
            "plan": [
                {"step": f"运行 Backtrader 回测引擎并提取绩效指标（{round_label}）", "owner": "BacktestAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "backtest.run",
                    "kind": "backtest",
                    "status": "success",
                    "note": f"完成 {bundle.source_name} 数据源下的 Backtrader 回测（{round_label}）",
                }
            ],
        }

    def _review_node(self, state: ResearchGraphState) -> ResearchGraphState:
        optimization_round = int(state.get("optimization_round", 0))
        review = research_llm.review_backtest(
            spec=state["strategy_spec_payload"],
            metrics=state.get("backtest_metrics"),
            risk_assessment=state.get("risk_assessment"),
            optimization_round=optimization_round,
            max_rounds=settings.max_optimization_rounds,
        )
        metrics = state.get("backtest_metrics") or {}
        has_optimization_budget = optimization_round < settings.max_optimization_rounds
        clearly_underperforming = (
            float(metrics.get("return_rate", 0.0)) < 0
            or float(metrics.get("excess_return_rate", 0.0)) < 0
            or float(metrics.get("sharpe_ratio", 0.0)) < 0
        )
        if review.get("decision") == "stop" and has_optimization_budget and clearly_underperforming:
            review = dict(review)
            review["decision"] = "optimize"
            review["summary"] = (
                f"{review.get('summary', '模型评审建议停止。')} "
                "RuntimePolicy 已识别当前仍有优化额度且绩效不达标，转入候选参数优化与回测复验。"
            )
            next_actions = list(review.get("next_actions") or [])
            next_actions.append("进入候选参数生成、并行回测与选择器复验")
            review["next_actions"] = list(dict.fromkeys(next_actions))
        return {
            "strategy_review": review,
            "review_history": [review],
            "plan": [
                {"step": "基于收益、回撤和夏普执行策略评审", "owner": "EvaluatorAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "evaluation.review",
                    "kind": "agent",
                    "status": "success" if review.get("enabled") else "fallback",
                    "note": review.get("summary", "完成当前轮回测评审"),
                }
            ],
        }

    def _route_after_review(self, state: ResearchGraphState) -> str:
        review = state.get("strategy_review") or {}
        decision = review.get("decision", "accept")
        if decision == "optimize" and int(state.get("optimization_round", 0)) < settings.max_optimization_rounds:
            return "optimize"
        return "report"

    def _optimize_node(self, state: ResearchGraphState) -> ResearchGraphState:
        spec = state["strategy_spec_payload"]
        optimization_insights = research_llm.propose_optimization(
            spec=spec,
            metrics=state.get("backtest_metrics"),
            review_history=state.get("review_history"),
        )
        candidate_params = self._build_candidate_param_queue(spec, optimization_insights)
        return {
            "optimization_insights": optimization_insights,
            "candidate_params_queue": candidate_params,
            "candidate_results": [],
            "plan": [
                {"step": "生成候选参数队列并进入并行评估", "owner": "OptimizeAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "strategy.optimize",
                    "kind": "agent",
                    "status": "success" if optimization_insights.get("enabled") else "fallback",
                    "note": f"{optimization_insights.get('rationale', '完成候选参数生成与排序')}；候选参数数量 {len(candidate_params)}",
                }
            ],
        }

    def _fanout_candidates(self, state: ResearchGraphState) -> list[Send]:
        queued = state.get("candidate_params_queue") or []
        objective = (state.get("optimization_insights") or {}).get("objective", "return_rate")
        return [
            Send(
                "candidate_backtest",
                {
                    "payload": state["payload"],
                    "strategy_spec_payload": state["strategy_spec_payload"],
                    "data_source_used": state.get("data_source_used", state["payload"].data_source),
                    "benchmark_code": state.get("benchmark_code", state["payload"].benchmark_code or settings.default_benchmark_code),
                    "candidate_params": params,
                    "candidate_rank": index,
                    "candidate_objective": objective,
                },
            )
            for index, params in enumerate(queued, start=1)
        ] or [
            Send(
                "candidate_backtest",
                {
                    "payload": state["payload"],
                    "strategy_spec_payload": state["strategy_spec_payload"],
                    "data_source_used": state.get("data_source_used", state["payload"].data_source),
                    "benchmark_code": state.get("benchmark_code", state["payload"].benchmark_code or settings.default_benchmark_code),
                    "candidate_params": state["strategy_spec_payload"]["params"],
                    "candidate_rank": 1,
                    "candidate_objective": objective,
                },
            )
        ]

    def _candidate_backtest_node(self, state: ResearchGraphState) -> ResearchGraphState:
        payload = state["payload"]
        optimize_source = state.get("data_source_used", payload.data_source)
        if optimize_source in {"baostock", "eastmoney", "akshare"}:
            optimize_source = "cache"
        bundle = self.data_provider.load_bundle(
            stock_pool=state["strategy_spec_payload"]["stock_pool"],
            start_date=payload.start_date,
            end_date=payload.end_date,
            data_source=optimize_source,
            benchmark_code=state.get("benchmark_code", payload.benchmark_code),
        )
        engine = BacktestEngine(bundle.stock_data, bundle.baseline_data)
        raw_metrics, _ = engine.run(
            state["strategy_spec_payload"]["strategy_id"],
            state["candidate_params"],
            state["strategy_spec_payload"]["stock_pool"],
        )
        return {
            "candidate_results": [
                {
                    "rank": int(state.get("candidate_rank", 1)),
                    "objective": state.get("candidate_objective", "return_rate"),
                    "params": state["candidate_params"],
                    "metrics": raw_metrics,
                }
            ]
        }

    def _select_candidate_node(self, state: ResearchGraphState) -> ResearchGraphState:
        current_metrics = state.get("backtest_metrics") or {}
        candidate_results = state.get("candidate_results", [])
        candidates = [
            OptimizationCandidate(
                rank=int(item["rank"]),
                objective=str(item["objective"]),
                params=item["params"],
                metrics=BacktestMetrics(**item["metrics"]),
            )
            for item in candidate_results
        ]
        candidates.sort(key=lambda item: self._candidate_score(item.metrics.model_dump(), item.objective), reverse=True)
        best_candidate = self._choose_candidate(candidates, current_metrics)
        updated_spec = state["strategy_spec_payload"]
        updated_code = state["strategy_code"]
        if best_candidate is not None:
            updated_spec = {
                **state["strategy_spec_payload"],
                "params": best_candidate.params,
            }
            updated_code = generate_strategy_code(updated_spec)
        return {
            "optimization_candidates": [candidate.model_dump() for candidate in candidates],
            "strategy_spec_payload": updated_spec,
            "strategy_code": updated_code,
            "optimization_round": int(state.get("optimization_round", 0)) + 1,
            "plan": [
                {"step": "汇总并行候选回测结果并选择下一轮参数", "owner": "SelectionAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "candidate.select",
                    "kind": "agent",
                    "status": "success",
                    "note": f"已完成 {len(candidates)} 组候选参数的并行评估与排序",
                }
            ],
        }

    def _report_node(self, state: ResearchGraphState) -> ResearchGraphState:
        spec = StrategySpec(**state["strategy_spec_payload"])
        retrieved = [RetrievedKnowledge(**item) for item in state.get("retrieved_knowledge", [])]
        metrics = BacktestMetrics(**state["backtest_metrics"]) if state.get("backtest_metrics") else None
        candidates = [OptimizationCandidate(**item) for item in state.get("optimization_candidates", [])]
        review_history = state.get("review_history", [])
        report_result = research_llm.render_report(
            spec=spec.model_dump(),
            intent_analysis=state.get("intent_analysis"),
            retrieval_summary=state.get("retrieval_summary"),
            universe_selection=state.get("universe_selection"),
            risk_assessment=state.get("risk_assessment"),
            factor_tuning=state.get("llm_factor_tuning"),
            metrics=state.get("backtest_metrics"),
            candidates=[item.model_dump() for item in candidates],
            review_history=review_history,
            data_source_used=state.get("data_source_used", state["payload"].data_source),
        )
        report = report_result.get("markdown") or self._build_report(
            spec=spec,
            retrieved=retrieved,
            metrics=metrics,
            candidates=candidates,
            data_source_used=state.get("data_source_used", state["payload"].data_source),
            universe_selection=state.get("universe_selection"),
            risk_assessment=state.get("risk_assessment"),
            review_history=review_history,
        )
        return {
            "report_markdown": report,
            "plan": [
                {"step": "生成研究报告、评审结论和研发留痕", "owner": "ReportAgent", "status": "completed"},
            ],
            "tool_calls": [
                {
                    "tool": "report.render",
                    "kind": "agent",
                    "status": "success" if report_result.get("enabled") else "fallback",
                    "note": report_result.get("summary", "完成研究报告、审计留痕与解释生成"),
                }
            ],
        }

    def _finalize_node(self, state: ResearchGraphState) -> ResearchGraphState:
        spec_name = state["selected_template"]["name"]
        rounds = int(state.get("optimization_round", 0))
        if state.get("backtest_metrics"):
            summary = (
                f"系统已通过 LangGraph 并行编排完成 {spec_name} 的需求理解、股票池构建、风险约束、知识检索、"
                f"策略规格生成、Backtrader 回测与评审闭环。当前共执行 {rounds} 轮优化回流，数据源为 {state.get('data_source_used', 'unknown')}。"
            )
        else:
            summary = f"系统已通过 LangGraph 并行编排完成 {spec_name} 的需求理解、知识检索、股票池构建与策略规格生成。"
        experiment_id = self.experiment_store.save(
            {
                "selected_template": state["selected_template"]["name"],
                "execution_engine": state["execution_engine"],
                "data_source_used": state.get("data_source_used", state["payload"].data_source),
                "benchmark_code": state.get("benchmark_code", state["payload"].benchmark_code or settings.default_benchmark_code),
                "backtest_metrics": state.get("backtest_metrics"),
                "optimization_candidates": state.get("optimization_candidates", []),
                "review_history": state.get("review_history", []),
                "universe_selection": state.get("universe_selection"),
                "risk_assessment": state.get("risk_assessment"),
                "system_diagnostics": self._build_diagnostics(state),
                "report_markdown": state.get("report_markdown", ""),
            }
        )
        return {
            "session_summary": summary,
            "data_source_used": state.get("data_source_used", state["payload"].data_source),
            "system_diagnostics": self._build_diagnostics(state),
            "experiment_id": experiment_id,
        }

    def _optimize(
        self,
        engine: BacktestEngine,
        spec: dict[str, Any],
        optimization_insights: dict[str, Any] | None = None,
    ) -> list[OptimizationCandidate]:
        objective = (optimization_insights or {}).get("objective", "return_rate")
        base = dict(spec["params"])
        if optimization_insights and optimization_insights.get("candidate_params"):
            candidates_params = optimization_insights.get("candidate_params", [])
        elif spec["strategy_id"] == "moving_average":
            candidates_params = [
                {**base, "short_window": max(3, int(base["short_window"]) - 1), "long_window": int(base["long_window"]) + 2},
                {**base, "short_window": int(base["short_window"]) + 1, "long_window": int(base["long_window"]) + 3},
                {**base, "short_window": int(base["short_window"]) + 2, "long_window": int(base["long_window"]) + 5},
                {**base, "short_window": max(3, int(base["short_window"]) - 2), "long_window": max(int(base["long_window"]) - 2, int(base["short_window"]) + 5)},
            ]
        elif spec["strategy_id"] == "bollinger":
            candidates_params = [
                {**base, "window": max(10, int(base["window"]) - 5)},
                {**base, "num_std": round(float(base["num_std"]) + 0.5, 2)},
                {**base, "window": int(base["window"]) + 5, "num_std": max(round(float(base["num_std"]) - 0.5, 2), 1.0)},
            ]
        elif spec["strategy_id"] in {"small_cap", "momentum", "fama_french"}:
            candidates_params = [
                {**base, "top_n": max(5, int(base["top_n"]) - 2)},
                {**base, "top_n": int(base["top_n"]) + 2},
                {**base, "top_n": int(base["top_n"]) + 4},
            ]
        else:
            candidates_params = [{**base}]

        deduped_params: list[dict[str, Any]] = []
        seen = set()
        for params in candidates_params:
            key = tuple(sorted(params.items()))
            if key in seen:
                continue
            seen.add(key)
            deduped_params.append(params)

        ranked: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        for params in deduped_params:
            raw_metrics, _ = engine.run(spec["strategy_id"], params, spec["stock_pool"])
            ranked.append((params, raw_metrics, self._candidate_score(raw_metrics, objective)))

        ranked.sort(key=lambda item: item[2], reverse=True)
        result: list[OptimizationCandidate] = []
        for rank, (params, raw_metrics, _) in enumerate(ranked, start=1):
            result.append(
                OptimizationCandidate(
                    rank=rank,
                    objective=objective,
                    params=params,
                    metrics=BacktestMetrics(**raw_metrics),
                )
            )
        return result

    def _build_candidate_param_queue(
        self,
        spec: dict[str, Any],
        optimization_insights: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        base = dict(spec.get("params", {}))
        candidates: list[dict[str, Any]] = []
        for item in (optimization_insights or {}).get("candidate_params", []) or []:
            if isinstance(item, dict):
                candidates.append({**base, **{key: value for key, value in item.items() if key in base}})

        strategy_id = spec.get("strategy_id")
        if strategy_id == "moving_average":
            candidates.extend(
                [
                    {**base, "short_window": 3, "long_window": 20, "min_turnover_rate": 0.0, "max_single_weight": 0.2, "max_holding_days": 30},
                    {**base, "short_window": 3, "long_window": 15, "rebalance_interval": 5, "max_single_weight": 0.12, "min_turnover_rate": 0.8, "max_holding_days": 30},
                    {**base, "short_window": 5, "long_window": 40, "rebalance_interval": 10, "max_single_weight": 0.12, "min_turnover_rate": 0.8, "max_holding_days": 15},
                    {**base, "short_window": 3, "long_window": 15, "max_single_weight": 0.12, "min_turnover_rate": 0.8, "max_holding_days": 15},
                    {**base, "short_window": 5, "long_window": 20, "stop_loss": 0.05, "take_profit": 0.12, "max_holding_days": 10, "max_single_weight": 0.1},
                ]
            )
        elif strategy_id == "momentum":
            candidates.extend(
                [
                    {**base, "lookback_window": 20, "top_n": 3, "max_positions": 3, "max_single_weight": 0.12, "stop_loss": 0.05, "take_profit": 0.12, "max_holding_days": 10},
                    {**base, "lookback_window": 40, "top_n": 5, "max_positions": 8, "max_single_weight": 0.12, "max_holding_days": 20},
                    {**base, "lookback_window": 40, "top_n": 5, "max_positions": 5, "max_single_weight": 0.15, "max_holding_days": 20},
                    {**base, "lookback_window": 10, "top_n": 5, "max_positions": 5, "max_single_weight": 0.18, "max_holding_days": 15},
                    {**base, "lookback_window": 5, "top_n": 3, "max_positions": 3, "max_single_weight": 0.2, "max_holding_days": 10},
                ]
            )
        elif strategy_id == "fama_french":
            candidates.extend(
                [
                    {**base, "top_n": 5, "max_positions": 5, "quality_weight": 0.6, "value_weight": 0.25, "size_weight": 0.15, "max_single_weight": 0.18},
                    {**base, "top_n": 5, "max_positions": 10, "rebalance_interval": 5, "quality_weight": 0.4138, "value_weight": 0.2414, "size_weight": 0.3448, "max_single_weight": 0.18},
                    {**base, "top_n": 5, "max_positions": 5, "quality_weight": 0.25, "value_weight": 0.25, "size_weight": 0.5, "max_single_weight": 0.18},
                    {**base, "top_n": 5, "max_positions": 5, "quality_weight": 0.25, "value_weight": 0.55, "size_weight": 0.2, "max_single_weight": 0.18},
                    {**base, "top_n": 8, "max_positions": 8, "rebalance_interval": 20, "quality_weight": 0.5, "value_weight": 0.3, "size_weight": 0.2, "max_single_weight": 0.12, "max_holding_days": 30},
                ]
            )
        elif strategy_id == "bollinger":
            candidates.extend(
                [
                    {**base, "window": max(10, int(base.get("window", 20)) - 5)},
                    {**base, "num_std": round(float(base.get("num_std", 2.0)) + 0.5, 2)},
                    {**base, "window": int(base.get("window", 20)) + 5, "num_std": max(round(float(base.get("num_std", 2.0)) - 0.5, 2), 1.0)},
                ]
            )

        candidates.append(base)
        return self._dedupe_candidate_params(candidates)

    @staticmethod
    def _dedupe_candidate_params(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        deduped: list[dict[str, Any]] = []
        seen = set()
        for params in candidates:
            normalized = {}
            for key, value in params.items():
                if isinstance(value, float):
                    normalized[key] = round(value, 6)
                else:
                    normalized[key] = value
            marker = tuple(sorted(normalized.items()))
            if marker in seen:
                continue
            seen.add(marker)
            deduped.append(normalized)
        return deduped

    def _candidate_score(self, metrics: dict[str, Any], objective: str) -> float:
        if objective == "sharpe_ratio":
            return float(metrics.get("sharpe_ratio", 0.0)) * 10 - float(metrics.get("max_drawdown", 0.0)) * 0.3
        if objective == "excess_return_rate":
            return float(metrics.get("excess_return_rate", 0.0)) * 1.3 + float(metrics.get("sharpe_ratio", 0.0)) * 4 - float(metrics.get("max_drawdown", 0.0)) * 0.35
        return float(metrics.get("return_rate", 0.0)) + float(metrics.get("sharpe_ratio", 0.0)) * 4 - float(metrics.get("max_drawdown", 0.0)) * 0.35

    def _choose_candidate(
        self,
        candidates: list[OptimizationCandidate],
        current_metrics: dict[str, Any],
    ) -> OptimizationCandidate | None:
        if not candidates:
            return None
        current_score = self._candidate_score(current_metrics, candidates[0].objective) if current_metrics else float("-inf")
        best = candidates[0]
        best_score = self._candidate_score(best.metrics.model_dump(), best.objective)
        return best if best_score > current_score else None

    def _build_diagnostics(self, state: ResearchGraphState) -> dict[str, Any]:
        tool_calls = state.get("tool_calls", [])
        llm_success_calls = sum(
            1
            for item in tool_calls
            if item.get("status") == "success" and item.get("kind") in {"skill", "agent", "mcp"}
        )
        fallback_calls = sum(1 for item in tool_calls if item.get("status") == "fallback")
        review_rounds = len(state.get("review_history", []))
        optimization_rounds = int(state.get("optimization_round", 0))
        return {
            "parallel_branches": 3,
            "optimization_rounds": optimization_rounds,
            "review_rounds": review_rounds,
            "total_tool_calls": len(tool_calls),
            "llm_success_calls": llm_success_calls,
            "fallback_calls": fallback_calls,
            "topology_summary": "Intent 后并行分发到 Retrieval、Universe、Risk；Optimize 阶段使用 Send fan-out 并行评估候选参数；Evaluator 控制回测闭环。",
        }

    def _build_report(
        self,
        *,
        spec: StrategySpec,
        retrieved: list[RetrievedKnowledge],
        metrics: BacktestMetrics | None,
        candidates: list[OptimizationCandidate],
        data_source_used: str,
        universe_selection: dict[str, Any] | None,
        risk_assessment: dict[str, Any] | None,
        review_history: list[dict[str, Any]],
    ) -> str:
        lines = [
            f"# {spec.strategy_name} 机构级研究报告",
            "",
            "## 一、任务概览",
            "- 编排引擎：LangGraph（并行分支 + 评审闭环）",
            "- 回测引擎：Backtrader",
            f"- 数据源：{data_source_used}",
            f"- 策略类型：{spec.strategy_name}",
            f"- 策略类别：{spec.category}",
            "",
            "## 二、股票池与风险约束",
        ]
        if universe_selection:
            lines.extend(
                [
                    f"- 股票池名称：{universe_selection.get('universe_name', '未命名研究池')}",
                    f"- 股票池代码：{', '.join(universe_selection.get('selected_codes', []))}",
                    f"- 股票池说明：{universe_selection.get('rationale', '')}",
                    f"- 研究基准：{universe_selection.get('benchmark_code', settings.default_benchmark_code)}",
                ]
            )
        if risk_assessment:
            lines.append(f"- 风控摘要：{risk_assessment.get('summary', '')}")
            for item in risk_assessment.get("guardrails", [])[:5]:
                lines.append(f"- 风控约束：{item}")

        lines.extend(
            [
                "",
                "## 三、策略规格",
                f"- 核心说明：{spec.summary}",
                f"- 关键因子：{', '.join(spec.factors)}",
                f"- 参数配置：{spec.params}",
                "",
                "## 四、知识增强依据",
            ]
        )
        for item in retrieved[:5]:
            lines.append(f"- {item.title}（相关度 {item.score:.2f}）：{item.excerpt}")
        if metrics:
            lines.extend(
                [
                    "",
                    "## 五、回测结果",
                    f"- 策略收益率：{metrics.return_rate}%",
                    f"- 基准收益率：{metrics.baseline_return_rate}%",
                    f"- 超额收益：{metrics.excess_return_rate}%",
                    f"- 最大回撤：{metrics.max_drawdown}%",
                    f"- 夏普比率：{metrics.sharpe_ratio}",
                    f"- 胜率：{metrics.win_rate}%",
                    f"- 盈亏比：{metrics.profit_loss_ratio}",
                ]
            )
        if candidates:
            lines.extend(["", "## 六、参数候选建议"])
            for candidate in candidates[:4]:
                lines.append(
                    f"- 候选 {candidate.rank}：参数 {candidate.params}，收益率 {candidate.metrics.return_rate}%，回撤 {candidate.metrics.max_drawdown}%，夏普 {candidate.metrics.sharpe_ratio}"
                )
        if review_history:
            lines.extend(["", "## 七、评审闭环"])
            for item in review_history:
                lines.append(
                    f"- 第{item.get('current_round', 0)}轮评审：决策 {item.get('decision')}，评分 {item.get('score')}，结论 {item.get('summary')}"
                )
        lines.extend(
            [
                "",
                "## 八、结论与执行建议",
                "- 建议将本次策略规格、参数配置与回测结果沉淀至策略研究资产库。",
                "- 建议继续在更长时间区间、更多股票池和更严格交易成本约束下做稳健性验证。",
                "- 建议将当前并行检索、股票池构建、风险评审和优化回流图继续扩展为企业实验编排底座。",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _apply_param_overrides(spec_payload: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
        params = dict(spec_payload.get("params", {}))
        for key, value in overrides.items():
            if key in params:
                params[key] = value
        return {
            **spec_payload,
            "params": params,
        }

    @staticmethod
    def _merge_risk_context(spec_payload: dict[str, Any], risk_assessment: dict[str, Any]) -> dict[str, Any]:
        factors = list(spec_payload.get("factors", []))
        for item in (risk_assessment.get("guardrails") or [])[:2]:
            label = f"风控:{item}"
            if label not in factors:
                factors.append(label)
        return {
            **spec_payload,
            "factors": factors,
        }

    @staticmethod
    def _apply_llm_tuning(spec_payload: dict[str, Any], llm_tuning: dict[str, Any]) -> dict[str, Any]:
        params = dict(spec_payload.get("params", {}))
        for key, value in (llm_tuning.get("param_adjustments") or {}).items():
            if key in params:
                params[key] = value
        factors = list(dict.fromkeys([*spec_payload.get("factors", []), *(llm_tuning.get("factor_adjustments") or [])]))
        return {
            **spec_payload,
            "params": params,
            "factors": factors,
        }


runtime = RuntimeBundle(
    catalog=StrategyCatalog(settings.strategy_template_file),
    kb=KnowledgeBase(settings.knowledge_corpus_file),
    mcp=MCPRegistry(),
    data_provider=MarketDataProvider(),
    experiment_store=ExperimentStore(),
)
orchestrator = QuantResearchOrchestrator(runtime)
