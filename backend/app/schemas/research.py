from typing import Literal

from pydantic import BaseModel, Field


TaskMode = Literal["new_strategy", "optimize_existing", "explain_result"]
StrategyId = Literal["moving_average", "bollinger", "four_price", "small_cap", "momentum", "fama_french"]


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class QuantTaskRequest(BaseModel):
    query: str = Field(..., description="用户策略需求")
    task_mode: TaskMode = Field(default="new_strategy")
    preferred_template: StrategyId | None = None
    performance_goal: str | None = None
    stock_pool: list[str] = Field(default_factory=list)
    chat_history: list[ChatMessage] = Field(default_factory=list)
    data_source: Literal["baostock", "eastmoney", "akshare", "cache", "synthetic"] = "baostock"
    start_date: str | None = None
    end_date: str | None = None
    benchmark_code: str | None = None
    run_backtest: bool = True


class BacktestConfig(BaseModel):
    engine: str
    data_source: str
    benchmark_code: str
    initial_cash: float
    commission: float
    slippage: float


class PlanStep(BaseModel):
    step: str
    owner: str
    status: Literal["planned", "completed"]


class RetrievedKnowledge(BaseModel):
    id: str
    title: str
    category: str
    score: float
    excerpt: str


class StrategySpec(BaseModel):
    strategy_id: StrategyId
    strategy_name: str
    category: str
    summary: str
    factors: list[str]
    params: dict[str, float | int]
    stock_pool: list[str]


class LLMIntentAnalysis(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    rewritten_query: str
    selected_template_id: str | None = None
    summary: str
    task_breakdown: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    focus_points: list[str] = Field(default_factory=list)


class LLMRetrievalSummary(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    query_rewrites: list[str] = Field(default_factory=list)
    summary: str
    evidence_points: list[str] = Field(default_factory=list)


class LLMFactorTuning(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    summary: str
    rationale: str
    factor_adjustments: list[str] = Field(default_factory=list)
    param_adjustments: dict[str, float | int] = Field(default_factory=dict)
    risk_notes: list[str] = Field(default_factory=list)


class UniverseSelection(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    universe_name: str
    selected_codes: list[str] = Field(default_factory=list)
    rationale: str
    benchmark_code: str
    filters: list[str] = Field(default_factory=list)


class RiskAssessment(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    summary: str
    guardrails: list[str] = Field(default_factory=list)
    param_overrides: dict[str, float | int] = Field(default_factory=dict)
    review_focus: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)


class LLMOptimizationInsights(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    objective: str
    rationale: str
    candidate_briefs: list[str] = Field(default_factory=list)


class StrategyReview(BaseModel):
    enabled: bool
    source: Literal["llm", "fallback"]
    model: str | None = None
    decision: Literal["accept", "optimize", "stop"]
    score: int
    summary: str
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
    current_round: int = 0


class BacktestMetrics(BaseModel):
    return_rate: float
    baseline_return_rate: float
    excess_return_rate: float
    max_drawdown: float
    sharpe_ratio: float
    win_rate: float
    profit_loss_ratio: float


class BacktestSeriesPoint(BaseModel):
    date: str
    strategy_nav: float
    baseline_nav: float
    excess_nav: float


class OptimizationCandidate(BaseModel):
    rank: int
    objective: str
    params: dict[str, float | int]
    metrics: BacktestMetrics


class SystemDiagnostics(BaseModel):
    parallel_branches: int
    optimization_rounds: int
    review_rounds: int
    total_tool_calls: int
    llm_success_calls: int
    fallback_calls: int
    topology_summary: str


class ToolCallRecord(BaseModel):
    tool: str
    kind: Literal["skill", "mcp", "agent", "backtest"]
    status: Literal["success", "fallback"]
    note: str


class QuantTaskResponse(BaseModel):
    experiment_id: str
    session_summary: str
    execution_engine: str
    data_source_used: str
    backtest_config: BacktestConfig
    clarification_questions: list[str]
    route: str
    selected_template: str
    plan: list[PlanStep]
    retrieved_knowledge: list[RetrievedKnowledge]
    intent_analysis: LLMIntentAnalysis | None = None
    retrieval_summary: LLMRetrievalSummary | None = None
    universe_selection: UniverseSelection | None = None
    risk_assessment: RiskAssessment | None = None
    strategy_spec: StrategySpec
    llm_factor_tuning: LLMFactorTuning | None = None
    optimization_insights: LLMOptimizationInsights | None = None
    review_history: list[StrategyReview] = Field(default_factory=list)
    optimization_round: int = 0
    system_diagnostics: SystemDiagnostics | None = None
    strategy_code: str
    backtest_metrics: BacktestMetrics | None
    backtest_series: list[BacktestSeriesPoint]
    optimization_candidates: list[OptimizationCandidate]
    report_markdown: str
    tool_calls: list[ToolCallRecord]


class KnowledgeSearchRequest(BaseModel):
    query: str
    top_k: int = 5


class ExperimentSummary(BaseModel):
    experiment_id: str
    created_at: str
    strategy_name: str
    data_source_used: str
    execution_engine: str
    return_rate: float | None = None
