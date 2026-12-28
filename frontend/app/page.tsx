"use client";

import Link from "next/link";
import type { CSSProperties, ReactNode } from "react";
import { startTransition, useEffect, useState } from "react";

type ResearchResponse = {
  experiment_id: string;
  session_summary: string;
  execution_engine: string;
  data_source_used: string;
  backtest_config: {
    engine: string;
    data_source: string;
    benchmark_code: string;
    initial_cash: number;
    commission: number;
    slippage: number;
  };
  clarification_questions: string[];
  selected_template: string;
  route: string;
  plan: Array<{ step: string; owner: string; status: string }>;
  retrieved_knowledge: Array<{ title: string; category: string; score: number; excerpt: string }>;
  intent_analysis?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    rewritten_query: string;
    selected_template_id?: string | null;
    summary: string;
    task_breakdown: string[];
    constraints: string[];
    clarification_questions: string[];
    focus_points: string[];
  } | null;
  retrieval_summary?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    query_rewrites: string[];
    summary: string;
    evidence_points: string[];
  } | null;
  universe_selection?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    universe_name: string;
    selected_codes: string[];
    rationale: string;
    benchmark_code: string;
    filters: string[];
  } | null;
  risk_assessment?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    summary: string;
    guardrails: string[];
    param_overrides: Record<string, number>;
    review_focus: string[];
    risk_flags: string[];
  } | null;
  strategy_spec: {
    strategy_name: string;
    category: string;
    summary: string;
    factors: string[];
    params: Record<string, number>;
    stock_pool: string[];
  };
  llm_factor_tuning?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    summary: string;
    rationale: string;
    factor_adjustments: string[];
    param_adjustments: Record<string, number>;
    risk_notes: string[];
  } | null;
  optimization_insights?: {
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    objective: string;
    rationale: string;
    candidate_briefs: string[];
  } | null;
  review_history: Array<{
    enabled: boolean;
    source: "llm" | "fallback";
    model?: string | null;
    decision: "accept" | "optimize" | "stop";
    score: number;
    summary: string;
    strengths: string[];
    weaknesses: string[];
    next_actions: string[];
    current_round: number;
  }>;
  optimization_round: number;
  system_diagnostics?: {
    parallel_branches: number;
    optimization_rounds: number;
    review_rounds: number;
    total_tool_calls: number;
    llm_success_calls: number;
    fallback_calls: number;
    topology_summary: string;
  } | null;
  strategy_code: string;
  backtest_metrics?: {
    return_rate: number;
    baseline_return_rate: number;
    excess_return_rate: number;
    max_drawdown: number;
    sharpe_ratio: number;
    win_rate: number;
    profit_loss_ratio: number;
  } | null;
  backtest_series: Array<{ date: string; strategy_nav: number; baseline_nav: number; excess_nav: number }>;
  optimization_candidates: Array<{
    rank: number;
    params: Record<string, number>;
    metrics: { return_rate: number; max_drawdown: number; sharpe_ratio: number };
  }>;
  report_markdown: string;
  tool_calls: Array<{ tool: string; kind: string; status: string; note: string }>;
};

type TopologyResponse = {
  execution_engine: string;
  parallel_branches: string[];
  loop: string;
  nodes: string[];
  mermaid: string;
};

const initialQuery =
  "我想基于双均线策略做一个面向AI板块的研发方案，短周期5天，长周期20天，希望在控制回撤的同时提升收益，并直接给我回测结果和优化建议。";

export default function Page() {
  const [query, setQuery] = useState(initialQuery);
  const [startDate, setStartDate] = useState("2024-01-01");
  const [endDate, setEndDate] = useState("2026-06-30");
  const [stockPoolText, setStockPoolText] = useState("300308,300502,603019,688256");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<ResearchResponse | null>(null);
  const [topology, setTopology] = useState<TopologyResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function runResearch() {
    setLoading(true);
    setError(null);
    try {
      const stockPool = stockPoolText
        .split(/[,\n，\s]+/)
        .map((item) => item.trim())
        .filter(Boolean);
      const response = await fetch("http://127.0.0.1:8300/api/v1/research/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          task_mode: "new_strategy",
          performance_goal: "控制回撤并提升收益",
          stock_pool: stockPool,
          data_source: "baostock",
          start_date: startDate,
          end_date: endDate,
          benchmark_code: "000300",
          run_backtest: true
        }),
      });
      if (!response.ok) {
        throw new Error("后端调用失败");
      }
      const data = (await response.json()) as ResearchResponse;
      setResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : "系统异常");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    if (result || loading) return;
    startTransition(() => {
      void runResearch();
    });
  }, [result, loading]);

  useEffect(() => {
    let mounted = true;
    async function loadTopology() {
      try {
        const response = await fetch("http://127.0.0.1:8300/api/v1/system/topology");
        if (!response.ok) return;
        const data = (await response.json()) as TopologyResponse;
        if (mounted) {
          setTopology(data);
        }
      } catch {
        // Ignore topology failures; the main research flow remains usable.
      }
    }
    void loadTopology();
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <main className="shell">
      <div className="hero-grid" style={{ marginBottom: 22 }}>
        <div className="card" style={{ padding: 28 }}>
          <div className="eyebrow">Enterprise Quant Research AI</div>
          <h1 style={{ margin: "10px 0 12px", fontSize: 40, lineHeight: 1.15 }}>A股量化研究智能体平台</h1>
          <p className="section-copy" style={{ maxWidth: 860 }}>
            平台面向企业级投研流程，把策略需求理解、AI 股票池构建、风险约束、知识检索、策略生成、Backtrader 回测、评审回流和实验留痕组织到统一执行平面中。
          </p>
          <div style={{ display: "flex", gap: 10, flexWrap: "wrap", marginTop: 18 }}>
            <span className="badge">LangGraph 并行分支</span>
            <span className="badge">Send fan-out 候选评估</span>
            <span className="badge">Backtrader 机构级回测</span>
            <span className="badge">DeepSeek 驱动因子与评审</span>
          </div>
          <div className="metric-strip" style={{ marginTop: 20 }}>
            <div className="metric-panel">
              <span className="eyebrow">架构层次</span>
              <strong>10 层</strong>
              <div style={{ color: "var(--muted)", marginTop: 6 }}>接入、路由、规划、能力、记忆、模型、执行、检索、评估、安全</div>
            </div>
            <div className="metric-panel">
              <span className="eyebrow">并行分支</span>
              <strong>{topology ? topology.parallel_branches.length : 3}</strong>
              <div style={{ color: "var(--muted)", marginTop: 6 }}>检索、股票池构建、风控设计并行收集上下文</div>
            </div>
            <div className="metric-panel">
              <span className="eyebrow">闭环能力</span>
              <strong>{result?.review_history.length ?? 0} 轮</strong>
              <div style={{ color: "var(--muted)", marginTop: 6 }}>评审、优化、回测回流形成真实研究闭环</div>
            </div>
            <div className="metric-panel">
              <span className="eyebrow">平台出口</span>
              <strong>3 个</strong>
              <div style={{ color: "var(--muted)", marginTop: 6 }}>工作台、实验中心、报告中心统一联动</div>
            </div>
          </div>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", marginTop: 20 }}>
            <Link href="/experiments" className="badge" style={{ textDecoration: "none" }}>查看实验中心</Link>
            <Link href="/report" className="badge" style={{ textDecoration: "none" }}>查看报告中心</Link>
          </div>
        </div>

        <div className="card" style={{ padding: 22, background: "var(--panel-strong)" }}>
          <div className="eyebrow">Execution Topology</div>
          <h2 style={{ margin: "10px 0 8px", fontSize: 28 }}>企业执行拓扑</h2>
          <p className="section-copy" style={{ marginBottom: 16 }}>
            当前系统不是单线流程，而是“并行上下文收集 + 评审驱动优化回流 + 审计留痕”的图式执行底座。
          </p>
          <div className="surface" style={{ padding: 16, marginBottom: 14 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>并行分支</div>
            <div style={{ display: "grid", gap: 8 }}>
              {(topology?.parallel_branches ?? ["RetrievalAgent", "UniverseAgent", "RiskAgent"]).map((item) => (
                <div key={item} style={{ padding: "10px 12px", borderRadius: 14, background: "#fff", border: "1px solid var(--line)" }}>
                  {item}
                </div>
              ))}
            </div>
          </div>
          <div className="surface" style={{ padding: 16, marginBottom: 14 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>优化闭环</div>
            <div style={{ color: "var(--muted)", lineHeight: 1.8 }}>
              {topology?.loop ?? "EvaluatorAgent -> OptimizeAgent -> candidate_backtest fan-out -> SelectionAgent -> BacktestAgent"}
            </div>
          </div>
          <div className="surface" style={{ padding: 16 }}>
            <div style={{ fontWeight: 700, marginBottom: 8 }}>核心节点</div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              {(topology?.nodes ?? []).slice(0, 8).map((item) => (
                <span key={item} className="badge">{item}</span>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "420px 1fr", gap: 22, alignItems: "start" }}>
        <section className="card" style={{ padding: 24 }}>
          <h2 style={{ marginTop: 0 }}>策略研发工作台</h2>
          <p style={{ color: "var(--muted)", lineHeight: 1.7 }}>
            在这里输入策略需求，系统会自动完成需求拆解、知识检索、策略规格生成、回测实验和优化建议输出。
          </p>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginBottom: 12 }}>
            <label style={{ display: "grid", gap: 6, fontSize: 14, color: "#5b5247" }}>
              <span>开始日期</span>
              <input
                type="date"
                value={startDate}
                onChange={(e) => setStartDate(e.target.value)}
                style={inputStyle}
              />
            </label>
            <label style={{ display: "grid", gap: 6, fontSize: 14, color: "#5b5247" }}>
              <span>结束日期</span>
              <input
                type="date"
                value={endDate}
                onChange={(e) => setEndDate(e.target.value)}
                style={inputStyle}
              />
            </label>
          </div>
          <label style={{ display: "grid", gap: 6, fontSize: 14, color: "#5b5247", marginBottom: 12 }}>
            <span>股票池代码</span>
            <input
              value={stockPoolText}
              onChange={(e) => setStockPoolText(e.target.value)}
              placeholder="例如：300308,300502,603019,688256"
              style={inputStyle}
            />
          </label>
          <textarea
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            style={{
              width: "100%",
              minHeight: 220,
              borderRadius: 18,
              border: "1px solid var(--line)",
              padding: 16,
              resize: "vertical",
              background: "#fffdfa",
            }}
          />
          <button
            onClick={runResearch}
            disabled={loading}
            style={{
              marginTop: 16,
              width: "100%",
              border: 0,
              borderRadius: 16,
              padding: "14px 18px",
              background: "linear-gradient(135deg, #0f5f5c, #164e63)",
              color: "#fff",
              fontWeight: 700,
              cursor: loading ? "not-allowed" : "pointer",
              opacity: loading ? 0.75 : 1,
            }}
          >
            {loading ? "正在执行企业级研发链路..." : "启动策略研发链路"}
          </button>
          {error ? (
            <div style={{ marginTop: 16, color: "#b42318", background: "#fef3f2", padding: 14, borderRadius: 14 }}>
              {error}
            </div>
          ) : null}
        </section>

        <section style={{ display: "grid", gap: 20 }}>
          <div className="card" style={{ padding: 22 }}>
            <h2 style={{ marginTop: 0 }}>智能体链路总览</h2>
            {result ? (
              <>
                <p style={{ marginTop: 0, lineHeight: 1.8 }}>{result.session_summary}</p>
                {result.intent_analysis ? (
                  <div style={{ marginBottom: 16, background: "#f7fbfa", border: "1px solid var(--line)", borderRadius: 16, padding: 14 }}>
                    <div style={{ fontWeight: 700, marginBottom: 6 }}>AI 需求拆解摘要</div>
                    <div style={{ color: "var(--muted)", lineHeight: 1.7, marginBottom: 8 }}>{result.intent_analysis.summary}</div>
                    <div style={{ fontSize: 14, color: "#334155", lineHeight: 1.8 }}>
                      <strong>重写 Query：</strong>{result.intent_analysis.rewritten_query}
                    </div>
                  </div>
                ) : null}
                <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 16 }}>
                  <span className="badge">{result.execution_engine}</span>
                  <span className="badge">数据源: {result.data_source_used}</span>
                  <span className="badge">实验ID: {result.experiment_id.slice(0, 8)}</span>
                  <span className="badge">并行分支: 检索 / 股票池 / 风控</span>
                  <span className="badge">优化回流: {result.optimization_round} 轮</span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                  <Block title="执行计划">
                    <ul style={listStyle}>
                      {result.plan.map((item) => (
                        <li key={`${item.owner}-${item.step}`}>{item.owner}：{item.step}</li>
                      ))}
                    </ul>
                  </Block>
                  <Block title="调用记录">
                    <ul style={listStyle}>
                      {result.tool_calls.map((item) => (
                        <li key={`${item.tool}-${item.kind}`}>{item.kind} / {item.tool} / {item.status}</li>
                      ))}
                    </ul>
                  </Block>
                </div>
                {result.system_diagnostics ? (
                  <div style={{ marginTop: 18 }}>
                    <Block title="执行诊断">
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 12 }}>
                        <SummaryCard label="并行分支" value={`${result.system_diagnostics.parallel_branches}`} />
                        <SummaryCard label="评审轮次" value={`${result.system_diagnostics.review_rounds}`} />
                        <SummaryCard label="优化轮次" value={`${result.system_diagnostics.optimization_rounds}`} />
                        <SummaryCard label="总调用数" value={`${result.system_diagnostics.total_tool_calls}`} />
                        <SummaryCard label="AI 成功调用" value={`${result.system_diagnostics.llm_success_calls}`} />
                        <SummaryCard label="回退调用" value={`${result.system_diagnostics.fallback_calls}`} />
                      </div>
                      <p style={{ marginTop: 12, color: "var(--muted)", lineHeight: 1.7 }}>
                        {result.system_diagnostics.topology_summary}
                      </p>
                    </Block>
                  </div>
                ) : null}
                {result.review_history.length ? (
                  <div style={{ marginTop: 18 }}>
                    <Block title="LangGraph 评审闭环">
                      <div style={{ display: "grid", gap: 12 }}>
                        {result.review_history.map((item) => (
                          <div key={`${item.current_round}-${item.decision}`} style={{ background: "#fff", border: "1px solid var(--line)", borderRadius: 14, padding: 12 }}>
                            <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap", marginBottom: 8 }}>
                              <strong>第 {item.current_round} 轮评审</strong>
                              <DecisionBadge decision={item.decision} />
                            </div>
                            <div style={{ color: "var(--muted)", lineHeight: 1.7, marginBottom: 8 }}>{item.summary}</div>
                            <div style={{ fontSize: 14, color: "#334155" }}>评审分数：{item.score}</div>
                          </div>
                        ))}
                      </div>
                    </Block>
                  </div>
                ) : null}
              </>
            ) : (
              <Placeholder text="执行后将在这里显示多智能体编排路径、Skills 调用与 MCP 接入记录。" />
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <h2 style={{ marginTop: 0 }}>策略规格与知识增强</h2>
            {result ? (
              <div style={{ display: "grid", gap: 18 }}>
                {result.intent_analysis ? (
                  <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                    <Block title="需求拆解与 Query 重写">
                      <p><strong>状态：</strong>{result.intent_analysis.enabled ? "已启用 DeepSeek" : "回退为规则增强"}{result.intent_analysis.model ? ` / ${result.intent_analysis.model}` : ""}</p>
                      <p><strong>重写 Query：</strong>{result.intent_analysis.rewritten_query}</p>
                      <div>
                        <strong>任务拆解：</strong>
                        <ul style={listStyle}>
                          {result.intent_analysis.task_breakdown.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    </Block>
                    <Block title="约束与关注点">
                      <div>
                        <strong>约束条件：</strong>
                        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 8 }}>
                          {result.intent_analysis.constraints.map((item) => (
                            <span key={item} className="badge">{item}</span>
                          ))}
                        </div>
                      </div>
                      <div style={{ marginTop: 12 }}>
                        <strong>关注点：</strong>
                        <ul style={listStyle}>
                          {result.intent_analysis.focus_points.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    </Block>
                  </div>
                ) : null}
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                  <Block title="策略规格">
                    <p><strong>模板：</strong>{result.selected_template}</p>
                    <p><strong>类别：</strong>{result.strategy_spec.category}</p>
                    <p><strong>摘要：</strong>{result.strategy_spec.summary}</p>
                    <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                      {result.strategy_spec.factors.map((factor) => (
                        <span key={factor} className="badge">{factor}</span>
                      ))}
                    </div>
                  </Block>
                  <Block title="知识召回">
                    <ul style={listStyle}>
                      {result.retrieved_knowledge.map((item) => (
                        <li key={item.title}>{item.title}（{item.score.toFixed(2)}）</li>
                      ))}
                    </ul>
                  </Block>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                  {result.universe_selection ? (
                    <Block title="AI 股票池构建">
                      <p style={{ marginTop: 0 }}>
                        <strong>状态：</strong>
                        {result.universe_selection.enabled ? "已启用 DeepSeek" : "回退为规则增强"}
                        {result.universe_selection.model ? ` / ${result.universe_selection.model}` : ""}
                      </p>
                      <p><strong>股票池：</strong>{result.universe_selection.universe_name}</p>
                      <p><strong>基准：</strong>{result.universe_selection.benchmark_code}</p>
                      <p><strong>说明：</strong>{result.universe_selection.rationale}</p>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 8 }}>
                        {result.universe_selection.selected_codes.map((item) => (
                          <span key={item} className="badge">{item}</span>
                        ))}
                      </div>
                      <ul style={listStyle}>
                        {result.universe_selection.filters.map((item) => (
                          <li key={item}>{item}</li>
                        ))}
                      </ul>
                    </Block>
                  ) : null}
                  {result.risk_assessment ? (
                    <Block title="AI 风控约束设计">
                      <p style={{ marginTop: 0 }}>
                        <strong>状态：</strong>
                        {result.risk_assessment.enabled ? "已启用 DeepSeek" : "回退为规则增强"}
                        {result.risk_assessment.model ? ` / ${result.risk_assessment.model}` : ""}
                      </p>
                      <p><strong>摘要：</strong>{result.risk_assessment.summary}</p>
                      <div>
                        <strong>风控约束：</strong>
                        <ul style={{ ...listStyle, marginTop: 8 }}>
                          {result.risk_assessment.guardrails.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                      <div>
                        <strong>参数覆盖：</strong>
                        <pre style={{ ...preStyle, marginTop: 8 }}>
                          {JSON.stringify(result.risk_assessment.param_overrides, null, 2)}
                        </pre>
                      </div>
                    </Block>
                  ) : null}
                </div>
                {result.retrieval_summary ? (
                  <Block title="AI 检索增强与证据总结">
                    <div style={{ display: "grid", gap: 10 }}>
                      <p style={{ margin: 0 }}>
                        <strong>状态：</strong>
                        {result.retrieval_summary.enabled ? "已启用 DeepSeek" : "回退为规则增强"}
                        {result.retrieval_summary.model ? ` / ${result.retrieval_summary.model}` : ""}
                      </p>
                      <p style={{ margin: 0 }}><strong>摘要：</strong>{result.retrieval_summary.summary}</p>
                      <div>
                        <strong>Query 改写候选：</strong>
                        <ul style={listStyle}>
                          {result.retrieval_summary.query_rewrites.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                      <div>
                        <strong>证据提炼：</strong>
                        <ul style={listStyle}>
                          {result.retrieval_summary.evidence_points.map((item) => (
                            <li key={item}>{item}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </Block>
                ) : null}
                {result.llm_factor_tuning ? (
                  <Block title="大模型因子增强">
                    <div style={{ display: "grid", gap: 10 }}>
                      <p style={{ margin: 0 }}>
                        <strong>状态：</strong>
                        {result.llm_factor_tuning.enabled ? "已启用 DeepSeek" : "回退为规则增强"}
                        {result.llm_factor_tuning.model ? ` / ${result.llm_factor_tuning.model}` : ""}
                      </p>
                      <p style={{ margin: 0 }}><strong>摘要：</strong>{result.llm_factor_tuning.summary}</p>
                      <p style={{ margin: 0 }}><strong>依据：</strong>{result.llm_factor_tuning.rationale}</p>
                      <div>
                        <strong>因子调整：</strong>
                        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 8 }}>
                          {result.llm_factor_tuning.factor_adjustments.map((factor) => (
                            <span key={factor} className="badge">{factor}</span>
                          ))}
                        </div>
                      </div>
                      <div>
                        <strong>参数建议：</strong>
                        <pre style={{ ...preStyle, marginTop: 8 }}>
                          {JSON.stringify(result.llm_factor_tuning.param_adjustments, null, 2)}
                        </pre>
                      </div>
                      {result.llm_factor_tuning.risk_notes.length ? (
                        <div>
                          <strong>风险提示：</strong>
                          <ul style={{ ...listStyle, marginTop: 8 }}>
                            {result.llm_factor_tuning.risk_notes.map((item) => (
                              <li key={item}>{item}</li>
                            ))}
                          </ul>
                        </div>
                      ) : null}
                    </div>
                  </Block>
                ) : null}
              </div>
            ) : (
              <Placeholder text="这里会显示策略规格、因子提示、向量检索召回结果和知识增强证据。" />
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <h2 style={{ marginTop: 0 }}>策略表现概览</h2>
            {result ? (
              <div style={{ display: "grid", gap: 18 }}>
                {result.backtest_metrics ? (
                  <PerformanceOverview
                    metrics={result.backtest_metrics}
                    config={result.backtest_config}
                    series={result.backtest_series}
                    candidates={result.optimization_candidates}
                    optimizationInsights={result.optimization_insights}
                  />
                ) : (
                  <Placeholder text="本轮未执行回测。" />
                )}
              </div>
            ) : (
              <Placeholder text="这里将展示策略收益、超额收益、AI板块等权基准对比净值曲线和参数优化候选。" />
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <h2 style={{ marginTop: 0 }}>企业级协同与评审证据</h2>
            {result ? (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                <Block title="并行协同路径">
                  <ul style={listStyle}>
                    <li>IntentAgent 完成需求拆解与 Query 重写</li>
                    <li>RetrievalAgent、UniverseAgent、RiskAgent 并行收集上下文</li>
                    <li>SpecAgent 汇总检索、股票池与风控约束生成策略规格</li>
                    <li>OptimizeAgent 生成候选参数后，LangGraph 使用 fan-out 并行评估多组参数</li>
                    <li>BacktestAgent 执行主回测，EvaluatorAgent 决策是否继续优化</li>
                  </ul>
                </Block>
                <Block title="评审结论">
                  {result.review_history.length ? (
                    <div style={{ display: "grid", gap: 10 }}>
                      {result.review_history.map((item) => (
                        <div key={`review-${item.current_round}`} style={{ background: "#fff", border: "1px solid var(--line)", borderRadius: 14, padding: 12 }}>
                          <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 6 }}>
                            <strong>第 {item.current_round} 轮</strong>
                            <DecisionBadge decision={item.decision} />
                          </div>
                          <div style={{ color: "var(--muted)", lineHeight: 1.7 }}>{item.summary}</div>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <Placeholder text="当前未生成评审历史。" />
                  )}
                </Block>
              </div>
            ) : (
              <Placeholder text="这里会展示 LangGraph 并行分支、评审回流和多轮优化证据。" />
            )}
          </div>

          <div className="card" style={{ padding: 22 }}>
            <h2 style={{ marginTop: 0 }}>策略代码与研发报告</h2>
            {result ? (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
                <Block title="策略代码骨架">
                  <pre style={preStyle}>{result.strategy_code}</pre>
                </Block>
                <Block title="报告摘要">
                  <pre style={preStyle}>{result.report_markdown}</pre>
                </Block>
              </div>
            ) : (
              <Placeholder text="这里会输出策略代码骨架、报告摘要和研发留痕说明。" />
            )}
          </div>
        </section>
      </div>
    </main>
  );
}

function Block({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div style={{ background: "#fcfaf4", border: "1px solid var(--line)", borderRadius: 18, padding: 16 }}>
      <div style={{ fontWeight: 700, marginBottom: 10 }}>{title}</div>
      {children}
    </div>
  );
}

function Placeholder({ text }: { text: string }) {
  return <p style={{ margin: 0, color: "var(--muted)", lineHeight: 1.8 }}>{text}</p>;
}

function MetricGrid({ metrics }: { metrics: NonNullable<ResearchResponse["backtest_metrics"]> }) {
  const items = [
    ["策略收益率", `${metrics.return_rate}%`],
    ["基准收益率", `${metrics.baseline_return_rate}%`],
    ["超额收益", `${metrics.excess_return_rate}%`],
    ["最大回撤", `${metrics.max_drawdown}%`],
    ["夏普比率", `${metrics.sharpe_ratio}`],
    ["胜率", `${metrics.win_rate}%`],
    ["盈亏比", `${metrics.profit_loss_ratio}`],
  ];
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 12 }}>
      {items.map(([label, value]) => (
        <div key={label} style={{ background: "#fff", border: "1px solid var(--line)", borderRadius: 14, padding: 14 }}>
          <div style={{ color: "var(--muted)", fontSize: 13 }}>{label}</div>
          <div style={{ marginTop: 6, fontWeight: 700, fontSize: 22 }}>{value}</div>
        </div>
      ))}
    </div>
  );
}

function PerformanceOverview({
  metrics,
  config,
  series,
  candidates,
  optimizationInsights,
}: {
  metrics: NonNullable<ResearchResponse["backtest_metrics"]>;
  config: ResearchResponse["backtest_config"];
  series: ResearchResponse["backtest_series"];
  candidates: ResearchResponse["optimization_candidates"];
  optimizationInsights?: ResearchResponse["optimization_insights"];
}) {
  const topItems = [
    { label: "策略收益", value: `${metrics.return_rate}%`, tone: metrics.return_rate >= 0 ? "#d92d20" : "#1d4ed8" },
    { label: "超额收益", value: `${metrics.excess_return_rate}%`, tone: metrics.excess_return_rate >= 0 ? "#d92d20" : "#1d4ed8" },
    { label: benchmarkLabel(config.benchmark_code), value: `${metrics.baseline_return_rate}%`, tone: metrics.baseline_return_rate >= 0 ? "#15803d" : "#1d4ed8" },
  ];
  const secondaryItems = [
    { label: "胜率", value: `${metrics.win_rate}%` },
    { label: "夏普比率", value: `${metrics.sharpe_ratio}` },
    { label: "最大回撤", value: `${metrics.max_drawdown}%` },
    { label: "盈亏比", value: `${metrics.profit_loss_ratio}` },
  ];

  return (
    <div style={{ display: "grid", gap: 18 }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 14 }}>
        {topItems.map((item) => (
          <SummaryCard key={item.label} label={item.label} value={item.value} tone={item.tone} />
        ))}
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 14 }}>
        {secondaryItems.map((item) => (
          <SummaryCard key={item.label} label={item.label} value={item.value} />
        ))}
      </div>
      <Block title="策略净值对比">
        <BacktestChart series={series} benchmarkName={benchmarkLabel(config.benchmark_code)} />
        <div style={{ marginTop: 12, color: "var(--muted)", fontSize: 14, lineHeight: 1.7 }}>
          回测配置：基准 {config.benchmark_code} / 初始资金 {config.initial_cash.toLocaleString()} / 手续费 {config.commission} / 滑点 {config.slippage}
        </div>
      </Block>
      <Block title="参数优化候选">
        {optimizationInsights ? (
          <div style={{ marginBottom: 12, background: "#f7fbfa", border: "1px solid var(--line)", borderRadius: 14, padding: 12 }}>
            <div style={{ fontWeight: 700, marginBottom: 6 }}>
              AI 优化建议
              {optimizationInsights.model ? ` / ${optimizationInsights.model}` : ""}
            </div>
            <div style={{ color: "var(--muted)", lineHeight: 1.7 }}>{optimizationInsights.rationale}</div>
            {optimizationInsights.candidate_briefs.length ? (
              <ul style={{ ...listStyle, marginTop: 8 }}>
                {optimizationInsights.candidate_briefs.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}
        <div style={{ display: "grid", gap: 10 }}>
          {candidates.map((item) => (
            <div
              key={item.rank}
              style={{
                display: "grid",
                gridTemplateColumns: "120px 1fr 120px 120px 120px",
                gap: 12,
                alignItems: "center",
                background: "#fff",
                border: "1px solid var(--line)",
                borderRadius: 14,
                padding: 12,
              }}
            >
              <div style={{ fontWeight: 700 }}>候选 {item.rank}</div>
              <div style={{ color: "var(--muted)", fontSize: 14 }}>{JSON.stringify(item.params)}</div>
              <div>收益 {item.metrics.return_rate}%</div>
              <div>回撤 {item.metrics.max_drawdown}%</div>
              <div>夏普 {item.metrics.sharpe_ratio}</div>
            </div>
          ))}
        </div>
      </Block>
    </div>
  );
}

function SummaryCard({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone?: string;
}) {
  return (
    <div style={{ background: "#f6f2e8", borderRadius: 16, padding: 18, textAlign: "center", border: "1px solid #e4d9c3" }}>
      <div style={{ color: "#5b5247", fontSize: 14 }}>{label}</div>
      <div style={{ marginTop: 8, fontSize: 28, fontWeight: 800, color: tone ?? "#111827" }}>{value}</div>
    </div>
  );
}

function DecisionBadge({ decision }: { decision: "accept" | "optimize" | "stop" }) {
  const config = {
    accept: { label: "通过", tone: "#15803d", bg: "#ecfdf3" },
    optimize: { label: "继续优化", tone: "#b54708", bg: "#fffaeb" },
    stop: { label: "停止迭代", tone: "#b42318", bg: "#fef3f2" },
  }[decision];
  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        minWidth: 88,
        borderRadius: 999,
        padding: "4px 10px",
        fontSize: 13,
        fontWeight: 700,
        color: config.tone,
        background: config.bg,
      }}
    >
      {config.label}
    </span>
  );
}

function BacktestChart({
  series,
  benchmarkName = "基准净值",
}: {
  series: ResearchResponse["backtest_series"];
  benchmarkName?: string;
}) {
  const width = 920;
  const height = 360;
  const padding = 46;
  const values = series.flatMap((item) => [item.strategy_nav, item.baseline_nav, item.excess_nav]);
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const valueRange = Math.max(maxValue - minValue, 0.01);

  const toX = (index: number) => {
    if (series.length <= 1) return padding;
    return padding + (index / (series.length - 1)) * (width - padding * 2);
  };

  const toY = (value: number) => {
    return height - padding - ((value - minValue) / valueRange) * (height - padding * 2);
  };

  const buildPath = (selector: (item: ResearchResponse["backtest_series"][number]) => number) =>
    series
      .map((item, index) => `${index === 0 ? "M" : "L"} ${toX(index).toFixed(2)} ${toY(selector(item)).toFixed(2)}`)
      .join(" ");

  const strategyPath = buildPath((item) => item.strategy_nav);
  const baselinePath = buildPath((item) => item.baseline_nav);
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1].map((ratio) => {
    const value = minValue + valueRange * ratio;
    return { y: toY(value), value: value.toFixed(2) };
  });
  const xLabels = [0, Math.floor((series.length - 1) / 2), series.length - 1]
    .filter((index, position, array) => array.indexOf(index) === position)
    .map((index) => ({
      x: toX(index),
      label: series[index]?.date ?? "",
    }));
  const latest = series[series.length - 1];

  return (
    <div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto", display: "block" }}>
        <rect x="0" y="0" width={width} height={height} rx="18" fill="#fffdfa" />
        {ticks.map((tick) => (
          <g key={tick.value}>
            <line
              x1={padding}
              y1={tick.y}
              x2={width - padding}
              y2={tick.y}
              stroke="#e8ddc7"
              strokeDasharray="4 6"
            />
            <text x={8} y={tick.y + 4} fontSize="12" fill="#7c6f5d">
              {tick.value}
            </text>
          </g>
        ))}
        {xLabels.map((item) => (
          <text key={item.label} x={item.x - 18} y={height - 6} fontSize="12" fill="#7c6f5d">
            {item.label}
          </text>
        ))}
        <path d={baselinePath} fill="none" stroke="#1d4ed8" strokeWidth="3" strokeLinecap="round" />
        <path d={strategyPath} fill="none" stroke="#ef4444" strokeWidth="4" strokeLinecap="round" />
      </svg>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 16, flexWrap: "wrap", marginTop: 12 }}>
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap" }}>
          <Legend color="#ef4444" label="策略净值" />
          <Legend color="#1d4ed8" label={`${benchmarkName}净值`} />
        </div>
        <div style={{ color: "var(--muted)", fontSize: 14 }}>
          最新净值：策略 {latest?.strategy_nav.toFixed(2)} / {benchmarkName} {latest?.baseline_nav.toFixed(2)}
        </div>
      </div>
    </div>
  );
}

function Legend({ color, label }: { color: string; label: string }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 8, color: "var(--muted)", fontSize: 14 }}>
      <span style={{ width: 18, height: 4, borderRadius: 999, background: color, display: "inline-block" }} />
      <span>{label}</span>
    </div>
  );
}

const listStyle: CSSProperties = {
  margin: 0,
  paddingLeft: 18,
  lineHeight: 1.8,
};

const preStyle: CSSProperties = {
  margin: 0,
  whiteSpace: "pre-wrap",
  wordBreak: "break-word",
  background: "#fff",
  border: "1px solid var(--line)",
  borderRadius: 14,
  padding: 14,
  maxHeight: 360,
  overflow: "auto",
  lineHeight: 1.6,
};

const inputStyle: CSSProperties = {
  width: "100%",
  borderRadius: 14,
  border: "1px solid var(--line)",
  padding: "12px 14px",
  background: "#fffdfa",
};

function benchmarkLabel(code: string) {
  if (code === "AI_POOL" || code === "AI_EQ" || code === "AI_STOCK_POOL") return "AI板块等权基准";
  if (code === "000300") return "沪深300";
  if (code === "000001") return "上证指数";
  if (code === "399006") return "创业板指";
  return code;
}
