"use client";

import { useEffect, useState } from "react";

type ExperimentRecord = {
  experiment_id: string;
  created_at: string;
  selected_template: string;
  execution_engine: string;
  data_source_used: string;
  benchmark_code: string;
  backtest_metrics?: {
    return_rate: number;
    baseline_return_rate: number;
    excess_return_rate: number;
    max_drawdown: number;
    sharpe_ratio: number;
    win_rate: number;
    profit_loss_ratio: number;
  } | null;
  report_markdown: string;
};

export default function ReportPage() {
  const [record, setRecord] = useState<ExperimentRecord | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    async function load() {
      try {
        const response = await fetch("http://127.0.0.1:8300/api/v1/experiments/recent?limit=1");
        if (!response.ok) {
          throw new Error("报告中心接口调用失败");
        }
        const data = (await response.json()) as { items: ExperimentRecord[] };
        if (mounted) {
          setRecord(data.items[0] ?? null);
        }
      } catch (err) {
        if (mounted) {
          setError(err instanceof Error ? err.message : "报告加载失败");
        }
      } finally {
        if (mounted) {
          setLoading(false);
        }
      }
    }
    load();
    return () => {
      mounted = false;
    };
  }, []);

  return (
    <main className="shell">
      <div className="card" style={{ padding: 28, marginBottom: 22 }}>
        <div className="eyebrow">Report Center</div>
        <h1 className="section-title" style={{ marginTop: 12 }}>策略报告与知识沉淀中心</h1>
        <p className="section-copy">
          该页面展示最近一次实验的研究报告、关键绩效指标与实验元信息，用于研究复盘与知识沉淀。
        </p>
        <div className="metric-strip" style={{ marginTop: 20 }}>
          <div className="metric-panel">
            <span className="eyebrow">最新记录</span>
            <strong>{record ? record.selected_template : "-"}</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>最近一次策略实验对应的报告对象</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">输出形态</span>
            <strong>Markdown</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>支持沉淀到知识库或论文材料</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">证据内容</span>
            <strong>指标+结论</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>保留策略表现与执行结论</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">适用对象</span>
            <strong>复盘/答辩</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>适合作为报告中心和答辩支撑页</div>
          </div>
        </div>
      </div>

      {loading ? <div className="card" style={{ padding: 24 }}>正在加载最新报告...</div> : null}
      {error ? <div className="card" style={{ padding: 24, color: "#b42318" }}>{error}</div> : null}

      {record ? (
        <>
          <div className="card" style={{ padding: 24, marginBottom: 22 }}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 16, flexWrap: "wrap" }}>
              <div>
                <h2 style={{ marginTop: 0, marginBottom: 8 }}>{record.selected_template}</h2>
                <div style={{ color: "var(--muted)", lineHeight: 1.8 }}>
                  {record.execution_engine} / {record.data_source_used} / 基准 {record.benchmark_code}
                </div>
              </div>
              <div className="badge">{record.experiment_id.slice(0, 8)}</div>
            </div>
            {record.backtest_metrics ? (
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 12, marginTop: 18 }}>
                <Metric label="收益率" value={`${record.backtest_metrics.return_rate}%`} />
                <Metric label="超额收益" value={`${record.backtest_metrics.excess_return_rate}%`} />
                <Metric label="最大回撤" value={`${record.backtest_metrics.max_drawdown}%`} />
                <Metric label="夏普比率" value={`${record.backtest_metrics.sharpe_ratio}`} />
              </div>
            ) : null}
          </div>

          <div className="card" style={{ padding: 24 }}>
            <h2 style={{ marginTop: 0 }}>最新研究报告</h2>
            <pre
              style={{
                margin: 0,
                whiteSpace: "pre-wrap",
                wordBreak: "break-word",
                background: "#fff",
                border: "1px solid var(--line)",
                borderRadius: 16,
                padding: 18,
                lineHeight: 1.7,
                overflow: "auto",
              }}
            >
              {record.report_markdown}
            </pre>
          </div>
        </>
      ) : !loading && !error ? (
        <div className="card" style={{ padding: 24, color: "var(--muted)" }}>暂无实验报告。</div>
      ) : null}
    </main>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ background: "#fcfaf4", border: "1px solid var(--line)", borderRadius: 14, padding: 12 }}>
      <div style={{ color: "var(--muted)", fontSize: 13 }}>{label}</div>
      <div style={{ marginTop: 6, fontWeight: 700 }}>{value}</div>
    </div>
  );
}
