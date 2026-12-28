"use client";

import { useEffect, useState } from "react";

type ExperimentItem = {
  experiment_id: string;
  created_at: string;
  selected_template: string;
  execution_engine: string;
  data_source_used: string;
  benchmark_code: string;
  backtest_metrics?: {
    return_rate: number;
    max_drawdown: number;
    sharpe_ratio: number;
  } | null;
};

export default function ExperimentsPage() {
  const [items, setItems] = useState<ExperimentItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;
    async function load() {
      try {
        const response = await fetch("http://127.0.0.1:8300/api/v1/experiments/recent?limit=8");
        if (!response.ok) {
          throw new Error("实验中心接口调用失败");
        }
        const data = (await response.json()) as { items: ExperimentItem[] };
        if (mounted) {
          setItems(data.items);
        }
      } catch (err) {
        if (mounted) {
          setError(err instanceof Error ? err.message : "实验记录加载失败");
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
        <div className="eyebrow">Experiment Center</div>
        <h1 className="section-title" style={{ marginTop: 12 }}>回测实验与评估中心</h1>
        <p className="section-copy">
          该页面面向企业级量化研发的实验管理场景，用于展示最近实验、回测配置、数据源、收益回撤指标与研发留档。
        </p>
        <div className="metric-strip" style={{ marginTop: 20 }}>
          <div className="metric-panel">
            <span className="eyebrow">实验样本</span>
            <strong>{loading ? "-" : items.length}</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>当前读取最近实验记录</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">评估维度</span>
            <strong>4 项</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>收益、回撤、夏普、时间留档</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">数据口径</span>
            <strong>统一</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>实验配置与基准口径同步记录</div>
          </div>
          <div className="metric-panel">
            <span className="eyebrow">用途</span>
            <strong>复盘</strong>
            <div style={{ color: "var(--muted)", marginTop: 6 }}>支持实验复盘与论文证据整理</div>
          </div>
        </div>
      </div>

      <div className="card" style={{ padding: 24 }}>
        <h2 style={{ marginTop: 0 }}>最近实验</h2>
        {loading ? <p style={{ color: "var(--muted)" }}>正在加载实验记录...</p> : null}
        {error ? <p style={{ color: "#b42318" }}>{error}</p> : null}
        {!loading && !error ? (
          <div style={{ display: "grid", gap: 14 }}>
            {items.map((item) => (
              <div
                key={item.experiment_id}
                style={{
                  border: "1px solid var(--line)",
                  borderRadius: 18,
                  padding: 18,
                  background: "#fcfaf4",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}>
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 18 }}>{item.selected_template}</div>
                    <div style={{ color: "var(--muted)", marginTop: 6 }}>
                      {item.execution_engine} / {item.data_source_used} / 基准 {item.benchmark_code}
                    </div>
                  </div>
                  <div className="badge">{item.experiment_id.slice(0, 8)}</div>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: 12, marginTop: 16 }}>
                  <Metric label="创建时间" value={item.created_at.replace("T", " ")} />
                  <Metric label="收益率" value={item.backtest_metrics ? `${item.backtest_metrics.return_rate}%` : "-"} />
                  <Metric label="最大回撤" value={item.backtest_metrics ? `${item.backtest_metrics.max_drawdown}%` : "-"} />
                  <Metric label="夏普比率" value={item.backtest_metrics ? `${item.backtest_metrics.sharpe_ratio}` : "-"} />
                </div>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </main>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div style={{ background: "#fff", border: "1px solid var(--line)", borderRadius: 14, padding: 12 }}>
      <div style={{ color: "var(--muted)", fontSize: 13 }}>{label}</div>
      <div style={{ marginTop: 6, fontWeight: 700 }}>{value}</div>
    </div>
  );
}
