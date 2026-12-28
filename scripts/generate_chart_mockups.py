from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch


ROOT = Path("/Users/root1/Desktop/中期答辩(1)")
PROJECT = ROOT / "quant-strategy-agent-platform"
DATA = PROJECT / "backend" / "data"
OUT = PROJECT / "docs" / "experiment-chart-designs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1f2933"
MUTED = "#6b7280"
GRID = "#d8dee6"
GREEN = "#1c7c6b"
BLUE = "#2c5f9e"
ORANGE = "#c46a2f"
RED = "#b84a4a"
PANEL = "#fbfcfd"
BG = "#f4f7fa"


def _fig(width=12, height=7):
    fig, ax = plt.subplots(figsize=(width, height), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    return fig, ax


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#aeb7c2")
    ax.spines["bottom"].set_color("#aeb7c2")
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    ax.tick_params(colors=MUTED, labelsize=9)


def load_stock_panel() -> pd.DataFrame:
    frames = []
    for path in sorted((DATA / "cache").glob("stock_*.csv")):
        df = pd.read_csv(path, parse_dates=["date"])
        frames.append(df[["date", "stock_code", "close"]])
    panel = pd.concat(frames, ignore_index=True)
    pivot = panel.pivot(index="date", columns="stock_code", values="close").sort_index()
    return pivot.ffill().dropna(how="all")


def nav_series_from_cache() -> pd.DataFrame:
    prices = load_stock_panel()
    returns = prices.pct_change().fillna(0)
    ai_pool = pd.read_csv(DATA / "cache" / "benchmark_AI_POOL.csv", parse_dates=["date"]).set_index("date")

    ma_short = prices.rolling(5).mean()
    ma_long = prices.rolling(20).mean()
    ma_signal = (ma_short > ma_long).astype(float)
    ma_weight = ma_signal.div(ma_signal.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    ma_nav = (1 + (ma_weight.shift(1).fillna(0) * returns).sum(axis=1)).cumprod() - 1

    momentum = prices.pct_change(20)
    ranks = momentum.rank(axis=1, ascending=False, method="first")
    mom_signal = (ranks <= 4).astype(float)
    mom_weight = mom_signal.div(mom_signal.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    mom_nav = (1 + (mom_weight.shift(1).fillna(0) * returns).sum(axis=1)).cumprod() - 1

    merged = pd.DataFrame(
        {
            "AI_POOL等权基准": ai_pool["baseline_nav"],
            "双均线研究样例": ma_nav,
            "动量研究样例": mom_nav,
        }
    ).dropna()
    return merged


def draw_nav_drawdown():
    nav = nav_series_from_cache()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.5, 8.2), dpi=180, gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor(BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        _style_axis(ax)

    colors = {
        "AI_POOL等权基准": "#2c5f9e",
        "双均线研究样例": "#1c7c6b",
        "动量研究样例": "#c46a2f",
    }
    for col in nav.columns:
        ax1.plot(nav.index, nav[col] * 100, label=col, linewidth=2.0, color=colors[col])
    ax1.set_title("策略净值与AI_POOL基准对比", loc="left", fontsize=16, fontweight="bold", color=INK, pad=14)
    ax1.text(nav.index[0], ax1.get_ylim()[1] * 0.88, "基于本地缓存A股AI板块日频数据生成的图表样式", color=MUTED, fontsize=9)
    ax1.set_ylabel("累计收益率 / %", color=MUTED)
    ax1.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    for col in nav.columns:
        wealth = 1 + nav[col]
        drawdown = wealth / wealth.cummax() - 1
        ax2.fill_between(nav.index, drawdown * 100, 0, alpha=0.18, color=colors[col])
        ax2.plot(nav.index, drawdown * 100, linewidth=1.4, color=colors[col])
    ax2.set_title("回撤曲线", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax2.set_ylabel("回撤 / %", color=MUTED)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.tight_layout(pad=2.0)
    fig.savefig(OUT / "design_01_nav_drawdown.png", bbox_inches="tight")
    plt.close(fig)


def draw_metric_summary():
    data = pd.DataFrame(
        [
            ["双均线策略", -6.52, -23.54, 13.82, -0.61],
            ["动量策略", -8.74, -25.77, 16.19, -0.62],
            ["简化多因子策略", 0.85, -16.18, 14.01, 0.11],
        ],
        columns=["策略模板", "策略收益率", "超额收益", "最大回撤", "夏普比率"],
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), dpi=180)
    fig.patch.set_facecolor(BG)
    metrics = [
        ("策略收益率", GREEN, "%"),
        ("超额收益", BLUE, "%"),
        ("最大回撤", ORANGE, "%"),
        ("夏普比率", RED, ""),
    ]
    for ax, (metric, color, suffix) in zip(axes.ravel(), metrics):
        ax.set_facecolor(PANEL)
        _style_axis(ax)
        bars = ax.bar(data["策略模板"], data[metric], color=color, alpha=0.86, width=0.56)
        ax.set_title(metric, loc="left", fontsize=12, fontweight="bold", color=INK)
        ax.axhline(0, color="#8792a0", linewidth=0.9)
        for bar in bars:
            value = bar.get_height()
            va = "bottom" if value >= 0 else "top"
            offset = 0.5 if value >= 0 else -0.5
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:.2f}{suffix}",
                ha="center",
                va=va,
                fontsize=9,
                color=INK,
                fontweight="bold",
            )
        ax.tick_params(axis="x", labelrotation=0)
    fig.suptitle("三类策略模板实验结果汇总", x=0.04, y=0.99, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.text(0.04, 0.94, "用于论文第六章：展示策略结果与AI_POOL基准对照后的关键指标", color=MUTED, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92), pad=2.0)
    fig.savefig(OUT / "design_02_metric_summary.png", bbox_inches="tight")
    plt.close(fig)


def draw_ablation_template():
    rows = ["单Agent", "多Agent完整系统", "无RiskAgent", "有RiskAgent", "无Review Loop", "有Review Loop"]
    cols = ["输出完整率", "回测成功率", "风险提示完整率", "无效优化控制"]
    values = np.array(
        [
            [0.62, 0.67, 0.30, 0.20],
            [0.90, 0.89, 0.86, 0.78],
            [0.86, 0.84, 0.35, 0.52],
            [0.90, 0.88, 0.88, 0.72],
            [0.84, 0.86, 0.72, 0.28],
            [0.90, 0.88, 0.86, 0.82],
        ]
    )
    fig, ax = _fig(12.5, 7.2)
    im = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(cols)), labels=cols)
    ax.set_yticks(np.arange(len(rows)), labels=rows)
    ax.tick_params(axis="x", labelsize=10, colors=INK)
    ax.tick_params(axis="y", labelsize=10, colors=INK)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j] * 100:.0f}%", ha="center", va="center", color=INK, fontsize=10, fontweight="bold")
    ax.set_title("消融实验结果展示模板", loc="left", fontsize=17, fontweight="bold", color=INK, pad=16)
    ax.text(-0.48, -0.92, "说明：此图为展示样式草案，跑批后替换为真实实验统计值", color=MUTED, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.ax.tick_params(labelsize=8, colors=MUTED)
    fig.tight_layout(pad=2)
    fig.savefig(OUT / "design_03_ablation_heatmap_template.png", bbox_inches="tight")
    plt.close(fig)


def draw_execution_evidence_cards():
    fig, ax = _fig(12.5, 6.8)
    ax.axis("off")
    ax.text(0.03, 0.92, "智能体执行证据面板", transform=ax.transAxes, fontsize=18, fontweight="bold", color=INK)
    ax.text(0.03, 0.865, "用于答辩展示：把“架构做了什么”转化为可量化的运行证据", transform=ax.transAxes, fontsize=10, color=MUTED)

    cards = [
        ("并行分支数", "3", "Retrieval / Universe / Risk", GREEN),
        ("优化轮次", "2", "Evaluator 控制回流边界", BLUE),
        ("评审轮次", "3", "accept / optimize / stop", ORANGE),
        ("AI调用成功数", "11", "需求、风控、评审、报告", RED),
    ]
    for idx, (title, value, note, color) in enumerate(cards):
        x = 0.04 + idx * 0.24
        patch = FancyBboxPatch(
            (x, 0.54),
            0.2,
            0.22,
            boxstyle="round,pad=0.02,rounding_size=0.018",
            linewidth=1.2,
            edgecolor="#c9d3df",
            facecolor="#ffffff",
            transform=ax.transAxes,
        )
        ax.add_patch(patch)
        ax.text(x + 0.025, 0.695, title, transform=ax.transAxes, fontsize=10, color=MUTED)
        ax.text(x + 0.025, 0.605, value, transform=ax.transAxes, fontsize=28, color=color, fontweight="bold")
        ax.text(x + 0.025, 0.565, note, transform=ax.transAxes, fontsize=8.5, color=MUTED)

    stages = [
        ("需求理解", GREEN),
        ("并行上下文", GREEN),
        ("策略生成", BLUE),
        ("Backtrader回测", BLUE),
        ("评审优化", ORANGE),
        ("报告留档", RED),
    ]
    y = 0.28
    for idx, (label, color) in enumerate(stages):
        x = 0.05 + idx * 0.155
        ax.scatter([x], [y], s=420, color=color, alpha=0.88, transform=ax.transAxes)
        ax.text(x, y - 0.085, label, ha="center", transform=ax.transAxes, fontsize=9.5, color=INK, fontweight="bold")
        if idx < len(stages) - 1:
            ax.plot([x + 0.025, x + 0.13], [y, y], transform=ax.transAxes, color="#8c98a6", linewidth=1.6)

    fig.savefig(OUT / "design_04_execution_evidence_cards.png", bbox_inches="tight")
    plt.close(fig)


def main():
    draw_nav_drawdown()
    draw_metric_summary()
    draw_ablation_template()
    draw_execution_evidence_cards()
    print(OUT)


if __name__ == "__main__":
    main()
