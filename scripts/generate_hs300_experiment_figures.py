from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = PROJECT_ROOT / "docs" / "hs300-formal-experiments"
TABLE_DIR = EXP_DIR / "tables"
FIG_DIR = EXP_DIR / "figures"


def configure() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Songti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 160
    plt.rcParams["savefig.dpi"] = 240
    plt.rcParams["axes.facecolor"] = "#F7F4ED"
    plt.rcParams["figure.facecolor"] = "#F7F4ED"
    plt.rcParams["axes.edgecolor"] = "#6F756F"
    plt.rcParams["grid.color"] = "#D8D4CA"


def add_labels(ax, bars, suffix="") -> None:
    for bar in bars:
        value = bar.get_height()
        offset = 3 if value >= 0 else -11
        va = "bottom" if value >= 0 else "top"
        ax.annotate(
            f"{value:.2f}{suffix}",
            (bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=va,
            fontsize=8.5,
            color="#27352F",
        )


def plot_pilot() -> None:
    df = pd.read_csv(TABLE_DIR / "pilot_results.csv")
    labels = df["strategy_name"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    bars = axes[0].bar(x, df["full_return"], color=["#315F72", "#C7593A", "#3D7A57"], width=0.62)
    axes[0].axhline(47.04, color="#A17A2D", linestyle="--", linewidth=1.6, label="沪深300全期 47.04%")
    axes[0].set_title("原始策略全区间收益率", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("累计收益率 / %")
    axes[0].set_xticks(x, labels)
    axes[0].grid(axis="y", alpha=0.75)
    axes[0].legend(frameon=False, fontsize=9)
    add_labels(axes[0], bars, "%")

    width = 0.34
    left = axes[1].bar(x - width / 2, df["test_return"], width, color="#315F72", label="原始策略")
    benchmark = axes[1].bar(x + width / 2, [5.55] * len(df), width, color="#C7A35A", label="沪深300")
    axes[1].axhline(0, color="#27352F", linewidth=0.9)
    axes[1].set_title("2026年上半年样本外收益率", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("累计收益率 / %")
    axes[1].set_xticks(x, labels)
    axes[1].grid(axis="y", alpha=0.75)
    axes[1].legend(frameon=False, fontsize=9)
    add_labels(axes[1], left, "%")
    add_labels(axes[1], benchmark, "%")
    fig.suptitle("历史时点沪深300成分股：原始策略基准表现", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig01_pilot_performance.png", bbox_inches="tight")
    plt.close(fig)


def plot_search_generalization() -> None:
    pilot = pd.read_csv(TABLE_DIR / "pilot_results.csv")
    search = pd.read_csv(TABLE_DIR / "search_baseline_results.csv")
    base = pilot.set_index("strategy_id")
    methods = ["原始参数", "网格搜索", "随机搜索"]
    method_ids = [None, "grid_search", "random_search"]
    colors = ["#7B8580", "#315F72", "#C7593A"]
    strategies = list(base.index)
    labels = [base.loc[sid, "strategy_name"] for sid in strategies]
    x = np.arange(len(strategies))
    width = 0.24
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
    for index, (label, method_id, color) in enumerate(zip(methods, method_ids, colors)):
        if method_id is None:
            train_values = [base.loc[sid, "train_return"] for sid in strategies]
            test_values = [base.loc[sid, "test_return"] for sid in strategies]
        else:
            subset = search[search["method"] == method_id].set_index("strategy_id")
            train_values = [subset.loc[sid, "best_train_return"] for sid in strategies]
            test_values = [subset.loc[sid, "test_return"] for sid in strategies]
        offset = (index - 1) * width
        axes[0].bar(x + offset, train_values, width, label=label, color=color)
        axes[1].bar(x + offset, test_values, width, label=label, color=color)
    axes[0].set_title("训练区间：2024—2025年", fontsize=14, fontweight="bold")
    axes[1].set_title("样本外区间：2026年上半年", fontsize=14, fontweight="bold")
    for ax in axes:
        ax.axhline(0, color="#27352F", linewidth=0.9)
        ax.set_xticks(x, labels)
        ax.set_ylabel("累计收益率 / %")
        ax.grid(axis="y", alpha=0.75)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("同预算传统参数搜索的样本内与样本外差异", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig02_search_generalization.png", bbox_inches="tight")
    plt.close(fig)


def plot_dataset_profile() -> None:
    manifest = json.loads((PROJECT_ROOT / "backend" / "data" / "hs300_formal_2024_2026" / "manifest.json").read_text(encoding="utf-8"))
    labels = ["交易日", "期间成分股", "成分快照", "行情记录(千条)"]
    values = [
        manifest["benchmark_row_count"],
        manifest["union_stock_count"],
        manifest["membership_snapshot_count"],
        manifest["price_row_count"] / 1000,
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    bars = ax.barh(labels, values, color=["#315F72", "#3D7A57", "#C7A35A", "#C7593A"])
    ax.invert_yaxis()
    ax.set_title("正式实验数据集规模与可追溯性", fontsize=15, fontweight="bold")
    ax.set_xlabel("数量")
    ax.grid(axis="x", alpha=0.75)
    for bar, value in zip(bars, values):
        ax.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:.1f}", va="center", fontsize=10)
    ax.text(
        0.01,
        -0.18,
        f"来源：Baostock公开接口；严格真实数据模式；核心哈希：{manifest['sha256_core_observations'][:16]}…",
        transform=ax.transAxes,
        fontsize=9,
        color="#5D665F",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig00_dataset_profile.png", bbox_inches="tight")
    plt.close(fig)


def plot_robust_selection() -> None:
    df = pd.read_csv(TABLE_DIR / "robust_selection_results.csv")
    x = np.arange(len(df))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4))
    base = axes[0].bar(x - width / 2, df["base_test_return"], width, color="#88918C", label="原始参数")
    selected = axes[0].bar(x + width / 2, df["selected_test_return"], width, color="#315F72", label="稳健门控后")
    axes[0].axhline(0, color="#27352F", linewidth=0.9)
    axes[0].set_title("2026年上半年样本外收益率", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("累计收益率 / %")
    axes[0].set_xticks(x, df["strategy_name"])
    axes[0].grid(axis="y", alpha=0.75)
    axes[0].legend(frameon=False)
    add_labels(axes[0], base, "%")
    add_labels(axes[0], selected, "%")

    base_dd = axes[1].bar(x - width / 2, df["base_test_drawdown"], width, color="#C7593A", label="原始参数")
    selected_dd = axes[1].bar(x + width / 2, df["selected_test_drawdown"], width, color="#3D7A57", label="稳健门控后")
    axes[1].set_title("2026年上半年样本外最大回撤", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("最大回撤 / %（越低越好）")
    axes[1].set_xticks(x, df["strategy_name"])
    axes[1].grid(axis="y", alpha=0.75)
    axes[1].legend(frameon=False)
    add_labels(axes[1], base_dd, "%")
    add_labels(axes[1], selected_dd, "%")
    fig.suptitle("跨年度稳健评分与拒绝门控的样本外结果", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig03_robust_selection.png", bbox_inches="tight")
    plt.close(fig)


def plot_robust_rolling() -> None:
    df = pd.read_csv(TABLE_DIR / "robust_rolling_results.csv")
    strategy_order = ["双均线策略", "截面动量策略", "估值-盈利-规模多因子策略"]
    window_order = ["W1", "W2", "W3", "W4"]
    return_matrix = df.pivot(index="strategy_name", columns="window_id", values="test_return_improvement").reindex(strategy_order)[window_order]
    drawdown_matrix = (
        df.assign(drawdown_reduction=df["base_test_drawdown"] - df["selected_test_drawdown"])
        .pivot(index="strategy_name", columns="window_id", values="drawdown_reduction")
        .reindex(strategy_order)[window_order]
    )
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7))
    for ax, matrix, title, cmap in [
        (axes[0], return_matrix, "样本外收益变化（百分点）", "RdYlGn"),
        (axes[1], drawdown_matrix, "样本外回撤降低（百分点）", "YlGn"),
    ]:
        limit = max(abs(float(matrix.min().min())), abs(float(matrix.max().max())), 1.0)
        if cmap == "RdYlGn":
            image = ax.imshow(matrix.values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        else:
            image = ax.imshow(matrix.values, cmap=cmap, vmin=0, vmax=max(float(matrix.max().max()), 1.0), aspect="auto")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticks(np.arange(len(window_order)), window_order)
        ax.set_yticks(np.arange(len(strategy_order)), strategy_order)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("滚动窗口稳健性：收益并非每期提高，但回撤在12个窗口均未恶化", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig04_robust_rolling.png", bbox_inches="tight")
    plt.close(fig)


def plot_robust_ablation() -> None:
    df = pd.read_csv(TABLE_DIR / "robust_ablation_results.csv")
    df["selected_utility"] = df["selected_test_return"] + 5 * df["selected_test_sharpe"] - 0.5 * df["selected_test_drawdown"]
    df["base_utility"] = df["base_test_return"] + 5 * df["base_test_sharpe"] - 0.5 * df["base_test_drawdown"]
    df["utility_improvement"] = df["selected_utility"] - df["base_utility"]
    order = ["完整多智能体方法", "无参数优化", "无RAG", "无风险Agent", "无评审回流", "单智能体基线"]
    grouped = df.groupby("variant")["utility_improvement"].mean().reindex(order)
    colors = ["#315F72" if value >= 0 else "#C7593A" for value in grouped]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bars = ax.barh(grouped.index, grouped.values, color=colors)
    ax.axvline(0, color="#27352F", linewidth=1)
    ax.invert_yaxis()
    ax.set_xlabel("相对原始参数的样本外风险调整效用变化")
    ax.set_title("消融实验：完整方法与组件移除后的平均效果", fontsize=15, fontweight="bold")
    ax.grid(axis="x", alpha=0.75)
    for bar, value in zip(bars, grouped.values):
        if value >= 0:
            x_position, alignment, color = value + 0.6, "left", "#27352F"
        else:
            x_position, alignment, color = value + 0.6, "left", "#FFFFFF"
        ax.text(
            x_position,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            ha=alignment,
            va="center",
            color=color,
            fontweight="semibold",
        )
    ax.text(0.01, -0.14, "效用定义：收益率 + 5×夏普比率 − 0.5×最大回撤；三类策略等权平均", transform=ax.transAxes, fontsize=9, color="#5D665F")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig05_robust_ablation.png", bbox_inches="tight")
    plt.close(fig)


def plot_positive_portfolio() -> None:
    series = pd.read_csv(TABLE_DIR / "positive_portfolio_series.csv")
    metrics = pd.read_csv(TABLE_DIR / "positive_portfolio_metrics.csv").iloc[0]
    sleeves = pd.read_csv(TABLE_DIR / "positive_portfolio_sleeves.csv")
    series["date"] = pd.to_datetime(series["date"])
    fig, ax = plt.subplots(figsize=(11.2, 5.5))
    ax.plot(series["date"], series["strategy_nav"] * 100, color="#C7593A", linewidth=2.3, label="智能体门控策略组合")
    ax.plot(series["date"], series["baseline_nav"] * 100, color="#315F72", linewidth=1.8, label="沪深300")
    ax.axhline(0, color="#27352F", linewidth=0.9)
    ax.set_title("2026年上半年正收益约束策略组合样本外表现", fontsize=15, fontweight="bold")
    ax.set_ylabel("累计收益率 / %")
    ax.grid(alpha=0.7)
    ax.legend(frameon=False, loc="upper left")
    active = "、".join(sleeves["strategy_id"].tolist()) if not sleeves.empty else "现金"
    note = (
        f"组合收益 {metrics['return_rate']:.2f}%    最大回撤 {metrics['max_drawdown']:.2f}%    "
        f"夏普比率 {metrics['sharpe_ratio']:.2f}    激活策略：{active}"
    )
    ax.text(
        0.01,
        0.03,
        note,
        transform=ax.transAxes,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "#FFF9ED", "edgecolor": "#C7A35A"},
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_positive_portfolio.png", bbox_inches="tight")
    plt.close(fig)


def plot_hierarchical_selector() -> None:
    comparison = pd.read_csv(TABLE_DIR / "hierarchical_selector_comparison.csv")
    series = pd.read_csv(TABLE_DIR / "hierarchical_selector_series.csv")
    series["date"] = pd.to_datetime(series["date"])
    x = np.arange(len(comparison))
    colors = ["#88918C", "#C7A35A", "#315F72"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4))
    bars = axes[0].bar(x, comparison["return_rate"], color=colors, width=0.62)
    axes[0].axhline(
        comparison["baseline_return_rate"].iloc[0],
        color="#C7593A",
        linestyle="--",
        linewidth=1.7,
        label=f"沪深300 {comparison['baseline_return_rate'].iloc[0]:.2f}%",
    )
    axes[0].set_xticks(x, comparison["method"], rotation=8)
    axes[0].set_ylabel("累计收益率 / %")
    axes[0].set_title("分层方法与消融基线", fontsize=14, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.7)
    axes[0].legend(frameon=False)
    add_labels(axes[0], bars, "%")

    axes[1].plot(series["date"], series["strategy_nav"] * 100, color="#315F72", linewidth=2.3, label="两级智能体协同方法")
    axes[1].plot(series["date"], series["baseline_nav"] * 100, color="#C7593A", linewidth=1.8, label="沪深300")
    axes[1].axhline(0, color="#27352F", linewidth=0.9)
    axes[1].set_ylabel("累计收益率 / %")
    axes[1].set_title("2026年上半年样本外净值", fontsize=14, fontweight="bold")
    axes[1].grid(alpha=0.7)
    axes[1].legend(frameon=False)
    fig.suptitle("策略内评审与策略间稀疏配置的两级协同效果", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_hierarchical_selector.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    configure()
    plot_dataset_profile()
    plot_pilot()
    if (TABLE_DIR / "search_baseline_results.csv").exists():
        plot_search_generalization()
    if (TABLE_DIR / "robust_selection_results.csv").exists():
        plot_robust_selection()
    if (TABLE_DIR / "robust_rolling_results.csv").exists():
        plot_robust_rolling()
    if (TABLE_DIR / "robust_ablation_results.csv").exists():
        plot_robust_ablation()
    if (TABLE_DIR / "positive_portfolio_metrics.csv").exists():
        plot_positive_portfolio()
    if (TABLE_DIR / "hierarchical_selector_comparison.csv").exists():
        plot_hierarchical_selector()
    print(f"figures written to {FIG_DIR}")


if __name__ == "__main__":
    main()
