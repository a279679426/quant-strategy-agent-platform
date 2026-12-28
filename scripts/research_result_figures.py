"""Presentation-only rendering, separate from the frozen experimental protocol."""
from pathlib import Path

import numpy as np


def chinese_font():
    from matplotlib.font_manager import FontProperties
    candidates = ["/System/Library/Fonts/PingFang.ttc",
                  "/System/Library/Fonts/Hiragino Sans GB.ttc",
                  "/System/Library/Fonts/STHeiti Medium.ttc"]
    for value in candidates:
        if Path(value).is_file():
            return FontProperties(fname=value)
    raise RuntimeError("No verified Chinese font is installed; numerical results remain available")


def make_figures(frame, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font = chinese_font()
    methods = ["full", "single", "no_review", "random", "grid"]
    labels = ["完整协同", "单智能体", "去独立评审", "随机搜索", "稀疏网格"]
    valid = frame[(frame.status == "completed") & frame["mode"].isin(methods)]
    if valid.empty:
        return
    colors = ["#007F80", "#4575A2", "#D99835", "#919BA4", "#B55A58"]
    partial = (frame.status != "completed").any()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout="constrained")
    title = "部分结果：各方案尚未全部完成，不作最终优劣比较" if partial else "不同研究方法的收益与风险变化"
    fig.suptitle(title, fontproperties=font, fontsize=15)
    for ax, metric, subtitle in zip(axes, ["return_change_pp", "drawdown_change_pp"],
                                     ["收益变化（正值表示改善）", "回撤变化（负值表示改善）"]):
        for index, mode in enumerate(methods):
            cells = valid[valid["mode"] == mode].groupby(["fold", "strategy"])[metric].mean()
            ax.scatter(index + np.linspace(-.13, .13, len(cells)), cells, color=colors[index], alpha=.8, s=35)
            if len(cells):
                ax.plot([index-.22, index+.22], [cells.mean()]*2, color=colors[index], linewidth=3)
        ax.axhline(0, color="#394650", linewidth=.8)
        ax.set_xticks(range(5), labels, fontproperties=font)
        ax.set_title(subtitle, fontproperties=font, fontsize=13)
        ax.set_ylabel("相对原始模板的变化（百分点）", fontproperties=font)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
        ax.text(.01, -.12, "圆点：策略与时间窗内的重复均值；横线：各点均值。", transform=ax.transAxes,
                fontproperties=font, fontsize=9, color="#59636B")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "收益与回撤对照.png", dpi=180)
    plt.close(fig)
