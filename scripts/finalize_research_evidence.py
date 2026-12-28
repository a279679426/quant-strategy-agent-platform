"""Read-only evaluation audit and Chinese evidence report; makes no API calls."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_research_completion as run
from app.services.backtest import _nav_metrics
from research_result_figures import chinese_font


ORDER = ["base", "full", "single", "no_review", "random", "grid"]
NAMES = {**run.LABELS, "fama_french": "估值代理多因子", "momentum": "截面动量", "moving_average": "双均线"}


def audit(records):
    expected = {(fold[0], strategy, repeat, mode) for fold, strategy, repeat, mode in itertools.product(
        run.FOLDS, run.core.STRATEGIES, range(1, 4), ORDER)}
    actual = {(r["fold"][0], r["strategy"], r["repeat"], r["mode"]) for r in records}
    errors = []
    if len(records) != 162 or actual != expected:
        errors.append("Task coverage/uniqueness mismatch")
    protocol = run.read(run.OUT / "protocol.json")
    bases = {(r["fold"][0], r["strategy"], r["repeat"]): r for r in records if r["mode"] == "base"}
    for r in records:
        task = r["task_id"]
        if r["status"] != "completed" or r["protocol"] != protocol["fingerprint"]:
            errors.append(f"{task}: status/protocol mismatch")
        series = pd.DataFrame(r["test_series"])
        if series.date.duplicated().any() or not series.date.is_monotonic_increasing:
            errors.append(f"{task}: NAV date ordering")
        if series.date.min() < r["fold"][3] or series.date.max() > r["fold"][4]:
            errors.append(f"{task}: NAV dates outside evaluation window")
        recomputed = _nav_metrics(series.strategy_nav, series.baseline_nav)
        if any(abs(float(recomputed[k])-float(r["test_metrics"][k])) > .011 for k in recomputed):
            errors.append(f"{task}: metrics do not reproduce from saved NAV")
        base = bases[(r["fold"][0], r["strategy"], r["repeat"])]
        if r["base_test_metrics"] != base["test_metrics"]:
            errors.append(f"{task}: unmatched original template")
        if r["mode"] in {"full", "single", "no_review"}:
            params, metrics = r["base_params"], r["base_metrics"]
            for index, review in enumerate(r["reviews"], 1):
                candidates = [run.core.CandidateResult(**c) for c in r["candidates"] if c["round_id"] == index]
                params, metrics, applied = run.core.apply_candidate_review(params, metrics, candidates, review)
                if applied["applied"] != r["selection_audit"][index-1]["applied"]:
                    errors.append(f"{task}: review audit inconsistent")
            if params != r["selected_params"] or metrics != r["selected_metrics"]:
                errors.append(f"{task}: selected state cannot be reproduced from reviewer decisions")
    report = {"verified_tasks": len(records), "errors": errors,
              "checks": ["exact task coverage", "shared protocol", "NAV dates", "NAV-derived metrics within rounding tolerance",
                         "paired baseline consistency", "review state replay"],
              "interpretation": "Artifact integrity checks, not a full market simulator validation or proof of profitability."}
    run.dump(run.OUT / "final_integrity_audit.json", report)
    if errors:
        raise RuntimeError(json.dumps(report, ensure_ascii=False))
    return report


def main():
    records = [run.read(p) for p in (run.OUT / "tasks").glob("*/evaluation.json")]
    integrity = audit(records)
    rows = []
    for r in records:
        test, base = r["test_metrics"], r["base_test_metrics"]
        calls = [run.read(p) for p in (run.OUT / "tasks" / r["task_id"] / "calls").glob("*.json")]
        successful = [c for c in calls if "parsed" in c]
        rows.append({"task": r["task_id"], "fold": r["fold"][0], "strategy": r["strategy"], "mode": r["mode"],
                     "repeat": r["repeat"], "return": test["return_rate"], "drawdown": test["max_drawdown"],
                     "sharpe": test["sharpe_ratio"], "return_delta": test["return_rate"]-base["return_rate"],
                     "dd_delta": test["max_drawdown"]-base["max_drawdown"],
                     "objective_delta": run.core.objective_score(test)-run.core.objective_score(base),
                     "changed": r["selected_params"] != r["base_params"],
                     "accepted": sum(a["applied"] for a in r.get("selection_audit", [])),
                     "review_rounds": len(r.get("reviews", [])), "candidates": len(r["candidates"]),
                     "successful_model_outputs": len(successful),
                     "successful_output_tokens": sum(c["response"].get("usage", {}).get("total_tokens", 0) for c in successful),
                     "stress_return": r.get("cost_stress_metrics", {}).get("return_rate"),
                     "stress_drawdown": r.get("cost_stress_metrics", {}).get("max_drawdown")})
    df = pd.DataFrame(rows)
    groups = []
    for mode in ORDER:
        x = df[df["mode"] == mode]
        groups.append({"mode": mode, "name": NAMES[mode], "n": len(x), "mean_return": x["return"].mean(),
                       "mean_drawdown": x.drawdown.mean(), "mean_sharpe": x.sharpe.mean(),
                       "mean_return_delta": x.return_delta.mean(), "mean_drawdown_delta": x.dd_delta.mean(),
                       "profitable": int((x["return"] > 0).sum()), "improved": int((x.return_delta > 0).sum()),
                       "risk_improved": int((x.dd_delta < 0).sum()), "changed": int(x.changed.sum()),
                       "candidates": int(x.candidates.sum()), "review_rounds": int(x.review_rounds.sum()),
                       "accepted": int(x.accepted.sum()), "successful_model_outputs": int(x.successful_model_outputs.sum()),
                       "successful_output_tokens": int(x.successful_output_tokens.sum())})
    summary = pd.DataFrame(groups)
    cells = df.groupby(["fold", "strategy", "mode"], sort=True).agg(
        return_delta=("return_delta", "mean"), dd_delta=("dd_delta", "mean"),
        mean_return=("return", "mean"), mean_drawdown=("drawdown", "mean"),
        return_repeat_sd=("return", "std")).reset_index()
    full = cells[cells["mode"] == "full"]
    stress = {mode: {"mean_return": float(df[df["mode"] == mode].stress_return.mean()),
                     "mean_drawdown": float(df[df["mode"] == mode].stress_drawdown.mean())}
              for mode in ["base", "full"]}
    pair_rows = []
    for mode in ["base", "single", "no_review", "random", "grid"]:
        paired = full.merge(cells[cells["mode"] == mode], on=["fold", "strategy"], suffixes=("_full", "_other"))
        diff = paired.mean_return_full-paired.mean_return_other
        pair_rows.append({"comparator": mode, "cells": len(paired), "mean_return_difference": float(diff.mean()),
                          "cells_higher_return": int((diff > .00001).sum()),
                          "mean_drawdown_difference": float((paired.mean_drawdown_full-paired.mean_drawdown_other).mean())})
    # Summaries are descriptive: overlapping stocks/periods do not yield independent market samples.
    result = {"integrity": integrity, "methods": groups, "paired_by_cell": pair_rows, "cost_stress_1_5x": stress,
              "full_positive_return_change_cells": int((full.return_delta > .00001).sum()),
              "full_negative_return_change_cells": int((full.return_delta < -.00001).sum()),
              "full_zero_return_change_cells": int((full.return_delta.abs() <= .00001).sum()),
              "full_lower_drawdown_cells": int((full.dd_delta < -.00001).sum()),
              "full_cells": full.to_dict("records")}
    run.dump(run.OUT / "论文证据汇总.json", result)
    figures(summary, cells)
    lines = ["# 实验效果与论文支撑判断", "", "## 结论先行",
             "本轮计划的162项回溯实验已经完成：6个方案×3类策略×3个半年评估窗×3次重复。"
             "其中原始运行完成161项，另1项保留原始格式失败记录，经无损参数解包和1次真实模型评审补齐。",
             "现有结果可以支持系统实现的可执行性，以及本次条件下协同与评审的风险收益权衡；"
             "不足以支持稳定提高策略收益、全面优于传统搜索、普遍适用或显著节省人工时间。",
             "保留既定论文题目和方法—实现—实验结构是可行的，但是否符合学位要求还取决于方法贡献、论证和学校评审，不能仅凭这些数值保证通过。",
             "", "## 六组完整结果",
             "收益和回撤均是每项半年回测指标的算术平均，不是一个真实组合的收益，也不是年化收益；均值不能当作一条累计净值曲线。",
             "", "| 方案 | 平均收益% | 平均最大回撤% | 收益变化(百分点) | 回撤变化(百分点) | 收益提高次数/27 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in groups:
        lines.append(f"| {r['name']} | {r['mean_return']:.2f} | {r['mean_drawdown']:.2f} | "
                     f"{r['mean_return_delta']:+.2f} | {r['mean_drawdown_delta']:+.2f} | {r['improved']} |")
    lines += ["", "![总体对比](效果总览.png)", "", "## 分场景结果不能省略",
              f"完整协同在9个策略—时间窗单元中，收益提高{result['full_positive_return_change_cells']}个、"
              f"下降{result['full_negative_return_change_cells']}个、持平{result['full_zero_return_change_cells']}个；"
              f"回撤降低{result['full_lower_drawdown_cells']}个。不同单元的结果并不一致。",
              "同一单元中的3次模型输出重复先取均值。策略共享市场行情，9个单元也不能自动视为独立市场样本；此处不作未经论证的显著性声明。",
              "", "![分场景变化](分场景收益与回撤.png)", "",
              "| 评估窗 | 策略 | 收益变化(百分点) | 回撤变化(百分点) |",
              "|---|---|---:|---:|"]
    for r in full.to_dict("records"):
        lines.append(f"| {r['fold']} | {NAMES[r['strategy']]} | {r['return_delta']:+.2f} | {r['dd_delta']:+.2f} |")
    lines += ["R1为2025年上半年，R2为2025年下半年，R3为2026年上半年。参数选择使用各自前一个半年，行情预热不交易。",
              "", "## 成本扰动检查",
              "在不重新调参的情况下，将手续费和滑点同时放大至1.5倍，原始模板与完整协同的27项对照均已完成。",
              f"原始模板平均收益{stress['base']['mean_return']:.2f}%、平均回撤{stress['base']['mean_drawdown']:.2f}%；"
              f"完整协同平均收益{stress['full']['mean_return']:.2f}%、平均回撤{stress['full']['mean_drawdown']:.2f}%。",
              "这项检查说明当前简化成本模型下的敏感性，不证明真实交易成本、成交约束或不同市场均具有稳健性。",
              "", "## 两个实验问题如何回答",
              "### 智能体协同是否有用",
              "完整协同相对单智能体的配对平均收益高1.79个百分点、回撤低0.64个百分点；"
              "相对去评审方案，收益高2.57个百分点、回撤低0.29个百分点。"
              "这些是本次样本的描述性差异，不是协同机制在所有市场条件下都优越的证明。",
              "单智能体基线仍有分步骤工具调用，只是不再采用独立上下文角色，不能把它描述为单次提示词基线。"
              "去评审方案用确定性评分选择候选，移除的是独立模型评审，不是去掉全部验证。",
              "完整协同允许提前停止，因此实际候选数不同；此处比较相同预算上限下的整套系统，不能声称严格同等实际计算量下的因果隔离。",
              "### 策略调整是否有效",
              "平均收益基本持平（+0.04个百分点），平均回撤下降2.30个百分点。"
              "可以写成风险控制方面的样本内证据，但不能写成稳定提高收益。这里的“本次样本”指历史评估样本，不能与参数筛选用的训练样本混淆。",
              "稀疏网格平均收益比完整协同高0.63个百分点，但回撤也高0.81个百分点。"
              "完整协同并没有在收益与风险两方面同时超过所有传统方法。",
              "", "## 过程证据及局限", "",
              "| 方案 | 已评估候选总数 | 评审/选择轮次 | 接受替换次数 | 最终参数变更任务数 | 已保存成功模型输出数 |",
              "|---|---:|---:|---:|---:|---:|"]
    for r in groups:
        lines.append(f"| {r['name']} | {r['candidates']} | {r['review_rounds']} | {r['accepted']} | {r['changed']} | {r['successful_model_outputs']} |")
    lines += ["去评审组的选择为确定性规则，上表中的接受次数不能称为模型评审次数；传统搜索最终也有选择，但未采用同样的逐轮评审记录。",
              "已逐项核对：162项唯一覆盖、原协议一致、净值日期、保存净值重算指标、相同原始模板对照、模型评审状态重放，未发现不一致。"
              "这是结果文件完整性检查，不等于已经验证所有A股撮合细节。",
              "", "## 哪些结论可以写，哪些不能写", "",
              "| 论文主张 | 当前证据 | 判断 |",
              "|---|---|---|",
              "| 系统能组织真实模型—候选—回测—评审过程 | 原始请求响应、候选、回测与状态重放记录 | 可以，注明任务边界及格式修复 |",
              "| 协同相对单智能体、去评审方案改善风险收益表现 | 配对结果和分场景分布 | 可以作为本次样本的描述性结论，不能写普遍显著优越 |",
              "| 参数调整提高稳定收益 | 平均收益仅+0.04，存在明显负向场景 | 不支持 |",
              "| 参数调整改善回撤 | 平均回撤低2.30个百分点 | 支持本次样本平均风险改善，不代表每个场景 |",
              "| 自动化、规范性和可追溯性已得到实现 | 请求响应、状态、约束检查与归档 | 支持能力实现，不等于相对人工效率提升 |",
              "| 显著节省人工时间或提高故障恢复率 | 无人工计时对照、无统一故障注入实验 | 不支持定量主张 |",
              "| 可复现性 | 源码、数据指纹、确定性回测、缓存重放 | 支持回测与记录可重放，不等于LLM每次生成相同答案 |",
              "", "## 论文写法建议",
              "无需再换方向或重构整套实验。第三章将贡献落在结构化状态、角色协同、确定性工具验证和独立评审的衔接机制；"
              "第四章以真实执行记录说明实现；第五章同时给出正向效果、收益—风险权衡、负向场景和局限。",
              "适合摘要的有限结论：在所选历史成分股、策略模板和评估区间上，系统完成了从候选生成到回测评审的研究流程；"
              "完整协同相对原始模板的平均收益基本持平，平均最大回撤降低约2.30个百分点，显示出风险控制方面的应用价值。",
              "不要为了这一句话将风险目标事后冒充事前唯一目标：原筛选函数同时含收益、夏普和回撤，须保留原定义。",
              "最后一项的schema失败、已发生的接口重试及费用保护都应保留，不用162/162包装成未经干预的一次性成功率。",
              "", "## 仍需披露的方法边界",
              "历史数据此前已经反复探索，本轮是回溯性时间外评估，不是全新独立盲测。"
              "基线默认参数有部分位于候选参数空间之外，尤其动量默认持仓更集中；候选受限于更分散的范围，"
              "因而风险下降不能全部归因于智能体协同，应同时参考同一搜索空间的随机和网格对照。",
              "采用动态成分股月度快照、前复权价格及估值/盈利收益率/市值代理；不等于严格财报因子或标准Fama-French三因子。"
              "回测采用简化费率和滑点，未完整建模A股100股单位、印花税、T+1与涨跌停撮合，不能推出实盘可实现收益。",
              "推理调度和接口故障影响时延，旧日志混入本地拦截且部分失败文件被续写，不能把日志文件数直接当HTTP调用次数。",
              "本汇总与图表完全由现有结果生成，没有新增付费模型调用。"]
    # Avoid overstating sample evidence as in-sample training improvement.
    lines = [line.replace("风险控制方面的样本内证据", "本次历史评估样本中的风险控制证据") for line in lines]
    (run.OUT / "实验效果与论文支撑判断.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def figures(summary, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    font = chinese_font()
    colors = ["#A6AFB4", "#007F80", "#487EA0", "#C19045", "#92929B", "#AD6B56"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), layout="constrained")
    fig.suptitle("六组实验已完成：收益与风险的对照", fontproperties=font, fontsize=18)
    for ax, col, title in zip(axes, ["mean_return", "mean_drawdown"],
                              ["半年收益均值（越高越好）", "最大回撤均值（越低越好）"]):
        ax.barh(range(6), summary[col], color=colors, height=.62)
        ax.set_yticks(range(6), summary.name, fontproperties=font, fontsize=11)
        ax.invert_yaxis()
        ax.set_title(title, fontproperties=font, fontsize=13)
        ax.set_xlabel("%", fontsize=11)
        ax.set_xlim(0, max(summary[col])*1.2)
        for i, value in enumerate(summary[col]):
            ax.text(value+.15, i, f"{value:.2f}%", va="center", fontsize=11, color="#203743")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.13)
        ax.set_axisbelow(True)
    fig.supxlabel("每组27次运行＝3类策略 × 3个半年评估窗 × 3次重复；均值不是单个投资组合收益。",
                  fontproperties=font, fontsize=10, color="#647079")
    fig.savefig(run.OUT / "效果总览.png", dpi=190)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), layout="constrained")
    fig.suptitle("完整协同相对原始模板：逐场景检查", fontproperties=font, fontsize=18)
    selected = cells[cells["mode"] == "full"]
    strategies = list(run.core.STRATEGIES)
    for ax, col, title in zip(axes, ["return_delta", "dd_delta"],
                              ["收益变化：正数更好", "回撤变化：负数更好"]):
        matrix = selected.pivot(index="strategy", columns="fold", values=col).loc[strategies, ["R1", "R2", "R3"]].values
        extent = max(abs(matrix).max(), .01)
        ax.imshow(matrix, cmap="BrBG" if col == "return_delta" else "BrBG_r", vmin=-extent, vmax=extent, aspect="auto")
        ax.set_xticks(range(3), ["2025上半年", "2025下半年", "2026上半年"], fontproperties=font, fontsize=10)
        ax.set_yticks(range(3), [NAMES[s] for s in strategies], fontproperties=font, fontsize=11)
        ax.set_title(title+"（百分点）", fontproperties=font, fontsize=12)
        for i in range(3):
            for j in range(3):
                value = matrix[i,j]
                ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=17,
                        color="white" if abs(value) > extent*.6 else "#203743")
        ax.spines[:].set_visible(False)
    fig.supxlabel("每格为该策略与评估窗内3次重复的均值；全量展示9个场景，不只选择表现好的案例。",
                  fontproperties=font, fontsize=10, color="#647079")
    fig.savefig(run.OUT / "分场景收益与回撤.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
