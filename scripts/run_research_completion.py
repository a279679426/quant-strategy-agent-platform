"""Bounded, resumable live-model experiment; never select on evaluation results."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import run_hs300_formal_experiments as core
from app.services.llm import _safe_json_object

ROOT = core.PROJECT_ROOT
OUT = ROOT / "docs" / "strategy-research-experiments"
FOLDS = [
    ("R1", "2024-07-01", "2024-12-31", "2025-01-01", "2025-06-30"),
    ("R2", "2025-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
    ("R3", "2025-07-01", "2025-12-31", "2026-01-01", "2026-06-30"),
]
MODES = ["full", "single", "no_review", "random", "grid", "base"]
LABELS = {"full": "完整协同", "single": "单智能体", "no_review": "去独立评审",
          "random": "随机搜索", "grid": "稀疏网格", "base": "原始模板"}
DATA = None
PROTOCOL = None
TASK_DIR = None
MODE = None


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_protocol(repeats):
    files = [Path(__file__), Path(core.__file__), ROOT / "backend/app/services/backtest.py",
             core.settings.strategy_template_file, core.settings.knowledge_corpus_file]
    for name in ["prices.csv.gz", "benchmark_000300.csv", "membership_snapshots.csv", "manifest.json"]:
        files.append(core.DATASET_DIR / name)
    hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    spec = {"folds": FOLDS, "repeats": repeats, "strategies": core.STRATEGIES,
            "modes": MODES, "max_rounds": 2, "candidates_per_round": 4,
            "candidate_budget": 8, "objective": "return_rate + 5*sharpe_ratio - .5*max_drawdown",
            "parameter_space": core.PARAM_RANGES, "files": hashes,
            "model": core.research_llm.model, "provider": core.MODEL_PROVIDER,
            "temperature": .2, "max_tokens": 8192, "commission": .0003, "slippage": .0005,
            "evaluation": "Fresh cash; historical bars initialize indicators only; next-bar fills.",
            "test_access": "All selections persisted before evaluation phase; test metrics excluded from prompts.",
            "interpretation": "Retrospective temporal evaluation, NOT unseen confirmation: historical windows previously explored.",
            "limits": ["Monthly observed historical membership, not exact daily constituent events.",
                       "Profitability field is earnings-yield proxy, not a true profitability factor.",
                       "Simplified commission/slippage; no full A-share lot, stamp-tax, T+1 or limit model.",
                       "Adjusted-price factor proxies and prior historical exploration limit external validity.",
                       "Model repetitions are not independent market samples.",
                       "Early stopping allowed under same maximum candidate budget; actual work and tokens reported."]}
    return {**spec, "fingerprint": digest(spec)}


def initialize(protocol):
    global DATA, PROTOCOL
    PROTOCOL = protocol
    core.configure_strict_model()
    DATA = core.load_dataset()
    core.run_backtest = cached_backtest
    core.strict_llm_call = live_call


def live_call(stage, prompt, role, max_tokens=3000):
    if MODE == "single":
        role = "你是独立完成所有环节的同一位量化策略研究助手。"
    body = {"model": core.research_llm.model, "temperature": .2, "max_tokens": 8192,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": role + "只输出JSON对象。"},
                         {"role": "user", "content": prompt}]}
    path = TASK_DIR / "calls" / f"{stage}.json"
    request_hash = digest(body)
    if path.exists():
        old = read(path)
        if old["request_hash"] != request_hash:
            raise RuntimeError("Resume request mismatch; refusing to reuse a different prompt")
        return old["parsed"]
    for attempt in range(1, 4):
        started = time.monotonic()
        record = {"stage": stage, "request": body, "request_hash": request_hash,
                  "attempt": attempt, "called_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "protocol": PROTOCOL["fingerprint"], "source": "live_api"}
        terminal = False
        try:
            response = requests.post(
                core.research_llm.base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": "Bearer " + core.research_llm.api_key},
                json=body, timeout=(20, 240))
            record["http_status"] = response.status_code
            terminal = response.status_code in {400, 401, 402, 403, 404}
            response.raise_for_status()
            payload = response.json()
            record["response"] = payload
            choice = payload["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Model output exhausted token budget")
            parsed = _safe_json_object(choice["message"].get("content") or "")
            if not parsed:
                raise ValueError("Model did not return a nonempty JSON object")
            record.update(parsed=parsed, elapsed_seconds=time.monotonic()-started)
            dump(path, record)
            print(f"[model] {TASK_DIR.name} {stage} ok", flush=True)
            return parsed
        except Exception as exc:
            record.update(error_type=type(exc).__name__, elapsed_seconds=time.monotonic()-started)
            dump(path.with_name(f"{path.stem}_failed_{attempt}.json"), record)
            if terminal or attempt == 3:
                raise RuntimeError(f"Model stage {stage} failed: {type(exc).__name__}") from None
            time.sleep(2 ** attempt)


def cached_backtest(dataset, strategy_id, params, start_date, end_date, cost=1.):
    key = digest({"protocol": PROTOCOL["fingerprint"], "strategy": strategy_id,
                  "params": params, "start": start_date, "end": end_date, "cost": cost})
    path = OUT / "backtests" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            result = read(path)
        else:
            started = time.monotonic()
            warmup = pd.Timestamp(start_date) - pd.Timedelta(days=400)
            end = pd.Timestamp(end_date)
            stock = dataset.stock_data.loc[(dataset.stock_data.date >= warmup) & (dataset.stock_data.date <= end)].copy()
            base = dataset.baseline_data.loc[(dataset.baseline_data.date >= warmup) & (dataset.baseline_data.date <= end)].copy()
            base["baseline_nav"] = base.close / float(base.close.iloc[0]) - 1
            metrics, series = core.BacktestEngine(
                stock, base, commission=.0003*cost, slippage=.0005*cost,
                evaluation_start=start_date, trade_start=start_date).run(strategy_id, params)
            result = {"strategy": strategy_id, "params": params, "start": start_date, "end": end_date,
                      "cost_multiplier": cost, "metrics": metrics, "series": series,
                      "seconds": time.monotonic()-started, "protocol": PROTOCOL["fingerprint"]}
            dump(path, result)
    return result["metrics"], result["series"], result["seconds"]


def fit_task(task):
    global TASK_DIR, MODE
    fold, strategy, repeat = task
    fold_id, start, end, _, _ = fold
    core.TRAIN_START, core.TRAIN_END = start, end
    base_params = core.load_defaults()[strategy]
    base_metrics, _, _ = cached_backtest(DATA, strategy, base_params, start, end)
    evidence = core.KnowledgeBase(core.settings.knowledge_corpus_file).search(
        core.STRATEGIES[strategy] + " 参数优化 回撤 稳健性", top_k=5)
    results = []
    for mode in MODES:
        MODE = mode
        task_id = f"{fold_id}_{strategy}_rep{repeat}_{mode}"
        TASK_DIR = OUT / "tasks" / task_id
        done = TASK_DIR / "selection.json"
        if done.exists():
            record = read(done)
            if record["protocol"] != PROTOCOL["fingerprint"]:
                raise RuntimeError("Selection protocol mismatch")
            results.append(record)
            continue
        started = time.monotonic()
        record = {"task_id": task_id, "fold": fold, "strategy": strategy,
                  "repeat": repeat, "mode": mode, "protocol": PROTOCOL["fingerprint"],
                  "base_params": base_params, "base_metrics": base_metrics,
                  "status": "failed", "max_candidates": 8}
        dump(TASK_DIR / "progress.json", {"stage": "fit", "task_id": task_id})
        try:
            if mode in {"full", "single", "no_review"}:
                state = core.run_langgraph_optimization(DATA, strategy, core.STRATEGIES[strategy],
                                                       base_params, base_metrics, evidence, mode=mode)
                record.update(selected_params=state["current_params"], selected_metrics=state["current_metrics"],
                              candidates=[asdict(item) for item in state["all_results"]],
                              optimizer_outputs=state["optimizer_outputs"], reviews=state["review_outputs"],
                              selection_audit=state["selection_audit"],
                              context={key: state[key] for key in ["intent", "retrieval", "risk"]})
            else:
                params = []
                if mode == "random":
                    params = core.random_candidates(strategy, base_params, 8, seed=20260909+repeat)
                if mode == "grid":
                    params = core.grid_candidates(strategy, base_params, 8)
                candidates = core.evaluate_candidates(DATA, strategy, params, mode, 1, start, end)
                base = core.CandidateResult("base", 0, base_params, base_metrics, core.objective_score(base_metrics))
                best = max([base, *candidates], key=lambda c: c.score)
                record.update(selected_params=best.params, selected_metrics=best.train_metrics,
                              candidates=[asdict(item) for item in candidates], optimizer_outputs=[],
                              reviews=[], selection_audit=[])
            record.update(status="selected", elapsed_seconds=time.monotonic()-started)
            dump(done, record)
        except Exception as exc:
            record.update(error_type=type(exc).__name__, error=str(exc), elapsed_seconds=time.monotonic()-started)
            dump(TASK_DIR / "failure.json", record)
        results.append(record)
        print(f"[fit] {task_id} {record['status']}", flush=True)
        dump(TASK_DIR / "progress.json", {"stage": record["status"], "task_id": task_id})
    return results


def evaluate_task(record):
    if record["status"] != "selected":
        return record
    folder = OUT / "tasks" / record["task_id"]
    path = folder / "evaluation.json"
    if path.exists():
        return read(path)
    start, end = record["fold"][3:5]
    try:
        metrics, series, elapsed = cached_backtest(DATA, record["strategy"], record["selected_params"], start, end)
        base, _, _ = cached_backtest(DATA, record["strategy"], record["base_params"], start, end)
        record.update(test_metrics=metrics, base_test_metrics=base, test_series=series,
                      test_seconds=elapsed, status="completed")
        if record["mode"] in {"base", "full"}:
            stress, _, _ = cached_backtest(DATA, record["strategy"], record["selected_params"], start, end, cost=1.5)
            record["cost_stress_metrics"] = stress
        dump(path, record)
    except Exception as exc:
        record.update(status="evaluation_failed", error_type=type(exc).__name__, error=str(exc))
        dump(folder / "evaluation_failure.json", record)
    return record


def summarize(records):
    rows = []
    for record in records:
        folder = OUT / "tasks" / record["task_id"]
        calls = [read(p) for p in (folder / "calls").glob("*.json")]
        row = {k: record[k] for k in ["task_id", "strategy", "repeat", "mode", "status"]}
        row.update(fold=record["fold"][0], actual_api_attempts=len(calls),
                   successful_calls=sum("parsed" in c for c in calls),
                   token_usage=sum((c.get("response", {}).get("usage") or {}).get("total_tokens", 0) for c in calls),
                   usage_missing=sum("response" in c and not c["response"].get("usage") for c in calls),
                   fit_seconds=record.get("elapsed_seconds", 0), candidates=len(record.get("candidates", [])),
                   accepted_changes=sum(a["applied"] for a in record.get("selection_audit", [])))
        raw = [p for out in record.get("optimizer_outputs", []) for p in out.get("candidates", [])]
        row["raw_candidates"] = len(raw)
        row["schema_valid_candidates"] = sum(isinstance(p, dict) and bool(p) and
            all(k in core.PARAM_RANGES[record["strategy"]] and v in core.PARAM_RANGES[record["strategy"]][k]
                for k, v in p.items()) for p in raw)
        if record["status"] == "completed":
            metrics = record["test_metrics"]
            row.update({f"test_{k}": v for k, v in metrics.items()})
            row["return_change_pp"] = metrics["return_rate"]-record["base_test_metrics"]["return_rate"]
            row["drawdown_change_pp"] = metrics["max_drawdown"]-record["base_test_metrics"]["max_drawdown"]
            row["objective_change"] = core.objective_score(metrics)-core.objective_score(record["base_test_metrics"])
            if "cost_stress_metrics" in record:
                row["stress_return"] = record["cost_stress_metrics"]["return_rate"]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "task_results.csv", index=False, encoding="utf-8-sig")
    stats = []
    for mode, group in frame.groupby("mode", sort=False):
        valid = group[group.status == "completed"]
        item = {"method": mode, "completed": len(valid), "scheduled": len(group),
                "api_attempts": int(group.actual_api_attempts.sum()), "tokens": int(group.token_usage.sum())}
        if not valid.empty:
            item.update(mean_return_change_pp=float(valid.return_change_pp.mean()),
                        mean_drawdown_change_pp=float(valid.drawdown_change_pp.mean()),
                        improved_tasks=int((valid.return_change_pp > 0).sum()),
                        profitable_tasks=int((valid.test_return_rate > 0).sum()),
                        beat_index_tasks=int((valid.test_excess_return_rate > 0).sum()))
        stats.append(item)
    dump(OUT / "summary.json", {"protocol": PROTOCOL["fingerprint"], "methods": stats,
                               "complete": all(r["status"] == "completed" for r in records)})
    lines = ["# 策略研究实验报告", "", "## 实验范围",
             "检验智能体协同与独立评审的作用，以及参数调整相对原始模板的实际效果。",
             "3类策略、3个时间窗，各模型方案重复运行；模型重复不视为独立市场样本。",
             "所有方案选择先于本轮评估执行。历史区间此前已被探索，因此属于回溯性时间外评估，不能宣称全新盲测。",
             "", "## 完成情况与结果", "",
             "| 方案 | 完成/计划 | 收益改善任务 | 平均收益变化(百分点) | 平均回撤变化(百分点) | 真实接口尝试 | token |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for item in stats:
        lines.append(f"| {LABELS[item['method']]} | {item['completed']}/{item['scheduled']} | "
                     f"{item.get('improved_tasks', 0)} | {item.get('mean_return_change_pp', float('nan')):.2f} | "
                     f"{item.get('mean_drawdown_change_pp', float('nan')):.2f} | {item['api_attempts']} | {item['tokens']} |")
    lines += ["", "回撤变化为负表示风险下降；收益变化为正表示优于同区间原始模板。不能将样本内筛选改善当作样本外改善。",
              "", "## 与旧实验不同的处理",
              "首日收益纳入日收益和回撤；初始资金纳入峰值；拒绝非正净资产；避免重复退出订单。",
              "证券排序不再依赖未来数据长度。每个评估窗从现金开始，预热行情只初始化指标。",
              "真实评审的接受或拒绝影响最终参数；不再绕过评审自动取全部候选中的最大值。",
              "旧回测缓存不参与新指标计算；全部请求、响应、用量、候选和选择过程分别留档。",
              "", "## 解释边界",
              "任务完成率仅衡量已安排研究任务的端到端完成情况，不等于覆盖所有金融业务的自动化率。",
              "原始候选合法性与归一化后的可执行性分别统计，避免掩盖模型无效输出。",
              "单智能体与完整协同使用相同模型、检索原文、参数空间和预算上限，但角色组织及上下文调用方式不同，实际调用成本另行统计。",
              "稀疏网格仅为固定8组覆盖搜索，不称为全局搜索极限。移除评审后使用确定性目标选择，明确不是大模型评审。",
              "当前没有注入故障对照，不能由正常任务完成率推出故障恢复能力；没有人工计时对照，不能推出节省多少人工时间。",
              "使用估值、盈利收益率和规模代理的组合，不将其称为严格复现Fama-French三因子模型。",
              "当前撮合采用简化费率与滑点，并非完整A股实盘约束，结果仅用于统一研究条件下比较。",
              "任何失败任务保留分母和原因；不会自动补成规则实验或删除负收益。"]
    (OUT / "实验结果报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if "return_change_pp" in frame:
        make_figures(frame)


def make_figures(frame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/System/Library/Fonts/PingFang.ttc")
    valid = frame[(frame.status == "completed") & (frame["mode"].isin(["full", "single", "no_review", "random", "grid"]))]
    if valid.empty:
        return
    colors = ["#007F80", "#4575A2", "#D99835", "#919BA4", "#B55A58"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for ax, metric, title in zip(axes, ["return_change_pp", "drawdown_change_pp"],
                                 ["相对原始模板的收益变化", "相对原始模板的回撤变化"]):
        for index, mode in enumerate(["full", "single", "no_review", "random", "grid"]):
            # Average model repeats within a strategy/window before drawing the nine market-task points.
            cells = valid[valid["mode"] == mode].groupby(["fold", "strategy"])[metric].mean()
            ax.scatter(index + np.linspace(-.13, .13, len(cells)), cells, color=colors[index], alpha=.75, s=30)
            if len(cells):
                ax.plot([index-.22, index+.22], [cells.mean()]*2, color=colors[index], linewidth=3)
        ax.axhline(0, color="#394650", linewidth=.8)
        ax.set_xticks(range(5), [LABELS[m] for m in ["full", "single", "no_review", "random", "grid"]], fontproperties=font)
        ax.set_title(title, fontproperties=font, fontsize=14)
        ax.set_ylabel("百分点", fontproperties=font)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    fig.savefig(OUT / "收益与回撤对照.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    core.configure_strict_model()
    protocol = build_protocol(args.repeats)
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists() and read(OUT / "protocol.json")["fingerprint"] != protocol["fingerprint"]:
        raise RuntimeError("Protocol/code/data changed. Archive old outputs before a different run.")
    dump(OUT / "protocol.json", protocol)
    initialize(protocol)
    global TASK_DIR, MODE
    TASK_DIR, MODE = OUT / "preflight", "preflight"
    live_call("connection", '只返回JSON：{"ok":true}', "检查模型接口连接。")
    if args.preflight:
        print(json.dumps({"preflight": "passed", "model": core.research_llm.model,
                          "rows": len(DATA.stock_data), "protocol": protocol["fingerprint"]}), flush=True)
        return
    tasks = [(fold, strategy, repeat) for fold in FOLDS for strategy in core.STRATEGIES
             for repeat in range(1, args.repeats+1)]
    records = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                               initargs=(protocol,)) as pool:
        futures = {pool.submit(fit_task, task): task for task in tasks}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            records.extend(future.result())
            dump(OUT / "progress.json", {"stage": "fit", "completed": index, "total": len(tasks),
                                         "selected": sum(r["status"] == "selected" for r in records)})
        dump(OUT / "frozen_selections.json", records)
        evaluations = [pool.submit(evaluate_task, record) for record in records]
        final = []
        for index, future in enumerate(concurrent.futures.as_completed(evaluations), 1):
            final.append(future.result())
            dump(OUT / "progress.json", {"stage": "evaluation", "completed": index, "total": len(evaluations)})
    summarize(final)
    failures = sum(r["status"] != "completed" for r in final)
    dump(OUT / "progress.json", {"stage": "completed" if not failures else "completed_with_failures",
                                 "completed": len(final)-failures, "total": len(final), "failures": failures})
    print(json.dumps(read(OUT / "summary.json"), ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
