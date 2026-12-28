"""Offline process-evidence audit. No application imports, API calls or backtests."""
import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/strategy-research-experiments"
OUTPUT = SOURCE / "过程证据整理"
MODES = ("full", "single", "no_review")
NAMES = {"full": "完整协同", "single": "单智能体", "no_review": "无模型评审"}
FIELDS = {
    "intent": ("research_objective", "subtasks", "constraints", "evaluation_focus", "query_rewrite"),
    "rag": ("evidence_ids", "evidence_summary", "parameter_implications", "uncertainties"),
    "risk": ("risk_flags", "hard_constraints", "optimization_priorities", "rejection_rules"),
    "optimizer": ("objective", "rationale", "candidates"),
    "review": ("decision", "accepted_rank", "summary", "strengths", "weaknesses", "next_round_focus"),
    "context": ("intent", "retrieval", "risk"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stage_kind(stage):
    if "optimizer" in stage:
        return "optimizer"
    if "review" in stage:
        return "review"
    return stage.split("_")[-1]


def prompt_value(call, key):
    for message in call.get("request", {}).get("messages", []):
        for line in message.get("content", "").splitlines():
            if line.startswith(key + "="):
                return json.loads(line[len(key) + 1:])
    return None


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def required_fields(parsed, kind):
    missing = [key for key in FIELDS[kind] if not isinstance(parsed, dict) or key not in parsed]
    # The joint-context prompt requires three objects, not each specialist's internal schema.
    if kind == "context" and not missing:
        missing += [section + ":not_object" for section in FIELDS[kind] if not isinstance(parsed[section], dict)]
    return missing


def objective(metrics):
    return round(float(metrics["return_rate"]) + 5 * float(metrics["sharpe_ratio"])
                 - .5 * float(metrics["max_drawdown"]), 6)


def candidate_issues(candidate, allowed, strategy):
    """Check the raw object, before envelope fixes, rounding, defaults or normalization."""
    if not isinstance(candidate, dict):
        return ["not_object"]
    issues = []
    if set(candidate) - set(allowed):
        issues.append("extra_keys")
    if set(allowed) - set(candidate):
        issues.append("missing_keys")
    if any(not numeric(v) or not any(abs(v - x) < 1e-9 for x in allowed[k])
           for k, v in candidate.items() if k in allowed):
        issues.append("not_allowed_numeric_value")
    if strategy == "moving_average" and all(numeric(candidate.get(k)) for k in ("short_window", "long_window")):
        if candidate["short_window"] >= candidate["long_window"]:
            issues.append("invalid_window_order")
    weights = ("quality_weight", "value_weight", "size_weight")
    if strategy == "fama_french" and all(numeric(candidate.get(k)) for k in weights):
        if abs(sum(candidate[k] for k in weights) - 1) > 1e-6:
            issues.append("weights_not_sum_one")
    return issues


def replay(record):
    """Independently replay saved rank decisions using saved objective scores only."""
    params = record["base_params"]
    metrics = record["base_metrics"]
    errors, accepted = [], 0
    for idx, review in enumerate(record["reviews"], 1):
        audits = record["selection_audit"]
        if len(audits) < idx:
            errors.append(f"round{idx}:missing_audit")
            continue
        audit = audits[idx - 1]
        candidates = sorted((c for c in record["candidates"] if c["round_id"] == idx),
                            key=lambda c: c["score"], reverse=True)
        decision, rank = review.get("decision"), review.get("accepted_rank")
        if abs(audit["previous_score"] - objective(metrics)) > 1e-6:
            errors.append(f"round{idx}:previous_objective_mismatch")
        if any(abs(c["score"] - objective(c["train_metrics"])) > 1e-6 for c in candidates):
            errors.append(f"round{idx}:candidate_objective_mismatch")
        if decision not in {"accept", "optimize", "stop"} or (decision == "accept" and rank is None) or (decision == "stop" and rank is not None):
            errors.append(f"round{idx}:decision_contract")
        applied = False
        if rank is not None:
            if type(rank) is not int or not 1 <= rank <= len(candidates):
                errors.append(f"round{idx}:rank_out_of_range")
            else:
                candidate = candidates[rank - 1]
                applied = objective(candidate["train_metrics"]) > objective(metrics)
                if applied:
                    accepted += 1
                    params, metrics = candidate["params"], candidate["train_metrics"]
                if audit.get("candidate_params") != candidate["params"]:
                    errors.append(f"round{idx}:rank_parameter_mapping")
        if applied != audit.get("applied") or decision != audit.get("decision") or rank != audit.get("accepted_rank"):
            errors.append(f"round{idx}:audit_mismatch")
        if idx < len(record["reviews"]) and decision != "optimize":
            errors.append(f"round{idx}:continued_after_terminal_decision")
    if len(record["reviews"]) != len(record["selection_audit"]):
        errors.append("review_audit_length")
    if params != record["selected_params"] or metrics != record["selected_metrics"]:
        errors.append("final_selection_mismatch")
    return errors, accepted


def legacy_findings():
    path = ROOT / "scripts/run_thesis_experiments.py"
    findings = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if re.search(r'"(?:task_completion_rate|structured_field_completeness|tool_success_rate)":\s*\d', line):
            findings.append({"source": str(path.relative_to(ROOT)), "line": number, "code": line.strip(),
                             "decision": "预设数值；不得作为历史实测完成率或对照成绩复用"})
    return findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = read(OUTPUT / "原始文件指纹.json")
        changed = [row["path"] for row in manifest if digest(ROOT / row["path"]) != row["sha256"]]
        print(json.dumps({"checked": len(manifest), "changed": changed}, ensure_ascii=False))
        if changed:
            raise SystemExit(1)
        return
    inputs = sorted(SOURCE.glob("tasks/*/evaluation.json")) + sorted(SOURCE.glob("tasks/*/calls/*.json"))
    inputs += [SOURCE / n for n in ("protocol.json", "format_compatibility_amendment.json", "final_integrity_audit.json")]
    inputs += [ROOT / "scripts/run_thesis_experiments.py", ROOT / "scripts/run_hs300_formal_experiments.py"]
    manifest = [{"path": str(p.relative_to(ROOT)), "sha256": digest(p)} for p in inputs]
    records = [(p, read(p)) for p in sorted(SOURCE.glob("tasks/*/evaluation.json"))]
    evaluations = {r["task_id"]: r for _, r in records}
    calls, failures, raw_candidates, reference_checks = [], [], [], []
    for path in sorted(SOURCE.glob("tasks/*/calls/*.json")):
        call = read(path)
        task = path.parent.parent.name
        mode = evaluations[task]["mode"]
        if "parsed" not in call:
            failures.append({"task": task, "mode": mode, "path": str(path.relative_to(ROOT)),
                             "error_type": call.get("error_type", "unknown"), "http_status": call.get("http_status")})
            continue
        kind = stage_kind(call["stage"])
        parsed = call["parsed"]
        usage = call.get("response", {}).get("usage", {})
        missing = required_fields(parsed, kind)
        row = {"task": task, "mode": mode, "stage": call["stage"], "kind": kind,
               "path": str(path.relative_to(ROOT)), "model": call.get("response", {}).get("model"),
               "source": call.get("source"), "response_id": call.get("response", {}).get("id"),
               "request_hash": call.get("request_hash"), "called_at": call.get("called_at"),
               "elapsed_seconds": call.get("elapsed_seconds"),
               "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
               "total_tokens": usage.get("total_tokens"), "missing_fields": missing,
               "metadata_complete": all(k in call for k in ("request", "response", "request_hash", "called_at", "elapsed_seconds", "protocol"))}
        calls.append(row)
        if kind == "optimizer":
            allowed = prompt_value(call, "allowed_ranges")
            if not isinstance(allowed, dict):
                raise ValueError(f"Missing allowed ranges: {path}")
            for index, candidate in enumerate(parsed.get("candidates", []), 1):
                raw_candidates.append({"task": task, "mode": mode, "stage": call["stage"], "index": index,
                                       "path": row["path"], "issues": candidate_issues(candidate, allowed, evaluations[task]["strategy"])})
        if kind in {"rag", "context"}:
            evidence = prompt_value(call, "retrieved_evidence")
            retrieval = parsed if kind == "rag" else parsed.get("retrieval", {})
            ids = retrieval.get("evidence_ids", [])
            available = {e.get("id") for e in evidence or []}
            reference_checks.append({"task": task, "mode": mode, "path": row["path"],
                                     "checkable": isinstance(evidence, list) and isinstance(ids, list),
                                     "cited_count": len(ids) if isinstance(ids, list) else None,
                                     "unknown_ids": [i for i in ids if i not in available] if isinstance(ids, list) else None})
    tasks = []
    for path, record in records:
        if record["mode"] not in MODES:
            continue
        task_calls = [c for c in calls if c["task"] == record["task_id"]]
        errors, accepted = replay(record)
        optimizer_calls = [c for c in task_calls if c["kind"] == "optimizer"]
        review_calls = [c for c in task_calls if c["kind"] == "review"]
        reviewed_rounds = len(record["reviews"])
        alignment = []
        if record["mode"] == "single":
            contexts = [c for c in task_calls if c["kind"] == "context"]
            if len(contexts) != 1 or read(ROOT / contexts[0]["path"])["parsed"] != record["context"]:
                alignment.append("joint_context_not_linked")
        else:
            for field, kind in (("intent", "intent"), ("retrieval", "rag"), ("risk", "risk")):
                contexts = [c for c in task_calls if c["kind"] == kind]
                if len(contexts) != 1 or read(ROOT / contexts[0]["path"])["parsed"] != record["context"][field]:
                    alignment.append(field + "_context_not_linked")
        for idx, output in enumerate(record["optimizer_outputs"], 1):
            normalized = output.get("normalized_candidates", [])
            executed = [c["params"] for c in record["candidates"] if c["round_id"] == idx]
            if normalized != executed:
                alignment.append(f"round{idx}:normalized_candidates_not_equal_evaluated_candidates")
        if len(optimizer_calls) != len(record["optimizer_outputs"]):
            alignment.append("optimizer_call_round_count_mismatch")
        for idx, output in enumerate(record["optimizer_outputs"], 1):
            matching = [c for c in optimizer_calls if c["stage"].endswith(f"_r{idx}")]
            if len(matching) != 1:
                alignment.append(f"round{idx}:raw_optimizer_call_missing_or_ambiguous")
            else:
                raw_call = read(ROOT / matching[0]["path"])
                original = raw_call["parsed"]
                if original.get("candidates") != output.get("candidates"):
                    alignment.append(f"round{idx}:raw_candidates_changed_in_evaluation")
                if prompt_value(raw_call, "context") != record["context"]:
                    alignment.append(f"round{idx}:optimizer_context_not_linked")
                if prompt_value(raw_call, "previous_review") != (record["reviews"][idx - 2] if idx > 1 else {}):
                    alignment.append(f"round{idx}:previous_review_feedback_not_linked")
        if record["mode"] != "no_review":
            for idx, review in enumerate(record["reviews"], 1):
                matching = [c for c in review_calls if c["stage"].endswith(f"_r{idx}")]
                if len(matching) != 1 or read(ROOT / matching[0]["path"])["parsed"] != review:
                    alignment.append(f"round{idx}:model_review_not_linked")
                elif len(matching) == 1:
                    payload = prompt_value(read(ROOT / matching[0]["path"]), "candidate_results")
                    ranked = sorted((c for c in record["candidates"] if c["round_id"] == idx), key=lambda c: c["score"], reverse=True)
                    expected = [{"rank": rank, "params": c["params"], "metrics": c["train_metrics"], "score": c["score"]}
                                for rank, c in enumerate(ranked, 1)]
                    if payload != expected:
                        alignment.append(f"round{idx}:review_input_not_linked_to_backtest_results")
        tasks.append({"task": record["task_id"], "mode": record["mode"], "fold": record["fold"][0],
                      "strategy": record["strategy"], "repeat": record["repeat"], "path": str(path.relative_to(ROOT)),
                      "completed_artifact": record["status"] == "completed", "successful_outputs": len(task_calls),
                      "candidate_count": len(record["candidates"]), "rounds": reviewed_rounds,
                      "accepted_changes": accepted, "unchanged_decisions": reviewed_rounds - accepted,
                      "final_params_changed": record["selected_params"] != record["base_params"],
                      "decisions": dict(Counter(r["decision"] for r in record["reviews"])),
                      "replay_errors": errors, "link_errors": alignment,
                      "logged_selection_seconds": record.get("elapsed_seconds"),
                      "logged_evaluation_seconds": record.get("test_seconds"),
                      "timing_use": "仅供记录核查；断点续跑及缓存影响，不作为端到端效率对照"})
    groups = []
    for mode in MODES:
        tc = [c for c in calls if c["mode"] == mode]
        tr = [t for t in tasks if t["mode"] == mode]
        candidates = [c for c in raw_candidates if c["mode"] == mode]
        refs = [r for r in reference_checks if r["mode"] == mode]
        tokens_complete = all(numeric(c["total_tokens"]) for c in tc)
        groups.append({"mode": mode, "name": NAMES[mode], "tasks": len(tr), "successful_outputs": len(tc),
                       "prompt_tokens": sum(c["prompt_tokens"] for c in tc),
                       "completion_tokens": sum(c["completion_tokens"] for c in tc),
                       "total_tokens": sum(c["total_tokens"] for c in tc) if tokens_complete else None,
                       "call_seconds_sum": sum(c["elapsed_seconds"] for c in tc),
                       "call_seconds_median": statistics.median(c["elapsed_seconds"] for c in tc),
                       "field_complete_outputs": sum(not c["missing_fields"] for c in tc),
                       "raw_candidate_count": len(candidates), "raw_valid_candidates": sum(not c["issues"] for c in candidates),
                       "raw_candidate_issue_types": dict(Counter(i for c in candidates for i in c["issues"])),
                       "evaluated_candidates": sum(t["candidate_count"] for t in tr),
                       "rounds": sum(t["rounds"] for t in tr),
                       "accepted_changes": sum(t["accepted_changes"] for t in tr),
                       "unchanged_decisions": sum(t["unchanged_decisions"] for t in tr),
                       "changed_tasks": sum(t["final_params_changed"] for t in tr),
                       "replay_pass_tasks": sum(not t["replay_errors"] for t in tr),
                       "link_pass_tasks": sum(not t["link_errors"] for t in tr),
                       "reference_checkable": sum(r["checkable"] for r in refs),
                       "reference_valid": sum(r["checkable"] and not r["unknown_ids"] for r in refs),
                       "decisions": dict(sum((Counter(t["decisions"]) for t in tr), Counter()))})
    inventory = []
    for name in ("thesis-experiments", "hs300-formal-experiments", "strategy-research-experiments"):
        directory = ROOT / "docs" / name
        paths = list(directory.rglob("*.json")) if directory.exists() else []
        paths = [p for p in paths if OUTPUT not in p.parents]
        inventory.append({"directory": str(directory.relative_to(ROOT)), "json_files": len(paths),
                          "use": "本次主统计来源" if name == "strategy-research-experiments" else "历史补充材料；协议及口径不同，未混入本次组间统计"})
    excluded = legacy_findings()
    result = {"scope": "历史输出的事后离线过程审计；不是新实验或预注册的确认性检验", "new_model_calls": 0,
              "new_backtests": 0, "evaluations": len(records), "audited_agent_tasks": len(tasks),
              "successful_model_outputs": len(calls), "models": dict(Counter(c["model"] for c in calls)),
              "sources": dict(Counter(c["source"] for c in calls)),
              "unique_response_ids": len({c["response_id"] for c in calls if c["response_id"]}),
              "metadata_complete": sum(c["metadata_complete"] for c in calls),
              "groups": groups, "failure_artifact_counts_not_http_attempts": dict(Counter(f["error_type"] for f in failures)),
              "reference_checks": reference_checks, "historical_inventory": inventory,
              "excluded_legacy_metrics": excluded, "format_amendment": read(SOURCE / "format_compatibility_amendment.json")}
    changed = [r["path"] for r in manifest if digest(ROOT / r["path"]) != r["sha256"]]
    if changed:
        raise RuntimeError(f"Inputs changed during audit: {changed}")
    OUTPUT.mkdir(exist_ok=True)
    dump(OUTPUT / "原始文件指纹.json", manifest)
    dump(OUTPUT / "过程指标汇总.json", result)
    dump(OUTPUT / "任务过程明细.json", tasks)
    dump(OUTPUT / "模型调用明细.json", calls)
    dump(OUTPUT / "候选格式检查明细.json", raw_candidates)
    dump(OUTPUT / "失败记录与旧指标排除清单.json", {"failure_artifacts": failures, "legacy_exclusions": excluded})
    write_report(result, tasks)
    print(json.dumps({"output": str(OUTPUT), "groups": groups, "inputs_unchanged": len(manifest),
                      "link_exceptions": [t["task"] for t in tasks if t["link_errors"]]}, ensure_ascii=False, indent=2))


def write_report(result, tasks):
    groups = result["groups"]
    total = sum(g["total_tokens"] for g in groups)
    lines = ["# 历史实验过程证据整理", "", "## 一、结论与范围",
             "本次仅离线读取已有JSON、请求响应及实验脚本，没有调用模型，没有重新回测，没有修改原始实验、论文或既有结果。",
             f"核对{result['evaluations']}份评估结果；过程分析聚焦完整协同、单智能体、无模型评审三组共81项任务。"
             f"找到{result['successful_model_outputs']}条成功模型输出，响应记录的模型均为deepseek-v4-pro，source均为live_api。",
             "每组27项任务由3种策略×3个评估窗×3次重复组成；不是27个独立市场样本，也不是多样化用户需求测试集。"
             "三组仍运行于程序编排的多步骤流程：单智能体组将需求、知识、风险合并生成；无模型评审组以确定性评分代替模型评审。",
             "已有数据可以证明候选生成—规范化—回测—评审/选择—留存过程实际发生，并量化其调用成本与记录一致性。"
             "目前不能直接推出相对人工节省多少时间、理解准确率提高多少、协同全面优于单智能体。",
             "这次新增的是历史日志的事后分析，不应描述成实验前已确定的全部评价指标。", "", "## 二、实际过程与资源开销", "",
             "| 方案 | 任务数 | 成功模型输出 | Token合计 | 已评估候选 | 评审/选择轮次 | 接受替换次数 | 保留当前方案次数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['name']} | {g['tasks']} | {g['successful_outputs']} | {g['total_tokens']:,} | {g['evaluated_candidates']} | {g['rounds']} | {g['accepted_changes']} | {g['unchanged_decisions']} |")
    lines += ["", f"成功输出usage共记录{total:,} Token；它不是全部历史账单，未纳入无法完整重建的失败收费、其他批次或缓存价格差异。不能据此直接换算人民币总支出。",
              "完整协同和单智能体的轮次含真实模型评审；无模型评审组的轮次和接受动作来自确定性选择，不应冠以模型评审。"
              "候选数是已保存的参数评估记录数量，缓存命中可能复用结果，不等于新启动Backtrader的次数。",
              "三组预算上限一致，但允许提前停止，实际模型调用和候选数量并不相同。候选少不能单独证明效率更高，也可能意味着搜索不足。", "",
              "| 方案 | 优化/接受/停止决策数 | 最终改变参数任务数 | 成功调用耗时中位数(秒) | 成功调用耗时总和(秒) |",
              "|---|---|---:|---:|---:|"]
    for g in groups:
        decisions = "/".join(str(g["decisions"].get(k, 0)) for k in ("optimize", "accept", "stop"))
        lines.append(f"| {g['name']} | {decisions} | {g['changed_tasks']}/27 | {g['call_seconds_median']:.2f} | {g['call_seconds_sum']:.2f} |")
    lines += ["", "调用耗时是日志中的单次请求耗时。并行请求时间相加不等于任务墙钟耗时；历史断点续跑、接口拥堵、并发限制变化也使任务耗时不可直接作为受控对照。这里只报告资源观察值，不计算时间节省比例。",
              "", "## 三、格式与可追溯性检查", "",
              "| 方案 | 输出必需字段齐全 | 原始候选严格合规 | 证据ID可在输入中找到 | 评审选择状态可重放 | 调用到结果的关联一致 |",
              "|---|---:|---:|---:|---:|---:|"]
    for g in groups:
        lines.append(f"| {g['name']} | {g['field_complete_outputs']}/{g['successful_outputs']} | {g['raw_valid_candidates']}/{g['raw_candidate_count']} | {g['reference_valid']}/{g['reference_checkable']} | {g['replay_pass_tasks']}/27 | {g['link_pass_tasks']}/27 |")
    lines += ["", "分子和分母仅来自已保存成功输出，不是所有最初尝试的成功率。字段齐全不等于答案正确；证据ID有效不等于检索相关、论述真实或引用充分。",
              "字段检查依据各自提示词约定：单智能体的合并上下文只要求intent、retrieval、risk三个对象，不额外套用完整协同三个角色的内部字段。不同节点字段数不同，因此不将该指标用于宣称语义质量优越。",
              "原始候选严格合规：所有允许字段齐全、无额外键、参数为有限数值且属于提示词给出的离散取值、均线顺序正确、多因子权重和为1。该检查发生在补默认值、就近取值、权重归一化和params解包之前。",
              "各组具体通过数见上表，问题类型见下表。数量较少且候选嵌套在任务内，只作描述，不据此宣称显著优势。",
              "原运行代码会补全缺失参数、将数值映射到邻近允许值并归一化因子权重。因此，后续候选可执行不能反推模型原始候选完全合规。严格格式标准由本次离线审计明确定义，不能事后冒称原实验预设通过标准。",
              "状态重放只使用保存的候选分数、rank和选择日志重建最终参数，并核查终止决策后未继续下一轮；没有重新推理或重新回测。此前全162项净值重算审计另见上级目录final_integrity_audit.json，两者共同支持记录复核，不等于完整独立环境复现。", "",
              "关联检查覆盖上下文角色输出到优化输入、上一轮评审到下一轮优化输入、规范化候选到评估结果、评估结果到评审输入、评审输出到选择记录；不验证自然语言评审意见的语义正确性。",
              "### 原始候选问题类型（同一候选可以有多个问题）"]
    for g in groups:
        lines.append(f"- {g['name']}：`{json.dumps(g['raw_candidate_issue_types'], ensure_ascii=False)}`。")
    exceptions = [t for t in tasks if t["link_errors"] or t["replay_errors"]]
    lines += ["", "### 需披露的修复与关联差异"]
    for task in exceptions:
        lines.append(f"- `{task['task']}`：`{json.dumps(task['link_errors'] + task['replay_errors'], ensure_ascii=False)}`。")
    if not exceptions:
        lines.append("本次未发现关联差异。")
    lines += ["最后一项R3_momentum_rep3_single曾因嵌套params格式失败，经已有参数无损解包和一次真实模型评审补齐，相关amendment记录已保留。"
              "原始候选对象与规范化候选分别保留，解包修复不计作原始平面结构通过。"
              "162份完成文件是最终结果覆盖，不是零干预、一次性162/162成功。", "", "## 四、旧指标与失败日志的处理",
              "旧脚本run_thesis_experiments.py存在直接赋值的70%、80%、100%任务完成率，以及部分预设字段完整度和工具成功率。"
              "本次没有引用这些分数；它们不属于实测对照结果，不得用于论证协同提高完成率。详细文件、行号见失败记录与旧指标排除清单.json。",
              f"现存失败文件分类：`{json.dumps(result['failure_artifact_counts_not_http_attempts'], ensure_ascii=False)}`。",
              "BudgetBlocked是本地额度拦截，不等于发出HTTP请求；部分失败日志可能被续写覆盖。不能以成功文件/(成功+失败文件)计算API成功率、任务成功率或恢复率。",
              "人工排障、充值、恢复运行与格式修复发生过，但未统一记录人工操作次数和耗时，不能写零人工介入。", "", "## 五、还缺什么，以及是否需要重跑", "",
              "| 目标 | 现有证据可以做到 | 尚缺什么 | 最小处理 |",
              "|---|---|---|---|",
              "| 自动执行能力 | 证明给定策略任务的候选—回测—选择链条实际执行 | 相对人工的操作/时间对照；多样化需求集 | 不重跑收益实验；如必须声称省时，仅补小规模同任务人工对照 |",
              "| 输出规范性 | 字段、参数边界、格式错误可以从现有输出检查 | 需求理解与参数建议是否正确的标注 | 对现有输入输出做盲法或独立人工标注，无需重新调用模型 |",
              "| 可评审性 | 评审指令、实际替换、停止及状态记录可对应 | 判断是否合理、是否遗漏风险的独立验收 | 抽查现有评审与输入回测结果，不以模型自评代替正确性 |",
              "| 可追溯/可复现性 | 原请求响应、候选、结果及状态可重放 | 完整独立环境重执行证据 | 先保留指纹与操作说明；必要时只做冻结参数的离线回放 |",
              "| 协同增益 | 有完整、单智能体、无评审三组同任务记录与成本 | 可比的语义质量标注；受控端到端计时 | 先标注现有输出做质量—成本对照，再决定有无必要补计时 |",
              "| 策略调整效果 | 已有原始/调整后及传统搜索对照 | 无需为本次过程审计再增加行情 | 直接复用既有结果，不继续为追收益扩大实验 |",
              "", "现有样本输入为固定策略、股票范围与时间窗等实验设定，不能仅因输出有query_rewrite字段就声称覆盖了真实用户多轮需求理解。"
              "本批也不是对前端、权限、MCP、向量检索、多轮对话等全部系统能力的端到端测试。应将方法实验覆盖范围与系统功能测试范围分开。",
              "", "## 六、可供论文采用的有限表述",
              "在固定策略模板与历史评估窗口构成的任务集上，系统保存了真实模型调用、候选参数及回测结果，能够将评审决策对应到实际参数选择，支持研究过程复核。"
              "不同协同配置的模型调用数、Token开销与搜索轮次存在差异；原始候选仍存在格式或取值不符合要求的情况，需要确定性规范化与校验。"
              "该结果反映流程执行与治理机制的可观察性，不直接证明相对人工的时间节省或所有任务上的质量提升。",
              "", "## 七、复核方式",
              "本目录提供逐任务、逐调用、逐候选明细及原始文件SHA-256，所有异常可定位到原始文件，未复制API密钥或完整请求正文。",
              "运行`/Users/root1/miniconda3/envs/quant-strategy-agent/bin/python scripts/organize_process_evidence.py --verify-only`可检查原始证据是否改变。",
              "运行不带参数的同一脚本可离线重新生成本目录。脚本只使用Python标准库，不导入项目模型客户端或回测引擎。"]
    (OUTPUT / "历史实验过程证据整理.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
