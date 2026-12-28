"""Offline result audit and training-only recovery of a malformed envelope."""
import argparse
import collections
import hashlib
import json
import statistics

import run_research_completion as run
from strategy_candidate_adapter import unwrap_candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-training", action="store_true")
    args = parser.parse_args()
    records = [run.read(p) for p in (run.OUT / "tasks").glob("*/evaluation.json")]
    def key(record):
        return record["fold"][0], record["strategy"], record["repeat"]
    groups = {mode: {key(r): r for r in records if r["mode"] == mode} for mode in run.MODES}
    comparisons = []
    for mode in ["base", "single", "no_review", "random", "grid"]:
        keys = groups["full"].keys() & groups[mode].keys()
        comparisons.append({"comparator": mode, "matched_tasks": len(keys),
                            "full_minus_comparator_return_pp": statistics.mean(
                                groups["full"][k]["test_metrics"]["return_rate"] - groups[mode][k]["test_metrics"]["return_rate"] for k in keys),
                            "full_minus_comparator_drawdown_pp": statistics.mean(
                                groups["full"][k]["test_metrics"]["max_drawdown"] - groups[mode][k]["test_metrics"]["max_drawdown"] for k in keys)})
    call_records = [(p, run.read(p)) for p in (run.OUT / "tasks").glob("*/calls/*.json")]
    failures = collections.Counter(d.get("error_type") for _, d in call_records if "parsed" not in d)
    nested = []
    empty_or_unknown = []
    for path, record in call_records:
        if "optimizer" not in path.name or "parsed" not in record:
            continue
        for index, candidate in enumerate(record["parsed"].get("candidates", [])):
            if isinstance(candidate, dict) and "params" in candidate:
                nested.append({"task": path.parents[1].name, "source": str(path), "index": index})
            elif not isinstance(candidate, dict) or not candidate:
                empty_or_unknown.append({"source": str(path), "index": index})
    differences = []
    for record in records:
        if record["mode"] != "full":
            continue
        original = groups["base"][key(record)]["test_metrics"]
        if record["base_test_metrics"] != original:
            differences.append(record["task_id"])
    report = {"evaluations": len(records), "planned": 162, "paired_comparisons": comparisons,
              "nested_candidates": nested, "empty_candidates": empty_or_unknown,
              "base_metric_mismatches": differences, "log_entries": len(call_records),
              "successful_model_outputs": sum("parsed" in d for _, d in call_records),
              "failure_log_types": dict(failures), "not_sent_budget_blocks": failures.get("BudgetBlocked", 0),
              "billing_note": "Log entries are not HTTP attempts. Some historical failure filenames were reused; "
                              "a complete historical HTTP-attempt total cannot be reconstructed from those files alone. "
                              "Use provider usage and the append-only budget ledger for the guarded period.",
              "independence_note": "Model repeats share market periods and are not independent financial samples."}
    amended = (run.OUT / "format_compatibility_amendment.json").exists() and run.read(
        run.OUT / "format_compatibility_amendment.json").get("status") == "completed"
    run.dump(run.OUT / "result_audit.json", report)
    lines = ["# 实验复查与统计勘误", "", "## 当前完成情况",
             f"已保存{len(records)}/162项完整结果。最后一项原始执行因候选JSON封装不符合预期而失败；不能抹去该失败。",
             "", "## 相同任务配对比较", "",
             "正的收益差表示完整协同更高；负的回撤差表示完整协同回撤更小。以下不是显著性检验结果。",
             "", "| 对照方案 | 配对任务数 | 收益差（百分点） | 回撤差（百分点） |",
             "|---|---:|---:|---:|"]
    for item in comparisons:
        lines.append(f"| {run.LABELS[item['comparator']]} | {item['matched_tasks']} | "
                     f"{item['full_minus_comparator_return_pp']:.2f} | {item['full_minus_comparator_drawdown_pp']:.2f} |")
    lines += ["", "## 调用计数勘误",
              f"原汇总按日志文件数累计接口尝试次数，混入了{failures.get('BudgetBlocked', 0)}次本地预算拦截。这些拦截未发送HTTP请求，不能算作真实调用或模型失败。",
              "旧的actual_api_attempts列及其报告汇总不能直接用于论文。部分失败日志在续跑时沿用同名文件，因此无法据此完整还原历史HTTP尝试总数。",
              "预算保护启用后的请求应以SQLite台账和budget_http中的唯一调用记录为准；账内未知计费结果的保守预留不能称为实际消费。",
              "", "## 结果解释",
              "完整协同相对原始模板的平均收益基本持平，回撤有所降低。相对稀疏网格的收益仍较低，不能表述为全面优于所有对照。",
              f"单智能体当前有{len(groups['single'])}项完整结果；上述比较均对齐策略、时间窗和重复编号。",
              "27次结果来自9个策略与时间窗组合，每个组合重复3次模型调用，不能将其视为27个独立市场样本。",
              "", "## 格式兼容修复边界",
              "保留原始封装违规记录。可以只提取已有params字典，执行相同参数校验和回测，作为修复后的补充结果；不能重新编造参数或人工替代独立评审。",
              ("格式补充已完成：只新增1次真实评审调用，其他161项结果保持不变，原始格式失败记录保留。" if amended else
               "最后一轮模型评审尚待执行，不能把最高分候选直接冒充模型选择。")]
    (run.OUT / "实验复查与统计勘误.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if args.recover_training:
        recover_training()
    print(json.dumps({"evaluations": len(records), "nested_candidates": len(nested),
                      "nested_tasks": len({n["task"] for n in nested}),
                      "base_metric_mismatches": differences, "not_sent_budget_blocks": failures.get("BudgetBlocked", 0),
                      "paired_comparisons": comparisons}, ensure_ascii=False, indent=2))


def recover_training():
    task = run.OUT / "tasks/R3_momentum_rep3_single"
    source = task / "calls/main_momentum_optimizer_r2.json"
    raw = run.read(source)
    lines = raw["request"]["messages"][1]["content"].splitlines()
    fields = dict(line.split("=", 1) for line in lines if "=" in line)
    current_params = json.loads(fields["current_params"])
    current_metrics = json.loads(fields["current_metrics"])
    allowed = run.core.PARAM_RANGES["momentum"]
    candidates = []
    for item in raw["parsed"]["candidates"]:
        values = unwrap_candidate(item, allowed)
        if not all(type(v) in (int, float) and v in allowed[k] for k, v in values.items()):
            raise ValueError("Recovered parameter is not in the declared search space")
        candidates.append(run.core.normalize_candidate("momentum", current_params, values))
    candidates = run.core.dedupe_candidates(candidates)
    if len(candidates) != 4:
        raise ValueError("Expected four distinct recovered candidates")
    protocol = run.read(run.OUT / "protocol.json")
    run.core.configure_strict_model()
    if run.build_protocol(3)["fingerprint"] != protocol["fingerprint"]:
        raise ValueError("Frozen experiment protocol changed")
    run.initialize(protocol)
    results = []
    for index, params in enumerate(candidates, 1):
        metrics, _, seconds = run.cached_backtest(run.DATA, "momentum", params, "2025-07-01", "2025-12-31")
        results.append({"index": index, "params": params, "train_metrics": metrics,
                        "score": run.core.objective_score(metrics), "seconds": seconds})
    run.dump(run.OUT / "candidate_format_recovery.json",
             {"task_id": task.name, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "protocol": protocol["fingerprint"], "amendment": "Lossless extraction of existing params envelope; original schema failure retained.",
              "current_params": current_params, "current_metrics": current_metrics, "candidates": results,
              "status": "training_recovered_waiting_for_real_model_review", "new_model_calls": 0,
              "selected_params": None, "test_metrics": None})


if __name__ == "__main__":
    main()
