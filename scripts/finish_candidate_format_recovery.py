"""Audited one-task compatibility amendment, with at most one new HTTP call."""
import hashlib
import os
import time

import run_research_budgeted as guarded
from strategy_candidate_adapter import unwrap_candidate

run = guarded.experiment


def main():
    os.environ["RESEARCH_BUDGET_DB"] = str(run.OUT / "call_budget.sqlite3")
    os.environ["RESEARCH_ADDITIONAL_TOKENS"] = "1200000"
    os.environ["RESEARCH_MAX_API_INFLIGHT"] = "2"
    protocol = run.read(run.OUT / "protocol.json")
    run.core.configure_strict_model()
    if run.build_protocol(3)["fingerprint"] != protocol["fingerprint"]:
        raise RuntimeError("Frozen protocol differs")
    task_id = "R3_momentum_rep3_single"
    evidence = run.read(run.OUT / "candidate_format_recovery.json")
    source = run.OUT / "tasks" / task_id / "calls/main_momentum_optimizer_r2.json"
    if evidence["source_sha256"] != hashlib.sha256(source.read_bytes()).hexdigest():
        raise RuntimeError("Recovery source changed")
    unchanged = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (run.OUT / "tasks").glob("*/evaluation.json") if path.parent.name != task_id}
    guarded.guarded_initialize(protocol)
    original_normalize = run.core.normalize_candidate
    original_post = guarded.ORIGINAL_POST
    http_calls = 0

    def normalize(strategy, base, candidate):
        if isinstance(candidate, dict) and "params" in candidate:
            candidate = unwrap_candidate(candidate, run.core.PARAM_RANGES[strategy])
        return original_normalize(strategy, base, candidate)

    def only_missing_review(url, **kwargs):
        nonlocal http_calls
        if run.TASK_DIR.name != task_id or guarded.CALL_STAGE.get() != "main_momentum_review_r2" or http_calls >= 1:
            raise RuntimeError("Only the one missing reviewer request is authorized in this recovery")
        http_calls += 1
        return original_post(url, **kwargs)

    run.core.normalize_candidate = normalize
    guarded.ORIGINAL_POST = only_missing_review
    amendment = {"task_id": task_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                 "original_protocol": protocol["fingerprint"],
                 "correction": "Unwrap existing params envelope only; preserve raw schema violation and all parameter values.",
                 "source_sha256": evidence["source_sha256"], "pre_amendment_evaluations": len(unchanged),
                 "original_execution": "161 complete, one schema failure",
                 "status": "recovering", "new_http_call_limit": 1}
    run.dump(run.OUT / "format_compatibility_amendment.json", amendment)
    result = run.fit_task((run.FOLDS[2], "momentum", 3))
    selected = next(r for r in result if r["task_id"] == task_id)
    if selected["status"] != "selected":
        raise RuntimeError(f"Recovered task did not select: {selected.get('error')}")
    selected["format_compatibility_amendment"] = "format_compatibility_amendment.json"
    run.dump(run.OUT / "tasks" / task_id / "selection.json", selected)
    evaluated = run.evaluate_task(selected)
    if evaluated["status"] != "completed":
        raise RuntimeError("Recovered task evaluation failed")
    from pathlib import Path
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != value for path, value in unchanged.items()):
        raise RuntimeError("A previously completed result changed unexpectedly")
    records = [run.read(p) for p in (run.OUT / "tasks").glob("*/evaluation.json")]
    if len(records) != 162 or len({r["task_id"] for r in records}) != 162:
        raise RuntimeError("Unexpected final task coverage")
    run.make_figures = guarded.render_figures
    run.summarize(records)
    summary = run.read(run.OUT / "summary.json")
    summary["format_amendment"] = {"original_complete": 161, "recovered": 1,
                                    "record": "format_compatibility_amendment.json"}
    summary["call_count_warning"] = "api_attempts is a legacy log-entry count, not actual HTTP attempts; see result_audit.json."
    run.dump(run.OUT / "summary.json", summary)
    report_path = run.OUT / "实验结果报告.md"
    report = report_path.read_text(encoding="utf-8").replace("真实接口尝试", "调用日志条数（非HTTP次数）")
    report += ("\n## 格式兼容补充说明\n原程序完成161项，另1项因模型额外的params封装未被识别而失败。"
               "该项保留原始回答及失败记录，经无损解包已有参数、相同回测和真实模型评审后补齐。"
               "不能把修复后的162项完成率当作原程序首次运行的完成率。\n"
               "调用日志包含本地预算拦截，不能用其条数作为HTTP调用量；费用统计需结合预算台账。"
               "本次补充未重算其他161项结果，未更改收益目标或根据测试收益挑选方案。\n")
    report_path.write_text(report, encoding="utf-8")
    amendment.update(status="completed", new_http_calls=http_calls, other_results_unchanged=True,
                     selected_params=evaluated["selected_params"])
    run.dump(run.OUT / "format_compatibility_amendment.json", amendment)
    run.dump(run.OUT / "progress.json", {"stage": "completed_with_documented_format_recovery",
                                         "completed": 162, "total": 162, "original_schema_failures": 1})
    run.dump(run.OUT / "budget_status.json", guarded.budget().snapshot())
    print(run.read(run.OUT / "summary.json"), flush=True)


if __name__ == "__main__":
    main()
