"""Opt-in operational guard around the unchanged, fingerprinted experiment runner."""
import argparse
import json
import os
import sys
import time
from contextvars import ContextVar
from pathlib import Path

import run_research_completion as experiment
from research_call_budget import CallBudget, BudgetBlocked, CallCapacityBusy
from research_result_figures import make_figures

ORIGINAL_INITIALIZE = experiment.initialize
ORIGINAL_POST = experiment.requests.post
CALL_STAGE = ContextVar("research_call_stage", default="preflight")


def budget():
    return CallBudget(os.environ["RESEARCH_BUDGET_DB"], int(os.environ["RESEARCH_ADDITIONAL_TOKENS"]))


def guarded_post(url, **kwargs):
    body = kwargs["json"]
    guard = budget()
    deadline = time.monotonic() + 600
    while True:
        try:
            call_id = guard.reserve(str(experiment.TASK_DIR / CALL_STAGE.get()), body,
                                    max_inflight=int(os.environ.get("RESEARCH_MAX_API_INFLIGHT", "2")))
            break
        except CallCapacityBusy:
            if time.monotonic() >= deadline:
                raise BudgetBlocked("Timed out waiting for an API slot; no HTTP request was sent")
            time.sleep(1)
    try:
        response = ORIGINAL_POST(url, **kwargs)
    except Exception as exc:
        guard.finish(call_id, status="uncertain", details={"error_type": type(exc).__name__},
                     halt="Transport failure: billing outcome uncertain; automatic paid retry disabled")
        raise
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    headers = getattr(response, "headers", {})
    diagnostic_headers = {key: headers[key] for key in
                          ["server", "content-type", "retry-after", "x-request-id", "request-id", "cf-ray"] if key in headers}
    error_text = (getattr(response, "text", "") or "")[:4096] if response.status_code != 200 else ""
    api_key = getattr(experiment.core.research_llm, "api_key", None)
    if api_key:
        error_text = error_text.replace(api_key, "[REDACTED]")
    # Preserve the provider response before parsing so a parser failure does not require another paid call.
    experiment.dump(experiment.OUT / "budget_http" / f"{call_id}.json",
                    {"task": str(experiment.TASK_DIR), "request": body,
                     "http_status": response.status_code, "response": payload,
                     "response_headers": diagnostic_headers, "error_text_excerpt": error_text,
                     "called_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    details = {"http_status": response.status_code}
    if response.status_code != 200:
        transient = response.status_code in {500, 502, 503, 504, 550}
        guard.finish(call_id, status="http_error", usage=payload.get("usage"), details=details,
                     unbilled=response.status_code in {401, 402, 403, 404, 429},
                     halt="" if transient else f"HTTP {response.status_code}: batch admission stopped; inspect before resuming")
        if transient:
            try:
                guard.authorize_http_retry(call_id, "Bounded transport retry with unchanged request; no billing refund assumed")
            except BudgetBlocked:
                guard.halt(f"HTTP {response.status_code}: bounded retry exhausted or another fault active; inspect before resuming")
            else:
                # The original runner retries on HTTP errors; this delays that single permitted retry.
                time.sleep(15)
        return response
    choices = payload.get("choices") or [{}]
    content = (choices[0].get("message") or {}).get("content") or ""
    try:
        valid = bool(experiment._safe_json_object(content)) and choices[0].get("finish_reason") != "length"
    except (ValueError, TypeError):
        valid = False
    guard.finish(call_id, status="completed" if valid else "invalid_output",
                 usage=payload.get("usage"), details=details,
                 halt="Model output invalid or truncated; inspect saved response instead of paid retry" if not valid else "")
    return response


def guarded_initialize(protocol):
    ORIGINAL_INITIALIZE(protocol)
    experiment.requests.post = guarded_post
    experiment.core.strict_llm_call = guarded_live_call


def guarded_live_call(stage, prompt, role, max_tokens=3000):
    token = CALL_STAGE.set(stage)
    try:
        return experiment.live_call(stage, prompt, role, max_tokens)
    finally:
        CALL_STAGE.reset(token)


def render_figures(frame):
    make_figures(frame, experiment.OUT)


def audit():
    calls, failed = [], 0
    for path in (experiment.OUT / "tasks").glob("*/calls/*.json"):
        record = experiment.read(path)
        if "parsed" in record:
            calls.append(record)
        else:
            failed += 1
    usage = {key: sum((c.get("response", {}).get("usage") or {}).get(key, 0) for c in calls)
             for key in ["prompt_tokens", "completion_tokens", "total_tokens"]}
    usage["reasoning_tokens"] = sum((c.get("response", {}).get("usage") or {}).get(
        "completion_tokens_details", {}).get("reasoning_tokens", 0) for c in calls)
    remaining = []
    for fold in experiment.FOLDS:
        for strategy in experiment.core.STRATEGIES:
            for repeat in range(1, 4):
                for mode, ceiling in [("full", 7), ("single", 5), ("no_review", 5)]:
                    task = f"{fold[0]}_{strategy}_rep{repeat}_{mode}"
                    directory = experiment.OUT / "tasks" / task
                    if (directory / "selection.json").exists():
                        continue
                    saved = sum("parsed" in experiment.read(p) for p in (directory / "calls").glob("*.json"))
                    remaining.append({"task": task, "saved_successful_calls": saved,
                                      "max_additional_successful_calls": max(0, ceiling-saved)})
    maximum = sum(x["max_additional_successful_calls"] for x in remaining)
    estimate = round(maximum * usage["total_tokens"] / max(len(calls), 1))
    report = {"successful_calls": len(calls), "failed_attempt_records": failed, "usage": usage,
              "unfinished_model_tasks": len(remaining), "additional_call_ceiling": maximum,
              "tokens_at_historical_mean_and_full_remaining_rounds": estimate,
              "estimate_note": "Not a cost quote or guarantee; early stopping and role mix change actual usage.",
              "pending": remaining}
    experiment.dump(experiment.OUT / "cost_audit.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "pending"}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--additional-token-budget", type=int)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retry-empty-call", help="Inspected provider response ID in the local budget ledger")
    parser.add_argument("--retry-http-call", help="Inspected transient HTTP failure ID in the budget ledger")
    parser.add_argument("--max-api-inflight", type=int, default=2)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.render_only:
        render_figures(experiment.pd.read_csv(experiment.OUT / "task_results.csv"))
        return
    if not args.run:
        audit()
        return
    if not args.additional_token_budget or args.additional_token_budget <= 0:
        parser.error("--run requires an explicit positive --additional-token-budget")
    if not 1 <= args.workers <= 3:
        parser.error("workers must be between 1 and 3")
    if not 1 <= args.max_api_inflight <= 3:
        parser.error("max-api-inflight must be between 1 and 3")
    os.environ["RESEARCH_BUDGET_DB"] = str(experiment.OUT / "call_budget.sqlite3")
    os.environ["RESEARCH_ADDITIONAL_TOKENS"] = str(args.additional_token_budget)
    os.environ["RESEARCH_MAX_API_INFLIGHT"] = str(args.max_api_inflight)
    guard = budget()
    if args.retry_http_call:
        if not args.retry_http_call.isalnum():
            parser.error("Invalid local ledger call ID")
        saved = experiment.read(experiment.OUT / "budget_http" / f"{args.retry_http_call}.json")
        if saved.get("http_status") not in {500, 502, 503, 504, 550}:
            parser.error("Only inspected transient HTTP errors may use this retry option")
        guard.authorize_http_retry(args.retry_http_call,
            "User requested fault handling: read-only balance and model endpoints recovered; "
            "one identical-request retry, uncertain prior fee reservation retained.", release_batch_stop=True)
    if args.retry_empty_call:
        if not args.retry_empty_call.isalnum():
            parser.error("Invalid local ledger call ID")
        saved = experiment.read(experiment.OUT / "budget_http" / f"{args.retry_empty_call}.json")
        choice = (saved.get("response", {}).get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content") or ""
        if saved.get("http_status") != 200 or choice.get("finish_reason") != "stop" or content.strip():
            parser.error("Retry exemption is restricted to the inspected HTTP-200 empty final answer")
        guard.authorize_invalid_retry(args.retry_empty_call,
            "User authorized continuation after inspection: HTTP 200, finish_reason=stop, empty final content; "
            "one retry with identical request and retained prior usage.")
    experiment.dump(experiment.OUT / "budget_guard_config.json",
                    {"additional_token_budget": args.additional_token_budget,
                     "max_api_inflight": args.max_api_inflight,
                     "timing_note": "API scheduling changed for reliability; do not pool latency comparisons across scheduling settings.",
                     "guard_sha256": experiment.hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     "note": "Operational guard only; original prompts, model, rounds and protocol unchanged."})
    experiment.initialize = guarded_initialize
    experiment.make_figures = render_figures
    sys.argv = [str(Path(experiment.__file__)), "--workers", str(args.workers), "--repeats", "3"]
    try:
        experiment.main()
    finally:
        experiment.dump(experiment.OUT / "budget_status.json", guard.snapshot())


if __name__ == "__main__":
    main()
