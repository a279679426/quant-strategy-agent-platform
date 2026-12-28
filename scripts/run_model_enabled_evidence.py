from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

# Match the backend runtime and make the model verification independent of
# earlier cost-saving experiment settings.
os.chdir(BACKEND_ROOT)
os.environ.pop("DISABLE_DEEPSEEK_LLM", None)
os.environ.setdefault("DEEPSEEK_BYPASS_CACHE", "1")

from run_thesis_experiments import RAW_DIR, STOCK_POOL, STRATEGIES, TABLE_DIR, build_request, dump_json  # noqa: E402
from app.services.llm import research_llm  # noqa: E402
from app.services.orchestrator import orchestrator  # noqa: E402


SELECTED_STRATEGIES = {
    item.strip()
    for item in os.getenv("THESIS_MODEL_STRATEGIES", "").split(",")
    if item.strip()
}

LLM_NODE_LABELS = {
    "intent_analysis": "需求拆解与 query 重写",
    "retrieval_summary": "RAG 检索摘要与证据提炼",
    "universe_selection": "股票池构建",
    "risk_assessment": "风险约束生成",
    "llm_factor_tuning": "因子增强与参数微调建议",
    "optimization_insights": "候选参数优化解释",
}


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {}


def _node_records(payload: dict[str, Any], strategy_id: str, strategy_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for field, label in LLM_NODE_LABELS.items():
        node_payload = _as_dict(payload.get(field))
        if not node_payload:
            continue
        records.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "node": field,
                "node_label": label,
                "enabled": bool(node_payload.get("enabled")),
                "source": node_payload.get("source") or "",
                "model": node_payload.get("model") or "",
                "summary": node_payload.get("summary") or node_payload.get("rationale") or "",
            }
        )

    for index, review in enumerate(payload.get("review_history") or [], start=1):
        node_payload = _as_dict(review)
        records.append(
            {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "node": f"review_history_{index}",
                "node_label": f"第 {index} 轮回测评审",
                "enabled": bool(node_payload.get("enabled")),
                "source": node_payload.get("source") or "",
                "model": node_payload.get("model") or "",
                "summary": node_payload.get("summary") or "",
            }
        )
    return records


def _pct(metrics: dict[str, Any], key: str) -> float:
    # BacktestMetrics in this project already stores return and drawdown as percent values.
    return round(float(metrics.get(key, 0.0)), 4)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    try:
        preflight = research_llm._chat_json(
            '请只返回JSON：{"ok":true,"purpose":"model-enabled-thesis-evidence"}',
            "你负责验证论文实验中的大模型接口是否可用。",
            timeout=20,
            max_tokens=120,
        )
    except Exception as exc:
        failure = {
            "ok": False,
            "stage": "preflight",
            "model": research_llm.model,
            "base_url": research_llm.base_url,
            "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "next_action": "补充 DeepSeek 账户余额或替换有效模型密钥后重新运行本脚本。",
        }
        dump_json(RAW_DIR / "model_enabled_preflight_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    if not preflight.get("ok"):
        failure = {
            "ok": False,
            "stage": "preflight",
            "model": research_llm.model,
            "base_url": research_llm.base_url,
            "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "error_type": "InvalidPreflightPayload",
            "error_message": json.dumps(preflight, ensure_ascii=False),
            "next_action": "确认模型能稳定返回结构化 JSON 后重新运行本脚本。",
        }
        dump_json(RAW_DIR / "model_enabled_preflight_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        raise SystemExit(2)
    print(
        json.dumps(
            {
                "ok": True,
                "stage": "preflight",
                "model": research_llm.model,
                "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    summaries: list[dict[str, Any]] = []
    node_rows: list[dict[str, Any]] = []

    for strategy_id, strategy_name, category in STRATEGIES:
        if SELECTED_STRATEGIES and strategy_id not in SELECTED_STRATEGIES:
            continue
        print(
            json.dumps(
                {"stage": "strategy_start", "strategy_id": strategy_id, "strategy_name": strategy_name},
                ensure_ascii=False,
            ),
            flush=True,
        )
        started = time.perf_counter()
        response = orchestrator.run(build_request(strategy_id, strategy_name))
        elapsed_seconds = round(time.perf_counter() - started, 3)
        payload = response.model_dump(mode="json")
        payload["model_enabled_verification"] = {
            "deepseek_bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "disable_deepseek_llm": os.getenv("DISABLE_DEEPSEEK_LLM") == "1",
            "stock_pool_size": len(STOCK_POOL),
        }
        payload["experiment_elapsed_seconds"] = elapsed_seconds

        dump_json(RAW_DIR / f"model_enabled_full_{strategy_id}.json", payload)
        records = _node_records(payload, strategy_id, strategy_name)
        node_rows.extend(records)

        llm_nodes = [item for item in records if item["source"] == "llm" and item["enabled"]]
        fallback_nodes = [item for item in records if item["source"] == "fallback"]
        metrics = payload.get("backtest_metrics") or {}
        diagnostics = payload.get("system_diagnostics") or {}
        summary = {
                "strategy_id": strategy_id,
                "strategy_name": strategy_name,
                "category": category,
                "return_rate_pct": _pct(metrics, "return_rate"),
                "max_drawdown_pct": _pct(metrics, "max_drawdown"),
                "sharpe_ratio": round(float(metrics.get("sharpe_ratio", 0.0)), 4),
                "llm_enabled_nodes": len(llm_nodes),
                "fallback_nodes": len(fallback_nodes),
                "total_observed_llm_nodes": len(records),
                "total_tool_calls": diagnostics.get("total_tool_calls", 0),
                "fallback_calls": diagnostics.get("fallback_calls", 0),
                "elapsed_seconds": elapsed_seconds,
                "model": llm_nodes[0]["model"] if llm_nodes else "",
                "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            }
        summaries.append(summary)
        print(
            json.dumps({"stage": "strategy_done", **summary}, ensure_ascii=False),
            flush=True,
        )

    if not any(item["llm_enabled_nodes"] > 0 for item in summaries):
        failure = {
            "ok": False,
            "stage": "post_run_validation",
            "model": research_llm.model,
            "bypass_cache": os.getenv("DEEPSEEK_BYPASS_CACHE") == "1",
            "error_type": "NoEnabledLlmNode",
            "error_message": "三类策略运行后未观察到 enabled=true 且 source=llm 的节点，已拒绝覆盖模型证据表。",
            "next_action": "检查模型余额、模型名、结构化输出稳定性后重新运行。",
        }
        dump_json(RAW_DIR / "model_enabled_post_run_failure.json", failure)
        print(json.dumps(failure, ensure_ascii=False, indent=2))
        raise SystemExit(3)

    summary_df = pd.DataFrame(summaries)
    node_df = pd.DataFrame(node_rows)
    summary_df.to_csv(TABLE_DIR / "model_enabled_summary.csv", index=False, encoding="utf-8-sig")
    node_df.to_csv(TABLE_DIR / "model_enabled_node_evidence.csv", index=False, encoding="utf-8-sig")

    print(summary_df.to_string(index=False))
    print(f"saved: {TABLE_DIR / 'model_enabled_summary.csv'}")
    print(f"saved: {TABLE_DIR / 'model_enabled_node_evidence.csv'}")


if __name__ == "__main__":
    main()
