from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from typing import Any

from app.core.config import settings


def _safe_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}


class DeepSeekResearchAssistant:
    def __init__(self) -> None:
        self.api_key = settings.deepseek_api_key
        self.base_url = settings.deepseek_base_url.rstrip("/")
        self.model = settings.deepseek_model
        self.cache_file = settings.experiment_dir.parent / "llm_cache" / f"{self.model}_responses.json"
        self.cache: dict[str, dict[str, Any]] = self._load_cache()

    def is_available(self) -> bool:
        return bool(self.api_key) and os.getenv("DISABLE_DEEPSEEK_LLM") != "1"

    def analyze_intent(
        self,
        *,
        query: str,
        available_templates: list[dict[str, Any]],
        preferred_template: str | None,
        stock_pool: list[str],
        performance_goal: str | None,
    ) -> dict[str, Any]:
        template_ids = [item["id"] for item in available_templates]
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "rewritten_query": query,
            "selected_template_id": preferred_template if preferred_template in template_ids else None,
            "summary": "当前未启用大模型意图解析，保留原始需求并按规则模板匹配。",
            "task_breakdown": ["识别策略类型", "解析参数与约束", "准备知识检索、股票池和回测执行"],
            "constraints": [item for item in [performance_goal, "股票池约束" if stock_pool else ""] if item],
            "clarification_questions": [],
            "focus_points": ["策略模板匹配", "参数约束提取", "AI板块研究目标"],
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请对下面的量化策略研发需求进行智能体视角的意图拆解，并返回JSON。\n"
            "返回格式："
            '{"rewritten_query":"","selected_template_id":"","summary":"","task_breakdown":[],"constraints":[],"clarification_questions":[],"focus_points":[]}\n'
            "要求：\n"
            "1. rewritten_query 要更适合后续检索和策略研发。\n"
            "2. selected_template_id 只能从给定模板ID中选择，不确定就返回空字符串。\n"
            "3. task_breakdown 输出3到6条中文步骤。\n"
            "4. constraints 输出参数、风险、范围、收益目标等约束。\n"
            f"template_ids: {json.dumps(template_ids, ensure_ascii=False)}\n"
            f"preferred_template: {preferred_template or ''}\n"
            f"stock_pool: {json.dumps(stock_pool, ensure_ascii=False)}\n"
            f"performance_goal: {performance_goal or ''}\n"
            f"query: {query}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名A股量化研究架构师，擅长需求拆解与query重写。",
                timeout=25,
                max_tokens=700,
            )
            selected = parsed.get("selected_template_id")
            if selected not in template_ids:
                selected = None
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "rewritten_query": str(parsed.get("rewritten_query") or query),
                "selected_template_id": selected,
                "summary": str(parsed.get("summary") or "已基于大模型完成需求拆解与query重写。"),
                "task_breakdown": [str(item) for item in (parsed.get("task_breakdown") or []) if str(item).strip()],
                "constraints": [str(item) for item in (parsed.get("constraints") or []) if str(item).strip()],
                "clarification_questions": [str(item) for item in (parsed.get("clarification_questions") or []) if str(item).strip()],
                "focus_points": [str(item) for item in (parsed.get("focus_points") or []) if str(item).strip()],
            }
        except Exception:
            return fallback

    def summarize_retrieval(
        self,
        *,
        original_query: str,
        rewritten_query: str,
        retrieved_knowledge: list[dict[str, Any]],
    ) -> dict[str, Any]:
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "query_rewrites": [rewritten_query, original_query] if rewritten_query != original_query else [original_query],
            "summary": "当前未启用大模型知识总结，保留检索原文作为证据来源。",
            "evidence_points": [item.get("title", "") for item in retrieved_knowledge[:5] if item.get("title")],
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请对检索结果做研究摘要与query增强，并返回JSON。\n"
            '格式：{"query_rewrites":[],"summary":"","evidence_points":[]}\n'
            "要求：\n"
            "1. query_rewrites 给出2到4条适合量化研究/RAG检索的改写查询。\n"
            "2. summary 用中文总结这些证据对当前策略研发的帮助。\n"
            "3. evidence_points 提炼3到5条关键证据。\n"
            f"original_query: {original_query}\n"
            f"rewritten_query: {rewritten_query}\n"
            f"retrieved_knowledge: {json.dumps(retrieved_knowledge[:5], ensure_ascii=False)}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化研究知识工程师，擅长RAG检索总结与查询改写。",
                timeout=25,
                max_tokens=700,
            )
            query_rewrites = [str(item) for item in (parsed.get("query_rewrites") or []) if str(item).strip()]
            if rewritten_query not in query_rewrites:
                query_rewrites.insert(0, rewritten_query)
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "query_rewrites": query_rewrites[:4],
                "summary": str(parsed.get("summary") or "已基于大模型完成知识总结与检索查询增强。"),
                "evidence_points": [str(item) for item in (parsed.get("evidence_points") or []) if str(item).strip()],
            }
        except Exception:
            return fallback

    def design_universe(
        self,
        *,
        query: str,
        stock_pool: list[str],
        available_universe: list[dict[str, Any]],
        performance_goal: str | None,
    ) -> dict[str, Any]:
        available_codes = {str(item["stock_code"]).zfill(6) for item in available_universe}
        fallback_codes = [code for code in stock_pool if code.zfill(6) in available_codes] or [
            str(item["stock_code"]).zfill(6) for item in available_universe[: min(6, len(available_universe))]
        ]
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "universe_name": "A股AI板块研究池",
            "selected_codes": fallback_codes,
            "rationale": "当前未启用大模型股票池设计，系统按用户输入或默认AI板块样本池执行研究。",
            "benchmark_code": settings.default_benchmark_code,
            "filters": ["AI主题相关", "流动性可交易", "使用项目内可用样本池"],
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请为A股量化研究任务设计股票池，并返回JSON。\n"
            f'格式：{{"universe_name":"","selected_codes":[],"rationale":"","benchmark_code":"{settings.default_benchmark_code}","filters":[]}}\n'
            "要求：\n"
            "1. selected_codes 只能从 available_universe 提供的股票代码中选择。\n"
            "2. 若用户已给定 stock_pool，应优先保留用户输入，除非明显不符合AI主题。\n"
            "3. 结果应体现主题相关性、流动性和研究可解释性。\n"
            f"4. benchmark_code 默认返回 {settings.default_benchmark_code}；若上游请求已指定研究基准，应服从上游请求。\n"
            f"query: {query}\n"
            f"stock_pool: {json.dumps(stock_pool, ensure_ascii=False)}\n"
            f"performance_goal: {performance_goal or ''}\n"
            f"available_universe: {json.dumps(available_universe, ensure_ascii=False)}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名A股行业研究员，擅长围绕主题投资构造可解释的股票池。",
                timeout=20,
                max_tokens=800,
            )
            selected_codes = []
            for item in parsed.get("selected_codes") or []:
                code = str(item).zfill(6)
                if code in available_codes and code not in selected_codes:
                    selected_codes.append(code)
            if not selected_codes:
                return fallback
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "universe_name": str(parsed.get("universe_name") or "A股AI板块研究池"),
                "selected_codes": selected_codes,
                "rationale": str(parsed.get("rationale") or "已基于大模型构造主题相关的研究股票池。"),
                "benchmark_code": settings.default_benchmark_code,
                "filters": [str(item) for item in (parsed.get("filters") or []) if str(item).strip()],
            }
        except Exception:
            return fallback

    def assess_risk(
        self,
        *,
        query: str,
        template: dict[str, Any],
        performance_goal: str | None,
        stock_pool: list[str],
    ) -> dict[str, Any]:
        fallback = self._risk_fallback(
            query=query,
            template=template,
            performance_goal=performance_goal,
            stock_pool=stock_pool,
        )
        if not self.is_available():
            return fallback

        prompt = (
            "请为以下A股量化研究任务生成风险约束方案，并严格返回JSON。\n"
            '格式：{"summary":"","guardrails":[],"param_overrides":{},"review_focus":[],"risk_flags":[]}\n'
            "要求：\n"
            "1. param_overrides 只能修改 template.default_params 里已有的参数键。\n"
            "2. guardrails 和 review_focus 用中文短句，强调风控、过拟合、交易成本、换手冲击。\n"
            "3. 风格要像企业研究风控清单，不要空泛。\n"
            f"query: {query}\n"
            f"template: {json.dumps(template, ensure_ascii=False)}\n"
            f"performance_goal: {performance_goal or ''}\n"
            f"stock_pool: {json.dumps(stock_pool, ensure_ascii=False)}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化研究风控顾问，擅长从回撤、换手、集中度和样本偏差角度约束策略。",
                timeout=20,
                max_tokens=850,
            )
            current_params = dict(template.get("default_params", {}))
            overrides = self._normalize_param_changes(parsed.get("param_overrides") or {}, current_params)
            normalized = {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "summary": str(parsed.get("summary") or "已基于大模型生成研究风险约束清单。"),
                "guardrails": [str(item) for item in (parsed.get("guardrails") or []) if str(item).strip()],
                "param_overrides": overrides,
                "review_focus": [str(item) for item in (parsed.get("review_focus") or []) if str(item).strip()],
                "risk_flags": [str(item) for item in (parsed.get("risk_flags") or []) if str(item).strip()],
            }
            if not normalized["guardrails"] and not normalized["param_overrides"] and not normalized["review_focus"]:
                return fallback
            return normalized
        except Exception:
            return fallback

    def tune_factors(
        self,
        *,
        query: str,
        template: dict[str, Any],
        current_spec: dict[str, Any],
        retrieved_knowledge: list[dict[str, Any]],
        performance_goal: str | None,
    ) -> dict[str, Any]:
        fallback = self._factor_fallback(template=template, current_spec=current_spec, query=query, performance_goal=performance_goal)
        if not self.is_available():
            return fallback

        prompt = self._build_factor_prompt(
            query=query,
            template=template,
            current_spec=current_spec,
            retrieved_knowledge=retrieved_knowledge,
            performance_goal=performance_goal,
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名A股量化研究助理，擅长因子增强与参数微调。",
                timeout=30,
                max_tokens=1000,
            )
            normalized = self._normalize_factor_result(parsed, current_spec)
            if not normalized["factor_adjustments"] and not normalized["param_adjustments"]:
                return fallback
            normalized["enabled"] = True
            normalized["source"] = "llm"
            normalized["model"] = self.model
            return normalized
        except Exception:
            return fallback

    def propose_optimization(
        self,
        *,
        spec: dict[str, Any],
        metrics: dict[str, Any] | None,
        review_history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "objective": "return_rate",
            "rationale": "当前未启用大模型优化提议，系统将回退到规则扰动候选生成。",
            "candidate_briefs": [
                "围绕基础参数做局部扰动，优先验证收益率、回撤和夏普变化。",
                "保持参数调整幅度有限，避免一次性偏离基础策略过大。",
            ],
            "candidate_params": [],
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请为下面的量化策略给出参数候选建议，并返回JSON。\n"
            '格式：{"objective":"return_rate","rationale":"","candidate_briefs":[],"candidate_params":[{}, {}, {}]}\n'
            "要求：\n"
            "1. candidate_params 每项只能包含当前参数中已有的键。\n"
            "2. 给出3到4组候选。\n"
            "3. 优先兼顾收益率、回撤和夏普，不要极端调参。\n"
            f"spec: {json.dumps(spec, ensure_ascii=False)}\n"
            f"current_metrics: {json.dumps(metrics or {}, ensure_ascii=False)}\n"
            f"review_history: {json.dumps((review_history or [])[:3], ensure_ascii=False)}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化策略优化顾问，擅长给出稳健的参数搜索候选。",
                timeout=16,
                max_tokens=800,
            )
        except Exception:
            try:
                parsed = self._chat_json(
                    self._build_simple_optimization_prompt(spec=spec, metrics=metrics),
                    "你是一名量化策略优化顾问，只返回可执行参数候选JSON。",
                    timeout=16,
                    max_tokens=650,
                )
            except Exception:
                return fallback
        try:
            base_params = dict(spec.get("params", {}))
            candidate_params: list[dict[str, float | int]] = []
            for candidate in (parsed.get("candidate_params") or [])[:4]:
                if not isinstance(candidate, dict):
                    continue
                merged = dict(base_params)
                for key, value in candidate.items():
                    if key not in base_params:
                        continue
                    coerced = self._coerce_param(base_params[key], value)
                    if coerced is not None:
                        merged[key] = coerced
                candidate_params.append(merged)
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "objective": str(parsed.get("objective") or "return_rate"),
                "rationale": str(parsed.get("rationale") or "已基于大模型生成候选参数组合。"),
                "candidate_briefs": [str(item) for item in (parsed.get("candidate_briefs") or []) if str(item).strip()],
                "candidate_params": candidate_params,
            }
        except Exception:
            return fallback

    def review_backtest(
        self,
        *,
        spec: dict[str, Any],
        metrics: dict[str, Any] | None,
        risk_assessment: dict[str, Any] | None,
        optimization_round: int,
        max_rounds: int,
    ) -> dict[str, Any]:
        fallback = self._review_fallback(
            metrics=metrics,
            risk_assessment=risk_assessment,
            optimization_round=optimization_round,
            max_rounds=max_rounds,
        )
        if not self.is_available():
            return fallback

        prompt = (
            "请从机构研究评审角度，对当前回测结果做去留决策，并严格返回JSON。\n"
            '格式：{"decision":"accept","score":0,"summary":"","strengths":[],"weaknesses":[],"next_actions":[]}\n'
            "要求：\n"
            "1. decision 只能是 accept、optimize、stop 三选一。\n"
            "2. 若结果不稳健且仍有优化空间，可返回 optimize。\n"
            "3. 若已经达到迭代上限或结果不具备继续优化价值，可返回 stop。\n"
            "4. summary 应体现收益、回撤、夏普、超额和风险约束是否匹配。\n"
            f"spec: {json.dumps(spec, ensure_ascii=False)}\n"
            f"metrics: {json.dumps(metrics or {}, ensure_ascii=False)}\n"
            f"risk_assessment: {json.dumps(risk_assessment or {}, ensure_ascii=False)}\n"
            f"optimization_round: {optimization_round}\n"
            f"max_rounds: {max_rounds}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化研究评审委员，擅长判断策略是否值得继续优化。",
                timeout=18,
                max_tokens=850,
            )
            decision = str(parsed.get("decision") or "").strip().lower()
            if decision not in {"accept", "optimize", "stop"}:
                return fallback
            if decision == "optimize" and optimization_round >= max_rounds:
                decision = "stop"
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "decision": decision,
                "score": max(0, min(int(parsed.get("score") or fallback["score"]), 100)),
                "summary": str(parsed.get("summary") or "已基于大模型完成回测评审。"),
                "strengths": [str(item) for item in (parsed.get("strengths") or []) if str(item).strip()],
                "weaknesses": [str(item) for item in (parsed.get("weaknesses") or []) if str(item).strip()],
                "next_actions": [str(item) for item in (parsed.get("next_actions") or []) if str(item).strip()],
                "current_round": optimization_round,
            }
        except Exception:
            return fallback

    def generate_code(
        self,
        *,
        spec: dict[str, Any],
        factor_tuning: dict[str, Any] | None,
        fallback_code: str,
    ) -> dict[str, Any]:
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "summary": "当前未启用大模型代码生成，保留规则骨架代码。",
            "code": fallback_code,
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请根据给定策略规格生成简洁的Python研究代码骨架，并严格返回JSON。\n"
            '格式：{"summary":"","code":""}\n'
            "要求：\n"
            "1. 代码必须是ASCII字符。\n"
            "2. 只输出策略骨架，不要依赖外部私有库。\n"
            "3. 允许包含少量注释说明信号逻辑。\n"
            f"spec: {json.dumps(spec, ensure_ascii=False)}\n"
            f"factor_tuning: {json.dumps(factor_tuning or {}, ensure_ascii=False)}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化策略研发工程师，擅长生成研究代码骨架。",
                timeout=14,
                max_tokens=900,
            )
            code = str(parsed.get("code") or "").strip()
            if not code:
                return fallback
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "summary": str(parsed.get("summary") or "已基于大模型生成策略代码骨架。"),
                "code": code,
            }
        except Exception:
            return fallback

    def render_report(
        self,
        *,
        spec: dict[str, Any],
        intent_analysis: dict[str, Any] | None,
        retrieval_summary: dict[str, Any] | None,
        universe_selection: dict[str, Any] | None,
        risk_assessment: dict[str, Any] | None,
        factor_tuning: dict[str, Any] | None,
        metrics: dict[str, Any] | None,
        candidates: list[dict[str, Any]],
        review_history: list[dict[str, Any]],
        data_source_used: str,
    ) -> dict[str, Any]:
        fallback = {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "summary": "当前未启用大模型报告生成，系统将回退到模板化报告。",
            "markdown": "",
        }
        if not self.is_available():
            return fallback

        prompt = (
            "请基于以下量化研发上下文生成一份中文研究报告Markdown，并严格返回JSON。\n"
            '格式：{"summary":"","markdown":""}\n'
            "要求：\n"
            "1. 报告要包含任务概览、需求拆解、股票池设计、风险约束、知识依据、策略规格、回测结果、优化建议、评审结论。\n"
            "2. 报告风格偏企业研发留痕，不要写成营销文案。\n"
            f"spec: {json.dumps(spec, ensure_ascii=False)}\n"
            f"intent_analysis: {json.dumps(intent_analysis or {}, ensure_ascii=False)}\n"
            f"retrieval_summary: {json.dumps(retrieval_summary or {}, ensure_ascii=False)}\n"
            f"universe_selection: {json.dumps(universe_selection or {}, ensure_ascii=False)}\n"
            f"risk_assessment: {json.dumps(risk_assessment or {}, ensure_ascii=False)}\n"
            f"factor_tuning: {json.dumps(factor_tuning or {}, ensure_ascii=False)}\n"
            f"metrics: {json.dumps(metrics or {}, ensure_ascii=False)}\n"
            f"candidates: {json.dumps(candidates[:4], ensure_ascii=False)}\n"
            f"review_history: {json.dumps(review_history[:4], ensure_ascii=False)}\n"
            f"data_source_used: {data_source_used}\n"
        )
        try:
            parsed = self._chat_json(
                prompt,
                "你是一名量化研究报告写作助手，擅长生成结构化研发报告。",
                timeout=18,
                max_tokens=1200,
            )
            markdown = str(parsed.get("markdown") or "").strip()
            if not markdown:
                return fallback
            return {
                "enabled": True,
                "source": "llm",
                "model": self.model,
                "summary": str(parsed.get("summary") or "已基于大模型生成研究报告。"),
                "markdown": markdown,
            }
        except Exception:
            return fallback

    def _chat_json(self, prompt: str, system_prompt: str, *, timeout: int = 30, max_tokens: int = 900) -> dict[str, Any]:
        effective_max_tokens = max_tokens
        effective_timeout = timeout
        if any(marker in self.model.lower() for marker in ["reasoner", "v4"]):
            # Reasoning models may spend a large part of the budget on hidden reasoning.
            # Keep enough budget for the final JSON content instead of falling back.
            effective_max_tokens = max(max_tokens, int(os.getenv("DEEPSEEK_REASONING_MAX_TOKENS", "6000")))
            effective_timeout = max(timeout, int(os.getenv("DEEPSEEK_REASONING_TIMEOUT", "120")))
        cache_payload = json.dumps(
            {
                "model": self.model,
                "system": system_prompt,
                "prompt": prompt,
                "max_tokens": effective_max_tokens,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
        if os.getenv("DEEPSEEK_BYPASS_CACHE") != "1" and cache_key in self.cache:
            return self.cache[cache_key]
        body = {
            "model": self.model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "system",
                    "content": f"{system_prompt} 你只输出JSON，不要输出markdown代码块，不要输出解释性前缀。",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": effective_max_tokens,
        }
        if os.getenv("DEEPSEEK_JSON_MODE") == "1":
            body["response_format"] = {"type": "json_object"}
        payload: dict[str, Any] | None = None
        last_error = ""
        request_bodies = [body]
        if "response_format" in body:
            request_bodies.append({key: value for key, value in body.items() if key != "response_format"})
        for request_body in request_bodies:
            if os.getenv("DEEPSEEK_VERBOSE") == "1":
                role_label = system_prompt.split("，", 1)[0].replace("你是", "").replace("一名", "").strip()
                print(
                    json.dumps(
                        {
                            "stage": "llm_call",
                            "role": role_label[:24],
                            "model": self.model,
                            "timeout": effective_timeout,
                            "max_tokens": effective_max_tokens,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            result = subprocess.run(
                [
                    "curl",
                    "-sS",
                    f"{self.base_url}/chat/completions",
                    "-H",
                    f"Authorization: Bearer {self.api_key}",
                    "-H",
                    "Content-Type: application/json",
                    "-d",
                    json.dumps(request_body, ensure_ascii=False),
                ],
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                check=False,
            )
            if result.returncode != 0:
                last_error = result.stderr.strip() or "curl request failed"
                continue
            payload = json.loads(result.stdout)
            if payload.get("error"):
                last_error = json.dumps(payload.get("error"), ensure_ascii=False)
                continue
            content = ((((payload.get("choices") or [{}])[0]).get("message") or {}).get("content")) or ""
            parsed = _safe_json_object(content)
            if parsed:
                if os.getenv("DEEPSEEK_VERBOSE") == "1":
                    print(
                        json.dumps(
                            {
                                "stage": "llm_done",
                                "model": self.model,
                                "keys": sorted(parsed.keys())[:8],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                self.cache[cache_key] = parsed
                self._save_cache()
                return parsed
            last_error = "empty or invalid JSON response"
        raise RuntimeError(last_error or "model response cannot be parsed as JSON")

    def _load_cache(self) -> dict[str, dict[str, Any]]:
        if not self.cache_file.exists():
            return {}
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_cache(self) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _build_factor_prompt(
        self,
        *,
        query: str,
        template: dict[str, Any],
        current_spec: dict[str, Any],
        retrieved_knowledge: list[dict[str, Any]],
        performance_goal: str | None,
    ) -> str:
        knowledge = [
            {
                "title": item.get("title"),
                "score": round(float(item.get("score", 0.0)), 4),
                "excerpt": item.get("excerpt"),
            }
            for item in retrieved_knowledge[:5]
        ]
        return (
            "请基于以下信息，为A股AI板块的量化策略研发任务给出因子增强与参数微调建议。\n"
            "要求：\n"
            "1. 仅允许调整 current_params 里已经存在的参数键。\n"
            "2. 优先考虑控制回撤、限制换手冲击、避免过拟合。\n"
            "3. factor_adjustments 必须是中文短句，体现可解释的研究增强方向。\n"
            "4. param_adjustments 只输出你建议修改的参数。\n"
            "5. 严格返回JSON对象，格式如下：\n"
            '{"summary":"","rationale":"","factor_adjustments":[],"param_adjustments":{},"risk_notes":[]}\n\n'
            f"query: {query}\n"
            f"template: {json.dumps(template, ensure_ascii=False)}\n"
            f"current_spec: {json.dumps(current_spec, ensure_ascii=False)}\n"
            f"performance_goal: {performance_goal or ''}\n"
            f"retrieved_knowledge: {json.dumps(knowledge, ensure_ascii=False)}\n"
        )

    @staticmethod
    def _build_simple_optimization_prompt(*, spec: dict[str, Any], metrics: dict[str, Any] | None) -> str:
        return (
            "只返回JSON对象，不要解释。\n"
            '格式：{"objective":"return_rate","rationale":"","candidate_briefs":[],"candidate_params":[{}, {}, {}]}\n'
            "candidate_params 只能包含 current_params 中已有的键，数值必须温和，不要极端。\n"
            f"strategy_id: {spec.get('strategy_id')}\n"
            f"current_params: {json.dumps(spec.get('params', {}), ensure_ascii=False)}\n"
            f"metrics: {json.dumps(metrics or {}, ensure_ascii=False)}\n"
        )

    def _normalize_factor_result(self, payload: dict[str, Any], current_spec: dict[str, Any]) -> dict[str, Any]:
        current_params = dict(current_spec.get("params", {}))
        normalized_params = self._normalize_param_changes(payload.get("param_adjustments") or {}, current_params)
        return {
            "enabled": True,
            "source": "llm",
            "model": self.model,
            "summary": str(payload.get("summary") or "已根据策略约束生成大模型增强建议。"),
            "rationale": str(payload.get("rationale") or "基于模板、用户需求与知识召回结果完成参数与因子增强。"),
            "factor_adjustments": [str(item) for item in (payload.get("factor_adjustments") or []) if str(item).strip()],
            "param_adjustments": normalized_params,
            "risk_notes": [str(item) for item in (payload.get("risk_notes") or []) if str(item).strip()],
        }

    def _factor_fallback(self, *, template: dict[str, Any], current_spec: dict[str, Any], query: str, performance_goal: str | None) -> dict[str, Any]:
        params = dict(current_spec.get("params", {}))
        factor_adjustments = ["保留成交量过滤", "保留回撤约束", "强化持仓周期控制"]
        param_adjustments: dict[str, float | int] = {}

        if template.get("id") == "moving_average":
            if "min_turnover_rate" in params:
                param_adjustments["min_turnover_rate"] = max(float(params["min_turnover_rate"]), 0.8)
            if "max_holding_days" in params:
                param_adjustments["max_holding_days"] = min(int(params["max_holding_days"]), 15)
            factor_adjustments.append("强化均线与流动性联动过滤")
        elif template.get("id") in {"momentum", "fama_french"}:
            factor_adjustments.append("强化行业景气与流动性过滤")
        elif template.get("id") == "bollinger":
            factor_adjustments.append("增强波动率噪声过滤")

        if "AI" in query.upper():
            factor_adjustments.append("结合AI板块波动特征限制换手冲击")
        if performance_goal:
            factor_adjustments.append(f"围绕{performance_goal}执行稳健性调整")

        return {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "summary": "当前大模型不可用或输出未能解析为有效结构，已回退为规则增强版因子调整。",
            "rationale": "系统根据策略模板、风险控制参数与用户约束执行启发式参数修正。",
            "factor_adjustments": list(dict.fromkeys(factor_adjustments)),
            "param_adjustments": param_adjustments,
            "risk_notes": [
                "当前为规则增强结果，后续可通过更严格的结构化输出约束提升模型节点成功率。",
                "正式论文实验中应固定样本区间与基准，避免多轮人工试参带来的偏差。",
            ],
        }

    def _risk_fallback(
        self,
        *,
        query: str,
        template: dict[str, Any],
        performance_goal: str | None,
        stock_pool: list[str],
    ) -> dict[str, Any]:
        params = dict(template.get("default_params", {}))
        overrides: dict[str, float | int] = {}
        if "max_single_weight" in params:
            overrides["max_single_weight"] = min(float(params["max_single_weight"]), 0.12 if stock_pool else 0.15)
        if "rebalance_interval" in params:
            overrides["rebalance_interval"] = max(int(params["rebalance_interval"]), 5)
        if "max_positions" in params and len(stock_pool) >= 5:
            overrides["max_positions"] = min(int(params["max_positions"]), len(stock_pool))
        return {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "summary": "当前未启用大模型风险分析，已按启发式规则补充回撤、集中度和换手约束。",
            "guardrails": [
                "限制单票权重，避免主题研究池过度集中。",
                "控制调仓频率，防止AI板块高波动带来交易成本放大。",
                "回测评审优先关注超额收益、回撤和夏普是否同步改善。",
            ],
            "param_overrides": overrides,
            "review_focus": [
                "是否显著跑赢AI板块等权基准",
                "是否出现高换手低收益",
                "样本区间是否存在明显阶段偏差",
            ],
            "risk_flags": [
                f"主题股票池规模: {len(stock_pool)}",
                f"绩效目标: {performance_goal or '未指定'}",
                f"策略模板: {template.get('name', '未知策略')}",
            ],
        }

    def _review_fallback(
        self,
        *,
        metrics: dict[str, Any] | None,
        risk_assessment: dict[str, Any] | None,
        optimization_round: int,
        max_rounds: int,
    ) -> dict[str, Any]:
        metrics = metrics or {}
        excess = float(metrics.get("excess_return_rate", 0.0))
        drawdown = float(metrics.get("max_drawdown", 0.0))
        sharpe = float(metrics.get("sharpe_ratio", 0.0))
        score = 55
        if excess > 0:
            score += 18
        if sharpe > 0.8:
            score += 12
        if drawdown < 12:
            score += 10
        if drawdown > 18:
            score -= 15
        if excess < 0:
            score -= 10

        need_optimize = excess < 0 or sharpe < 0.5 or drawdown > 18
        if need_optimize and optimization_round < max_rounds:
            decision = "optimize"
        elif need_optimize and optimization_round >= max_rounds:
            decision = "stop"
        else:
            decision = "accept"
        return {
            "enabled": False,
            "source": "fallback",
            "model": None,
            "decision": decision,
            "score": max(0, min(int(score), 100)),
            "summary": "系统已按收益、超额、回撤和夏普执行规则评审。",
            "strengths": [
                "回测流程已闭环执行",
                "可以对比AI板块等权基准",
            ],
            "weaknesses": [
                item
                for item, flag in [
                    ("超额收益仍需提升", excess < 0),
                    ("回撤控制仍需加强", drawdown > 18),
                    ("收益风险比仍需改善", sharpe < 0.5),
                ]
                if flag
            ],
            "next_actions": (risk_assessment or {}).get("review_focus") or ["继续检查参数稳健性和样本区间敏感性"],
            "current_round": optimization_round,
        }

    def _normalize_param_changes(self, payload: dict[str, Any], current_params: dict[str, Any]) -> dict[str, float | int]:
        normalized_params: dict[str, float | int] = {}
        for key, value in payload.items():
            if key not in current_params:
                continue
            current_value = current_params[key]
            coerced = self._coerce_param(current_value, value)
            if coerced is not None and coerced != current_value:
                normalized_params[key] = coerced
        return normalized_params

    @staticmethod
    def _coerce_param(current_value: Any, suggested_value: Any) -> float | int | None:
        if isinstance(current_value, bool):
            return None
        if isinstance(current_value, int):
            try:
                return int(round(float(suggested_value)))
            except (TypeError, ValueError):
                return None
        if isinstance(current_value, float):
            try:
                return round(float(suggested_value), 4)
            except (TypeError, ValueError):
                return None
        return None


research_llm = DeepSeekResearchAssistant()
