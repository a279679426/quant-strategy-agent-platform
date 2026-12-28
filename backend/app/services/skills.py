from __future__ import annotations

import re


def extract_strategy_id(query: str, available: list[dict], preferred: str | None = None) -> dict:
    if preferred:
        for template in available:
            if template["id"] == preferred:
                return template
    query_lower = query.lower()
    name_map = {
        "均线": "moving_average",
        "boll": "bollinger",
        "布林": "bollinger",
        "四价": "four_price",
        "小市值": "small_cap",
        "动量": "momentum",
        "fama": "fama_french",
        "多因子": "fama_french",
    }
    for key, strategy_id in name_map.items():
        if key in query_lower:
            for template in available:
                if template["id"] == strategy_id:
                    return template
    return available[0]


def extract_numbers(query: str) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", query)]


def _extract_percent(query: str, keyword: str, default: float) -> float:
    pattern = rf"{keyword}[^\d]*(\d+(?:\.\d+)?)\s*[%％]?"
    match = re.search(pattern, query)
    if not match:
        return default
    value = float(match.group(1))
    return value / 100 if value > 1 else value


def build_strategy_spec(template: dict, query: str, stock_pool: list[str], performance_goal: str | None) -> dict:
    params = dict(template.get("default_params", {}))
    numbers = extract_numbers(query)
    if template["id"] == "moving_average" and len(numbers) >= 2:
        params["short_window"] = int(numbers[0])
        params["long_window"] = int(numbers[1])
    elif template["id"] == "bollinger" and len(numbers) >= 2:
        params["window"] = int(numbers[0])
        params["num_std"] = float(numbers[1])
    elif template["id"] == "four_price" and numbers:
        params["lookback_window"] = max(int(numbers[0]), 10)
    elif template["id"] in {"small_cap", "momentum", "fama_french"} and numbers:
        params["top_n"] = max(int(numbers[0]), 3)

    if "调仓" in query:
        rebalance_match = re.search(r"调仓[^\d]*(\d+)\s*天", query)
        if rebalance_match:
            params["rebalance_interval"] = max(int(rebalance_match.group(1)), 1)
    if "持仓" in query:
        holding_match = re.search(r"持仓[^\d]*(\d+)\s*天", query)
        if holding_match:
            params["max_holding_days"] = max(int(holding_match.group(1)), 1)
    if "止损" in query:
        params["stop_loss"] = _extract_percent(query, "止损", float(params.get("stop_loss", 0.08)))
    if "止盈" in query:
        params["take_profit"] = _extract_percent(query, "止盈", float(params.get("take_profit", 0.18)))
    if "权重" in query:
        params["max_single_weight"] = _extract_percent(query, "权重", float(params.get("max_single_weight", 0.15)))
    if "换手" in query:
        turnover_match = re.search(r"换手[^\d]*(\d+(?:\.\d+)?)", query)
        if turnover_match:
            params["min_turnover_rate"] = float(turnover_match.group(1))

    factors = list(template.get("factor_hints", []))
    if "成交量" in query:
        factors.append("成交量过滤")
    if "回撤" in query:
        factors.append("回撤约束")
    if "AI" in query.upper():
        factors.append("AI板块股票池")
    if "止损" in query or "止盈" in query:
        factors.append("风险约束")
    if "换手" in query:
        factors.append("流动性约束")
    if performance_goal:
        factors.append(f"绩效目标:{performance_goal}")

    summary = f"基于{template['name']}构建策略骨架，并结合用户约束进行因子与参数增强。"
    return {
        "strategy_id": template["id"],
        "strategy_name": template["name"],
        "category": template["category"],
        "summary": summary,
        "factors": list(dict.fromkeys(factors)),
        "params": params,
        "stock_pool": stock_pool,
    }


def generate_strategy_code(spec: dict) -> str:
    params = spec["params"]
    param_lines = ",\n        ".join(f'"{k}": {repr(v)}' for k, v in params.items())
    factor_lines = "\n".join(f"# - {factor}" for factor in spec["factors"])
    return f'''"""
{spec["strategy_name"]} - 自动生成的研究策略骨架
"""

STRATEGY_SPEC = {{
    "strategy_id": "{spec["strategy_id"]}",
    "strategy_name": "{spec["strategy_name"]}",
    "category": "{spec["category"]}",
    "params": {{
        {param_lines}
    }}
}}

# 因子提示
{factor_lines}

def build_signal(dataframe):
    """
    该函数展示策略代码骨架，真实研究环境中可替换为 backtrader 或 pandas 版本实现。
    """
    return dataframe
'''


def build_clarification_questions(query: str, stock_pool: list[str], performance_goal: str | None) -> list[str]:
    questions: list[str] = []
    if not stock_pool:
        questions.append("是否需要限定股票池，例如 AI 板块、光模块或算力链公司？")
    if performance_goal is None:
        questions.append("当前更关注收益率、回撤还是夏普比率？")
    if "回测" not in query and "历史" not in query:
        questions.append("是否需要直接发起历史回测实验？")
    return questions
