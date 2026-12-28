from __future__ import annotations

import json
import os
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[1] / "backend"
os.chdir(BACKEND_ROOT)
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import settings  # noqa: E402
from app.services.llm import research_llm  # noqa: E402


def main() -> None:
    print("model", settings.deepseek_model)
    print("base_url", settings.deepseek_base_url)
    print("available", research_llm.is_available())
    result = research_llm.analyze_intent(
        query="请基于A股AI板块做双均线策略研究，控制最大回撤并输出回测报告",
        available_templates=[
            {"id": "moving_average", "name": "双均线策略"},
            {"id": "momentum", "name": "动量策略"},
            {"id": "fama_french", "name": "简化多因子策略"},
        ],
        preferred_template="moving_average",
        stock_pool=["300308", "300502", "300394"],
        performance_goal="控制最大回撤，兼顾收益和夏普比率",
    )
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in ["enabled", "source", "model", "selected_template_id", "summary"]
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
