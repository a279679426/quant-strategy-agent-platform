from __future__ import annotations


class MCPRegistry:
    def __init__(self):
        self.tools: dict[str, str] = {
            "knowledge.search": "检索策略模板、因子知识与历史实验结果",
            "universe.select": "构建主题股票池并选择研究基准",
            "risk.assess": "生成研究风控约束与评审关注点",
            "backtest.run": "发起回测实验并返回绩效指标",
            "evaluation.review": "基于收益、回撤和夏普生成评审结论",
            "report.export": "导出报告文本与图表数据",
            "experiment.store": "保存实验配置、结果和审计留痕",
        }

    def list_tools(self) -> dict[str, str]:
        return self.tools
