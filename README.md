# 量化策略研究平台

**简体中文** · [English](README.en.md) · [项目详情](https://a279679426.github.io/quant-strategy-agent-platform.html)

## 怎么追溯一次量化回测用了哪份数据和参数？

把策略需求、候选方案、回测和实验记录放在同一条研究流程里，便于追查一次结果用了哪份数据和参数。

```mermaid
flowchart LR
  A["研究目标"] --> B["策略候选"] --> C["历史或合成数据"] --> D["回测"] --> E["实验记录"]
```

## 快速开始

在 Conda 环境中启动 Python 后端。以下命令避开脚本里与原开发机绑定的 Conda 路径。

```sh
conda env create -f environment.yml
conda activate quant-strategy-agent
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8300
```

在另一个终端激活同一环境，从仓库根目录进入 frontend，执行 `pnpm install` 和 `pnpm dev`。先固定一个策略和时间区间，再改变一项参数比较结果。

## 使用说明

Python 3.13 已通过 backend 目录的语法编译检查。没有启动策略服务或执行回测。

使用前检查行情来源、模型配置和缓存状态。合成数据只用于流程验证，真实样本和合成样本的结果应分开报告。

## 相关文件

[environment.yml](environment.yml) · [backend/app/services/orchestrator.py](backend/app/services/orchestrator.py) · [backend/app/services/backtest.py](backend/app/services/backtest.py) · [backend/tests](backend/tests)
