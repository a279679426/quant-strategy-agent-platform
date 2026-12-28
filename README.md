# 量化策略 Agent 平台 / quant-strategy-agent-platform

简体中文 · [English](README.en.md)

**将策略研究、回测与多步骤 Agent 流程组成一套实验平台。**

Research platform for agent-assisted quantitative strategy workflows.

适用于软件架构与量化研究复现，数据和运行环境需要另配。

## 项目入口

[environment.yml](environment.yml)

## 当前范围

源码快照包含核心服务与架构说明。

---

<!-- catalog-intro-end -->
## 量化策略研发辅助系统

这是一个面向 A 股 AI 板块量化策略研发流程的企业级 AI 系统。项目以通用量化策略模板为骨架，以 `LangGraph` 多智能体编排、RAG、向量检索、Skills、MCP 工具接入、`Backtrader` 回测引擎和多源市场数据中心为核心，支持从策略需求理解到回测验证、优化建议、实验留档和报告生成的完整闭环。

## 目录结构

```text
quant-strategy-agent-platform/
├── environment.yml
├── README.md
├── docs/
│   ├── architecture.md
│   └── old-node-mapping.md
├── scripts/
│   ├── bootstrap_conda.sh
│   ├── run_backend.sh
│   └── run_frontend.sh
├── backend/
│   ├── .env.example
│   ├── app/
│   └── data/
└── frontend/
    ├── package.json
    └── app/
```

## 核心能力

1. 多轮需求澄清与任务拆解
2. LangGraph 多智能体协同调度
3. 通用策略模板增强
4. RAG 与向量检索
5. Skills / Tools / MCP 统一编排
6. Backtrader 机构级回测执行
7. 风控约束、参数优化、报告生成与研发留痕

## 启动方式

### 1. 创建 Conda 环境与前端工具链

```bash
bash scripts/bootstrap_conda.sh
```

### 2. 启动后端

```bash
bash scripts/run_backend.sh
```

### 3. 启动前端

```bash
bash scripts/run_frontend.sh
```

该脚本会在 `conda` 环境中检查依赖并以生产模式启动 Next.js 服务。

## 说明

1. 后端 Python 依赖与前端 Node.js / pnpm 工具链全部隔离在独立 `conda` 环境中。
2. 启动脚本会先激活 `quant-strategy-agent`，避免污染初始环境。
3. 系统支持 `Eastmoney Direct / AkShare / Cache / Synthetic DR` 多源市场数据模式，优先走真实数据与缓存数据中心。
