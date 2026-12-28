# 企业级架构说明

本项目面向 A 股 AI 板块量化策略研发流程，构建企业级 AI 架构与执行系统。其核心目标是把需求理解、知识增强、策略生成、回测实验、优化建议和研发留痕整合在统一编排框架下，并通过 `LangGraph`、`Backtrader`、多源市场数据中心与实验留档机制实现机构研发链路所需的标准化流程、指标回传与结果审计。

## 系统结构总图（含技术栈）

```mermaid
flowchart TB
    U["用户层\n量化研究员 / AI 架构师 / 策略分析师"]

    subgraph F["接入与展示层"]
        F1["Web 工作台\nNext.js 15 + React 19 + TypeScript"]
        F2["结果展示\n指标卡片 / 净值曲线 / 报告摘要 / 调用记录"]
    end

    subgraph G["网关与服务层"]
        G1["API 服务\nFastAPI + Pydantic"]
        G2["跨域与配置\n.env + pydantic-settings"]
        G3["统一响应对象\nREST JSON API"]
    end

    subgraph O["编排与智能体层"]
        O1["CoordinatorAgent\n任务编排 / 路由 / 执行顺序控制"]
        O2["IntentAgent\n需求理解 / 约束提取"]
        O3["RetrievalAgent\n知识召回 / 模板匹配"]
        O4["CodeGenAgent\n策略规格生成 / 代码骨架输出"]
        O5["BacktestAgent\n回测触发 / 指标提取"]
        O6["OptimizeAgent\n参数扰动 / 候选排序"]
        O7["ReportAgent\n报告生成 / 研发留痕"]
    end

    subgraph C["能力与运行时层"]
        C1["Orchestrator\nPython Service Orchestration"]
        C2["Skills\n规则节点 + Tool 调用 + Prompt 组合"]
        C3["MCP Registry\n工具注册抽象层"]
        C4["Model Adapter\nDeepSeek / 企业私有模型 / OpenAI 兼容接口"]
    end

    subgraph K["知识与检索层"]
        K1["策略模板库\nYAML"]
        K2["知识语料库\nJSON"]
        K3["向量化检索\nscikit-learn TF-IDF + 可扩展向量库接口"]
        K4["上下文拼装\n用户需求 + 模板 + 检索结果"]
    end

    subgraph B["回测与评估层"]
        B1["Backtest Engine\nBacktrader"]
        B2["策略集合\n双均线 / 布林带 / 四价 / 小市值 / 动量 / 简化多因子"]
        B3["绩效指标\n收益率 / 超额收益 / 最大回撤 / 夏普 / 胜率 / 盈亏比"]
        B4["风险约束\n止损 / 止盈 / 单票权重 / 换手过滤 / 持仓天数"]
    end

    subgraph D["数据层"]
        D1["市场数据中心\nEastmoney Direct / AkShare / Cache / Synthetic DR"]
        D2["股票池与元数据\nAI 板块样本股"]
        D3["数据扩展源\nTushare / Wind / 企业数据库 / 本地 CSV"]
    end

    subgraph M["工程与运行环境"]
        M1["Python 环境\nconda: quant-strategy-agent"]
        M2["前端工具链\nNode.js 20 + pnpm"]
        M3["启动方式\nbash scripts/run_backend.sh\nbash scripts/run_frontend.sh"]
    end

    U --> F1
    F1 --> F2
    F1 --> G1
    G1 --> G2
    G1 --> G3
    G1 --> C1
    C1 --> O1
    O1 --> O2
    O1 --> O3
    O1 --> O4
    O1 --> O5
    O1 --> O6
    O1 --> O7
    O2 --> C2
    O3 --> K3
    O4 --> C2
    O5 --> B1
    O6 --> B1
    O7 --> F2
    C1 --> C3
    C1 --> C4
    K1 --> K3
    K2 --> K3
    K3 --> K4
    K4 --> C1
    D1 --> B1
    D2 --> D1
    D3 -.扩展接入.-> D1
    B1 --> B2
    B1 --> B3
    B3 --> B4
    M1 --> G1
    M1 --> C1
    M2 --> F1
    M3 --> G1
    M3 --> F1
```

## 五大中心

```mermaid
flowchart TB
    U["量化研究员"] --> A["研究接入与协作中心"]
    A --> B["策略智能体编排中心"]
    B --> C["策略知识与检索中心"]
    B --> D["回测实验与评估中心"]
    B --> E["治理与观测中心"]
    C --> B
    D --> B
    E --> B
    D --> F["策略报告 / 图表 / 优化建议"]
```

## 技术栈与基础设施映射

```mermaid
flowchart LR
    subgraph Data["数据与知识源"]
        D1["通用策略模板 YAML"]
        D2["策略知识语料 JSON"]
        D3["市场数据中心\nEastmoney Direct / AkShare / Cache / Synthetic DR"]
        D4["扩展数据源\nWind / Tushare / 本地 CSV / 企业库"]
    end

    subgraph AI["智能体与模型层"]
        A1["CoordinatorAgent"]
        A2["Intent / Retrieval / CodeGen / Backtest / Optimize / Report Agents"]
        A3["DeepSeek / 企业私有模型 / OpenAI 兼容模型"]
    end

    subgraph Runtime["运行时与服务层"]
        R1["FastAPI Orchestrator"]
        R2["RAG 检索服务"]
        R3["Skills / MCP Registry"]
        R4["Backtest Engine"]
    end

    subgraph App["应用与展示层"]
        U1["Next.js 企业工作台"]
        U2["研究报告 / 指标看板 / 审计留痕"]
    end

    Data --> Runtime
    Runtime --> AI
    AI --> Runtime
    Runtime --> App
```

## 模块与技术栈对应关系

1. 前端展示层：`Next.js 15`、`React 19`、`TypeScript`、原生 `SVG` 图表。
2. 后端接口层：`FastAPI`、`Pydantic`、`pydantic-settings`。
3. 智能体编排层：`LangGraph` + Python 服务编排，以多 Agent 角色组织执行链路。
4. Skills 层：规则节点、Tool 调用和 Prompt 组合共同构成执行能力层。
5. 模型适配层：`DeepSeek` 接口配置已纳入系统，并兼容企业私有模型和 OpenAI 风格接口。
6. RAG 检索层：`scikit-learn` 的 `TF-IDF Vectorizer`，并提供标准向量检索扩展接口。
7. 回测引擎层：`Backtrader` 负责多标的策略执行、组合调仓、风险约束与净值计算。
8. 数据层：`YAML`、`JSON`、基本面特征文件、`Eastmoney Direct / AkShare / Cache / Synthetic DR` 市场数据中心。
9. 实验治理层：本地实验留档、最近实验查询、研究报告沉淀。
10. 环境与部署层：`conda` 独立环境、`Node.js 20`、`pnpm`、Bash 启动脚本。

## 当前实现边界

1. 系统当前定位于量化策略研发平台，而非交易柜台或订单执行柜台。
2. 已实现重点包括 AI 架构、LangGraph 编排、知识增强、Backtrader 回测验证和研究报告闭环。
3. 数据层已支持真实数据接口、缓存数据和容灾数据三种模式，并优先尝试真实市场数据接入。
4. 在继续扩展时，可进一步补充成交回报、订单路由、风控审批和实盘执行接口。

## LangGraph 企业级执行拓扑

```mermaid
flowchart LR
    U["用户 / 研究员"] --> FE["研究工作台<br/>Next.js"]
    FE --> API["API 网关<br/>FastAPI"]

    subgraph LG["LangGraph 执行平面"]
        COORD["Coordinator<br/>StateGraph / InMemorySaver"]
        INTENT["IntentAgent<br/>需求拆解 / Query 重写 / 模板选择"]
        RET["RetrievalAgent<br/>多路检索 / 证据汇总"]
        UNIV["UniverseAgent<br/>股票池构建 / 基准选择"]
        RISK["RiskAgent<br/>风险约束 / 评审关注点"]
        SPEC["SpecAgent<br/>策略规格生成 / 因子装配"]
        CODE["CodeGenAgent<br/>策略代码生成"]
        BT["BacktestAgent<br/>Backtrader 回测执行"]
        REVIEW["EvaluatorAgent<br/>策略评审 / 去留决策"]
        OPT["OptimizeAgent<br/>参数提议 / 候选生成"]
        FOUT["candidate_backtest fan-out<br/>Send 并行候选回测"]
        SEL["SelectionAgent<br/>候选汇总 / 参数选择"]
        REP["ReportAgent<br/>报告生成 / 解释输出"]
        FIN["FinalizeAgent<br/>实验归档 / 审计留痕"]

        COORD --> INTENT
        INTENT --> RET
        INTENT --> UNIV
        INTENT --> RISK
        RET --> SPEC
        UNIV --> SPEC
        RISK --> SPEC
        SPEC --> CODE --> BT --> REVIEW
        REVIEW -->|继续优化| OPT --> FOUT --> SEL --> BT
        REVIEW -->|通过或停止| REP --> FIN
        SPEC -.无需回测.-> REP
    end

    subgraph KC["知识与上下文平面"]
        CATALOG["策略模板库<br/>YAML Catalog"]
        KB["知识库 / RAG<br/>JSON + TF-IDF"]
        MEM["会话状态 / 线程上下文<br/>LangGraph State"]
    end

    subgraph MS["模型与工具平面"]
        LLM["模型网关<br/>DeepSeek / OpenAI Compatible"]
        SKILL["Skills<br/>规则能力 / Prompt 组装"]
        MCP["MCP / Tools<br/>外部工具接入"]
    end

    subgraph BE["回测与评估平面"]
        DATA["市场数据中心<br/>Eastmoney / AkShare / Cache"]
        POOL["A 股 AI 板块股票池"]
        BM["基准生成<br/>AI_POOL 等权基准"]
        ENGINE["Backtrader Engine"]
        EVAL["绩效评估<br/>收益 / 回撤 / 夏普 / 超额"]
    end

    subgraph GOV["治理与留痕平面"]
        EXP["实验仓库<br/>Experiment Store"]
        OBS["调用记录 / 指标观测"]
        AUDIT["报告与审计留痕"]
    end

    API --> COORD

    INTENT --> LLM
    INTENT --> MEM
    RET --> KB
    RET --> LLM
    RET --> MEM
    UNIV --> KB
    UNIV --> LLM
    RISK --> LLM
    RISK --> SKILL
    SPEC --> CATALOG
    SPEC --> SKILL
    SPEC --> LLM
    SPEC --> MCP
    CODE --> LLM
    CODE --> SKILL
    BT --> DATA
    DATA --> POOL
    DATA --> BM
    BT --> ENGINE
    ENGINE --> EVAL
    REVIEW --> LLM
    REVIEW --> EVAL
    OPT --> LLM
    OPT --> EVAL
    REP --> LLM
    REP --> KB
    FIN --> EXP
    FIN --> OBS
    FIN --> AUDIT
```

## LangGraph 节点与实现映射

1. `Coordinator`：由 `StateGraph + InMemorySaver` 负责状态传递、条件分支和线程级执行控制。
2. `IntentAgent`：执行需求理解、任务分类、问题改写和策略模板路由。
3. `RetrievalAgent`：并行召回模板经验、因子知识和研发规则，形成证据摘要。
4. `UniverseAgent`：围绕 A 股 AI 板块样本池构建研究股票池，并选择 `AI_POOL` 等权基准。
5. `RiskAgent`：生成研究风控约束、参数覆盖建议和评审关注点。
6. `SpecAgent`：汇总并行上下文，生成策略规格、补全因子与参数。
7. `CodeGenAgent`：根据规格生成可执行策略代码，作为后续回测输入。
8. `BacktestAgent`：调用 `Backtrader` 和市场数据中心，生成净值曲线与绩效指标。
9. `EvaluatorAgent`：对当前回测进行去留评审，决定报告输出还是继续优化。
10. `OptimizeAgent`：基于评审意见输出参数候选、比较结果并回流到下一轮回测。
11. `ReportAgent`：汇总需求、证据、策略、指标和优化结果，生成最终研究报告。
12. `FinalizeAgent`：完成实验记录保存、调用日志汇总与审计留痕。

## 十层能力映射

1. 接入层：Next.js 工作台负责需求录入、会话交互与结果展示。
2. 理解与路由层：IntentAgent 识别任务类型、策略方向与约束条件。
3. 规划层：CoordinatorAgent 负责任务拆解、链路编排与执行顺序控制。
4. 能力层：StrategySpec、Retrieval、CodeGen、Backtest、Optimize、Report 等 Agents 组成能力集。
5. 上下文与记忆层：策略模板、知识语料、用户输入和实验结果共同构成上下文。
6. 模型层：DeepSeek 接口已纳入系统配置，并与规则技能共同参与研发链路。
7. 执行控制层：Orchestrator 负责重试边界、回测触发、候选参数生成和结果汇总。
8. 存储与检索层：YAML/JSON 知识源、基本面特征文件、向量检索与多源市场数据共同支撑实验。
9. 观测评估层：回测指标、调用记录、计划步骤、报告摘要构成研发观测信息。
10. 安全与权限层：当前以接口边界和工具白名单为主，并支持继续扩展审计与权限体系。
