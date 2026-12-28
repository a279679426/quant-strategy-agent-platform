# LangGraph 执行拓扑说明

本文档专门描述系统在一次量化研究任务中的 `LangGraph` 编排结构。它不是“10 层总体企业架构”的重复图，而是从执行平面角度说明：一个研究任务进入系统后，如何在多智能体、知识检索、策略生成、回测优化和结果留痕之间流转。

## 1. 企业版执行拓扑图

```mermaid
flowchart LR
    U["用户研究请求"] --> FE["前端工作台<br/>Query / 日期 / 股票池 / 目标收益"]
    FE --> API["统一服务入口<br/>FastAPI"]

    subgraph EXEC["LangGraph 主执行链"]
        C["Coordinator<br/>图编排 / 状态保存 / 分支控制"]
        I["IntentAgent<br/>需求拆解 / Query 重写"]
        R["RetrievalAgent<br/>知识召回 / 证据摘要"]
        U["UniverseAgent<br/>股票池构建 / 基准选择"]
        K["RiskAgent<br/>风险约束 / 评审关注点"]
        S["SpecAgent<br/>策略规格生成 / 因子装配"]
        G["CodeGenAgent<br/>代码生成 / JSON 参数输出"]
        B["BacktestAgent<br/>Backtrader 回测"]
        V["EvaluatorAgent<br/>收益-风险评审 / 去留决策"]
        O["OptimizeAgent<br/>参数提议 / 候选生成"]
        FOUT["candidate_backtest fan-out<br/>Send 并行候选回测"]
        SEL["SelectionAgent<br/>候选汇总 / 最优参数选择"]
        P["ReportAgent<br/>报告生成 / 结果解释"]
        F["FinalizeAgent<br/>实验归档 / 会话总结"]

        C --> I
        I --> R
        I --> U
        I --> K
        R --> S
        U --> S
        K --> S
        S --> G --> B --> V
        V -->|继续优化| O --> FOUT --> SEL --> B
        V -->|通过/停止| P --> F
        S -.关闭回测时直达.-> P
    end

    subgraph SUPPORT["支撑服务"]
        M["模型服务<br/>DeepSeek"]
        K["知识检索<br/>YAML / JSON / TF-IDF"]
        T["Skills / MCP Tools"]
        X["实验仓库<br/>Experiment Store"]
        H["线程状态<br/>LangGraph State"]
    end

    subgraph EVAL["回测评估域"]
        D["市场数据中心<br/>Eastmoney / AkShare / Cache"]
        A["A 股 AI 板块股票池"]
        Q["AI_POOL 等权基准"]
        E["绩效评估<br/>收益 / 回撤 / 夏普 / 超额"]
    end

    API --> C
    I --> M
    I --> H
    R --> K
    R --> M
    U --> M
    K --> M
    K --> T
    S --> K
    S --> M
    S --> T
    G --> M
    G --> T
    B --> D
    D --> A
    D --> Q
    B --> E
    V --> M
    V --> E
    O --> M
    O --> E
    P --> M
    P --> K
    F --> X
```

## 2. 为什么这样画

原始代码里的主链曾经接近顺序工作流，但企业场景里老师更关心的不是“有没有箭头”，而是下面四件事是否表达清楚：

1. 谁在编排：由 `Coordinator + StateGraph` 控制任务状态与节点流转。
2. 谁在并行：检索、股票池和风控并行收集上下文，而不是串行等待。
3. 谁在支撑：模型、知识库、工具、实验仓库并不是单独节点，而是所有智能体共享的能力底座。
4. 谁在闭环：评审节点决定继续优化还是停止输出；优化阶段再通过 `Send fan-out` 并行评估多组候选参数，形成真实的研究闭环。

所以这张图采用“并行上下文收集 + 回测评审闭环 + 支撑平面”的结构，看起来就不像单纯脚本流程，而更像企业系统拓扑。

## 3. 和当前代码的对应关系

1. `Coordinator` 对应 `StateGraph` 与 `InMemorySaver`。
2. `IntentAgent` 对应 `_intent_node`。
3. `RetrievalAgent` 对应 `_retrieve_node`。
4. `UniverseAgent` 对应 `_universe_node`。
5. `RiskAgent` 对应 `_risk_node`。
6. `SpecAgent` 对应 `_spec_node`。
7. `CodeGenAgent` 对应 `_codegen_node`。
8. `BacktestAgent` 对应 `_backtest_node`。
9. `EvaluatorAgent` 对应 `_review_node`。
10. `OptimizeAgent` 对应 `_optimize_node`。
11. `ReportAgent` 对应 `_report_node`。
12. `FinalizeAgent` 对应 `_finalize_node`。

## 4. 答辩时建议说法

“我这里没有把 LangGraph 拓扑画成单条流水线，而是把它表达成企业执行平面。中间不是简单串行链，而是先并行完成检索、股票池和风控，再进入策略规格、回测、评审和优化回流。这样老师既能看到真实落地的执行图，也能看到工程化的协同与闭环能力。”
