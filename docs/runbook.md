# 运行与验证说明

## 一、环境准备

### Python 后端

```bash
cd /Users/root1/Desktop/中期答辩(1)/quant-strategy-agent-platform
bash scripts/bootstrap_conda.sh
```

### 前端

前端 Node.js 与 `pnpm` 由同一个 `quant-strategy-agent` `conda` 环境提供，无需依赖初始环境中的系统 Node。

## 二、启动服务

### 启动后端

```bash
cd /Users/root1/Desktop/中期答辩(1)/quant-strategy-agent-platform
bash scripts/run_backend.sh
```

后端默认地址：

- `http://127.0.0.1:8300`
- 健康检查：`http://127.0.0.1:8300/health`

### 启动前端

```bash
cd /Users/root1/Desktop/中期答辩(1)/quant-strategy-agent-platform
bash scripts/run_frontend.sh
```

前端默认地址：

- `http://127.0.0.1:8301`

说明：

- `run_frontend.sh` 会自动激活 `quant-strategy-agent`。
- 若首次启动且未构建，会先执行生产构建，再以 `next start` 方式启动。

## 三、后端验证

### 1. 查询策略模板目录

```bash
curl http://127.0.0.1:8300/api/v1/catalog/templates
```

### 2. 查询知识检索

```bash
curl -X POST http://127.0.0.1:8300/api/v1/knowledge/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"双均线 回撤 优化","top_k":3}'
```

### 3. 运行完整研发链路

```bash
curl -X POST http://127.0.0.1:8300/api/v1/research/run \
  -H 'Content-Type: application/json' \
  -d '{
    "query":"我想基于双均线策略做一个面向AI板块的研发方案，短周期5天，长周期20天，希望控制回撤并提升收益",
    "task_mode":"new_strategy",
    "performance_goal":"控制回撤并提升收益",
    "stock_pool":["300308","300502","603019","688256"],
    "data_source":"eastmoney",
    "start_date":"2024-01-01",
    "end_date":"2024-12-31",
    "benchmark_code":"000300",
    "run_backtest":true
  }'
```

## 四、系统验证重点

1. 是否返回多轮澄清问题
2. 是否完成模板识别
3. 是否完成知识检索
4. 是否生成策略规格
5. 是否输出策略代码骨架
6. 是否通过 `LangGraph` 完成多节点编排
7. 是否通过 `Backtrader` 输出回测指标
8. 是否返回数据源使用情况
9. 是否返回优化候选
10. 是否生成报告摘要
11. 是否生成实验留档 ID 并可通过 `/api/v1/experiments/recent` 查询最近实验
