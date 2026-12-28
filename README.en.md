# Quantitative Strategy Research Platform

[简体中文](README.md) · **English** · [Project details](https://a279679426.github.io/en/quant-strategy-agent-platform.html)

## How can I reproduce a strategy backtest from its data and parameter history?

Connect a strategy brief to its candidates, backtests and experiment records. Trace a result back to the data and parameters that produced it.

```mermaid
flowchart LR
  A["Brief"] --> B["Strategy candidates"] --> C["Market data"] --> D["Backtest"] --> E["Experiment log"]
```

## Quick start

Start the Python backend in Conda. These commands avoid the machine-specific Conda paths in the launcher scripts.

```sh
conda env create -f environment.yml
conda activate quant-strategy-agent
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 8300
```

Activate the same environment in another terminal. From the repository root enter frontend, run `pnpm install` and `pnpm dev`. Hold the strategy and date range fixed while changing one parameter.

## Usage notes

Python 3.13 compiled the backend sources. No strategy service or backtest was run.

Check the market data source, model settings and cache first. Use synthetic data to test the pipeline and report synthetic and observed results separately.

## Files and resources

[environment.yml](environment.yml) · [backend/app/services/orchestrator.py](backend/app/services/orchestrator.py) · [backend/app/services/backtest.py](backend/app/services/backtest.py) · [backend/tests](backend/tests)
