#!/bin/zsh
set -euo pipefail

PROJECT_ROOT="${0:A:h:h}"
PYTHON="/Users/root1/miniconda3/envs/quant-strategy-agent/bin/python"
OUTPUT_DIR="$PROJECT_ROOT/docs/hs300-formal-experiments"
LOG_FILE="$OUTPUT_DIR/background.log"
PID_FILE="$OUTPUT_DIR/background.pid"

mkdir -p "$OUTPUT_DIR"
cd "$PROJECT_ROOT"

if [[ -f "$PID_FILE" ]]; then
  existing_pid="$(cat "$PID_FILE")"
  if kill -0 "$existing_pid" 2>/dev/null; then
    echo "experiment pipeline is already running: pid=$existing_pid"
    exit 0
  fi
fi

nohup zsh -lc "
  set -e
  cd '$PROJECT_ROOT'
  '$PYTHON' scripts/run_robust_ablation_experiment.py
  '$PYTHON' scripts/run_positive_portfolio_experiment.py
  '$PYTHON' scripts/generate_hs300_experiment_figures.py
  '$PYTHON' scripts/experiment_status.py
" >>"$LOG_FILE" 2>&1 &

pid=$!
echo "$pid" >"$PID_FILE"
echo "started: pid=$pid"
echo "log: $LOG_FILE"
