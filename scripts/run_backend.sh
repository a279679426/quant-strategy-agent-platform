#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT/backend"

source /Users/root1/miniconda3/etc/profile.d/conda.sh
conda activate quant-strategy-agent

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
fi

python -m uvicorn app.main:app --host 127.0.0.1 --port 8300
