#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT/frontend"

source /Users/root1/miniconda3/etc/profile.d/conda.sh
conda activate quant-strategy-agent
export PATH="$CONDA_PREFIX/bin:$PATH"

if ! command -v pnpm >/dev/null 2>&1; then
  echo "pnpm is not available in the quant-strategy-agent conda environment."
  echo "Please run: bash scripts/bootstrap_conda.sh"
  exit 1
fi

if [ ! -d "node_modules" ]; then
  pnpm install
fi

if [ ! -d ".next" ]; then
  pnpm build
fi

pnpm start --port 8301
