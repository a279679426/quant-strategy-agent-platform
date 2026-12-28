#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

conda env create -f environment.yml || conda env update -f environment.yml --prune
source /Users/root1/miniconda3/etc/profile.d/conda.sh
conda activate quant-strategy-agent
export PATH="$CONDA_PREFIX/bin:$PATH"

echo "Conda environment ready: quant-strategy-agent"
