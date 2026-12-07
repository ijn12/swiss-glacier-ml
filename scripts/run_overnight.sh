#!/usr/bin/env bash
# Input ablation (gray, rgb_dem) + evaluation of all runs. Main run gray_dem must exist.
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-24}
uv run python -W ignore scripts/train.py --name gray    --channels gray           --epochs "$EPOCHS"
uv run python -W ignore scripts/train.py --name rgb_dem --channels rgb,elev,slope --epochs "$EPOCHS"
uv run python -W ignore scripts/evaluate.py gray_dem gray rgb_dem
