#!/usr/bin/env bash
# Input ablation on SGI2016 (spatial split). ~45-60 min per run on an M5 Pro.
set -euo pipefail
EPOCHS=${EPOCHS:-24}
uv run python -W ignore scripts/train.py --name gray_dem  --channels gray,elev,slope --epochs "$EPOCHS"
uv run python -W ignore scripts/train.py --name gray      --channels gray            --epochs "$EPOCHS"
uv run python -W ignore scripts/train.py --name rgb_dem   --channels rgb,elev,slope  --epochs "$EPOCHS"
