#!/bin/bash
# run_scheduler.sh — start the BuildMC AI 24/7 scheduler as a background service.
# For a one-shot manual run: bash run_scheduler.sh
# For systemd: see buildmc-ai-scheduler.service

cd "$(dirname "$0")"
source .venv/bin/activate

# gfx1032 is not officially supported by ROCm, but gfx1030 works with the override.
export HSA_OVERRIDE_GFX_VERSION=10.3.0

# Optional: help with VRAM fragmentation on 8 GB cards.
# export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True

# Log rotation: write to data/logs/scheduler.log
mkdir -p data/logs
exec python -c "from buildmc_ai.scheduler.main import main; main()" >> data/logs/scheduler.log 2>&1
