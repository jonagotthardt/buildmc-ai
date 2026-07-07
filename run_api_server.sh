#!/bin/bash
# run_api_server.sh — start the BuildMC AI HTTP API server on port 8787.

cd "$(dirname "$0")"
source .venv/bin/activate

mkdir -p data/logs
export PYTHONUNBUFFERED=1
exec python -m buildmc_ai.api.server
