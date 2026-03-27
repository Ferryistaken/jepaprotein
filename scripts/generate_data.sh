#!/bin/bash
# Generate MD training data for BioLeWM.
#
# Quick first pass: 5 temps × 3 runs × 5ns implicit solvent (~70 min)
# Full dataset:     5 temps × 10 runs × 100ns explicit solvent (~6 days)
#
# Usage:
#   bash scripts/generate_data.sh          # quick implicit solvent
#   bash scripts/generate_data.sh full     # full explicit solvent

set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-quick}" = "full" ]; then
    echo "=== Full dataset: 5 temps × 10 runs × 100ns explicit ==="
    PYTHONPATH=. uv run python -m src.data.simulate \
        data.simulation.implicit_solvent=false \
        data.simulation.production_ns=100.0 \
        data.simulation.runs_per_temperature=10 \
        "data.simulation.temperatures_K=[300,350,400,450,500]"
else
    echo "=== Quick dataset: 5 temps × 3 runs × 5ns implicit ==="
    PYTHONPATH=. uv run python -m src.data.simulate \
        data.simulation.implicit_solvent=true \
        data.simulation.production_ns=5.0 \
        data.simulation.runs_per_temperature=3 \
        "data.simulation.temperatures_K=[300,350,400,450,500]"
fi

echo "=== Processing distance maps ==="
PYTHONPATH=. uv run python -m src.data.process

echo "=== Done ==="
