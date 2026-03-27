#!/bin/bash
# Continuously generate MD simulation data until stopped.
# Generates 10ns implicit solvent runs, 10 at a time, across 5 temperatures.
# Skips already-completed runs, so safe to restart.
#
# Usage:
#   bash scripts/generate.sh          # run in foreground
#   bash scripts/generate.sh &        # run in background
#   nohup bash scripts/generate.sh > outputs/datagen.log 2>&1 &
#
# Stop: Ctrl+C or pkill -f src.data.simulate

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/data

print_stats() {
    echo ""
    echo "=============================="
    echo "  Data Generation Stats"
    echo "  $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=============================="
    total_runs=0
    total_frames=0
    total_size=0
    for temp in 300 350 400 450 500; do
        dir="outputs/data/villin/T${temp}"
        if [ -d "$dir" ]; then
            runs=$(find "$dir" -name "ca_coords.npy" | wc -l)
            if [ "$runs" -gt 0 ]; then
                frames=$(python3 -c "
import numpy as np, os
total = 0
for r in sorted(os.listdir('$dir')):
    p = os.path.join('$dir', r, 'ca_coords.npy')
    if os.path.exists(p):
        total += np.load(p).shape[0]
print(total)
" 2>/dev/null)
                size=$(du -sh "$dir" 2>/dev/null | cut -f1)
            else
                frames=0
                size="0"
            fi
            total_runs=$((total_runs + runs))
            total_frames=$((total_frames + frames))
            printf "  T=%sK: %3d runs, %6d frames, %s\n" "$temp" "$runs" "$frames" "$size"
        else
            printf "  T=%sK:   0 runs\n" "$temp"
        fi
    done
    echo "  ---"
    total_size=$(du -sh outputs/data/villin 2>/dev/null | cut -f1 || echo "0")
    printf "  Total: %d runs, %d frames, %s\n" "$total_runs" "$total_frames" "$total_size"

    # Estimate training sub-trajectories (window=4, frame_skip=10)
    # Each run: (frames/10 - 3) sub-trajectories
    subtraj=$(python3 -c "
import numpy as np, os
total = 0
for temp in [300,350,400,450,500]:
    d = f'outputs/data/villin/T{temp}'
    if not os.path.isdir(d): continue
    for r in sorted(os.listdir(d)):
        p = os.path.join(d, r, 'ca_coords.npy')
        if os.path.exists(p):
            n = np.load(p).shape[0] // 10  # after frame_skip
            total += max(0, n - 3)          # sub_trajectory windows
print(total)
" 2>/dev/null)
    printf "  ~%d training sub-trajectories (window=4)\n" "$subtraj"
    echo "=============================="
    echo ""
}

RUNS=10
BATCH=10

trap 'echo ""; echo "Stopping..."; print_stats; exit 0' INT TERM

while true; do
    echo "=== Batch: generating up to $RUNS runs/temp × 10ns implicit ==="

    uv run python -m src.data.simulate \
        data.simulation.implicit_solvent=true \
        data.simulation.production_ns=10.0 \
        data.simulation.runs_per_temperature=$RUNS \
        "data.simulation.temperatures_K=[300,350,400,450,500]"

    echo "=== Processing features ==="
    uv run python -m src.data.process

    print_stats

    RUNS=$((RUNS + BATCH))
done
