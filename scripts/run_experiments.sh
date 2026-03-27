#!/bin/bash
# Run all BioLeWM experiments.
#
# Assumes data has already been generated via generate_data.sh.
# For quick dataset (3 runs/temp): uses 2 train, 1 val per temp.
#
# Usage:
#   bash scripts/run_experiments.sh          # quick (3 runs/temp data)
#   bash scripts/run_experiments.sh full     # full (10 runs/temp data)

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.

RUNS_PER_TEMP="${1:-quick}"

if [ "$RUNS_PER_TEMP" = "full" ]; then
    TRAIN_RUNS=8
    VAL_RUNS=1
    TEST_RUNS=1
    EPOCHS=50
    BATCH_SIZE=128
else
    TRAIN_RUNS=2
    VAL_RUNS=1
    TEST_RUNS=0
    EPOCHS=30
    BATCH_SIZE=32
fi

COMMON="data.dataset.train_runs_per_temp=$TRAIN_RUNS data.dataset.val_runs_per_temp=$VAL_RUNS data.dataset.test_runs_per_temp=$TEST_RUNS"

echo "=== Training LeWM ==="
uv run python -m src.train \
    experiment.name=lewm_villin \
    trainer.num_epochs=$EPOCHS \
    trainer.batch_size=$BATCH_SIZE \
    $COMMON

# Find best checkpoint
LEWM_CKPT=$(ls -t outputs/checkpoints/lewm_villin/epoch_*.npz | head -1)
echo "Best LeWM checkpoint: $LEWM_CKPT"

echo ""
echo "=== Training Autoencoder baseline ==="
uv run python -m src.train \
    experiment.name=autoencoder_villin \
    model.sigreg.lambda_weight=0.0 \
    trainer.num_epochs=$EPOCHS \
    trainer.batch_size=$BATCH_SIZE \
    $COMMON

AE_CKPT=$(ls -t outputs/checkpoints/autoencoder_villin/epoch_*.npz | head -1)
echo "Best autoencoder checkpoint: $AE_CKPT"

echo ""
echo "=== Experiment 1: Probing ==="
uv run python -m src.eval.probing +checkpoint=$LEWM_CKPT experiment.name=lewm_villin $COMMON

echo ""
echo "=== Experiment 2: Surprise ==="
uv run python -m src.eval.surprise +checkpoint=$LEWM_CKPT experiment.name=lewm_villin $COMMON

echo ""
echo "=== Experiment 3: Rollout ==="
uv run python -m src.eval.rollout +checkpoint=$LEWM_CKPT experiment.name=lewm_villin $COMMON

echo ""
echo "=== Experiment 4: Visualization ==="
uv run python -m src.eval.visualize +checkpoint=$LEWM_CKPT experiment.name=lewm_villin $COMMON

echo ""
echo "=== All experiments complete ==="
echo "View results: cd $(pwd) && uv run mlflow ui --backend-store-uri file://$(pwd)/outputs/mlruns"
