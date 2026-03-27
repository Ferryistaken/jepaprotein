#!/usr/bin/env bash
# Download MISATO_1000 dataset from HuggingFace (chao1224/NeuralMD)
# Usage: bash scripts/download_misato_1000.sh
set -euo pipefail

BASE_URL="https://huggingface.co/datasets/chao1224/NeuralMD/resolve/main/MISATO_1000/raw"
OUT_DIR="outputs/data/misato_1000/raw"

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

echo "Downloading MISATO_1000 split files..."
curl -L -o train_MD.txt "$BASE_URL/train_MD.txt"
curl -L -o val_MD.txt   "$BASE_URL/val_MD.txt"
curl -L -o test_MD.txt  "$BASE_URL/test_MD.txt"
echo "Split files: $(wc -l < train_MD.txt) train, $(wc -l < val_MD.txt) val, $(wc -l < test_MD.txt) test"

echo ""
echo "Downloading MD.hdf5 (7.1 GB)..."
curl -L -C - -o MD.hdf5 "$BASE_URL/MD.hdf5"

echo ""
echo "Done. Files in $OUT_DIR:"
ls -lh
