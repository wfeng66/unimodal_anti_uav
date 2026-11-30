#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-1dcnn}"
REPRESENTATION="${REPRESENTATION:-gcc-phat}"
DATA_ROOT="${DATA_ROOT:-/mnt/i/Data/Anti-UAV/MMAUD/v1}"
RESULTS_DIR="${RESULTS_DIR:-./results}"
MONTH_YEAR="$(date +%m_%Y)"
RESULTS_CSV="${RESULTS_DIR}/acoustic_${MODEL}_${REPRESENTATION}_mavic3_${MONTH_YEAR}.csv"
VALIDATION_SEQUENCES=(Avata M300 Mavic2 Pham4)

mkdir -p "$RESULTS_DIR"

for validation_sequence in "${VALIDATION_SEQUENCES[@]}"; do
    echo "Acoustic cross-validation fold: validation=${validation_sequence}, test=Mavic3"
    CUDA_VISIBLE_DEVICES=1 "$PYTHON" acoustic_train.py \
        --model "$MODEL" \
        --repr "$REPRESENTATION" \
        --data-root "$DATA_ROOT" \
        --val "$validation_sequence" \
        --test Mavic3 \
        --results-csv "$RESULTS_CSV" \
        --epochs 100 \
        --early-stopping-patience 10 \
        --batch-size 16 \
        "$@"
done

echo "All acoustic folds complete. Results: ${RESULTS_CSV}"
