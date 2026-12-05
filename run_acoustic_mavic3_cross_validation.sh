#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHON="${PYTHON:-python}"
MODEL="${MODEL:-1dcnn}"
DATA_ROOT="${DATA_ROOT:-/mnt/i/Data/Anti-UAV/MMAUD/v1}"
RESULTS_DIR="${RESULTS_DIR:-./results}"
MONTH_YEAR="$(date +%m_%Y)"
VALIDATION_SEQUENCES=(Avata M300 Mavic2 Pham4)

# Match acoustic_train.py forced / conventional defaults so CSV names track the
# representation that is actually trained (not a stale shell default).
default_representation_for_model() {
    case "$1" in
        soundnet|wav2vec2) printf '%s\n' wave ;;
        seldnet|resnet) printf '%s\n' stft ;;
        panns|ast) printf '%s\n' mel ;;
        svr|rf|bilstm) printf '%s\n' mfcc ;;
        mlp|gcc-phat) printf '%s\n' gcc-phat ;;
        *) printf '%s\n' gcc-phat ;;
    esac
}

representation_forced_for_model() {
    case "$1" in
        soundnet|wav2vec2|seldnet|resnet|panns|ast|svr|rf|bilstm|mlp|gcc-phat)
            return 0
            ;;
        *)
            return 1
            ;;
    esac
}

# Optional explicit --repr / --representation in "$@"; last occurrence wins.
cli_representation=""
prev=""
for arg in "$@"; do
    if [[ "$prev" == "--repr" || "$prev" == "--representation" ]]; then
        cli_representation="$arg"
    fi
    prev="$arg"
done

MODEL_DEFAULT_REPR="$(default_representation_for_model "$MODEL")"
if representation_forced_for_model "$MODEL"; then
    REPRESENTATION="$MODEL_DEFAULT_REPR"
elif [[ -n "${REPRESENTATION:-}" ]]; then
    :
elif [[ -n "$cli_representation" ]]; then
    REPRESENTATION="$cli_representation"
else
    REPRESENTATION="$MODEL_DEFAULT_REPR"
fi

RESULTS_CSV="${RESULTS_DIR}/acoustic_${MODEL}_${REPRESENTATION}_mavic3_${MONTH_YEAR}.csv"

# Drop --repr / --representation from forwarded args so a trailing override cannot
# desync the CSV filename from the representation passed above.
FORWARD_ARGS=()
skip_next=0
for arg in "$@"; do
    if [[ "$skip_next" -eq 1 ]]; then
        skip_next=0
        continue
    fi
    if [[ "$arg" == "--repr" || "$arg" == "--representation" ]]; then
        skip_next=1
        continue
    fi
    FORWARD_ARGS+=("$arg")
done

mkdir -p "$RESULTS_DIR"

echo "Acoustic CV config: model=${MODEL} representation=${REPRESENTATION} results_csv=${RESULTS_CSV}"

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
        "${FORWARD_ARGS[@]}"
done

echo "All acoustic folds complete. Results: ${RESULTS_CSV}"
