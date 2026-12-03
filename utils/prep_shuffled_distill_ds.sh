#!/bin/bash
# Shuffle and tokenize the 14,090 teacher answers. CPU only.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOKENIZER_PATH=${TOKENIZER_PATH:-/data/models/DeepSeek-V4-Flash-Base}
# Optional: drop samples longer than FILTER_MAX_LEN tokens before packing
# (for smaller seq-length runs, e.g. 2048 on 32 GB cards).
FILTER_MAX_LEN=${FILTER_MAX_LEN:-}
SAVE_DIR=$ROOT/data/data_train_ms_base_distill_teacher_ds_shuf${FILTER_MAX_LEN:+_${FILTER_MAX_LEN}}

if [ -e "$SAVE_DIR" ]; then
    echo "ABORT: $SAVE_DIR exists; move it aside before rebuilding the dataset"
    exit 1
fi

python "$ROOT/utils/shuffle_distill_ds.py"
mkdir -p "$SAVE_DIR"

python "$ROOT/utils/convert_data2alpaca.py" \
    --path "$ROOT/data/base_distill/ds_teacher/shuf42/train_teacher.json" \
    --save_path "$SAVE_DIR/base_distill.parquet"

PARQUET="$SAVE_DIR/base_distill.parquet"
if [ -n "$FILTER_MAX_LEN" ]; then
    python "$ROOT/utils/filter_distill_by_len.py" \
        --path "$PARQUET" \
        --save_path "$SAVE_DIR/base_distill_filtered.parquet" \
        --tokenizer-name-or-path "$TOKENIZER_PATH" \
        --max-length "$FILTER_MAX_LEN"
    PARQUET="$SAVE_DIR/base_distill_filtered.parquet"
fi

python "$ROOT/MindSpeed-LLM/preprocess_data.py" \
    --input "$PARQUET" \
    --tokenizer-name-or-path "$TOKENIZER_PATH" \
    --output-prefix "$SAVE_DIR/alpaca" \
    --handler-name AlpacaStyleInstructionHandler \
    --tokenizer-type PretrainedFromHF \
    --workers 4 \
    --log-interval 2000 \
    --enable-thinking false \
    --prompt-type deepseek4

echo "Dataset ready: $SAVE_DIR/alpaca"
