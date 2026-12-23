#!/bin/bash
#PBS -N pova_eval_ocr
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=20gb
#PBS -l walltime=4:00:00
#PBS -j oe

# Usage (from the project root): qsub job_eval_ocr.sh
# Optional variables: PROJECT, PYTHON, BATCH, SEED, SPLIT.

set -e

PROJECT="${PROJECT:-${PBS_O_WORKDIR:?Submit from the project root}}"
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
BATCH="${BATCH:-32}"
SEED="${SEED:-83}"
SPLIT="${SPLIT:-test}"
TIMING_ONLY="${TIMING_ONLY:-0}"

EXTRA_ARGS=()
LOG_SUFFIX=""

if [ "$TIMING_ONLY" = "1" ]; then
    EXTRA_ARGS+=(--timing-only)
    LOG_SUFFIX="_timing"
fi

cd "$PROJECT"

trap 'clean_scratch' EXIT
trap 'exit 143' TERM
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"
export HF_HOME="$PROJECT/.cache/huggingface"

echo "Copying OCR dataset to $SCRATCHDIR..."
cp -r "$PROJECT/data/ocr" "$SCRATCHDIR/ocr"

mkdir -p "$PROJECT/results/ocr"
echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

failed=0
for size in small base; do
    for variant in pretrained finetuned; do
        if [ "$variant" = pretrained ]; then
            # Use the pretrained model from Hugging Face.
            RUN="trocr-$size-printed_pretrained"
            W="microsoft/trocr-$size-printed"
        else
            # Use the best checkpoint from the training run.
            RUN="trocr-${size}-printed_seed${SEED}"
            W="$PROJECT/results/ocr/$RUN/best"
            if [ ! -d "$W" ]; then
                echo "OCR checkpoint not found: $W"
                failed=1
                continue
            fi
        fi

        # Log file for this run and split.
        LOG="$PROJECT/results/ocr/log_${RUN}_${SPLIT}${LOG_SUFFIX}.txt"
        echo "[$(date +%H:%M:%S)] $RUN | $SPLIT"

        # Run the evaluation script and capture output.
        if "$PYTHON" -u "$PROJECT/src/evaluate_ocr.py" \
            --split "$SPLIT" --data-dir "$SCRATCHDIR/ocr" \
            --run-name "$RUN" --weights "$W" --batch-size "$BATCH" --seed "$SEED" "${EXTRA_ARGS[@]}" \
            > "$LOG" 2>&1 < /dev/null; then
            grep -E '^Exact match:|^CER:|^Inference time:' "$LOG" || true
        else
            echo "OCR evaluation failed: $LOG"
            failed=1
        fi
    done
done

echo "Job finished: $(date)"
exit "$failed"
