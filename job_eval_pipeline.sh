#!/bin/bash
#PBS -N pova_eval_pipeline
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb
#PBS -l walltime=6:00:00
#PBS -j oe

# Usage: qsub -v OCR_RUN=trocr-base-printed_seed83 job_eval_pipeline.sh
# Optional variables: PROJECT, PYTHON, LIST.
# List format: label detector weights imgsz splits

set -e

PROJECT="${PROJECT:-${PBS_O_WORKDIR:?Submit from the project root}}"
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
OCR_RUN="${OCR_RUN:?Specify OCR_RUN using qsub -v OCR_RUN=...}"
LIST="${LIST:-$PROJECT/pipeline_list.txt}"

cd "$PROJECT"
[ -f "$LIST" ] || { echo "List not found: $LIST"; exit 1; }
[ -d "$PROJECT/results/ocr/$OCR_RUN/best" ] || { echo "OCR checkpoint not found: $OCR_RUN"; exit 1; }

trap 'clean_scratch' EXIT
trap 'exit 143' TERM
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"
export HF_HOME="$PROJECT/.cache/huggingface"

echo "Copying detection dataset to $SCRATCHDIR..."
cp -r "$PROJECT/data/detection" "$SCRATCHDIR/detection"

mkdir -p "$PROJECT/results/pipeline"
echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "OCR run: $OCR_RUN"

failed=0

# Read the list of pipeline configurations and evaluate each one.
while read -r label detector weights imgsz splits || [ -n "$label" ]; do
    case "$label" in ""|\#*) continue;; esac
    case "$weights" in /*) W="$weights";; *) W="$PROJECT/$weights";; esac
    if [ ! -f "$W" ]; then
        echo "Weights not found: $W"
        failed=1
        continue
    fi

    IFS=',' read -ra split_list <<< "$splits"
    
    for split in "${split_list[@]}"; do
        LOG="$PROJECT/results/pipeline/log_${label}+${OCR_RUN}_${split}.txt"
        echo "[$(date +%H:%M:%S)] $label + $OCR_RUN | $split"

        # Run the evaluation script and capture output.
        if "$PYTHON" -u "$PROJECT/src/evaluate_pipeline.py" \
            --detector "$detector" --detector-weights "$W" --imgsz "$imgsz" \
            --label "$label" --ocr-run "$OCR_RUN" --split "$split" \
            --ocr-batch-size 1 --data-dir "$SCRATCHDIR/detection" \
            > "$LOG" 2>&1 < /dev/null; then
            grep -E '^End-to-end|^Outcomes|^Time per image' "$LOG" || true
        else
            echo "Pipeline evaluation failed: $LOG"
            failed=1
        fi
    done
done < "$LIST"

echo "Job finished: $(date)"
exit "$failed"
