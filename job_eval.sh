#!/bin/bash
#PBS -N pova_eval
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb
#PBS -l walltime=12:00:00
#PBS -j oe

# Usage (from the project root): qsub job_eval.sh
# Optional variables: PROJECT, PYTHON, LIST.
# List format: label detector weights imgsz splits

set -e

PROJECT="${PROJECT:-${PBS_O_WORKDIR:?Submit from the project root}}"
PYTHON="${PYTHON:-$PROJECT/.venv/bin/python}"
LIST="${LIST:-$PROJECT/eval_list.txt}"

cd "$PROJECT"
[ -f "$LIST" ] || { echo "List not found: $LIST"; exit 1; }

trap 'clean_scratch' EXIT
trap 'exit 143' TERM
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"

echo "Copying detection dataset to $SCRATCHDIR..."
cp -r "$PROJECT/data/detection" "$SCRATCHDIR/detection"

cat > "$SCRATCHDIR/detection/dataset.yaml" <<YAML
path: $SCRATCHDIR/detection
train: images/train
val: images/val
test: images/test
names:
  0: license_plate
YAML

mkdir -p "$PROJECT/results/detection"
echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

failed=0

# Read the list of detection configurations and evaluate each one.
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
        LOG="$PROJECT/results/detection/log_${label}_${split}.txt"
        echo "[$(date +%H:%M:%S)] $label | $split"

        # Run the evaluation script and capture output.
        if "$PYTHON" -u "$PROJECT/src/evaluate.py" \
            --model "$detector" --weights "$W" --imgsz "$imgsz" \
            --split "$split" --batch-size 1 --data "$SCRATCHDIR/detection/dataset.yaml" \
            > "$LOG" 2>&1 < /dev/null; then
            tr '\r' '\n' < "$LOG" | grep -E '^Precision:|^Recall:|^mAP@|^Speed:' || true
        else
            echo "Evaluation failed: $LOG"
            failed=1
        fi
    done
done < "$LIST"

echo "Job finished: $(date)"
exit "$failed"
