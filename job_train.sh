#!/bin/bash
#PBS -N pova_train
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb
#PBS -l walltime=10:00:00
#PBS -j oe

# Usage (from the project root, on a frontend):
#   qsub -v MODEL=rtdetr-l job_train.sh
#   qsub -v MODEL=rtdetr-l,EPOCHS=50,PATIENCE=20,OPTIMIZER=AdamW,LR=0.0001,BATCH=16 job_train.sh
# Optional variables: MODEL, EPOCHS, BATCH, PATIENCE, WORKERS, OPTIMIZER, LR, IMGSZ,
#                     NO_AMP=1 (disable mixed precision), PROJECT.
# Anything not given falls back to the defaults in src/config.py and src/train.py.
# Output log: pova_train.o<jobid> in the directory where you ran qsub.
#
# NOTE: always use absolute paths on Metacentrum ("~" differs between frontends).
# NOTE: with an explicit --optimizer, always pass LR too (train.py falls back to the
#       Ultralytics default lr0=0.01, far too high for AdamW).
#
# The dataset is copied to the node's local scratch first (the network storage is slow)
# and a dataset.yaml pointing to the copy is generated there. Results are written to
# <project>/results/detection (network storage), so they survive the job.

set -e

# Project root: -v PROJECT=..., else the directory where qsub was run.
PROJECT="${PROJECT:-${PBS_O_WORKDIR:?Submit the job from the project root}}"
MODEL="${MODEL:?Specify MODEL using qsub -v MODEL=...}"

EXTRA_ARGS=""
[ -n "$EPOCHS" ]     && EXTRA_ARGS="$EXTRA_ARGS --epochs $EPOCHS"
[ -n "$BATCH" ]      && EXTRA_ARGS="$EXTRA_ARGS --batch-size $BATCH"
[ -n "$PATIENCE" ]   && EXTRA_ARGS="$EXTRA_ARGS --patience $PATIENCE"
[ -n "$WORKERS" ]    && EXTRA_ARGS="$EXTRA_ARGS --workers $WORKERS"
[ -n "$OPTIMIZER" ]  && EXTRA_ARGS="$EXTRA_ARGS --optimizer $OPTIMIZER"
[ -n "$LR" ]         && EXTRA_ARGS="$EXTRA_ARGS --lr $LR"
[ -n "$IMGSZ" ]      && EXTRA_ARGS="$EXTRA_ARGS --imgsz $IMGSZ"
[ "$NO_AMP" = "1" ]  && EXTRA_ARGS="$EXTRA_ARGS --no-amp"

mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"

echo "Copying dataset to $SCRATCHDIR..."
cp -r "$PROJECT/data/detection" "$SCRATCHDIR/detection" || { echo "Dataset copy failed"; exit 1; }
cat > "$SCRATCHDIR/detection/dataset.yaml" <<YAML
path: $SCRATCHDIR/detection
train: images/train
val: images/val
test: images/test
names:
  0: license_plate
YAML

# clean_scratch is provided by the Metacentrum environment
trap 'clean_scratch' TERM EXIT

cd "$PROJECT/src" || exit 1

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Model: $MODEL   Extra args:$EXTRA_ARGS"

# Call the venv python directly: no need to 'activate' in a batch job.
"$PROJECT/.venv/bin/python" -u train.py --model "$MODEL" --data "$SCRATCHDIR/detection/dataset.yaml" $EXTRA_ARGS

echo "Job finished: $(date)"
