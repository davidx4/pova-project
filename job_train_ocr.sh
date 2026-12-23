#!/bin/bash
#PBS -N pova_ocr
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=20gb
#PBS -l walltime=4:00:00
#PBS -j oe

# Usage (from the project root, on a frontend):
#   qsub job_train_ocr.sh
#   qsub -v MODEL_NAME=microsoft/trocr-base-printed,EPOCHS=10,LR=3e-5,BATCH=16 job_train_ocr.sh
# Optional variables: MODEL_NAME, RUN_NAME, EPOCHS, BATCH, LR, PATIENCE, WORKERS, LIMIT, PROJECT.
# Anything not given falls back to the defaults in src/config.py and src/train_ocr.py.
# Output log: pova_ocr.o<jobid> in the directory where you ran qsub.
#
# The OCR crops (data/ocr) are copied to the node's local scratch first. The Hugging Face
# model cache lives in <project>/.cache/huggingface, so the model is downloaded only once.

set -e

PROJECT="${PROJECT:-${PBS_O_WORKDIR:?Submit the job from the project root}}"

EXTRA_ARGS=""
[ -n "$MODEL_NAME" ] && EXTRA_ARGS="$EXTRA_ARGS --model-name $MODEL_NAME"
[ -n "$RUN_NAME" ]   && EXTRA_ARGS="$EXTRA_ARGS --run-name $RUN_NAME"
[ -n "$EPOCHS" ]     && EXTRA_ARGS="$EXTRA_ARGS --epochs $EPOCHS"
[ -n "$BATCH" ]      && EXTRA_ARGS="$EXTRA_ARGS --batch-size $BATCH"
[ -n "$LR" ]         && EXTRA_ARGS="$EXTRA_ARGS --lr $LR"
[ -n "$PATIENCE" ]   && EXTRA_ARGS="$EXTRA_ARGS --patience $PATIENCE"
[ -n "$WORKERS" ]    && EXTRA_ARGS="$EXTRA_ARGS --workers $WORKERS"
[ -n "$LIMIT" ]      && EXTRA_ARGS="$EXTRA_ARGS --limit $LIMIT"

mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"
export HF_HOME="$PROJECT/.cache/huggingface"
mkdir -p "$HF_HOME"

echo "Copying OCR dataset to $SCRATCHDIR..."
cp -r "$PROJECT/data/ocr" "$SCRATCHDIR/ocr" || { echo "Dataset copy failed"; exit 1; }

# clean_scratch is provided by the Metacentrum environment
trap 'clean_scratch' TERM EXIT

cd "$PROJECT/src" || exit 1

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Extra args:$EXTRA_ARGS"

# Call the venv python directly: no need to 'activate' in a batch job.
"$PROJECT/.venv/bin/python" -u train_ocr.py --data-dir "$SCRATCHDIR/ocr" $EXTRA_ARGS

echo "Job finished: $(date)"
