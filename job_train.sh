#!/bin/bash
#PBS -N pova_train
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb
#PBS -l walltime=10:00:00
#PBS -j oe

# Usage (from the project root, on a frontend):
#   qsub -v MODEL=rtdetr-l job_train.sh
#   qsub -v MODEL=rtdetr-l,EPOCHS=50,PATIENCE=20,OPTIMIZER=AdamW,LR=0.002 job_train.sh
# Optional variables: MODEL, EPOCHS, PATIENCE, WORKERS, OPTIMIZER, LR, IMGSZ, PROJECT.
# Anything not given falls back to the defaults in src/config.py and src/train.py.
# Output log: pova_train.o<jobid> in the directory where you ran qsub.
#
# NOTE: always use absolute paths on Metacentrum ("~" differs between frontends).

# Project root: -v PROJECT=..., else the directory where qsub was run.
PROJECT=${PROJECT:-${PBS_O_WORKDIR:-/storage/praha1/home/s_montesu/POVa/project}}
MODEL=${MODEL:-rtdetr-l}

EXTRA_ARGS=""
[ -n "$EPOCHS" ]   && EXTRA_ARGS="$EXTRA_ARGS --epochs $EPOCHS"
[ -n "$PATIENCE" ] && EXTRA_ARGS="$EXTRA_ARGS --patience $PATIENCE"
[ -n "$WORKERS" ]  && EXTRA_ARGS="$EXTRA_ARGS --workers $WORKERS"
[ -n "$OPTIMIZER" ] && EXTRA_ARGS="$EXTRA_ARGS --optimizer $OPTIMIZER"
[ -n "$LR" ]       && EXTRA_ARGS="$EXTRA_ARGS --lr $LR"
[ -n "$IMGSZ" ]    && EXTRA_ARGS="$EXTRA_ARGS --imgsz $IMGSZ"

mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"

cd "$PROJECT/src" || exit 1

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "Model: $MODEL   Extra args:$EXTRA_ARGS"

# Call the venv python directly: no need to 'activate' in a batch job.
"$PROJECT/.venv/bin/python" -u train.py --model "$MODEL" $EXTRA_ARGS

echo "Job finished: $(date)"
