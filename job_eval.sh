#!/bin/bash
#PBS -N pova_eval
#PBS -l select=1:ncpus=8:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb
#PBS -l walltime=6:00:00
#PBS -j oe

# Final evaluation of many detectors in ONE job (same GPU, so the timings are comparable).
#
# Usage (from the project root, on a frontend):
#   cp eval_list.example.txt eval_list.txt     # then edit it
#   qsub job_eval.sh
#   qsub -v OCR_RUN=trocr-base_10ep,LIST=/path/to/list.txt job_eval.sh
#
# eval_list.txt: one detector per line, fields separated by spaces:
#   label  detector  weights  imgsz  splits
#   rtdetr-l-640  rtdetr-l  results/detection/rtdetr-l_640_seed83_lr1e-4_b16/weights/best.pt  640  val,test
# 'weights' is relative to the project root (or an absolute path); 'splits' is val, test or val,test.
# Lines starting with # and empty lines are ignored.
#
# For every line and split it runs:
#   evaluate_pipeline.py  -> results/pipeline/log_<label>_<split>.txt  (end-to-end + timing)
#   evaluate.py           -> results/detection/log_<label>_<split>.txt (P, R, mAP, model-only speed)
# Rule: use 'test' only for models chosen on the validation set.
# Output log of the job: pova_eval.o<jobid> (a summary is printed at the end).

PROJECT=${PROJECT:-${PBS_O_WORKDIR:-/storage/praha1/home/s_montesu/POVa/project}}
PYTHON=${PYTHON:-$PROJECT/.venv/bin/python}
OCR_RUN=${OCR_RUN:-trocr-base_10ep}
LIST=${LIST:-$PROJECT/eval_list.txt}

[ -f "$LIST" ] || { echo "List file not found: $LIST"; exit 1; }

mkdir -p "$SCRATCHDIR/tmp" 2>/dev/null
export TMPDIR="$SCRATCHDIR/tmp"
export HF_HOME="$PROJECT/.cache/huggingface"
mkdir -p "$PROJECT/results/pipeline" "$PROJECT/results/detection"

cd "$PROJECT/src" || exit 1

echo "Job started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null
echo "OCR run: $OCR_RUN   List: $LIST"

while read -r label detector weights imgsz splits; do
  case "$label" in ""|\#*) continue;; esac
  case "$weights" in /*) W="$weights";; *) W="$PROJECT/$weights";; esac
  RUN_DIR=$(dirname "$(dirname "$W")")
  echo
  echo "=== $label  ($detector, imgsz $imgsz, splits $splits)"
  [ -f "$W" ] || { echo "  weights not found: $W (skipped)"; continue; }

  IFS=',' read -ra SPLIT_LIST <<< "$splits"
  for split in "${SPLIT_LIST[@]}"; do
    echo "  [$(date +%H:%M:%S)] pipeline $split"
    "$PYTHON" -u evaluate_pipeline.py --detector "$detector" --detector-weights "$W" \
      --imgsz "$imgsz" --label "$label" --ocr-run "$OCR_RUN" --split "$split" \
      > "$PROJECT/results/pipeline/log_${label}_${split}.txt" 2>&1 < /dev/null \
      || echo "  pipeline $split FAILED (see the log)"

    echo "  [$(date +%H:%M:%S)] evaluate.py $split"
    "$PYTHON" -u evaluate.py --model "$detector" --imgsz "$imgsz" --split "$split" --weights "$W" \
      > "$PROJECT/results/detection/log_${label}_${split}.txt" 2>&1 < /dev/null \
      || echo "  evaluate.py $split FAILED (see the log)"

    # evaluate.py writes to results/detection/<model>_<imgsz>_seed83/eval_<split>:
    # move it next to the weights, so the standard folder name stays free
    STD="$PROJECT/results/detection/${detector}_${imgsz}_seed83"
    if [ -d "$STD/eval_${split}" ] && [ "$STD" != "$RUN_DIR" ] && [ ! -e "$RUN_DIR/eval_${split}" ]; then
      mv "$STD/eval_${split}" "$RUN_DIR/eval_${split}"
      rmdir "$STD" 2>/dev/null
    fi
  done
done < "$LIST"

echo
echo "################ SUMMARY ################"
while read -r label detector weights imgsz splits; do
  case "$label" in ""|\#*) continue;; esac
  IFS=',' read -ra SPLIT_LIST <<< "$splits"
  for split in "${SPLIT_LIST[@]}"; do
    P="$PROJECT/results/pipeline/log_${label}_${split}.txt"
    D="$PROJECT/results/detection/log_${label}_${split}.txt"
    echo "--- $label | $split"
    [ -f "$P" ] && tr '\r' '\n' < "$P" | grep -E "^End-to-end|^Outcomes|^Time per image"
    [ -f "$D" ] && tr '\r' '\n' < "$D" | grep -E "^mAP@0.5:0.95|^Speed"
  done
done < "$LIST"
echo
echo "Job finished: $(date)"
