# Car license plate recognition – POVa

A two-stage automatic license plate recognition (ALPR) system using YOLO11 and RT-DETR for detection and TrOCR for text recognition, evaluated on the RodoSol-ALPR dataset.

## Project Structure

```text
project/
├── data/
│   ├── raw/                    # Original RodoSol-ALPR dataset
│   ├── detection/              # Preprocessed detection dataset and annotations
│   └── ocr/                    # License plate crops and OCR labels
│
├── src/
│   ├── config.py               # Shared configuration and hyperparameters
│   ├── utils.py                # Detection and general utility functions
│   ├── ocr_utils.py            # TrOCR utilities and recognition metrics
│   ├── preprocess.py           # Detection dataset preparation
│   ├── preprocess_ocr.py       # OCR dataset preparation
│   ├── dataset_ocr.py          # OCR dataset loading and augmentation
│   ├── train.py                # YOLO11 and RT-DETR training
│   ├── train_ocr.py            # TrOCR fine-tuning
│   ├── evaluate.py             # Detector evaluation
│   ├── evaluate_ocr.py         # OCR evaluation on ground-truth crops
│   ├── evaluate_pipeline.py    # End-to-end ALPR evaluation
│   ├── plots.py                # Training and evaluation plots
│   └── plot_errors.py          # Error analysis and visualization
│
├── results/
│   ├── detection/              # Detector checkpoints, metrics and training logs
│   ├── ocr/                    # TrOCR checkpoints, metrics and predictions
│   └── pipeline/               # End-to-end results and error analysis
│
├── doc/
│   ├── figures/                # Report figures and plots
│   ├── images/                 # Proposal images
│   ├── proposal.typ            # Project proposal source
│   ├── proposal.pdf            # Project proposal
│   ├── references.bib          # Bibliography
│   ├── report.tex              # Final report source
│   └── report.pdf              # Final report
│
├── job_train.sh                # MetaCentrum detector training job
├── job_train_ocr.sh            # MetaCentrum TrOCR fine-tuning job
├── job_eval.sh                 # MetaCentrum detector evaluation job
├── job_eval_ocr.sh             # MetaCentrum OCR evaluation job
├── job_eval_pipeline.sh        # MetaCentrum end-to-end evaluation job
├── eval_list.example.txt       # Example detector evaluation configuration
├── eval_list.txt               # Detector configurations for evaluation
├── eval_pipeline.txt           # Detector configurations for pipeline evaluation
│
├── .venv/                      # Local Python environment
├── .gitignore
├── requirements.txt            # Python dependencies
└── README.md
```

## Installation (Metacentre)

Run from the project root directory:

```bash
mkdir -p "$SCRATCHDIR/tmp"
export TMPDIR="$SCRATCHDIR/tmp"

module add mambaforge
mamba create -p "$PWD/.venv" python=3.12 pip -y
mamba activate "$PWD/.venv"

pip install -r requirements.txt
```

Later activation:

```bash
module add mambaforge
mamba activate "$PWD/.venv"
```

---

CPU interactive job:

```bash
qsub -I -l select=1:ncpus=2:mem=8gb:scratch_local=20gb -l walltime=1:00:00
```

GPU interactive job:

```bash
qsub -I -l select=1:ncpus=4:mem=32gb:ngpus=1:gpu_mem=24gb:scratch_local=30gb -l walltime=4:00:00
```

## Usage

Run all commands from the project root. Use `--help` to display available
arguments for individual Python scripts.

### Dataset and Preprocessing

Download the [RodoSol-ALPR dataset](https://github.com/raysonlaroca/rodosol-alpr-dataset/)
and place the original archive in `data/raw/tbFcZE-RodoSol-ALPR.zip`.

```bash
python src/preprocess.py
python src/preprocess_ocr.py
```

The official dataset split is preserved. Example images, annotations,
YOLO labels and OCR crops are available in `examples/`.

### Training

Example commands using the hyperparameters from the report:

```bash
python src/train.py --model yolo11m --imgsz 960 --batch-size 16 --optimizer AdamW --lr 0.0001
python src/train_ocr.py --model-name microsoft/trocr-base-printed
```

Supported detectors: `yolo11s`, `yolo11m`, `rtdetr-l`, `rtdetr-x`.

Supported OCR models: `microsoft/trocr-small-printed`, `microsoft/trocr-base-printed`.

### Evaluation

Evaluate the trained models individually and as a complete ALPR pipeline:

```bash
python src/evaluate.py --model yolo11m --imgsz 960 --split test --batch-size 1

python src/evaluate_ocr.py --run-name trocr-base-printed_seed83 --split test

python src/evaluate_pipeline.py \
    --detector yolo11m \
    --detector-weights results/detection/yolo11m_960_seed83/weights/best.pt \
    --imgsz 960 --label yolo11m-960 \
    --ocr-run trocr-base-printed_seed83 \
    --ocr-batch-size 1 --split test
```

Checkpoints, metrics and predictions are stored in `results/`.

### MetaCentrum Batch Jobs

Alternatively, submit training and evaluation jobs using PBS:

```bash
qsub -v MODEL=yolo11m,IMGSZ=960,BATCH=16,OPTIMIZER=AdamW,LR=0.0001 job_train.sh
qsub -v MODEL_NAME=microsoft/trocr-base-printed job_train_ocr.sh

qsub job_eval.sh
qsub job_eval_ocr.sh
qsub -v OCR_RUN=trocr-base-printed_seed83,LIST="$PWD/eval_pipeline.txt" job_eval_pipeline.sh
```

Edit `eval_list.txt` and `eval_pipeline.txt` to select the detector
configurations to evaluate. Ensure the corresponding checkpoints exist.

### Visualization

Generate report figures from saved experiment results:

```bash
python src/plots.py yolo rt-detr trocr
python src/plot_errors.py
```

See the script headers for additional usage examples.