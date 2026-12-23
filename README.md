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

## Instalation (Metacentre)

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
