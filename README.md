# Car license plate recognition – POVa

## Project structure

```text
project/
├── data/
│   ├── raw/                    # Original RodoSol-ALPR dataset
│   ├── detection/              # Preprocessed detection dataset
│   └── ocr/                    # Preprocessed OCR dataset
│
├── src/
│   ├── config.py               # Shared configuration and hyperparameters
│   ├── utils.py                # Shared utility functions
│   ├── preprocess.py           # Detection dataset preparation
│   ├── train.py                # YOLO and RT-DETR training
│   ├── evaluate.py             # Detection evaluation
│   ├── preprocess_ocr.py       # OCR dataset preparation
│   ├── dataset_ocr.py          # OCR dataset loading
│   ├── train_ocr.py            # TrOCR training
│   ├── evaluate_ocr.py         # OCR evaluation
│   ├── evaluate_pipeline.py    # End-to-end ALPR evaluation
│   ├── plots.py                # Plots for the report
│   └── plot_errors.py          # Error analysis
│
├── results/
│   ├── detection/              # Detection checkpoints and results
│   ├── ocr/                    # OCR checkpoints and results
│   └── pipeline/               # End-to-end evaluation results
│
├── doc/                        # Project documentation
│
├── .venv/                      # Python environment
├── .gitignore
├── requirements.txt
└── README.md
```

## Instalation (Metacentre)

Project copy on Metacentre:

```bash
rsync -avh --progress src data requirements.txt xlogin00@skirit.metacentrum.cz:~/POVa/project/
```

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
