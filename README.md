# Car license plate recognition – POVa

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