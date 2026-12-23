#!/bin/bash
set -e

ARCHIVE="xmachu05_xmontes00.zip"

cd "$(dirname "$0")"

rm -f "$ARCHIVE"

zip -qr "$ARCHIVE" src examples doc job_*.sh eval*.txt README.md requirements.txt \
    -x '*/__pycache__/*' '*.pyc' '*/.DS_Store'

echo "Created: $ARCHIVE"