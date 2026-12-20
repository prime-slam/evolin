#!/usr/bin/env bash
# 1. Runs the repository's unit tests (pytest tests/, as in .github/workflows/ci.yml).
# 2. If a data folder is given (or EVOLIN_DATA is set), runs the OpenCV detectors
#    on the authors' annotated sequences and compares the evolin metrics with the
#    paper (docker/paper_demo.py).
# Prints "[demo] RESULT: PASS|FAIL" and exits 0|1.
set -uo pipefail

DATA_DIR="${1:-${EVOLIN_DATA:-}}"
cd /evolin || exit 1

echo "[demo] unit tests: python -m pytest tests/"
if ! python3 -m pytest -q -p no:cacheprovider tests/; then
    echo "[demo] RESULT: FAIL (unit tests)"
    exit 1
fi

if [[ -z "${DATA_DIR}" ]]; then
    echo "[demo] no data folder given: unit tests only"
    echo "[demo] RESULT: PASS (unit tests; pass a data folder for the paper tables)"
    exit 0
fi

python3 /evolin/docker/paper_demo.py --data "${DATA_DIR}"
