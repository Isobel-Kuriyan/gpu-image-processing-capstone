#!/usr/bin/env bash
set -euo pipefail
mkdir -p artifacts
python benchmark.py --output artifacts "$@" 2>&1 | tee artifacts/run.log
