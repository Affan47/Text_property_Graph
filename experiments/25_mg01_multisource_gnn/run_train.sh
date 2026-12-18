#!/usr/bin/env bash
# MG01 full run (280 fits; resumable: finished fits are skipped). Usage: bash run_train.sh [jobs]
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs fits
echo "start $(TZ=Europe/Rome date)" >> logs/train.log
python -B -W ignore train_ms.py --jobs "${1:-40}" >> logs/train.log 2>&1
echo "end $(TZ=Europe/Rome date)" >> logs/train.log
