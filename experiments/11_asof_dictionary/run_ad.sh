#!/bin/bash
# AD01 chain after the fetch: timeline, then v5a builds for answer-key folds 1-3 (01_D, 06_DMU). Scoring is run by hand
# (python -B -W ignore evaluate_ad.py) after the leak checks in report/timeline_diagnostics.json have been read.
set -euo pipefail
cd "$(dirname "$0")"
grep -q "AD01 fetch complete" fetch.log || { echo "fetch not complete"; exit 1; }
python -B -W ignore build_timeline.py 40
python -B -W ignore build_asof.py 01_D 1,2,3 40
python -B -W ignore build_asof.py 06_DMU 1,2,3 40
echo "AD01 builds done $(TZ=Europe/Rome date +%H:%M)"
