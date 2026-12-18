#!/usr/bin/env bash
# MK01 build chain: plan -> link (MT01 objects) -> graphs -> embed (cuda) -> verify -> pack (DM, DU, DMU) -> topics.
# 16 workers: the MG01 fits are running on the same machine. Resumable (each stage skips finished work).
set -eo pipefail
cd "$(dirname "$0")"
for st in plan link "graphs --workers 16" "embed --device cuda" "verify --workers 16" "pack --workers 16" "topics --workers 16"; do
  echo "=== $st $(TZ=Europe/Rome date)"
  python -B -W ignore build_mk.py $st
done
echo "=== build done $(TZ=Europe/Rome date)"
