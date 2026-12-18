#!/bin/bash
# KV01 graph cache and packs: graphs -> embed (cuda) -> verify -> pack -> topics. Resumable: rerun to continue.
set -eo pipefail
cd "$(dirname "$0")"
for s in graphs embed verify pack topics; do
  echo "=== $s start $(TZ=Europe/Rome date '+%F %T')"
  python -B -W ignore build_kev.py $s --workers 40
done
echo "=== build done $(TZ=Europe/Rome date '+%F %T')"
