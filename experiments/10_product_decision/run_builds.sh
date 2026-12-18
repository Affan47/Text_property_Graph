#!/usr/bin/env bash
# PD01: all variant builds (about 15 minutes on 40 CPU workers). Resumable: finished graphs are skipped.
set -euo pipefail
cd "$(dirname "$0")"
B="python -B -W ignore build_pd.py"
$B v5p    01_D   1,2,3 none
$B v5d    01_D   2     dict_f1
$B v5d    01_D   3     dict_f12
$B v5pd   01_D   2     dict_f1
$B v5pd   01_D   3     dict_f12
$B v5d_in 01_D   1     dict_f1
$B v5p    06_DMU 1,2,3 none
$B v5d    06_DMU 2     dict_f1
$B v5d    06_DMU 3     dict_f12
$B v5pd   06_DMU 2     dict_f1
$B v5pd   06_DMU 3     dict_f12
echo PD01 builds done
