#!/usr/bin/env bash
# Reproduces every table and figure of the main paper and the supplementary.
#   bash reproduce.sh            train all models, run all explainers, build all tables and figures, check the tables
#   bash reproduce.sh tables     build all tables and figures from results already in experiments/, then check them
# Options (environment): LEVEL=node_level|link_level|graph_level  SIZE=small|large  JOBS=<parallel jobs>  GPUS="0 1 2 3"
set -e
export PHC_ROOT="$(cd "$(dirname "$0")/code" && pwd)"
cd "$PHC_ROOT"
mkdir -p outputs
LEVEL=${LEVEL:-*}; SIZE=${SIZE:-*}; JOBS=${JOBS:-1}; GPUS=${GPUS:-0}
if [ "${1:-all}" != "tables" ]; then
  bash setup_third_party.sh > outputs/third_party.log 2>&1 || echo "third-party code: see outputs/third_party.log"
  for stage in 09 10 11 12 13 20 21 22 23 24 25 26; do
    for f in $(ls jobs/$LEVEL/$SIZE/${stage}_*.txt jobs/common/${stage}_*.txt 2>/dev/null | sort); do
      echo "== $f"; python3 run_jobs.py "$f" --jobs "$JOBS" --gpus "$GPUS"
    done
  done
fi
bash jobs/30_summaries.sh 2>&1 | tee outputs/summaries.log
python3 tables/check_paper_tables.py 2>&1 | tee outputs/check_paper_tables.txt
