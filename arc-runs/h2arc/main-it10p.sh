#!/usr/bin/env bash
# t61-it10p: t61-it10과 같고 harness 수정 쪽에 정체(plateau) 신호와 목표=점수 안내만 더함(H2ARC_PLATEAU=1).
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=it10p- ARC_MAX_ITERS=10 H2ARC_REPEATS=3 H2ARC_PLATEAU=1
log=h2-runs/t61-it10p.log; mkdir -p h2-runs
python3.12 h2arc/run.py t61-it10p cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t61-it10p eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
