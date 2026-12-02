#!/usr/bin/env bash
# t61-rep3: main-v3와 같고 후보마다 3번 실행·평균으로 선택(H2ARC_REPEATS=3). meta-train(harness를 과제 순서대로 이어서 개선) → meta-test(고치지 않고 H★와 H0를 각 3번 실행)
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=rep3- H2ARC_REPEATS=3
log=h2-runs/t61-rep3.log; mkdir -p h2-runs
python3.12 h2arc/run.py t61-rep3 cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t61-rep3 eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
