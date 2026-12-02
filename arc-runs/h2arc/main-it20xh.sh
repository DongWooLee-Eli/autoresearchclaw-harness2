#!/usr/bin/env bash
# t61-it20xh: t61-it20과 같고 추론 강도만 xhigh(코드 수정·harness 수정 모두). meta-train(harness를 과제 순서대로 이어서 개선) → meta-test(고치지 않고 H★와 H0를 각 3번 실행)
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=it20xh- ARC_MAX_ITERS=20 ACPX_EFFORT=xhigh H2ARC_EFFORT=xhigh H2ARC_REPEATS=3
log=h2-runs/t61-it20xh.log; mkdir -p h2-runs
python3.12 h2arc/run.py t61-it20xh cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t61-it20xh eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
