#!/usr/bin/env bash
# t61-it10: t61-rep3와 같고 수정 횟수만 3→10(AutoResearchClaw 기본값). 코드 상한은 50으로 둔 채(10이면 원래 상한과 같은 결과). 추론 강도는 rep3와 같음.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=it10- ARC_MAX_ITERS=10 H2ARC_REPEATS=3
log=h2-runs/t61-it10.log; mkdir -p h2-runs
python3.12 h2arc/run.py t61-it10 cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t61-it10 eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
