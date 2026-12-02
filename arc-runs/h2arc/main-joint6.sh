#!/usr/bin/env bash
# t62solmed-k6-joint (12/1 민규 "round도 한 6로 늘려보자. c6까지보게", "10번으로 해야겠다"): joint4(t62solmed-joint4)에서 라운드만 3→6으로 바꾼다.
# 나머지는 joint4와 같다: 3과제 묶음(H2ARC_JOINT), gpt-6.2-sol medium, 수정 10번, 후보 3번 반복. 동시 실행 폭은 joint5부터 8.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=jmed6- ARC_GPU_PER_TRAIN=1 ACPX_MIN_GAP=8 H2ARC_MODEL=gpt-6.2-sol ACPX_EFFORT=medium H2ARC_EFFORT=medium ARC_MAX_ITERS=10 H2ARC_REPEATS=3 H2ARC_JOINT=cifar10-acc,cifar10-params,cifar10-steps
log=h2-runs/t62solmed-k6-joint.log; mkdir -p h2-runs
python3.12 h2arc/run.py t62solmed-k6-joint joint --k 6 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t62solmed-k6-joint eurosat-acc cifar100-acc >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
