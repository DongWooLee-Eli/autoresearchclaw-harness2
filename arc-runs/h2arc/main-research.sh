#!/usr/bin/env bash
# t62solmed-res-k6-joint (12/1 민규 "1번 진행, 2번 진행. 3번 진행", "연구 process 자체를 개선하는게 목표야", "그 기존꺼 종료하고 다시 돌리자. prompt고친버전으로", "라운드 6으로"): 6라운드 실험(t62solmed-k6-joint, 15:5x 중단)에서 harness 수정 prompt만 연구용으로 바꾼다(H2ARC_RESEARCH=1).
# 나머지는 joint4와 같다: 3과제 묶음, gpt-6.2-sol medium, 수정 10번, 후보 3번 반복, 라운드 6. meta-test는 eurosat-acc, cifar100-acc.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=jres6- ARC_GPU_PER_TRAIN=1 ACPX_MIN_GAP=8 H2ARC_MODEL=gpt-6.2-sol ACPX_EFFORT=medium H2ARC_EFFORT=medium ARC_MAX_ITERS=10 H2ARC_REPEATS=3 H2ARC_JOINT=cifar10-acc,cifar10-params,cifar10-steps H2ARC_RESEARCH=1
log=h2-runs/t62solmed-res-k6-joint.log; mkdir -p h2-runs
python3.12 h2arc/run.py t62solmed-res-k6-joint joint --k 6 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t62solmed-res-k6-joint eurosat-acc cifar100-acc >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
