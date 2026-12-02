#!/usr/bin/env bash
# t62solmed-joint3 (11/30 민규): 과제 3개를 묶어 harness 하나로 함께 돌리고 함께 고친다(H2ARC_JOINT).
# 점수는 과제마다 기준 harness 대비 표준화한 개선을 평균한다. model은 gpt-6.2-sol medium(코드 수정 agent·harness 수정 Codex 둘 다).
# 나머지는 t62sol-it10과 같다: 실행마다 GPU 1장을 처음부터 끝까지(SLURM 대기열에서 기다림), Codex 호출 간격 8초, 수정 10번, 후보 3번 반복, 라운드 3.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=jmed3- ARC_GPU_PER_TRAIN=0 ACPX_MIN_GAP=8 H2ARC_MODEL=gpt-6.2-sol ACPX_EFFORT=medium H2ARC_EFFORT=medium ARC_MAX_ITERS=10 H2ARC_REPEATS=3 H2ARC_JOINT=cifar10-acc,cifar10-params,cifar10-steps
log=h2-runs/t62solmed-joint3.log; mkdir -p h2-runs
python3.12 h2arc/run.py t62solmed-joint3 joint --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t62solmed-joint3 eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
