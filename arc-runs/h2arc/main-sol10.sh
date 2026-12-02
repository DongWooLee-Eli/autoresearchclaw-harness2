#!/usr/bin/env bash
# t62sol-it10: t61-it10과 같고 model만 gpt-6.2-sol xhigh(코드 수정 agent·harness 수정 Codex 둘 다). 학습할 때만 GPU를 잡는다(ARC_GPU_PER_TRAIN=1). Codex 호출 최소 간격 20→8초(ACPX_MIN_GAP).
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=sol10- ARC_GPU_PER_TRAIN=1 ACPX_MIN_GAP=8 ACPX_MODEL=gpt-6.2-sol H2ARC_MODEL=gpt-6.2-sol ACPX_EFFORT=xhigh H2ARC_EFFORT=xhigh ARC_MAX_ITERS=10 H2ARC_REPEATS=3
log=h2-runs/t62sol-it10.log; mkdir -p h2-runs
python3.12 h2arc/run.py t62sol-it10 cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t62sol-it10 eurosat-acc shakespeare >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
