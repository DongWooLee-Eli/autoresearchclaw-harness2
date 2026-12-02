#!/usr/bin/env bash
# t62solmed-exp2-k6-joint (12/1 21시 민규 "근거를 잡을 수 있는거로 해라 ... research process의 개선이니까", "일단 1번 고치고, 2번도 고치고, 3번도 고치고 4번도 고치자", "지금꺼 3round만 했지? 일단 이거 종료하고 지금 수정한거로 하자"):
# 연구용 6라운드(t62solmed-res-k6-joint, 21:2x 중단)에서 H2ARC_EXPLORE=1 하나만 더 켠다. 나머지는 같다.
# 12/2 01:2x 민규 "다시 진행하자": 첫 판(jexp6)이 12/1 22시부터 OpenAI 429로 후보 실행 12/18개가 끊겨 1라운드가 무효. 이름·태그만 바꿔 처음부터 다시 돈다.
cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=jexp6b- ARC_GPU_PER_TRAIN=1 ACPX_MIN_GAP=8 H2ARC_MODEL=gpt-6.2-sol ACPX_EFFORT=medium H2ARC_EFFORT=medium ARC_MAX_ITERS=10 H2ARC_REPEATS=3 H2ARC_JOINT=cifar10-acc,cifar10-params,cifar10-steps H2ARC_RESEARCH=1 H2ARC_EXPLORE=1
log=h2-runs/t62solmed-exp2-k6-joint.log; mkdir -p h2-runs
python3.12 h2arc/run.py t62solmed-exp2-k6-joint joint --k 6 --mode sequential >> $log 2>&1 \
  || { echo "meta-train 실패 $(date '+%F %T')" >> $log; exit 1; }
echo "META-TRAIN DONE $(date '+%F %T')" >> $log
h2arc/meta-test.sh t62solmed-exp2-k6-joint eurosat-acc cifar100-acc >> $log 2>&1
echo "ALL DONE $(date '+%F %T')" >> $log
