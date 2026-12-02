#!/usr/bin/env bash
# 12/1 민규 "우리 실험용으로 묶어두자": GPU를 묶어 둔 job(arc-gpu-hold)이 돌고 있으면 그 job 안의 step으로 GPU 1장을 받는다.
for a in "$@"; do case "$a" in *.py)
  exec bash "/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/arc-runs/h2arc/train-step.sh" "arc-train-mt-t62solmed-exp2-k6-joint-star3" "/data/mingyu/miniconda3/envs/agi-harness2/bin/python" "$@";; esac; done
exec "/data/mingyu/miniconda3/envs/agi-harness2/bin/python" "$@"
