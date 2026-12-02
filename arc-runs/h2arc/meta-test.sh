#!/usr/bin/env bash
# meta-test: harness를 고치지 않고 실행만 한다. 과제마다 final-harness(H★) 3번, h0(H0, baseline) 3번. 12/1부터 모두 동시에 돈다.
# 사용: meta-test.sh <meta-train 실행 이름> <과제...>      예: meta-test.sh main-v3 eurosat-acc shakespeare
set -uo pipefail
cd "$(dirname "$0")/.."
name=$1; shift; root=$PWD/h2-runs/$name
[ -f "$root/final-harness/AGENTS.md" ] || { echo "final-harness 없음: meta-train이 안 끝났다" >&2; exit 1; }
for task in "$@"; do for arm in star:final-harness h0:h0; do
  for i in 1 2 3; do ( ./refine-only.sh "$task" "mt-$name-${arm%%:*}$i" "$root/${arm##*:}" \
      || echo "실패: $task ${arm%%:*}$i" >> "$root/meta-test.log" ) & done
done; done
wait; echo "META-TEST DONE $(date '+%F %T')" >> "$root/meta-test.log"
