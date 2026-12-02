#!/usr/bin/env bash
# acpx 래퍼: Codex는 프로세스를 짧은 간격으로 새로 띄우면 429가 난다.
# 프롬프트 호출 사이를 MIN_GAP초 이상 벌리고, 429가 나오면 기다렸다가 재시도한다.
# AutoResearchClaw 설정의 llm.acp.acpx_command로 지정해 쓴다(AutoResearchClaw 코드는 수정하지 않음).
REAL=${ACPX_BIN:-$(command -v acpx)}
MIN_GAP=${ACPX_MIN_GAP:-20}
STATE=${ACPX_STATE_DIR:-/tmp/acpx-paced-$USER}
mkdir -p "$STATE"
# Codex(도구 사용 가능)가 GPU로 직접 학습을 돌려 "수정 3회" 예산을 우회하지 못하게 GPU를 가린다. 점수를 재는 sandbox 실행과는 무관.
export CUDA_VISIBLE_DEVICES=
# 11/30 민규: ACPX_MODEL이면 모든 acpx 호출에 --model을 붙인다(없으면 ~/.codex-agi/config.toml의 model).
[ -n "${ACPX_MODEL:-}" ] && set -- --model "$ACPX_MODEL" "$@"
is_prompt=0
for a in "$@"; do [ "$a" = "-s" ] && is_prompt=1; done
[ $is_prompt -eq 0 ] && exec "$REAL" "$@"

# 추론 강도: acpx 기본값은 low다. 세션마다 첫 프롬프트 전에 한 번 올려 둔다 (ACPX_EFFORT, 기본 high).
cwd=.; sess=; agent=; prev=; prev2=
for a in "$@"; do
  [ "$prev" = "--cwd" ] && cwd=$a
  [ "$prev" = "-s" ] && { sess=$a; agent=$prev2; }
  prev2=$prev; prev=$a
done
mark="$STATE/effort-$(printf '%s' "$cwd|$sess" | md5sum | cut -c1-16)"
if [ -n "$sess" ] && [ ! -e "$mark" ]; then
  "$REAL" --ttl 0 --cwd "$cwd" "$agent" set -s "$sess" reasoning_effort "${ACPX_EFFORT:-high}" >/dev/null 2>&1 \
    && touch "$mark" || echo "$(date '+%F %T') effort 설정 실패: $sess" >> "$STATE/retries.log"
fi

out=$(mktemp); err=$(mktemp); trap 'rm -f "$out" "$err"' EXIT
for attempt in 1 2 3 4 5 6 7; do
  (
    flock 9
    last=$(cat "$STATE/last" 2>/dev/null || echo 0); now=$(date +%s)
    wait=$(( MIN_GAP - (now - last) )); [ $wait -gt 0 ] && sleep $wait
    date +%s > "$STATE/last"
  ) 9> "$STATE/lock"
  "$REAL" "$@" > "$out" 2> "$err"; rc=$?
  if grep -q "429 Too Many Requests" "$out" "$err"; then
    echo "$(date '+%F %T') 429 on attempt $attempt, sleeping 300s" >> "$STATE/retries.log"
    sleep 300
    continue
  fi
  break
done
cat "$out"; cat "$err" >&2
exit $rc
