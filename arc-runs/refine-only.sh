#!/usr/bin/env bash
# AutoResearchClaw의 12단계(실험 실행)와 13단계(개선 반복)만 돌린다.
# 출발 코드는 <과제 폴더>/seed/ (skeleton), 10단계 결과물 자리에 넣어 준다.
# 사용: refine-only.sh <과제 폴더> <실행 이름> [harness 폴더]      예: refine-only.sh cifar10-acc r1
#   harness 폴더: Harness²가 고치는 대상(AGENTS.md, .agents/skills/, scripts/ ...). Codex 작업 폴더에 복사된다. 없으면 빈 폴더(baseline).
#   ARC_EVOLUTION_DIR: 지정하면 lesson을 그 폴더에 쌓고 읽는다(과제 간 공유). 없으면 실행 폴더 안에만 남는다.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/.." && pwd)  # 저장소 위치. 과제 파일의 @AGI_ROOT@ 자리에 실행할 때 채운다
task=$(cd "$here/$1" && pwd); run=$2; harness=${3:-}
[ -z "$harness" ] || [ -d "$harness" ] || { echo "harness 폴더 없음: $harness" >&2; exit 1; }
out="$task/artifacts/$run"
[ -e "$out" ] && { echo "이미 있음: $out" >&2; exit 1; }
[ -f "$task/seed/main.py" ] || { echo "seed/main.py 없음" >&2; exit 1; }

mkdir -p "$out/stage-10"
cp -r "$task/seed" "$out/stage-10/experiment"
sed -i "s|@AGI_ROOT@|$root|g" "$out"/stage-10/experiment/*.py
sed "s|@AGI_ROOT@|$root|g" "$task/prompts.refine.yaml" > "$out/prompts.refine.yaml"
source "${CONDA_SH:-$(conda info --base)/etc/profile.d/conda.sh}" && conda activate agi-harness2
mkdir -p "$out/stage-11"  # 12단계가 요구하는 자원 계획 파일 (학습 1회)
echo '{"tasks": [{"id": "train", "name": "single training run", "depends_on": [], "gpu_count": 1, "estimated_minutes": 5, "priority": 1}]}' > "$out/stage-11/schedule.json"
echo '{"last_completed_stage": 11, "last_completed_name": "RESOURCE_PLANNING"}' > "$out/checkpoint.json"

# 실행별 설정: 실행마다 새 Codex 세션, 12-13단계용 프롬프트. 실행 1회 시간 제한은 과제 config의 time_budget_sec
cfg="$task/config.refine.$run.yaml"
# Codex 작업 폴더: harness를 여기에 설치한다. Codex는 이 폴더의 AGENTS.md를 자동으로 읽는다.
cwd="$out/codex-cwd"; mkdir -p "$cwd"
[ -z "$harness" ] || cp -a "$harness/." "$cwd/"
sed -e "s|session_name: .*|session_name: \"arc-$(basename "$task")-$run\"|" \
    -e "s|custom_file: .*|custom_file: \"$out/prompts.refine.yaml\"|" \
    -e "s|@AGI_ROOT@|$root|g" -e "s|@PYTHON@|$(command -v python)|" \
    -e "s|^    cwd: .*|    cwd: \"$cwd\"|" \
    ${ARC_EVOLUTION_DIR:+-e "s|^experiment:|experiment:\n  evolution_dir: \"$ARC_EVOLUTION_DIR\"|"} \
    "$task/config.arc.yaml" > "$cfg"

cd "$task"
# 최신 Codex 어댑터 지정 (없으면 gpt-6.1-terra가 거부됨). acpx를 띄우는 폴더와 Codex 작업 폴더 양쪽에 둔다.
cp "$here/acpxrc.json" .acpxrc.json; cp "$here/acpxrc.json" "$cwd/.acpxrc.json"
CODEX_HOME=$HOME/.codex-agi srun --gres=gpu:1 --cpus-per-task=8 -t 12:00:00 --job-name="arc-$run" \
  researchclaw run --config "$cfg" \
  --from-stage EXPERIMENT_RUN --to-stage ITERATIVE_REFINE \
  --output "artifacts/$run" > "$task/$run.log" 2>&1

# LLM 호출이 실패하면 AutoResearchClaw는 조용히 원래 코드를 다시 돌린다. 코드가 한 번도 안 바뀌었으면 무효로 본다.
changed=0
for v in "$out"/stage-13/experiment_v*/; do diff -rq -x __pycache__ "$out/stage-10/experiment" "$v" >/dev/null || changed=1; done
[ "$changed" = 1 ] || { echo "무효: 13단계에서 코드가 한 번도 바뀌지 않음 (LLM 호출 실패 의심)" | tee -a "$task/$run.log" >&2; exit 1; }
