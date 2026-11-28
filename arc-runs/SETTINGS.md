# 실험 세팅과 결과 (`main-v3`)

Harness²로 AutoResearchClaw의 harness를 개선하고, 개선 전후를 처음 보는 과제에서 비교한다.

- **baseline** = AutoResearchClaw에 처음 harness(H0)를 달아 meta-test 과제에 바로 실행.
- **Harness² 적용** = meta-train 과제 3개로 harness를 고친 뒤(H★) 같은 AutoResearchClaw에 달아 meta-test 과제에 실행.
- meta-test에서는 harness를 고치지 않는다. 양쪽 모두 과제당 실행 1회(수정 3회)를 3번 반복한다.
- 두 쪽의 차이는 harness뿐이다. AutoResearchClaw 코드, 설정, LLM, 출발 코드, 데이터는 같다.

| 구분 | 과제 | 폴더 |
|---|---|---|
| meta-train | CIFAR-10 정확도 | `cifar10-acc/` |
| meta-train | CIFAR-10 파라미터 수 (val_acc ≥ 0.50) | `cifar10-params/` |
| meta-train | CIFAR-10 도달 step (val_acc 0.50) | `cifar10-steps/` |
| meta-test | EuroSAT 정확도 | `eurosat-acc/` |
| meta-test | Tiny Shakespeare val loss | `shakespeare/` |

## 환경

| 항목 | 값 |
|---|---|
| conda 환경 | `agi-harness2` (python 3.11, torch 2.15.0+cu132) |
| AutoResearchClaw | v0.5.0 (원본 commit `be4ba47`)을 고친 것. `<저장소>/AutoResearchClaw` |
| Harness² | 원본 commit `6868817`, 수정 없음. 시스템 `python3.12`로 설치 없이 `PYTHONPATH`로 쓴다 |
| GPU | Slurm으로만 사용: `srun --gres=gpu:1` (RTX 3090 1장) |
| Codex CLI | 0.172.0, `CODEX_HOME=$HOME/.codex-agi`, 모델 `gpt-6.1-terra` |
| acpx | 0.23.0, Codex 어댑터는 `acpxrc.json`에서 `@agentclientprotocol/codex-acp@2.12.1`로 지정 |
| 추론 강도 | high (`acpx-paced.sh`가 세션마다 첫 프롬프트 전에 설정, `ACPX_EFFORT`로 변경 가능) |
| 호출 간격 | `acpx-paced.sh`: 프롬프트 사이 최소 20초, 429면 300초 쉬고 최대 7번 재시도 |

- acpx 기본 어댑터로는 `gpt-6.1-terra`가 `model_not_found`로 거부된다. 실행하는 폴더마다 `.acpxrc.json`이 있어야 하며 `refine-only.sh`가 복사한다.
- Codex는 프롬프트를 몇 초 간격으로 연달아 보내면 429를 내고 약 9분간 막는다.
- LLM 호출이 실패하면 AutoResearchClaw는 오류 없이 원래 코드를 다시 돌린다. 그래서 `refine-only.sh`는 13단계에서 코드가 한 번도 안 바뀐 실행을 "무효"로 처리한다.

## 과제

AutoResearchClaw의 12단계(출발 코드 실행)와 13단계(코드 수정 반복)만 돌린다.

```bash
./refine-only.sh <과제 폴더> <실행 이름> [harness 폴더]
```

- `<과제 폴더>/seed/`의 출발 코드를 10단계 결과물 자리에 넣고 `--from-stage EXPERIMENT_RUN --to-stage ITERATIVE_REFINE`로 실행한다.
- 예산: 출발 코드 학습 1회 + 수정 3회(`max_iterations: 3`, 수정 1회 = 학습 1회). 그중 최고 val 값이 그 실행의 점수다.
- harness 폴더는 `<과제>/artifacts/<실행>/codex-cwd/`에 복사되고, 13단계의 Codex가 그 폴더에서 일한다.
- 과제 파일의 `@AGI_ROOT@`는 저장소 위치이며 실행할 때 채워진다.

| 과제 폴더 | 점수 | 규칙 요약 | `time_budget_sec` |
|---|---|---|---|
| `cifar10-acc` | `val_acc` 최대화 | train 5,000 / val 10,000, 10 epoch 이하 | 300 |
| `cifar10-params` | `params` 최소화 | 파라미터+버퍼 원소 수. val_acc < 0.50이면 10억 | 300 |
| `cifar10-steps` | `steps` 최소화 | val_acc가 처음 0.50 이상으로 측정된 step. step당 이미지 64장 이하 | 600 |
| `eurosat-acc` | `val_acc` 최대화 | 32×32로 축소, train 5,000 / val 10,000, 10 epoch 이하 | 300 |
| `shakespeare` | `val_loss` 최소화 | 글자 단위, 90/5/5 분할, 학습 300초 고정 | 600 |

- 공통: 사전학습 가중치·외부 데이터 금지, test 분할 사용 금지. 전체 규칙은 각 과제의 `prompts.refine.yaml`에 있다.
- 과제 config 공통: `llm.acp.tools: true`, `max_turns: 40`, `timeout_sec: 1800`, `max_refine_duration_sec: 7200`.

## AutoResearchClaw 수정 내용

12–13단계가 쓰는 코드와 프롬프트만 남겼다(275개 파일 → 27개 파일, 약 7,000줄).

| 파일 (`researchclaw/`) | 역할 |
|---|---|
| `cli.py` | `researchclaw run --config --output [--from-stage --to-stage --skip-preflight]`만 있다 |
| `pipeline/runner.py` | 12 → 13단계 실행, 체크포인트, 요약, lesson 추출 |
| `pipeline/executor.py` | 단계 입출력 확인, LLM·프롬프트 준비 |
| `pipeline/stage_impls/_execution.py` | 12단계(실험 실행), 13단계(수정 반복) |
| `pipeline/_helpers.py` | 응답에서 파일 추출, 지표 파싱, 실행 문제 감지 등 |
| `experiment/sandbox.py`, `factory.py`, `validator.py`, `harness_template.py` | 로컬 subprocess 실행, 코드 검증 |
| `llm/acp_client.py`, `client.py` | acpx 호출. `provider: acp`만 지원 |
| `prompts/shared.py`, `manager.py` | 프롬프트 2개(`iterative_improve`, `iterative_repair`)와 YAML 덮어쓰기 |
| `evolution.py` | lesson 추출·저장 (이번 실험에서는 쓰지 않음) |

원본 동작과 다른 점:

- **결과 피드백**: 각 수정본의 실행 결과(채택 여부, metrics, stdout/stderr 끝부분)를 다음 수정 요청에 넣는다. 원본은 12단계 결과만 반복해서 넣는다.
- **조기 종료 없음**: "2회 연속 개선 없으면 종료"를 지워 항상 3회 수정한다.
- **파일 이름 유지**: `main.py` 없는 답의 첫 파일을 `main.py`로 바꿔 넣던 동작을 지웠다.
- **도구 허용**: `llm.acp.tools: true`면 13단계의 Codex가 작업 폴더에서 파일 읽기·명령 실행을 한다. 원본은 "도구 금지, 텍스트만"이라 harness의 skill·script가 읽히지 않는다.
- baseline도 이 수정본으로 돌린다.

## Harness² 연결 (`h2arc/`)

- `h0/AGENTS.md`: 처음 harness(H0). AutoResearchClaw 13단계 프롬프트에서 과제와 무관한 역할·지시 문장을 옮긴 것이다. `prompts.refine.yaml`에는 과제 내용과 고정 규칙만 남겼다.
- `adapter.py`
  - `ArcAdapter`: 과제 1회 실행 = `refine-only.sh` 1회.
  - `CodexProposer`: Harness²의 수정·선택·경험 정리 세션을 `codex exec`로 실행한다.
  - 수정 범위: `AGENTS.md`, `.agents/skills/`, `scripts/`. hook은 acpx를 거치면 실행되지 않고 sub-agent는 설치 경로가 없어 닫았다.
  - 개선 세션 입력에 agent의 도구 호출 기록을 넣는다(`agent_actions`, Codex 세션 기록에서 추출).
  - 경험 정리 프롬프트에 `REPEAT_RULE`을 붙였다: 내용이 같은 harness 3개 이상의 반복 실행이 base 실행들과 안 겹치면 효과로 인정.
- `run.py`: meta-train. 과제 i의 출발 harness는 과제 i-1에서 선택된 harness다. Harness² 논문은 과제마다 H0에서 출발하고 library만 넘기는데, 여기서만 다르다(library도 같이 쌓는다).
- `meta-test.sh`: 과제마다 H★ 3번, H0 3번 실행. Harness²는 부르지 않는다.
- `main-v3.sh`: meta-train(k=3, 순차) → meta-test.
- 다섯 과제는 모두 한 도메인(`training`)이다. Harness² library가 도메인별이라, 나누면 이미지 과제의 경험이 Shakespeare로 넘어가지 않는다.

공정성 장치:

- `acpx-paced.sh`가 Codex 프로세스에만 `CUDA_VISIBLE_DEVICES=`를 준다. 점수를 재는 실행은 GPU를 그대로 쓴다.
- 고정 규칙에 "명령 실행은 짧은 점검용이고, 직접 학습시켜 설정을 고르지 않는다"를 넣었다.
- 실행 뒤 Codex 세션 기록에서 실행한 명령을 뽑아 검사했다.

## 결과 (2026-11-28, 20:25 시작, meta-train 22:44 종료, meta-test 23:57 종료)

실행별 최고 val 값이다.

meta-train:

| 과제 | 출발 harness 3개 | 최종 후보 c1–3 (선택) |
|---|---|---|
| cifar10-acc ↑ | 0.747 / 0.780 / 0.788 | 0.777 / 0.784 / 0.777 (c2) |
| cifar10-params ↓ | 8,869 / 8,869 / 6,912 | 8,967 / 6,918 / 6,619 (c3) |
| cifar10-steps ↓ | 213 / 182 / 114 | 106 / 117 / 164 (c1) |

- harness는 `cifar10-acc`에서만 바뀌었다: `AGENTS.md`에 "For training-code rewrites, use the `training-rewrite` skill." 한 줄과 `.agents/skills/training-rewrite/SKILL.md`(결과와 코드 대조, 한 번에 하나씩 변경, 데이터·지표 점검, 문법 확인 후 전체 파일 반환). 과제별 모델 구조·수치는 없다.
- `cifar10-params`, `cifar10-steps`는 개선 세션이 전부 KEEP_BASE였다(params의 inv1만 1회 수정, 채택 안 됨). 두 과제의 표는 같은 harness를 6번 돌린 값이다. H★ = `cifar10-acc`의 c2 (`h2-runs/main-v3/final-harness`).
- library는 비어 있다. 경험 정리가 세 과제 모두 NO_ENTRY였다(판정 "confounded").

meta-test:

| 과제 | baseline (H0) | Harness² 적용 (H★) |
|---|---|---|
| eurosat-acc ↑ | 0.905 / 0.925 / 0.911 | 0.897 / 0.872 / 0.902 |
| shakespeare ↓ | 1.398 / 1.399 / 1.377 | 1.411 / 1.410 / 1.384 |

- `eurosat-acc`: 범위가 겹치지 않고 H★가 낮다. `shakespeare`: 범위가 겹친다(차이 없음).
- 48개 실행 모두 수정 3회를 채웠고 오류·무효는 없다.
- 도구 호출은 총 177회다. H0 실행은 0회, H★ 실행은 실행당 4–6회. python 호출은 전부 문법 확인(`py_compile`/`ast.parse`)이나 파일 문자열 치환이고 학습을 돌린 실행은 없다.

`eurosat-acc`에서 H★가 낮은 이유(코드와 점수를 대조한 것이며 재실행으로 확인하지 않음):

- 6개 실행 모두 같은 방법으로 수렴했다(ResNet-18을 처음부터 학습, 뒤집기·회전 augmentation, AdamW lr 0.001). 점수 차이는 batch size와 맞물린다. epoch가 10으로 고정이라 batch가 작을수록 업데이트가 많다.

| batch | baseline (H0) | H★ |
|---|---|---|
| 128 | 0.882 / 0.896 / 0.898 | 0.866 / 0.869 / 0.872 / 0.869 / 0.870 / 0.869 / 0.875 |
| 64 | 0.900 / 0.901 / 0.905 / 0.905 / 0.911 | 0.897 / 0.902 |
| 32 | 0.925 | — |

- H★ 쪽은 수정 9번 중 7번이 batch 128이었고, skill의 "한 가지만 겨냥해 바꿔라" 때문에 수정 폭이 작았다(한 번에 2–25줄, baseline은 18–143줄). 수정 기회가 3번뿐이라 손해였다.

## 한계

- 조건당 3회, 실행당 seed 1개다. 같은 코드의 seed 간 편차는 재지 않았다.
- 점수는 수정된 코드가 스스로 출력한 val 값이다. 공식 test set 평가와 외부 채점은 하지 않았다.
- baseline은 원본이 아니라 위 수정이 들어간 AutoResearchClaw다.
- GPU를 가려도 CPU로 작은 학습은 가능하다. 규칙 문장과 사후 검사로만 막았다.
- Harness² 논문의 다른 방식(meta-test 과제마다 library를 보고 실행 없이 harness를 한 번 고쳐 쓰는 것)은 하지 않았다.
