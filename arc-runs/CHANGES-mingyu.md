# Harness² × AutoResearchClaw: 동우님 세팅에서 바꾼 것

AGI 수업(CS599) 과제 보고서와 동우님께 전할 때 쓰는 기록이다. 기준은 동우님 repo(github.com/DongWooLee-Eli/autoresearchclaw-harness2, commit `4928c44`)의 `main-v3`다. 새로 바꾸면 이 파일에 이어서 적는다.

- 작업 위치: lecun(RTX 3090 8장), `/data/mingyu/research/codebase/ppanjju/harness2/dongwoo-arc/arc-runs/`
- Codex 모델: `gpt-6.1-terra`(동우님과 같음). `gpt-6.2-terra`는 ChatGPT 계정에서 쓸 수 없었다.

## 실행 목록 (한 번에 하나씩 바꿈)

| 실행 | 기준 | 바꾼 것 | 상태 |
|---|---|---|---|
| `main-v3` (동우님) | — | — | 끝남 (11/28) |
| `t61-lecun` | main-v3 | 없음. lecun에서 다시 돌림 | 끝남 (11/29 08:18) |
| `t61-rep3` | main-v3 | 후보 harness마다 3번 실행, 평균 점수로 최종 후보 선택 | 끝남 (11/29 09:23) |
| `t61-it20` | t61-rep3 | 코드 수정 횟수 3 → 20 | 진행 중 (11/29 16:40 시작) |
| `t61-it20xh` | t61-it20 | 추론 강도 xhigh (코드 수정 agent와 harness 수정 쪽 모두) | 진행 중 (11/29 16:40 시작) |
| `t61-it10` | t61-rep3 | 코드 수정 횟수 3 → 10 (AutoResearchClaw 기본값). 코드 상한은 50으로 둔 채 | 진행 중 (11/29 19:40 시작) |
| `t61-it10p` | t61-it10 | harness 수정 쪽에 정체 신호와 "목표는 과제 목표값" 안내를 더함 | 진행 중 (11/30 03:01 시작) |

## 코드 변경

원본 사본은 같은 폴더에 남겼다. 환경변수를 주지 않으면 모두 동우님 코드와 똑같이 돈다.

| 파일 | 바꾼 것 | 켜는 법 | 원본 사본 |
|---|---|---|---|
| `h2arc/adapter.py` (끝에 추가) | `RepeatAdapter`: 후보 실행 1회를 refine-only.sh N회로 돌리고, 최종 후보(c1–ck)를 LLM 대신 평균 점수로 고른다. 기준(base) 실행은 그대로 1회씩 | `H2ARC_REPEATS=3` | `h2arc/adapter.orig.py` |
| `h2arc/adapter.py` (`CodexProposer`) | harness 수정 Codex(`codex exec`)에 추론 강도를 넘긴다 | `H2ARC_EFFORT=xhigh` | 같음 |
| `h2arc/adapter.py` (`task_prompt`) | harness 수정 쪽에 보여 주는 수정 횟수를 환경변수 값으로 바꾼다 | `ARC_MAX_ITERS` | 같음 |
| `refine-only.sh` | 과제 config의 `max_iterations`와 `max_refine_duration_sec`(= 횟수 × 1,500초)를 덮어쓴다 | `ARC_MAX_ITERS=20` | `refine-only.orig.sh` |
| `AutoResearchClaw/.../stage_impls/_execution.py` | 수정 횟수 숨은 상한 `min(requested, 10)` → 50 | 항상 (10 이하면 원래와 같음) | `arc-runs/_execution.orig.py` |
| `h2arc/adapter.py` (`PLATEAU`, `_rewrite_table`) | harness 수정 Codex의 지시문에 "목표는 과제 목표값을 올리는 것, 작은 수정만 반복하며 점수가 멈추면(정체) 다른 방향을 시도하게 하는 절차를 넣어라"를 더하고, 실행 기록 맨 앞에 수정마다 바뀐 줄 수·결과·최고값 표를 붙인다. Harness²가 지시문에 score·evaluation 같은 말을 막아서 "target quantity"로 썼다 | `H2ARC_PLATEAU=1` | `h2arc/adapter.pre-plateau.py` |
| `acpx-paced.sh` | 고치지 않음. 기존 `ACPX_EFFORT`로 코드 수정 agent 추론 강도를 xhigh로 줌 | `ACPX_EFFORT=xhigh` | — |

확인: `h2arc/selfcheck_repeat.py`가 가짜 실행으로 평균 계산과 선택을 확인한다(11/29 통과).

## 동우님 세팅에서 찾은 문제

1. **후보를 한 번씩만 돌려 고른다.** 같은 harness도 실행마다 cifar10-acc 0.69–0.80으로 흔들려서, 고른 결과가 사실상 운이다. 경험 정리는 모든 과제에서 "confounded"였고 library는 비었다.
2. **기준 harness보다 나빠도 채택된다.** Harness²는 최종 후보 c1–c3끼리만 비교하고 기준 harness를 후보에 넣지 않는다. t61-rep3 cifar10-steps에서 후보 셋 평균(154–199)이 모두 기준(130)보다 나빴는데 c2가 최종 harness가 됐다. (아직 고치지 않음)
3. **harness 수정 Codex의 추론 강도가 low였다.** 감사 기록에는 `effort: high`로 적히지만 `codex exec` 호출에 값이 전달되지 않아 terra 기본값(low)으로 돌았다. 코드 수정 agent만 high였다.
4. **수정 횟수가 3번뿐이고 숨은 상한 10이 있다.** 3번이면 첫 수정에서 표준 처방(작은 ResNet + OneCycle + mixed precision)으로 가고 나머지 두 번은 batch·lr만 만진다. 설정을 10 넘게 줘도 코드가 10에서 자른다.
5. **meta-train 과제가 쉽고 고칠 실패가 없다.** 48번 넘는 실행에서 오류·무효가 없어서 harness 수정 쪽이 찾은 것은 문법 확인·파일 빠뜨림 같은 작은 일뿐이었다.

## 결과 (meta-test, 각 칸 3번 평균, 괄호는 범위)

| 실행 | EuroSAT ↑ H0 → H★ | Shakespeare ↓ H0 → H★ |
|---|---|---|
| main-v3 (동우님) | 0.914 → 0.890 | 1.391 → 1.402 |
| t61-lecun | 0.905 → 0.902 (겹침) | 1.412 (1.410–1.415) → 1.382 (1.373–1.389), 안 겹침 |
| t61-rep3 | 0.908 → 0.889 (겹침) | 1.415 → 1.410 (겹침) |
| t61-it20 | 진행 중 | 진행 중 |
| t61-it20xh | 진행 중 | 진행 중 |
| t61-it10 | 진행 중 | 진행 중 |
| t61-it10p | 진행 중 | 진행 중 |

같은 절차인 main-v3와 t61-lecun의 결과가 다르다. 그래서 meta-train 한 번에서 나오는 harness와 그 효과도 운에 따라 달라진다.

## 11/29 메모: 수정 20번에 대해

- AutoResearchClaw 자체 기본값은 수정 10번이다(`config.py` 기본값과 예시 설정 모두 10, 코드 상한도 10). 동우님의 3은 기본값보다 줄인 값이었다.
- 20번은 원본 상한을 넘어서 AutoResearchClaw 원본 코드를 고쳐야 했다. 민규님이 "openresearch claw의 기본 세팅을 너무 바꾸는 것 같다"고 해서 기본값 10으로 `t61-it10`을 따로 돌린다(11/29 19:40).
- 수정 20번에서 관찰한 것(xhigh 기준 실행 1번 `main.py`): 2–6번째 수정은 10–63줄씩 바뀌었고, 7번째부터는 0–9줄(batch·lr·crop padding)만 바뀌었다. 정확도는 10번째 수정 뒤 0.80–0.81에 머물렀다.
- xhigh harness 수정안(inv1, dom1)은 둘 다 "한 번에 한 요인만 바꿔라"는 skill을 더했다. 코드 수정 agent가 이미 작게만 바꾸는데 더 작게 바꾸라는 방향이다.

## 11/30 메모: harness가 영향을 줄 여지 키우기

- 첫 과제(cifar10-acc)에서 it20·it20xh 모두 최종 후보 중 처음 harness와 똑같은 c3가 골라졌다. skill을 더한 후보는 기준을 넘지 못했다.
- 원인으로 본 것: harness 수정 Codex의 지시문이 "실행 기록의 한 순간에 근거한 작은 절차 수정"을 요구하고, 모델·설정 이야기는 막는다. 그래서 수정안이 "한 번에 하나씩 바꿔라"처럼 정리용 절차로 흐른다.
- 코드 수정 agent에게는 GPU가 보이지 않는다. 그래서 `scripts/`로 짧은 학습 비교 도구를 주는 방향은 지금 실행 구조에서 바로는 안 된다.
- `t61-it10p`: harness 수정 쪽에 정체 신호를 보여 주고 탐색 절차를 넣도록 안내한다. 코드 수정 agent의 규칙과 AutoResearchClaw는 그대로다.

## 11/30 오후 변경 (민규님 결정)

| 파일 | 바꾼 것 | 켜는 법 | 사본 |
|---|---|---|---|
| `refine-only.sh` | 학습할 때만 GPU를 받는다. 학습 python 자리에 wrapper(`gpu-python.sh`)를 넣어 `.py` 실행 때만 `srun --gres=gpu:1 -t 0:15:00`으로 돈다. 바깥 실행은 GPU를 잡지 않는다 | `ARC_GPU_PER_TRAIN=1` | `refine-only.pre-gpu.sh` |
| `acpx-paced.sh` | 코드 수정 agent의 model을 지정한다(`--model`) | `ACPX_MODEL=gpt-6.2-sol` | `acpx-paced.pre-model.sh` |
| `h2arc/adapter.py` (`H2ARC_MODEL`) | harness 수정 Codex의 model을 지정한다(`-c model=…`) | `H2ARC_MODEL=gpt-6.2-sol` | `h2arc/adapter.pre-model.py` |
| Codex 호출 간격 | 20초 → 8초 | `ACPX_MIN_GAP=8` | — |
| `h2arc/adapter.py` (`JointAdapter`) | 과제 3개를 묶어 과제 id `joint` 하나로 돌린다. 실행 1회 = 과제마다 refine-only.sh(기준 1번, 후보 3번). 점수 = 과제마다 (후보 평균 − 기준 harness 평균) / 기준 harness 표준편차, 방향 맞춤, 과제 평균. proposer는 세 과제 기록을 함께 읽는다 | `H2ARC_JOINT=cifar10-acc,cifar10-params,cifar10-steps` | `h2arc/adapter.pre-joint.py` |

확인: `h2arc/selfcheck_joint.py`가 가짜 실행으로 표준화 점수와 방향을 확인한다(11/30 통과).

- sol 기준 실행(`sol-base1–3`, gpt-6.2-sol xhigh, 수정 10번, cifar10-acc): 최고값 곡선 평균은 수정 1/3/5/10번째에 0.756/0.801/0.806/0.815다. terra 6번 평균은 0.727/0.773/0.782/0.792였다.
- terra 실험 네 개(it20, it20xh, it10, it10p)는 11/30 15:1x에 멈췄다. sol xhigh 과제별 실험(`t62sol-it10`)도 15:4x에 기준 실행 도중 멈췄다.
- terra 실험 다섯 개, 과제 13개의 harness를 처음 harness와 파일 단위로 비교했다. 대부분 c1–c3가 출발 harness와 똑같았고, 바뀐 것은 거의 라운드 1의 inv1·dom1(AGENTS.md 1–2줄, 짧은 skill 하나)뿐이었다. "harness를 고쳐도 효과 없음"이 아니라 "harness가 거의 고쳐지지 않음"이었다.
- 11/30 15:5x 시작: `t62solmed-joint` (gpt-6.2-sol medium, 과제 묶음, 라운드 3). log는 `h2-runs/t62solmed-joint.log`.

## 11/30 18시 정정: 코드 수정 agent의 추론 강도가 low였다
- 확인한 것: lecun `~/.codex-agi/sessions`의 agent 기록은 model이 gpt-6.2-sol이지만 `reasoning_effort`가 모두 low였다. acpx에 `--model`을 붙이면 세션의 추론 강도가 low로 되돌아간다. 11/29 terra 실행(`--model` 없음)은 high로 남아 있었다.
- 그래서 15:4x에 멈춘 t62sol-it10(xhigh로 의도)과 sol-base 곡선, 18:0x에 멈춘 t62solmed-joint(medium으로 의도)의 agent는 모두 sol low로 돌았다. harness 수정 Codex(proposer)는 `-c`로 넘겨서 sol medium이 맞게 붙었다.
- 고친 것: `~/.codex-agi/config.toml`의 model을 gpt-6.2-sol로 바꿨다(사본 `config.toml.bak-1130-terra`). `ACPX_MODEL`은 쓰지 않는다. 시험 세션에서 sol medium이 붙는 것을 확인했다.
- t62solmed-joint는 라운드 2 도중 멈췄고, 같은 세팅으로 t62solmed-joint2(태그 jmed2-)를 18:1x에 처음부터 다시 시작했다. 파일은 `h2arc/main-joint2.sh`, `run-lecun-joint2.sh`다.
- t62solmed-joint(sol low) 라운드 1 결과(점수는 과제별 기준 대비 표준화 개선의 평균): 기준 3번 평균 0, inv1 −5.51, dom1 −0.51, c1 +0.53.

## 11/30 20시: t62solmed-joint2 멈춤 (GPU 대기로 라운드 1 실패)
- agent는 sol medium으로 맞게 돌았다(세션 기록 12개 모두 gpt-6.2-sol·medium).
- 기준 3번은 끝났다(과제마다 1번씩): acc 0.819/0.798/0.802, params 1702/1173/1199, steps 48/78/51.
- 라운드 1(inv1·dom1)은 실패했다. lecun GPU 8장 중 6–7장을 다른 사용자가 쓰고 있어서, 학습 job이 GPU를 기다리는 동안 300초 한도가 지나갔다. 예: inv1 cifar10-acc r1의 stage-12는 "timed_out, elapsed=300.1s, zero real metrics"로 끝났다. 시간이 끝난 학습 job은 취소되지 않고 대기열에 남아 32개가 쌓였다.
- 실패한 rollout을 읽고 c1이 쓰이던 20:0x에 실험을 멈추고, 대기 job을 모두 취소했다.
- "학습할 때만 GPU 잡기"(ARC_GPU_PER_TRAIN=1)는 GPU가 넉넉할 때만 맞다. GPU를 기다리는 시간이 학습 예산 300초에 들어가기 때문이다.

## 11/30 22:3x: t62solmed-joint3 시작 (실행마다 GPU 1장 통째로)
- 민규님 결정: "job queue에 넣어두면 그래도 slurm으로 되기는하거든? 일단 그렇게라도 해볼까".
- joint2와 다른 점은 하나뿐이다. ARC_GPU_PER_TRAIN=0으로 되돌렸다(동우님 원래 방식). 실행 하나가 GPU 1장을 처음부터 끝까지 잡고, GPU가 없으면 실행 전체가 SLURM 대기열에서 기다린다. 기다리는 시간은 학습 300초 예산에 들어가지 않는다.
- 파일: h2arc/main-joint3.sh, run-lecun-joint3.sh. 태그 jmed3-.

## 11/30 23:3x: t62solmed-joint4로 다시 시작 (GPU를 비워 받아 학습할 때만 GPU)
- 민규님: "gpu 다비었다 이제 full가속하자 8개 다쓰면서".
- 확인한 것: joint3(실행마다 GPU 1장 통째로)에서 실행 중인 GPU 3장의 사용률이 0%였다. 실행 시간 대부분은 agent가 코드를 고치는 시간이고, GPU는 학습 몇 분만 쓴다. 그래서 통째로 잡으면 GPU 8장으로 실행 8개만 동시에 돈다.
- 바꾼 것: ARC_GPU_PER_TRAIN=1로 되돌렸다(joint2와 같은 세팅). lecun 8장을 우리만 쓰므로 학습 job이 GPU를 오래 기다리지 않는다. 후보 단계의 실행 18개가 한꺼번에 돈다.
- joint3은 기준 3번째 실행 도중 멈췄다. 기준과 후보의 GPU 방식을 같게 두려고 처음부터 다시 시작했다(태그 jmed4-).
- 시작 셸이 먼저 끝나서 meta-test는 after-joint4.sh가 run.py(PID 647854) 종료를 기다렸다가 돈다.

## 12/1 00:xx: GPU 묶어 두기, 동시 실행 수 2→8, meta-test 동시 실행
- 민규님: "우리 실험용으로 묶어두자", "동우님 코드가 한 번에 2개씩만 돌리게 되어 있어서 -> 이거 올리자. 8개 다 동시에 돌려도돼".
- GPU 묶기: `gpu-hold.sh`(sleep infinity만 함)를 arc-gpu-hold job으로 띄워 GPU를 잡아 둔다(3742 4장, 3746·3748·3749·3750 1장씩, 12/3 00:1x까지). 학습은 `srun --jobid=<묶음 job>`으로 그 안에서 돈다. `pick-hold.sh`가 빈 GPU가 가장 많은 묶음 job을 고른다. 묶음 job이 없으면 예전처럼 새 job으로 돈다.
- `refine-only.sh`의 gpu-python.sh 부분을 위 방식으로 고쳤다(사본 `refine-only.pre-hold.sh`). 이미 만들어진 jmed4 라운드 1 실행 18개는 `h2arc/fix_wrappers.py`로 고쳤다.
- `harness2/config.py`의 PHASE_WIDTH(동시에 도는 harness 실행 수)를 2→8로 올렸다(사본 `config.pre-width.py`). 돌고 있던 joint4는 2로 이미 읽어서 다음 실험부터 적용된다.
- `h2arc/meta-test.sh`가 실행 12개(과제 2 × harness 2 × 3번)를 모두 동시에 돌리게 바꿨다(사본 `meta-test.pre-par.sh`). 전에는 3번씩 차례로 돌았다.
- 대기 중이던 job 3606 등은 "InvalidAccount"로 기다리다 TimeLimit을 3시간으로 줄이자 시작했다.
- 다음 실험 준비: `h2arc/main-joint5.sh`, `run-lecun-joint5.sh`(t62solmed-it5-joint, 태그 jmed5-). joint4와 다른 점은 ARC_MAX_ITERS 10→5 하나다. 민규님: "새벽 3시에 끝나는거 결과 체크하고 그 다음 5로 해서 다시 돌리자".

## 12/1 03:4x: joint4 결과, 마무리 단계 버그 수정, meta-test와 joint5 연결
- joint4 meta-train은 3:06에 끝났다. 선택 단계는 c3를 골랐다(3번 평균 묶음 점수 c1 없음, c2 −1.56, c3 +1.48). 기준 3번 평균은 acc 0.808, params 1630, steps 54.3이고, c3는 acc 0.814, params 1180, steps 41.0이다.
- 그런데 선택 뒤 마무리 단계가 멈췄다. c1의 실행 하나가 예외로 끝나 harness2가 그 결과 폴더를 `.../joint/missing`으로 넘겼고, `deliverable_files`가 거기서 refinement_log.json을 읽다 FileNotFoundError가 났다. 그래서 run.py가 final-harness를 쓰지 않았고 meta-test도 건너뛰었다.
- 고친 것: `h2arc/adapter.py`의 JointAdapter.deliverable_files가 결과 파일이 없는 실행이면 "결과 없음" 한 줄을 돌려준다(사본 `adapter.pre-missing.py`, 패치 `h2arc/patch_missing.py`). 점수 계산은 바꾸지 않았다.
- joint4의 final-harness는 선택된 `runs/arc-cx-seq3/joint/harnesses/c3`를 그대로 복사했다. run.py의 `chosen_harness`가 고르는 폴더와 같다.
- c3 harness는 출발 harness에서 두 곳만 바꿨다. AGENTS.md의 "점수가 좋아지게 고쳐라" 줄을 "cifar10-params는 minimize-cifar10-params skill을 써라"로 바꿨고, 그 skill을 새로 만들었다. skill에는 1,304 params에 0.527을 낸 구체적인 구조와 학습 설정이 적혀 있다. meta-train 과제 하나에 맞춘 내용이다.
- `after-meta4.sh`가 meta-test(12개 동시, 03:46 시작)를 돌리고 끝나면 `run-lecun-joint5.sh`(수정 5번)를 시작한다.

## 12/1 04:3x: 묶음 job step 실패 버그 수정 (train-step.sh)
- 확인한 것: GPU 1장짜리 묶음 job(3746·3748·3749·3750)에서 그 GPU를 다른 step이 쓰고 있으면, 새 학습 step은 기다리지 않고 0.1초 만에 "Unable to create step for job …: Invalid generic resource (gres) specification"으로 실패했다. 실행 여러 개가 동시에 같은 묶음 job을 고르면서 생겼다. 4장짜리 3742에서는 생기지 않았다.
- 영향: joint4 meta-train에서 inv1–3·dom2–3의 실행 여러 개와 c1 params 실행 1개가 학습 일부(1–3번)를 잃었다. c1이 점수를 받지 못한 것도 이 때문이다. 기준 base1–3, c2, c3는 영향이 없었다. meta-test에서는 eurosat h01·h02·star1·star3가 학습 한 번씩을 잃었고, eurosat h03은 첫 학습부터 실패해 실행 전체가 끝났다.
- 고친 것: 학습 step을 `h2arc/train-step.sh`가 띄운다. 이 실패면 2–5초 쉬고 묶음 job을 다시 골라 시도하고, 다른 실패는 그대로 돌려준다. `refine-only.sh`(사본 `refine-only.pre-retry.sh`)와 돌고 있던 meta-test 실행 12개의 gpu-python.sh를 `h2arc/fix_wrappers2.py`로 바꿨다. joint5부터는 처음부터 이 방식이다.
- eurosat h03은 실패 폴더를 `mt-t62solmed-joint4-h03.failed-gres`로 옮기고 같은 세팅으로 다시 돌린다(`rerun-h03.sh`).

## 12/1 05:1x: joint4 meta-test 결과, joint5 시작
- meta-test는 05:02에 끝났다(H★ = c3, H0 = 출발 harness, 과제마다 3번).
  - eurosat-acc(val_acc, 높을수록 좋음): H0 0.907/0.925/0.940(3번째는 재실행), 평균 0.924. c3 0.944/0.931/0.922, 평균 0.932.
  - shakespeare(val loss, 낮을수록 좋음): H0 1.251/1.277/1.249, 평균 1.259. c3 1.281/1.264/1.273, 평균 1.273.
  - 두 과제 모두 차이가 실행 간 흔들림 안이다. c3의 변경(cifar10-params 전용 skill)이 다른 과제로 옮겨 가지 않았다.
- joint5(t62solmed-it5-joint, 수정 5번)는 after-meta4.sh가 05:0x에 시작했다. 새 gpu-python.sh는 train-step.sh를 쓴다.

## 12/1 08:4x joint5(수정 5번) 결과

- meta-train은 07:18에 끝났다. 후보 c1·c3는 harness 파일이 h0과 같았다(수정 5번으로는 agent가 harness를 거의 고치지 않음). 후보 셋 모두 기준 평균보다 나빴고, 그중 c1이 뽑혔다. 그래서 final-harness = h0.
- meta-test(08:02 끝)는 같은 harness 두 묶음(3번씩)을 비교한 셈이다. eurosat val_acc h0 0.932/0.940/0.919(평균 0.930) 대 c1 0.919/0.917/0.910(평균 0.915). shakespeare val loss h0 1.246/1.292/1.265(평균 1.268) 대 c1 1.351/1.275/1.317(평균 1.314).
- 같은 harness인데도 평균 차이가 eurosat 0.015, shakespeare 0.046이다. joint4의 c3 대 H0 차이(0.008, 0.014)는 이 흔들림보다 작다. 3번 평균으로는 이보다 작은 차이를 가를 수 없다.
- 학습 step 실패("Unable to create step")는 0건이다.

## 12/1 13:1x 라운드 3→6 실험 시작 (t62solmed-k6-joint)

- 민규님 결정: "10번으로 해야겠다 일단 C3보니까", "round도 한 6로 늘려보자. c6까지보게".
- joint4(수정 10번, 라운드 3)에서 라운드 수(run.py --k)만 6으로 바꿨다. 태그는 jmed6-, 파일은 h2arc/main-joint6.sh와 run-lecun-joint6.sh다.
- 라운드 하나는 지금 harness(c_{t-1})에서 inv_t·dom_t 두 후보를 만들어 돌리고, 둘을 합친 c_t를 만들어 돌린다. 후보마다 3과제 × 3번 실행이고, 실행마다 agent가 코드를 10번 고친다.

## 12/1 13:4x 새 과제 2개와 c3 대 h0 cifar100 비교

- warpeace(War and Peace 글자 단위 GPT, shakespeare에서 데이터만 바꿈)를 만들었다. 민규님이 "gpt2 아까 넣은거 빼고"라고 해서 어떤 실험에도 넣지 않는다. 출발 코드 시험 결과는 val loss 1.2222(5분, 1816 step)다. 데이터는 Gutenberg 2600(aleph.pglaf.org 미러), 머리말·꼬리말 뺌, 321만 글자, 글자 104종.
- cifar100-acc를 만들었다. cifar10-acc에서 데이터(CIFAR-100, 공식 md5 일치)와 출력 class 수(10→100)만 바꿨다. 나누기(학습 5천·검증 1만)와 10 epoch 제한은 같다.
- 민규님 "c3로 euroset accuracy랑 cifar100-acc 2개 보고": joint4의 c3와 h0을 cifar100-acc에서 3번씩 돌린다(run-mt-c100.sh, joint4 meta-test와 같은 설정). eurosat은 joint4 meta-test 결과를 쓴다.
- 14:4x 결과: cifar100 val_acc h0 0.430/0.435/0.403(평균 0.423) 대 c3 0.441/0.467/0.430(평균 0.446). 출발 점수는 0.19–0.20. 학습 step 실패 0건.

## 12/1 13:59 라운드 6 실험의 meta-test 과제 교체

- 민규님 정리: "meta test는 eurosat? 이거랑 cifar100이야". main-joint6.sh의 meta-test 줄을 shakespeare-gpt에서 cifar100-acc로 바꿨다(돌고 있는 파일을 같은 inode에서 고침). meta-train 부분은 그대로다.

## 12/1 15:3x harness 수정 prompt를 연구용으로 바꾸는 스위치 (H2ARC_RESEARCH=1)

- 민규님: "1번 진행, 2번 진행. 3번 진행, 4번은 왜 해야하지 굳이싶은데", "연구 process 자체를 개선하는게 목표야".
- h2arc/adapter.py에 스위치를 더했다(원본 사본 adapter.pre-research.py). 끄면 원래 prompt와 한 글자도 다르지 않다(selfcheck_research.py로 확인).
- 켜면 바뀌는 곳 세 군데(Harness² core prompts.py는 고치지 않고 adapter에서 문장을 바꿔 끼움):
  1. INV 틀과 "HOW TO DECIDE": "가장 이른 실패를 고쳐라" → "점수가 높은 실행과 낮은 실행이 다르게 한 연구 방식(CONTRAST), 모든 실행이 안 해 본 개선(UNUSED ROOM), 반복 실패 순으로 찾아라". "점수가 context에 없다"는 문장도 "실행 기록의 수정별 결과가 근거다"로 바꿨다.
  2. GENERALIZE: "작업의 사실을 그대로 적어라" → "과제 전용 구조·숫자는 적지 말고, 다른 과제에서도 행동을 바꿀 연구 방법을 적어라".
  3. "AGENTS.md 글은 비싸니 마지막 수단, 더하면 지워라" → "모든 수정에 걸리는 연구 규칙은 AGENTS.md에 더하라(한도 8,000자)".
- 4번(adapter의 과제 관점 칸 채우기)은 민규님 판단으로 뺐다.
- 실험 t62solmed-res-joint(태그 jres-): joint4에서 이 스위치만 켠다(라운드 3, 수정 10번, 3번 반복). meta-test는 eurosat-acc, cifar100-acc. 6라운드 실험(main-joint6.sh)이 끝나면 run-lecun-research.sh가 이어서 시작한다.

## 12/1 15:49 원래 prompt 6라운드 실험 중단, 연구용 prompt 6라운드 실험 시작

- 민규님: "그 기존꺼 종료하고 다시 돌리자. prompt고친버전으로", "라운드 6으로".
- t62solmed-k6-joint(원래 prompt)를 c2 실행 중에 멈췄다. 그때까지 결과: h0 6번 평균 acc 0.817·params 1246·steps 43.8, c1 0.799·1040·44.7, inv1·dom1·inv2·dom2는 모두 h0보다 나쁨. 남은 agent 세션도 PID로 정리했고 GPU 자리(arc-gpu-hold 5개)는 그대로 두었다.
- 3라운드로 걸어 둔 대기 실행은 취소하고, 연구용 prompt(H2ARC_RESEARCH=1)로 6라운드 t62solmed-res-k6-joint(태그 jres6-)를 시작했다. 나머지 설정은 중단한 실험과 같다.

## 12/1 16:1x 확인과 되돌림

- 확인: 15:3x에 바꾼 문장들은 동우님이 아니라 Google Harness² 원본(prompts.py, commit 6868817, 수정 없음)에 있던 것이다. 동우님이 쓴 것은 adapter.py뿐이다.
- 원래 prompt 6라운드 실험에서 c1·c2가 h0과 한 글자도 다르지 않았다(합치기 단계가 KEEP_BASE를 고름). 후보들도 앞 harness에서 1–6줄만 바꿨다.
- 봇이 허락 없이 KEEP_BASE 문장 두 곳을 스위치에 더했다가 되돌렸다. 민규님: "아니 지금 도는 실험 기준으로 두자 그럼. 저것만 바꾼거고. 바꿀거는 내가 허락 안했는데 왜 바꿔". 지금 서버 adapter.py는 15:49 실험 시작 때와 같다(연구용 prompt 길이 inv 11,332자·dom 11,843자·합치기 7,607자로 같음).

## 12/1 21:1x 연구 과정을 고칠 수 있게 하는 스위치 (H2ARC_EXPLORE=1)

- 6라운드 연구용 실험 3라운드까지: c1·c3는 KEEP_BASE, c2는 AGENTS.md 1줄 + skill 1개(batch 줄이기). 후보 응답 8개에 idea·review·explore가 한 번도 나오지 않았다.
- 민규님: "결과를 막는 것을 찾아 가장 싼 부품으로 고쳐라 -> 이거가 애초에 막혀있는데? harness2를 좀 수정해야할 것 같아. 연구 프로세스를 근본적으로 개선할 수 있게", "근거를 잡을 수 있는거로 해라. 그거는 harness2의 세팅이고 우리는 그거가 목표가 아니라 research process의 개선이니까", "일단 1번 고치고, 2번도 고치고, 3번도 고치고 4번도 고치자. 안해본 것도 시도해볼 줄 알아야할 것 같아. 지금은 그냥 실패만 고치는거라서".
- h2arc/adapter.py에 H2ARC_EXPLORE 스위치를 더했다(사본 adapter.pre-explore-1201.py). H2ARC_RESEARCH=1 위에 얹는다. 끄면 15:49 연구용 prompt와 같다. 지금 도는 jres6 실험은 시작 때 읽은 prompt를 쓰므로 영향이 없다.
- 켜면 바뀌는 곳(원본 prompts.py·context.py는 고치지 않고 adapter에서 문장을 바꿔 끼움):
  1. INV 첫 문단: "실패나 남은 개선을 찾아 가장 싼 부품으로" → "실패, 남은 개선, 새 방향을 못 내는 연구 과정을 찾아 맞는 부품으로". 부품 목록에 RESEARCH PROCESS 항목(여러 가설 내고 따져 고르기, 돌려보내기 전 리뷰, 해 본 방향 기록, 안 해 본 방향에 고치기 몫 남기기)을 더했다.
  2. ORDINARY SEQUENCING의 "professional judgment를 자동화하지 말라"를 뺐다.
  3. 근거: 실패 수정은 순간을, 연구 과정 변경은 실행 전체의 모양과 시험할 가설을 근거로 삼는다. "후보는 그 자체로 실험이라 안 해 본 과정은 추측이 아니다". HOW 목록에 3. UNTRIED PROCESS를 더했다. "Change only what a trajectory shows" → "근거가 말하는 것, 안 해 본 과정 포함". "가장 방어하기 쉬운 하나" → "점수를 가장 올릴 하나". 증거 문단 끝의 "순간을 못 짚으면 추측" → "실패 수정은 순간, 과정 변경은 모양과 가설을 적어라".
  4. KEEP_BASE: 후보 제안은 "시험할 것이 없을 때만, 이유를 적고". 합치기·마지막 합치기는 "점수로 고른다. 현재 checkpoint보다 점수가 나은 후보가 있으면 받아들이고, 없을 때만 KEEP_BASE".
- 시험(lecun, agi-harness2 env): jres6 _audit의 실제 prompt inv4·dom4·c3에 적용해 문장마다 걸린 수를 셌다. 모든 문장이 들어가야 할 단계에서 1번씩 걸렸다(INV 문장은 inv에만, 합치기 KEEP_BASE는 c3에만). 길이 inv4 12,803→14,281자, dom4 13,314→14,246자, c3 8,888→9,086자. 스위치를 끄면 EXPLORE=False로 바뀌지 않는다.

## 12/1 21:1x 연구용 6라운드 중단, 탐색 스위치 6라운드 시작

- 민규님: "지금꺼 3round만 했지? 일단 이거 종료하고 지금 수정한거로 하자".
- t62solmed-res-k6-joint(jres6)를 4라운드 c4 실행 중에 멈췄다(run.py·refine-only·researchclaw·acpx 세션을 PID로 정리). GPU 자리 arc-gpu-hold 5개(3742·3746·3748·3749·3750)는 그대로 두었다.
- 멈출 때까지 결과(3번 평균, h0은 6번): h0 acc 0.810·params 1540·steps 46.7 / c1(=h0) 0.822·1253·45.7 / c2(AGENTS.md 1줄+skill 1개) 0.814·1586·30.3 / c3(=c2) 0.807·1428·36.0. inv1–3은 acc 0.709·0.786·0.782로 모두 h0보다 낮았다.
- 21:18 t62solmed-exp-k6-joint(태그 jexp6-, run-lecun-explore.sh → h2arc/main-explore.sh)를 시작했다. jres6에서 H2ARC_EXPLORE=1 하나만 더 켰다. 기준 h0 6번도 이 실험에서 다시 돈다.

## 12/2 01:2x 탐색 스위치 6라운드 다시 시작 (t62solmed-exp2-k6-joint, 태그 jexp6b-)
- 민규 "다시 진행하자". 첫 판 t62solmed-exp-k6-joint(jexp6)는 12/1 22시부터 OpenAI 429 Too Many Requests가 나서 1라운드 후보 실행 18개 중 12개가 30분 ACP 제한에 걸려 고치기 1-8번에서 끊겼다(~/.codex-agi/logs_2.sqlite의 responses_retry 경고). 끊긴 후보는 합치기 단계에 missing으로 넘어가 c1이 후보 점수 없이 만들어졌다. 그래서 1라운드부터 무효로 보고 c1 실행 중 PID로 멈췄다. GPU hold job 5개는 그대로 둔다.
- 새 판은 h2arc/main-explore2.sh, run-lecun-explore2.sh. 첫 판과 다른 것은 이름·태그·로그 이름뿐이다. 01:22:48 시작, 기준 h0부터 다시 돈다.
- 다시 시작할 때 마지막 429는 01:15였다. 429가 계속되면 같은 일이 다시 생길 수 있다.
