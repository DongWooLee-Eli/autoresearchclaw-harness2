# jexp6b: 탐색 절차 prompt로 harness 6라운드 고치기 (2026-12-01 ~ 12-02, 민규)

실행 이름 `t62solmed-exp2-k6-joint`, 태그 `jexp6b`. 실행 스크립트 `arc-runs/h2arc/main-explore2.sh`.
결과 사본은 이 폴더(`results/jexp6b-explore/`)에 있다. 바꾼 코드 기록은 `arc-runs/CHANGES-mingyu.md`.

## 한 줄 결론

meta-train(cifar10 세 과제)에서는 최종 harness가 기준 h0보다 acc와 steps에서 꾸준히 나았다.
하지만 meta-test(eurosat, cifar100)에서는 차이가 실행 간 흔들림 안에 있어 일반화는 확인하지 못했다.

## 설정

| 항목 | 값 |
|---|---|
| meta-train 과제 | cifar10-acc, cifar10-params, cifar10-steps (합친 점수로 고름, `H2ARC_JOINT`) |
| meta-test 과제 | eurosat-acc, cifar100-acc |
| 라운드 | 6 (`--k 6 --mode sequential`) |
| 반복 | 후보·c는 과제마다 3번, h0는 6번 (`H2ARC_REPEATS=3`) |
| 한 실행의 고치기 수 | 10 (`ARC_MAX_ITERS=10`) |
| harness를 고치는 model | gpt-6.2-sol, effort medium |
| 바꾼 것 (이전 research 6라운드 대비) | `H2ARC_EXPLORE=1` 하나만 켬 (탐색 절차를 제안하게 하는 prompt) |

첫 판(jexp6)은 12/1 22시부터 OpenAI 429 때문에 후보 실행 12/18개가 30분 제한에 끊겨 무효로 했다.
같은 설정으로 이름·태그만 바꿔 처음부터 다시 돌린 것이 jexp6b다. jexp6b에서는 끊긴 실행이 없었다.

## 라운드마다 고른 harness

cN은 N라운드 끝에 합치기 단계가 고른 harness다. KEEP_BASE는 "직전 c를 그대로 둔다"는 뜻이다.

| c | 결정 | 합친 점수 (h0=0) | 파일 |
|---|---|---|---|
| c1 | KEEP_BASE (inv1 −2.70, dom1 −1.43) | −0.01 | h0와 같음 |
| c2 | inv2 그대로 채택 | inv2 +0.37 | inv2 |
| c3 | KEEP_BASE (dom3 +0.50, inv3 −0.49) | +0.89 | c2와 같음 |
| c4 | KEEP_BASE (dom4 +0.48, inv4 +0.31) | +1.00 | c2와 같음 |
| c5 | KEEP_BASE (inv5 −0.02, dom5 −0.07) | +0.79 | c2와 같음 |
| c6 | KEEP_BASE | +1.21 | c2와 같음 (= final-harness) |

c2부터 c6까지의 AGENTS.md는 final-harness와 byte 단위로 같다(cmp로 확인).
그래서 h0에서 최종 harness까지 바뀐 것은 c2에서 들어온 inv2 하나다.
바뀐 곳은 AGENTS.md의 한 문장("improve it so that its final score gets better")이고, 세 문단으로 바뀌었다(81 → 295단어). scripts는 그대로다.

1. 고치기 전에 지금까지 가장 좋은 feasible 결과를 기준으로 삼고, 다음 변경의 여지를 어림한다.
2. 가장 큰 기회를 시험할 만큼 크게 바꾼다. 지금 방식의 이득이 작아 보이면 다른 큰 변경을 일찍 시도한다.
3. 돌려줄 코드를 다시 열어 바뀐 interface, entry point, 출력 형식을 검토하고 파일 전체를 돌려준다.

## meta-train (cifar10 세 과제, 3번 평균, h0만 6번)

| harness | 내용 | acc ↑ | params ↓ | steps ↓ |
|---|---|---|---|---|
| h0 | 원래 harness (기준) | 0.807 | 1289 | 49.8 |
| c1 | h0 유지 | 0.818 | 1489 | 51.7 |
| c2 | inv2 채택 | 0.834 | 1443 | 30.3 |
| c3 | c2 유지 | 0.825 | 1196 | 30.0 |
| c4 | c2 유지 | 0.820 | 1362 | 22.7 |
| c5 | c2 유지 | 0.814 | 838 | 31.3 |
| c6 | c2 유지 (최종) | 0.819 | 942 | 41.3 |

후보 점수 (3번 평균, acc / params / steps):

| 라운드 | inv | dom |
|---|---|---|
| 1 | 0.767 / 2038 / 80.3 | 0.801 / 2026 / 62.3 |
| 2 | 0.799 / 1052 / 37.3 | 0.810 / 1577 / 58.3 |
| 3 | 0.795 / 1417 / 49.7 | 0.826 / 1175 / 58.3 |
| 4 | 0.807 / 1246 / 38.0 | 0.806 / 1255 / 28.0 |
| 5 | 0.808 / 1484 / 38.7 | 0.807 / 1438 / 42.7 |
| 6 | 0.818 / 1421 / 31.3 | 0.818 / 1653 / 23.3 |

같은 inv2 harness를 다섯 번(c2–c6) 다시 돌렸고, 다섯 번 모두 acc는 기준보다 높고(0.814–0.834) steps는 낮았다(22.7–41.3).
params는 838–1443으로 흔들려 기준과 구분되지 않는다.
같은 파일인 c1과 h0도 acc가 0.011 다르고, inv2(0.799)와 c2(0.834)도 0.035 다르다. 3번 평균도 이 정도 흔들린다.

## meta-test (처음 보는 과제, acc ↑, 3번 평균)

meta-test는 h0와 final-harness만 돌렸다. c1은 h0와, c2–c6는 final-harness와 파일이 같아서 그 결과를 쓴다.

| harness | eurosat | cifar100 |
|---|---|---|
| h0 (= c1) | 0.925 (0.932, 0.921, 0.923) | 0.434 (0.449, 0.405, 0.449) |
| final (= c2–c6) | 0.929 (0.940, 0.926, 0.921) | 0.413 (0.425, 0.397, 0.416) |
| 차이 | +0.004 | −0.021 |

참고로 이전 실험 t62solmed-joint4의 meta-test는 eurosat 0.932 vs h0 0.924, cifar100 0.446 vs h0 0.423이었다.
같은 h0도 실험마다 cifar100 평균이 0.423–0.434로 다르다. 그래서 두 실험 모두 meta-test 차이는 흔들림 안에 있다.

### 고치기 k번째까지의 최고 acc (3번 평균)

| 과제 | harness | 1번째 | 4번째까지 | 10번째까지 |
|---|---|---|---|---|
| eurosat | h0 | 0.886 | 0.916 | 0.925 |
| eurosat | final | 0.905 | 0.925 | 0.929 |
| cifar100 | h0 | 0.344 | 0.431 | 0.434 |
| cifar100 | final | 0.301 | 0.392 | 0.413 |

eurosat에서는 final이 더 빨리 좋은 값에 닿았다(3번 중 2번은 1번째에 0.92–0.93).
10번을 다 쓰면 h0도 따라와서 최종 차이는 작아진다. meta-test는 최종 최고 acc만 재므로 이 속도 차이는 점수에 보이지 않는다.

### cifar100에서 final이 낮은 이유 (가설)

main.py에서 augmentation 관련 단어(flip, crop, cutmix, erase 등)가 나온 줄 수를 고치기마다 셌다. epoch은 모두 10이다.

| 실행 | 1번째 | 3번째 | 4번째 | 5번째 | 10번째 | 최고 acc |
|---|---|---|---|---|---|---|
| h0 #1 | 5 | 6 | 6 | 6 | 6 | 0.449 |
| h0 #2 | 8 | 12 | 15 | 13 | 23 | 0.405 |
| h0 #3 | 6 | 16 | 18 | 18 | 16 | 0.449 |
| final #1 | 5 | 5 | 8 (0.397→0.377) | 5 | 6 | 0.425 |
| final #2 | 9 | 9 | 17 (0.373→0.362) | 10 | 10 | 0.397 |
| final #3 | 7 | 8 | 15 (0.394→0.367) | 8 | 8 | 0.416 |

final 실행 셋은 모두 4번째에 augmentation을 한꺼번에 늘렸고, 셋 다 점수가 떨어졌다.
그러자 5번째에 augmentation을 거의 되돌리고 다시 늘리지 않았다. 대신 model을 키워 한 번 학습에 70–130초를 썼다(h0는 40–60초).
"큰 변경을 묶어 시험" + "가장 좋은 결과로 돌아가기" 규칙이 합쳐진 결과로 보인다.
h0 #2, #3은 augmentation을 조금씩 늘리며 점수도 올랐다.
다만 h0 #1은 augmentation을 거의 늘리지 않고도 0.449에 닿았으므로, augmentation이 원인의 전부라고는 말할 수 없다.

## 증명한 것 / 못 한 것

- 증명한 것: prompt 한 곳(inv2)을 바꾼 harness가 meta-train에서 acc와 steps를 다섯 번 모두 같은 방향으로 개선했다.
- 증명하지 못한 것: 이 개선이 처음 보는 과제의 최종 acc로 옮겨 간다는 것.

## 걸리는 점과 다음 제안

1. 3라운드 이후 후보가 하나도 채택되지 않았다. 후보는 3번 돈 점수로 비교되지만, c는 라운드마다 다시 돌아 좋은 기록이 쌓이고 합치기 단계가 그 기록(예: c5 +1.21)을 근거로 든다. 같은 라운드에서 같은 횟수로 돈 점수끼리만 비교하게 고치면 공정해진다.
2. meta-test 점수에 "k번째까지의 최고 acc"를 함께 쓰면 탐색 속도 개선을 볼 수 있다.
3. inv2 규칙에 "점수가 떨어진 큰 변경은 버리기 전에 작게 나눠 한 번 더 시험한다"를 넣어 cifar100에서 다시 비교해 볼 수 있다.

## 폴더

- `h2-runs/t62solmed-exp2-k6-joint/`: base, h0, final-harness, seeds, `_audit`(합치기 판단 기록), `runs/`(rollout·reflection·selection). 용량 때문에 `context/`, `reflection/seq6.experience/`, `pool/`(같은 rollout의 사본)은 뺐다.
- `h2-runs/t62solmed-exp2-k6-joint.log`: 전체 로그.
- `cifar10-*/artifacts/h2-jexp6b-*`: meta-train 실행마다 `refinement_log.json`과 `experiment_final`만 남겼다.
- `eurosat-acc/`, `cifar100-acc/artifacts/mt-t62solmed-exp2-k6-joint-*`: meta-test 실행 전체.
- 점수 다시 내기: `cd arc-runs && python3 h2arc/scores4.py . jexp6b` (meta-train), `python3 h2arc/mt2.py . t62solmed-exp2-k6-joint` (meta-test).
