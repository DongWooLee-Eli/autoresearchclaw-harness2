# AutoResearchClaw × Harness²

Harness²로 AutoResearchClaw의 harness를 개선하고, 개선 전후를 처음 보는 과제에서 비교한 실험이다.

- **baseline**: AutoResearchClaw에 처음 harness(H0)를 달아 meta-test 과제에 바로 실행
- **Harness² 적용**: meta-train 과제 3개로 harness를 고친 뒤(H★), 같은 AutoResearchClaw에 달아 meta-test 과제에 실행

| | 과제 |
|---|---|
| meta-train | `cifar10-acc` → `cifar10-params` → `cifar10-steps` |
| meta-test | `eurosat-acc`, `shakespeare` |

## 폴더

| 폴더 | 내용 |
|---|---|
| `arc-runs/` | 실행 스크립트, 과제 5개(출발 코드 `seed/`, 설정, 프롬프트), Harness² 연결 코드 `h2arc/` |
| `arc-runs/SETTINGS.md` | 세팅, 코드 수정 내역, 실행 기록 전체 |
| `AutoResearchClaw/` | 수정본. 원본 v0.5.0 (commit `be4ba47`)에서 출발해 12–13단계만 남기고 고친 것 |
| `harness2/` | Harness² 원본 (submodule, 수정 없음) |
| `results/main-v3/` | 최종 세팅으로 돌린 결과. 경로는 `arc-runs/`와 같고, 서버 경로는 `@AGI_ROOT@`로 바꿔 두었다 |

## 결과 (실행별 최고 val, 조건당 3회)

| meta-test 과제 | baseline (H0) | Harness² 적용 (H★) |
|---|---|---|
| `eurosat-acc` (정확도, 높을수록 좋음) | 0.905 / 0.925 / 0.911 | 0.897 / 0.872 / 0.902 |
| `shakespeare` (val loss, 낮을수록 좋음) | 1.398 / 1.399 / 1.377 | 1.411 / 1.410 / 1.384 |

H★는 baseline보다 좋지 않았다. harness는 첫 meta-train 과제에서만 바뀌었다(`results/main-v3/h2-runs/main-v3/final-harness`). 실행당 seed 1개의 val 값이며 test set 평가는 하지 않았다. 자세한 내용은 `arc-runs/SETTINGS.md`.

## 준비

이 저장소만 받으면 된다. Harness²는 원본 그대로(commit `6868817`) submodule로 들어 있다.

```bash
git clone --recursive https://github.com/DongWooLee-Eli/autoresearchclaw-harness2.git
cd autoresearchclaw-harness2
conda create -n agi-harness2 python=3.11 && conda activate agi-harness2
pip install torch torchvision && pip install -e AutoResearchClaw
python arc-runs/prepare-data.py      # CIFAR-10, EuroSAT, Tiny Shakespeare를 agi-harness2/ 에 받는다 (약 300MB)
```

| 항목 | 값 |
|---|---|
| GPU | RTX 3090 1장, Slurm (`srun --gres=gpu:1`) |
| conda 환경 `agi-harness2` | python 3.11, torch 2.15.0 |
| Harness² 실행 | `python3.12` |
| Codex CLI | 0.172.0, `CODEX_HOME=$HOME/.codex-agi`에 로그인, 모델 `gpt-6.1-terra` |
| acpx | 0.23.0 (`PATH`에 있거나 `ACPX_BIN`으로 지정) |

과제 파일의 `@AGI_ROOT@`는 저장소 위치를 뜻하고, `refine-only.sh`가 실행할 때 채운다. 직접 고칠 필요는 없다.

## 실행

```bash
cd arc-runs
nohup h2arc/main-v3.sh > /dev/null 2>&1 &     # meta-train → meta-test, 약 3시간 30분
tail -f h2-runs/main-v3.log                    # "ALL DONE"이 찍히면 끝
```

같은 이름의 결과가 있으면 실행이 거부된다. 다시 돌릴 때는 `main-v3.sh` 안의 이름 `main-v3`와 `H2ARC_TAG`를 바꾼다.

단계별로:

```bash
export PYTHONPATH=$PWD/../harness2 PYTHONDONTWRITEBYTECODE=1 H2ARC_TAG=<태그>-
python3.12 h2arc/run.py <이름> cifar10-acc cifar10-params cifar10-steps --k 3 --mode sequential   # meta-train
h2arc/meta-test.sh <이름> eurosat-acc shakespeare                                                   # meta-test
./refine-only.sh <과제> <실행 이름> [harness 폴더]                                                   # AutoResearchClaw 실행 1회
```

## 결과 보는 곳

| 무엇 | 위치 |
|---|---|
| 실행별 점수 | `<과제>/artifacts/<실행>/stage-13/refinement_log.json` (`best_metric`, `iterations[].metric`) |
| 수정본 코드 | 같은 폴더의 `experiment_v1`–`v3` |
| meta-train 선택 결과 | `h2-runs/<이름>/runs/arc-cx-agg3/<과제>/summary.json` |
| 개선된 harness | `h2-runs/<이름>/final-harness/` (처음 것은 `h0/`) |

LLM 출력이 매번 달라 같은 절차로 돌려도 숫자는 똑같이 나오지 않는다.
