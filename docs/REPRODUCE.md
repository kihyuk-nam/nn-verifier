# 벤치마크 실행 안내 (REPRODUCE)

이 저장소를 받아 VNN-COMP 2026 벤치마크 24개를 직접 돌리는 방법이다. 벤치마크 단위로 돌리고, 끊기면 이어 달린다.

> **읽기 전에**
> - 여기서 하는 것은 **실행**이다. 채점(점수 계산)은 포함하지 않는다(`scripts/tools/scoring_9f.py`, 주최 측 결과 저장소가 따로 필요).
> - `docs/RESULTS.md`의 점수는 아래 **조합 1**의 장치에서 잰 값이다. 기계가 다르면 제한 시간 근처의 판정이 달라져 점수도 달라진다.
> - Colab 벤치마크 노트북 세 개는 로컬에서 흐름만 확인했다(작은 벤치마크, 기록 위치 "local"). Colab에서 전체를 돌려 확인한 것은 아니다. Google Drive와 GitHub 기록 경로는 실행해 보지 않았다.

## 1. 무엇으로 돌릴까 — 조합과 우선순위

벤치마크는 원 측정의 장치에 따라 두 묶음이다: **CPU 19개**와 **GPU 5개**.

| 우선순위 | 조합 | CPU 19개 | GPU 5개 | 성격 |
|---|---|---|---|---|
| 1 (기본) | PC + Colab GPU | PC에서 `scripts/run_benchmarks.py` | `colab/benchmarks_gpu5.ipynb` | `RESULTS.md`를 잰 방식 |
| 2 | Colab만 | `colab/benchmarks_cpu19.ipynb` | `colab/benchmarks_gpu5.ipynb` | PC 없이. CPU 쪽이 느려 점수가 낮아질 수 있다 |
| 실험 | 전부 CPU | 위 둘 중 하나 | `colab/benchmarks_cpu_extra5.ipynb` 또는 PC | 측정한 적 없음 |

- **조합 1**이 기본이다. 원 측정이 이 방식이었다(Windows 8코어 + Colab 무료 T4).
- **조합 2**는 PC를 오래 켜 둘 수 없을 때 쓴다. Colab CPU는 2코어라서 제한 시간 안에 못 끝내는 인스턴스가 늘 수 있다.
- **전부 CPU**는 대회의 CPU 플랫폼 형태(한 기계로 전 벤치마크)에 가깝지만, GPU 5개를 CPU로 돌린 최신 측정이 없다. 큰 망이 Colab 메모리에 올라가지 않을 수 있다.
- 자기 GPU가 있으면 PC에서 `--group gpu --device cuda`로 돌릴 수 있다. 이 경우도 표의 숫자와는 장치가 다르다.

## 2. PC에서 돌리기

설치는 [`INSTALL.md`](INSTALL.md). 그다음:

```bash
python scripts/run_benchmarks.py --list                       # 벤치마크 표
python scripts/run_benchmarks.py --bench cersyve,lsnc_relu    # 지정한 것만
python scripts/run_benchmarks.py --group cpu                  # CPU 19개 전부
python scripts/run_benchmarks.py --all                        # 24개 전부(CPU)
python scripts/run_benchmarks.py --group gpu --device cuda    # GPU 5개(자기 GPU)
python scripts/run_benchmarks.py --group cpu --push-to ../my-results   # 벤치마크마다 자기 저장소에 commit·push
```

- 벤치마크는 처음 쓸 때 `benchmarks/_vnncomp2026`에 그 폴더만 받는다(sparse clone). `--no-fetch`로 끌 수 있다.
- 결과는 `results/run/<벤치마크>.csv`(인스턴스당 한 줄)와 `results/run/<벤치마크>/`(인스턴스별 `result.json`·`out.txt`)에 쌓인다. `--out-dir`로 바꾼다.
- **이어 달리기**: 같은 명령을 다시 실행하면 CSV에 있는 인스턴스는 건너뛴다. 중간에 꺼도 된다.
- `--limit N`은 벤치마크마다 앞의 N건만 돌린다(동작 확인용).
- **GitHub에 남기기**: `--push-to <폴더>`에 **자기 결과 저장소**의 로컬 clone을 주면, 벤치마크 하나가 끝날 때마다 그 CSV를 `<폴더>/nn-verifier-results/`에 복사해 commit·push한다(`--push-subdir`로 하위 폴더 변경). 자기 git 인증을 그대로 쓴다. 이 저장소 안의 폴더는 받지 않는다. push가 실패하면 경고만 내고 실행은 계속한다.
- 설정은 원 측정과 같은 규칙이다: 명세 VNN-LIB 2.0, 프리셋은 `scripts/presets.json`의 `<이름>`(GPU는 `<이름>@cuda`, 없으면 `default`)에 `--cex-input strict --v2-strict-recheck`를 더한다. `threads`는 기계의 코어 수를 넘지 않게 줄인다.
- Windows에서는 가상 환경의 파이썬으로 실행한다(예: `.venv\Scripts\python.exe scripts\run_benchmarks.py --group cpu`).

## 3. Colab에서 돌리기

| 노트북 | 런타임 | 벤치마크 |
|---|---|---|
| [`benchmarks_cpu19.ipynb`](https://colab.research.google.com/github/kihyuk-nam/nn-verifier/blob/main/colab/benchmarks_cpu19.ipynb) | CPU | 19개 |
| [`benchmarks_gpu5.ipynb`](https://colab.research.google.com/github/kihyuk-nam/nn-verifier/blob/main/colab/benchmarks_gpu5.ipynb) | T4 GPU | 5개 |
| [`benchmarks_cpu_extra5.ipynb`](https://colab.research.google.com/github/kihyuk-nam/nn-verifier/blob/main/colab/benchmarks_cpu_extra5.ipynb) | CPU | (실험) GPU 5개를 CPU로 |

- 구성은 같다: 셀 0 설정 → 셀 1 설치 → 셀 2 기록 위치 → **벤치마크마다 셀 하나** → 여러 개 실행 셀 → 요약 셀.
- **기록 위치**(셀 0의 `RECORD`): `"drive"`(Google Drive, 기본) · `"github"`(자기 저장소, 토큰은 Colab 보안 비밀 `GH_TOKEN`) · `"local"`(세션이 끝나면 사라짐). Drive는 실행한 사람의 계정에 마운트된다.
- **실행 폴더**: 결과는 `<기록 위치>/<노트북 이름>-<날짜>/`에 쌓인다(같은 날 두 번째부터 `-02`). 셀 2는 가장 최근 폴더를 자동으로 이어 달리고, 셀 0의 `NEW_RUN = True`로 새 실행을 시작한다. 날짜는 Colab 시계(UTC) 기준이다.
- **세션 제한**: 무료 Colab의 실행 시간 상한과 유휴 종료 시간은 고정되어 있지 않다. 세션 안에 끝난다고 가정하지 않는다. 끊기면 셀 0~2를 다시 실행하고 같은 벤치마크 셀을 다시 누르면 이어 달린다. 결과를 Drive나 GitHub에 둬야 이어 달릴 수 있다.
- 노트북은 `colab/make_notebooks.py`가 `scripts/benchmarks.json`에서 만든다. 표를 고치면 다시 생성한다.
- 처음이면 [`nn_verifier_quickstart.ipynb`](https://colab.research.google.com/github/kihyuk-nam/nn-verifier/blob/main/colab/nn_verifier_quickstart.ipynb)(toy + ACAS Xu 한 건)로 설치를 먼저 확인한다.

## 4. 벤치마크 표

- **최악** = 인스턴스 제한 시간의 합(VNN-COMP 2026 `instances.csv`). 이보다 오래 걸리지 않는다.
- **원 측정** = 원 측정의 실행 시간 합(Windows i7-10700 8코어). 느린 기계에서는 최악 쪽에 가까워진다. "—"는 집계가 없다는 뜻이다.
- **성격**은 [`overview.md`](overview.md) 1절의 분류다. 묶어 돌릴 때 참고한다.

### CPU 19개 (최악 합 84.3 h)

| 벤치마크 | 성격 | 인스턴스 | 최악 | 원 측정 | 원 측정 장치 | 비고 |
|---|---|---|---|---|---|---|
| acasxu_2023 | 제어·안전 | 186 | 6.0 h | 1.5 h | Windows CPU |  |
| cersyve | 제어·안전 | 12 | 0.3 h | 0.2 h | Windows CPU |  |
| linearizenn_2024 | 제어·안전 | 60 | 15.0 h | 1.2 h | Windows CPU |  |
| tllverifybench_2023 | 구조 특수 | 32 | 5.3 h | 1.2 h | Windows CPU | onnx 최대 270 MB |
| cora_2024 | 분류 강건성(속도) | 180 | 1.5 h | 0.3 h | Windows CPU |  |
| malbeware | 분류 강건성(보안) | 150 | 4.2 h | 0.6 h | Windows CPU |  |
| dist_shift_2023 | 분류 강건성(분포 이동) | 72 | 6.0 h | 0.5 h | Windows CPU |  |
| collins_rul_cnn_2022 | 회귀 | 62 | 6.0 h | 0.4 h | Windows CPU |  |
| safenlp_2024 | 자연어 | 1080 | 6.0 h | 1.5 h | Windows CPU |  |
| sat_relu | 도구 시험(합성) | 100 | 2.8 h | 1.4 h | Windows CPU |  |
| relusplitter_2026 | 도구 시험(메타) | 120 | 6.0 h | 3.5 h | Windows CPU |  |
| soundnessbench_2026 | 도구 시험 | 60 | 2.5 h | 1.9 h | Windows CPU |  |
| cgan2026 | 생성 모델 | 21 | 6.0 h | 2.0 h | Windows CPU | 망 1개는 git 밖(주최 측 setup.sh) |
| traffic_signs_recognition_2023 | 분류 강건성(이진화) | 45 | 6.0 h | 2.2 h | Windows CPU | attack-only |
| collins_aerospace_benchmark | 객체 탐지 | 6 | 6.0 h | 0.2 h | Windows CPU | attack-only |
| isomorphic_acasxu_2026 | 망 비교(등가) | 50 | 1.4 h | 1.2 h | Windows CPU | VNN-LIB 2.0 전용 |
| monotonic_acasxu_2026 | 망 성질(단조성) | 50 | 1.4 h | — | 클라우드 2 vCPU | VNN-LIB 2.0 전용 |
| adaptive_cruise_control_non_linear_2026 | 제어·안전 | 50 | 1.4 h | 0.3 h | 클라우드 2 vCPU · Windows CPU | VNN-LIB 2.0 전용 |
| lsnc_relu | 제어·안전(Lyapunov) | 80 | 0.6 h | 0.5 h | 클라우드 2 vCPU |  |

### GPU 5개 (최악 합 28.9 h)

| 벤치마크 | 성격 | 인스턴스 | 최악 | 원 측정 | 원 측정 장치 | 비고 |
|---|---|---|---|---|---|---|
| yolo_2023 | 객체 탐지 | 72 | 6.0 h | — | Colab T4 |  |
| cifar100_2024 | 분류 강건성(이미지) | 200 | 5.6 h | — | Colab T4 |  |
| tinyimagenet_2024 | 분류 강건성(이미지) | 200 | 5.6 h | — | Colab T4 |  |
| metaroom_2023 | 분류 강건성(물리 섭동) | 100 | 5.8 h | — | Colab T4 | 내려받기 약 3.1 GB |
| challenging_certified_training_2026 | 분류 강건성(인증 학습) | 60 | 6.0 h | — | Colab T4 | 망 3개는 git 밖(주최 측 setup.sh) |

- **git 밖 파일**: `cgan2026`의 망 1개와 `challenging_certified_training_2026`의 망 3개는 벤치마크 저장소의 git에 없다(주최 측 `setup.sh`가 따로 받는다). 실행기는 이 파일을 받지 않고, 빠진 파일 수를 경고로 알린다. 해당 인스턴스는 `error`로 끝난다.
- 30개 가운데 나머지: `vggnet16_2022`는 측정 보류, `ml4acopf_2024`·`nn4sys`·`cctsdb_yolo_2023`·`vit_2023`·`smart_turn_multimodal_2026`은 미지원이다([`RESULTS.md`](RESULTS.md) 2절).

## 5. 대회 플랫폼과 원 측정 환경

VNN-COMP 2026 [규칙 문서](https://github.com/VNN-COMP/vnncomp2026/blob/main/rules.md)의 플랫폼(잠정, 확보 가능 여부에 따라 바뀔 수 있음)이다. GPU 종류와 GPU 메모리는 규칙 문서가 아니라 AWS 인스턴스 사양에서 가져왔다.

| 플랫폼 | 인스턴스 | CPU · RAM | GPU(메모리) |
|---|---|---|---|
| CPU | m5.16xlarge | 64 vCPU · 256 GB | 없음 |
| GPU | p3.2xlarge | 8 vCPU · 61 GB | V100 1장(16 GB) |
| Balanced | g5.8xlarge | 32 vCPU · 128 GB | A10G 1장(24 GB) |

- 참가자는 플랫폼 **하나**를 골라 모든 벤치마크에 쓴다. 벤치마크 하나의 인스턴스 제한 시간 합은 6시간이 상한이다.

원 측정 환경은 이와 다르다.

| 환경 | CPU · RAM | GPU | 쓴 곳 |
|---|---|---|---|
| Windows 데스크톱 | i7-10700 8코어 · 32 GB | 없음 | CPU 묶음 대부분 |
| Colab 무료 T4 | 2 vCPU · 약 12.7 GB | T4(16 GB, 가용 약 14.5 GB) | GPU 5개 |
| 클라우드 컨테이너 | 2 vCPU | 없음 | VNN-LIB 2.0 확장 벤치마크 일부 |

- 원 측정은 벤치마크마다 장치를 바꿨다. 대회에서는 허용되지 않는 구성이므로, `RESULTS.md`의 합계는 대회 점수의 예측이 아니다.
- 코어 수(8 대 64)와 GPU(T4 대 V100·A10G)의 차이가 점수에 주는 영향은 재지 않았다.
