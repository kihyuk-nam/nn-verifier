# INSTALL — Linux 설치·VNN-COMP 규약 실행(HANDOFF-17 17-4 R5, 2026-11-06)


> **공개판 안내**: 이 문서는 내부 개발 문서를 옮긴 것이다. 본문의 `HANDOFF-nn`·`H-nn`·`DECISIONS -nnn`·`EXPERIMENTS #…`·"순서 N"·"리포트 §…"와 `results/…` 경로는 내부 개발 기록의 번호이며, 그 기록은 이 저장소에 없다.
한 쪽 설명서. 기준 플랫폼은 Windows(`envs/requirements.txt` 머리말·`tests/conftest.py` REFERENCE_PLATFORM)이고, 이 문서는 **Linux(대회 인스턴스·Colab·클라우드)**에서 같은 핀으로 설치하고 규약 스크립트 3종을 돌리는 절차다. 실측 환경은 끝의 "확인 기록"에 적는다.

## 1. 요구 사항

| 항목 | 값 |
|---|---|
| Python | 3.11 이상(실측 3.13.18) |
| 필수 패키지 | `torch==2.14.0` · `numpy==2.5.3` · `scipy==1.18.1` · `onnx==1.23.0` · `onnxruntime==1.30.0` |
| 선택(extras) | `leaf`(z3·ortools, `--leaf z3|milp`) · `dev`(pytest·ruff) · `lirpa`(별도 venv, 제출본 제외) · `gpu`(표식) |
| 디스크 | CPU 휠 ≈ 1 GB · PyPI 기본 torch(CUDA판) ≈ 4~5 GB |

- `onnxruntime` 버전은 반례 재검증(recheck)의 기준이라 고정한다(`Result.env`에 기록).
- 대회 제출본 조건: lirpa 오라클 엔진·외부 어댑터는 **켜지 않는다** — `nn_verifier.run --abstraction`의 선택지는 `crown|ibp|zono`뿐이라 기본 경로에서 lirpa는 호출되지 않는다. `lirpa` extra는 설치하지 않는다.

## 2. 설치(권장: venv — 스크립트가 `.venv/bin/python`을 자동으로 쓴다)

```bash
git clone https://github.com/kihyuk-nam/nn-verifier && cd nn-verifier
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# (a) CPU 휠(기준): envs/requirements.txt 그대로 — download.pytorch.org 접근 필요
.venv/bin/python -m pip install -r envs/requirements.txt
# (b) download.pytorch.org가 막힌 환경(프록시 403 등): PyPI 기본 휠(CUDA판, CPU에서도 동작) + 나머지 핀
.venv/bin/python -m pip install torch==2.14.0
.venv/bin/python -m pip install numpy==2.5.3 scipy==1.18.1 onnx==1.23.0 onnxruntime==1.30.0 z3-solver==5.1.0.0 ortools==9.15.6755 pytest==9.1.1
# 또는 pyproject 기준: .venv/bin/python -m pip install -e ".[leaf,dev]"
```

- (a)와 (b)의 torch는 같은 2.14.0이고 CPU 경로의 수치는 같다(비기준 플랫폼이므로 테스트는 허용오차 경로, `tests/conftest.py` NONREF_TOL). (b)는 nvidia-* 의존 패키지를 함께 받아 크다.
- 규약 스크립트 `scripts/_common.sh`는 `.venv/Scripts/python.exe` → `.venv/bin/python` → `$PYTHON`(기본 `python3`) 순으로 고른다. venv 없이 시스템 파이썬에 설치했다면 `PYTHON=python3`이면 된다.

## 3. 벤치마크(저장소에 없음)

`benchmarks/README.md`의 명령으로 받는다(2026 저장소 sparse clone; 기본 연도 2026, `benchmark_dir()`가 `1.0` 폴더를 고른다). 아래 확인에 쓴 세 개:

```bash
cd benchmarks
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/VNN-COMP/vnncomp2026_benchmarks.git _vnncomp2026
(cd _vnncomp2026 && git sparse-checkout set benchmarks/acasxu_2023 benchmarks/traffic_signs_recognition_2023 benchmarks/adaptive_cruise_control_non_linear_2026 benchmarks/test)
```

## 4. VNN-COMP 규약 스크립트 3종(`scripts/`)

| 스크립트 | 인자 | 하는 일 |
|---|---|---|
| `install_tool.sh v1` | — | `envs/requirements.txt` 설치 + import 확인 |
| `prepare_instance.sh v1 <category> <onnx> <vnnlib>` | — | 적재·지원 검사·파싱만(`--prepare-only`); 지원 밖이면 비영 종료 |
| `run_instance.sh v1 <category> <onnx> <vnnlib> <out.txt> <timeout_s>` | — | `scripts/presets.json[category]`(없으면 `default`) 옵션으로 검증 → `out.txt`(첫 줄 `sat|unsat|unknown|timeout`, sat이면 반례) + 같은 이름 `.json` |

- `run_instance.sh`에 `--timeout`은 대회가 주는 값이고, 코드가 deadline을 배치 안까지 전달해 제한 안에 끝낸다(HANDOFF-16 -157).
- `install_tool.sh`는 (a) 경로를 전제한다. (b) 환경에서는 §2 (b)를 먼저 한 뒤 `install_tool.sh`를 건너뛴다(핀이 이미 맞으면 재설치 없음).

## 5. 확인 절차(Linux end-to-end)

```bash
# 1) 설치 확인
.venv/bin/python -c "import nn_verifier, torch, onnxruntime; print(nn_verifier.__version__, torch.__version__, onnxruntime.__version__)"
# 2) 규약 3종 — 벤치마크마다 1건(ACAS · traffic(BNN attack-only) · adaptive_cruise(VNN-LIB 2.0))
B=benchmarks/_vnncomp2026/benchmarks
bash scripts/prepare_instance.sh v1 acasxu_2023 $B/acasxu_2023/1.0/onnx/ACASXU_run2a_1_1_batch_2000.onnx $B/acasxu_2023/1.0/vnnlib/prop_1.vnnlib
bash scripts/run_instance.sh v1 acasxu_2023 $B/acasxu_2023/1.0/onnx/ACASXU_run2a_1_1_batch_2000.onnx $B/acasxu_2023/1.0/vnnlib/prop_1.vnnlib /tmp/r5/acas_out.txt 116
# (traffic·adaptive는 §7 확인 기록의 명령 그대로)
# 3) 전체 테스트(비기준 플랫폼 → 허용오차 경로; lirpa·cuda 테스트는 skip)
.venv/bin/python -m pytest -q -x --durations=10 2>&1 | tail -5
```

`out.txt` 형식 검사: 첫 줄은 `sat`·`unsat`·`unknown`·`timeout` 중 하나, `sat`이면 둘째 줄부터 `((X_0 v) ... (Y_0 v) ...)`(VNN-COMP 규약, `src/nn_verifier/io/vnncomp.py`).

## 6. 알려진 차이·주의

- **플랫폼 차이**: Linux는 비기준 플랫폼이다. 하한 L·판정의 의미는 같지만 비트 동일은 Windows에서만 단언한다(DECISIONS -92). H-17 G2 골든 비교는 Windows에서 한다.
- **스레드**: 대회 채점은 벽시계라 `OMP_NUM_THREADS`·`torch.set_num_threads` 기본값(코어 수)을 쓴다. 측정 재현이 필요하면 고정값을 환경 변수로 준다.
- **macOS**: `envs/requirements.txt` 머리말의 대체 핀(torch 2.11.0·onnxruntime 1.23.2).
- **GPU**: `--device cuda`와 `<name>@cuda` 프리셋(HANDOFF-10); 설치 패키지는 같고 PyPI 기본 torch가 CUDA판이다.

## 7. 확인 기록(실측)

2026-11-06, 클라우드 컨테이너(Linux 6.18, Xeon 2.1 GHz **2 vCPU**, RAM 7 GB), Python 3.13.18, 브랜치 `handoff-17-r5`(main 8d2d7fa 기준), 벤치마크 2026@303f232·2024@056a376.

| 항목 | 실측 |
|---|---|
| 설치 | (a) 실패 — `download.pytorch.org` 프록시 403 → (b) PyPI `torch==2.14.0`(= 2.14.0+cu130, nvidia-* 포함 .venv 5.7 GB) + 나머지 핀; `pip install --no-deps -e .` OK; `nn_verifier 0.0.1 · torch 2.14.0+cu130 · onnxruntime 1.30.0 · numpy 2.5.3` |
| `install_tool.sh v1` | (a) 전제라 이 환경에서는 같은 403으로 실패(의도된 동작; §4 참고) |
| `prepare_instance.sh` ×3 | rc 0, 1~2 s, `unknown (prepare_only)` |
| `run_instance.sh` ACAS 1_1 prop_1 116 s | `timeout` 116.24 s(overshoot 0.24 s) — Windows 기록(#13-3)도 timeout 116.5 s |
| traffic 30/1703 eps 1 480 s | `unknown` 480.04 s(attack-only, overshoot 0.04 s) |
| adaptive instance_1 100 s | `unsat` 9.75 s(#16e-2와 일치) |
| `out.txt` 형식 | 3건 모두 첫 줄 `timeout|unknown|unsat`; `.json`에 `env.onnxruntime 1.30.0`·Linux 플랫폼 기록 |
| 전체 테스트 | `pytest -q`: **518 passed · 19 skipped**(1차 517 passed·1 failed 702 s → 실패 1건 `test_benchmark_year_default`는 `_vnncomp2024` 미클론 전제 문제, 클론 뒤 passed). skip 19 = lirpa 미설치 4 · 벤치마크 미다운로드(isomorphic·lsnc·safenlp·2024_results 등) · `psutil` 미설치 1 · cuda. Windows 기준 533 passed·4 skipped와의 차이는 전부 선택 의존·벤치마크 유무 |

- 결과 CSV `results/17/r5_e2e.csv`, 로그 `results/logs/17_r5_pytest_full.log`, 인스턴스별 `results/17/r5/`(미추적).
- 교훈: (1) `install_tool.sh`는 CPU 휠 인덱스 접근을 전제한다 — 대회 인스턴스(AWS)는 접근 가능하므로 그대로 두고, 막힌 환경 절차는 §2 (b)로 둔다. (2) 테스트 전제(벤치마크 2026+2024 클론)는 `benchmarks/README.md` 첫 블록 두 개를 다 받아야 한다. (3) `psutil`은 테스트 1건의 선택 의존 — `dev` extra에 넣지 않음(측정 비계).
