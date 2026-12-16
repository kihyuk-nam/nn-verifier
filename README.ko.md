[English](README.md) | **한국어**

# nn-verifier

신경망 검증기(neural network verifier)의 프로토타입 구현이다. ONNX 모델과 VNN-LIB 명세를 받아 "입력 영역 안의 모든 점에서 속성이 성립하는가"를 판정한다.

- **추상화(abstraction; bound propagation)**: IBP, CROWN(+ α, β), 조노토프(zonotope)
- **분기 한정(branch-and-bound, BaB)**: activation split, input split
- **반증(falsification)**: FGSM · PGD · APGD 공격, 후보점 검사, 국소 탐색
- **반례 재검증(recheck)**: 반례는 고정 버전 onnxruntime으로 원 모델에서 다시 확인한 뒤에만 `falsified`
- **입출력**: [VNN-COMP](https://github.com/VNN-COMP) 규약(`scripts/run_instance.sh`, `out.txt`), VNN-LIB 1.0과 2.0(단일 망)
- 경계 전파는 PyTorch 텐서 연산 위에 직접 구현했다. 선택 의존 `auto_LiRPA`는 대조용 엔진으로만 쓴다(`THIRD_PARTY_NOTICES.md`).

판정은 다섯 가지다: `verified` · `falsified` · `unknown` · `timeout` · `error`. 탐색 실패와 시간 초과는 `verified`가 아니다.

## 빠른 시작

```bash
git clone https://github.com/kihyuk-nam/nn-verifier && cd nn-verifier
python3 -m venv .venv
.venv/bin/python -m pip install -r envs/requirements.txt      # Python 3.11+

# 작은 예제(입력 2, ReLU 2)를 만들고 검증한다
.venv/bin/python benchmarks/toy/make_toy.py
PYTHONPATH=src .venv/bin/python -m nn_verifier.run \
    benchmarks/toy/toy2x2.onnx benchmarks/toy/toy2x2_eps025.vnnlib \
    --timeout 60 --json result.json --vnncomp-out out.txt
# → verified (all_cases) … / out.txt: unsat
```

- 설치 상세와 VNN-COMP 규약 스크립트 실행: [`docs/INSTALL.md`](docs/INSTALL.md)
- 벤치마크 받기: [`benchmarks/README.md`](benchmarks/README.md)
- Colab에서 실행: [`colab/nn_verifier_quickstart.ipynb`](colab/nn_verifier_quickstart.ipynb)
- 남은 일: [`TODO.md`](TODO.md)
- 테스트: `PYTHONPATH=src .venv/bin/python -m pytest` (벤치마크가 필요한 테스트는 자료가 없으면 skip)

## 벤치마크 돌리기

벤치마크는 하나씩 돌리고, 끊기면 이어 달린다. 측정한 24개는 원 측정의 장치에 따라 두 묶음이다: CPU 19개와 Colab T4 GPU 5개. 아래 우선순위로 조합을 고른다.

| 우선순위 | CPU 19개 | GPU 5개 |
|---|---|---|
| 1 (기본) | PC: `python scripts/run_benchmarks.py --group cpu` | [`colab/benchmarks_gpu5.ipynb`](colab/benchmarks_gpu5.ipynb) |
| 2 | [`colab/benchmarks_cpu19.ipynb`](colab/benchmarks_cpu19.ipynb) | [`colab/benchmarks_gpu5.ipynb`](colab/benchmarks_gpu5.ipynb) |
| 실험 | 위 둘 중 하나 | [`colab/benchmarks_cpu_extra5.ipynb`](colab/benchmarks_cpu_extra5.ipynb) (GPU 묶음을 CPU로, 측정한 적 없음) |

- 조합 1이 `docs/RESULTS.md`를 잰 방식이다. 조합 2는 PC가 필요 없지만 Colab CPU가 느려 timeout이 늘 수 있다.
- `python scripts/run_benchmarks.py --list`는 벤치마크별 인스턴스 수와 시간을 보여 준다. `--bench a,b`로 고른 것만 돌린다.
- 채점은 포함하지 않는다. 상세·시간·주의 사항: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/overview.md`](docs/overview.md) | 설계 개요 — 요구사항, 기본·상세 설계, 구현, 실험 결과, 향후 과제 |
| [`docs/code-spec.md`](docs/code-spec.md) | 코드 사양 — 모듈, 시그니처, 테스트 이름 |
| [`docs/RESULTS.md`](docs/RESULTS.md) | 지원 연산과 벤치마크 자체 측정 결과 |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | 벤치마크 실행 안내 — 조합, 시간, 플랫폼 |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | 용어 |

## 정확성 원칙

이 원칙들은 코드보다 우선한다. 코드 주석의 "개발 규칙 §2-N"은 아래 N번을 가리킨다.

1. 탐색 실패와 예산 초과는 `verified`가 아니다. `unknown`·`timeout`에는 원인 코드를 남긴다.
2. 반례는 recheck(onnxruntime, 원 모델·원 입력 상자·원 위반 항)를 통과하기 전에는 `falsified`가 아니다. 공격이 만든 점은 후보다.
3. 하한 L은 입력 영역 B의 모든 x에서 m(x) ≥ L을 보장해야 한다. 격자 최소값·LP 값과 대조하는 테스트가 이를 검사한다.
4. 목적 `Objective(C, d)`의 뜻은 m(y) = maxᵢ(Cᵢ·y − dᵢ)이고, `verified` ⇔ 모든 x에서 m > 0이다.
5. 실수 모델과 float32 실행의 차이는 없애지 못한다. 적용한 산술을 `scope.arithmetic`에 적는다.
6. 다른 도구와 결과가 일치하는 것은 검사이지 증명이 아니다.

## 한계와 주의

- **프로토타입이다.** 인증이나 안전 보증의 근거로 쓰지 않는다.
- 건전성(soundness)의 범위: 모델은 float32로 실행하고 방향 반올림(directed rounding)을 쓰지 않는다. 적용한 산술은 결과의 `scope.arithmetic`에 기록한다.
- `docs/RESULTS.md`의 점수는 **자체 측정·비공식**이다. 대회 공식 결과가 아니다.
- Transformer 계열 연산(Softmax·LayerNorm·GELU 등)의 완화는 지원하지 않는다. 지원 연산은 `docs/RESULTS.md` 참조.
- 기준 플랫폼은 Windows + Python 3.12 + `envs/requirements.txt` 고정 버전이다. 다른 플랫폼에서는 수치가 허용오차 안에서 다를 수 있다.

## 코드 주석의 번호

코드와 문서에 나오는 `HANDOFF-nn`, `H-nn`, `DECISIONS -nnn`, `EXPERIMENTS #…`, "순서 N", "개발 규칙 §N"은 **내부 개발 기록의 번호**다. 그 기록은 이 저장소에 없다. 근거 문헌은 각 모듈 docstring의 Basis 블록에 적혀 있다.

## 라이선스

[Apache License 2.0](LICENSE). 제3자 소프트웨어 고지는 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
