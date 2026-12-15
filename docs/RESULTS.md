# 지원 연산과 벤치마크 결과(자체 측정)

> **읽기 전에**: 이 문서의 점수는 개발 중에 **직접 측정한 비공식 값**이다. VNN-COMP 공식 결과가 아니다. 측정 장치가 섞여 있고(Windows CPU, Colab T4 GPU, 클라우드 2 vCPU), 일부 값은 계산값·추정이다. 조건은 아래에 그대로 적는다. 원자료(인스턴스별 결과 파일)는 이 저장소에 없다.

기준 시점: 2026-12-08(원 개발 저장소의 마지막 측정). 벤치마크는 [VNN-COMP 2026 벤치마크](https://github.com/VNN-COMP/vnncomp2026_benchmarks), 다른 도구의 점수는 [VNN-COMP 2026 결과 저장소](https://github.com/VNN-COMP/vnncomp2026_results)에서 가져왔다.

## 1. 지원 연산

연산별 규칙과 근거 문헌은 `src/nn_verifier/abstraction/ops/<op>.py` 한 파일에 있다. 지원 표는 그 등록에서 만들어진다(`src/nn_verifier/model/support.py`).

| 묶음 | 연산 | 완화·근거(문헌) |
|---|---|---|
| 선형·구조(정확) | Gemm · MatMul · Conv · ConvTranspose · Flatten · Reshape · Affine · Add2 · AveragePool · GlobalAveragePool · Pad · Slice · Gather · Transpose · Squeeze · Unsqueeze · Concat · MatMulLeft | 완화 없음 — 구간 산술(Gowal 외 2018 IBP) · 어파인 형식(Ghorbal 외 2009) · 선형 역전파(Zhang 외 2018 CROWN) |
| 적재 때 접힘·변환 | BatchNormalization(앞 층에 접힘) · Shape · Cast · Tanh → Sigmoid · Sub(var,var) → Add2 · Neg → Affine · ReduceSum → Gemm | 등가 변환, 완화 없음 |
| ReLU | ibp · crown · zono | 삼각형 완화(Ehlers 2017; Zhang 외 2018 CROWN §3) + α(Xu 외 2021 α-CROWN) + β(Wang 외 2021 β-CROWN); zono = DeepZ(Singh 외 2018) |
| Sigmoid(Tanh 포함) | ibp · crown · zono | CROWN §3.2 일반 활성 접선·현(접점 매개변수 α 최적화는 이 구현의 변형); zono = DeepZ Sigmoid 규칙 |
| Mul2(z = x·y) | ibp · crown(zono 없음) | McCormick 1976 포락 네 평면, 고정 선택(평면 가중치 최적화 미구현) |
| ReLU 재작성 | LeakyRelu = `a·z + (1−a)·ReLU(z)` · MaxPool(2-D, ceil 0, dilation 1) = `max(a, b) = b + ReLU(a − b)` | 전용 완화 없음 — `model/lower.py`가 등록 연산으로 펼친 뒤 ReLU 완화·α·β·BaB를 그대로 쓴다(forward·recheck는 원 그래프). 근거: Maas 외 2013 · Bunel 외 2020; 전개 방식은 이 구현의 변형 |
| forward 전용(verified 불가) | Sign(+STE: Bengio 외 2013 · Hubara 외 2016) · Softmax · Upsample · Pow(변수 밑·상수 지수) · Resize(nearest·정수 배율) | 완화 없음 — 공격만 수행(attack-only). `verified`를 내지 않는다 |
| 잎 판정(z3·milp, 옵션) | Gemm · MatMul · Affine · Add2 · Relu · Flatten · Reshape | big-M MILP(Tjeng 외 2019). 기본 꺼짐 |

지원하지 않는 것: Transformer 계열(Softmax·LayerNorm·GELU·SiLU의 완화), Sin · Cos, Pow 일반 지수.

## 2. 벤치마크 범위

VNN-COMP 2026 벤치마크 30개 가운데 적재·명세 파싱·지원 검사를 통과하는 것은 25개다. 그중 24개를 측정했다.

- **측정 보류 1개**: vggnet16_2022(적재와 지원 검사는 통과, 실행은 하지 않음).
- **미지원 5개**: ml4acopf(Sin·Cos·Pow 등) · nn4sys · cctsdb_yolo · vit(Transformer) · smart_turn(양자화 Transformer).

## 3. 벤치마크별 점수(24개)

점수는 VNN-COMP 규칙(주최 측 채점 스크립트)으로 계산했다. "1위"는 같은 벤치마크에서 2026 결과 저장소의 최고 점수, "%"는 우리 점수 ÷ 1위 점수다. 명세는 VNN-LIB 2.0, 반례 입력 허용오차 0 기준이다.

| 벤치마크 | 장치 | 점수 / 1위 | % | 순위/도구 수 |
|---|---|---|---|---|
| linearizenn_2024 | CPU | 600 / 600 | 100.0 | 1/13 |
| collins_aerospace_benchmark | CPU(attack-only) | 60 / 60 | 100.0 | 1/6 |
| monotonic_acasxu_2026 | 클라우드 2 vCPU | 500 / 500 | 100.0 ※ | — |
| metaroom_2023 | Colab T4 | 980 / 990 | 99.0 | 4/12 |
| collins_rul_cnn_2022 | CPU | 610 / 620 | 98.4 | 8/11 |
| malbeware | CPU | 1,450 / 1,500 | 96.7 | 8/13 |
| cora_2024 | CPU | 1,460 / 1,520 | 96.1 | 7/13 |
| adaptive_cruise_control_non_linear_2026 | 클라우드·CPU | 480 / 500 | 96.0 ※ | — |
| yolo_2023 | Colab T4 | 630 / 660 | 95.5 | 4/6 |
| dist_shift_2023 | CPU | 680 / 720 | 94.4 | 7/12 |
| tllverifybench_2023 | CPU | 290 / 320 | 90.6 | 8/13 |
| traffic_signs_recognition_2023 | CPU(attack-only) | 320 / 360 | 88.9 | 2/4 |
| acasxu_2023 | CPU | 1,510 / 1,860 | 81.2 | 10/14 |
| safenlp_2024 | CPU | 8,410 / 10,800 | 77.9 | 7/14 |
| challenging_certified_training_2026 | Colab T4 | 280 / 380 | 73.7 | 3/9 |
| cifar100_2024 | Colab T4 | 1,070 / 1,600 | 66.9 | 6/10 |
| cgan2026 | CPU | 110 / 200 | 55.0 | 5/11 |
| sat_relu | CPU | 510 / 1,000 | 51.0 | 7/14 |
| tinyimagenet_2024 | Colab T4 | 900 / 1,780 | 50.6 | 6/9 |
| cersyve | CPU | 60 / 120 | 50.0 | 7/13 |
| relusplitter_2026 | CPU | 530 / 1,200 | 44.2 | 8/11 |
| soundnessbench_2026 | CPU | 180 / 530 | 34.0 | 4/8 |
| isomorphic_acasxu_2026 | CPU | 90 / 500 | 18.0 ※ | — |
| lsnc_relu | 클라우드 2 vCPU | 60 / 800 | 7.5 ※ | — |
| **합계 · 평균(24개)** | | **21,770 / 29,120** | **73.55** | |

- **※ 추정 행 4개**(monotonic_acasxu · adaptive_cruise · isomorphic_acasxu · lsnc_relu): 이 벤치마크들은 2.0 채점에서 비교할 다른 도구의 결과가 없어 1위 점수를 추정값으로 두었다. 순위는 적지 않는다.
- **평균 73.55 %는 계산값이다.** 24개 가운데 9개는 마지막 설정으로 다시 측정했고, 10개는 직전 측정에서 판정 변화가 0이어서 다시 재지 않았으며, GPU 5개는 이전 측정값이다.
- adaptive_cruise의 추정분을 이전 측정값으로 두면 평균은 72.30 %다.
- **장치가 다르다.** CPU = Windows 11 데스크톱(i7-10700 8코어, 32 GB, GPU 없음), Colab T4 = 무료 GPU 런타임, 클라우드 = 2 vCPU 컨테이너. 대회 인스턴스에서 측정한 값이 아니다.
- 같은 코드에서도 제한 시간 근처의 인스턴스 때문에 실행마다 ±10~20점이 흔들리는 벤치마크가 있다(traffic_signs · soundnessbench · safenlp · acasxu).
- 낮은 점수(relusplitter · soundnessbench · isomorphic_acasxu · lsnc_relu)는 대부분 bound(증명) 쪽의 손실이다.

## 4. 정확성

- 2.0 채점 로그에서 주최 측 채점 스크립트가 낸 **오답 판정은 0건**이다. 단, ※ 표시 4개는 대조할 다른 도구의 결과가 없어 오답을 검출할 수 없다.
- 다른 도구와 결과가 일치하는 것은 검사이지 증명이 아니다. 건전성의 근거와 범위는 [`overview.md`](overview.md) 4.1절과 6.1절을 본다.
- 실수 모델과 float32 실행의 차이는 남는다. adaptive_cruise에서 "우리 unsat · 정답 sat"이 5건 나온 적이 있고, verified 직전에 onnxruntime float32로 후보를 더 찾는 옵션(`--ort-search rejected`, 프리셋 기본)을 넣은 뒤 0건이 되었다.

## 5. 재현

```bash
# 벤치마크 받기: benchmarks/README.md
PYTHONPATH=src python scripts/tools/bench_run.py --help      # 벤치마크 하나를 프리셋으로 실행
PYTHONPATH=src python scripts/tools/scoring_9f.py --help     # 주최 측 채점 스크립트로 채점
```

프리셋(벤치마크별 옵션)은 `scripts/presets.json`에 있다. GPU 프리셋은 `<이름>@cuda` 항목이다.
