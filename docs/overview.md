# nn-verifier 설계 개요(원문 v2.2, 2026-12-08)

> 이 문서는 오픈소스 신경망 검증기 nn-verifier 설계 문서의 공개판이다. 벤치마크 수치는 모두 자체 측정값이며 VNN-COMP 공식 결과가 아니다(비공식).

---

## 1. 개요

### 1.1 목표

**목적(purpose).** VNN-COMP(국제 신경망 검증 대회) 규격에 맞는 **오픈소스 신경망 검증기(neural network verifier)**를 만든다.

**검증 문제의 정의(problem statement).** 소프트웨어 공학 용어로 아래 한 문장은 요구사항(requirement) 수준의 문제 정의이고, 이를 수식으로 정확히 적은 형식 명세(formal specification)는 3.3절(기호 m·L·U)과 4.2절에 있다.

> "학습된 신경망 f와, 입력이 움직일 수 있는 범위 B와, 출력이 지켜야 할 성질 P를 주면, **B 안의 모든 입력에서 P가 성립함을 증명**하거나 **P를 어기는 입력 하나를 찾아 내거나**, 둘 다 못 하면 솔직하게 '모름'이라고 답한다."

핵심은 "모든 입력"이다. B 안에는 점이 무한히 많아 하나씩 돌려 볼 수 없다. 테스트(test)는 몇 점을 골라 돌려 보는 것이고, 검증(verification)은 무한히 많은 점을 **한 번에** 다루는 수학적 논증이다. 그래서 검증기는 망을 그대로 실행하지 않고 망을 **과근사(over-approximation)**하는 더 단순한 모양(구간, 직선, 평행사변형)으로 바꿔 계산한다. 이 "더 단순한 모양"을 이 문서는 **추상화(abstraction)**라고 부르는 것이다.

### 1.2 입력

**입력 세 가지.** 모델(`.onnx`) · 속성(VNN-LIB `.vnnlib`, 입력 상자 B의 변수별 상·하한 + 출력 **위반 조건**) · 제한 시간(벤치마크의 `instances.csv`에 인스턴스마다 명시, 대회 기준 수십~300 s). VNN-LIB는 성질이 아니라 위반 조건(이렇게 되면 안 된다)을 적으므로, 검증기는 "위반 조건을 만족하는 x가 B 안에 있는가"를 묻고, 없으면 `unsat`(성질 성립 = verified), 있으면 `sat`(반례 존재 = falsified)이라고 답한다.

**벤치마크 — VNN-COMP 2026.** 입력의 실체는 대회 벤치마크다. 30개(정규 24 + 확장 6), 각 벤치마크는 ONNX 망 묶음 + VNN-LIB 속성 파일 묶음 + `instances.csv`(망·속성·제한 시간 조합)로 구성된다. 우리는 연산 20종 지원(+ forward-only 4종 Sign·Softmax·MaxPool·Upsample은 attack-only)으로 **19/30에 참가 가능**하다(18 + challenging 부분; 지원 표 v5). 그 전에는 연산 18종·15/30이었다.

**표 1-1. VNN-COMP 2026 벤치마크 30개(정규 24 + 확장 6).** 규모 열은 지원 표 v5 실측(인스턴스 수 · 망 수 · 제한 시간 합). 설명은 대회 보고서([2023](https://arxiv.org/abs/2312.16760)·[2024](https://arxiv.org/abs/2412.19985)·[2025](https://arxiv.org/abs/2512.19007))와 벤치마크 저장소 기준이며, 보고서에 서술이 없는 것은 † 표시.

| 분류 | 벤치마크 | 간략 설명 | 입력(섭동) | 모델 | 규모 | 참가 |
|---|---|---|---|---|---|---|
| 제어·안전 | **acasxu_2023** | 항공기 충돌 회피 조언 — 안전 속성 10종(예: "직진 유지 점수가 최대가 되지 않음") | 센서 상태 5차원 영역(거리·각도·속도) | FC ReLU 6층×50(ReLU 300), 45망 | 186 · 45 · 6.0 h | ○ 대표 |
| 객체 탐지 | **yolo_2023** | 객체 탐지 — 한 격자 칸의 앵커 5개 신뢰도가 모두 문턱 아래로 떨어지지 않음(박스 2-2) | 52×52 이미지 L∞ 1/255 (8,112차원) | TinyYOLO(수정 YOLOv2, 잔차 Add, ReLU 16.8만) | 72 · 1 · 6.0 h | ○ 대표 |
| 분류 강건성(물리 섭동) | **metaroom_2023** | 실내 로봇 시각 분류(20 클래스) — 카메라 움직임 섭동 아래 분류 유지([Hu·Liu·Zhao, WFVML 2023](https://github.com/hanjianghu/metaroom_vnn_comp2023)) | 카메라 z축 이동(≈10⁻⁵ m) 또는 y축 회전(≈2.5×10⁻⁴°)으로 투영한 3×32×56 이미지 집합(5,376차원) | CNN 4층·6층(auto_LiRPA 예제 망), 466k~7.4M | 100 · 100 · 5.8 h | ○ 대표 · 실측 |
| 분류 강건성(이미지) | **cifar100_2024** | CIFAR-100 분류 강건성 — vanilla CROWN으로 바로 풀리는 샘플은 제외 | 32×32×3 이미지 L∞ | ResNet medium(17 conv)·large(19 conv), 2.5M~3.8M, BatchNorm | 200 · 2 · 5.6 h | ○ 대표(F1로 열림) · 실측 |
| 분류 강건성(이미지) | tinyimagenet_2024 | TinyImageNet(200 클래스) 분류 강건성 | 64×64×3 이미지 L∞ | ResNet medium, 3.6M, BatchNorm | 200 · 1 · 5.6 h | ○(F1) · 실측 |
| 제어·안전 | cersyve | 제어 시스템의 신경 인증서(neural certificate; 안전·Lyapunov류 함수) 검증 — CMU Intelligent Control Lab의 Cersyve.jl(ModelVerification.jl 기반)에서 생성([2025 보고서](https://arxiv.org/abs/2512.19007); 저장소 README에 과제 설명 없음†) | 상태 2~6차원 | FC 잔차 ReLU, 1k~4k | 12 · 12 · 0.3 h | ○ 실측 |
| 회귀 | collins_rul_cnn_2022 | 항공 부품 잔여 수명(RUL) 회귀 — 강건성·단조성·if-then 범위 속성 | 센서 시계열 5~40 % 섭동 | 1-D CNN ReLU 3망, 60k~262k | 62 · 3 · 6.0 h | ○ |
| 분류 강건성(속도) | cora_2024 | CORA 팀의 "Verify1s" — **1초 제한**으로 검증 속도를 재는 분류 강건성(MNIST·SVHN·CIFAR-10; 표준·IBP·집합 기반 학습 망) | 784 또는 3,072차원 L∞ | FC ReLU 7×250, 575k·1.1M | 180 · 9 · 1.5 h | ○ |
| 자연어 | safenlp_2024 | 문장 분류(NLP) 강건성 — safeNLP(ANTONIO) 팀, 임베딩 공간의 상자 섭동 | 문장 임베딩 30차원 상자 | FC ReLU, 4k | 1,080 · 2 · 6.0 h | ○ |
| 도구 시험 | soundnessbench_2026 | **도구 함정** — 검증기의 건전성(soundness)을 재기 위해 반례를 숨긴 인스턴스(기본 망 + 잔차 망, MathWorks DCRG 과제; 심는 방식은 README에 미기재) — 잘못된 인증을 내는 도구를 잡음 | 12k차원 | FC·Conv ReLU, 1.7M | 60 · 2 · 2.5 h | ○ 실측 |
| 도구 시험(메타) | relusplitter_2026 | 메타 벤치마크 — MNIST 씨앗 인스턴스 20개를 ReluSplitter로 변형해 **첫 층 불안정 뉴런 비율 20~100 %**인 변종 5개씩 생성, 속성은 씨앗과 같음(dynaroars, ASE 2025) | MNIST L∞ | 소형 FC ReLU, 13k~625k | 120 · 104 · 6.0 h | ○ |
| 도구 시험(합성) | sat_relu | "SAT ReLU" — CNF 논리식을 ReLU 망 + VNN-LIB 안전 속성으로 인코딩한 합성 벤치마크, **정답(sat/unsat)을 미리 알고** 생성(NeuroCodeBench, Manino) | 2~100차원(변수 수) | FC ReLU, 100~35k | 100 · 100 · 2.8 h | ○ 실측 |
| 구조 특수 | tllverifybench_2023 | 2단 격자(Two-Level Lattice) 망 — 출력이 무작위 실수와 부등식 | [−2, 2]² | FC ReLU, 17k~67M(onnx 최대 270 MB) | 32 · 32 · 5.3 h | ○ |
| 분류 강건성(보안) | malbeware | 악성코드 **패밀리 분류**(Malimg 25종; 실행 파일을 흑백 이미지로 변환) 강건성([Robinette 외, FormaliSE 2024](https://github.com/pkrobinette/MalBeWare)) | 이미지 L∞ 1/255·2/255·3/255 (4k차원) | FC·Conv ReLU, 102k~1.5M | 150 · 3 · 4.2 h | ○ 실측 |
| 제어·안전 | linearizenn_2024 | 항공기 택싱 영상 제어기(cGAN + 제어기) — 출력이 선형 모델 범위 안 | 상태 2 + 잠재 2차원 [−0.8, 0.8] | 203k | 60 · 10 · 15.0 h | ○(F1 Slice·Concat) |
| 분류 강건성(분포 이동) | dist_shift_2023 | 분포 이동(shear) 아래 MNIST 분류 — 생성 모델 + 분류기 연결 | 잠재 공간 792차원 공 | FC ReLU + **Sigmoid**, 342k~855k | 72 · 1 · 6.0 h | ○(F2 Sigmoid) · 실측 |
| 시스템(DB) | nn4sys | DB 학습 인덱스·카디널리티 추정 — 예측 오차 구간·단조성 | 입력 구간 | ReLU + Sigmoid, 33k~37M | 194 · 11 · 6.0 h | ✕ Concat·Slice·Split(raw) |
| 분류 강건성(Transformer) | vit_2023 | CIFAR-10 소형 Vision Transformer 강건성 | 3,072차원 L∞ 1/255 | ViT 2~3층(BatchNorm), 68k~76k | 200 · 2 · 5.6 h | ✕ Shape·Gather(raw) |
| 분류 강건성(이진화) | traffic_signs_recognition_2023 | GTSRB 표지판 분류 — **이진화(binarized)** 망 | L∞ ε ∈ {1,3,5,10,15} | BNN 905k~1.7M, Sign·Softmax·MaxPool | 45 · 3 · 6.0 h | ○ attack-only(Sign·Softmax·MaxPool forward만, verified 없음) · 실측 |
| 분류 강건성(대형) | vggnet16_2022 | ImageNet 크기 VGG-16 — 대형 망 시험 | 1픽셀~전체 150,528픽셀 L∞ | 138M, MaxPool | 18 · 1 · 6.0 h | ✕ onnx 미수신(`large_models.zip`) |
| 생성 모델 | cgan2026 | 조건부 GAN — 앞차 거리 조건으로 생성한 카메라 이미지를 판별기가 다시 거리로 예측했을 때 조건과 일치(Bak) | 거리 1 + 노이즈 4차원 | 생성기+판별기(CNN/Transformer, 32×32·64×64), 500k~68M, ConvTranspose·Sigmoid·Tanh | 21 · 8 · 6.0 h | ○(ConvTranspose·Sigmoid/Tanh, upsample 망 attack-only; small_transformer 1망 미수신) · 실측 |
| 분류 강건성(인증 학습) | challenging_certified_training_2026 | 인증 학습(certified training, MTL-IBP/CTRAIN) 망의 강건성 — CIFAR-10(ε 2/255·8/255)·TinyImageNet(1/255), cnn7·wide_cnn7 6망 | 이미지 L∞ | BatchNorm CNN 6망(3망은 외부 zip) | 60 · 6 · 6.0 h(30·120·550 s 혼합) | ○ 부분(6망 중 3 수신, 30/60 실행 가능; 나머지 `large_models.zip`) |
| 전력 시스템 | ml4acopf_2024 | 전력망 최적 조류(AC-OPF) 예측의 제약 위반 허용치 | 부하 22~402차원 섭동 | ReLU + sigmoid·2차·삼각함수, 4k~680k | 69 · 9 · 11.5 h | ✕ Transpose·MatMul |
| 제어·안전(Lyapunov) | lsnc_relu | 2-D 쿼드로터 제어기의 Lyapunov 안정성(c₁ < V(x) < c₂ 고리) | 상태 6차원 | ReLU 얕은 망 ≈ 275 | 80 · 1 · 0.6 h | ✕ Mul(var,var)·ReduceSum |
| 제어·안전 | adaptive_cruise_control_non_linear_2026 ⁂ | 적응 순항 제어(ACC) 안전 — **비선형 운동학 제약**을 속성에 포함(Rohwer) | 상태 영역, VNN-LIB **2.0**(비선형 제약) | 1망 | 50 · 1 · 1.4 h(100 s) | ✕ 2.0 전용(F3) |
| 망 비교(등가) | isomorphic_acasxu_2026 ⁂ | ACAS Xu 원본 망과 가중치를 미세 섭동(±0.001)한 복사본의 **출력 차이가 0.05 이내**인가 — 인스턴스마다 망 2개(Rohwer) | VNN-LIB 2.0, **다중 망** | 85망 | 50 · 85 · 1.4 h(100 s) | ✕ 2.0·다중 망 |
| 망 성질(단조성) | monotonic_acasxu_2026 ⁂ | ACAS Xu 등가 변형 망의 **단조성(monotonicity)** 속성(Rohwer) | VNN-LIB 2.0 | 31망 | 50 · 31 · 1.4 h(100 s) | ✕ 2.0 |
| 멀티모달 | smart_turn_multimodal_2026 ⁂ | 멀티모달(오디오 .wav + 비디오 .mp4) 입력 망의 강건성 — 오디오 ε 0.05, 비디오 ε 0.03(Rohwer) | 오디오·비디오 상자, VNN-LIB 2.0 | 42.5 MB, Quantize/Dequantize·Erf(양자화) | 50 · 1 · 1.4 h(100 s) | ✕ 양자화·2.0 |
| 객체 탐지 | collins_aerospace_benchmark ⁂ | 해상 수색·구조 UAV의 객체 탐지(사람·보트) — **YOLOv5 nano**, 관심 객체 주변 픽셀 섭동(Collins, 2023) | 이미지 국소 L∞ | 1.8M, LeakyReLU·Pow·MaxPool·Resize | 6 · 1 · 6.0 h | ✕ 비선형 |
| 객체 탐지 | cctsdb_yolo_2023 ⁂ | 교통 표지판(CCTSDB) YOLO 탐지† | 2차원 유효 입력 | Conv 잔차 ReLU + MaxPool·Clip, ≈100k | 39 · 2 · 3.8 h | ✕ Slice·Gather(raw) |

⁂ 확장 트랙(6개). † 대회 보고서·출처 저장소 어디에도 과제 서술이 없어 표 정보로만 적음(cersyve, cctsdb_yolo). 2026 저장소의 벤치마크 README는 출처 저장소 링크만 담고 있어, 설명은 각 출처 저장소(2026-10-08 확인)에서 가져왔다. 채점은 정답 10점 · 오답 **−150점** · timeout·unknown·error 0점이고 **속도 보너스는 없다**(2024·2025 보고서 명시; 벤치마크별로 1위 도구를 100으로 정규화해 합산). 즉 **오답 하나가 정답 15개를 지운다**. 참가 가능 19개의 제한 시간 합은 102.55 h(CPU 단독 완주에 4일 이상; v1.0의 15개는 78.55 h)라 측정은 벤치마크를 골라 분리 프로세스로 돈다(5.5 측정 체인 규칙). metaroom_2023은 저장소 6.22 GB 중 1.0 버전(≈ 3 GB)만 sparse로 받았다.

**대회 참가 방침(2026-09-30 결정, 2026-10-14 확인).** VNN-COMP는 unsat 점수를 형식 증명에만 주고 sat 점수는 방법을 묻지 않는 "건전한 증명기 + 반증기" 조합의 대결이며, 벤치마크마다 최대 100점을 균등 합산하므로 참가 벤치마크의 폭이 순위를 지배한다(2026 정규 24개, 오답 1건 −150). 본 프로젝트는 시나리오 C — 2026 벤치마크 30개를 우리 도구로 로컬 재현·주최 측 채점 경로로 채점해 진단 — 을 먼저 하고, 2027년 1월 공지 시점에 정식 참가(A) 또는 등록·비공식 측정(B)을 정한다. 대회 규칙·2026 순위·우리 환산 점수·유리한 점수의 기준·인접 대회 ARCH-COMP(AINNCS)와의 비교는 별도 내부 검토 문서에서 다뤘다.

**대표 예시 네 개(2026-10-08 결정).** 서로 다른 축을 드러내는 벤치마크를 골라 이 문서와 이후 설명의 공통 예시로 쓴다.

| 대표 | 벤치마크 | 인스턴스·제한 시간 | 왜 대표인가 | 현재 실측 |
|---|---|---|---|---|
| 제어·안전 | **acasxu_2023** | 45망 × 10속성 = 186개, 116 s | 입력 5차원·안전 속성·정답표 완비 → 입력 분할, 얕은 반례, 정확성 게이트의 예 | 128/186 판정, 잘못된 인증 0; 공식 1,280점(68.8 %, 11/14) |
| 객체 탐지 | **yolo_2023** | 1망 × 72속성, 300 s | 입력 8,112차원·객체 탐지 → 활성 분할, 중간 구간 비용, CPU 한계의 예 | 72개 unsat 53(GPU + 중간 α), batching(K 32) 55; 공식 530(80.3 %, 4/6) |
| 분류 강건성(물리 섭동) | **metaroom_2023** | 100망 × 100속성(1:1), 210 s | 카메라 이동·회전이라는 **물리적 섭동**을 투영 이미지 집합으로 바꾼 중간 크기 CNN → 모델 적재 비용(망 100개)과 L∞가 아닌 섭동의 예 | 정답 있는 99/99 일치; 공식 990(100 %, 공동 1/12) |
| 분류 강건성(이미지) | **cifar100_2024** | 2망 × 200속성, 100 s | ResNet·BatchNorm → F1로 열린 구조 연산, 짧은 제한 시간의 예 | 정답 unsat 127 중 39 verified · 정답 sat 33/33; 공식 580(36.3 %, 7/10) |

- "공식"은 VNN-COMP 2026 주최 측 채점 스크립트(`process_results.py`)로 우리 결과를 채점한 실측값이다. 괄호 안은 1위 대비 정규화 점수와 순위/참가 도구 수다(6.3 "대회 기준 위치").
- yolo의 공식 530은 unsat 53 결과로 채점했다. batching 55 결과는 결과 폴더를 회수하지 못해 채점하지 않았다.
- cifar100의 공식 580은 unsat 39 중 14건이 제한 시간 100 s를 넘겨 강제 timeout(0점)된 값이다.

### 1.3 출력

| 판정 | 뜻 | 받는 사람이 믿을 수 있는 것 |
|---|---|---|
| **verified** (`unsat`) | B 안의 모든 x에서 P 성립 — 수학적 증명 | 이 범위에서는 망이 안전하다 |
| **falsified** (`sat`) | P를 어기는 실제 입력 x*를 찾았고, 원 모델로 다시 돌려 확인함 | 반례 x*를 받아 직접 재현할 수 있다 |
| **unknown** | 시간이 남았는데 **더 할 수 있는 일이 없어** 멈춤 — 원인 코드 동봉(예: `leaf_too_large` 잎이 커서 정확 판정 불가, `domains_exhausted` 더 쪼갤 뉴런이 없음, F5 얕은 반례만 있음) | 아무것도 — 시간을 더 줘도 같은 답. 알고리즘의 한계 |
| **timeout** | **더 할 일이 남았는데 시간이 끝남**(큐에 조각이 남음) | 아무것도 — 다만 시간·GPU를 더 주면 바뀔 수 있음. 자원의 한계 |
| **error** | 지원 안 하는 연산 등 — 시작도 못 함 | 같음 |

판정 외에 `result.json`(판정·L·U·조각 수·환경·적용 범위)과 대회 규약의 `out.txt`(`unsat` / `sat` + 반례 / `unknown`)를 낸다. 정확성 원칙(4.1)의 첫 줄이 "**탐색 실패·예산 초과는 절대 verified가 아니다**"인 이유가 여기 있다. verified는 증명이고 나머지는 증명이 아니다. 그래서 프로젝트 전체에서 **잘못된 인증(false certification) 0건**이 판정 수보다 앞서는 목표이고, 지금까지 모든 실행에서 0건을 유지했다.

### 1.4 참고

- 함께 보는 문서: `code-spec.md`(코드 기준 사양) · `RESULTS.md`(벤치마크 결과) · `GLOSSARY.md`(용어) · `INSTALL.md`(설치)
- 참고 도구: α,β-CROWN([Xu 외 2021](https://arxiv.org/abs/2011.13824); [Wang 외 2021](https://arxiv.org/abs/2103.06624)) · NeuralSAT([Duong 외 2024](https://arxiv.org/abs/2401.14412)) · vibecheck-nn · ModelVerification.jl([Wei 외 2024](https://arxiv.org/abs/2407.01639)) · PyRAT(공개 자료)
- 대회: [VNN-COMP 2024 보고서](https://arxiv.org/abs/2412.19985) · [2025 보고서](https://arxiv.org/abs/2512.19007) · 2026 벤치마크 저장소(`benchmarks/README.md`의 명령으로 수신)

---

## 2. 요구사항

### 2.1 요구사항 목록과 현재 상태

상태: **구현** = 코드에 있고 테스트가 지킴 · **부분** = 형식·훅만 있고 본체는 뒤 순서 · **대기** = 설계만 · **위임** = 하지 않기로 함. "이 문서" 열은 그 요구가 어디서 설계로 풀리는지다.

| ID | 요구사항 | 출처 | 상태 | 이 문서 |
|---|---|---|---|---|
| R-01 | 판정 5종(verified·falsified·unknown·timeout·error) 구분, verified/falsified에 적용 범위·가정 동봉 | 정확성 원칙, 표준·규제 요구 | 구현 | 1.3, 4.1 |
| R-02 | 반례는 고정 참조 런타임(onnxruntime)으로 원 모델·원 명세에서 재검증한 뒤에만 falsified | C3, VNN-COMP 반례 제출 의무 | 구현 | 4.4 |
| R-03 | 명세: VNN-LIB 부분집합 + 내부 표현(`Problem`) 분리. 파라미터 섭동(밝기 등) 확장 지점 예약 | C1, ODD 명세 | 구현(1.0 파서) / 부분(brightness 예약, 2.0은 F3) | 1.2, 4.6 |
| R-04 | Gurobi·GPU는 독립 옵션. 부재 시 남는 기능과 반환 결과 명시 | 옵션 원칙, C6 | 구현(`abstraction × device`, MILP 백엔드 선택) | 4.8 |
| R-05 | unsat 근거의 독립 검사 수단 — 인증서 + 체커, 최소한 재실행 패키지 | C4, 표준·규제 요구 | 부분(인증서 JSON 뼈대 D10, 체커 미구현) | 4.1 |
| R-06 | 부동소수점 정책 명시 — 어느 단계가 건전한 반올림인지 | C5 | 구현(float32 조이기 + pad, L은 float64, `scope.arithmetic`) / 진행(해석적 상계 F15) | 4.3 |
| R-07 | δmax·dominance·certified accuracy를 ISO/IEC 24029-2 어휘로 산출하는 바깥층 | 표준·규제 요구 | 대기(순서 10 δmax 스크립트) | 4.2(δmax), 7 |
| R-08 | 입력 기여도(relevance형) — 형식 보장 없음을 명시한 부산물로 | — | 위임(설명 지표는 외부 도구에, 2026-09-30) / 조노토프 옵션의 부산물만 | 4.9 |
| R-09 | 재현 패키지: 모델 해시·명세·설정·커밋·환경·시간·결과를 한 파일로 | C8, 추적성 | 구현(`result.json`의 `env`·`scope`) | 1.3, 5 |
| R-10 | SMT 오라클을 테스트에 포함(소형 문제 정답 확인) | S4 | 구현(`test_leaf_agree`: Z3·MILP·BaB 일치) | 5 |
| R-11 | 검증 대상의 일반형 ∀z: A(z) ⇒ P(z, N₁(t₁(z)), …). 엔진은 곱 그래프 하나 + 상자 + 선형 Objective만 알고, 다중 망·변환·관계는 문제 생성 단계가 환원 | 02_verifier 문서, C10 | 부분(프로토타입은 망 1개 + 변환 층; `compose.py`는 6단계) | 1.1, 4.2 |
| R-12 | 입력 분할과 활성 분할을 같은 BaB 루프에 꽂는 인터페이스(`Domain`에 입력 상자 포함) | MV.jl 대조 | 구현(`InputBisect`, `split="auto"`) | 4.5 |
| R-13 | (추상화 × 연산) 지원 행렬을 코드 상수로 두고 실행 전 검사·문서화 | MV.jl 대조, C7 | 구현(`model/support.py`, 20종 + forward-only 4종) | 4.7 |
| R-14 | 결과 = 상태 5종 + 산출물(payload: counterexample·bound·reachable_set·relevance·certificate·spec_tree) 분리 | MV.jl 대조 | 구현 | 1.3 |
| R-15 | BaB 트리를 재사용 가능한 산출물(`spec_tree`: 노드별 box·splits·L·status)로 — 망 변경 시 시작 트리(IVAN), 질의 정제 시 충돌 절(학습된 충돌). 유효 조건 ①~④ | IVAN(PLDI 2023), Elsaleh 외(FMCAD 2026) | 부분(형식·훅 `init_tree`·`store`·`Problem.refines`; 구현은 6단계) | 4.5 |
| R-16 | 명세 카탈로그(`spec/catalog.py`): robustness·linear_output·detection_confidence 구현, brightness 등 예약 | 02_verifier §2.1 | 구현(3종) / 부분 | 4.6 |
| R-17 | 평가 지표: 잘못된 인증 · 반례 재현 · timeout/unknown 수 · 시간 · 메모리 · 증분 비용. 같은 하드웨어·정밀도 조건 | 02_verifier §8 | 구현(실험 기록 표 열) | 5.4 |
| R-18 | 적대적 공격 옵션 — 대표 3종(FGSM·PGD·APGD), 반례 후보의 지위(recheck 전엔 후보) | 2026-09-18 결정 | 구현 | 4.4 |
| R-19 | 도달집합형(reachability) 옵션 `method="reach"` — 조노토프 순전파로 도달 집합 R, 정제는 입력 분할, `payload.reachable_set` | 2026-09-29 지적(α,β-CROWN 편향) | 대기 | 4.9 |
| R-20 | 외부 도구 어댑터(`ExternalAdapter`, 확장 지점) — 외부 결과는 `payload.external = True`로 구분 | 같은 날 | 대기(순서 9-B) | 4.9 |
| R-21 | (번호 미사용) | — | — | — |
| R-22 | recheck 허용오차 0 — 우리 sat은 대회 기준으로도 항상 sat; 대회 모드에서는 얕은 반례를 margin δ로 unknown 처리 | 순서 8a·9f (1) 채점 경로 재현, · | 구현(`--recheck-tol 0`, `--sat-margin`) | 4.4 |

### 2.2 범위 밖과 보류

- **확률적 인증**(randomized smoothing, IRS [Ugare 외, ICLR 2024](https://arxiv.org/abs/2305.19521)): 보장 종류(확률 1−α)가 달라 판정 5종에 섞으면 건전성/완전성 구분을 깨뜨림 → 엔진에 넣지 않고, 필요하면 같은 `Problem`을 받는 별도 Certifier 층으로(2026-09-16).
- **설명 지표**(relevance·dominance류): 외부 도구에 위임, 향후 검토 이슈로만(2026-09-30).
- **시간·시스템 속성**(무한 시간 불변성·도달성·STL), 전략 합성, 증명 검사기: 별도 엔진의 일(R-11 범위 밖). Lyapunov 안정성은 별도 검토 문서에서 다루고(7.5), pendulum 폐루프 테스트 케이스만 9-B 이후 후보.
- **Transformer 계열 연산**(Softmax·LayerNorm·GELU·QKᵀ): 연산별 메모만, 프로토타입 밖(4.7).
- **생성형 모델 safeguard 강건성**: 별도 프로젝트로 분리(2026-09-18).

---

## 3. 기본 설계

### 3.1 직관 — 위와 아래에서 가두기

성질 P를 **여유 함수(margin function) m(x)**라는 수 하나로 바꾼다. m(x) > 0이면 그 입력 x에서 성질이 성립하고, m(x) ≤ 0이면 위반이다. 그러면 질문은 "B 안에서 m이 가장 낮아지는 곳(참 최소값 m*)이 0보다 위에 있는가"로 바뀐다. m*을 정확히 구하는 것은 NP-난해이므로([Katz 외, CAV 2017](https://arxiv.org/abs/1702.01135)) 직접 구하지 않고 **양쪽에서 가둔다**. 위에서는 실제 점을 찍어 "m*은 적어도 이것보다는 낮다"(상한 U)를 얻고, 아래에서는 추상화로 "m*은 절대 이것보다 낮을 수 없다"(하한 L)를 얻는다. L > 0이면 증명 끝, U ≤ 0이면 반례 끝, 그 사이면 입력 집합을 쪼개서 조각마다 다시 가둔다.

### 3.2 세 가지 전략과 그 조합

검증기 안에는 성격이 다른 전략 셋이 들어 있고, 현재 SOTA인 α,β-CROWN도 같은 골격이다([VNN-COMP 2024 보고서](https://arxiv.org/abs/2412.19985)).

| 전략 | 단계 | 성격 | 낼 수 있는 답 | 못 하는 것 |
|---|---|---|---|---|
| 반증 탐색(falsification) | ③ | **경험적(empirical)** — 망을 실제로 돌려 보며 m을 낮추는 x를 찾음(공격). 찾은 점은 recheck를 거치면 위반의 증명 | falsified | 못 찾았다고 안전한 것은 아님 |
| 추상화(abstraction) | ④ | **형식(formal)·건전(sound)·불완전(incomplete)** — 모든 x를 한 번에 과근사 | verified(L > 0일 때) | L ≤ 0이면 결론 없음(헐거움일 수도) |
| 분기 한정(branch and bound, BaB) | ⑤ | **형식·완전(complete)** — 쪼개서 ③④를 반복; 예산이 무한하면 반드시 끝남 | verified / falsified | 예산 안에 못 끝내면 timeout |

**실행 순서(현재 코드, F4 이후).** 순차다: ① 모델 적재 → ② 정식화 → ③ root(= 쪼개기 전 상자 B 전체)에서 공격 3종 → 최선점 근처 국소 탐색 → 반례면 끝 / 아니면 ④ 조이기 + CROWN → L > 0이면 끝 / 아니면 ⑤ BaB(조각마다 후보점 검사 + β-CROWN). 병렬화는 두 수준이 있는데, 벤치마크 인스턴스 간 병렬(4×2 등)은 측정 체인에서 쓰고, 조각 수준 병렬은 domain batching(GPU, `--batch-k`)이다(6.3 표 6-4 ①).

**③의 결과는 실패해도 버리지 않는다.** root 공격이 반례를 못 찾아도 최선점 x_best와 U는 ⑤로 넘어간다. 현재 쓰이는 곳은 둘이다: (i) 하위 조각의 후보점 검사에서 "부모 최선점을 자식 상자로 투영한 점"이 후보 중 하나가 되고, (ii) U − L 간격으로 진행을 잰다. 다만 현재 넘기는 것은 **최선점 하나와 그 값**뿐이고, 공격이 지나온 **경로(궤적)**나 그 점들의 활성 패턴은 보관하지 않는다.

> **메모(2026-10-08, 사용자 의도).** ③에서 APGD 등이 탐색한 경로들을 보관해 두고 BaB 단계에서 활용할 수 있으면 활용한다 — 예: 경로상 점들이 지나는 조각을 큐에서 우선 처리, 점들의 활성 패턴으로 분할 뉴런 선택, 잎 판정 warm start. 이는 7.2 (bb) BaB-Attack식 확장 (a)~(e)와 같은 방향이며, (bb)에 "(f) 공격 궤적 보관·재사용"을 후보로 추가할 것(선행: [BaB-Attack, Zhang 외 ICML 2022](https://proceedings.mlr.press/v162/zhang22ae.html)).

<figure><svg viewBox="0 0 1400 820" role="img" aria-label="검증기 처리 과정 7단계와 데이터 흐름">
<defs><marker id="ar1" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="24" fill="#222">
<rect x="40" y="40" width="420" height="120" rx="10" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="250" y="78" text-anchor="middle" font-weight="bold">입력</text>
<text x="250" y="112" text-anchor="middle" font-size="20">모델(.onnx) · 속성(VNN-LIB: 상자 B + 위반 조건)</text>
<text x="250" y="142" text-anchor="middle" font-size="20">제한 시간(instances.csv, 대회 300 s)</text>
<rect x="40" y="200" width="420" height="110" rx="10" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="250" y="238" text-anchor="middle" font-weight="bold">① 모델 적재 · ② 정식화</text>
<text x="250" y="270" text-anchor="middle" font-size="20">ONNX → 내부 DAG, 연산 지원 검사(없으면 error)</text>
<text x="250" y="296" text-anchor="middle" font-size="20">위반 조건 → 여유 함수 m(x)</text>
<line x1="250" y1="160" x2="250" y2="198" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<rect x="40" y="370" width="420" height="150" rx="10" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="250" y="406" text-anchor="middle" font-weight="bold">③ 반증 탐색(경험적) → U</text>
<text x="250" y="438" text-anchor="middle" font-size="20">root(상자 B 전체)에서 공격 FGSM·PGD·APGD</text>
<text x="250" y="464" text-anchor="middle" font-size="20">→ 최선점 x_best 근처 국소 탐색으로 더 낮춤</text>
<text x="250" y="490" text-anchor="middle" font-size="20">U = m(x_best). U ≤ 0 + recheck 통과 → falsified</text>
<text x="250" y="512" text-anchor="middle" font-size="18" fill="#7a3a1d">실패해도 x_best·U는 ⑤로 넘김</text>
<line x1="250" y1="310" x2="250" y2="368" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<rect x="520" y="370" width="420" height="150" rx="10" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="730" y="406" text-anchor="middle" font-weight="bold">④ 추상화(형식·건전·불완전) → L</text>
<text x="730" y="438" text-anchor="middle" font-size="20">중간 구간 조이기(IBP → 층별 CROWN)</text>
<text x="730" y="464" text-anchor="middle" font-size="20">CROWN 역전파(+α)로 하한 L</text>
<text x="730" y="490" text-anchor="middle" font-size="20">L &gt; 0 → verified</text>
<text x="730" y="512" text-anchor="middle" font-size="18" fill="#1f5c38">모든 x∈B에서 m(x) ≥ L 보장</text>
<line x1="460" y1="445" x2="518" y2="445" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<text x="489" y="430" text-anchor="middle" font-size="16" fill="#555">반례 없음</text>
<rect x="520" y="590" width="420" height="150" rx="10" fill="#fff8e6" stroke="#b7791f" stroke-width="2"/>
<text x="730" y="626" text-anchor="middle" font-weight="bold">⑤ 분기 한정 BaB(형식·완전화)</text>
<text x="730" y="658" text-anchor="middle" font-size="20">L ≤ 0 &lt; U 이면 조각(domain)으로 쪼갬:</text>
<text x="730" y="684" text-anchor="middle" font-size="20">불안정 ReLU 하나의 부호 또는 입력 축 하나</text>
<text x="730" y="710" text-anchor="middle" font-size="20">조각마다 후보점 검사(③′) + β-CROWN(④′)</text>
<text x="730" y="732" text-anchor="middle" font-size="18" fill="#7a5214">큐가 비면 verified · 반례 하나면 falsified · 시간 끝 timeout</text>
<line x1="730" y1="520" x2="730" y2="588" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<text x="760" y="560" font-size="16" fill="#555">L ≤ 0</text>
<rect x="1000" y="370" width="360" height="370" rx="10" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="1180" y="406" text-anchor="middle" font-weight="bold">⑥⑦ 판정 · 증거 · 출력</text>
<text x="1180" y="446" text-anchor="middle" font-size="20">반례 → onnxruntime 고정 버전 recheck</text>
<text x="1180" y="480" text-anchor="middle" font-size="20">verified / falsified /</text>
<text x="1180" y="506" text-anchor="middle" font-size="20">unknown / timeout / error</text>
<text x="1180" y="550" text-anchor="middle" font-size="20">result.json</text>
<text x="1180" y="576" text-anchor="middle" font-size="18" fill="#555">(판정·L·U·조각 수·환경·적용 범위)</text>
<text x="1180" y="616" text-anchor="middle" font-size="20">VNN-COMP out.txt</text>
<text x="1180" y="642" text-anchor="middle" font-size="18" fill="#555">unsat / sat + 반례 / unknown</text>
<line x1="940" y1="445" x2="998" y2="445" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<line x1="940" y1="665" x2="998" y2="665" stroke="#333" stroke-width="2" marker-end="url(#ar1)"/>
<path d="M250,520 L250,665 L518,665" fill="none" stroke="#b5542b" stroke-width="2" marker-end="url(#ar1)"/>
<text x="380" y="650" text-anchor="middle" font-size="16" fill="#7a3a1d">반례면 바로 ⑥⑦</text>
<text x="700" y="790" text-anchor="middle" font-size="19" fill="#555">실행 예: TinyYOLO 300 s = 조이기 ≈ 96 s(고정비) + 표본·공격 ≈ 20 s + BaB ≈ 178 s(조각당 ≈ 1 s → 조각 ≈ 175개)</text>
</g></svg>
<figcaption>그림 1. 입력에서 출력까지. ③은 경험적 반증, ④는 형식·건전·불완전, ⑤는 형식·완전화. ③의 실패는 버려지지 않고 ⑤의 후보점 검사로 이어진다.</figcaption></figure>

### 3.3 기호 — m, m*, L, U

| 기호 | 무엇인가 | 누가 만드나 | 계산 가능? |
|---|---|---|---|
| **m(x)** | **특정 입력 x 하나**에서의 여유. 망을 실제로 돌려 얻은 출력으로 계산한 수 | 망 자체 | 가능(순전파 1회) |
| **m\*** | B 안의 **모든** x 중 가장 작은 m(x). "최악의 입력에서의 여유" | 수학적 정의 | **불가능**(가능하면 검증은 끝) |
| **L** | m*의 **하한**. "어떤 x를 넣어도 m(x)는 L 이상"이라고 추상화가 **보장**하는 수 | ④ 추상화 | 가능, 헐거울 수 있음 |
| **U** | m*의 **상한**. 공격이 찾은 실제 점 x_best에서의 m(x_best) | ③ 반증 탐색 | 가능(실제 점이므로) |

항상 **L ≤ m\* ≤ U**다. L은 m*보다 낮은 쪽으로만 틀릴 수 있고(헐거움), U는 높은 쪽으로만 틀릴 수 있다(공격이 최악점을 못 찾음).

**둘 다 음수면 무엇이 다른가.** U ≤ 0은 성질을 어기는 **진짜 입력을 손에 들고 있다**는 뜻이다(recheck 통과 시 확정). L ≤ 0은 추상화가 "m*이 양수"임을 **보이지 못했다**는 뜻일 뿐, 실제 m*은 양수일 수 있다(장난감 망: L = −0.05인데 m* = 0.10). 수영장 비유로, m(x)는 한 지점의 실제 수심, m*은 가장 얕은 곳의 수심, U는 내가 발로 더듬어 찾은 얕은 곳의 수심, L은 "최소 이 깊이 이상"이라고 **보증서**가 말하는 값이다. 보증서에 "최소 −5 cm"라고 적혀 있으면 아무 보증도 안 한 것이지, 수영장이 말랐다는 뜻은 아니다.

<figure><svg viewBox="0 0 1400 300" role="img" aria-label="장난감 망의 m 값 수직선">
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="24" fill="#222">
<rect x="100" y="120" width="500" height="30" fill="#fbe3dc" stroke="#b5542b"/>
<rect x="600" y="120" width="700" height="30" fill="#dff0e5" stroke="#2f7d4f"/>
<line x1="600" y1="100" x2="600" y2="170" stroke="#222" stroke-width="2"/>
<text x="600" y="200" text-anchor="middle">0</text>
<circle cx="200" cy="135" r="9" fill="#888"/>
<text x="200" y="240" text-anchor="middle" font-size="21">L(IBP) = −0.40</text>
<text x="200" y="268" text-anchor="middle" font-size="18" fill="#555">가장 헐거운 보증</text>
<circle cx="550" cy="135" r="9" fill="#b5542b"/>
<text x="550" y="90" text-anchor="middle" font-size="21">L(CROWN) = −0.05</text>
<text x="550" y="64" text-anchor="middle" font-size="18" fill="#555">더 촘촘하지만 아직 0 아래</text>
<circle cx="700" cy="135" r="9" fill="#2f7d4f"/>
<text x="700" y="240" text-anchor="middle" font-size="21">m* = U = 0.10</text>
<text x="700" y="268" text-anchor="middle" font-size="18" fill="#555">참 최소(격자 전수 조사) = 공격이 찍은 점</text>
<text x="150" y="105" font-size="18" fill="#7a3a1d">m ≤ 0: 위반 영역</text>
<text x="1100" y="105" font-size="18" fill="#1f5c38">m &gt; 0: 성질 성립</text>
</g></svg>
<figcaption>그림 2. 장난감 망의 m 값 수직선. 세 점은 모두 m 값이며, 두 개는 도구가 보증하는 하한, 하나는 참 최소다. CROWN이 0 아래이므로 이 문제는 BaB가 필요하다.</figcaption></figure>

### 3.4 분기 한정(BaB)

**조각(domain)이란.** 입력 집합 B의 **부분집합** 하나다. "z₁ ≤ 0 조각"은 {x ∈ B : 뉴런 z₁의 값 z₁(x) ≤ 0}, 즉 **B 안에서 그 뉴런이 꺼지는 입력들의 영역**이다. 뉴런의 부호로 자르든 입력 축을 반으로 자르든, 결과는 언제나 입력 공간의 조각이다(그림 3 가운데). 나무의 노드 하나가 조각 하나이고, root(B 전체)도 조각이며, 쪼개서 생긴 것이 하위 조각(child domain)이다. 큐(queue)에는 아직 증명 못 한 조각만 들어 있다.

**왜 쪼개면 L이 오르는가.** root에서는 두 뉴런 z₁, z₂가 모두 불안정(unstable; 구간 [−0.3, 0.7]이 0을 걸침)이라 ReLU 두 개를 직선으로 완화해야 하고 헐거움이 두 번 누적된다(그림 3 왼쪽). "z₁ ≤ 0" 조각 안에서만 보면 h₁ = 0으로 **정확**해져 완화가 한 개로 줄고, L이 −0.05에서 0.44로 뛴다. "z₁ ≥ 0" 조각은 h₁ = z₁로 정확하지만 L = −0.05 그대로이므로, 남은 불안정 뉴런 z₂로 다시 쪼갠다 — 그래서 z₂가 z₁ ≥ 0 아래에만 나온다. z₁ ≤ 0 조각은 이미 증명됐으므로 더 쪼개지 않는다. 나무는 필요한 곳으로만 자라고, 이것이 BaB가 2^(불안정 뉴런 수)를 피하는 이유다([Bunel 외, JMLR 2020](https://jmlr.org/papers/v21/19-468.html)).

<figure><svg viewBox="0 0 1400 440" role="img" aria-label="ReLU 완화, 입력 공간의 조각, 쪼갠 뒤의 정확한 두 조각">
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="22" fill="#222">
<text x="230" y="40" text-anchor="middle" font-weight="bold">불안정 ReLU의 완화(root)</text>
<line x1="60" y1="300" x2="400" y2="300" stroke="#999" stroke-width="1.5"/>
<line x1="230" y1="120" x2="230" y2="330" stroke="#999" stroke-width="1.5"/>
<polygon points="110,300 230,300 370,160" fill="#fde2d8" stroke="none"/>
<path d="M110,300 L230,300 L370,160" fill="none" stroke="#222" stroke-width="4"/>
<line x1="110" y1="300" x2="370" y2="160" stroke="#b5542b" stroke-width="2.5" stroke-dasharray="8 6"/>
<text x="100" y="330" text-anchor="middle" font-size="18">l = −0.3</text>
<text x="370" y="330" text-anchor="middle" font-size="18">u = 0.7</text>
<text x="230" y="380" text-anchor="middle" font-size="18" fill="#7a3a1d">꺾인 선(ReLU)을 삼각형으로 덮음 → 헐거움</text>
<text x="230" y="408" text-anchor="middle" font-size="18" fill="#7a3a1d">위 직선 기울기 λ 고정, 아래 직선 기울기 α 선택</text>
<text x="700" y="40" text-anchor="middle" font-weight="bold">입력 공간 B의 조각</text>
<rect x="560" y="110" width="280" height="200" fill="#fff" stroke="#222" stroke-width="2.5"/>
<path d="M560,250 L840,170" fill="none" stroke="#2a5d8f" stroke-width="2.5"/>
<path d="M560,110 L560,250 L840,170 L840,110 Z" fill="#dff0e5" opacity="0.7"/>
<path d="M560,250 L560,310 L840,310 L840,170 Z" fill="#fbe3dc" opacity="0.7"/>
<text x="700" y="160" text-anchor="middle" font-size="19">z₁ ≥ 0 조각</text>
<text x="700" y="280" text-anchor="middle" font-size="19">z₁ ≤ 0 조각</text>
<text x="700" y="345" text-anchor="middle" font-size="18" fill="#2a5d8f">경계: z₁(x) = x₁ + x₂ + 0.2 = 0</text>
<text x="700" y="380" text-anchor="middle" font-size="18" fill="#555">조각 = 상자 B를 뉴런 부호(또는 입력 축)로</text>
<text x="700" y="408" text-anchor="middle" font-size="18" fill="#555">가른 입력들의 영역. 둘을 합치면 B</text>
<text x="1170" y="40" text-anchor="middle" font-weight="bold">쪼갠 뒤: 각 조각에서 정확</text>
<line x1="1000" y1="300" x2="1340" y2="300" stroke="#999" stroke-width="1.5"/>
<line x1="1170" y1="120" x2="1170" y2="330" stroke="#999" stroke-width="1.5"/>
<path d="M1050,300 L1170,300" fill="none" stroke="#b5542b" stroke-width="5"/>
<path d="M1170,300 L1310,160" fill="none" stroke="#2f7d4f" stroke-width="5"/>
<text x="1090" y="275" text-anchor="middle" font-size="18" fill="#7a3a1d">z₁ ≤ 0: h₁ = 0</text>
<text x="1270" y="230" text-anchor="middle" font-size="18" fill="#1f5c38">z₁ ≥ 0: h₁ = z₁</text>
<text x="1170" y="380" text-anchor="middle" font-size="18" fill="#555">각 조각 안에서 ReLU가 직선 하나 → 완화 0</text>
<text x="1170" y="408" text-anchor="middle" font-size="18" fill="#555">(β-CROWN이 조각 조건을 하한식에 반영)</text>
</g></svg>
<figcaption>그림 3. 왼쪽: 불안정 ReLU 하나를 삼각형(두 직선 사이)으로 덮는 완화. 가운데: 그 뉴런의 부호 경계로 입력 상자 B가 두 조각으로 갈린다 — 조각은 뉴런이 아니라 입력 영역이다. 오른쪽: 각 조각 안에서는 ReLU가 직선 하나라 완화가 사라진다.</figcaption></figure>

<figure><svg viewBox="0 0 1400 460" role="img" aria-label="장난감 망의 BaB 나무">
<defs><marker id="ar2" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="24" fill="#222">
<rect x="520" y="30" width="300" height="80" rx="10" fill="#fbe3dc" stroke="#b5542b" stroke-width="2"/>
<text x="670" y="62" text-anchor="middle" font-weight="bold">root(B 전체): L = −0.05</text>
<text x="670" y="92" text-anchor="middle" font-size="20">z₁·z₂ 모두 불안정</text>
<rect x="200" y="190" width="320" height="80" rx="10" fill="#dff0e5" stroke="#2f7d4f" stroke-width="2"/>
<text x="360" y="222" text-anchor="middle" font-weight="bold">z₁ ≤ 0 : L = 0.44 ✓</text>
<text x="360" y="252" text-anchor="middle" font-size="20">h₁ = 0 정확, z₂만 완화 (β* = 0.70)</text>
<rect x="820" y="190" width="320" height="80" rx="10" fill="#fbe3dc" stroke="#b5542b" stroke-width="2"/>
<text x="980" y="222" text-anchor="middle" font-weight="bold">z₁ ≥ 0 : L = −0.05</text>
<text x="980" y="252" text-anchor="middle" font-size="20">h₁ = z₁ 정확, z₂ 완화 남음</text>
<rect x="640" y="350" width="300" height="80" rx="10" fill="#dff0e5" stroke="#2f7d4f" stroke-width="2"/>
<text x="790" y="382" text-anchor="middle" font-weight="bold">z₁ ≥ 0, z₂ ≤ 0 : L = 0.30 ✓</text>
<text x="790" y="412" text-anchor="middle" font-size="20">완화 0개 — 정확한 선형 영역</text>
<rect x="1000" y="350" width="300" height="80" rx="10" fill="#dff0e5" stroke="#2f7d4f" stroke-width="2"/>
<text x="1150" y="382" text-anchor="middle" font-weight="bold">z₁ ≥ 0, z₂ ≥ 0 : L = 0.10 ✓</text>
<text x="1150" y="412" text-anchor="middle" font-size="20">완화 0개 — 여기가 참 최소(0.10)</text>
<line x1="620" y1="110" x2="400" y2="188" stroke="#333" stroke-width="2" marker-end="url(#ar2)"/>
<line x1="720" y1="110" x2="940" y2="188" stroke="#333" stroke-width="2" marker-end="url(#ar2)"/>
<line x1="950" y1="270" x2="810" y2="348" stroke="#333" stroke-width="2" marker-end="url(#ar2)"/>
<line x1="1010" y1="270" x2="1130" y2="348" stroke="#333" stroke-width="2" marker-end="url(#ar2)"/>
</g></svg>
<figcaption>그림 4. 장난감 망의 BaB 나무. 세 잎이 모두 양수가 되어 전체 verified. 저장소 실측값.</figcaption></figure>

잎 두 개(0.30, 0.10)에서 완화가 0개인 이유는, 두 뉴런 부호가 다 정해지면 그 조각 안에서 망이 **완전히 선형**이고 선형 함수의 상자 위 최소는 꼭짓점에서 정확히 나오기 때문이다. 그래서 두 잎의 L은 그 조각의 참 최소와 같다(0.10은 전체 m*과도 일치). TinyYOLO에서는 불안정 뉴런이 1만 6천 개라 이렇게 끝까지 갈 수 없고, "조각마다 L이 조금씩 오르다 300초가 끝나는" 것이 현재 병목이다(6.2.2).

**ReLU가 아니면.** 위 설명의 "부호로 쪼개면 조각 안에서 정확히 선형"은 ReLU처럼 **조각별 선형(piecewise linear)**인 연산(MaxPool도 k조각)에만 성립한다. Sigmoid·Tanh·GELU·SiLU는 어떻게 쪼개도 정확한 직선이 되지 않으므로, 분할은 "z의 구간을 더 좁게 잘라 완화를 더 촘촘히"가 되고 완전성은 극한에서만 성립한다(α,β-CROWN의 일반 활성화 처리 — [Shi 외, NeurIPS 2024, GenBaB](https://arxiv.org/abs/2405.21063)). 이 절을 처음 쓸 때 구현은 ReLU만 지원했고, Sigmoid/Tanh(F2)·VNN-LIB 2.0(F3)은 뒤에 더했다(4.7·6.2.5).

---

## 4. 상세 설계

3절이 "무엇을 왜"였다면 이 절은 "정확히 어떻게"다. 3절의 그림 1 일곱 단계를 따라 가되, 각 단계에서 코드가 실제로 지키는 규칙·수식·기본값과 그 근거(실측·문헌·결정 번호)를 적는다. 코드 수준의 모듈·시그니처는 `code-spec.md`에 두고 여기서는 다루지 않는다.

### 4.1 설계 원칙과 신뢰 기반

여섯 원칙은 코드보다 우선한다.

| # | 원칙 | 한 줄 뜻 | 코드에서의 모습 |
|---|---|---|---|
| 1 | **판정 5종, 탐색 실패 ≠ 성공** | verified는 증명일 때만. 예산 초과·탐색 실패는 unknown/timeout | `Result.status` 5종, unknown에 원인 코드(`leaf_too_large`·`domains_exhausted`·`shallow_counterexample` 등) |
| 2 | **독립 검사** | 추상화 코드는 다른 계산 경로와 대조해야 완성 | `test_sound_grid`(격자 최소 ≥ L), `test_lp_dominates_crown`(LP ≥ CROWN α0), auto_LiRPA 교차 검사(`test_engines`) |
| 3 | **위반 조건 → m = maxᵢ** | VNN-LIB 출력 제약은 위반 조건. 한 항의 행들이 논리곱이므로 성질 성립 = 어느 한 행이 양수 | `Objective(C, d)`의 m(y) = maxᵢ(Cᵢ·y − dᵢ); 추상화는 행별 Lᵢ → L = maxᵢ Lᵢ(4.2) |
| 4 | **적용 범위를 결과에 동봉** | 어떤 산술·추상화·옵션·예산·외부 도구로 얻은 판정인지 | `Result.scope`(arithmetic·abstraction·engine·budget·external_tool), `Result.env`(패키지 버전·커밋·장치) |
| 5 | **건전성과 완전성 구분** | 추상화는 건전·불완전, BaB는 예산 무한일 때만 완전. 실수 모델 ≠ float32 | float32 조이기 + 여유(pad), 최종 L float64; `scope.arithmetic`에 기록 |
| 6 | **작은 신뢰 기반(trusted base)** | 건전성이 걸린 부분만 작게 두고, 나머지는 틀려도 성능만 바뀌게 | 아래 그림 6 |

<figure><svg viewBox="0 0 1400 520" role="img" aria-label="신뢰 기반과 교체 가능한 부품">
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="22" fill="#222">
<rect x="40" y="40" width="620" height="440" rx="12" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2.5"/>
<text x="350" y="80" text-anchor="middle" font-weight="bold" font-size="24">신뢰 기반 — 여기가 틀리면 잘못된 인증</text>
<rect x="70" y="110" width="560" height="60" rx="8" fill="#fff" stroke="#2f7d4f"/>
<text x="350" y="147" text-anchor="middle">④ 하한 계산: 완화 부등식 · 역전파 · 중간 구간 ⊇ 실제</text>
<rect x="70" y="185" width="560" height="60" rx="8" fill="#fff" stroke="#2f7d4f"/>
<text x="350" y="222" text-anchor="middle">⑤ 불변조건: 조각 합집합 = 원 영역 · β ≥ 0</text>
<rect x="70" y="260" width="560" height="60" rx="8" fill="#fff" stroke="#2f7d4f"/>
<text x="350" y="297" text-anchor="middle">⑥ recheck: onnxruntime 고정 버전 · 원 상자 · 원 위반 항</text>
<rect x="70" y="335" width="560" height="60" rx="8" fill="#fff" stroke="#2f7d4f"/>
<text x="350" y="372" text-anchor="middle">float32 → float64 전환과 여유(pad) · 재사용 시 정제 관계 검사</text>
<text x="350" y="440" text-anchor="middle" font-size="19" fill="#1f5c38">독립 검사(격자·LP·타 엔진)로 상시 대조</text>
<rect x="720" y="40" width="640" height="440" rx="12" fill="#f7f7f7" stroke="#888" stroke-width="2" stroke-dasharray="8 6"/>
<text x="1040" y="80" text-anchor="middle" font-weight="bold" font-size="24">교체 가능한 부품 — 틀려도 성능·정밀도만 바뀜</text>
<text x="1040" y="140" text-anchor="middle">공격 종류·예산·시작점 (③)</text>
<text x="1040" y="185" text-anchor="middle">추상화 종류·α 반복 수·중간 구간 옵션</text>
<text x="1040" y="230" text-anchor="middle">탐색 정책(큐 순서)·분할 규칙·분할 점수</text>
<text x="1040" y="275" text-anchor="middle">잎 정확 판정(Z3/MILP) 사용 여부</text>
<text x="1040" y="320" text-anchor="middle">후보점 검사·국소 탐색·margin δ</text>
<text x="1040" y="365" text-anchor="middle">GPU·배치·엔진(lirpa 오라클)</text>
<text x="1040" y="440" text-anchor="middle" font-size="19" fill="#555">여기서 실험·교체가 자유로운 이유</text>
</g></svg>
<figcaption>그림 6. 건전성은 왼쪽 네 가지에만 의존한다. 오른쪽은 모두 "더 빨리·더 많이 판정하기" 위한 부품이라 바꿔도 잘못된 인증이 생기지 않는다. 그래서 6절의 성공·기각 실험들을 안전하게 반복할 수 있었다.</figcaption></figure>

### 4.2 정식화 — 위반 조건에서 여유 함수까지

VNN-LIB의 출력 제약은 **위반 조건**이다. 한 위반 항 T는 행 aᵢ·y ≤ bᵢ들의 논리곱이므로, 성질이 성립한다(T가 거짓)는 것은 **어느 한 행이라도** aᵢ·y − bᵢ > 0이라는 뜻이고, 따라서

m(x) = maxᵢ (aᵢ·f(x) − bᵢ), verified ⇔ ∀x ∈ B: m(x) > 0

이다. "모든 행이 > 0"으로 두면 충분조건이지 필요조건이 아니어서 참인 성질을 unknown으로 남긴다 — TinyYOLO 명세(한 항에 행 5개)에서 실제로 드러나 초기 버전에서 고친 규칙이다.

| 요소 | 규칙 |
|---|---|
| 추상화 ④ | 행마다 하한 Lᵢ를 구하고 **L = maxᵢ Lᵢ**. 어느 행이 이기는지는 조각마다 달라질 수 있어 헐거울 수 있고, BaB가 회복 |
| 공격 ③ | 목적 f(x) = min_k maxᵢ m_{k,i}(x)를 **최소화**(항 k가 여럿이면 가장 쉬운 항). f ≤ 0이면 어떤 항이 통째로 위반 |
| 잎 판정 | 위반 항을 논리곱 그대로 인코딩(Z3 `And`, MILP 행별 제약) → 원래 정확 |
| 논리합 `(or T₁ T₂ …)` | 항별로 따로 검증. 모두 verified여야 verified, 하나라도 falsified면 falsified |
| recheck | 입력이 상자 안 **그리고** onnxruntime 출력이 어느 한 항 T_k를 **전부** 만족(허용오차 0) |

예: 분류 로짓 (3.2, 1.1, 0.5)에서 정답 0번이면 m = 3.2 − 1.1 = 2.1. TinyYOLO 중심 이미지의 앵커 로짓 [−7.16, −6.26, −3.90, −3.72, 0.43]에 위반 조건 "모두 ≤ −1"이면 m = max(로짓 + 1) = 1.43 — 다섯째 앵커 하나가 성질을 지탱한다. ACAS prop_2(위반 = "COC가 최대 점수")는 m = maxᵢ(Yᵢ − Y₀)다.

### 4.3 추상화 — 하한을 만드는 세 부품

**(a) 중간 구간(intermediate bounds) 조이기.** ReLU 직전 값 z의 범위 [l, u]를 뉴런마다 구한다. l ≥ 0이면 항상 켜짐, u ≤ 0이면 항상 꺼짐(안정), 0을 걸치면 불안정이고 완화가 필요하다. 두 옵션이 있다.

| 옵션 | 방법 | 비용 | 품질 |
|---|---|---|---|
| `inter="ibp"` | 구간을 층마다 앞으로 전파 | TinyYOLO 0.005 s | 뉴런 간 상관을 잃어 헐겁다. 작은 예: x ∈ [−1,1]², z₁ = x₁ + x₂, z₂ = x₁ − x₂, w = z₁ − z₂이면 IBP는 w ∈ [−4, 4] |
| `inter="crown"` (**기본**) | 층 1부터 차례로, 각 뉴런 z를 잠시 출력으로 보고 z와 −z를 역전파해 [l, u]를 다시 구함. 다음 층은 조인 구간을 씀 | TinyYOLO 132,140행 ≈ 96 s(고정비) | 같은 예에서 w = 2x₂ → [−2, 2](실제 범위). TinyYOLO L_root −38,405 → −2.62 |

비용을 줄이는 두 장치가 있다. **원뿔 제한(backward cone)**: 출력 칸에 영향을 주는(수용 영역 안의) IBP-불안정 뉴런만 조인다 — 결과는 전부 계산과 소수 10자리까지 같고 시간 755 → 443 s. **float32 + 여유(pad)**: 조이기는 float32로 하고 각 구간에 여유 10⁻⁵를 더해 넓힌 뒤 부모 구간과 교집합을 취하며, 최종 L은 float64로 계산한다(443 → 103 s). CUDA는 CPU와 반올림이 달라 전용 pad 2×10⁻⁵를 쓴다(해석적 상계는 F15, 미착수). 조노토프(zonotope) 순전파로 중간 구간을 만드는 옵션 `inter="zono"`는 시간이 1/6이지만 L_root가 수천 배 나빠져 미채택이다(6.2.2).

**(b) CROWN 역전파 — 선형식 하나를 되밀어 하한 얻기.** 출력의 선형식 m = c·y를 층을 거슬러 입력 x의 1차식 m ≥ Λ·x + c₀로 바꾸고, 상자에서 그 최소를 읽는다. 선형층은 등식 대입이고 ReLU에서만 부등식이 된다(그림 7).

<figure><svg viewBox="0 0 1400 560" role="img" aria-label="장난감 망에서 CROWN 역전파가 계수를 옮기는 네 단계">
<defs><marker id="ar7" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="22" fill="#222">
<rect x="60" y="40" width="300" height="90" rx="10" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="210" y="75" text-anchor="middle" font-weight="bold">출력 y</text>
<text x="210" y="108" text-anchor="middle" font-size="20">m = 1·y</text>
<rect x="400" y="40" width="300" height="90" rx="10" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="550" y="75" text-anchor="middle" font-weight="bold">선형층 대입(등식)</text>
<text x="550" y="108" text-anchor="middle" font-size="20">m = −h₁ − h₂ + 1</text>
<rect x="740" y="40" width="300" height="90" rx="10" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="890" y="75" text-anchor="middle" font-weight="bold">ReLU 치환(부등식)</text>
<text x="890" y="108" text-anchor="middle" font-size="20">m ≥ −0.7(z₁+z₂) + 0.58</text>
<rect x="1080" y="40" width="280" height="90" rx="10" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="1220" y="75" text-anchor="middle" font-weight="bold">선형층 대입(등식)</text>
<text x="1220" y="108" text-anchor="middle" font-size="20">m ≥ −1.4x₁ + 0.30</text>
<line x1="360" y1="85" x2="398" y2="85" stroke="#333" stroke-width="2" marker-end="url(#ar7)"/>
<line x1="700" y1="85" x2="738" y2="85" stroke="#333" stroke-width="2" marker-end="url(#ar7)"/>
<line x1="1040" y1="85" x2="1078" y2="85" stroke="#333" stroke-width="2" marker-end="url(#ar7)"/>
<text x="210" y="175" text-anchor="middle" font-size="19" fill="#555">계수 [1]이 y 위에</text>
<text x="550" y="175" text-anchor="middle" font-size="19" fill="#555">계수 [−1, −1]이 h 위로</text>
<text x="890" y="175" text-anchor="middle" font-size="19" fill="#7a3a1d">계수 음수 → h를 위에서 누르는 직선</text>
<text x="890" y="200" text-anchor="middle" font-size="19" fill="#7a3a1d">h ≤ λ(z − l), λ = u/(u−l) = 0.7</text>
<text x="1220" y="175" text-anchor="middle" font-size="19" fill="#555">Λ = [−1.4, 0] — x₂가 상쇄됨</text>
<text x="1220" y="200" text-anchor="middle" font-size="19" fill="#555">(IBP가 못 보는 상관관계)</text>
<rect x="60" y="260" width="1300" height="130" rx="10" fill="#fff" stroke="#999" stroke-width="1.5"/>
<text x="710" y="300" text-anchor="middle" font-weight="bold">상자에서 최소 읽기: Λᵢ &lt; 0인 축은 큰 끝, Λᵢ &gt; 0인 축은 작은 끝</text>
<text x="710" y="338" text-anchor="middle" font-size="20">−1.4x₁은 x₁ = 0.25에서 최소 → L = −0.35 + 0.30 = −0.05 (저장소 실측과 일치)</text>
<text x="710" y="370" text-anchor="middle" font-size="19" fill="#555">그 꼭짓점 x* = (0.25, ·)가 바로 4.4의 "후보점" — 하한이 가장 위험하다고 지목한 점</text>
<text x="710" y="440" text-anchor="middle" font-size="20">계수가 양수였다면: h를 아래에서 받치는 직선 h ≥ αz, 기울기 α ∈ [0,1]은 자유 → α-CROWN이 경사 상승으로 고름</text>
<text x="710" y="475" text-anchor="middle" font-size="19" fill="#555">"계수 양수 → 아래 직선 → α 있음 / 계수 음수 → 위 직선 → λ 고정". 깊은 망에서는 한 층 안에서도 뉴런마다 섞인다</text>
<text x="710" y="520" text-anchor="middle" font-size="19" fill="#555">비교: IBP −0.40 · CROWN −0.05 · LP(삼각 완화 최적) −0.05 · 참 최소 0.10</text>
</g></svg>
<figcaption>그림 7. 장난감 망에서 계수가 출력에서 입력으로 옮겨 가는 과정. CROWN([Zhang 외, NeurIPS 2018](https://arxiv.org/abs/1811.00866))의 핵심은 "되밀기 한 번 = 선형식 하나의 하한"이다.</figcaption></figure>

**CROWN의 두 용도.** 같은 역전파를 (a) 중간 뉴런 z의 [l, u]를 구하는 데(조이기, 비용의 대부분), (b) 최종 m의 하한 L을 구하는 데 쓴다. 코드로는 `prepare(inter="crown")`이 (a), `bound`가 (b)다.

**(c) α와 β.** α는 불안정 ReLU 아래 직선의 기울기이고, 어느 값이든 건전하므로 L이 커지는 방향으로 경사 상승해 고른다(α-CROWN, [Xu 외, ICLR 2021](https://arxiv.org/abs/2011.13824)). 삼각 완화 LP의 라그랑주 쌍대를 α로 매개화한 것이 CROWN이라, 최적 α의 CROWN = LP 하한이다([Salman 외, NeurIPS 2019](https://arxiv.org/abs/1902.08722)). 실측에서 α 20회는 CROWN–LP 격차의 평균 49 %를 메웠다. 현재 α는 (b) 최종 하한에만 쓰고 (a) 중간 구간에는 안 쓰는데, auto_LiRPA 대조에서 중간 구간까지 α를 최적화하면 ACAS root L이 2~4배 개선됨을 보아(비용 150배) 중간 구간 α(F10-α)를 옵션으로 구현했다(6.2.1·6.2.2). β는 BaB의 분할 조건 zⱼ ≥ 0 등을 라그랑주 승수로 하한식에 반영하는 변수다(β-CROWN, [Wang 외, NeurIPS 2021](https://arxiv.org/abs/2103.06624)); β ≥ 0이면 건전하고, 기본 20회 반복이며 10·40회는 판정을 바꾸지 못했다(E1). GCP-CROWN([Zhang 외, NeurIPS 2022](https://arxiv.org/abs/2208.05740))은 split 제약을 임의 선형 제약(cutting plane) 묶음으로 일반화한 것으로, 현재 구현은 split형 β만 갖는다(검토 이슈).

**순전파 조노토프와의 비교.** 조노토프(DeepZ 계열, [Singh 외, NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/f2f446980d8e971ef3da97af089481c3-Abstract.html))는 입력을 "중심 + 생성자 방향들"로 표현해 앞으로 밀며, 한 번에 모든 층의 구간과 출력 도달 집합이 나오지만 완화가 고정(α 없음)이고 큰 입력에서 메모리가 급증한다(TinyYOLO 6.5 GB). CROWN은 선형식 하나당 역전파 한 번이라 중간 구간을 뉴런마다 따로 구해야 하지만 α·β로 더 촘촘하다. 본 구현은 CROWN을 기본으로, 조노토프를 옵션(`inter="zono"`, 도달집합형 방식의 주 경로 후보)으로 둔다.

### 4.4 반증 탐색 — 공격·국소 탐색·후보점·recheck

**공격 3종**. 목적은 모두 f(x) = min_k maxᵢ m_{k,i}(x)를 상자 B 안에서 최소화하는 것이고, 스텝마다 상자로 투영한다(`clip(x, lo, hi)` — B는 폭 0 성분이 있을 수 있어 ℓ∞ 공이 아니다).

| 공격 | 직관 | 출처 | 우리 구현의 차이 |
|---|---|---|---|
| FGSM | 경사 부호 방향으로 상자 끝까지 한 번에 | [Goodfellow 외, ICLR 2015](https://arxiv.org/abs/1412.6572) | ε·sign 대신 상자 끝점으로 투영, 무작위 재시작 |
| PGD | 작은 스텝 반복 + 투영 | [Madry 외, ICLR 2018](https://arxiv.org/abs/1706.06083) | 스텝 = 폭 × 0.01, f ≤ 0이면 즉시 후보 반환 |
| APGD(**기본**) | 스텝을 진행에 따라 자동 축소, 체크포인트에서 재출발, 모멘텀 | [Croce·Hein, ICML 2020](https://arxiv.org/abs/2003.01690) | 손실이 CE/DLR이 아닌 우리 f. E2 실측: 10개 벤치마크 모두 APGD ≥ PGD ≥ FGSM |

**공통 규칙.** (1) 시작점은 상자 안 무작위 표본 2만 점(512개씩 순전파, 공격 시간의 30 % 상한)의 최선점. (2) root 예산 = 제한 시간 × 10 %, patience 20(연속 20회 개선 없으면 중단). 재시작 횟수를 고정했던 초기 설계는 예산의 1 %도 못 쓰고 끝나 무작위 표본보다 못했다 — 그래서 "시간이 남는 동안 재시작"으로 바꿨다. (3) 결과는 **후보**다. (4) 조각(domain)의 활성 분할 조건은 공격에 강제하지 않는다 — 조각 밖에서 찾은 점도 원 문제의 반례라 건전하다. (5) 하위 조각에서는 경사 공격을 돌리지 않는다(아래 후보점 검사). (6) 스텝·재시작·시간·U를 `payload.attack`에 기록.

**국소 탐색(local search, 9e 채택).** root 공격의 최선점 x_best 근처를 좌표 하강으로 더 뒤진다: 축별 스텝 h₀ = 폭 × 10⁻³에서 시작해 모든 축의 x ± hᵢeᵢ를 배치 순전파하고, 개선이 없으면 h를 반감, float32에서 시험점이 x와 같아지면(h_underflow) 멈춘다. 예산은 공격 예산의 5 %. ACAS 1_3 prop_2의 얕은 반례(U +5.0×10⁻⁴ → −7.4×10⁻⁶)를 3.3 s에 찾았고 전체 비용은 root 공격의 2.2 %였다. 입력 8,112차원인 yolo 프리셋에서는 반복 1회 ≈ 15 s라 제외.

**후보점 검사(candidate check, 8b′).** 하위 조각에서는 하한을 먼저 구하고 L ≤ 0일 때만 세 점을 순전파로 재 본다: (i) 하한 선형식 Λ·x + c의 최소 꼭짓점 x* = 중심 − sign(Λ)·반지름(그림 7), (ii) 조각 중심, (iii) 부모의 x_best를 자식 상자로 투영한 점. m ≤ 0이면 recheck를 거쳐 falsified(사유 `candidate`). 비용은 조각당 순전파 2~3회(전체의 4 %). 조각마다 APGD를 재시작하던 종전 방식은 같은 시작점·같은 난수열로 같은 궤적을 207번 반복하고 시간의 76~92 %를 먹었다(8b 진단). 후보점으로 바꾸자 ACAS 판정 119 → 128, 조각 처리량 4.1배. 이 꼭짓점 검사는 α,β-CROWN `get_primal_upper_bound`(기본 꺼짐)에 선행 구현이 있다(2026-10-08 확인) — 우리 것은 새 기법이 아니라 "기본 켬 + recheck 0 + 부모 최선점 상속"이라는 구성 선택이다. 행별 꼭짓점·상한 선형 함수 최소점 확장(`--cand-extra`)과 후보점 뒤 경사 스텝(`child_steps`)은 이득 0으로 미채택.

**recheck와 margin δ.** 반례 후보는 onnxruntime(고정 버전)으로 원 모델을 돌려 상자 안 + 위반 항 전체 만족을 **허용오차 0**으로 확인한다(대회 2026 채점도 출력 허용오차 0). 대회 모드(`*_vnncomp` 프리셋)에서는 `--sat-margin δ`(1e-4 scaled)를 두어 m이 −δ_eff보다 얕은 반례는 sat으로 내지 않고 탐색을 계속하며, 끝까지 깊은 반례가 없으면 **unknown**(사유 `shallow_counterexample`)으로 둔다 — 주최 측의 다른 onnxruntime 버전·스레드에서 부호가 뒤집혀 −150이 될 위험을 없애기 위해 sat 2건(+20)을 포기하는 교환이다. 기본 프리셋은 δ = 0으로 비트 동일. 이 교환의 크기는 2026-12에 처음 벤치마크 규모로 쟀다 — `*_vnncomp` 프리셋 16개 벤치마크에서 여유 때문에 잃은 sat이 73건이고, 차이 합은 −720점이다(sat_relu −500이 대부분, 6.3 표 6-3l). 피하는 벌점 쪽은 그 뒤 따로 쟀다(6.3 "출력 여유의 값 결정").

**verified 직전 onnxruntime float32 후보 탐색(`--ort-search`).** *무엇을*: 증명이 끝나 verified를 내기 직전에, 입력 상자 안에서 후보 점을 더 만들어 원 ONNX를 onnxruntime float32로 묶음 평가한다. 후보는 두 가지다 — 재검사에서 떨어진 반례 후보(seed)의 float32 격자 이웃(±4 ulp와 상자 폭 대비 작은 반경의 균등 난수)과 상자 안 균등 난수. 위반으로 보이는 점은 종전 recheck(켜져 있으면 입력 허용오차 0 · 2.0 엄격 재검사까지)에 넣고, 통과한 첫 점으로 falsified(사유 `ort_search`)를 낸다. 못 찾으면 verified 그대로다(`src/nn_verifier/attack/ort_search.py`, 판정 변경은 `bab/loop.py`의 verified 직전 단계). *왜*: 하한 L은 실수 산술의 보장이다. 그런데 대회는 원 망을 onnxruntime float32로 실행해 반례를 판정한다. adaptive_cruise_control_non_linear_2026에서는 뿌리 하한이 5.49 × 10⁻⁷뿐이라, 실수로는 반례가 없는데 float32 실행에서는 상자 안 격자 점의 2~49 %가 반례였다. 공격이 torch에서 찾은 후보 한 점이 onnxruntime 재검사에서 떨어지자 종전 코드는 다른 점을 시도하지 않고 verified로 끝냈고, 정답 sat인 5건을 unsat으로 냈다. *발동 조건*: "이 실행에서 반례 후보가 onnxruntime 재검사에서 떨어진 적이 있을 때"(신호 A)만 돈다. 하한 문턱 τ는 쓰지 않는다 — 망마다 float32 오차 크기를 추정할 방법이 없고, CPU 19개 verified 687건 조사에서 하한 1e-6~1e-2인 155건은 전부 정답 unsat이었다. 예산은 min(시간 몫 0.05 × timeout, 남은 시간)과 점 수 상한 N 1000이다. *건전성 방향*: 이 단계는 verified를 falsified로만 바꾸고 새 verified를 만들지 않는다. 반례는 종전과 같이 recheck를 통과한 뒤에만 falsified다(4.1 원칙). *근거*: Jia · Rinard, "Exploiting Verified Neural Networks via Floating Point Numerical Error"(arXiv:2003.03021 v4) 4절 Algorithm 1 — 완전 검증기가 robust라 한 점 근처의 작은 난수 탐색으로 float32 실행 반례를 찾는다. 우리 변형은 언덕 오르기 대신 seed 이웃과 상자 난수의 묶음 평가이고, verified 직전 후처리로만 쓰며, 판정은 recheck 통과 때만 바꾼다. 참고 코드는 복사하지 않았다. *한계*: 신호 A는 공격이 torch에서 후보를 찾았을 때만 생기므로, 공격이 후보조차 못 찾은 float32 반례는 이 조건으로 잡지 못한다. 넓힌 조건 `always`(verified면 항상)는 회귀 표본 25건에서 적중 0이라 옵션으로만 둔다. 출력 여유가 켜진 프리셋에서는 탐색이 찾은 반례가 여유 안이면 falsified가 아니라 unknown이 된다. 떨어진 점 보관(`_ORT_BANK`)이 모듈 전역이라 프로세스 안 스레드 병렬에는 안전하지 않다. 코드 기본값은 `off`(비트 동일)이고, 프리셋 항목 전부에 `rejected`를 넣었다.

### 4.5 분기 한정(BaB) — 실행 순서·분할·종료

**root 단계의 실제 순서(F4 이후).**

| 순서 | 단계 | 내용 | 비용(실측) |
|---|---|---|---|
| 0 | 지원 검사 | 지원 행렬 위반이면 `error: unsupported_op` | — |
| 1 | ③ root 공격 | APGD, 예산 10 %, patience 20, 표본 2만 최선점 시작 | 예산 안 |
| 2 | ③ 국소 탐색 | 좌표 하강, 공격 예산의 5 % | ACAS 186 합 13 s |
| 3 | ④ 조이기 | 층별 CROWN, 원뿔 제한, float32 + pad — 1·2에서 반례가 나오면 **생략** | TinyYOLO 96~111 s, ACAS ≈ 2 ms |
| 4 | ④ root 하한 | α-CROWN(yolo α 20회, ACAS α 0) | TinyYOLO 2.4 s |
| 5 | ⑤ BaB | 조각마다 β 20회 → 후보점 검사 | TinyYOLO 조각당 ≈ 1.2 s, ACAS 13~19 ms |

공격을 조이기 앞에 둔 이유(F4): 공격은 중간 구간을 쓰지 않으므로 성공하면 조이기 비용을 통째로 아끼고, 실패하면 같은 일을 순서만 바꿔 한다. 판정·bound가 12/12 비트 동일임을 확인하고 채택했다.

**루프.** 큐에서 L이 가장 낮은 조각을 꺼내(`MinLowerBoundFirst`) 둘로 쪼개고, 자식마다 β-CROWN → L > 0이면 증명(큐에서 제외) / 아니면 후보점 검사 → (옵션) 잎 판정 → 큐에 넣는다. 큐가 비면 verified(`bab_exhausted`), 어느 조각에서든 반례가 recheck를 통과하면 falsified, 예산이 끝나면 timeout, 더 할 일이 없으면 unknown. 조각 하나는 "입력 상자 + 분할 제약 목록"이다:

```
root  X, []                       L = −0.9   → z₃ 분할 (점수 최대)
├─ A  X, [z₃ ≤ 0]                 L = +0.2   증명
└─ B  X, [z₃ ≥ 0]                 L = −0.4   → z₇ 분할
   ├─ B1  X, [z₃ ≥ 0, z₇ ≤ 0]     L = +0.1   증명
   └─ B2  X, [z₃ ≥ 0, z₇ ≥ 0]     L = −0.1   큐에 남음 (다음 pop)
```

**두 가지 분할과 자동 선택.** 활성 분할(activation split)은 불안정 뉴런 하나의 부호로, 입력 분할(input split, `InputBisect`)은 가장 넓은 정규화 축을 반으로 자른다. 어느 축을 자를지는 옵션 `--input-axis {width, coefg, sum}`으로 고를 수 있다. 기본 `width`는 종전 그대로 가장 넓은 정규화 축이고, `coefg`·`sum`은 축의 폭에 그 축이 출력 bound에 주는 영향(역전파 계수)을 곱해 점수를 매기는 ReluVal(Wang 외 2018, arXiv:1804.10829 §5.2) smear의 우리 변형이다. `coefg`는 acasxu에서 잃은 판정 없이 unsat 23건을 더 닫아 acasxu 프리셋에 채택했고, `sum`은 isomorphic_acasxu_2026에서 첫 unsat 5건을 냈지만 acasxu 전체에서는 판정 2건을 잃어 acasxu에는 쓰지 않고 isomorphic_acasxu_2026 프리셋에만 채택했다. `split="auto"`는 입력 ≤ 16차원이면 입력 분할, 아니면 활성 분할이다 — 이론값이 아니라 ACAS(5)와 TinyYOLO(8,112)를 가르는 휴리스틱이다. 입력 분할 자식은 자기 상자에서 조이기를 다시 하므로(ACAS 8 ms) **모든 층의 중간 구간이 동시에 좁아지고**, 활성 분할 자식은 부모 구간을 상속하며 쪼갠 뉴런만 안정이 된다 — 그래서 뒤 층 뉴런의 간접 효과는 회수되지 않는다(β-CROWN의 의도된 설계; α,β-CROWN도 `fix_interm_bounds=True`). 이 빈자리가 조각별 재조이기(per-domain retightening)의 자리인데, 분할의 99.8 %가 마지막 ReLU 층에서 일어나 조일 뒤 층이 없어 미채택이다(8d; 중간 층 강제 분할 가설도 9c에서 기각). 분할 점수는 BaBSR 계열(Λ⁻·λ·l, [Bunel 외, JMLR 2020](https://jmlr.org/papers/v21/19-468.html))을 유지하고 FSB([De Palma 외 2021](https://arxiv.org/abs/2104.06718))·큐 정렬 변경은 batching 뒤 재검토한다.

**잎 정확 판정(leaf exact decision).** 불안정 뉴런이 `leaf_max` 이하인 조각을 Z3(QF_LRA, 정확·유리수 산술) 또는 MILP(빅M, HiGHS/SCIP/Gurobi 선택)에 넘겨 완전 판정하는 옵션이다. ACAS 186 실측에서 켜면 판정 128 → 104로 **줄었다**(잎 시간 70 %, 증명 4.3 %): 입력 분할 ACAS는 조각당 13~19 ms의 처리량이 지배하는 영역이라 2 s 잎 호출 하나가 조각 110개를 밀어내고, 잎이 2 s 안에 닫는 조각은 BaB로도 쉽게 닫힌다. 결론은 **기본 꺼짐, 작은 망·깊은 활성 분할 잎 전용 옵션**. Z3의 timeout이 지켜지지 않아 한 호출이 4.3 h를 쓴 일이 있어 우리 쪽 강제 중단 타이머를 두었다.

### 4.6 입출력 인터페이스 — VNN-COMP 규약

**스크립트 세 개**(`scripts/`): `install_tool.sh`(의존성 설치), `prepare_instance.sh`(적재·지원 검사·파싱만, 분석 금지, 10분; 지원 밖이면 비영 종료로 정직하게 건너뜀), `run_instance.sh`(검증 → `out.txt`). 벤치마크별 설정은 `scripts/presets.json`.

| 우리 `Status` | `out.txt` 첫 줄 | 둘째 줄 | 채점 |
|---|---|---|---|
| VERIFIED | `unsat` | — | 정답 +10 / 오답 −150 |
| FALSIFIED | `sat` | `((X_0 v₀) … (Y_0 w₀) …)` — Y는 **onnxruntime 출력** | 유효 +10 / 아니면 −150. 입증 책임은 sat을 낸 쪽 |
| UNKNOWN · TIMEOUT · ERROR | `unknown` · `timeout` · `error` | — | 0 |

**표기법.** 인스턴스 = `instances.csv`의 한 행 (onnx, vnnlib, timeout). ACAS `ACASXU_run2a_a_b_batch_2000.onnx`는 망 N_{a,b}(a = 직전 조언 1~5, b = 충돌까지 시간 구간 1~9), `prop_k`는 Reluplex 논문의 φ_k — "1_3 prop_2"는 N_{1,3}에 속성 2. TinyYOLO `prop_000221_eps_1_255`는 221번 이미지 ±1/255. 상자에는 두 종류가 있다: 분류·탐지 벤치마크는 **점 하나 주변의 작은 이웃**, ACAS는 **운항 조건 영역 전체**(prop_1은 거리 55,948~60,760 ft 등) — 후자가 입력 분할이 필요한 이유다. **정답 기준은 VNN-COMP 2026**(2024 병기): ACAS 정답은 세 연도 동일(unsat 139·sat 47), yolo는 연도마다 72개를 다시 뽑아 2024와 13개만 겹치므로 결과에 연도를 명시한다. 2026 벤치마크 저장소는 VNN-LIB 1.0/2.0 두 버전 폴더를 두고 우리 파서는 1.0만 읽는다(2.0은 F3).

### 4.7 연산 지원과 확장 지점

지원 여부는 **모델 이름이 아니라 연산(op) 행**으로 관리한다. 지원 밖 연산이 하나라도 있으면 적재 단계에서 `error`로 거부하고 근사하거나 건너뛰지 않는다. 예외는 **forward-only** 행이다 — 완화는 없지만 순전파는 되는 연산만 있는 망은 attack-only 모드로 돌려 반례(sat)만 낼 수 있고 verified는 내지 않는다.

| 구분 | 연산(22종 — F1 18종 + Sigmoid·ConvTranspose + LeakyRelu·MaxPool(재작성); forward-only 5종은 별도 행) | 비고 |
|---|---|---|
| 선형 | `Gemm`, `MatMul`(상수×변수), `Conv`(stride·pad), **`ConvTranspose`(역전파 = zero-pad + conv2d)**, `BatchNormalization`(Conv·ConvTranspose 가중치에 접음) | 역전파에서 전치 |
| 활성화 | `Relu` · **`Sigmoid`(접선·현 완화, 접점 α)** · **`Tanh`(Affine∘Sigmoid∘Affine 변환 적재)** | `_back_act`가 셋을 한 식으로 처리(ReLU는 특수형, 비트 동일) |
| **ReLU 재작성** | **`LeakyRelu`** = `a·z + (1−a)·ReLU(z)` · **`MaxPool`**(2-D, ceil 0, dilation 1) = running max `max(a, b) = b + ReLU(a − b)` | 전용 완화를 만들지 않는다. 적재 끝의 lowering 계층(`model/lower.py`)이 `Relu`·`Affine`·`Add2`·`Slice`·`Pad` 노드로 펼치고, 완화·α·β·활성 분할은 기존 ReLU 경로를 그대로 쓴다. 순전파(공격)와 recheck는 원 그래프로 한다 |
| 구조 | 잔차 `Add`, `AveragePool`, `GlobalAveragePool`, `Pad`(0), `Flatten`, `Reshape`, `Slice`, `Concat`, `Transpose`, `Gather`(상수), `Shape`, `Cast` | DAG 역전파(합류 노드 계수 합산) |
| 상수 | `Sub`, `Div`, `Add` | 입력 정규화 |
| ONNX | opset 9~13, 배치 축 없는 1-D 입력 | onnxruntime 대조 |
| **forward-only(attack-only 모드)** | `Sign`(STE)·`Softmax`·`Upsample`·**`Pow`**(변수 밑·상수 지수)·**`Resize`**(nearest·정수 배율) — 완화 없음, 공격 → recheck → falsified / unknown(`no_abstraction`)만, **verified 없음** | 지원 밖 연산이 하나라도 섞이면 종전처럼 `error`. `MaxPool`은 재작성 행 |
| **미지원** | `Sin`·`Cos`(ml4acopf — 다음 순서) · `Pow` 완화(x² 볼록 완화는 설계만, 로 미구현)·`Resize` 완화 · SiLU·GELU·`LayerNorm`(Transformer, 후순위) · 양자화. `Mul(var,var)`는 `Mul2`(McCormick, ibp·crown)로 일부 지원 | 2026 벤치마크의 건너뜀 사유(표 1-1) |

재작성 행의 뜻은 이렇다. LeakyRelu와 MaxPool은 조각별 선형이라 ReLU 몇 개와 선형 연산으로 **정확히** 다시 쓸 수 있다(실수 산술에서 같은 함수다). 그래서 새 완화 규칙과 그 건전성 증명을 따로 만들지 않고, 이미 검증된 ReLU 완화에 얹었다. 대가는 ReLU 수다 — collins의 5×5 MaxPool 하나가 ReLU 약 108만 개로 펼쳐진다. float32에서는 두 그래프의 값이 몇 ulp 다를 수 있으므로 반례의 최종 확인은 언제나 원 그래프(onnxruntime)로 한다.

비ReLU 활성화의 원칙은 3.4 끝에 적은 대로다: 조각별 선형 연산은 경우 분할로 정확하게, 매끄러운 비선형은 구간 분할 + 완화로 다루며 완전성은 극한에서만 성립한다. Transformer 계열(QKᵀ 쌍선형 곱, Softmax의 exp·나눗셈, LayerNorm의 입력 의존 분산)은 연산별 메모만 두고 프로토타입 범위 밖이다.

2026-11-18 갱신에서는 연산을 더하거나 바꾸지 않았다. 그 코드로 다시 만든 지원 표 v9도 참가 가능 25/30으로 v8과 같다. 같은 갱신의 새 기능 `--input-axis`는 연산이 아니라 입력 분할 규칙이라 4.5에 적었다.

### 4.8 엔진·장치·옵션의 직교

하한 엔진은 둘이다. 스크래치 엔진(`abstraction="crown"`, 이 저장소)이 **기준·건전 경로**, auto_LiRPA(`abstraction="lirpa"`, 선택 의존, BSD-3, 커밋 고정)가 **오라클·교차 검사**다. 엔진과 장치는 독립이라 `{crown, lirpa} × {cpu, cuda}` 네 조합을 지원하고 기본은 crown + cpu다.

| | `cpu` | `cuda` |
|---|---|---|
| `crown` | **기본**. 모든 건전성 테스트의 기준 | TinyYOLO 조이기 4.3배·조각당 3.0배(Colab T4, F8). CUDA pad 2e-5 적용 |
| `lirpa` | 교차 검사(E-L1: IBP·CROWN α0에서 float32 반올림 수준 일치, soundness 의심 0; 조각당 4~35배 느림) → **오라클 유지, 승격 보류** | 미측정(CNN α 경로 OOM) |

결과 우선 규칙: verified는 어느 엔진이든 건전하면 인정하되 `scope.engine`에 기록, falsified는 엔진과 무관하게 recheck가 결정, 두 엔진의 L이 다르면 **우리가 더 조였다고 주장하는 쪽**부터 의심해 격자·LP 대조로 조사한다. Gurobi와 GPU도 서로 독립인 선택 옵션이며, 작은 예제·기본 정확성은 CPU로 한다. 실행 환경은 Windows 데스크톱(i7-10700, 32 GB, CPU만; Python 3.12·torch 2.14.0+cpu·onnxruntime 1.30.0 고정)이 기준 플랫폼이고, 맥북·클라우드 Linux·Colab은 부분 작업용이다(플랫폼 허용오차 테스트).

### 4.9 포지셔닝 — 도달집합형 옵션

세 갈래 중 본 검증기는 최적화형(여유 함수 최소화)이고 PyRAT 등은 도달집합형(reachability; 조노토프 순전파로 출력 도달 집합을 만들어 위반 영역과의 교차를 검사)이다. 두 방식은 위반 조건이 선형이면 같은 값으로 귀결되지만 산출물(하한 L vs 도달 집합 R·relevance)과 정제 방식(활성 분할 vs 입력 분할)이 다르다. 설계가 α,β-CROWN 쪽으로 기울었다는 지적(2026-09-29) 뒤 두 옵션을 요구사항에 넣었다: **R-19** 도달집합형 `method="reach"`(조노토프 순전파 → R → 행별 최소값, `payload.reachable_set`, 정제는 입력 분할; 참고 nnenum·DeepZ), **R-20** 외부 도구 어댑터(확장 지점; 외부 도구의 결과를 우리 `Result`로 되돌림, `payload.external = True`로 우리 verified와 구분 — "타 도구 일치는 검사이지 증명 아님"). 구현은 순서 9-B로 미뤄 두었다.

---

## 5. 구현

### 5.1 구현 순서와 현재 상태

구현은 "순서(order)" 단위로 나눈다. 순서마다 **완료 기준**이 있고(예: "ACAS 186에서 잘못된 인증 0", "toy 손계산 값 재현"), 성능 변경은 "규칙을 먼저 정하고 결과가 규칙을 만족할 때만 채택"한다. 순서 1~5가 최소 구현(⑤단계), 6 이후가 실용화·성능 개선(⑥단계)이다.

벤치마크별 결과 현황은 [`RESULTS.md`](RESULTS.md)에 있다. 2026-10-12 기준 한 줄: 순서 1~9-C 완료, 9-E-α(중간 구간 α) 완료, 9-D batching 다음, 9-E-F15 미착수.

### 5.2 코드 구성

패키지는 `src/nn_verifier/`다. 모듈은 그림 1의 단계와 1:1에 가깝다. 시그니처·자료구조의 원본은 `code-spec.md`이며 여기서는 지도만 둔다.

| 단계 | 패키지·모듈 | 책임 |
|---|---|---|
| ① | `model/graph.py`, `model/support.py`, `model/errors.py` | ONNX → 내부 DAG(`.gz` 투명 처리), 연산 지원 행렬 검사 — 지원 표(SUPPORTED_OPS·PARTIAL_OPS·FORWARD_ONLY_OPS·LEAF_OPS)는 `abstraction/ops/` 등록에서 생성, 예외 클래스는 `errors.py` |
| ② | `spec/vnnlib.py`, `spec/catalog.py`, `spec/types.py` | VNN-LIB 1.0 파싱 → `Problem`(상자 + `Objective` 목록, max 의미), 명세 카탈로그 |
| ③ | `attack/{base,fgsm,pgd,apgd}.py` | 공격 3종, 공통 투영·예산·기록 |
| ④ | `prepare.py`, `abstraction/{base,ibp,crown,zono,lirpa}.py`, `abstraction/ops/<op>.py`(25개 + `registry`·`catalog`) | 중간 구간 조이기(원뿔·float32·pad), 역전파/순전파 **틀**은 `base.py` 한 곳, **연산별 규칙(ibp·crown·zono·cone·live·엔진·근거 docstring)은 op 파일 하나에 `register_op`로 등록**, auto_LiRPA 오라클 |
| ⑤ | `bab/{domain,search,split,loop}.py`, `leaf/{z3_leaf,milp_leaf}.py` | 조각·큐·분할(활성/입력)·루프(root 순서·후보점·β), 잎 정확 판정 옵션 |
| ⑥⑦ | `result.py`, `certificate.py`, `reuse.py`, `io/vnncomp.py`, `run.py`, `options.py` | recheck, `Result`(status·payload·scope·env), 인증서·재사용 뼈대, `out.txt`·`instances.csv`, CLI(문자열 옵션 → `VerifyOptions`(bound·bab·attack·local_search·budget) → `verify(options=)`) |
| 규약 | `scripts/{install_tool,prepare_instance,run_instance}.sh`, `scripts/presets.json`, `scripts/tools/` | VNN-COMP 스크립트 3개, 벤치마크별 프리셋, 측정·채점 도우미 스크립트 |

코드 규칙: Python 3.11+, 타입 힌트·dataclass, 핵심 계산을 여러 파일에 복사하지 않음, 모듈 머리에 "보장하는 것 / 보장하지 않는 것" 두 줄, 노트북 없음(`colab/` 실행기 예외).

<figure><svg viewBox="0 0 1400 760" role="img" aria-label="nn_verifier 패키지 모듈 구성도 — 입구, 조립자 둘, 단계별 패키지, 테스트">
<defs><marker id="ar8" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="21" fill="#222">
<rect x="60" y="30" width="300" height="70" rx="8" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="210" y="60" text-anchor="middle" font-weight="bold">run.py (CLI)</text>
<text x="210" y="86" text-anchor="middle" font-size="18">옵션 64개 → options.py VerifyOptions → verify(options=)</text>
<rect x="400" y="30" width="340" height="70" rx="8" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="570" y="60" text-anchor="middle" font-weight="bold">scripts/*.sh + presets.json</text>
<text x="570" y="86" text-anchor="middle" font-size="18">VNN-COMP 규약 3개 → run.py 호출</text>
<rect x="780" y="30" width="220" height="70" rx="8" fill="#fff" stroke="#999" stroke-width="2" stroke-dasharray="6 5"/>
<text x="890" y="60" text-anchor="middle" font-weight="bold" fill="#666">server/ (예정)</text>
<text x="890" y="86" text-anchor="middle" font-size="18" fill="#666">순서 11</text>
<rect x="1060" y="30" width="290" height="70" rx="8" fill="#fff" stroke="#999" stroke-width="2" stroke-dasharray="6 5"/>
<text x="1205" y="60" text-anchor="middle" font-weight="bold" fill="#666">tests/ (539 passed, 2026-11-06)</text>
<text x="1205" y="86" text-anchor="middle" font-size="18" fill="#666">격자·LP·엔진 대조 → ④⑤⑥</text>
<line x1="570" y1="100" x2="210" y2="100" stroke="#333" stroke-width="2"/>
<line x1="210" y1="100" x2="210" y2="168" stroke="#333" stroke-width="2" marker-end="url(#ar8)"/>
<rect x="60" y="170" width="420" height="90" rx="10" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2.5"/>
<text x="270" y="203" text-anchor="middle" font-weight="bold">prepare.py — 준비 조립자</text>
<text x="270" y="232" text-anchor="middle" font-size="18">지원 검사 · 정식화 · 중간 구간 조이기(원뿔·float32·pad)</text>
<rect x="540" y="170" width="460" height="90" rx="10" fill="#fff8e6" stroke="#b7791f" stroke-width="2.5"/>
<text x="770" y="203" text-anchor="middle" font-weight="bold">bab/loop.py — 실행 조립자</text>
<text x="770" y="232" text-anchor="middle" font-size="18">root 공격 → 국소 탐색 → 하한 → BaB 루프 · 판정 조립</text>
<line x1="480" y1="215" x2="538" y2="215" stroke="#333" stroke-width="2" marker-end="url(#ar8)"/>
<g font-size="20">
<rect x="40" y="340" width="200" height="110" rx="8" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="140" y="368" text-anchor="middle" font-weight="bold">① model/</text>
<text x="140" y="396" text-anchor="middle" font-size="17">graph.py (DAG·.gz)</text>
<text x="140" y="420" text-anchor="middle" font-size="17">support.py (표 ← ops 등록)</text>
<rect x="260" y="340" width="200" height="110" rx="8" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="360" y="368" text-anchor="middle" font-weight="bold">② spec/</text>
<text x="360" y="396" text-anchor="middle" font-size="17">vnnlib.py · catalog.py</text>
<text x="360" y="420" text-anchor="middle" font-size="17">types.py (Objective max)</text>
<rect x="480" y="340" width="200" height="110" rx="8" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="580" y="368" text-anchor="middle" font-weight="bold">③ attack/</text>
<text x="580" y="396" text-anchor="middle" font-size="17">base · fgsm · pgd · apgd</text>
<text x="580" y="420" text-anchor="middle" font-size="17">투영·예산·기록 공통</text>
<rect x="700" y="340" width="220" height="110" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="810" y="368" text-anchor="middle" font-weight="bold">④ abstraction/</text>
<text x="810" y="396" text-anchor="middle" font-size="17">base(틀) · ibp · crown · zono · lirpa</text>
<text x="810" y="420" text-anchor="middle" font-size="17">ops/&lt;op&gt;.py × 25 (register_op)</text>
<rect x="940" y="340" width="200" height="110" rx="8" fill="#fff8e6" stroke="#b7791f" stroke-width="2"/>
<text x="1040" y="368" text-anchor="middle" font-weight="bold">⑤ bab/ · leaf/</text>
<text x="1040" y="396" text-anchor="middle" font-size="17">domain · search · split</text>
<text x="1040" y="420" text-anchor="middle" font-size="17">z3_leaf · milp_leaf(옵션)</text>
<rect x="1160" y="340" width="200" height="110" rx="8" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="1260" y="368" text-anchor="middle" font-weight="bold">⑥⑦ result/io</text>
<text x="1260" y="396" text-anchor="middle" font-size="17">result.py(recheck·Result)</text>
<text x="1260" y="420" text-anchor="middle" font-size="17">io/vnncomp.py · certificate</text>
</g>
<line x1="150" y1="260" x2="140" y2="338" stroke="#2f7d4f" stroke-width="2" marker-end="url(#ar8)"/>
<line x1="270" y1="260" x2="340" y2="338" stroke="#2f7d4f" stroke-width="2" marker-end="url(#ar8)"/>
<path d="M400,260 L400,300 L790,300 L790,338" fill="none" stroke="#2f7d4f" stroke-width="2" marker-end="url(#ar8)"/>
<line x1="640" y1="260" x2="590" y2="338" stroke="#b7791f" stroke-width="2" marker-end="url(#ar8)"/>
<line x1="780" y1="260" x2="830" y2="338" stroke="#b7791f" stroke-width="2" marker-end="url(#ar8)"/>
<line x1="900" y1="260" x2="1020" y2="338" stroke="#b7791f" stroke-width="2" marker-end="url(#ar8)"/>
<path d="M980,260 L980,290 L1240,290 L1240,338" fill="none" stroke="#b7791f" stroke-width="2" marker-end="url(#ar8)"/>
<line x1="1205" y1="100" x2="1205" y2="200" stroke="#999" stroke-width="1.5" stroke-dasharray="6 5"/>
<path d="M1205,200 L1120,200 L1120,338" fill="none" stroke="#999" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar8)"/>
<rect x="40" y="520" width="1320" height="200" rx="10" fill="#fff" stroke="#999" stroke-width="1.5" stroke-dasharray="6 5"/>
<text x="700" y="552" text-anchor="middle" font-weight="bold">코드 규칙</text>
<text x="700" y="586" text-anchor="middle" font-size="19">역전파·순전파 틀은 abstraction/base.py 한 곳, 연산 규칙은 ops/&lt;op&gt;.py 하나에 등록 — 핵심 계산을 복사하지 않음</text>
<text x="700" y="616" text-anchor="middle" font-size="19">모듈 머리에 "보장하는 것 / 보장하지 않는 것" 두 줄 · 시그니처는 사양(code-spec.md) 그대로</text>
<text x="700" y="646" text-anchor="middle" font-size="19">건전성이 걸린 상자: ④ abstraction, ⑤ bab 불변조건, ⑥ result.recheck (그림 6의 신뢰 기반)</text>
<text x="700" y="676" text-anchor="middle" font-size="19">초록 화살 = prepare가 부름, 노란 화살 = loop가 부름, 점선 = 테스트가 겨누는 곳</text>
<text x="700" y="704" text-anchor="middle" font-size="18" fill="#555">reuse.py(재사용 훅)·certificate.py(인증서 JSON)는 뼈대만 — 6단계</text>
</g></svg>
<figcaption>그림 8. 모듈 구성도(정적, 2026-11-09 리팩터링 뒤). 조립자 둘(prepare·loop)이 단계별 패키지를 부르고, 입구 셋은 모두 run.py로 모여 `VerifyOptions` 하나로 verify에 들어간다. ④의 연산별 규칙은 `abstraction/ops/` 파일 하나씩(25개)이며 ①의 지원 표는 그 등록에서 생성된다. 모듈은 그림 1의 ①~⑦과 거의 1:1이다.</figcaption></figure>

<figure><svg viewBox="0 0 1400 1000" role="img" aria-label="실행 흐름 스윔레인 — root 단계 다섯 개와 BaB 루프, 모듈별 레인과 비용">
<defs><marker id="ar9" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="20" fill="#222">
<g font-weight="bold" font-size="21">
<text x="190" y="40" text-anchor="middle">run.py · loop</text>
<text x="430" y="40" text-anchor="middle">③ attack / 후보점</text>
<text x="670" y="40" text-anchor="middle">④ prepare · abstraction</text>
<text x="910" y="40" text-anchor="middle">⑤ bab (search·split)</text>
<text x="1110" y="40" text-anchor="middle">⑤ leaf</text>
<text x="1300" y="40" text-anchor="middle">⑥⑦ result</text>
</g>
<g stroke="#ddd" stroke-width="1.5"><line x1="310" y1="55" x2="310" y2="960"/><line x1="550" y1="55" x2="550" y2="960"/><line x1="790" y1="55" x2="790" y2="960"/><line x1="1030" y1="55" x2="1030" y2="960"/><line x1="1190" y1="55" x2="1190" y2="960"/></g>
<rect x="80" y="70" width="220" height="50" rx="8" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="190" y="102" text-anchor="middle">verify(problem, …)</text>
<rect x="560" y="140" width="220" height="50" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="670" y="172" text-anchor="middle">0 지원 검사</text>
<text x="1300" y="172" text-anchor="middle" font-size="18" fill="#7a3a1d">미지원 → error</text>
<line x1="780" y1="165" x2="1218" y2="165" stroke="#b5542b" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<rect x="320" y="210" width="220" height="50" rx="8" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="430" y="242" text-anchor="middle">1 root 공격(APGD)</text>
<text x="60" y="242" font-size="17" fill="#555">예산 10 %, 표본 2만</text>
<rect x="320" y="280" width="220" height="50" rx="8" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="430" y="312" text-anchor="middle">2 국소 탐색</text>
<text x="60" y="312" font-size="17" fill="#555">공격 예산의 5 %</text>
<rect x="1210" y="210" width="180" height="120" rx="8" fill="#f3f6fa" stroke="#2a5d8f" stroke-width="2"/>
<text x="1300" y="245" text-anchor="middle">recheck</text>
<text x="1300" y="272" text-anchor="middle" font-size="17">(onnxruntime, 오차 0)</text>
<text x="1300" y="305" text-anchor="middle" font-weight="bold" fill="#7a3a1d">→ falsified</text>
<line x1="540" y1="235" x2="1208" y2="235" stroke="#b5542b" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<text x="880" y="228" text-anchor="middle" font-size="16" fill="#7a3a1d">U ≤ 0인 점이 있으면(조이기 생략)</text>
<rect x="560" y="360" width="220" height="50" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="670" y="392" text-anchor="middle">3 조이기(prepare)</text>
<text x="60" y="392" font-size="17" fill="#555">TinyYOLO ≈ 96 s(GPU+중간 α 66 s)</text>
<rect x="560" y="430" width="220" height="50" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="670" y="462" text-anchor="middle">4 root 하한(α-CROWN)</text>
<text x="60" y="462" font-size="17" fill="#555">TinyYOLO 2.4 s · ACAS ≈ 2 ms</text>
<rect x="1210" y="430" width="180" height="50" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="1300" y="462" text-anchor="middle" font-weight="bold" fill="#1f5c38">L &gt; 0 → verified</text>
<line x1="780" y1="455" x2="1208" y2="455" stroke="#2f7d4f" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<line x1="430" y1="330" x2="430" y2="345" stroke="#333" stroke-width="2"/>
<line x1="430" y1="345" x2="670" y2="345" stroke="#333" stroke-width="2"/>
<line x1="670" y1="345" x2="670" y2="358" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<line x1="190" y1="120" x2="190" y2="165" stroke="#333" stroke-width="2"/>
<line x1="190" y1="165" x2="558" y2="165" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<line x1="670" y1="190" x2="670" y2="200" stroke="#333" stroke-width="2"/>
<line x1="670" y1="200" x2="430" y2="200" stroke="#333" stroke-width="2"/>
<line x1="430" y1="200" x2="430" y2="208" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<line x1="430" y1="260" x2="430" y2="278" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<line x1="670" y1="410" x2="670" y2="428" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<rect x="60" y="520" width="1330" height="420" rx="12" fill="#fffbf0" stroke="#b7791f" stroke-width="2" stroke-dasharray="8 6"/>
<text x="130" y="552" font-weight="bold">5 BaB 루프 — 큐가 빌 때까지, 또는 예산이 끝날 때까지</text>
<line x1="670" y1="480" x2="670" y2="500" stroke="#333" stroke-width="2"/>
<line x1="670" y1="500" x2="910" y2="500" stroke="#333" stroke-width="2"/>
<line x1="910" y1="500" x2="910" y2="578" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<text x="790" y="493" text-anchor="middle" font-size="16" fill="#555">L ≤ 0 &lt; U</text>
<rect x="800" y="580" width="220" height="50" rx="8" fill="#fff8e6" stroke="#b7791f" stroke-width="2"/>
<text x="910" y="612" text-anchor="middle">a pop: L 최소 조각</text>
<rect x="800" y="650" width="220" height="50" rx="8" fill="#fff8e6" stroke="#b7791f" stroke-width="2"/>
<text x="910" y="682" text-anchor="middle">b split: 활성/입력</text>
<line x1="910" y1="630" x2="910" y2="648" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<rect x="560" y="720" width="220" height="50" rx="8" fill="#eaf4ee" stroke="#2f7d4f" stroke-width="2"/>
<text x="670" y="752" text-anchor="middle">c 자식 하한(β-CROWN)</text>
<text x="60" y="752" font-size="17" fill="#555">조각당 ≈ 1.2 s(TinyYOLO) · 13~19 ms(ACAS)</text>
<line x1="910" y1="700" x2="910" y2="745" stroke="#333" stroke-width="2"/>
<line x1="910" y1="745" x2="782" y2="745" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<text x="1300" y="752" text-anchor="middle" font-size="17" fill="#1f5c38">L &gt; 0 → 증명, 큐에서 제외</text>
<line x1="780" y1="735" x2="1208" y2="735" stroke="#2f7d4f" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<rect x="320" y="790" width="220" height="50" rx="8" fill="#fdf1ec" stroke="#b5542b" stroke-width="2"/>
<text x="430" y="822" text-anchor="middle">d 후보점 검사</text>
<text x="60" y="822" font-size="17" fill="#555">꼭짓점·중심·부모 최선점, 순전파 2~3회</text>
<line x1="670" y1="770" x2="670" y2="815" stroke="#333" stroke-width="2"/>
<line x1="670" y1="815" x2="542" y2="815" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<text x="610" y="808" text-anchor="middle" font-size="16" fill="#555">L ≤ 0</text>
<line x1="540" y1="805" x2="1208" y2="805" stroke="#b5542b" stroke-width="1.5" stroke-dasharray="6 5"/>
<line x1="1208" y1="805" x2="1300" y2="805" stroke="#b5542b" stroke-width="1.5" stroke-dasharray="6 5"/>
<line x1="1300" y1="805" x2="1300" y2="332" stroke="#b5542b" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<text x="880" y="798" text-anchor="middle" font-size="16" fill="#7a3a1d">m ≤ 0 → recheck</text>
<rect x="1040" y="790" width="140" height="50" rx="8" fill="#fff" stroke="#999" stroke-width="2" stroke-dasharray="6 5"/>
<text x="1110" y="822" text-anchor="middle" fill="#666">e 잎 판정(옵션)</text>
<line x1="540" y1="830" x2="1038" y2="830" stroke="#999" stroke-width="1.5" stroke-dasharray="6 5" marker-end="url(#ar9)"/>
<rect x="800" y="870" width="220" height="50" rx="8" fill="#fff8e6" stroke="#b7791f" stroke-width="2"/>
<text x="910" y="902" text-anchor="middle">f push: 큐에 되넣기</text>
<line x1="1110" y1="840" x2="1110" y2="895" stroke="#333" stroke-width="2"/>
<line x1="1110" y1="895" x2="1022" y2="895" stroke="#333" stroke-width="2" marker-end="url(#ar9)"/>
<path d="M800,895 L240,895 L240,605 L798,605" fill="none" stroke="#b7791f" stroke-width="2" marker-end="url(#ar9)"/>
<text x="240" y="760" text-anchor="middle" font-size="17" fill="#7a5214">다음 조각으로</text>
<text x="1300" y="880" text-anchor="middle" font-size="17" fill="#1f5c38">큐가 빔 → verified(bab_exhausted)</text>
<text x="1300" y="908" text-anchor="middle" font-size="17" fill="#555">예산 끝 → timeout · 할 일 없음 → unknown</text>
<text x="700" y="975" text-anchor="middle" font-size="18" fill="#555">실선 = 정상 경로, 점선 = 조기 종료·옵션. 비용은 Windows CPU 1×8 기준 실측(GPU 수치는 Colab T4).</text>
</g></svg>
<figcaption>그림 9. 실행 흐름(동적). root 단계 0~5가 레인(모듈)을 오가며 진행되고, 5의 BaB 루프는 a~f를 조각마다 반복한다. 공격이 성공하면 조이기(가장 큰 고정비)를 건너뛴다(F4).</figcaption></figure>

### 5.3 테스트 원칙

테스트는 성질의 통계적 검증이 아니라 **코드의 버그를 찾는 독립 검사**다(4.1 원칙 2). 다섯 묶음, 2026-10-06 기준 312 passed · 4 skipped(lirpa 미설치 시 skip).

| 묶음 | 대표 테스트 | 무엇을 대조하나 |
|---|---|---|
| 손계산 재현 | `test_toy_numbers` | IBP −0.40, CROWN −0.05, 조노토프 −0.05, β = 0.7에서 0.44, verified, 조각 5 — 상수로 |
| 추상화 건전성 | `test_sound_grid`, `test_lp_dominates_crown` | 무작위 소형 망 100개 × 여러 ε에서 격자 최소 ≥ L; LP ≥ CROWN(α0). **통과하지 않으면 추상화는 미완성** |
| 구조·의미 | `test_dag_backward`, `test_objective_max`, `test_inter_cone`, `test_inter_f32_pad` | DAG 합류 계수 합산 = 손으로 펼친 등가 망; max 의미(행 2개 예); 원뿔 제한 = 전체 계산; float32+pad ⊇ float64 |
| 분기·잎 불변조건 | `test_split_union`, `test_beta_nonneg`, `test_leaf_agree`, `test_input_bisect_sound`, `test_bab_sound` | 조각 합집합 = 원 조각; β ≥ 0이고 β 증가에 L 비감소; Z3·MILP·BaB 판정 일치; 혼합 트리(잎 240) 건전 |
| 반례·입출력·지원·재사용·엔진 | `test_recheck`, `test_attack_box`, `test_attack_cex`, `test_vnnlib_roundtrip`, `test_vnncomp_io`, `test_support_matrix`, `test_spec_tree_cover`, `test_refines`, `test_engines`, `test_attack_first_skips_prepare` | 상자 밖·미위반 반례 거부; 공격 결과 상자 안; 파싱 왕복; `out.txt` 형식과 Y = onnxruntime; 미지원 연산 error; 두 엔진 일치; F4 비트 동일 |

플랫폼 규칙: 기준 플랫폼(Windows)에서는 비트 동일·고정 버전을 그대로 단언하고, 다른 플랫폼에서는 허용오차를 둔다(`tests/conftest.py`의 `REFERENCE_PLATFORM`). 전체 테스트는 병합 지점에서만 돌린다(비용).

### 5.4 평가 지표

| 열 | 뜻 | 측정 |
|---|---|---|
| **잘못된 인증** | verified인데 반례 존재 | 격자 최소·Z3 오라클(소형), VNN-COMP 정답표 대조. 절대 조건 0건 |
| 반례 재현 | falsified의 x*가 onnxruntime에서 실제 위반 | recheck 통과율(허용오차 0) |
| 판정 수 · timeout/unknown 수 | 예산 안 판정 | 원인 코드별 집계; 대회 도구와 비교(하드웨어 차이 병기, R-09) |
| 공격 효율 | 첫 반례까지 스텝·재시작·시간 | 공격별 비교표(E2) |
| 시간 · 메모리 | 같은 하드웨어·설정·부하 | wall time, peak RSS; 기준선 비교는 Windows 단독 1×8만 |
| VNN-COMP 점수(참고) | 10/10/−150/0 합산, 벤치마크별 정규화 | 주최 측 `process_results.py` 경로 재현(ACAS 1,280점 확인) |
| 증분 비용 · 불필요 재검증 | 재사용 있음/없음 | 6단계 |

### 5.5 환경·패키지·측정 규칙

**기준 플랫폼**: Windows 11 데스크톱(i7-10700 8코어, 32 GB, GPU 없음), Python 3.12.10, `envs/requirements.txt` 고정 — torch 2.14.0+cpu · numpy 2.5.3 · scipy 1.18.1 · onnx 1.23.0 · onnxruntime 1.30.0(recheck 기준이라 고정하고 `Result.env`에 기록) · z3-solver 5.1 · ortools 9.15 · pytest 9.1. 맥북(macOS 13: torch 2.11.0·onnxruntime 1.23.2로 대체)·클라우드 Linux·Colab(T4)은 부분 작업·GPU 측정용이며, 시간 수치는 환경·부하·브랜치를 함께 적는다. 비용 원칙: 유료 API·GPU·크레딧은 사전 설명·명시적 선택 전에는 쓰지 않음(Colab 무료 GPU만).

**측정 체인 규칙**: 1시간을 넘는 측정은 분리 프로세스로 띄우고 로그는 덧붙이기(`>>`)만, 대기 체인은 먼저 끊고, 벤치마크별 시간 상한과 resume을 두며, 기동을 `pgrep`로 확인하고 첫 줄에 커밋·부하를 적는다. 대기 체인이 로그를 덮어쓴 일이 계기였다.

---

## 6. 실험 결과

이 절은 작업 순서가 아니라 **무엇을 배웠는가**로 결과를 묶는다. 수치는 모두 자체 실측이고, 기대·추정은 그렇게 표시한다. 시간은 장치에 따라 다르므로 장치를 함께 적는다 — 기준선 장치는 Windows 데스크톱(i7-10700 8코어, 32 GB, GPU 없음, Python 3.12.10, torch 2.14.0+cpu, onnxruntime 1.30.0)이고, GPU는 Colab T4(torch 2.11.0+cu128/cu130)다.

### 6.1 정확성 게이트 — 잘못된 인증 0의 근거

판정 수보다 앞서는 목표는 **잘못된 인증(false certification) 0**이다(1.3절). 이 주장은 한 번의 시험이 아니라 서로 다른 방향의 검사 여러 개가 겹친 결과다. 지금까지 모든 실행에서 0건을 유지했다.

**정답의 출처(truth source).** 대회 정답은 VNN-COMP 결과 저장소의 도구별 판정에서 합성한다. 규칙은 "어느 도구든 유효한 반례로 sat이면 sat, sat 없이 unsat이 하나라도 있으면 unsat, 도구 간 충돌은 따로 표시, 모두 미판정이면 정답 없음"이다. 기준 연도는 순서 8a부터 **2026**(`vnncomp2026_results`, 도구 13개, 커밋 eea564f5)이고 2024를 병기한다. ACAS Xu 정답은 2024와 2026이 같다(unsat 139 · sat 47; 2024 집합의 반례 343개는 전부 onnxruntime 재검증 통과). TinyYOLO(yolo_2023)는 연도마다 인스턴스를 다시 뽑아 2024와 겹치는 것이 13/72뿐이며, 2026 정답은 unsat 66 · 정답 없음 6 · sat 0이다. 정답 대조에서 우리 unsat·정답 sat이 나오면 정답 쪽 반례를 onnxruntime으로 다시 돌려 m ≤ 0이면 잘못된 인증으로 보고 즉시 멈추게 해 두었다.

**표 6-1. 정확성 게이트 — 검사와 결과(실측).**

| 검사 | 범위 | 결과 |
|---|---|---|
| 정답 대조 — ACAS Xu | 186개 × 설정마다 재실행(6c·6d·7a·8b·8b′·8h·9d·9e·ia5·ia20·F11 2설정) | 잘못된 인증 0, 우리 sat·정답 unsat 0 |
| 정답 대조 — TinyYOLO | 2024 72개(CPU, 7c) · 2026 72개(CPU 9a, GPU, GPU + 중간 α) | 4회 모두 잘못된 인증 0, sat 0(정답 sat 0과 일치) |
| 무작위 망 BaB | 60문제 | verified 21 · falsified 29 · unknown 5 · timeout 5, 잘못된 인증 0 |
| 격자 대조 `test_sound_grid` | IBP 900회 + 층별 CROWN(float32 + pad) 900회(6a) · CUDA 3,600회(F8) · 새 연산 8종 4,320회(F1) | 하한이 격자 최소를 넘은 경우 0 |
| recheck 경로 | 정답 unsat 200건 × 공격 3종 = 600회 | recheck 통과 후보 0(badpass 0) |
| 정답 대조 — cifar100·metaroom | cifar100_2024 200개 · metaroom_2023 100개(Colab T4, 중간 α + K 32) | cifar100 unsat 39 · sat 33(정답 sat 33/33) · metaroom 정답 있는 99/99 일치, 잘못된 인증 0 |
| 정답 대조 — tinyimagenet | tinyimagenet_2024 200개(Colab T4, 중간 α + K 32) | unsat 20 · sat 36 · timeout 144, 잘못된 인증 0 |
| 정답 대조 — 12-1 체인 4개 | cersyve 12 · sat_relu 100 · malbeware 150 · soundnessbench_2026 60(Windows CPU) | 일치 7 · 51 · 145 · 14, 4개 모두 잘못된 인증 0, 우리 sat·정답 unsat 0 |
| 주최 측 채점 경로 | 벤치마크 11개(ACAS·cora·relusplitter + 확장·대표 8개)를 `process_results.py`로 채점 | 11개 모두 nn_verifier 오답 0; 반례 159개(1차 39 · 2차 85 · 3차 35) 전부 correct; ACAS는 반례 44개 전부 CORRECT, sat ↔ unsat을 뒤집은 복사본은 두 방향 모두 −150으로 검출 |
| 주최 측 채점 경로(2026-10-23·10-28 추가) | 15개 → 18개(dist_shift·cgan·traffic_signs 추가) | 18개 모두 nn_verifier 오답 0; 신규 3개 반례 38/38(8 + 11 + 19) 주최 측 `correct`; traffic_signs는 attack-only라 unsat 0(G3 45/45 — verified를 내지 않는 모드의 전수 확인) |
| 건전성 함정 soundnessbench_2026 | 정답 sat 38건(반례를 숨긴 인스턴스) | 공격 3종 모두 **0/38**(최선 U 최소 1.3×10⁻⁴), 정답 unsat 14 표본 badpass 0 |
| 두 엔진 대조(E-L1) | ACAS 8 root · TinyYOLO 000221 root · prop_1 열린 domain 230개 | 같은 완화·같은 중간 구간에서 soundness 의심(우리 L > 그들 L, 10⁻⁴ 초과) 0건 |
| CPU vs CUDA 중간 구간(F8) | TinyYOLO 000221 층별 167,648원소 | 부족분/pad 최대 0.198(층 2), 안정/불안정 분류 바뀜 0 → CUDA pad 2×10⁻⁵ 채택 |

- 정답 대조 행의 "일치"는 우리 판정이 2026 정답과 같은 수다. timeout은 일치에 들지 않는다.
- soundnessbench_2026의 BaB 포함 전체 실행에서 정답 sat 38건 중 우리 unsat은 0이다. 같은 벤치마크에서 NeuralSAT은 unsat 8건을 내어 오답 −930점을 받았다.
- relusplitter_2026의 첫 채점에서 받은 −150점들은 오답이 아니다. 결과 파일 이름이 잘려 반례 파일이 전달되지 않은 결함이었고, 이름을 고쳐 다시 채점하니 반례 24/24가 correct였다.
- 위 반례 159개는 채점 스크립트가 검사한 nn_verifier 반례 전부다. 강제 timeout된 sat 1건(tinyimagenet)은 검사 대상에서 빠진다.

세 가지를 덧붙인다. (1) soundnessbench_2026은 반례가 좁은 영역에 숨겨져 공격 기반 반증이 무력하므로, 이 벤치마크의 점수는 "unsat이라고 잘못 말하지 않기"에서만 나온다(추정). 2026 결과에서 NeuralSAT이 이 벤치마크 8건을 unsat으로 답해 다른 도구의 유효 반례와 충돌한 것이 정답 대조의 `--conflict-as-sat` 옵션의 근거다. BaB를 포함한 우리 전체 실행은 에서 했고, 함정을 통과했다(위 주석). (2) 두 엔진의 일치(IBP 상대오차 ≤ 6×10⁻⁷, CROWN α0 |ΔL| ≤ 1.6×10⁻⁴ — 상대 ≤ 3×10⁻⁸, TinyYOLO 역전파 4×10⁻⁷)는 상시 테스트 `test_engine_oracle_agreement`가 되었지만, **일치는 증거이지 증명이 아니다**. (3) 남은 신뢰 가정은 산술이다. 조이기는 float32 + 경험적 pad 10⁻⁵·(1+|b|)(CUDA 2×10⁻⁵)이고 방향성 반올림(directed rounding)이 없으며, 이 사실은 `Result.scope.arithmetic`에 그대로 적힌다. 경험적 pad가 장치·구현에 의존한다는 실측(auto_LiRPA float32 경로 마지막 층에서 1.09~1.59배 부족)이 해석적 상계 F15([Higham 2002, §3.1](https://doi.org/10.1137/1.9780898718027))의 근거이며, F15는 아직 착수하지 않았다. 부동소수점이 검증기를 unsound하게 만드는 실제 사례는 [Jia·Rinard(2021)](https://arxiv.org/abs/2003.03021)가 보였다.

### 6.2 대표 벤치마크별 결과

#### 6.2.1 acasxu_2023 — 입력 분할로 49 → 128, 그 뒤는 정체

ACAS Xu는 186개(45망 × 성질 10종), 제한 시간 116 s다. 186개 전체는 병렬 4 프로세스 × 2 스레드로 돈다.

**표 6-2. ACAS Xu 186 판정 추이(실측, 정답 unsat 139 · sat 47).**

| 단계 | 바꾼 것 | unsat / sat | 판정(일치) | 결과 |
|---|---|---|---|---|
| 6c | 기준(활성 분할, inter=crown) | 5 / 37 | 42 | — |
| 6d | 표본 2만 점 시작점 + 하위 조각 공격 축소 | 6 / 43 | 49 | 채택 |
| 7a | 하위 조각 공격 0.05 s · patience 1 | 6 / 43 | 49(바뀜 0) | 채택 |
| 8b | 입력 분할 `InputBisect`(`split=auto`) | 76 / 43 | **119** | 채택 |
| 8b′ | 후보점 검사(조각 공격 대신 하한 꼭짓점) | 84 / 44 | **128** | 채택 |
| 8h | 뿌리 α 20 | 84 / 44 | 128(잃 1 · 얻 1) | 미채택 |
| 9d | 잎 정확 판정(MILP, leaf-max 150 · 2 s) | 60 / 44 | 104 | 미채택 |
| 9e | 후보 확장 / **국소 탐색(local search)** | — / 83·45 | 127 / **128** | 확장 미채택 · 국소 탐색 채택 |
| 9-α | root 중간 α iters 5 · 20 | 83 / 45 | 128(잃 0 · 얻 0) | 옵션 |
| 9-α | + 자식 α(F11) 항상 켬 | 81 / 45 | 126(잃 3 · 얻 1) | 옵션 |

**도움이 된 것.** 판정을 늘린 것은 둘뿐이다. (1) **입력 분할**: 5차원 입력 상자를 반으로 자르면 모든 층의 구간이 동시에 좁아진다. 이득은 상자가 작은 prop_3(4 → 34)·prop_4(2 → 41)에서 났다. (2) **후보점 검사**: 하위 조각마다 하한식이 지목한 꼭짓점을 순전파로 재 보는 것으로 조각 처리량이 4배(timeout 조각 수 중앙 1,704 → 7,013)가 되고 판정 +9, 총 시간 −12 %였다. 경사 공격이 못 찾던 반례(1_9 prop_7, m = −9.33×10⁻⁵)도 꼭짓점이 찾았다. 국소 탐색(좌표 하강)은 판정 수는 같지만 1_3 prop_2의 얕은 반례(m = −7.4×10⁻⁶)를 찾았고, 잃은 1건(2_1 prop_3)은 기준 설정의 순차 재실행에서도 verified 115.7 s / timeout 116.0 s로 갈리는 경계 사례라 코드 효과가 아니다.

**도움이 안 된 것.** 뿌리 α(8h)는 prop_1 timeout 43건의 L_root를 전부 개선했지만(중앙 −1,110 → −1,080) 열린 최소 L에는 +2 %만 반영됐다 — 판정은 깊이 15~20의 입력 분할 잎에서 결정되기 때문이다. 잎 정확 판정(9d)은 2 s 잎 호출 하나가 domain ≈ 110개의 처리량과 맞바뀌어 24건을 잃었다. 중간 구간 α(F10-α)는 1_1 prop_3의 L_root를 −1.30 → −0.32까지 올렸지만 판정을 한 건도 바꾸지 못했다 — 입력 분할 자식은 α 0으로 `prepare`를 다시 하므로 root의 좋은 중간 구간이 트리에 들어가지 않는다. 자식에 α를 넣는 F11은 처음 문턱(부모 L > −1)에서 한 번도 발동하지 않았고(min-L-first 큐에서 꺼내지는 조각은 정의상 L이 가장 낮다), 항상 켜면 자식당 비용이 ≈ 65 ms(종전 9 ms의 ≈ 7배)라 거의 닫히던 prop_3을 잃었다.

**남은 격차.** 현재 기준(8b′ + 국소 탐색, 프리셋 `acasxu_2023`)의 128에 대해 대회 도구는 α,β-CROWN 186 · nnenum 185 · NeuralSAT 184 · PyRAT 184 · Marabou 180 · CORA 178 · NeVer2 161 · NNV 97이다(2024 결과 집계, 2026에서도 상위 도구는 186/186). 상위 7개(178~186)와의 격차 대부분은 **prop_1 43건**이다. 9b에서 이 43건의 열린 domain 42,208개를 기록하자 불안정 뉴런 수가 96~237로, 입력 분할 깊이와의 상관이 0.037이었다 — 상자를 더 쪼개도 불안정 수가 줄지 않는다. 나머지는 prop_2 정답 sat 중 얕은 반례 3건(m ≈ −5×10⁻⁵ ~ −4×10⁻⁴; 상자 전체 균등 1만 점에서 위반 0)과 단일 성질 몇 건이다. prop_1에는 자식 `prepare` 정책(문턱 재정의, (ee))이 먼저라는 것이 지금의 판단이다.

#### 6.2.2 yolo_2023(TinyYOLO) — CPU 36, GPU 37, GPU + 중간 α 53, batching 55, F9b 56

TinyYOLO는 입력 8,112차원(52×52, L∞ 1/255), ReLU ≈ 16.8만, 제한 시간 300 s다. 순차 1 프로세스 × 8 스레드(조이기 시간이 스레드 수에 좌우되므로).

**표 6-3. TinyYOLO 판정(실측).** 정답: 2024 집합 unsat 60 · 없음 12, 2026 집합 unsat 66 · 없음 6.

| 집합 · 장치 · 설정 | verified | 조이기 중앙 | domain당 | 비고 |
|---|---|---|---|---|
| 2024 · CPU · 7c | **33/72**(root 27 + BaB 6) | ≈ 96 s | ≈ 1.0 s | 같은 집합 대회 도구(GPU): α,β-CROWN 60 · PyRAT 43 · NeuralSAT 0 |
| 2026 · CPU · 9a | **36/66**(root 32 + BaB 4) | 111.2 s | 1.22 s | 부하 하 측정(단독 대비 1.09~1.35배) |
| 2026 · GPU T4 · | **37/66** | 25.5 s | 0.41 s | CPU 대비 +1, 잃은 0; BaB 증명 4건은 분할 순서까지 동일 |
| 2026 · GPU T4 · 중간 α | **53/66**(root 46 + BaB 7) | 65.5 s | ≈ 0.5 s | `--inter-alpha-iters 5 --inter-alpha-layers 3,4,5,6`; 잃은 0 |

**비용 구조(7c, CPU).** 300 s는 "적재 0.7 s → 조이기 ≈ 96 s(고정비) → 표본·뿌리 공격 ≈ 20 s → α 2.4 s → BaB ≈ 178 s"로 쓰였고, domain당 ≈ 1.0 s라 BaB가 볼 수 있는 domain은 ≈ 175개다. 그런데 175개를 쪼개도 열린 최소 L은 L_root에서 |L_root|의 25 %(중앙)만 올랐다. BaB로 증명된 6건은 모두 L_root ≥ −0.45 · domain ≤ 87이어서 "0에 가까우면 100~200 domain 안에 닿는다"는 경계가 실측되었다. 아무 도구도 못 푼 12건은 우리에게도 전부 timeout이고 L_root가 가장 낮은 쪽(−1.1 ~ −33)이었다 — 우리 하한이 난이도를 다른 도구와 같은 순서로 잰다는 검사다(증명 아님).

**기각된 세 시도.** 조이기 고정비와 조각당 이득을 노린 시도는 모두 사전 규칙에서 탈락했다. 조노토프 중간 구간(8c)은 시간이 1/6(15~17 s)이지만 L_root가 −1.12 → −8,027로 무너지고 피크 6.5 GB였다. 조각별 부분 재조이기(8d)는 분할 983건 중 981건(99.8 %)이 마지막 ReLU 층이라 재조일 "다음 층"이 없었다. 층 3·4 강제 분할(9c)은 판정 0/6(기준 1/6), ΔL이 층 6 분할의 ≈ 1/40이라 분할 점수 규칙을 그대로 두었다. 조이기에서 앞 층을 IBP로 두는 절약(7b)도 L_root가 −658 ~ −2,071로 무너져 기각되었다.

**GPU와 중간 α.** GPU는 같은 알고리즘을 더 멀리 돌렸을 뿐이다(조이기 4.3배, domain 3.0배 빠름 → 판정 +1). 남은 timeout 35건의 열린 최소 L 중앙이 −0.825라 처리량만으로는 닫히지 않았고, 이것이 "bound 세기를 먼저"라는 방향 전환의 근거였다. 중간 구간 α(F10-α, [Xu 외 2021](https://arxiv.org/abs/2011.13824)의 중간 층 α 공동 최적화)는 CPU 캘리브레이션에서 iters 5가 6건 중 3건을 root만으로 증명해 게이트를 넘었지만 조이기에 712 s 이상이 들어 CPU 300 s 예산 밖이었다. Colab T4에서는 뒤 층(3~6)만 iters 5로 돌린 설정이 조이기를 25.5 → 65.5 s로 늘리는 대신 72개 중 16건을 새로 증명해 **53/66(정답 unsat의 80 %)**이 되었다. 이득의 거의 전부(46/53)가 root 하한에서 나왔다 — 활성 분할에서는 root 중간 구간을 모든 domain이 상속하므로 중간 α 한 번이 BaB 전체의 하한을 올린다. 남은 timeout 19건은 정답 unsat 13(열린 최소 L 전부 ≥ −0.69) + 정답 없음 6이고, 열린 최소 L ≥ −0.3이 9건이다(batching의 1차 표적). 이 설정은 GPU 전용이라 프리셋은 그대로 두고 실행 인자로만 켠다.

**batching과 F9b.** domain batching(K 32)으로 verified가 53 → 55가 되었다. 이어서 F9b 혼합 정밀도(`--opt-dtype float32`)를 T4에서 쟀다. F9b는 α·β 탐색을 float32로 하고, 최선 α·β에서 최종 평가 1회만 float64로 한다. 보고하는 L은 float64 평가값이므로 건전성 근거는 그대로다. 캘리브레이션 6건에서 timeout 3건의 domain당 시간은 0.25 → 0.10 s(2.4배)였다. 같은 300 s에 domain을 863~927개에서 2,079~2,111개로 더 탐색했다. 판정은 6/6 같았고, |ΔL_root|는 2.5×10⁻⁷ 이하였다. 72개 전체에서는 verified **56/72**, 잃은 인스턴스 0, 잘못된 인증 0이었다. batching 결과 대비 순이득은 000303 1건이다. 남은 timeout 16건의 열린 최소 L 중앙은 −0.49다. 처리량이 2.4배가 되어도 이 16건은 닫히지 않았다. 그래서 다음 지렛대는 속도가 아니라 bound 세기다(7.1). F9b와 attack 2단계는 `yolo_2023@cuda` 프리셋에 들어갔다.

**중간 α 반복 20(2026-11-05).** TinyYOLO 72 × `--inter-alpha-iters 20`)은 3차 실행(29a2ea2, 최신 노트북)에서 끝났다. unsat 56 → **63**(timeout 16 → 9), 회귀 0, 잘못된 인증 0, 공식 채점 530 → **630**(95.45 %, 4/6). 비용은 unsat 56건 RUNTIME 중앙 73 → 174 s(×2.4, 최대 184 s < 300 s)이고, 그래서 `yolo_2023@cuda` 프리셋의 중간 α 반복이 5 → 20이 되었다(2026-11-05). 남은 timeout 9건은 정답 unsat 3 + none 6이다. 아래는 그 전 1·2차 실행의 기록이다. 1·2차는 끝나지 않았다. Colab 실행에서 `EXTRA_ARGS`가 빈 값으로 읽혀 72건 모두 중간 α 반복 5로 돌았기 때문이다(CONFIG `inter_alpha_iters=5` 72/72). 그래서 중간 α 반복 20의 TinyYOLO 회귀 검사는 **재실행 대기**다. 대신 이 실행은 당시 코드(4c4a456: deadline 전달·반례 우선 recheck 포함) × 현행 `yolo_2023@cuda` 프리셋의 GPU 회귀 검사가 되었다. 기준(f2cd4d9, 2026-10-23 코드) 대비 판정은 72/72 같았고(unsat 56 · timeout 16), 잘못된 인증은 0, RUNTIME 합은 9,270 → 9,132 s(−1.5 %)였다. CONFIG 차이는 `attack_stage1_frac` None → 0.2 하나다(프리셋 반영이 f2cd4d9 뒤에 들어옴).

#### 6.2.3 metaroom_2023 · cifar100_2024 — metaroom 99/99, cifar100 unsat 31 %

두 벤치마크를 2026-10에 처음 전체 실행했다. 장치는 Colab T4다. 설정은 프리셋 `<name>@cuda`이고, 중간 α와 batching(K 32)을 켰다. 중간 α 층은 캘리브레이션 1건씩으로 정했다(게이트 G4: metaroom `ia5_l0,1,2`, cifar100 `ia5_l6,7,8,9`). 제한 시간은 metaroom 210 s, cifar100 100 s다. 정답은 2026 결과 저장소의 도구 판정에서 합성했다(6.1).

**표 6-3a. metaroom_2023 · cifar100_2024 판정(실측).**

| 벤치마크 | n | unsat | sat | timeout | 정답 unsat 중 verified | 정답 sat 중 falsified | 잘못된 인증 |
|---|---|---|---|---|---|---|---|
| cifar100_2024 · resnet_medium | 100 | 17 | 15 | 68 | 17 / 65 | 15 / 15 | 0 |
| cifar100_2024 · resnet_large | 100 | 22 | 18 | 60 | 22 / 62 | 18 / 18 | 0 |
| cifar100_2024 · 합계 | 200 | 39 | 33 | 128 | 39 / 127 (31 %) | 33 / 33 | 0 |
| metaroom_2023(4cnn·6cnn × ry·tz) | 100 | 93 | 6 | 1 | 93 / 93 | 6 / 6 | 0 |

- 정답이 없는 인스턴스(2026 도구 모두 미판정)는 cifar100 40건, metaroom 1건이다. 우리도 전부 timeout이다.
- metaroom은 정답 있는 99건이 전부 일치한다. 망이 작아(ReLU 3층) 중간 α만으로 거의 root에서 닫힌다.
- cifar100은 정답 sat를 attack이 전부 잡는다(33/33, RUNTIME 중앙 2.4 s). 정답 unsat은 31 %만 verified다.

**시간 구조.** 판정별 중앙값은 다음과 같다(실측).

| 벤치마크 · 판정 | n | RUNTIME 중앙 s | prepare s | root bound s | attack s | domain 중앙 |
|---|---|---|---|---|---|---|
| cifar100 · unsat | 39 | 81.4 | 0.61 | 19.6 | 10.0 | 5 |
| cifar100 · timeout | 128 | 126.4 | 0.61 | 5.6 | 10.0 | 15 |
| metaroom · unsat | 93 | 17.2 | 0.59 | 0.1 | 16.3 | 1(root 90건) |

- root bound는 root α 20회의 시간이다. cifar100 medium은 5.5 s, large는 19.9 s다.
- metaroom unsat 93건 중 90건은 root(domain 1)에서 L > 0으로 끝난다. 그런데 RUNTIME 17 s의 대부분은 **attack 16 s**다. root에서 이미 verified인데 attack 예산을 다 쓰는 것이다. 원인은 attack을 tightening 앞에 두는 순서(F4 attack-first)다. root bound 뒤에 attack을 두면 RUNTIME이 17 s에서 ≈ 1 s로 줄 것으로 기대한다(추정, 검토 이슈).
- cifar100의 병목은 domain 하나의 하한 계산이다. domain당 수 초~20 s가 들고, 원인은 float64 backward다.

**overshoot(제한 시간 초과).** cifar100은 200행 중 142행이 RUNTIME > 100 s였다(unsat 14 · timeout 128, 최대 274.8 s). medium timeout은 중앙 102 s로 초과가 작다. large timeout은 중앙 **185 s**로 85 s를 넘긴다. BaB 루프가 시간을 자식 batch 하나를 끝낸 뒤에만 검사하고, large에서는 batch 하나의 backward가 수십 초 걸리기 때문이다. 대회 채점에서는 제한을 넘긴 풀이가 timeout(0점)이 된다. 그래서 unsat 39건 중 14건이 강제 timeout되어 공식 점수는 **580**(36.3 %, 7/10)이다. metaroom은 1건만 216.7 s로 6.7 s를 넘겼고, 그 건은 원래 timeout이다.

**열린 최소 L.** cifar100 timeout 128건의 열린 최소 L 분포는 < −2: 0 · −2~−1: 8 · −1~−0.5: 33 · −0.5~−0.2: 42 · −0.2~−0.1: 17 · −0.1~−0.05: 14 · −0.05~−0.01: 9 · −0.01~0: 5다. −0.5~0 구간이 87건이다. 이들은 BaB가 더 돌면 닫힐 후보다(추정).

**cifar100_2024 — 중간 α 반복 20(2026-11-04).** 위 표 6-3a와 공식 점수 580은 옛 코드의 결과(종전)다. 이번에는 현재 `cifar100_2024@cuda` 프리셋(F9b·attack 2단계 포함)으로 1× 기준선을 다시 쟀고(16c-1, b19f0c7), 그 위에 중간 α 반복만 5 → 20으로 올려 200건을 다시 돌렸다(16-3 R2, 실행 인자 `--inter-alpha-iters 20`, 프리셋 불변). 환경은 둘 다 Colab T4다.

**표 6-3f. cifar100_2024 200건 — 종전 → 2026-11-04(실측; 점수 열의 추정은 따로 표시).**

| 실행 | 코드 · 설정 | unsat | sat | timeout | 잘못된 인증 | 공식 점수 |
|---|---|---|---|---|---|---|
| 종전(2026-10) | 옛 코드, 중간 α `ia5_l6,7,8,9` + K 32 | 39 | 33 | 128 | 0 | 580(36.3 %, 7/10), 강제 timeout 14 |
| 기준선(16c-1) | 현행 `cifar100_2024@cuda` + 노트북 `CIFAR_IA=ia5_l6,7,8,9`(b19f0c7) | 71 | 33 | 96 | — | 1040 **추정**(결과 폴더 미회수, 채점 안 함) |
| R2 | + `--inter-alpha-iters 20`(2974a81) | **75** | 33 | 92 | 0 | **1080**(67.5 %, 6/10), 강제 timeout 0 |

- 새로 닫힌 4건은 전부 정답 unsat이고, 4/4가 14c-2 late-3× 목록 안이다(RUNTIME 66~91 s). sat 33은 그대로다. RUNTIME 합은 12,713 → 12,038 s(−5.3 %)다.
- 580 → 1080의 +500 가운데 중간 α 반복 20의 몫은 +40(기준선 추정 1040 대비)뿐이다. 나머지 +460은 코드 몫(13-4 프리셋·F9b-5)이다.
- 16-0 대상 68건(3× timeout ∧ L_min_open > −0.5)은 하나도 닫히지 않았다. 기준 JSON이 있는 5건에서 L_min_open은 +0.005~+0.068 올랐다.
- 프리셋 변경은 당시 **제안**이었고 이후 채택되었다(표 6-5). `cifar100_2024@cuda` 프리셋에는 종전부터 중간 α 항목이 없다(종전 `ia5_l6,7,8,9`는 노트북 플래그 `CIFAR_IA`가 덧씌운 값). 그래서 제안의 형태는 프리셋 항목에 `--inter-alpha-iters 20 --inter-alpha-layers 6,7,8,9`를 **추가**하는 것이다.

#### 6.2.4 확장 벤치마크 5개 — tinyimagenet · cersyve · sat_relu · malbeware · soundnessbench_2026

2026-10에 참가 가능 벤치마크 5개를 더 돌렸다. tinyimagenet_2024는 Colab T4에서, 나머지 4개는 Windows CPU에서 돌렸다. Windows 4개는 `default` 프리셋의 야간 chain 하나로 돌렸다(≈ 3 h 56 min). 공식 점수는 주최 측 채점 스크립트로 매긴 값이다.

**표 6-3b. 확장 벤치마크 5개(실측).**

| 벤치마크 | n | 제한 시간 | 환경 | unsat | sat | timeout | 정답 일치 | 잘못된 인증 | 공식 점수 | 순위 |
|---|---|---|---|---|---|---|---|---|---|---|
| tinyimagenet_2024(종전) | 200 | 100 s | Colab T4, 중간 α + K 32 | 20 | 36 | 144 | 56 | 0 | 420(23.6 %) | 7/9 |
| tinyimagenet_2024 · 중간 α 20(2026-11-04) | 200 | 100 s | Colab T4, `tinyimagenet_2024@cuda` + `--inter-alpha-iters 20` | 53 | 37 | 110 | 90 | 0 | 900(50.56 %) | 6/9(NNV 동점) |
| cersyve | 12 | 100 s | Windows CPU, `default` | 1 | 6 | 5 | 7 | 0 | 70(58.3 %) | 7/13 |
| sat_relu | 100 | 100 s | Windows CPU, `default` | 1 | 50 | 49 | 51 | 0 | 510(51.0 %) | 7/14 |
| malbeware | 150 | 100 s | Windows CPU, `default` | 116 | 29 | 5 | 145 | 0 | 1,450(96.7 %) | 8/13 |
| soundnessbench_2026 | 60 | 150 s | Windows CPU, `default` | 14 | 0 | 46 | 14 | 0 | 140(26.4 %) | 4/8 |

- tinyimagenet 2026-11-04 행의 정답 일치 90 = 정답 unsat 53 + 정답 sat 37이다. 그 기준(14c-1 1×, 2026-10-23 설정)은 unsat 47 · sat 37 · timeout 116, 공식 840(47.19 %, 7/9)이다.
- 공식 점수의 괄호는 1위 대비 정규화 점수다. 순위는 "순위/참가 도구 수"다.
- sat_relu의 정답 일치 51에는 정답이 conflict(도구 간 충돌)인 15건을 sat으로 센 것이 들어 있다(`--conflict-as-sat`).
- CPU 4개의 overshoot는 전부 timeout 행이고, 최대 초과는 2.27 s(sat_relu)다. 그래서 강제 timeout은 0건이다. tinyimagenet은 RUNTIME 최대 111.0 s이고, 강제 timeout이 14건이다.

**tinyimagenet_2024**(ResNet medium, 입력 64×64×3 = 12,288차원). 정답 unsat 139 중 20 verified(14 %), 정답 sat 39 중 36 falsified다. timeout 144건은 **전부 domain 3 · depth 1**에서 멈췄다. 즉 root 하나와 첫 split의 자식 2개만 계산했다. 시간 분해(중앙)는 prepare 2.7 s + root bound 27.8 s + attack 9.8 s = 40 s다. 나머지 ≈ 60 s는 자식 2개의 backward다. 그래서 **domain당 ≈ 30 s**이고, 100 s 안에 split은 1회가 한계다. 원인은 float64 backward다. unsat 20은 root에서 끝난 7건(≈ 42 s)과 첫 split의 자식 2개가 모두 닫힌 13건(104~105 s)이다. 대회 규칙이면 제한을 넘긴 13건이 빠져 unsat은 **20 → 7**이다. 채점 결과 강제 timeout은 14건(unsat 13 + sat 1)이었다. overhead를 뺀 시간과 제한의 차이는 **0.2~1.1 s**뿐이다.

**tinyimagenet_2024 재실행(2026-10-23).** F9b(`--opt-dtype float32`)와 attack 2단계(`--attack-stage1-frac 0.2`)를 함께 켜고 200개를 다시 돌렸다(T4, K 32, 같은 중간 α). 결과는 unsat 47 · sat 37 · timeout 116이다(종전 20 · 36 · 144). 잘못된 인증은 0이고, 잃은 판정도 0이다. 정답 unsat 139 중 verified는 14 %에서 34 %가 되었다. root에서 닫히던 7건은 41.7 s에서 12.3~12.8 s로, 첫 split에서 닫히던 13건은 104 s에서 28.1~29.1 s로 줄었다. 새로 닫힌 27건은 모두 의 열린 최소 L이 −0.37 이내였다. −0.5보다 먼 79건은 하나도 닫히지 않았다. 강제 timeout은 14 → 0이다. 공식 점수는 420 → 840(47.2 %, 7/9)으로 **추정**한다(손 계산, 공식 채점 스크립트 재확인 전). 이 실행은 한 번에 끝나지 않았다. Colab 시스템 RAM(12.7 GB)이 차서 커널이 여러 번 재시작되었다. 그래서 인스턴스마다 하위 프로세스로 격리하고(격리 실행), 하위 프로세스 안에서 RSS를 1초마다 Drive에 기록·fsync하고, 임계를 넘으면 덤프를 남기고 스스로 끝나게 했다. 이 덤프가 원인을 보여 주었다. 최종 float64 평가가 K × R(199)행 기록을 host에서 이어 붙여 RSS가 8.3 GB까지 올랐다. F9b-3·F9b-4로 고친 뒤 RSS 최대는 2.15 GB였다. 남은 문제는 overshoot였다. timeout 행이 제한을 중앙 20.8 s 넘겼다. 원인은 마지막 batch의 최종 float64 평가가 deadline을 모르는 것이었다(overshoot ≈ 1.64·n − 4.8 s, n = 마지막 batch의 domain 수). timeout은 어차피 0점이라 점수에는 영향이 없다. F9b-5는 최종 평가 chunk 사이에서 deadline을 보고, 평가하지 못한 domain은 열린 채 둔다(CPU 실측 overshoot 평균 4.16 → 2.95 s). GPU reserved는 14.2 GB(T4의 98 %)였고, K 16 프리셋 검토는 다음 과제로 남았다.

**tinyimagenet_2024 — 거의 닫힌 건 공략(2026-11-03~04).** 이 단계의 목표는 14c-2가 찾은 "거의 닫힌 건"을 1× 예산 안에서 닫는 것이었다. 16-0 대상 표는 3× timeout 98건 중 L_min_open > −0.5인 53건이다(정답 unsat 47 · none 5 · sat 1). 16-1 수단 요인 실험(Colab T4, 대표 5건 × 1× 100 s)에서 bound를 올린 수단은 중간 α 반복 20(A)뿐이었다. L_min_open이 5/5에서 올랐다(평균 +0.093, 최대 +0.225). 3× 예산에서 얻은 크기(ΔL ≈ +0.09, 14c-2)를 1× 안에서 얻은 것이다. β 반복 40(B)은 domain당 비용이 2배라 domain 수가 18 → 9로 줄어 해로웠다(ΔL −0.061). `all_above` 재조이기(C)는 호출은 됐지만(108·126회) 재조인 행이 0이었다. 이 망의 활성 split이 전부 마지막 ReLU 층에서 일어나 "위 층"이 없기 때문이다(TinyYOLO 8d와 같은 구조). 그래서 A만 채택하고 B·C는 뺐다. 16-3 R1은 A를 실행 인자로 켜고 200건을 다시 돌렸다(표 6-3b). unsat 47 → 53(+6, 전부 정답 unsat), sat 37 유지, 잘못된 인증 0, RUNTIME 합 −4.3 %였다. 공식 점수는 840 → 900(50.56 %, 6/9, NNV 동점)이고 강제 timeout은 0이다. +6은 전부 14c-2 late-3× 18건 안이다(3×에서 131~284 s 걸리던 것). 반면 대상 53건은 0건 닫혔다. L_min_open은 52/53에서 올랐지만 중앙 +0.060이라, 0까지 남은 거리(중앙 ≈ 0.2)에 못 미친다. 즉 중간 α 반복은 경계 timeout을 1× 안으로 당기지만 "거의 닫힌 건"을 닫는 수단은 아니다. 이 53건은 후속 과제다(7.1). `tinyimagenet_2024@cuda`의 `inter_alpha_iters` 5 → 20은 당시 **제안**이었고 이후 채택되었다(표 6-5).

**cersyve**(제어 인증서, 상태 2~6차원). pretrain 망 6개는 전부 sat이고 ≤ 0.133 s에 끝난다. finetune 망 6개(정답 unsat) 중 증명은 1건(96.9 s, domain 21,765)이고 5건은 timeout이다. timeout 4건은 열린 최소 L이 −0.012~−0.083으로 0에 가깝다(near-miss).

**sat_relu**(CNF 논리식을 ReLU 망으로 인코딩, 정답을 미리 앎). `sat_*` 50건은 attack이 전부 잡는다(중앙 0.037 s). `unsat_*` 50건 중 증명은 1건뿐이다. timeout 49건은 모두 L_root = 열린 최소 L = **정확히 0.0**이다. 이것은 near-miss가 아니다. 하한이 0에 걸려 verified 조건 L > 0을 넘지 못한다. cersyve와 합하면 **작은 망에서 unsat timeout 54건**이다. 이것이 BaB 완전성(completeness) 과제다.

**malbeware**(악성코드 패밀리 이미지 분류, 4k차원). 정답 일치 145/150(**96.7 %**)이다. unsat 116건은 전부 root(domain 1)에서 증명했다. RUNTIME 중앙 9.6 s 중 attack이 중앙 92 %다. timeout 5건은 전부 `scaled_16-25` 망이다. 이 망의 BaB 처리량은 ≈ 2 domain/s다.

**soundnessbench_2026**(반례를 숨긴 건전성 함정). **정답 sat 38건에서 우리 unsat은 0이다 — 함정을 통과했다.** 정답 unsat 14건은 전부 root에서 증명했다. 대신 숨은 반례는 attack이 하나도 못 찾았다(**0/38**). 최선 U의 최소는 1.09×10⁻⁴이고, 정답 반례의 m은 −3.0×10⁻⁴ ~ −6.0×10⁻⁸이다. 점수 26.4 %는 이 반증 실패에서 온다. 상위 도구 vibecheck·α,β-CROWN은 숨은 반례를 찾았다.

**soundnessbench_2026 — 숨은 반례 공략(2026-11-03~05).** 숨은 반례 46건(정답 sat 38 + 유효 반례가 있는 conflict 8)을 따로 공략했다. 환경은 Windows CPU(i7-10700 1×8 단독), 46건 × 150 s다. 진단에서 다른 도구의 반례는 상자 가장자리 띠(정규화 거리 중앙 0.87)에 m −10⁻⁷ ~ −3×10⁻⁴로 놓여 있었다. 우리 쪽은 뿌리 공격이 13 s에 멈추고(U 중앙 0.055), 국소 탐색(9e)은 예산 0.75 s에서 끊겼다. 새 코드는 국소 탐색 옵션 3개(`--local-search-dtype float32|float64|hybrid` · `--local-search-stop stall:<k>` · `--local-search-starts <k>`)와 `--attack-step mix` 보폭뿐이고, 전부 기본 꺼짐이며 기본값은 비트 동일이다.

**표 6-3g. soundnessbench_2026 숨은 반례 46건 × 150 s(실측, Windows CPU; U는 46건 중앙, seed 0).**

| 설정 | 바꾼 것(실행 인자) | sat(seed 0) | sat(seed 1) | 공격 U 중앙 | 최종 U 중앙 | U < 10⁻³ |
|---|---|---|---|---|---|---|
| ctrl(D) | 현행 `default` | 0 | — | 5.4×10⁻² | 4.7×10⁻² | 3 |
| A | `--local-search-frac 1.0`(국소 탐색 예산 ×20) | 1 | — | 5.7×10⁻² | 2.9×10⁻² | 4 |
| C | A + `--samples 50000` | 1 | — | 5.6×10⁻² | 2.8×10⁻² | 4 |
| B | A + `--attack-step adam:0.25,0.99` | 4 | 3 | 7.6×10⁻⁴ | 4.0×10⁻⁴ | 30 |
| S1 | B + `--local-search-dtype float64` | 4 | — | 8.0×10⁻⁴ | 5.1×10⁻⁴ | 30 |
| M1 · M2 · M3 | A + `--attack-step mix:0.25,0.99`(M2 + hybrid, M3 + starts 3 · stall:8) | 3 · 3 · 4 | — | 1.9×10⁻³ · 1.4×10⁻³ · 8.6×10⁻⁴ | 6.6×10⁻⁴ · 5.1×10⁻⁴ · 5.2×10⁻⁴ | 24 · 27 · 27 |
| N1 = cand2 | `default` 후보(mix · frac 0.5 · hybrid · stall:8) | 2 | — | 8.1×10⁻⁴ | 5.0×10⁻⁴ | 30 |
| N2 | Adam · frac 1.0 · hybrid · starts 3 · stall:8 | **5** | **4** | 5.5×10⁻⁴ | 3.1×10⁻⁴ | 33 |

- 결정 요인은 공격 단계의 **Adam 보폭** 하나였다. 공격 U 중앙이 5.4×10⁻² → 7.6×10⁻⁴로 내려갔다. float64·hybrid·시작점 3개·정체 종료는 ±1건(잡음 수준)이었다. 그래서 "남은 거리는 float32 해상도의 벽"이라는 가설은 기각했다(6.3).
- seed 1 재측정에서 B는 3, N2는 4였다. **두 seed 모두 N2 = B + 1**이다. 흔들리는 2건(property 017·042)은 공격 단계가 찾는 것이다. 합집합은 5건(006·017·028·042·055)이고 전부 정답 sat, 잘못된 인증 0이다. 3차에서 본 "N2의 최종 U 분포가 가장 낮다"는 seed 1에서 재현되지 않아(짝 비교 17/20, 비 중앙 1.00) 철회했다.
- 남은 41건은 U 10⁻⁴~10⁻³에서 멈춘 국소 최적이다. 이 수단(dtype·시작점·정체 규칙) 밖이고 후속 과제다. 더 늘리려면 공격 단계 restart 수 쪽이 후보다.
- 프리셋 제안(2026-11-05 승인·적용, 6.3): (1) `default` 항목에 cand2 4개 인자 추가(6.3 G4) (2) `soundnessbench_2026` 항목 = `default` + N2 5개 인자, 기대 46건 중 4~5 sat. 이 표의 단계에서는 60건 전체 재측정과 공식 채점을 하지 않았다(뒤의 60건 재실행은 6.3).

#### 6.2.5 연산 확장으로 열린 3개 — dist_shift_2023 · cgan2026 · traffic_signs_recognition_2023

2026-10-28까지 연산을 넓혀 참가 가능 벤치마크를 15개에서 19개로 늘렸다(지원 표 v5). Sigmoid/Tanh 스크래치 완화(F2)로 dist_shift_2023이, ConvTranspose(+BN 접기)로 cgan2026이, attack-only 모드(Sign·Softmax·MaxPool·Upsample은 forward 평가만, verified 없음)로 traffic_signs_recognition_2023이 열렸다. 세 벤치마크는 Windows CPU(i7-10700 1×8 단독, main 고정 11ed886)에서 `default` 프리셋 체인으로 밤마다 하나씩, 밤 3회로 돌렸다. 공식 점수는 주최 측 채점 스크립트로 매긴 값이다.

**표 6-3d. 연산 확장으로 열린 벤치마크 3개(실측).**

| 벤치마크 | n | 제한 시간 | 환경 | unsat | sat | timeout/unknown | error | 정답 일치 | 잘못된 인증 | 공식 점수 | 순위 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dist_shift_2023 | 72 | 300 s | Windows CPU, `default` | 60 | 8 | timeout 4 | 0 | 68/72 | 0 | 680(94.44 %) | 7/12 |
| cgan2026 | 21 | 900/1,200/1,800 s | Windows CPU, `default` | 0 | 11 | timeout 8 | 2 | 11/21 | 0 | 110(55.0 %) | 5/11 |
| traffic_signs_recognition_2023 | 45 | 480 s | Windows CPU, `default`(attack-only) | 0 | 19 | unknown 26 | 0 | 19/45 | 0 | 190(52.78 %) | 3/4 |

- 정답 일치에는 정답이 conflict(도구 간 충돌)인 건을 sat으로 센 것이 들어 있다(`--conflict-as-sat`). dist_shift는 7건(act 단독 unsat), cgan은 2건(sobolbox 단독 unsat)이다. 두 경우 모두 우리 반례가 recheck와 주최 측 검사를 통과했다.
- 반례는 세 벤치마크 합 38/38이 recheck를 통과했고, 주최 측 검사에서도 전부 `correct`였다(8 + 11 + 19).
- cgan의 error 2건은 `small_transformer` 망 onnx 미수신(`large_models.zip`)이다. 설계대로 `exception:FileNotFoundError` 행이 된다.
- overshoot는 dist_shift ≤ 0.63 s, traffic_signs ≤ 0.053 s였다. cgan은 32 px 망 17~48 s, **64 px 망 260~285 s**(비교 짝 s1에서는 최대 307 s)로 deadline 규율이 깨졌다(7.2 (nn)). 모두 0점 timeout 행이라 점수 손실과 강제 timeout은 없다. 그 뒤 deadline을 층별 tightening·InputBisect 자식까지 전달한 뒤 64 px 망 3건의 overshoot는 0.11 · 0.38 · 0.78 s가 되었다(6.3).
- **추가 측정(2026-11-02~03, 측정만, 코드·프리셋 변경 0)**: dist_shift timeout 4건에 접점 α 50회와 중간 α(층 1, 반복 5)를 300 s씩 돌렸다. 두 설정 모두 4/4 timeout(닫힘 0, 680/720 유지)이었다. 중간 α는 L_min_open을 4건 모두 올렸지만(+0.050 · +0.237 · +0.599 · +0.207) 0까지 남은 거리(0.21~4.34)에 못 미쳤다. 프리셋은 바꾸지 않는다.
- wall은 dist_shift 1,677 s · cgan 8,204 s · traffic_signs 12,827 s이고, 트리 RSS 피크는 639 · 1,658 · 895 MB다.

**dist_shift_2023**(분포 이동 MNIST, FC ReLU + Sigmoid). Sigmoid 완화(접선·현, 접점 α)와 실질 차원 input split이 함께 작동했다. 입력은 선언 792차원이지만 폭 > 0인 차원은 72건 모두 8개라, `resolve_split("auto")`가 input_bisect를 골랐다. 정답 unsat 64 중 60을 증명했고(RUNTIME 중앙 3.6 s), sat 8은 전부 root 공격에서 바로 나왔다(중앙 0.04 s). timeout 4건은 전부 정답 unsat이다. 깊이 16 · domain 5,161~5,656까지 갔지만 L_root −2.15~−22.0이 L_min_open −0.26~−4.55까지만 올라왔다. 즉 bound 세기 문제다. 1위는 6개 도구 동점(720)이라 이 4건을 닫으면 공동 1위가 된다. 다음 단계 후보는 접점 α(`--alpha-iters`)·중간 α 진단 1회(4 × 300 s)였다(결과는 아래 추가 측정).

**cgan2026**(조건부 GAN 생성기 + 판별기, ConvTranspose). sat 쪽은 완결이다. 정답 sat·conflict 11/11을 0.2~16.6 s에 반례로 냈다(8건은 root 표본 512, 3건은 APGD). upsample 망 1건은 attack-only로 0.43 s에 sat이었다(G3 위반 없음). 반면 정답 unsat 9건은 0건을 닫았다(받은 망 8건 timeout + small_transformer 1건 error). L_root는 −233~−4,785로 느슨하고, input split 깊이 5(32 px)·2(64 px)에서도 L_min_open은 −49~−1,336이다. domain당 비용이 이것을 지배한다. 32 px 망은 ≈ 27 s(층별 tightening 7층 재계산), 64 px 망은 ≈ 229 s(불안정 뉴런 ≈ 13만, 9층)라 900 s에 domain을 33개·5개밖에 못 만든다. 진단(α 20 + 중간 α 5)도 L_root −573 → −302에 그쳐 timeout이었다. 상위 도구 α,β-CROWN은 같은 건을 6~120 s에 풀었다(GPU α·β). 64 px 망의 overshoot 260~285 s는 `prepare`/`intermediate`와 InputBisect 자식 `prepare`에 deadline 인자가 없어서 생긴다. domain 하나의 층별 tightening(≈ 165~170 s)이 시작되면 끝까지 돈다. 비교 짝 `cgan2026_s1`(attack_stage1_frac 0.2)은 판정 21/21이 같았고 RUNTIME 비 중앙은 1.007이었다. 그래서 CPU `default`의 0.0을 유지하자고 제안했다. 첫 채점은 error 행의 빈 PREPARE_RUNTIME 때문에 nn_verifier 행 전체가 빠졌다. `scoring_9f`가 빈 시간을 0으로 채우게 고친 뒤(f3c5fcb) 다시 채점했다. 다음 단계 후보는 층별 tightening에 deadline 전달 → unsat bound 세기(activation split·β·`@cuda` 경로)였다.

**traffic_signs_recognition_2023**(GTSRB 이진화 망, Sign·MaxPool·Softmax). attack-only로 설계했다. bound·BaB는 쓰지 않고, 공격 예산은 timeout 전체이며 patience가 없고, verified는 절대 내지 않는다(G3 45/45 통과). 출력 Softmax의 확률 여유는 1.0에 포화해 기울기가 0이었다. 그래서 logit 여유로 공격하고(logit surrogate, 위반 집합 동일), recheck는 원 ONNX로 한다. 19건은 전부 이 surrogate 덕이다. 정답 sat 36 중 19를 맞혔고, 적중은 큰 eps에 몰렸다(eps 15: 8/9 · 10: 7/9 · 5: 3/9 · 3: 1/8 · 1: 0/1; 망별 ts30 10/13 · ts48 3/11 · ts64 6/12). 적중 15/19는 재시작 1회 안이었다. 놓친 17건은 480 s 동안 재시작 462~760회를 돌았지만 logit 여유 U_best가 6~776(중앙 96)에서 멈췄다. 14-3 캘리브레이션(300 s)과 같은 3건은 298/54/176 → 298/50/176으로 거의 그대로였다. 예산이 아니라 공격 방식의 문제다. 우리 19건은 vibecheck 22건의 부분집합이고, α,β-CROWN은 36건 중 34건을 0.66~5.42 s에 반증했다. 정답 none 9건은 어느 도구도 풀지 못했고, attack-only로는 원리상 판정할 수 없다(점수 대상 밖, 만점 360 = 36 × 10). unknown 26건 × 480 s가 wall의 97 %였다. 다음 단계 후보는 BNN 공격 손잡이 A/B(놓친 17건, ≈ 2.3 h)와 attack-only patience 재검토였다.

**traffic_signs — 공격 개선 뒤(2026-11-02).** 이 단계는 이 벤치마크의 공격만 고쳤다. 먼저 사실을 확인했다. 명세는 상자 1개 안의 Objective 42개(각 1행)로 들어가 정규형과 맞았다. 3망 모두 `Sign→Add(0.1)→Sign` 쌍이 있었고, 첫 Sign 층 \|z\| median은 망 30이 597, 망 48·64가 약 0.69로 1,000배 가까이 달랐다. 그래서 고정 폭 STE는 망마다 뜻이 다르다. 다음으로 STE 폭 4종 × 보폭 2종 × 출발점 2종 = 16조합을 놓친 17건에 60 s씩 돌렸다(T1 요인 실험). identity STE(종전)는 보폭·출발점을 어떻게 바꿔도 0/68이었다. **STE가 문(gate)이었다.** Adam 보폭은 넓은 STE(clip-median·clip-ibp)와 짝지을 때만 이득이었고 좁은 고정 폭(clip:5)과는 오히려 손해였다. 주효과만 보면 놓쳤을 반전이다(요인 설계를 택한 이유). 꼭짓점 출발점은 이득이 없었다. 최선 조합 `clip-ibp|adam:0.25,0.99|sample`이 8/17을 열었다. 이 조합으로 45건을 480 s에 다시 돌리자 sat 19 → 28이 되었다. 기존 19건은 하나도 잃지 않았고, 남은 정답 sat 8건의 logit 여유는 6~30으로 줄었다(망 30 eps 1만 188). 그 8건에 정수 격자 flip 탐색(T2, vibecheck `_lattice_flip_search` 꼴)을 붙였다. 예산의 뒤 절반에서 경사 상위 4점을 출발점으로 화소 하나씩 ±1·lo·hi로 바꿔 보는 이산 탐색이다. 새로 3건이 열렸고 셋 다 격자 단계가 찾았다. 그중 U 188이던 건은 격자 시작 6 s 만에 닫혔다. 정수 격자에서는 화소 한두 개가 logit을 크게 바꾸므로 "U가 크다"가 "반례가 멀다"를 뜻하지 않는다. 두 조합을 프리셋 항목 `traffic_signs_recognition_2023`으로 채택했고, 그 항목만으로 45건을 다시 돌린 결과도 sat 31, 310점이었다. 다만 격자 적중 1건이 바뀌었다(64/178/3 손실, 48/6371/10 새로). 시간 예산 모드라 경사 단계가 끝나는 상태가 매번 달라지기 때문이다. 공격 개선 이력으로 attack-only patience를 다시 보았더니, 늦게 찾는 sat의 개선 간격이 길어 patience 20이면 sat 5건을 잃는다. 그래서 patience는 넣지 않기로 제안했다(미결정). 남은 정답 sat 5건은 전부 망 48 계열(U 10~18)이다. 모든 단계에서 기본값은 비트 동일(G1), 오답 0(G2), attack-only verified 0(G3), 기존 sat 손실 0·시간 ≤ × 1.2(G4)였다.

**표 6-3e. traffic_signs_recognition_2023 — 2026-10-28 → 11-02(실측, CPU 480 s, 45건, 정답 sat 36 · none 9).**

| 실행 | 공격 설정 | sat | unknown | 정답 sat 적중 | 오답 | 공식 점수 | 순위 |
|---|---|---|---|---|---|---|---|
| 14-5 | `default`(identity STE · APGD) | 19 | 26 | 19/36 | 0 | 190(52.78 %) | 3/4 |
| 15-2 | + `--ste clip-ibp --attack-step adam:0.25,0.99`(옵션) | 28 | 17 | 28/36 | 0 | 280(77.78 %) | 2/4 |
| 15-3 | 15-2 sat 28 + unknown 17 재실행(+ `--attack-lattice 0.5`) | 31 | 14 | 31/36 | 0 | 310(86.11 %) | 2/4 |
| 15-5 | 프리셋 항목 `traffic_signs_recognition_2023` 45건 end-to-end | 31 | 14 | 31/36 | 0 | 310(86.11 %) | 2/4 |

- 다른 도구는 세 번 모두 α,β-CROWN 360(1위) · vibecheck 220 · pyrat 10이다. 15-2부터 vibecheck가 푼 22건은 우리 집합의 부분집합이다.
- 반례는 recheck와 주최 측 검사를 모두 통과했다(28/28 · 31/31 · 31/31). 정답 none 9건은 매번 전부 unknown이었다.
- 15-2 체인에서는 망 30의 sat 시간이 2배가 되었다. 원인은 기울기 없는 표본 forward에서도 STE 폭(median)을 계산한 구현 비용이었고, 지름길 한 줄로 없앴다(기존 19건 × 1.2 초과 0).
- 남은 정답 sat 5건(15-5): 48/1703/3 · 48/178/3 · 48/178/5 · 48/6371/5 · 64/178/3. 망 48은 1 eval ≈ 0.24 ms라 240 s에 ILS 35~60회뿐이다. 후속 후보는 2화소 동시 이동·Square(C1)·frac·k·pix 조정·예산 ×2·격자 반복이다(7.1).
- **seed 재현성(추가 측정)**: 프리셋 항목 그대로 `--seed 1,2,3`을 더 돌렸다. sat은 seed 0(= 15-5) · 1 · 2 · 3에서 31 · 33 · 32 · 33이고, 공식 채점은 310 · 330 · 320 · 330(모두 2위)이다. 합집합 34 · 교집합 31이고, 오답 0 · verified 0이다. 흔들림은 전부 격자 phase 3건에서 나오고, 경사 적중 28건은 4 seed 모두 유지된다. 정답 sat 2건(48/178/3 · 48/6371/5)은 4회 모두 unknown이다. 프리셋(frac·k)은 재검토하지 않는다. 종합표는 310(seed 0)을 유지하고 "seed 4회 310~330"을 각주로 단다.

### 6.3 횡단 관찰

**대회 기준 위치(공식 채점 재현).** 우리 결과를 VNN-COMP 2026 주최 측 채점 스크립트(`process_results.py`, 결과 저장소 eea564f5)로 채점했다. 규칙은 정답 10점 · 오답 −150점 · 시간 보너스 없음 · 제한 시간 초과 풀이 = timeout(0점)이다. 초과 판단에서는 RUNTIME에서 overhead를 뺀다. overhead는 그 범주 안에서 우리 도구의 가장 빠른 풀이 시간이다(코드 원문 인용). 점수 표는 시점별로 표 6-3c·6-3h·6-3i·6-3j·6-3k·6-3l·6-3m에 남기며, 가장 최근 표는 **표 6-3m**(2026-12-08)이다.

**표 6-3c. 공식 채점 18개(실측; 정규화 = nn_verifier ÷ 1위; 2026-11-06 재계산). 변형은 내부 결과 요약의 variant 이름. nn_verifier 열의 괄호는 종전 값.**

| 벤치마크 | 변형 | nn_verifier(종전) | 1위 | 정규화 | 순위/도구 | 비고 |
|---|---|---|---|---|---|---|
| acasxu_2023 | main | 1280 | 1860 | 68.8 % | 11/14 | CPU |
| **yolo_2023** | **R3** `16-3_yolo_ia20_29a2ea2` | **630**(530) | 660 | 95.5 % | 4/6 | Colab T4, `yolo_2023@cuda` 중간 α 20; unsat 56 → 63 |
| **cifar100_2024** | **R2** `16-3_cifar_ia20_2974a81` | **1080**(580) | 1600 | 67.5 % | 6/10 | Colab T4, `cifar100_2024@cuda` 중간 α 20; 강제 timeout 14 → 0, unsat 71 → 75 |
| metaroom_2023 | 12-4 1차 | 990 | 990 | 100.0 % | 공동 1/12 | Colab T4 |
| cora_2024 | 9f | 1460 | 1520 | 96.0 % | 7/13 | CPU |
| relusplitter_2026 | 9f cefix | 530 | 1200 | 44.2 % | 8/11 | CPU |
| cersyve | 9f(12-4 2차) | 70 | 120 | 58.3 % | 7/13 | CPU |
| sat_relu | 9f(12-4 2차) | 510 | 1000 | 51.0 % | 7/14 | CPU |
| malbeware | 9f(12-4 2차) | 1450 | 1500 | 96.7 % | 8/13 | CPU |
| **soundnessbench_2026** | **sb60** `16-5_sb60`(프리셋 항목 `soundnessbench_2026`) | **170**(140) | 530 | 32.1 % | 4/8 | CPU, 오답 0; sat 3(sb46 N2 5건 중 2건 비재현 = 시간 예산형 비결정 ±2) |
| **tinyimagenet_2024** | **R1** `16-3_tiny_ia20_119b66f` | **900**(420) | 1780 | 50.6 % | 6/9 | Colab T4, `tinyimagenet_2024@cuda` 중간 α 20; NNV 동점; 강제 timeout 0; R4 ia40도 900(판정 200/200 동일 → 40 기각) |
| tllverifybench_2023 | 9f(12-4 4차) | 290 | 320 | 90.6 % | 8/13 | CPU |
| collins_rul_cnn_2022 | 9f(12-4 4차) | 610 | 620 | 98.4 % | 8/11 | CPU |
| linearizenn_2024 | 9f(12-4 4차) | 600 | 600 | 100.0 % | 공동 1/13 | CPU |
| safenlp_2024 | 9f(13-5 재실행, 키) | 8380 | 10800 | 77.6 % | 7/14 | CPU; 1번째 실행은 하위 폴더 이름 충돌로 채점 무효 |
| dist_shift_2023 | 9f(12-4 5차) | 680 | 720 | 94.4 % | 7/12 | CPU, 1위 6개 동점 |
| cgan2026 | 9f(12-4 5차, f3c5fcb 재채점) | 110 | 200 | 55.0 % | 5/11 | CPU, nnv 동점, small_transformer 2건 error(onnx 미수신) |
| **traffic_signs_recognition_2023** | **15-5** `9f_traffic_15_5` | **310**(190) | 360 | 86.1 % | 2/4 | CPU, attack-only; seed 4회 310~330 |

- 18개 모두 nn_verifier 오답은 0이다(6.1 표 6-1; safenlp는 재채점 기준). 2026-10-28 신규 3개의 반례는 38/38이 주최 측 검사에서 `correct`였다. 2026-11-06 변형(tinyimagenet·cifar100·yolo·soundnessbench)도 잘못된 인증 0이다.
- 역사: 정규화 평균은 11개 **62.0 %**(Colab 4개 60.1 % · CPU 7개 63.1 %) → 15개 **69.88 %**(쉬운 소형 벤치마크가 늘어난 효과) → 18개 **69.47 %**(신규 3개 평균 67.41 %로 −0.41 %p)였다. 두 번 모두 저점(tinyimagenet·soundnessbench·cifar100)이 나아진 것은 아니었다.
- **재계산(2026-11-06, 이 표)**: 18개 평균 **69.47 → 75.71 %**(+6.24 %p). 바뀐 행은 다섯이다 — tinyimagenet 420 → 900(23.6 → 50.6 %, 7 → 6위; F9b·attack 2단계 몫 420 → 840 + 중간 α 20 몫 +60) · cifar100 580 → 1,080(36.3 → 67.5 %, 7 → 6위; 코드 효과 +460 **추정** + ia20 +40) · yolo 530 → 630(80.3 → 95.5 %, 4위 유지) · soundnessbench 140 → 170(26.4 → 32.1 %, 4위 유지) · traffic_signs 190 → 310(52.8 → 86.1 %, 3 → 2위; BNN 공격 개선). 묶음별로는 CPU 14개 72.16 → 74.95 % · Colab 4개 60.04 → 78.38 %, 중앙값 73.2 → 81.8 %, 점수 합(가중치 = 인스턴스 수) 18,820 → 20,050 / 1위 합 26,380 = 76.0 %(종전 71.3 %). 이번 상승은 종전 두 번과 달리 **저점 셋이 올라간 것**이다. 다만 tinyimagenet·cifar100의 몫 대부분은 2026-10-23 코드(F9b·attack 2단계)이고 중간 α 20의 몫은 +60·+40(**추정**)이다.
- 1위와의 격차(점수): tinyimagenet 880 · relusplitter 670 · acasxu 580 · cifar100 520 · sat_relu 490 · soundnessbench 360(숨은 반례 41건 — U 10⁻⁴~10⁻³ 국소 최적) · cgan 90(unsat 9) · traffic_signs 50(정답 sat 5) · dist_shift 40(timeout 4). 격차가 곧 회수 여지는 아니다(1위 도구의 정답 수를 우리가 다 맞출 수 있다는 뜻이 아니다). 종전 표의 traffic +170은 BNN 공격 개선으로 +120이 회수되었다.
- 이 평균은 **전체 순위가 아니다.** 우리가 실제로 채점한 범주 18개만의 평균이다(18/30; 참가 가능은 19개 + ext 갈래 4개 = 23/30이지만 challenging은 부분 수신, ext 4개는 확장 갈래 병합(2026-11-06, 722e27f) 뒤 표 6-3h에 들어왔다). 대회 순위는 30개 범주의 합이므로, 참가하지 않은 범주는 0점이 된다(1.2).
- cifar100의 종전 공식 580은 옛 코드(93d353f)이고, 현재 프리셋의 ia5 기준선 b19f0c7은 공식 채점 폴더가 없어 1,040으로 **추정**한다(6.2.3 표 6-3f). 따라서 "ia20 몫 +40"은 추정이다.
- 방침(2026-10-23): 공식 채점은 현재 위치를 가늠하는 참고 열이다. 개발 실행의 예산은 목적별로 고른다(리소스 한도 · 지정값 · 대회값).
- 시간 열은 Colab·Windows 일괄 실행의 인스턴스 내부 시간이다. 주최 측 실행 환경과 다르다(한계).

**표 6-3h. 공식 채점 23개 — 표 6-3c + 확장 갈래 4개(실측; 2026-11-06 병합 뒤).** 처음 18행은 표 6-3c와 같다. 새 4행은 클라우드 2 vCPU(`default` 프리셋, 16e-1~16e-3)에서 잰 값이다.

| 벤치마크 | 변형 | nn_verifier | 1위 | 정규화 | 순위/도구 | 비고 |
|---|---|---|---|---|---|---|
| **monotonic_acasxu_2026** | `16e-2_monotonic_acasxu_2026` | **500** | 500 | 100.0 % | 공동 1/6 | 전 도구 sat — 공격만으로 끝. "입력 간 제약 → 합성 출력 행" 환원 |
| **adaptive_cruise_control_non_linear_2026** | `16e_adaptive` | **330** | 500 | 66.0 % | 5/6 | unsat 33 · sat 16 · 패널티 1(instance_12 float32 경계, 실수 모델로는 verified 정당 → 반례 우선 recheck로 해결 예정) |
| **lsnc_relu** | `16e_lsnc_relu` | **60** | 800 | 7.5 % | 5/6 | 고정 McCormick(Mul2)이 정답 unsat 68건을 못 닫음 — 쌍선형 bound 세기는 후속 |
| **isomorphic_acasxu_2026** | `16e-2_isomorphic_acasxu_2026` | **30** | 500 | 6.0 % | 5/5 | 두 망을 독립 완화해 느슨 — 공동 완화는 후속 |

- **23개 정규화 평균 70.10 %**(18개 75.71 % + ext 4개 평균 44.88 %; 중앙값 73.2 %; 점수 합 20,970/28,680 = 73.1 %). ext 4개가 들어오며 평균이 5.6 %p 내려갔다 — 2026-10-28 때와 같은 "폭 넓히기의 대가"다. 23개 모두 nn_verifier 오답은 0이다(adaptive의 패널티 1은 실수 모델 기준으로는 정당한 unsat이며, 주최 측 채점에서만 −150으로 잡힌다).
- 참가 가능 23/30 중 채점 완료 22개(challenging은 `large_models.zip` 미수신). 남은 7개는 2/3 조건부(vggnet16·collins_aerospace — MaxPool 완화·파일)·3/3 범위 밖(vit·smart_turn·ml4acopf·nn4sys·cctsdb_yolo).

**표 6-3i. 공식 채점 24개 — 2026-11-12 갱신 뒤(실측).** 표 6-3h와 값이 달라진 행과 새 2행만 적는다. CPU 14개는 2026-11-12 코드로 전수 재채점한 값(변형 `18-g5b_<벤치마크>`), ext 4개는 클라우드 재채점(`18-g5a_cloud_<벤치마크>`)이고, Colab 4개(yolo·cifar100·metaroom·tinyimagenet)는 다시 돌리지 않아 표 6-3c 그대로다.

| 벤치마크 | 변형 | nn_verifier(종전) | 1위 | 정규화 | 순위/도구 | 비고 |
|---|---|---|---|---|---|---|
| **challenging_certified_training_2026** | `18-4L_challenging` | **290**(신규) | 380 | 76.3 % | 3/9 | Colab T4, 60건 중 unsat 15 · sat 14. 반례 14개가 주최 측 검사를 모두 통과. 1·2위(α,β-CROWN 380 · vibecheck 330)와의 차이는 전부 우리 timeout |
| **collins_aerospace_benchmark** | `18-collins_1p` | **60**(신규) | 60 | 100.0 % | 공동 1/6 | attack-only — 6건이 모두 sat이라 완화 없이 forward 규칙과 공격만으로 만점 |
| safenlp_2024 | `18-g5b_safenlp_2024` | 8,390(8,380) | 10,800 | 77.7 % | 7/14 | 경계 timeout 2건이 unsat으로 |
| soundnessbench_2026 | `18-g5b_soundnessbench_2026` | 180(170) | 530 | 34.0 % | 4/8 | 새 sat 1건 — 옛 코드도 단독 재실행 2회 중 1회 찾는 흔들림 |
| traffic_signs_recognition_2023 | `18-g5b_traffic_signs_recognition_2023` | 320(310) | 360 | 88.9 % | 2/4 | 종전 seed 4회의 범위(310~330) 안 |
| cersyve | `18-g5b_cersyve` | 60(70) | 120 | 50.0 % | 7/13 | 600 s 경계 timeout 1건(1차·2차 재채점 모두 같음) |
| isomorphic_acasxu_2026 | `18-g5a_cloud_isomorphic_acasxu_2026` | 40(30) | 500 | 8.0 % | 5/5 | 2026-11-05 `default` 프리셋(local search)의 효과 |

- **24개 정규화 평균 71.54 %**(중앙값 77.0 %; 점수 합 21,350/29,120 = 73.3 %). 묶음별 평균은 CPU 14개 74.69 %(종전 74.95 %), Colab 5개 77.97 %, ext 4개 45.38 %다. 24개 모두 nn_verifier 오답은 0이다.
- 전수 재채점(G5)의 뜻: 이 갱신이 넣은 코드(연산 재작성, 메모리 상계, 공격 1단계 하한, deadline 빈틈 수정)가 기존 14개 벤치마크 2,180건의 판정을 깨지 않았다. 1차(코드 변경 전) 대비 판정 동일 2,175건, 바뀐 5건은 모두 이득 방향(경계 timeout 4건이 unsat으로, 새 sat 1건)이고 잃은 판정은 없다. 다만 이 5건은 실행마다 뒤집힐 수 있는 경계 건이라 점수 ±10 × 5의 흔들림으로 읽어야 한다.
- 지원 표(v8) 기준 참가 가능은 25/30이다. 이 표의 "참가 가능"은 적재와 VNN-LIB 파싱이 통과했다는 뜻일 뿐이다. 그중 vggnet16은 연산은 모두 지원되지만(MaxPool 재작성) 목적 행 999개를 나눠 계산하는 구조가 없어 실행을 보류했고, 그래서 채점한 것은 24개다. (정정 2026-11-18: 명세를 읽어 보니 vggnet16의 목적 행은 999개가 아니라 1개였다. 실행을 미룬 실제 이유는 CROWN 조이기가 제한 시간 안에 30층 중 19층에서 끊기는 것이다. 표 6-3j 설명 참고.) 범위 밖은 5개(vit·smart_turn·ml4acopf·nn4sys·cctsdb_yolo)다.

**표 6-3j. 공식 채점 24개 — 2026-11-18 갱신 뒤(실측, metaroom만 수동 확정 값).** CPU 14개는 2026-11-18 코드로 전수 재채점한 값(변형 `19-g5_<벤치마크>`, acasxu는 `--input-axis coefg` arm `19-g5coefg_acasxu_2023`)이다. Colab 4개는 다시 돌려 판정이 같았지만 공식 채점 행이 없어 2026-11-12 행을 유지했고, metaroom만 수동 확정 값 980을 쓴다. isomorphic_acasxu_2026은 프리셋 `--input-axis sum`으로 Windows에서 다시 돌려 채점한 값이고(%·순위는 2026-11-12 클라우드 채점 행의 다른 도구 점수로 계산), 나머지 ext 3개와 challenging·collins_aerospace는 2026-11-12 값 그대로다. 1위 점수는 같은 변형·범주에서 모든 도구의 최고 점수, %는 nn_verifier ÷ 1위다.

| 벤치마크 | 11-12 점수 | 11-18 점수 | 1위 점수 | % | 순위/도구 수 | 장치 | 주석 |
|---|---:|---:|---:|---:|---|---|---|
| acasxu_2023 | 1280 | 1510 | 1860 | 81.18 | 10/14 | cpu | 19-g5coefg(프리셋 --input-axis coefg); 경계 1건 ±10점 |
| yolo_2023 | 630 | 630 | 660 | 95.45 | 4/6 | colab_t4 | 11-12 행 유지(Colab 재채점 72/72 same, 채점 행 없음) |
| cifar100_2024 | 1080 | 1080 | 1600 | 67.5 | 6/10 | colab_t4 | 11-12 행 유지(Colab 재채점 199/200 same, 채점 행 없음); 경계 1건 ±10점 |
| metaroom_2023 | 990 | 980 | 990 | 98.99 | 4/12 | colab_t4 | 채점 행 없음 — 수동 확정 값 980(6cnn spec_129 sat 놓침); %·순위는 11-12 채점 행 12-4_metaroom_2023의 다른 도구 점수로 다시 셈(추정) |
| cora_2024 | 1460 | 1460 | 1520 | 96.05 | 7/13 | cpu |  |
| relusplitter_2026 | 530 | 530 | 1200 | 44.17 | 8/11 | cpu |  |
| cersyve | 60 | 60 | 120 | 50.00 | 7/13 | cpu |  |
| sat_relu | 510 | 510 | 1000 | 51.00 | 7/14 | cpu |  |
| malbeware | 1450 | 1450 | 1500 | 96.67 | 8/13 | cpu |  |
| soundnessbench_2026 | 180 | 170 | 530 | 32.08 | 4/8 | cpu | 같은 코드에서 170 ↔ 180 흔들림 |
| tinyimagenet_2024 | 900 | 900 | 1780 | 50.56 | 6/9 | colab_t4 | 11-12 행 유지(Colab 재채점 200/200 same, 채점 행 없음) |
| tllverifybench_2023 | 290 | 290 | 320 | 90.62 | 8/13 | cpu |  |
| collins_rul_cnn_2022 | 610 | 610 | 620 | 98.39 | 8/11 | cpu |  |
| linearizenn_2024 | 600 | 600 | 600 | 100.00 | 1/13 | cpu |  |
| safenlp_2024 | 8390 | 8390 | 10800 | 77.69 | 7/14 | cpu |  |
| dist_shift_2023 | 680 | 680 | 720 | 94.44 | 7/12 | cpu |  |
| cgan2026 | 110 | 110 | 200 | 55.00 | 5/11 | cpu |  |
| traffic_signs_recognition_2023 | 320 | 300 | 360 | 83.33 | 2/4 | cpu | 300 ↔ 320 흔들림 |
| monotonic_acasxu_2026 | 500 | 500 | 500 | 100.00 | 1/6 | cloud_2vcpu |  |
| adaptive_cruise_control_non_linear_2026 | 330 | 330 | 500 | 66.00 | 5/6 | cloud_2vcpu |  |
| lsnc_relu | 60 | 60 | 800 | 7.50 | 5/6 | cloud_2vcpu |  |
| isomorphic_acasxu_2026 | 40 | 90 | 500 | 18.00 | 5/5 | cpu | 프리셋 default + --input-axis sum(unsat 0 → 5, 1건 99.85 s 경계 ±10점); nn_verifier 점수는 Windows 공식 채점, %·순위는 11-12 클라우드 채점 행 18-g5a_cloud_isomorphic_acasxu_2026의 다른 도구 점수로 다시 셈 |
| challenging_certified_training_2026 | 290 | 290 | 380 | 76.32 | 3/9 | colab_t4 |  |
| collins_aerospace_benchmark | 60 | 60 | 60 | 100.00 | 1/6 | cpu(attack-only) |  |
| **평균 24개** | 21350 | 21590 | 29120 | **72.12** (11-12 71.54) | | | median 79.4 cpu14 75.04 colab5 77.76 cloud4(ext) 47.88 attack-only(collins) 100.00 sum_pct 1730.9 |

- **24개 정규화 평균 71.54 → 72.12 %**(중앙값 79.4 %; 점수 합 21,350 → 21,590/29,120). 묶음별 평균은 CPU 14개 75.04 %, Colab 5개 77.76 %, ext 4개 47.88 %, attack-only(collins_aerospace) 100.00 %다. 24개 모두 nn_verifier 오답은 0이다.
- 달라진 행은 5개다. isomorphic_acasxu_2026은 축 점수 `sum`을 프리셋에 넣어 unsat 0 → 5건, 40 → 90점이 되었다(8.0 → 18.0 %, 그중 1건은 제한 직전 99.85 s에 닫힌 경계 건이다). acasxu는 입력 분할 축 점수 `coefg`(4.5)를 프리셋에 넣어 timeout 23건이 unsat으로 바뀌었고(1,280 → 1,510, 순위 11 → 10/14), 기본 설정 대비 잃은 판정은 0이다. soundnessbench(180 → 170)와 traffic_signs(320 → 300)는 코드 영향이 아니라 같은 코드에서도 실행마다 바뀌는 흔들림으로 판독했다(단독 재실행). acasxu·cifar100의 "경계 1건 ±10점"도 같은 성격이다.
- metaroom은 2026-11-18 Colab 재채점에서 sat 1건(6cnn spec_129)을 놓쳐 980점이지만, 이 실행에는 공식 채점 행이 없다. 그래서 %·순위(4/12)는 2026-11-12 채점 행의 다른 도구 점수로 다시 센 **추정**이다.
- 지원 표 표기는 v8(참가 가능 25/30) 그대로이며 이 갱신에서 연산 변경은 없다.

**VNN-LIB 2.0 명세 이행과 반례 입력 허용오차 0(2026-12-01~12-04).** VNN-COMP 2026 보고서는 2027 대회에서 VNN-LIB 2.0으로 완전히 옮기겠다고 밝혔다. 그때 1.0 파일이 없어져도 점수를 잃지 않게 하는 것이 이 단계의 목적이었다. 바꾼 것은 세 가지이고, 엔진(abstraction · BaB · split)은 건드리지 않았다.

- **2.0 단일 망 직접 경로(20-2).** 종전 2.0 경로는 망이 하나여도 합성 ONNX(opset 13)를 만들었고, 옛 opset 망 6개 벤치마크(yolo · cifar100 · tinyimagenet · cgan · collins_rul · malbeware)가 그 검사에서 막혔다. 이제 망 1개 · 입력 상자 + 출력 선형 행으로만 환원되는 명세는 원 ONNX를 그대로 엔진에 넘긴다. 확신이 없는 명세는 종전 합성 경로나 error로 간다. 1.0 대 2.0 환원 대조는 DIFF 0이었고, 골든 41건을 2.0 경로로 돌린 판정 · L · 반례가 1.0 경로와 같았다(확인 A 41/41). 입력 상자가 여러 개인 acasxu prop_6은 규칙 3으로 따로 고쳤다.
- **반례 입력 허용오차 0(20-1, `--cex-input strict`).** 보고서 본문은 "입력 허용오차 0"이라고 쓰고, 공개 채점 코드는 입력에 1e-4를 허용한다. 두 규칙을 모두 만족하도록, 반례를 원 상자 안쪽 float32로 옮긴 뒤 입력 허용오차 0 · 출력 허용오차 0으로 recheck한다. 옮긴 점이 recheck를 통과하지 못하면 sat을 내지 않는다. 기존 sat 1,110건을 이 규칙으로 다시 확인해 잃은 건은 0이었다(예외 좌표 통과 12건, collins_rul).
- **2.0 엄격 부등식 재검사(20-4, `--v2-strict-recheck`).** 우리 환원은 `<`를 `≤`로 읽는다. 이것은 반례 집합을 넓게 읽는 쪽이라 증명(unsat)에는 건전하지만, 등호가 성립하는 점을 반례로 낼 위험이 있다(−150점). 그래서 recheck 뒤 원 2.0 식을 허용오차 0으로 한 번 더 평가한다. 엄격 부등식을 쓰는 벤치마크는 지원 24개 중 ext 3개뿐이었다. 그중 바뀐 판정은 adaptive_cruise instance_15 한 건(sat → timeout, 등호 점 20회 거부)이다.

두 옵션은 기본값이 꺼져 있다. 골든 G2는 41/41로 비트 동일이다. 결정 지점에서 두 옵션을 대회 프리셋(`*_vnncomp` 4개)의 기본값으로 넣기로 했다. 다만 `*_vnncomp` 항목과 두 옵션을 함께 켠 벤치마크 규모 측정은 아직 없다 — 측정 체인은 기본 프리셋에 두 옵션을 더해 돌렸다.

측정은 24개 벤치마크 전부를 2.0 명세 + `--cex-input strict`로 다시 돌리고 1.0 결과와 건별로 대조했다(G7). CPU 13개 2,114건은 잃은 판정 0 · 뒤집힘 0이었다. 2차 체인 6개 356건도 잃은 판정은 0이었다. 다만 adaptive_cruise에서 sat → unsat이 4건 나왔다. 이것은 이 단계의 변경 탓이 아니다. 기준선이 다른 기계(클라우드 Linux)였고, 이 망의 출력 여유가 5.49 × 10⁻⁷뿐이라 실수 모델과 float32 실행이 다른 답을 낸다(표 6-3h의 adaptive instance_12와 같은 범주). GPU 5개 632건은 631건이 같았다. 잃은 1건은 challenging idx7490이다. 1.0에서 434.7 s에 나온 늦은 sat이었고, 이번에는 탐색 경로가 갈려 그 domain에 닿지 못했다. 허용오차 0이나 2.0 명세 탓은 아니지만, 코드 변화와 실행 간 잡음은 단독 재실행이 없어 가르지 못했다.

**표 6-3k. 공식 채점 24개 — 2026-12-04 갱신 뒤, VNN-LIB 2.0 명세 + 입력 허용오차 0(실측, ext 4개의 %는 추정).** 2.0 점수는 2.0 공식 채점 결과다. 채점 코드는 주최 측 `counterexamples_v2.py`이고, 채점 전용 가상 환경(vnnlib 1.0.2)에서 돌렸다. CPU 결과는 변형 `20-g3_*`, ext 3개는 `--v2-strict-recheck`까지 켠 `20-g3s_*`, GPU 5개는 Colab T4 `20-g3gpu_*`이다. 11-18 점수 열은 표 6-3j 그대로다. ext 4개는 이 PC의 결과 저장소 사본에 다른 도구 결과 폴더가 없어 1위 점수를 1.0 표 값으로 두고 순위를 내지 않았다. 장치 열의 `cpu(1.0 cloud_2vcpu)`는 2.0 값이 Windows CPU 실측이라는 뜻이다.

| 벤치마크 | 11-18 점수(1.0) | 12-04 점수(2.0) | 1위 점수 | % | 순위/도구 수 | 장치 | 주석 |
|---|---:|---:|---:|---:|---|---|---|
| acasxu_2023 | 1510 | 1510 | 1860 | 81.18 | 10/14 | cpu | 경계 1건 ±10점 |
| yolo_2023 | 630 | 630 | 660 | 95.45 | 4/6 | colab_t4 |  |
| cifar100_2024 | 1080 | 1070 | 1600 | 66.88 | 6/10 | colab_t4 | 건별 판정 200/200 같음; −10은 1.0 표 행이 다른 실행(2974a81)의 채점이라 생긴 실행 간 경계 1건 크기 |
| metaroom_2023 | 980 | 980 | 990 | 98.99 | 4/12 | colab_t4 | 11-18 980은 수동 확정 값 · 순위 추정이었고 이번에 2.0 공식 채점 행으로 980 · 4/12 |
| cora_2024 | 1460 | 1460 | 1520 | 96.05 | 7/13 | cpu |  |
| relusplitter_2026 | 530 | 530 | 1200 | 44.17 | 8/11 | cpu |  |
| cersyve | 60 | 60 | 120 | 50.00 | 7/13 | cpu |  |
| sat_relu | 510 | 510 | 1000 | 51.00 | 7/14 | cpu |  |
| malbeware | 1450 | 1450 | 1500 | 96.67 | 8/13 | cpu |  |
| soundnessbench_2026 | 170 | 180 | 530 | 33.96 | 4/8 | cpu | property_006 timeout → sat — 같은 코드에서 170 ↔ 180 흔들림 |
| tinyimagenet_2024 | 900 | 900 | 1780 | 50.56 | 6/9 | colab_t4 |  |
| tllverifybench_2023 | 290 | 290 | 320 | 90.62 | 8/13 | cpu |  |
| collins_rul_cnn_2022 | 610 | 610 | 620 | 98.39 | 8/11 | cpu |  |
| linearizenn_2024 | 600 | 600 | 600 | 100.00 | 1/13 | cpu |  |
| safenlp_2024 | 8390 | 8410 | 10800 | 77.87 | 7/14 | cpu | 제한 20 s 근처 2건 timeout → unsat |
| dist_shift_2023 | 680 | 680 | 720 | 94.44 | 7/12 | cpu |  |
| cgan2026 | 110 | 110 | 200 | 55.00 | 5/11 | cpu |  |
| traffic_signs_recognition_2023 | 300 | 320 | 360 | 88.89 | 2/4 | cpu | 2건 unknown → sat(시간 예산형 공격) — 300 ↔ 320 흔들림 |
| monotonic_acasxu_2026 | 500 | 500 | 500 | 100.00 | — | cpu(1.0 cloud_2vcpu) | 추정: 1위 점수 = 1.0 표 값, 2.0 순위 없음(다른 도구 결과 폴더 없음). `--v2-strict-recheck` 포함 |
| adaptive_cruise_control_non_linear_2026 | 330 | 480 | 500 | 96.00 | — | cpu(1.0 cloud_2vcpu) | **추정, 개선으로 읽지 않음** — 장치 차(1.0 클라우드 2 vCPU, 2.0 Windows CPU) + sat → unsat 4건(정답 sat). `--v2-strict-recheck` 포함(instance_15 sat → timeout) |
| lsnc_relu | 60 | 60 | 800 | 7.50 | — | cpu(1.0 cloud_2vcpu) | 추정: 1위 점수 = 1.0 표 값, 2.0 순위 없음 |
| isomorphic_acasxu_2026 | 90 | 90 | 500 | 18.00 | — | cpu | 추정: 1위 점수 = 1.0 표 값, 2.0 순위 없음. `--v2-strict-recheck` 포함 |
| challenging_certified_training_2026 | 290 | 280 | 380 | 73.68 | 3/9 | colab_t4 | lost 1건(idx7490, 1.0에서 434.7 s 늦은 sat → timeout; 허용오차 0 · 2.0 명세 탓 아님, 코드 변화 대 실행 간 잡음 미분리) |
| collins_aerospace_benchmark | 60 | 60 | 60 | 100.00 | 1/6 | cpu(attack-only) |  |
| **평균 24개** | 21590 | 21770 | 29120 | **73.55** (11-18 72.12; adaptive_cruise를 1.0 값으로 두면 72.30) | | | median 85.0(11-18 79.4) cpu14 75.59 colab5 77.11 ext4 55.38(추정) attack-only(collins) 100.00 sum_pct 1765.3 — 묶음 값은 `score24_v2.csv`에서 계산 |

- **24개 정규화 평균 72.12 → 73.55 %**(점수 합 21,590 → 21,770/29,120). 이 증가는 개선으로 읽으면 안 된다. +180점 중 +150은 adaptive_cruise의 추정값이고, 그 행을 1.0 값으로 두면 평균은 72.30 %다. 나머지 차이(safenlp +20 · traffic_signs +20 · soundnessbench +10 · cifar100 −10 · challenging −10)는 모두 실행 간 흔들림이나 경계 1건 크기다. 순위를 낸 20개는 모두 1.0과 같다.
- adaptive_cruise는 대회 규약으로 보면 오히려 손해다. 이 PC 기준으로 '우리 unsat · 정답 sat'이 5건(instance_2 · 12 · 18 · 22 · 24)이고 건당 −150점이다. 계산값은 −310점 · 6/6이다(공식 채점 실측이 아니다). 하한 계산의 버그는 아니며, 수단(float32 오차 크기 하한에서 onnxruntime 후보를 더 찾는 단계)은 다음 단락에서 다룬다.
- 2.0 채점 로그에 우리 쪽 오답(`INCORRECT` · `ce_ours_invalid`)은 없고, 우리 반례는 모두 주최 측 2.0 검사기를 통과했다(GPU 88/88, CPU는 `ce_ours_valid` = sat 수). ext 4개는 다른 도구 결과가 없어 이 검사로 '우리 unsat · 정답 sat'을 잡지 못한다.
- GPU 5개 실행에는 `--v2-strict-recheck`가 없다. 지원 표는 다시 만들지 않았고(참가 가능 25/30 그대로) 이 단계에서 연산 변경은 없다.

**float32 실행 반례를 놓친 verified 줄이기(2026-12-04~12-07).** 2.0 대조에서 adaptive_cruise_control_non_linear_2026의 정답 sat 5건(instance_2 · 12 · 18 · 22 · 24)을 우리가 unsat으로 냈다. 하한 계산의 버그가 아니라 실수 모델과 float32 실행의 차이였다. 그래서 verified로 끝내기 직전에 대회가 쓰는 의미(onnxruntime float32)로 반례 후보를 더 찾는 단계를 옵션으로 넣었다(4.4 끝 단락). 먼저 2.0 대조 결과 json만 읽어 같은 꼴을 셌다. CPU 19개 2,416건 가운데 verified 687건이었고, 재검사에서 떨어진 후보가 있는 verified(신호 A)는 그 5건뿐이었다. 그래서 발동 조건을 신호 A 하나로 정했다. 요인 실험에서는 5건이 후보 방법 · 점 수 · seed 135조합 모두에서 falsified였고(탐색 최대 0.039 s), 정답 unsat인 verified 25건의 회귀 표본은 판정이 하나도 바뀌지 않았다. 밤 체인 A(adaptive_cruise 50건, `--ort-search rejected`)에서 unsat 37 → 32 · sat 11 → 16으로, 바뀐 것은 그 5건뿐이었고 "우리 unsat · 정답 sat"는 5 → 0이 되었다. 새 verified와 제한 시간 초과 증가는 없었다. 결정 지점에서 모든 프리셋 항목에 `--ort-search rejected`를 넣기로 했다(코드 기본값은 `off`). 프리셋 반영 뒤 골든 재측정(ee00395)과 게이트 결과는 G1 694 passed · 4 skipped · G2 41/41 · G2c 5/5이고, 골든 차이는 adaptive_cruise instance_2 · instance_12 판정 2건과 `ort_search` 기록 키뿐이다.

같은 밤의 체인 B는 앞 단계가 남긴 단서(대회 프리셋 `*_vnncomp`에 두 옵션을 넣었으나 벤치마크 규모 측정이 없음)를 닫으려고 `*_vnncomp` 프리셋 16개 벤치마크 2,261건을 돌렸다. 두 옵션(`--cex-input strict` · `--v2-strict-recheck`)으로 잃은 것으로 읽히는 건은 없었다. 대신 그 프리셋에 원래 있던 출력 여유(`--sat-margin`, 4.4)가 sat 73건을 unknown 또는 timeout으로 바꾸었다(71건 사유 `shallow_counterexample`). 얻은 판정 · 뒤집힘 · 잘못된 인증은 0이었다. 여유 값을 바꾸는 것은 이 단계 범위 밖이라 그대로 두고 다음 단계로 넘겼다. 채점표에는 그 차이를 병기하기로 했다. 표 6-3l이 그 형식이다.

**표 6-3l. 공식 채점 24개 — 표 6-3k 점수와 출력 여유를 켰을 때의 차이(2026-12-07).** 점수는 표 6-3k(2026-12-04, 2.0) 그대로다. 괄호는 같은 벤치마크를 출력 여유를 켠 `*_vnncomp` 프리셋으로 돌렸을 때의 차이다(실측, 21-4 체인 B, 변형 `21-4B_*`, 같은 채점 환경). `(미측정)`은 `_vnncomp` 짝 프리셋이 없는 3개와 GPU 5개다.

| 벤치마크 | 점수 (여유 켬 차이) | 1위 점수 | % (→ 여유 켬) | 순위/도구 수 (→ 여유 켬) | 주석 |
|---|---:|---:|---:|---|---|
| acasxu_2023 | 1,510 (−30) | 1,860 | 81.18 → 79.57 | 10/14 | lost 3 |
| yolo_2023 | 630 (미측정) | 660 | 95.45 | 4/6 | GPU — 체인 B 대상 아님 |
| cifar100_2024 | 1,070 (미측정) | 1,600 | 66.88 | 6/10 | GPU — 체인 B 대상 아님 |
| metaroom_2023 | 980 (미측정) | 990 | 98.99 | 4/12 | GPU — 체인 B 대상 아님 |
| cora_2024 | 1,460 (0) | 1,520 | 96.05 | 7/13 |  |
| relusplitter_2026 | 530 (0) | 1,200 | 44.17 | 8/11 |  |
| cersyve | 60 (0) | 120 | 50.00 | 7/13 |  |
| sat_relu | 510 (−500) | 1,000 | 51.00 → 1.00 | 7/14 → 12/14 | 기준 sat 50건 전부 unknown(반례 m = 0.0) |
| malbeware | 1,450 (−10) | 1,500 | 96.67 → 96.00 | 8/13 | lost 1 |
| soundnessbench_2026 | 180 (미측정) | 530 | 33.96 | 4/8 | `_vnncomp` 짝 없음 |
| tinyimagenet_2024 | 900 (미측정) | 1,780 | 50.56 | 6/9 | GPU — 체인 B 대상 아님 |
| tllverifybench_2023 | 290 (0) | 320 | 90.62 | 8/13 |  |
| collins_rul_cnn_2022 | 610 (0) | 620 | 98.39 | 8/11 |  |
| linearizenn_2024 | 600 (0) | 600 | 100.00 | 1/13 |  |
| safenlp_2024 | 8,410 (0) | 10,800 | 77.87 | 7/14 |  |
| dist_shift_2023 | 680 (0) | 720 | 94.44 | 7/12 |  |
| cgan2026 | 110 (−30) | 200 | 55.00 → 40.00 | 5/11 → 6/11 | lost 3(shallow 2 · no_abstraction 1) |
| traffic_signs_recognition_2023 | 320 (미측정) | 360 | 88.89 | 2/4 | `_vnncomp` 짝 없음 |
| monotonic_acasxu_2026 | 500 (0) | 500 | 100.00 | — | 추정 % |
| adaptive_cruise_control_non_linear_2026 | 480 (−110) | 500 | 96.00 → 74.00 | — | 추정 %; 차이는 480(g3s) 기준, g3 490 기준이면 −120; `--ort-search` 뒤 틀린 unsat 5 → 0(점수 480 그대로) |
| lsnc_relu | 60 (−40) | 800 | 7.50 → 2.50 | — | 추정 %; lost 4 |
| isomorphic_acasxu_2026 | 90 (미측정) | 500 | 18.00 | — | 추정 %; `_vnncomp` 짝 없음 |
| challenging_certified_training_2026 | 280 (미측정) | 380 | 73.68 | 3/9 | GPU — 체인 B 대상 아님 |
| collins_aerospace_benchmark | 60 (0) | 60 | 100.00 | 1/6 |  |
| **합계 · 평균 24개** | **21,770 (−720 이상)** | 29,120 | **73.55 → 69.63 이하** | | 미측정 8개는 변화 없음으로 놓은 계산값 |

- 괄호는 출력 여유를 켰을 때의 비용만 보여 준다. 체인 B에서 얻은 판정이 0이라 괄호는 전부 0 이하다. 여유의 목적인 "다른 onnxruntime 환경에서 얕은 반례의 부호가 뒤집혀 받는 벌점(−150)의 회피"는 이 측정으로 보이지 않는다. 그래서 이 표만으로 여유를 끄자고 결론 내리지 않는다.
- 미측정 8개를 0으로 놓았으므로 합계 차이는 "−720 이상", 평균은 "69.63 이하"로 적는다(계산값).
- adaptive_cruise는 `--ort-search rejected` 반영 뒤 틀린 unsat 5건이 sat이 된다. 이 PC에는 다른 도구 결과가 없어 틀린 unsat에 벌점이 붙지 않으므로 점수는 480 그대로다(21-4A 480 = 20-g3s 480).
- 지원 표는 다시 만들지 않았다(연산 변경 없음, 참가 가능 25/30 그대로).

**출력 여유의 값 결정(2026-12-07~12-08).** 앞 단계의 체인 B는 대회 프리셋 `*_vnncomp`의 출력 여유(`--sat-margin 1e-4 --sat-margin-scaled`)가 판정 73건 · 720점 이상을 잃게 한다는 것을 보였다. 여유의 목적은 다른 onnxruntime 환경에서 얕은 반례의 부호가 뒤집혀 받는 벌점을 피하는 것이다. 그래서 먼저 그 이득을 쟀다. 얕은 반례 76건(체인 B 71 + 체인 A 5)과 깊은 반례 대조군을 Windows 12조합과 Linux 13조합(onnxruntime 3개 버전 · 스레드 · 그래프 최적화)에서 다시 계산했고, 9,450행에서 뒤집힘은 0이었다(실측 범위). sat_relu 50건은 m이 정확히 0.0이라 δ를 줄여도 살아나지 않는다. 선택지 가운데 (라) "여유 끔, adaptive_cruise만 유지"를 골랐다. adaptive_cruise는 출력 크기 대비 위반 깊이가 작고 앞 단계에서 float32 대 float64 판정이 갈린 벤치마크라서다.

프리셋 반영(69496e6) 뒤 밤 체인에서 체인 B로 판정이 바뀌었던 6개(C1)와 `_vnncomp` 짝이 없던 CPU 3개(C2)를 다시 쟀다. 여유를 끈 5개(sat_relu · lsnc_relu · malbeware · cgan2026 · acasxu_2023)는 g3와 건별 판정이 같았고 체인 B 대비 +610점을 되찾았다. C1 합은 +560점이다. 차이 −50은 adaptive_cruise 한 곳에서 나왔다. 체인 B가 unsat으로 낸 정답 sat 5건을 `--ort-search rejected`가 반례로 찾았지만, 여유가 남아 있어 그 반례가 얕다고 판단되어 unknown이 되었다. 잘못 받던 5 × 10점이 빠진 것이므로 건전성 쪽으로는 개선이다. 그 결과 adaptive_cruise는 정답 sat 16건이 모두 unknown(320점)이다. 여유를 끄고 `--ort-search rejected`만 켠 조합(21-4 체인 A)은 같은 코드에서 480점 · 틀린 unsat 0이었다. 이 벤치마크에서 여유를 계속 둘지는 결정 사항으로 남았다(아래 단락에서 끔). C2 3개는 엄격 재검사를 더해도 g3와 155/155 같았다. 뒤집힘 0, 오답 0이다.

**표 6-3m. 공식 채점 24개 — 표 6-3k 점수와 대회 프리셋(출력 여유 끔, adaptive_cruise만 유지)의 차이(2026-12-08).** 점수는 표 6-3k(2026-12-04, 2.0) 그대로다. 괄호는 이 결정을 반영한 `*_vnncomp` 프리셋(+ `--ort-search rejected`)으로 돌렸을 때의 차이다. 실측은 22-4 체인 C1 6개 · C2 3개이고, 체인 B에서 변화 0이던 10개는 다시 재지 않은 계산값이다.

| 벤치마크 | 점수 (대회 프리셋 차이) | 1위 점수 | % (→ 대회 프리셋) | 순위/도구 수 | 주석 |
|---|---:|---:|---:|---|---|
| acasxu_2023 | 1,510 (0) | 1,860 | 81.18 | 10/14 | 22-4 C1 실측 |
| yolo_2023 | 630 (미측정) | 660 | 95.45 | 4/6 | GPU 미측정 |
| cifar100_2024 | 1,070 (미측정) | 1,600 | 66.88 | 6/10 | GPU 미측정 |
| metaroom_2023 | 980 (미측정) | 990 | 98.99 | 4/12 | GPU 미측정 |
| cora_2024 | 1,460 (0) | 1,520 | 96.05 | 7/13 | 재측정 없음 |
| relusplitter_2026 | 530 (0) | 1,200 | 44.17 | 8/11 | 재측정 없음 |
| cersyve | 60 (0) | 120 | 50.00 | 7/13 | 재측정 없음 |
| sat_relu | 510 (0) | 1,000 | 51.00 | 7/14 | 22-4 C1 실측 |
| malbeware | 1,450 (0) | 1,500 | 96.67 | 8/13 | 22-4 C1 실측 |
| soundnessbench_2026 | 180 (0) | 530 | 33.96 | 4/8 | 22-4 C2 실측(자기 프리셋 + strict 두 옵션) |
| tinyimagenet_2024 | 900 (미측정) | 1,780 | 50.56 | 6/9 | GPU 미측정 |
| tllverifybench_2023 | 290 (0) | 320 | 90.62 | 8/13 | 재측정 없음 |
| collins_rul_cnn_2022 | 610 (0) | 620 | 98.39 | 8/11 | 재측정 없음 |
| linearizenn_2024 | 600 (0) | 600 | 100.00 | 1/13 | 재측정 없음 |
| safenlp_2024 | 8,410 (0) | 10,800 | 77.87 | 7/14 | 재측정 없음 |
| dist_shift_2023 | 680 (0) | 720 | 94.44 | 7/12 | 재측정 없음 |
| cgan2026 | 110 (0) | 200 | 55.00 | 5/11 | 22-4 C1 실측 |
| traffic_signs_recognition_2023 | 320 (0) | 360 | 88.89 | 2/4 | 22-4 C2 실측(자기 프리셋 + strict 두 옵션) |
| monotonic_acasxu_2026 | 500 (0) | 500 | 100.00 | — | 재측정 없음; 추정 % |
| adaptive_cruise_control_non_linear_2026 | 480 (0) | 500 | 96.00 | — | 22-6 C3 실측(여유 끔); 추정 %; 22-4 여유 유지 때는 320(−160, 정답 sat 16건 전부 unknown) |
| lsnc_relu | 60 (0) | 800 | 7.50 | — | 22-4 C1 실측; 추정 % |
| isomorphic_acasxu_2026 | 90 (0) | 500 | 18.00 | — | 22-4 C2 실측(자기 프리셋 + strict 두 옵션); 추정 % |
| challenging_certified_training_2026 | 280 (미측정) | 380 | 73.68 | 3/9 | GPU 미측정 |
| collins_aerospace_benchmark | 60 (0) | 60 | 100.00 | 1/6 | 재측정 없음 |
| **합계 · 평균 24개** | **21,770 (0)** | 29,120 | **73.55 → 73.55** | | 계산값(재측정 없음 10개 · GPU 5개는 2.0 표 값). 22-4 초안(adaptive 여유 유지) 21,610 · 72.22 · 여유 켬 표(6-3l) 21,050 · 69.63 |

- 실측과 계산값을 섞은 표다. 체인 B에서 변화 0이던 10개(괄호 0)는 새 프리셋이 체인 B 대비 여유만 뺀 것이라 다시 재지 않았고, GPU 5개는 측정하지 않았다.
- 제출 경로 `scripts/run_instance.sh`는 category 이름으로 프리셋을 고르고 `_vnncomp` 접미를 붙이지 않는다(`scripts/_common.sh:19`). 그래서 대회 프리셋의 값이 제출 경로에 그대로 반영되는지는 아직 정하지 않았다(7.1).
- 지원 표는 다시 만들지 않았다(연산 · `src/` 변경 없음).

**adaptive_cruise도 여유를 끔(2026-12-08).** 22-4에서 여유를 남긴 adaptive_cruise는 정답 sat 16건을 모두 unknown으로 냈다(320점). 여유가 막는 위험(다른 환경의 뒤집힘)은 22-2에서 한 건도 보이지 않았다. 그래서 이 벤치마크도 여유를 끄기로 했다. 전용 프리셋 항목을 지웠고, 이제 출력 여유를 가진 프리셋 항목은 없다. 같은 날 대회 프리셋(`default_vnncomp`)으로 50건을 다시 쟀다. unsat 32 · sat 16 · timeout 2로 21-4 체인 A와 50건 모두 같았고 480점이었다. 틀린 unsat은 0이다. 24개 합계는 21,770, 평균은 73.55 %로 2026-12-04 2.0 표와 같은 값이 되었다(계산값). 게이트는 G1 694 passed · G2 41/41 · G2c 5/5였다.

overshoot에서 얻은 교훈은 두 가지다. (1) cifar100의 강제 timeout 14건은 초과 중앙이 26.5 s다. 이 정도는 작은 조정으로 줄지 않고, domain당 backward를 크게 줄이는 F9b(혼합 정밀도)가 필요하다. (2) tinyimagenet의 강제 timeout 14건은 초과가 ≈ 1 s(0.2~1.1 s)다. 자식 batch가 4~5 %만 빨라져도 unsat 13건(130점)을 되찾는다(기대). 2026-10-23 단계의 결말은 다음과 같다. (2)는 F9b + attack 2단계 재실행에서 강제 timeout 14 → 0이 되었다(실측). 대신 F9b로 batch가 커지자 overshoot가 다시 커졌고(중앙 20.8 s), 그 원인인 "batch 경계에서만 예산 검사"를 F9b-4·F9b-5가 batch 안까지 deadline을 전달해 고쳤다. (1) cifar100은 캘리브레이션 1건에서 domain당 6.6배가 빨라졌지만 200개 재실행은 그때 하지 않았다. 이 재실행은 2026-11-04에 했고, 강제 timeout은 0이었다(6.2.3 표 6-3f).

**deadline 전달로 overshoot 제거(2026-11).** F9b-4·F9b-5는 `bound_batch` 안까지 deadline을 전달했다. 그러나 층별 tightening(`prepare`/`CrownAbstraction.intermediate`)과 InputBisect 자식의 `prepare`는 여전히 deadline을 몰랐다. cgan 64 px 망은 domain 하나의 자식 tightening이 ≈ 165 s라, timeout 행이 제한을 260~307 s 넘겼다. 16-2는 deadline을 이 두 곳까지 전달했다. 중단 지점은 층 경계가 아니라 행 배치(512행 × 2) 경계다. 층 하나가 수십 s라 층 경계만으로는 overshoot가 남기 때문이다. 처리한 행은 교집합 결과를, 처리하지 못한 행과 뒤 층은 IBP 값을 그대로 두므로 건전하다(`test_prepare_deadline_sound`). 스위치는 F9b-5의 `deadline_cut`을 함께 쓰고, 기본 켬이다(새 옵션 없음). 결과는 cgan 64 px 3건 RUNTIME 900.11 · 900.38 · 900.78 s다(종전 1,179 · 1,185 · 1,160 s). 같은 묶음에서 두 가지를 더 넣었다. (1) `_run_one` 예외 행의 PREPARE_RUNTIME을 0으로 적는다. (2) VERIFIED를 내기 직전에 뿌리 공격 최선점과 BaB 조각 후보점의 전역 최선점을 onnxruntime float32로 다시 평가하고, 위반이면 falsified로 바꾼다(반례 우선 recheck). 계기는 ext 갈래 adaptive_cruise의 float32 경계 반례였다. deadline에 닿지 않는 경로는 비트 동일이다(G1: 전체 테스트 507 passed · ACAS 186/186 판정 동일 · TinyYOLO prop_000375 L_root 비트 동일; GPU TinyYOLO 72/72 판정 동일). 반례 우선 recheck는 실측(ACAS·TinyYOLO·cgan)에서 한 번도 발동하지 않았다. 점수 영향은 0이다(초과 행은 원래 0점 timeout). 그러나 "예산은 코드가 지킨다"는 원칙이 이것으로 cgan에서도 지켜진다. cgan unsat 9건 자체는 여전히 bound 세기 문제다(L_root −233 ~ −4,785).

**병목 구조와 지렛대의 결말.** 순서 7(2026-09-30)에서 TinyYOLO의 시간 구조를 잰 뒤 판정 수를 올릴 지렛대 일곱 개를 기대(추정)와 함께 적었다. 표 6-4는 그 기대가 실측에서 어떻게 끝났는지다.

**표 6-4. 지렛대 후보와 결과(기대 = 2026-09-30 추정, 결과 = 실측).**

| 지렛대 | 기대 | 결과 | 상태 |
|---|---|---|---|
| ① domain 수 늘리기(β 적응, 배치) | domain 2~3배 → 3~5건 | GPU로 domain 3배에도 +1(36 → 37); β 10·40도 판정 불변(E1); batching(K 32)으로 TinyYOLO 72개 53 → 55; K 포화 원인 = domain 하한 backward가 float64; F9b(탐색 float32 · 최종 평가 float64)로 T4 domain당 2.4배(TinyYOLO)·6.6배(cifar100 large), TinyYOLO 55 → 56 | 채택; F9b 채택·`@cuda` 프리셋 반영 |
| ② 조각별 부분 재조이기 | 22건 안팎에 필요 | 재조일 행 0 — 분할 99.8 %가 마지막 층(8d) | 기각 |
| ③ L_root 올리기(중간 구간 α) | root verified 27 → ? | GPU 37 → 53, root 증명 46; CPU는 712 s 이상 | 옵션(GPU 실행 인자) |
| ④ 조이기 고정비 절감 | 10~20 s | 앞 층 IBP 대체는 L_root 붕괴(7b); GPU에서 4.3배 | 층 생략 기각 |
| ⑤ GPU | domain당 몇 배 | 조이기 111 → 25.5 s, domain 1.22 → 0.41 s(TinyYOLO); ACAS는 GPU가 1.7배 느림 | `--device` 채택 |
| ⑥ 조노토프 중간 구간 | 96 s → 수십 s | 15~17 s, 그러나 L_root 수천 배 손실·6.5 GB | 기각 |
| ⑦ 입력 분할(ACAS) | prop_1 등 | 49 → 119 | 채택 |

결국 "β를 더 돌려도, 공격을 바꿔도, 층을 바꿔 쪼개도 안 늘고, **bound 자체를 세게 만들어야** 는다"로 수렴했고, 그 bound 세기도 **활성 분할 쪽에서만** 판정으로 이어졌다.

**공격 비교(E2).** 벤치마크 10개의 정답 sat 341건 + 정답 unsat 200 표본에 공격 3종을 10 s씩 돌렸다(1,623회, 3,606 s). 발견은 APGD 298 ≥ PGD 283 ≥ FGSM 271이고 10개 모두에서 APGD ≥ PGD ≥ FGSM이었다. 차이는 표본 시작점이 바로 반례를 못 찾아 경사 단계가 필요한 벤치마크(sat_relu 35 vs 22·21, relusplitter 24 vs 18, cora 126/125/121, metaroom 6 vs 5)에서만 났다. 표본 단계에서 끝나는 ACAS·cersyve·tllverifybench·collins에서는 세 공격이 완전히 같다(ACAS 43/47은 6d부터 표본 단계에서 나옴). 프리셋 APGD([Croce·Hein 2020](https://arxiv.org/abs/2003.01690))를 유지한다.

**공격 보폭이 float 해상도보다 결정적(2026-11).** soundnessbench 숨은 반례 46건에서 처음 세운 가설은 둘이었다. (1) 국소 탐색 예산이 모자라다. (2) 남은 거리 10⁻⁴~10⁻³은 float32 입력 해상도의 벽이다(1단계에서 국소 탐색 27/46이 `h_underflow`로 멈춤). 실측에서는 둘 다 부차적이었다. 국소 탐색 예산 ×20은 sat 0 → 1, 표본 5만은 효과 0이었다. float64 국소 탐색·hybrid(float32로 내려가다 멈추면 float64로 마무리)·시작점 3개·정체 종료(stall:8)는 모두 ±1건(seed 잡음 수준)이었다. hybrid의 float64 마무리는 호출돼도 U를 거의 움직이지 않았다(예: 4.6058×10⁻³ → 4.6056×10⁻³). 반면 공격 단계의 보폭을 APGD에서 Adam(`adam:0.25,0.99`)으로 바꾸자 공격 U 중앙이 5.4×10⁻² → 7.6×10⁻⁴로 내려가고 sat이 0 → 4가 되었다(표 6-3g). 그래서 float32 해상도 가설은 기각했다. BNN(traffic_signs)에서 본 "APGD의 보폭 반감이 계단 지형에서 보폭을 죽인다"와 같은 꼴이 ReLU 망의 좁은 가장자리 띠에서도 나타난 것이다. 다만 Adam을 그대로 기본값으로 쓸 수는 없다. G4 조건은 CPU 12 벤치마크의 종전 sat 991건 손실 0 ∧ 시간 ≤ 종전 × 1.2 ∧ ACAS 186 판정 동일이다. Adam 단독은 safenlp 1건(APGD가 8스텝에 m −0.004로 찾는 얕은 반례)을 잃고 sat_relu 시간이 3.21배라 불합격이었다. APGD 첫 재시작 뒤 Adam과 교대하는 mix 보폭(cand2: `--attack-step mix:0.25,0.99 --local-search-frac 0.5 --local-search-dtype hybrid --local-search-stop stall:8`)은 sat 991/991 · 시간 비 1.01(0.94~1.06) · ACAS 186/186 판정 동일 · 시간 비 1.002로 통과했다. 그래서 공격 설정은 벤치마크마다 다르게 두는 쪽으로 제안되었다. `default`에는 cand2, soundnessbench에는 Adam 단독 계열 N2다. 둘 다 2026-11-05에 승인·적용되었다(55d1415). cand2는 soundnessbench에서 sat 2로, N2(5)보다 3건 적다(G4 안전성과의 교환). 새 항목으로 soundnessbench 전체 60건을 다시 돌리자(16-5 sb60, 150 s) sat 3 · unsat 14 · 오답 0으로 140 → **170점**(32.08 %, 4/8)이 되었다. 다만 sb46 N2 seed 0의 sat 5건 중 2건(006·042)은 같은 설정·같은 seed에서도 재현되지 않았다. 공격 단계의 시간 예산형 비결정(±2건)이고, 후속 과제다(7.1).

**β 반복 수(E1).** TinyYOLO 6건 × 300 s에서 β 10은 판정 1/6(기준 β 20과 동률, 열린 최소 L |Δ| < 0.02), β 40은 0/6(000221을 잃음, domain 수 ≈ 절반)이었다. 분할이 마지막 층에 몰려 β가 조일 여지가 작고 domain당 비용이 β에 거의 비례해, **domain 처리량이 결과를 지배**한다(추정).

**GPU의 건전성(F8).** GPU L_root는 TinyYOLO 72/72에서 CPU보다 낮았다(|ΔL| ≤ 1.98×10⁻³, 보수적 방향). F8은 CUDA에서 건전성 테스트 3종을 통과시키고(`test_sound_grid` 3,600회 위반 0) 층별 CPU/CUDA 차이를 쟀다. 좁아진 쪽(부족분)은 pad의 최대 0.198(층 2)이었고 뒤 층에서는 CUDA 구간이 오히려 넓었다. ACAS(Gemm)에서는 GPU 하한이 오히려 높아(Δ +9.7×10⁻⁷ · +4.8×10⁻⁶) "GPU 하한은 늘 낮다"는 Conv 망에서만 성립한다. 판단 기준(부족분/pad 0.1~1)에 따라 CUDA 전용 pad 2×10⁻⁵를 두었다. 한계: 측정은 T4(TF32 없음) 1건이고, 중간 α를 켠 경로의 비율은 이 측정에 없다(별도 측정 항목, 7.2 (ii)).

**auto_LiRPA 오라클(E-L1).** 같은 문제·같은 중간 구간에서 두 엔진은 float32 반올림 수준으로 일치했고(6.1), **α 최적화에는 우열이 없었다** — 매칭 예산(20회 · lr 0.1)에서 우리 쪽이 root 8/8 · 열린 domain 110/115에서 높았고, auto_LiRPA로만 닫히는 domain은 0개였다. 반면 auto_LiRPA가 중간 구간까지 α를 최적화하면 ACAS root L이 2~4배 좋아졌다(prop_3 −0.242 vs 우리 α20 −1.10, 비용 ≈ 150배) — 이것이 F10-α의 설계 입력이었다. 시간은 ACAS 크기에서 auto_LiRPA가 domain당 4~10배(α 없음) · 11~15배(α20) · 28~56배(기본 설정) 느렸고 TinyYOLO α 경로는 7.8 GiB 장치에서 OOM이었다. 그래서 오라클로만 유지하고 정식 옵션 승격은 보류했다(채택).

**후보점 검사 vs 조각별 공격.** 하위 조각마다 경사 공격을 독립 재시작하던 방식은 중복이었다. 활성 분할에서는 같은 시작점·같은 난수열로 같은 궤적을 207회 반복했고, 입력 분할에서도 하위 공격의 최선 U가 root 공격을 넘은 적이 없었다(186개 중 하위 조각에서 반례를 찾은 적 0). 하위 공격이 timeout 인스턴스 시간의 92 %(6b) → 35 %(7a)를 차지하던 것을 후보점 검사로 바꾸자 4.4 %가 되었다. "하한이 지목한 점이 독립 재시작보다 정보가 많다"는 관찰이 남지만, 꼭짓점 검사 자체는 α,β-CROWN `get_primal_upper_bound`(기본 꺼짐)와 [BaB-Attack(Zhang 외, ICML 2022)](https://proceedings.mlr.press/v162/zhang22ae.html)에 선행이 있어 기여가 아니라 구성 선택으로 기록했다(2026-10-08 정정).

**입력 분할 vs 활성 분할.** 같은 기법이 분할 방식에 따라 정반대로 작동한다는 것이 가장 일관된 교훈이다. (1) 입력 차원이 작으면(≤ 16, `AUTO_INPUT_DIM`) 입력 분할, 크면 활성 분할이 맞다([Bunel 외, JMLR 2020](https://jmlr.org/papers/v21/19-468.html); ReluVal [Wang 외 2018](https://arxiv.org/abs/1804.10829)). (2) root 중간 구간의 개선(8h 뿌리 α, F10-α)은 활성 분할에서는 모든 domain이 상속해 판정으로 이어지고, 입력 분할에서는 자식이 `prepare`를 다시 하므로 사라진다. (3) 입력 분할(ACAS)은 domain당 13~19 ms의 처리량 영역이라 domain당 비용을 늘리는 것(잎 판정 2 s, 자식 α 65 ms, 전체 α)은 모두 손해였고, GPU 커널 지연도 손해였다(0.032 vs 0.019 s/domain). (4) 활성 분할(TinyYOLO)에서는 분할의 99.5 %가 마지막 ReLU 층이고, BaBSR 계열 점수의 이 편중은 현행 비용 구조에서 수치로 정당했다(9c). 같은 편중 때문에 `all_above` 재조이기도 tinyimagenet에서 재조일 행이 0이었다(6.2.4). (5) 실질 차원 문턱 16은 A/B로 확인했다. collins_rul·metaroom의 실질 ≤ 16차원 인스턴스 20건 × {activation, input}에서 판정이 전부 같았다(unsat 19 · timeout 1). 19건은 root에서 닫혀 split이 호출되지 않았다. 갈린 1건(collins, 실질 16차원, 1,200 s)은 둘 다 timeout이었지만 input split의 L_min_open이 −1.672로 activation(−8.108)보다 앞섰다. 그래서 현행 규칙을 유지했다(증거 1건이라 약하다).

**F5 반례 margin δ의 결말.** recheck를 통과했어도 m이 플랫폼 간 반올림 차이 규모인 **얕은 반례(shallow counterexample)**는 대회 모드에서 sat으로 내지 않고 탐색을 계속하며, 끝까지 깊은 반례가 없으면 unknown(`shallow_counterexample`)으로 둔다. `*_vnncomp` 프리셋 δ = 10⁻⁴(scaled)가 채택되었다. ACAS sat 45개 중 정적 상한 4건, 확인 실행에서 실제 unknown은 2건(4.4 %)이었고, 이것으로 −150점 위험 2건을 없앴다. 남은 비용(얕은 점에서 같은 점을 반복 기록하며 timeout까지 도는 것)은 검토 이슈 (w)다.

### 6.4 채택·기각 결정 요약표

**표 6-5. 아이디어별 가설·실측·판정.** 판정: 채택 = 기본값 · 옵션 = 코드에 남기되 기본 꺼짐 · 기각 = 옵션도 의미 없음 또는 설정 확정으로 닫음.

| 아이디어 | 가설 | 실측 | 판정 |
|---|---|---|---|
| float32 조이기 + pad 10⁻⁵·(1+\|b\|) | 4배 빠르고 건전성 유지 | 110.9 s(float64 443.2 s), 부족분 최대 pad의 2.6 % | 채택 |
| 중간 구간 기본 `inter=crown` | IBP보다 판정 손실 없이 조임 | ACAS 9개 판정 동일, 조이기 ≤ 8 ms | 채택 |
| 표본 2만 점 시작점 | 경사 공격이 놓치는 반례를 표본이 찾음 | ACAS 일치 42 → 49 | 채택 |
| 하위 조각 공격 축소(0.05 s · patience 1) | 처리량 증가, 판정 손실 없음 | 186 판정 불변, 공격 비중 64 → 35 % | 채택 |
| 조이기 앞 층 생략(S1·S2·S12) | 손실 10 % 이내로 시간 절약 | L_root −658 ~ −2,071 | 기각(설정 F) |
| 입력 분할 `InputBisect` | 저차원 입력은 상자 분할이 맞음 | 49 → 119, 잃은 0 | 채택 |
| 후보점 검사(k = 0) | 하한 꼭짓점이 반례 후보 | 119 → 128, 처리량 4배 | 채택 |
| 뿌리 α(ACAS) | L_root 상승 → 판정 증가 | 128 = 128(잃 1 · 얻 1) | 옵션 |
| 조노토프 중간 구간(fold) | 고정비 절감 | 시간 1/6, L_root 수천 배 손실 | 옵션(미채택) |
| 조각별 부분 재조이기 | 조각당 이득 증가 | 재조일 행 0(마지막 층 99.8 %) | 옵션(미채택) |
| 중간 층 강제 분할(층 3·4) | 재조이기 자리를 만듦 | 0/6(기준 1/6), ΔL 1/40 | 기각(점수 규칙 유지) |
| 잎 정확 판정(MILP/Z3) | 작은 조각을 정확히 닫음 | 128 → 104 | 옵션(미채택) |
| 후보 확장(rows·upper) | 반례 추가 발견 | 발견 0, 처리량 −8.2 % | 옵션(미채택) |
| 국소 탐색(local search) | 얕은 반례 발견 | 1_3 prop_2 발견, 비용 2.2 % | 채택 |
| `--device`(GPU) | 조이기·domain 가속 | TinyYOLO 4.3배·3.0배, 36 → 37 | 채택(옵션 축) |
| CUDA 전용 pad 2×10⁻⁵ | CUDA 오차를 덮음 | 부족분/pad 최대 0.198 | 채택 |
| 구조·선형 연산 8종(F1) | 참가 벤치마크 확대 | 지원 11 → 18종, 참가 12 → 15/30, 4,320회 위반 0 | 채택 |
| attack-first(F4) | sat 인스턴스의 조이기 생략 | 12/12 비트 동일, ACAS 절약 ≈ 0, Conv 미실측 | 채택 |
| 반례 margin δ(F5) | −150 위험 제거 | 2건 unknown 처리 | 채택(대회 프리셋) |
| auto_LiRPA 정식 엔진 승격 | 가속·연산 확장 | 일치하나 4~35배 느림, TinyYOLO OOM | 오라클 유지 |
| β 10 / 40 | 반복 수 조정으로 판정 증가 | 1/6 · 0/6(기준 1/6) | 기각(β 20 유지) |
| FGSM·PGD → APGD | 공격 선택 | APGD 298 ≥ 283 ≥ 271 | APGD 유지 |
| 중간 구간 α(F10-α) | root L 상승 | ACAS 판정 불변 · TinyYOLO GPU 37 → 53 | 옵션(GPU 실행 인자) |
| 입력 분할 자식 α(F11) | prop_1 자식 조임 | 문턱에서 호출 0회 · 항상 켜면 128 → 126 | 옵션 |
| Sign STE 폭 clip-ibp(BNN, T1) | 항등 STE의 엉터리 방향을 뒤집힐 수 있는 유닛만으로 | identity 0/68 → clip-ibp·Adam 8/17(60 s); 480 s sat 19 → 28 | 채택(traffic_signs 프리셋 항목만) |
| Adam 보폭 ε/4·0.99(BNN, T1) | APGD 반감이 계단 지형에서 보폭을 죽임 | 넓은 STE에서만 이득(clip-ibp apgd 6 vs adam 13), clip:5에서는 손해 | 채택(traffic_signs 프리셋 항목만) |
| 꼭짓점 출발점 vertex(BNN, T1) | 반례는 꼭짓점 꼴 | 21 vs sample 24 | 옵션(미채택) |
| 정수 격자 flip 탐색 T2(BNN) | 경사가 멈춘 곳에서 이산 탐색 | 남은 8건 중 +3(전부 격자 단계), 기존 sat 28/28 유지 | 채택(traffic_signs 프리셋 항목만) |
| 중간 α 반복 20 | 반복을 늘리면 거의 닫힌 건이 닫힘 | 5건 L_min_open 평균 +0.093(닫힘 0); 200건 unsat tinyimagenet 47 → 53 · cifar100 71 → 75, 공식 900 · 1080, 대상 53 · 68건 닫힘 0 | **채택(`@cuda` 3항목 프리셋 값: tinyimagenet·yolo 5 → 20, cifar100 두 인자 추가)**; R4 ia40은 ia20과 판정 200/200 동일·조이기 5.2 → 8.9 s → 반복 40 기각(20에서 포화) |
| β 반복 40 | β를 더 돌리면 domain 하한 상승 | domain 18 → 9(반감), ΔL −0.061; 중간 α 20과 함께면 그 이득의 절반을 깎음 | 기각 |
| `all_above` 재조이기 | split 뒤 위 층을 다시 조임 | 호출 108·126회, 재조인 행 0(split이 전부 마지막 ReLU 층) | 기각(이 망에서 구조상 무효) |
| deadline 전달(층별 tightening·InputBisect 자식) | 예산 끝을 코드가 지킴 | cgan 64 px overshoot 260~285 s → 0.11~0.78 s; 미도달 경로 비트 동일 | 채택(기본 켬, `deadline_cut` 공유) |
| 반례 우선 recheck(뿌리 + BaB 조각 후보점) | float32 경계 반례를 verified로 내지 않음 | 실측 발동 0(ACAS·TinyYOLO·cgan), 비트 동일 | 채택(항상 켬) |
| 국소 탐색 float64 / hybrid | 남은 거리는 float32 해상도의 벽 | S1 4 · M2 3 · M3 4 vs B 4(±1), U 거의 불변 | 옵션(미채택); 가설 기각 |
| 국소 탐색 stall · starts | 정체 종료·여러 시작점으로 다양성 확보 | ±1건(잡음 수준) | 옵션(stall:8은 `default` 후보, starts 3은 N2에 포함) |
| Adam · mix 보폭(ReLU 망) | APGD plateau를 Adam이 뚫음 | soundnessbench 0 → 4; Adam 단독 G4 불합격(손실 1 · sat_relu 3.21×), mix(cand2) G4 통과(991/991 · 1.01) | `default` 프리셋 추가 제안(cand2 4개 인자) |
| soundnessbench 전용 프리셋 항목(N2) | 가장자리 띠 반례에는 Adam 단독 + 국소 탐색 예산 전부 | sat 5(seed 0) · 4(seed 1), 두 seed 모두 B + 1 | **항목 추가(채택)**; 전체 60건 재실행 sat 3 · 170점(±2건 비결정) |
| bound-guided attack S1~S5(진단만) | L이 낮은 조각을 먼저 공격하면 반례가 더 나옴 | 놓친 sat 56/2,752(2.0 %) 중 닿을 수 있는 건 5(0.2 %); BaB 안 발견 2건; 공격 시간 중앙 8.6 % | 보류(착수 근거 약함, 구현 0) |
| split auto 실질 차원 문턱 16(A/B) | 문턱 근처에서는 activation split이 나을 수도 | 20건 판정 동일, 갈린 1건 input 우세(L_min_open −1.67 vs −8.11) | 닫힘(현행 유지) |

---

## 7. 향후 과제

### 7.1 단기 과제

본문(6절)과 7.2의 상태 표기에서 아직 열려 있는(열림·대기·보류·후속) 기술 과제만 모은다. 기대 효과는 모두 추정이다.

- **bound 세기** — tinyimagenet_2024 53건 · cifar100_2024 68건의 "거의 닫힌" timeout(L_min_open > −0.5)은 중간 α 반복 20으로도 닫히지 않았고 40은 포화였다. "split 층 이하" 범위 재조이기(가설) · batching 재검토 등 다음 수단이 필요하다.
- **cgan2026 unsat 9건** — L_root −233 ~ −4,785로 느슨하다(overshoot는 deadline 전달로 해소). 최대 회수 여지 +90점.
- **dist_shift_2023 timeout 4건** — 접점 α·중간 α 진단으로 닫힘 0, 0까지 남은 거리 0.21~4.34. 닫히면 +40점(1위 동점).
- **soundnessbench_2026 숨은 반례 잔여 41건** — U 10⁻⁴~10⁻³의 국소 최적. bound-guided 방향 · 입력 split 뒤 공격이 후보다. 공격 단계의 시간 예산형 비결정(±2건)도 재시작 수·예산 배분·결정적 종료 규칙으로 줄일 과제다.
- **traffic_signs_recognition_2023 망 48 잔여** — seed 4회 모두 unknown 2건 + 격자 흔들림 3건. 2화소 동시 이동 · Square · 예산 ×2 등이 후보다(+50점 상한).
- **bound-guided attack S1~S5** — 진단에서 이득 상한이 작아(놓친 sat 56 중 닿을 수 있는 5건) 착수는 보류 중이다.
- **`AttackConfig` 예약 키** `loss` · `fallback_on_zero_grad` — 지금은 값 검사만 한다(손실 선택 · 기울기 0 후퇴 구현은 미착수).
- **이월된 성능 항목** — D2 최종 평가 시간 예약 · `tinyimagenet_2024@cuda` K 32 → 16 · F10-R `all_above` 재조이기 · F12 split 점수/FSB/큐 정책 · F7 공격 강화.
- **쌍선형·다중 망 bound** — lsnc_relu(고정 McCormick으로 정답 unsat 68건 미해결)의 쌍선형 bound 세기, isomorphic_acasxu_2026의 두 망 공동 완화는 후속 과제다.
- **vggnet16_2022** — 연산은 모두 지원되지만 CROWN 조이기가 제한 시간 안에 30층 중 19층에서 끊겨 실행을 보류했다.
- **제출 경로의 대회 프리셋** — `scripts/run_instance.sh`는 category 이름으로 프리셋을 고르고 `_vnncomp` 접미를 붙이지 않으므로, 대회 프리셋 값이 제출 경로에 그대로 반영되는지 정해야 한다.
- **해석적 오차 상계 F15** — 경험적 pad를 대체할 상계는 미착수다(7.2 (s)).

### 7.2 검토 이슈 목록

프로토타입(5단계) 밖의 과제와 구현 중 생긴 검토 이슈를 한 표로 모은다. 상태(작성 시점 기준): 완료 · 진행 · 열림 · 보류.

| 번호 | 이슈 | 상태 | 한 줄 |
|---|---|---|---|
| (a) | IVAN 재사용·재정렬(ACAS 원본 → int8) | 열림(6단계) | 명세 트리를 시작 트리로; 훅 `init_tree`만 있음(R-15) |
| (b) | 충돌 절 재사용(δmax 이분 탐색) | 열림(6단계) | Elsaleh 외(FMCAD 2026) 정제 단조성; 훅 `Problem.refines` |
| (c) | β = 0 리터럴 제거로 절 최소화 | 열림(6단계) | (b)의 보조 |
| (d) | 곱 그래프 생성기 `model/compose.py` + 동등성·단조성 카탈로그 | 보류(현재 범위 밖) | R-11 일반형의 다중 망 환원 |
| (e) | 차분 추상화 | 열림(6단계) | 두 망 차이의 직접 경계 |
| (f) | 인증서 체커(엔진과 독립) | 보류(현재 범위 밖) | R-05; 지금은 재실행 패키지까지 |
| (g) | LeakyRelu·MaxPool·Sigmoid·Resize·BN | 부분 | BN 완료(F1), **Sigmoid/Tanh 완료(F2)**, MaxPool·Resize 완화 금지 유지(MaxPool·Sign·Softmax·Upsample은 forward만, attack-only), LeakyRelu 후보(그 뒤 LeakyRelu·MaxPool은 ReLU 재작성으로 지원, 4.7) |
| (h) | GPU 배치 | 진행(F9) | 6.3 표 6-4 ① |
| (i) | 24029-2 어휘 매핑·보고서 생성 | 열림 | R-05·R-07·R-09 |
| (j) | 팀 공유 API 서버 | 대기 | 무료 호스팅 후보 |
| (k) | Transformer 지원 | 보류 | 7.3의 착수 조건 |
| (l) | 설명 지표 자체 구현 | 보류(외부 도구 위임) | 사용 사례가 생긴 뒤 |
| (m) | 혼합 분할 규칙(입력 vs 활성) | 보류 | 벤치마크별 `--split` 설정으로 분류. 실질 차원 규칙이 collins·metaroom을 input으로 바꿈 → A/B(6.3 (5)) |
| (m′) | 활성 분할 안의 층 선택 | 완료(9c 기각) | 점수 규칙 현행 유지 |
| (n) | 후보점 검사 선행 확인 | 완료 | α,β-CROWN `get_primal_upper_bound` 존재(2026-10-08) |
| (o) | 장치가 모듈 전역 | 열림(6단계) | 실행 문맥 `Context` 객체로 |
| (p) | 입력 분할 자식 α 정책 | 완료 → (ee) | F11로 측정, 옵션 |
| (q) | 테스트 벤치마크 연도 2026 | 완료 |, 기대값 prop_000221 |
| F14 | auto_LiRPA 엔진 | 완료 | 오라클 유지·승격 보류, 재검토 조건 3개 |
| (r) | 대회 모드 반례 margin δ | 완료 | δ = 10⁻⁴ scaled; 플랫폼 간 m 차이는 선택 항목 |
| (s) | 해석적 오차 상계 F15 | 열림(미착수) | Higham γₙ; NN 검증기의 공개 사용 사례는 미확인, ERAN·[GPUPoly](https://arxiv.org/abs/2007.10868)는 directed rounding 계열 |
| (t) | chain script 운영 규칙 | 완료 | 5.5 측정 체인 규칙 |
| (u) | 적재기 견고성(KeyError) | 열림 | 지원 밖 op는 예외가 아니라 `unsupported_op`로 |
| (v) | `bab(**locals())` 재호출 꼴 | 열림 | 명시 인자로 정리 |
| (w) | δ > 0일 때 공격 정지 U ≤ −δ_eff | 열림 | 얕은 점 반복 기록 비용 제거 |
| (x) | conftest "cuda면 비기준 플랫폼" | 진행 | OS만 보는 판별 보완 |
| (y) | 폐루프 Lyapunov 첫 테스트(pendulum) | 보류(9-B 이후) | 7.5 |
| (z) | domain별 DeepZ 재조이기 | 열림 | 정밀도 상한은 CROWN, 이득은 비용뿐([Salman 외 2019](https://arxiv.org/abs/1902.08722)) |
| (aa) | TF32 | 진행 | 지금까지 GPU 결과는 전부 T4라 영향 없음 |
| (bb) | BaB-Attack식 공격 정보 활용 | 열림(다음 할 일) | 아래 하위 항목 |
| (cc) | 일반 제약 묶음 인터페이스 (H, G, Q, d) | 열림(형식만) | [GCP-CROWN 정리 3.1](https://arxiv.org/abs/2208.05740); 외부 cut은 유효성 검사 요구 |
| (dd) | BICCOS | 보류(9-B 이후) | [Zhou 외, NeurIPS 2024](https://arxiv.org/abs/2501.00200); 외부 솔버 없는 cut |
| (ee) | F11 문턱 재정의 | 진행(선택 항목) | 절대값 문턱은 min-L-first에서 불발; 깊이 하한·뒤 층만 등 |
| (ff) | 중간 α 층 선택 규칙 | 열림 | 비용은 앞 층(65 %), 이득은 뒤 층 |
| (gg) | 자식 α × 큐 정책 | 열림(F12) | 강화 문턱과 큐 정렬을 함께 설계 |
| (hh) | device별 프리셋 정식화 | 진행 | `presets_to_opts(category, device)` |
| (ii) | 중간 α 경로의 CUDA pad 비율 | 진행 | 0.198은 α 끈 경로 값 |
| (jj) | root L > 0이면 attack 생략(F4 조건부 예외) | 완료(attack 2단계로 흡수) | metaroom unsat 90건이 root에서 끝나는데 attack 16 s; 판정 불변·시간만 절감 → stage1 0.2에서 RUNTIME 중앙 17.6 → 5.4 s, `@cuda` 프리셋 |
| (kk) | 대회 모드 시간 예산 — 배치 경계 검사의 overshoot | 부분 완료 | cifar100 초과 중앙 26.5 s, tinyimagenet 0.2~1.1 s → F9b-4 `bound_batch` deadline + F9b-5 최종 평가 chunk 사이 deadline; D2 시간 예약은 미착수(7.1) |
| (ll) | D4 deadline 근처 batch 크기 상한(남은 시간 ÷ domain당 추정 시간으로 batch를 줄임) | 보류 | 탐색 순서가 바뀌어 비트 동일이 깨지고, 어차피 timeout인 인스턴스의 탐색량만 줄며, D1이 같은 overshoot를 열린 domain으로 끊음 |
| (mm) | deadline skip 뒤 종료의 원인 코드 | 보류(결정: 그대로) | `Budget.deadline`을 예산과 다르게 둔 경우(시험 monkeypatch만) UNKNOWN·`max_domains`로 남음; 운영 경로는 deadline = 예산 끝이라 TIMEOUT/`timeout` → 별도 원인 코드를 두지 않음 |
| (nn) | 층별 tightening·InputBisect 자식 `prepare`에 deadline 전달 | 열림 | cgan 64 px overshoot 260~307 s — deadline이 `bound`·`bound_batch`에만 있음; 층 경계에서 중단하고 남은 층은 IBP(건전) |
| (oo) | BNN 공격 손잡이(이산 국소 탐색·STE 변형·시작점 분포·seed) | 완료 | traffic_signs 놓친 17건 U 6~776 정체 — 예산이 아니라 공격 방식 문제 → clip-ibp STE + Adam(T1) + 정수 격자 flip(T2)으로 sat 19 → 31, 310/360; 꼭짓점 출발점은 미채택(옵션). 남은 ts 48 5건은 후속(7.1) |
| (pp) | attack-only patience | 기각 제안(미결정) | 전체 예산 정책이 unknown 26 × 480 s(wall의 97 %)를 씀 → 이력(`payload.attack.history`) 실측: 연속 무개선 patience 20이면 sat 5건·200이면 1건을 마지막 개선 전에 끊음, unknown 14건의 무개선 꼬리 99/222/384는 끊어도 얻는 것이 없음 → ATTACK_ONLY_PATIENCE = 10⁹ 유지 |
| (qq) | attack-only `scope` 표기(쓰지 않는 bound 키) | 완료 | bound·BaB 키를 빼고 arithmetic을 attack-only 문구로(traffic 38 → 11키) |
| (rr) | `_run_one` 예외 행 PREPARE_RUNTIME 0 기록 | 열림 | 빈 칸이면 주최 측 `float('')`로 nn_verifier 행 전체가 빠짐; `scoring_9f` 0 채움은 임시(f3c5fcb) |
| (ss) | 격자(lattice) 적중의 확률성 | 열림 | 같은 프리셋 2회(15-3all vs 15-5)에서 적중 1건 교체(64/178/3 손실·48/6371/10 새로, 합 31 동일) — 시간 예산 모드라 경사 단계 끝 상태(출발점·U_grad·재시작 수)가 매번 다름. 격자 phase를 여러 seed/출발점으로 반복하거나 적중 경험 건으로 재현성 조사 |
| (tt) | `AttackConfig` 예약 키(`loss`·`fallback_on_zero_grad`) | 열림 | 지금은 `auto`·`false`만 받는 값 검사; 손실 선택(GAMA 등)·기울기 0 후퇴는 미구현 |

**(bb)의 하위 항목.** 지금 공격 결과는 root 최선점 `x_best` 1개를 자식이 상속해 후보점으로 검사하는 데만 쓰이고, 분할 선택·큐 순서·하한에는 쓰이지 않는다. 차례로 검토·측정할 것은 다음과 같다.

- (a) 최선점 쪽 domain 우선 — `x_best`를 포함한 자식을 먼저(BaB-Attack의 dive; 큐 정렬 변경이라 F12와 함께)
- (b) 활성 패턴 유도 분할 — `x_best`의 ReLU 활성 패턴 쪽으로 분할하고 그 domain에서 잎 판정(BaB-Attack의 sub-MIP)
- (c) 최선점 pool — 서로 다른 top-k 점을 유지·상속(현재 1개)
- (d) MILP warm start — 잎 MILP에 `x_best`를 초기해 힌트로(α,β-CROWN `adv_warmup`)
- (e) 간격 보고 — timeout 결과에 U_best − L을 기록해 "경계가 느슨함" vs "속성이 경계에 붙음"을 진단(판정 불변)
- **(f) 공격 궤적 보관·재사용(2026-10-12 추가)** — 공격(APGD 등)이 탐색한 경로(궤적)를 버리지 않고 보관해 BaB에서 활용한다. 예: 궤적 위 점들 중 위반에 가까운 점을 자식 domain의 후보점·시작점으로, 궤적이 지나간 활성 패턴을 분할 선택의 힌트로 쓴다. 지금은 최종 최선점 하나만 남기므로, 보관 비용(메모리)과 활용처를 (a)~(c)와 함께 설계한다.

모두 반례 찾기·진단 쪽 보강이며 unsat 증명에는 기여하지 않는다. 비교 기준선으로 α,β-CROWN의 `get_upper_bound`·BaB-Attack을 켠 설정을 같은 인스턴스에서 함께 잰다.

> **실행 계획(2026-10-29).** (a)~(f)를 BaB-Attack 기준으로 실행 계획화했다(진단 G1~G4 → S1 예산 비례 → S2 MIP 없는 diving → S3 잎 MIP/SMT → S4 falsifier 모드 → S5 궤적 연결). 진단만 수행했고 S1~S5는 보류 중이다(표 6-5). (a)(b)(d)는 bound → 공격, (c)(f)는 공격 → BaB, (e)는 진단이다.

**재사용(증분 검증)의 성립 조건((a)~(c)).** 같은 질의에 가중치만 바뀐 망(양자화·가지치기·미세조정)은 명세 트리 구조를 재사용할 수 있고(IVAN Lemma 1 — 잎 논리합 = 원 성질), 같은 망에 정제된 질의(입력 축소·명세 강화)는 증명된 잎을 충돌 절로 재사용할 수 있다(Elsaleh 외 Thm 1). 입력 확대·명세 완화·구조 변경은 재사용할 것이 없다. 프로토타입은 형식(`spec_tree`)과 훅 이름만 갖는다.

### 7.3 연산·모델 확장

**현재 지원.** 지원 행렬은 20종이다(`model/support.py SUPPORTED_OPS`; F1의 18종 + Sigmoid·ConvTranspose; Tanh는 Affine∘Sigmoid∘Affine 변환으로 적재): Gemm · MatMul · Conv · Relu · Flatten · Reshape · Affine · Add2 · AveragePool · GlobalAveragePool · Pad · Slice · Gather(상수 색인) · Transpose(perm[0] = 0) · Squeeze · Unsqueeze · Concat(변수 입력, axis ≥ 1) · MatMulLeft(상수 W @ 변수 x) · Sigmoid · ConvTranspose. 이와 별도로 forward-only 4종(Sign·Softmax·MaxPool·Upsample)은 완화 없이 forward 평가만 한다(attack-only). BatchNormalization(추론 모드, ConvTranspose 뒤 포함)·Shape·Cast는 적재 중 접혀 노드로 남지 않는다. 잎 판정의 `LEAF_OPS`는 7종 그대로다. VNN-COMP 2026 건너뜀 11개(참가 가능 19)의 장벽은 여섯 가지다: (i) 비선형·활성 함수(LeakyRelu·MaxPool·Softmax·Sign·Erf·Pow·Mul(var,var)·ReduceSum), (ii) 양자화·Resize, (iii) VNN-LIB 2.0 전용 4개, (iv) git 밖 onnx, (v) 적재기 견고성((u)), (vi) forward-only op(Sign·Softmax·MaxPool·Upsample)는 attack-only 모드로 참가하되 verified 불가.

**도구 기준선(2026-09-17, 공개 자료).**

| 도구 | 아키텍처 | 비선형 | Transformer |
|---|---|---|---|
| α,β-CROWN(auto_LiRPA + GenBaB) | FC·CNN·ResNet·Transformer·LSTM, 불규칙 그래프 | sigmoid·tanh·sin·cos·GELU·pow·곱·self-attention | 지원(VNN-COMP 2024 전 벤치마크) |
| PyRAT | 합성곱·skip connection | 세부 목록 미공개 | ViT 벤치마크 참가(추정) |
| NeuralSAT | FC·CNN·잔차·BatchNorm | sigmoid·tanh·sign·exp, MaxPool·Softmax | 논문에 언급 없음 |
| ModelVerification.jl | FFNN·CNN·ResNet·NeuralODE | sigmoid·tanh, 집합 표현 8종 | 미지원 |

우리 프로토타입은 MV.jl의 부분집합(ReLU·Conv, 상자·조노토프)이고, 6단계 목표는 MV.jl 수준(ResNet·풀링·BatchNorm), Transformer 목표는 α,β-CROWN·PyRAT 수준이다.

**대표 모델이 요구하는 연산.** ReLU 지원은 출발점이지 최신 모델 지원과 같지 않다. VGG·ResNet·DenseNet은 선형·합성곱·ReLU·풀링·연결·덧셈·추론 모드 정규화라 6단계에서 전부 도달 가능하고, MobileNetV2는 ReLU6·depthwise Conv가 더해진다. EfficientNet·YOLO11/v8은 SiLU·곱·게이팅, ConvNeXt는 GELU·LayerNorm, ViT·Swin은 attention·LayerNorm·GELU가 필요하고, Qwen3·DeepSeek-R1의 MoE 라우팅은 이산 선택이라 현재 틀 밖이다. "주 활성화가 ReLU"인 RegNetY에도 SE 게이팅(sigmoid × 곱)이 숨어 있다. **Sigmoid 지원 ≠ SiLU 지원 ≠ Transformer 지원**이다.

**Transformer가 깨는 전제.** 우리 추상화는 "선형층 + 성분별 단조 활성화"를 전제하는데, Transformer는 이를 네 군데에서 깬다. QKᵀ는 변수 × 변수 곱(쌍선형), Softmax는 벡터 전체의 함수, LayerNorm은 분모가 변수, GELU·SiLU는 매끄럽지만 비단조다. 문헌은 McCormick형 쌍선형 완화([Shi 외, ICLR 2020](https://arxiv.org/abs/2002.06622)), multi-norm 조노토프([DeepT, PLDI 2021](https://doi.org/10.1145/3453483.3454056)), softmax 볼록 경계([Wei 외, AISTATS 2023](https://arxiv.org/abs/2303.01713)), 일반 비선형의 구간별 접선·현 완화와 입력 구간 분할 BaB([GenBaB, TACAS 2025](https://arxiv.org/abs/2405.21063)), 연산별 경계 구현([auto_LiRPA, NeurIPS 2020](https://arxiv.org/abs/2002.12920))으로 다룬다. 우리 구조에는 `mul`(두 입력)·`exp`·`reciprocal`·`sqrt`·`gelu` 전파, `Split(layer, neuron, sign)` → `Split(node, dim, interval)` 일반화(β는 구간 제약의 승수), ONNX MatMul의 상수 × 변수 / 변수 × 변수 구별이 필요하고, 잎 정확 판정(QF_LRA·빅M MILP)은 불가능해진다. 문헌 실증은 소형 Transformer와 임베딩 상자 섭동에 한정되어, VLA급으로 가려면 규모 문제가 먼저다.

**착수 조건과 확장 규칙.** 확장은 모델 이름이 아니라 **연산 행**으로 관리한다. 순서는 MLP(ACAS Xu) → 소형 CNN(GTSRB·CIFAR) → ResNet 계열(6단계) → Transformer(BERT·ViT) → VLA·physical AI이고, SiLU/SwiGLU·GELU·Softmax·LayerNorm은 2026-09-18 결정으로 후순위다. Transformer 착수 조건(제안)은 (가) auto_LiRPA로 소형 Transformer(2층·시퀀스 8·임베딩 상자 섭동)의 경계를 먼저 재현해 기준값을 얻고, (나) `mul`·`exp`·`reciprocal`·`gelu`를 하나씩 추가하며 auto_LiRPA와 하한을 대조하고, (다) GenBaB식 구간 분할을 마지막에 붙이는 것이다. 각 단계가 `test_sound_grid`로 독립 검사되기 때문이다.

### 7.4 검증 속성의 일반화

**일반 문제.** 신경망 형식 검증의 가장 일반적인 꼴은 **x ∈ X ⇒ f(x) ∈ Y**, 논리식으로 ∀x: φ_in(x) ⇒ φ_out(f(x))이며, 검증기는 그 부정 ∃x: φ_in(x) ∧ ¬φ_out(f(x))의 만족 가능성을 묻는다. 집합 관점으로는 **f(X) ⊆ Y_safe**다. 강건성은 이 문제의 한 **속성 가족(property family)**일 뿐이다 — ACAS Xu가 묻는 것은 "섭동해도 클래스가 유지되는가"가 아니라 "특정 항공 상황 전체에서 금지된 조언이 나오지 않는가"다.

**표 7-1. 검증 속성 11종.**

| 속성 | 전형적 형태 | 강건성인가 |
|---|---|---|
| 국소 적대 강건성 | ‖x − x₀‖_p ≤ ε ⇒ argmax f(x) = c | 예 |
| 영역/전역 강건성 | 두 입력 또는 큰 영역의 관계식 | 예 |
| 안전 속성 | x ∈ X ⇒ f(x) ∈ Y_safe | 아니오 |
| 도달성 | f(X) ∩ Y_bad = ∅ | 아니오 |
| 출력 범위 | L ≤ fᵢ(x) ≤ U | 아니오 |
| 출력 간 관계 | fᵢ(x) − fⱼ(x) ≥ 0 | 아니오 |
| 유계 오차 회귀 | \|f(x) − g(x)\| ≤ δ | 아니오 |
| 단조성 | x ⪯ x′ ⇒ f(x) ≤ f(x′) | 아니오 |
| 망 동등성 | ‖f(x) − g(x)‖ ≤ δ | 아니오 |
| 제어기 안전 | x_t ∉ X_unsafe | 아니오 |
| 안정성 | Lyapunov · 불변 집합 · 도달성 조건 | 아니오 |

**VNN-COMP의 범위 변화.** [2025 대회](https://arxiv.org/abs/2512.19007)는 8개 팀, 정규 16 · 확장 9 벤치마크로 이미 항공·제어 안전, 전력 조류, 시스템 성능 모델, NLP, 객체 탐지, ViT까지 넓었지만, VNN-LIB 1.x가 "입력 제약 + 한 망 + 출력 제약"에 강한 구조라 대부분 그 꼴로 환원되었다. 2026의 핵심 변화는 새 아키텍처가 아니라 **VNN-LIB 2.0으로 속성 언어 자체가 넓어진 것**이다 — 다중 망 선언, 중간/은닉 텐서 제약, 다중 입출력, 텐서 인덱싱, 동등성·동형성 관계. 확장 트랙의 `monotonic_acasxu_2026`(단조성, 관계 속성), `isomorphic_acasxu_2026`(다중 망 동등성), `adaptive_cruise_control_non_linear_2026`(비선형 동역학), `smart_turn_multimodal_2026`(멀티모달)이 그 예다. 우리는 1.0 파서만 있어 이 넷을 건너뛴다(F3; 그 뒤 2.0 파서·다중 망 합성으로 일부 참가, 6.3 표 6-3h).

**표 7-2. 도구별 속성 지원 매트릭스(2026-10-01, 공개 자료 기준).** ✅ 직접 · ◐ 표현 가능/간접 · △ 연구/부분 · ? 불명 · — 근거 없음. "수학적으로 인코딩 가능"과 "도구가 실용적으로 지원"은 다르다.

| 속성 / 기능 | α,β-CROWN | Marabou | NeuralSAT | NNV | PyRAT |
|---|---|---|---|---|---|
| 국소 L_p 강건성 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 입력 영역 → 출력 안전 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 일반 선형 출력 제약 | ✅ | ✅ | ✅ | ✅/◐ | ◐ |
| 인증 출력 범위 | ✅ | ◐ | ◐ | ✅ | ✅ |
| ACAS Xu 안전 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 도달성(집합 → 집합) | ✅ | ✅ | ◐ | ✅ | ✅ |
| 반례 제공 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 완전 검증 모드 | ✅ BaB | ✅ SMT | ✅ | ◐ | 확인 필요 |
| Transformer / attention | ✅ | △ | — | △ | ? |
| 비ReLU 비선형 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 단조성 | ◐ | ◐ | ◐ | △ | ? |
| 두 망 동등성 | ◐ | ◐ | ◐ | △ | ? |
| 중간 층 속성 | ✅ | ✅ | △ | ✅ | ✅ |
| 신경망 제어기 안전 | △ | △ | — | ✅ | ? |
| 폐루프 도달성 | △ | △ | — | ✅ | ? |
| Lyapunov / 안정성 | △ | — | — | △ | — |
| 다중 입력 / 멀티모달 | ✅ | ◐ | △ | △ | ? |
| VNN-LIB 1.x | ✅ | ✅ | ✅ | ✅ | ✅ |
| VNN-LIB 2.0 관계 기능 | ? | ? | ? | △ | ? |
| 주된 패러다임 | LiRPA + GPU BaB | SMT | DPLL(T)/CDCL | 집합 도달성(Star) | 추상 해석 |
| 공개성 | 오픈소스 | 오픈소스 | 오픈소스 | 오픈소스/MATLAB | 공개 도구·논문 |

해석의 요지: α,β-CROWN은 "X → NN → 선형 수치 속성"의 가장 강한 기준점이고 강건성 전용이 아니다. NNV는 집합 기반 도달성으로 폐루프 시스템까지 가는 가장 직접적인 참고 대상이며, 2026 준비 문서에 VNN-LIB 2.0 다중 망·은닉 텐서 제약이 미구현으로 명시되어 있다.

**연구 공백과 차별화 후보.** (A) 단일 망 + 유계 입력 + 선형 출력 속성은 이미 매우 강한 영역이라 "새 강건성 검증기"만으로는 차별화가 어렵다. (B) 관계 속성(단조성·공정성·민감도)과 다중 망 속성(양자화 vs 원본, 모델 갱신 회귀 검증)은 VNN-LIB 2.0과 함께 빠르게 넓어지는 영역이고, 우리 설계의 IVAN 재사용·곱 그래프·동등성 카탈로그((a)(d))가 이 자리다. (C) 구성요소에서 시스템으로 — x_{t+1} = g(x_t, π(x_t))의 도달·불변·안정성(7.5). (D) 구조적 차별화 후보는 새 경계 공식 하나가 아니라 **속성 프런트엔드 → 속성 낮추기(lowering) → 일반 수치 검증 IR → 여러 백엔드(LiRPA/CROWN · 추상 영역 · SMT/MILP) + 분기 한정**의 구조다. R-11 일반형·R-19 도달집합형·R-20 외부 어댑터·판정 5종 × payload가 이 IR의 뼈대이며, 다중 백엔드를 처음부터 크게 만들지 않는 원칙(4.8절)과의 균형은 9-B 이후에 본다.

**결론.** 신경망 형식 검증을 강건성 검증으로 정의하는 것은 분야를 지나치게 좁게 본다. 일반형은 ∀x ∈ X: P(x, f(x)) 또는 f(X) ⊆ Y이고, 2026에는 명세 언어 자체가 단조성·동등성·다중 망·중간 텐서·멀티모달·제어로 넓어지고 있다. 그래서 `verifier`의 장기 정체성은 **"신경망·학습 시스템을 위한 일반 수치 속성 검증기(general numerical property verifier)"**가 적절하고, 프로토타입은 그 코어(단일 망 + 선형 출력 속성)를 먼저 정확하게 만드는 단계다.

### 7.5 장기 검증 대상

초기에는 VNN-COMP 도구처럼 단일 망 검증에 집중하되, 장기적으로 세 부류를 검토한다. (1) 여러 모델과 전처리·후처리·계획·행동 모듈이 연결된 **복합 시스템**, (2) 상태·분기·반복·메모리·도구 호출 등 실행 흐름을 갖는 **agentic 시스템**(검증 *대상*이 agentic이라는 뜻이며, AI가 코드를 쓰거나 검증기가 LLM을 쓰는 것과 구분), (3) 자율주행·로봇처럼 물리 환경과 상호작용하는 **physical AI**(Alpamayo 등은 공식 자료 확인 뒤 판단). 단일 모델의 입출력 속성과 시스템 안전성은 다르다 — 후자에는 환경 모델·시간·상태·불확실성·폐루프·모듈 간 가정이 더해진다.

| 대상 | 이미 있는 확장 지점 | 아직 없는 것 |
|---|---|---|
| 복합 시스템 | R-11 일반형(곱 그래프 G(z)), DAG, 변환 층 | 곱 그래프 생성기((d)), 모듈 간 계약 |
| agentic 시스템 | 결과에 적용 범위·가정 동봉(R-01), 명세 카탈로그 | 상태·도구 호출의 명세(시간 논리·계약), 실행 중 모니터링 — 별도 엔진의 일 |
| physical AI | 파라미터 섭동 변환 층, safety case 예시 | 환경 모델·폐루프 도달성·불확실성, VLA 규모 |

"설계에 남길 최소 확장 지점" 셋 — 결과에 적용 범위 동봉, 명세의 파일 형식/내부 표현 분리, 검증 대상의 "입력 집합 → 출력 집합 사상" 추상화 — 은 프로토타입에 전부 들어가 있다(R-01·R-03·R-11).

**Lyapunov 계열.** 둘째·셋째 부류와 "perception + 제어계"에 Lyapunov certificate를 적용하는 방향은 별도 검토 문서(2026-10-06)에서 다뤘고, 여기에는 결론만 둔다. (i) 이산시간 조건 V(F(x)) − V(x) ≤ −κV(x)를 기본형으로 하면 세 활용 모두 스칼라 상한 max g ≤ 0으로 환원되어 R-11에 들어간다. 엄격 부등식 V(F(x)) − V(x) < 0은 평형점 x*에서 0 = 0이라 R이 x*를 포함하면 항상 falsified가 되므로 −κV 꼴이나 x* 근방 제외가 필요하다. 필요한 확장은 비선형 연산(곱·sin/cos·clamp), V를 두 번 평가하는 가중치 공유 DAG, 비상자 입력 영역 {V ≤ c}, 입출력 변수가 섞인 명세이며, 기준 구현은 [Yang 외, ICML 2024](https://arxiv.org/abs/2404.07956)의 공개 코드다. (ii) NN 탑재 제어계는 perception contract + ISS-Lyapunov로, physical AI는 runtime assurance 구조에서 학습 정책 밖의 safety filter·fallback을 인증하는 것으로 범위를 정한다. (iii) agentic 시스템에는 정적 증명이 아니라 progress monitor(정수값 V, k step 무진전 시 중단)로만 쓰고 하네스 코드의 종료만 ranking function으로 증명한다 — 선행 연구는 없다. 벤치마크는 VNN-COMP가 아니라 ARCH-COMP AINNCS(신경망 제어기 + 플랜트 ODE의 닫힌 루프, 2026 참가 도구 4개 — CORA·CROWN-Reach·immrax·JuliaReach, 벤치마크 12개, 순위·점수 없는 "friendly competition", 카테고리 보고서는 EPiC 프로시딩)다. 참가하려면 R-19 도달집합형 옵션에 더해 플랜트 ODE 적분기(테일러 모델·조노토프)가 필요하므로 (y) 이후에 검토한다.

**첫 테스트 케이스((y), 9-B 이후).** [Lyapunov_Stable_NN_Controllers](https://github.com/Verified-Intelligence/Lyapunov_Stable_NN_Controllers)의 pendulum(2차원) 사전 학습 모델 + VNN-LIB 명세를 ONNX로 내보내 우리 도구로 재현한다. 확인할 것은 `mul`·`sin`·`clamp` 지원, V 2회 평가 DAG, VNN-LIB 제약에 입력 변수 허용 여부다.

**분리된 주제.** 생성형 모델 safeguard(가드 분류기)의 강건성 검증(2026-09-17 검토 v0.2)은 이 프로젝트에서 분리해 별도 프로젝트로 옮겼다. 기술적으로는 복합 시스템과 R-11 합성의 응용이며, 필요해지면 그쪽에서 이 verifier를 도구로 쓴다.

---

## 부록 A. 용어

용어 풀이는 `GLOSSARY.md`에 있다. 이 문서의 본문은 첫 등장에서 영어를 병기하고, 더 긴 풀이가 필요한 것만 그곳을 가리킨다.
