

> **공개판 안내**: 이 문서는 내부 개발 문서를 옮긴 것이다. 본문의 `HANDOFF-nn`·`H-nn`·`DECISIONS -nnn`·`EXPERIMENTS #…`·"순서 N"·"리포트 §…"와 `results/…` 경로는 내부 개발 기록의 번호이며, 그 기록은 이 저장소에 없다.
# 코드 기준 사양(code spec) — 리포트 부록 B에서 이동

> 현재 코드는 `envelope` 이름이며 HANDOFF-04 순서 7-0에서 `abstraction`으로 변경한다.

수치의 **실측**은 실제로 파일을 열어 확인한 값, **기대**는 실행하지 않은 예상값, **추정**은 계산으로 어림한 값이다.

이 부록은 05 프로토타입 구현 계획 v0.4(2026-09-28, 순서 5 완료 시점)의 구현 사양을 가능한 한 원문 그대로 옮긴 것이며, 구현이 참조하는 사양이다. 바꾼 것은 세 가지다. 첫째, 코드 식별자를 새 이름(`abstraction/`, `Abstraction`·`IbpAbstraction`·`CrownAbstraction`·`ZonoAbstraction`, `--abstraction`, `abstraction=` 인자, payload·scope 키 `abstraction`)으로 적었다. 함수 이름 `backward`는 그대로다. 둘째, 문서 용어 "봉투"는 추상화(abstraction; 경계 전파(bound propagation)로 구현)로, "되밀기"는 역전파(backward bound propagation)로 바꾸었다. 셋째, 05 내부의 절 참조를 이 리포트의 절 번호로 바꾸었다. 넷째, 저장소에서 확인한 순서 6까지의 현재 상태(중간 구간 기본값, 공격 기본값, 카탈로그, 추상화 옵션, 테스트 목록, 실행 환경 등)를 해당 위치에 반영하고 표시하였다.

### B.0 범위 (05 v0.4 §1)

**표 B-1. 프로토타입 범위(05 v0.4 §1, v0.3 표에 v0.4 주석)**

| 포함 | 내용 |
|---|---|
| 모델 | ONNX opset 9~13(**v0.4: opset 8·14와 배치 축 없는 1-D 입력도 지원 — DECISIONS -26, onnxruntime 대조 테스트 선행**): `Gemm`, `MatMul`+`Add`(상수), `Conv`(stride/pad, dilation 미지원), `Relu`, `Flatten`, `Reshape`, `Sub`/`Div`(정규화 상수), `Add`(상수), **그리고 v0.3 추가: `Add`(두 변수 입력 = 잔차), `AveragePool`, `Pad`(0 채움), `GlobalAveragePool`**. 자료구조는 DAG(`Node.inputs`)이고 **추상화도 DAG를 다룬다**(합류 노드에서 역전파 계수 합산, 부록 B.2.1 `abstraction/base.py`). 그 외 op → `error: unsupported_op`(prepare 단계, R-13) |
| 명세 | VNN-LIB 부분집합(입력 상자 + 출력 선형 조건, 최상위 `assert` 여러 개 = 논리곱, `(or (and …) …)` 1단) · 명세 카탈로그(R-16): `robustness`, `linear_output`, `brightness`, **`detection_confidence`(v0.3, 부록 B.4 예 3의 형태)** 구현; `equivalence`·`monotonicity`·`fairness_pair`·`invariance`·`explanation`은 시그니처만 예약 |
| 파라미터 섭동 | 기준 이미지 + 밝기 구간 → 변환 층이 붙은 ONNX + 파라미터 상자 VNN-LIB(결정 1). 후순위(표 B-8 순서 9) |
| 공격 | `attack/` 패키지: `Fgsm`, `Pgd`, `Apgd` — 공통 `Attack.run(problem, domain) -> Candidate | None`, Box 투영, 목적 `max_i m_i(x)`(§3.5) |
| 추상화 | `IbpAbstraction`(중간 구간 생산자), `CrownAbstraction`(역전파, α 옵션, β 분할 승수, **DAG**), `ZonoAbstraction`(순전파, DeepZ ReLU, relevance·출력 어파인 형식) |
| 분기 | `MinLowerBoundFirst` 큐, `ActivationSplit(BaBSR, prior=None)`, `Domain.box` 보유(입력 분할 `InputBisect`는 순서 8b) |
| 잎 정확 판정 | `Z3Leaf`(QF_LRA), `MilpLeaf(backend)`(OR-Tools, 빅M) — 추상화와 같은 시그니처, `exact=True` |
| 재사용(형식·훅만) | `SpecTree` 덤프, `search.new(leaves)`, `Split(prior)`, `Problem.refines`, `ConflictStore` — 구현은 6단계 |
| 판정·증거 | 5종, 반례 재검증, `Result(status, reason, payload, scope, env, time_s)` → result.json **+ VNN-COMP `out.txt`**(§3.6) |
| 실행 예제 우선순위 | **1순위 VNN-COMP `yolo_2023`(TinyYOLO 객체 탐지, 부록 B.4 예 3)** · 2순위 ACAS Xu(정확성 게이트, 예 2) · 3순위 GTSRB 밝기(예 4). toy(예 1)는 첫 테스트 |
| **후순위(명시)** | Transformer·ViT·SiLU/SwiGLU·GELU·Softmax·LayerNorm(부록 A.4 메모 유지), `LeakyRelu`·`MaxPool`·`Sigmoid`·`Resize`(VNN-COMP `collins_aerospace_benchmark`·`cctsdb_yolo_2023`에 필요, 6단계), GPU 배치, 절 학습, 인증서 체커, 보고서 생성, 웹 UI, 곱 그래프 생성기, 차분 추상화, CaDiCaL |

### B.1 한 줄 목표와 아키텍처 총괄

`verify(problem, search, split, abstraction, leaf, attack, budget) → Result` 를 만든다. 판정 5종(verified / falsified / unknown / timeout / error), 추상화 3옵션(ibp / crown / zono), 분기는 활성 분할 BaB+β, 잎 정확 판정은 옵션(none / z3 / milp[highs|scip|gurobi]), 공격은 옵션 3종(fgsm / pgd / apgd), 반례는 onnxruntime으로 재검증, 결과에는 payload(bound·counterexample·certificate·spec_tree …)·적용 범위·환경이 동봉된다. 바깥 껍질은 셋 — CLI `run.py`, VNN-COMP 규약 스크립트 3개(§3.6, 부록 B.6), FastAPI — 모두 문자열 옵션을 객체로 바꾸는 얇은 층이고 엔진은 하나다.

<figure><svg viewBox="0 0 1400 760" role="img" aria-label="verifier 프로토타입 아키텍처 총괄">
<defs><marker id="ar" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto"><path d="M0,0 L10,5 L0,10z" fill="#333"/></marker></defs>
<g font-family="-apple-system,'Noto Sans KR',sans-serif" font-size="24" fill="#222">
<!-- 입구 -->
<rect x="20" y="30" width="1360" height="120" rx="12" fill="#eef3f8" stroke="#2a5d8f" stroke-width="2"/>
<text x="40" y="62" font-weight="bold" fill="#2a5d8f">입구 (얇은 층)</text>
<rect x="40" y="80" width="400" height="50" rx="8" fill="#fff" stroke="#2a5d8f"/><text x="60" y="113">run.py CLI  (onnx, vnnlib, 옵션)</text>
<rect x="470" y="80" width="450" height="50" rx="8" fill="#fff" stroke="#2a5d8f"/><text x="490" y="113">VNN-COMP 스크립트 3개 → out.txt</text>
<rect x="950" y="80" width="410" height="50" rx="8" fill="#fff" stroke="#2a5d8f"/><text x="970" y="113">server/app.py  POST /verify</text>
<!-- ① ② -->
<path d="M700 150 V190" stroke="#333" stroke-width="2" marker-end="url(#ar)"/>
<rect x="40" y="200" width="620" height="110" rx="10" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="60" y="235" font-weight="bold">① 적재  model/graph.py · support.py</text>
<text x="60" y="270" font-size="21">ONNX → Graph(DAG) · 지원 행렬 검사 → error</text>
<text x="60" y="298" font-size="21">Conv·ReLU·잔차 Add·AvgPool·Pad·Flatten·Gemm</text>
<rect x="740" y="200" width="620" height="110" rx="10" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="760" y="235" font-weight="bold">② 명세  spec/vnnlib.py · catalog.py · perturb.py</text>
<text x="760" y="270" font-size="21">VNN-LIB → Problem(Box, [Objective])</text>
<text x="760" y="298" font-size="21">Objective: verified ⇔ ∀x max_i(C_i y − d_i) &gt; 0</text>
<path d="M350 310 V350" stroke="#333" stroke-width="2" marker-end="url(#ar)"/>
<path d="M1050 310 V350" stroke="#333" stroke-width="2" marker-end="url(#ar)"/>
<!-- 엔진 -->
<rect x="40" y="360" width="1320" height="230" rx="12" fill="#f7f4ea" stroke="#a04a10" stroke-width="2"/>
<text x="60" y="392" font-weight="bold" fill="#a04a10">엔진  bab/loop.py — 조각(Domain)마다 ③ → ④ → (Leaf) 반복, ⑤가 조각을 쪼갬</text>
<rect x="60" y="410" width="300" height="160" rx="8" fill="#fff" stroke="#a04a10"/>
<text x="75" y="440" font-weight="bold">③ 공격  attack/</text>
<text x="75" y="472" font-size="21">FGSM · PGD · APGD</text>
<text x="75" y="500" font-size="21">Box 투영, 목적 = max_i m_i</text>
<text x="75" y="528" font-size="21">→ 반례 후보 x*, U</text>
<text x="75" y="556" font-size="21">(실패는 정보 아님)</text>
<rect x="390" y="410" width="300" height="160" rx="8" fill="#fff" stroke="#a04a10"/>
<text x="405" y="440" font-weight="bold" font-size="21">④ 추상화  abstraction/</text>
<text x="405" y="472" font-size="21">IBP → CROWN(+α·β)</text>
<text x="405" y="500" font-size="21">또는 조노토프</text>
<text x="405" y="528" font-size="21">DAG 역전파(Add 합류)</text>
<text x="405" y="556" font-size="21">→ 하한 L (m ≥ L 보장)</text>
<rect x="720" y="410" width="300" height="160" rx="8" fill="#fff" stroke="#a04a10"/>
<text x="735" y="440" font-weight="bold">⑤ 분기  bab/</text>
<text x="735" y="472" font-size="21">Search: 최소 L 우선</text>
<text x="735" y="500" font-size="21">Split: 활성 분할(BaBSR)</text>
<text x="735" y="528" font-size="21">불변조건: 합집합 = 원 조각</text>
<text x="735" y="556" font-size="21">β ≥ 0</text>
<rect x="1050" y="410" width="290" height="160" rx="8" fill="#fff" stroke="#a04a10" stroke-dasharray="6 4"/>
<text x="1065" y="440" font-weight="bold">Leaf (옵션)  leaf/</text>
<text x="1065" y="472" font-size="21">Z3 QF_LRA · MILP 빅M</text>
<text x="1065" y="500" font-size="21">불안정 뉴런 ≤ k일 때</text>
<text x="1065" y="528" font-size="21">exact=True, x*</text>
<text x="1065" y="556" font-size="21">위반 조건 그대로 인코딩</text>
<path d="M700 590 V630" stroke="#333" stroke-width="2" marker-end="url(#ar)"/>
<!-- ⑥ ⑦ -->
<rect x="40" y="640" width="620" height="100" rx="10" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="60" y="675" font-weight="bold">⑥ 판정  result.py</text>
<text x="60" y="708" font-size="21">5종 · 반례는 onnxruntime 재검증(recheck) 후에만 falsified</text>
<rect x="740" y="640" width="620" height="100" rx="10" fill="#fff" stroke="#555" stroke-width="2"/>
<text x="760" y="675" font-weight="bold">⑦ 증거  certificate.py · reuse.py · io/vnncomp.py</text>
<text x="760" y="708" font-size="21">result.json(payload·scope·env) · out.txt(sat/unsat + 반례)</text>
</g></svg><figcaption>그림 B-1. 프로토타입 아키텍처 총괄. 그림 2-1의 7단계(①~⑦)를 모듈에 대응시킨 것. 입구가 셋이어도 엔진과 판정·증거는 하나다. 점선은 옵션.</figcaption></figure>

#### B.1.1 단계별 정의

그림 B-1의 ①~⑦ 단계를 입력 → 출력, 해야 하는 일과 불변조건, 참고 구현·실험으로 정의한 표다(04 핵심 로직 골격 v0.5 §2.1, 원문 그대로).

**표 B-2. 단계별 정의**

| 단계 | 입력 → 출력 | 해야 하는 일 · 불변조건 | 참고 구현 · 실험 |
|---|---|---|---|
| ① 적재 | ONNX → `Graph`(DAG: Node(op, inputs, params), 위상 순서, `is_chain`) | 지원 행렬 `(추상화 × op)` 검사는 `prepare`에서, 실행 중이 아니라 시작 전에 `error`. 연산 의미(정밀도·순서) 기록 | vibecheck onnx_load · MV.jl prepare_problem · 실험 C |
| ② 명세 | VNN-LIB / (샘플, 섭동) / 카탈로그 → `Problem(graph, Box, [Objective])` | 반례 조건 부정. 논리합은 Objective 목록으로 정규화(`prepare`) | vnnlib 파서 · 실험 C |
| ③ 공격 | Box, m → x*, U = m(x*) | 반례 후보는 반드시 ⑥으로. 공격 실패는 정보가 아님 | vibecheck attack · NeuralSAT use_attack |
| ④ 추상화 | Box, Graph → L (+ 중간 구간 `Inter`, 계수 A, 조노토프면 relevance·출력 어파인 형식) | `Inter`는 한 곳에서 계산해 추상화·MILP 빅M·인증서가 공유 — **05 v0.4: `inter="ibp"`(한 번) 또는 `"crown"`(층별 역전파, 역전파 원뿔 제한, float32 + 여유; 최종 L은 float64). 최종 목적의 α·β는 한 루프에서 경사 상승.** 불변조건: ∀x∈B, m(x) ≥ L. 부동소수점 정책 명시(R-06) | auto_LiRPA · vibecheck backward · 실험 A |
| ⑤ 분기 | 미해결 조각 → 하위 조각, 각각 ③④ 재실행(β 포함). 입력(옵션): IVAN 시작 트리·사전 점수, 정제 질의의 충돌 절 | `Domain(box, splits, L, U, α, β, depth)`. 활성 분할(z≥0/z≤0) 기본, 입력 분할은 box 이분. 불변조건: 두 조각 합집합 = 원 조각, β ≥ 0. 충돌 절에 포함된 조각은 추상화 없이 증명됨. 잎이 작으면 Leaf(Z3/MILP) | α,β-CROWN bab · NeuralSAT DPLL(T) · IVAN Alg. 3·5 · Elsaleh 외 Alg. 2 · 실험 B |
| ⑥ 판정 | ③④⑤ 상태 → verified / falsified / unknown / timeout / error + scope·env | falsified는 onnxruntime 고정 버전으로 원 모델·원 상자에서 재검증 후에만. unknown에 원인 코드 | vibecheck 재검증 · VNN-COMP 규칙 |
| ⑦ 증거 | ⑥ + 실행 기록 → payload: `bound · counterexample · reachable_set · adv_bound(δmax) · relevance · certificate(체커용) · spec_tree(재사용용: 노드별 box·splits·L·status)` | 인증서 체커는 별도 코드. 24029-2 어휘 매핑(R-05·R-07·R-09). spec_tree는 IVAN(망 변경)과 충돌 절(질의 정제) 양쪽 입력 | Marabou 증명 export · IVAN · safety case E1~E3 |

### B.2 모듈 구성

저장소 `nn-verifier/` (GitHub). 패키지 `nn_verifier`. v0.2 대비 추가: `attack/` 패키지(3 파일), `io/vnncomp.py`, `scripts/` 3개, `benchmarks/yolo_2023/`.

```
nn-verifier/
├── src/nn_verifier/
│   ├── model/
│   │   ├── graph.py        ① ONNX → Node/Graph(DAG, 위상 정렬, consumers, forward, hash)  [A3]
│   │   ├── support.py      지원 행렬 SUPPORT[(abstraction, op)] + check_support() — **H-17 R1: 표(SUPPORTED_OPS·PARTIAL_OPS·FORWARD_ONLY_OPS·LEAF_OPS)는 abstraction/ops 등록에서 생성**  [A4]
│   │   ├── errors.py       (H-17) Unsupported · ForwardOnly 예외(support.py가 재수출; graph → support → ops → base 순환 해소)
│   │   └── compose.py      (6단계) 곱 그래프 생성기                                            [A10]
│   ├── spec/
│   │   ├── types.py        Box · Objective(max 의미, §3.2) · Problem · Problem.refines()       [A2·A9]
│   │   ├── vnnlib.py       VNN-LIB → Problem (자작 파서; 최상위 assert 논리곱, or/and 1단)
│   │   ├── perturb.py      기준 샘플 + 밝기 → 변환 층 ONNX + VNN-LIB → Problem
│   │   └── catalog.py      robustness · linear_output · detection_confidence · brightness(예약)     [A10·R-16]
│   ├── prepare.py          check_support → normalize(논리합→Objective 목록) → Inter            [A4·A6]
│   ├── abstraction/
│   │   ├── base.py         Abstraction · BoundResult · Inter · InterStack · interval_forward(IBP 틀) · backward(CROWN 틀, BACKWARD는 등록에서 채움) · cone_mask(틀) · _back_act(활성 공통)
│   │   ├── ops/            (H-17 R1) 연산 하나 = 파일 하나: registry.py(OpSpec·register_op·on_register) · catalog.py(등록 순서 = 표 순서) · gemm·matmul·conv·relu·flatten·reshape·affine·add2·averagepool·globalaveragepool·pad·slice_·gather·transpose·squeeze·unsqueeze·concat·matmulleft·sigmoid·convtranspose·mul2·sign·softmax·maxpool·upsample.py(+ _select.py 공통) — 각 파일 {ibp, crown, zono|zono_relax, cone, live, engines, leaf, 근거 docstring}
│   │   ├── ibp.py          IbpAbstraction (Inter 생산자, DAG 순전파)
│   │   ├── crown.py        CrownAbstraction: DAG 역전파(합류 노드 계수 합산) + α 경사 상승 + β 분할 승수
│   │   ├── zono.py         ZonoAbstraction: 어파인 형식 + DeepZ + relevance + out_set
│   │   └── lirpa.py        (예정, F14) LirpaAbstraction(method, iters, lr) — auto_LiRPA 엔진, 선택 의존 extras_require["lirpa"]  → 개정 10차: 구현(오라클, 08-L)
│   ├── leaf/
│   │   ├── z3_leaf.py      Z3Leaf (QF_LRA, If로 ReLU, 위반 항 논리곱; 9d: time_s·leaf_eps, _check_hard 강제 중단)  [A1]
│   │   ├── milp_leaf.py    MilpLeaf(backend=highs|scip|gurobi) (빅M, OR-Tools; 9d: time_s·leaf_eps)
│   │   └── common.py       (9d) 잎 공통 인코딩·통계
│   ├── bab/
│   │   ├── domain.py       Domain(box, splits, L, U, alpha, beta, depth, inter, input_splits, x_best, U_best) · Split   [R-12, 8b·8b′]
│   │   ├── search.py       Search: MinLowerBoundFirst · new(root_or_leaves)                   [A8]
│   │   ├── split.py        Split: ActivationSplit(BaBSR, prior=None) · InputBisect(score="width", prepare_kw) · resolve_split(rule, input_dim)  [8b]
│   │   └── loop.py         bab(problem, search, split, abstraction, leaf, attack, budget, init_tree, store, child_mode, child_steps) · _candidates()  [8b′]
│   ├── attack/                                                                                  [§3.5, v0.3]
│   │   ├── base.py         Attack(추상: run) · Candidate(x, U, term) · objective(problem, x) · project(box)
│   │   ├── fgsm.py         Fgsm(restarts=1, seed=0, samples=20000)  — 한 스텝 부호 경사
│   │   ├── pgd.py          Pgd(steps=100, step_frac=0.01, restarts=5, seed=0, samples=20000) — 반복 투영 경사
│   │   └── apgd.py         Apgd(steps=100, restarts=1)             — 적응 스텝·체크포인트(Croce & Hein 2020)
│   ├── result.py           Status · Result(status, reason, payload, scope, env, time_s) · recheck   [A5]
│   ├── certificate.py      트리·잎 계수 덤프(체커용, 체커는 후속)
│   ├── reuse.py            SpecTree · prune(t, θ) · observed_scores(t) · ConflictStore          [A8·A9]
│   ├── io/
│   │   └── vnncomp.py      Result ↔ out.txt (sat/unsat/unknown/timeout/error + 반례 S-식), instances.csv 순회, .gz 처리  [§3.6, v0.3]
│   ├── options.py          (H-17 R3) VerifyOptions = BoundOptions·BabOptions·AttackConfig·LocalSearchOptions·BudgetOptions + seed·samples·device; from_kwargs/flat/to_verify_kwargs
│   └── run.py              CLI: 문자열 옵션 → VerifyOptions → 객체 조립 → verify(options=) → result.json (+ --vnncomp-out)
├── scripts/                install_tool.sh · prepare_instance.sh · run_instance.sh (VNN-COMP 규약, §3.6·B.6)
├── server/app.py           FastAPI (Koyeb), Dockerfile
├── notebooks/              00_setup … 06_compare · 07_yolo   (실제 저장소에는 없음)
├── tests/
├── benchmarks/             toy/ · acasxu_2023/ · yolo_2023/ (VNN-COMP 저장소에서 복사; onnx·vnnlib는 .gz) · gtsrb/
├── docs/                   00_STATUS.md · DECISIONS.md · EXPERIMENTS.md · GLOSSARY.md · reports/
└── envs/                   requirements-colab.txt(실제 저장소에는 없음) · requirements-server.txt
```

#### B.2.1 모듈별 책임 · 주요 함수 · import (v0.2에서 바뀐 행은 **굵게**)

**표 B-3. 모듈별 책임 · 주요 함수 · import**

| 모듈 | 책임 | 주요 함수(시그니처 초안) | import |
|---|---|---|---|
| **`model/graph.py`** | ONNX 적재, 노드 DAG 구성(`Node(name, op, inputs, params)`), 위상 정렬, **소비자 목록 `consumers[name]`(역전파 합산용)**, 가중치 numpy 추출, 순전파, 해시. Conv·AvgPool은 `torch.nn.functional`로 실행. **opset 9(TinyYOLO)~13 허용, `Pad`는 0 채움만** | `load_graph(path) -> Graph`, `Graph.order`, `Graph.consumers`, `Graph.is_chain() -> bool`, `Graph.forward(x)`, `Graph.hash`, `weight_tensor(node, key, device)`(8f: 장치별 가중치 사본 캐시, CPU는 종전 `torch.as_tensor`), `receptive_next(graph, tensor, idx) -> dict[str, idx]`(8d: 분할 뉴런에서 다음 ReLU 전까지 닿는 입력 텐서 원소 — 지시 텐서 \|W\| 순전파의 비영 패턴; ReLU 아닌 소비자 경로는 따라가지 않음, `test_receptive_next`); **개정 10차(F1, -98): `_normalize_f1a`(Slice opset < 10 속성 / ≥ 10 상수 입력, Gather, Transpose perm[0] = 0, Squeeze/Unsqueeze opset < 13 속성 / ≥ 13 입력), `_infer_step`(적재 루프 안 모양 추론 — 종전 `_infer_shapes` 대체, 181개 모델 무변화 실측), `_fold_batchnorm`(적재 뒤 BN 접기 패스, 가중치 재반올림 ≤ 2⁻²⁴), `_fold_constant`(Shape → int64 상수와 뒤따르는 Gather/Unsqueeze/Concat 체인), Cast 별칭, 노드 `MatMulLeft`** | `onnx`, `numpy`, `torch`, `hashlib`, `gzip` |
| `model/support.py` | 지원 행렬 상수와 검사 | `SUPPORT: dict[(str, str), bool]`, `check_support(graph, abstraction, leaf) -> None`; **개정 10차(F1): `SUPPORTED_OPS` 11 → 18(+ Slice·Gather·Transpose·Squeeze·Unsqueeze·Concat·MatMulLeft), `LEAF_OPS` 불변(부록 A.2)**; **개정 13차(H-14, -150·-151·-156): `SUPPORTED_OPS` 18 → 20(+ Sigmoid·ConvTranspose; ibp·crown·zono 행만, leaf 행 없음 → z3/milp는 종전처럼 `unsupported_op`), `FORWARD_ONLY_OPS = ("Sign", "Softmax", "MaxPool", "Upsample")`, `class ForwardOnly(Exception)`(op·node·detail·`ops`; `Unsupported`의 하위 클래스가 아님) — `check_support`는 행이 없는 op 중 forward-only는 기억하고 계속, 그 밖은 즉시 `Unsupported`(Unsupported가 이김); 끝까지 forward-only만 있으면 `ForwardOnly`. 표 B-3b** | — |
| **`spec/types.py`** | `Box(lo, hi)`, **`Objective(C, d)`: m = maxᵢ(Cᵢ·y − dᵢ) (§3.2)**, `Problem(graph, input_set, objectives, id)`, 정제 관계 | `Objective.value(y) -> float`, `Objective.violated(y, atol) -> bool`, `Problem.refines(other) -> bool` | `numpy`, `dataclasses` |
| **`spec/vnnlib.py`** | S-식 토크나이저 + 재귀 파서 → Problem. **최상위 `assert` 여러 개 = 논리곱(한 항), `(or (and …) …)` = 항 목록. `Y_k` 색인은 출력 텐서를 평탄화한 순서(`Flatten` 후 순서와 같음). 입력 상자의 폭 0 변수 허용(클리핑된 픽셀)** | `load(path, graph) -> Problem`, `dump(problem, path)` | `re`, `gzip` |
| `spec/perturb.py` | 밝기 변환: x₀, b∈[b_lo,b_hi] → 입력 1차원 ONNX + VNN-LIB | `brightness(onnx, x0, b_range, label) -> Problem` | `onnx.helper`, `numpy` |
| **`spec/catalog.py`** | 속성 이름 → 생성기 디스패치. **`detection_confidence(onnx, x0, eps, cell, anchors, thr)`: "그 격자 칸의 앵커 중 하나 이상은 신뢰도 로짓 > thr" → 행 = 앵커 수인 `Objective` 하나(부록 B.4 예 3)** | `build(kind: str, **kw) -> Problem`; `KINDS = {robustness, linear_output, detection_confidence, brightness(예약, NotImplementedError)}` + 예약 이름 | 내부 |
| **`prepare.py`** | 지원 검사 → 정규화 → 중간 구간. **v0.4: `inter="crown"`이면 첫 ReLU 층 생략(IBP가 정확), 이후 층마다 원뿔 ∩ IBP-불안정 뉴런의 하한·상한을 `base.backward`로 역전파하여 IBP와 교집합(묶음 512). 조이기는 float32 + 여유 10⁻⁵·(1+\|경계\|)** | `prepare(problem, abstraction, leaf=None, inter="crown", cone=True, batch=512, inter_dtype="float32", inter_layers=None, zono_fold=True, zono_chunk=1024, zono_crown_layers=None, device=None) -> (Problem, Inter) \| Result` (기본 crown: 순서 6b, DECISIONS -49; `inter="zono"`는 8c 옵션 — fold = 입력 생성자만 심볼·ReLU 오차는 구간 나머지, DeepZ 메모리 초과는 `Result(ERROR, "zono_too_large")`, `zono_crown_layers`는 지정 층만 CROWN으로 재조여 교집합(DECISIONS -74); `device=None` = 현재 모듈 장치 유지(8f, DECISIONS -76 (1)), CUDA 없이 cuda면 `Result(ERROR, "no_cuda")`); **개정 12차(F10-α): 인자 `inter_alpha_iters=0, inter_alpha_lr=0.1, inter_alpha_granularity="target", inter_alpha_layers=None` — crown 조이기(zono+crown 혼합 포함)의 `intermediate(alpha_*)`로 전달, 0 = 비트 동일**; `load_spec_cases(path, graph)`; **개정 10차: `support_result(problem, abstraction, leaf=None) -> Result | None`(F4 — 지원 검사만, prepare 첫 단계와 같은 `Result(ERROR, "unsupported_op")`, 통과하면 None), `inter_pad(device=None) -> float`(-102 — cpu `INTER_PAD` = 1e-5, cuda `INTER_PAD_CUDA` = 2e-5; prepare 3곳·retighten·`arithmetic_note`가 이 함수를 씀, cuda면 `scope.arithmetic`에 "pad 2e-05 (cuda)", cpu 경로 비트 동일)** | 내부 |
| **`abstraction/base.py`** | 추상 클래스와 결과형. **역전파는 위상 역순으로 노드를 방문하며, 한 노드의 출력을 여러 노드가 소비하면 그들이 돌려준 계수를 합산한 뒤 그 노드를 통과시킨다(auto_LiRPA와 같은 규칙). `propagate_add2`는 계수를 두 입력에 그대로 복사, `propagate_avgpool`·`propagate_pad`는 선형(전치 연산)** | `inter_for(domain, inter) -> Inter`·`box_for(domain, problem) -> Box`(8b: 조각별 중간 구간·상자 조회의 유일한 경로; 8d: `domain.inter_override`가 있으면 `overlay_inter`로 덧씌움 — l = max·u = min이라 결과 ⊆ 기준, `domain.inter_cache`로 재사용, DECISIONS -75), `set_device(name) -> torch.device`·`get_device()`·`device_name()`·`DEVICE`(8f: 모듈 전역 장치, cpu·cuda·cuda:N, CUDA 없으면 `NoCuda`; `tt()`와 되밀기 텐서 생성이 이 장치를 씀; §8.2 (o)), `Abstraction.bound(problem, domain, inter) -> BoundResult`(8f: `IbpAbstraction`·`ZonoAbstraction`도 분할 조건 없는 뿌리 Domain을 받음); `propagate_linear/relu/conv/add2/avgpool/pad(node, state, …)`; **개정 10차(F1): `selection_index(node, graph) -> Tensor`(arange를 순전파에 통과시킨 평탄 색인, params `_sel_idx` 캐시)·`_back_select`(`index_add`, Gather 중복 색인 합산)·`_back_concat`(`torch.split`)·`_back_matmul_left`(Λ_in = Wᵀ Λ_out), `interval_forward` Concat 분기, `cone_mask` 분기 5; (F14) `Abstraction.engine = "scratch"` → `Result.scope.engine`** | `torch`/`numpy` |
| **`abstraction/lirpa.py`(개정 10차, F14 — 08-L)** | **auto_LiRPA 오라클 엔진(선택 의존 `pip install .[lirpa]`, 커밋 `5a098e8` 고정, import만·코드 이식 없음). Graph → `nn.Module`(무작위 3점 값 검증 1e-5), ReLU 입력 이름 매핑, 상자·Inter float64 → float32 바깥 캐스트 주입, Pad는 1×1 Conv + Slice 우회, 가중치 `nn.Parameter(requires_grad=False)`. 판정 경로(BaB·run.py)에는 연결하지 않음(-104 제안)** | **`LirpaAbstraction(method="backward"|"IBP"|"CROWN-Optimized", iters=20, lr=0.1, lr_decay=None, double_fp=False, relu_option=None, early_stop_patience=None, bound_opts=None)`; `engine = "auto_LiRPA 5a098e8"`, `arithmetic = "float32, no pad, no directed rounding (auto_LiRPA)"`(double_fp면 float64); 미설치면 `EngineUnsupported("lirpa_not_installed")`; `return_A`** | **`auto_LiRPA`(선택), `torch`** |
| `abstraction/ibp.py` | 층별 구간(DAG 순전파, `Add`는 구간 합) | `IbpAbstraction.intermediate(problem) -> Inter`, `bound(...)` | `numpy` |
| `abstraction/crown.py` | 출력 목적 Cᵢ에서 입력까지 역전파. 불안정 ReLU 상한선 λ(z−l), 하한선 αz. β≥0 승수를 목적에 편입. **행별 Lᵢ → L = maxᵢ Lᵢ** | `CrownAbstraction(alpha_iters=0, beta_iters=20, lr=0.1, alpha_child_iters=None).bound(...) -> BoundResult(L, A, alpha, beta, lam_relu)` — **v0.4: α(층별, [0,1] 투영)·β(분할별, ≥0 투영)를 Adam 한 루프에서 최적화, L = 본 값의 최댓값, 최종 L은 float64**; 8h(DECISIONS -73): `alpha_child_iters` = 하위 조각(depth ≥ 1 또는 분할 조건 있음)의 α 반복 수 — None = alpha_iters와 같음, 0 = 뿌리에서만 α 최적화하고 자식은 부모 α 상속·고정; 반복 수는 활성 파라미터별(α 있으면 alpha_iters, β는 분할 조건 있을 때만 beta_iters, 둘 다면 max); `bound.root_bound_s`·`alpha_history_root` 기록; `intermediate(problem, rows=None)`(8d: 행 부분 집합만 역전파, 재조이기용); **개정 12차(F10-α, 9-α-1): `intermediate(problem, inter_ibp, cone=None, batch=512, skip_layer0=True, log=None, dtype=float32, pad=1e-5, layers=None, rows=None, alpha_iters=0, alpha_lr=0.1, alpha_granularity="target"|"shared", alpha_layers=None) -> Inter` — iters > 0이면 조상 ReLU 입력 중 불안정 원소가 있는 텐서에 α(target (R, *shape) / shared (*shape))를 배치 안에서 만들고 Adam·[0,1] 투영·반복 0부터 행별 최선 → pad → IBP 교집합, 배치 끝에 α 폐기; iters 0 = 종전 `no_grad`·α 0 코드 그대로(비트 동일); `stats.inter.alpha{iters, lr, granularity, layers, time_s, improved_rows, mean_gain}`(켤 때만)**; `CrownAbstraction.upper(...)`(9e, -82: 같은 `base.backward(sense="upper")` 경로로 행별 선형 상한 — 후보 확장용, 판정에는 쓰지 않음; `base.linear_upper_argmin(A, box)`); 예정(F14): `abstraction/lirpa.py LirpaAbstraction(method, iters, lr)` | `torch` |
| `abstraction/zono.py` | 어파인 형식(중심 + 잡음 계수). ReLU는 DeepZ. 출력에서 L·relevance·out_set. **8c: 순전파 핵심 `_forward` 하나를 `bound`와 `intermediate`가 공유; fold(입력 생성자 k0만 심볼, ReLU 오차는 뉴런별 구간 나머지 r), chunk 단위 생성자 처리, 구간 = c ∓ (Σ\|G\| + r) → 여유 → IBP 교집합; G float32·c·r float64; `ZonoTooLarge`** | `ZonoAbstraction(fold=True, chunk=1024).bound(...) -> BoundResult(L, relevance, out_set)`, `.intermediate(problem) -> Inter`(중간 구간용, `prepare(inter="zono")`) | `numpy`, `torch` |
| **`leaf/z3_leaf.py`** | 각 층 변수, ReLU=`If`, 분할 조건 부등식, **목표 = 위반 항 `And(Cᵢ·y − dᵢ ≤ 0 ∀i)`** → `check()`. **기본 꺼짐·옵션(9d 미채택, DECISIONS -89 — 작은 망·깊은 activation split 잎 전용)** | `Z3Leaf(max_unstable=40, time_s, leaf_eps).applicable(domain, br)`, `.bound(...) -> BoundResult(exact=True, x_star)`; `_check_hard(engine, limit_s)`(9d 후속: z3 `timeout`이 지켜지지 않아 `time_s + 0.5 s` 뒤 `ctx.interrupt()`로 강제 중단, `test_leaf_z3_hard_timeout`) | `z3` |
| `leaf/milp_leaf.py` | 빅M(구간은 Inter), backend 선택, 위반 항 행별 제약. **기본 꺼짐·옵션(9d)** | `MilpLeaf(backend='highs', time_s, leaf_eps).bound(...) -> BoundResult(exact=True, x_star, L=dual_bound)`; 9d(-84): root 잎 훅(뿌리에서 1회 — 예 1 "toy 뿌리에서 한 번") + 하위 domain 훅, recheck 실패 시 L > 0이어도 domain을 열어 둠(`rejected`), `run.py --leaf/--leaf-max/--leaf-time/--backend`, `stats.leaf{calls, applied, proved, timeouts, undecided, time_s, unstable_hist}`·`scope.leaf` | `ortools.linear_solver.pywraplp`, `gurobipy`(있을 때만) |
| `bab/domain.py` | 조각·분할 자료구조 | `Domain`(8b: `inter: Inter | None`(None = 부모/뿌리), `input_splits: list[(axis, lo, hi)]`; 8b′: `x_best`, `U_best` — 뿌리 공격 최선점이 씨앗, 입력 분할 자식은 상자로 투영해 상속; 8d: `inter_override: dict[str, (idx, l, u)] | None` 얇은 사본 — 재조인 원소만, `inter_for`가 덧씌움, 활성 분할 자식은 상속·입력 분할 자식은 None), `Split(layer, neuron, sign)` | `dataclasses` |
| `bab/search.py` | 큐 정책 | `MinLowerBoundFirst.new(root_or_leaves) -> bank`, `.pop`, `.push` | `heapq` |
| `bab/split.py` | 분기 점수와 자식 생성 | `ActivationSplit(prior=None, alpha=0.5, theta=0.0, layers=None).children(d, br) -> list[Domain]`(box·inter·input_splits 상속; 9a -81: `last_scores` — 층별 점수 기록용; 9c -83: `layers=` 분할 층 필터(진단 옵션, 점수 불변, 후보 없으면 전체로 후퇴 → `stats.split.layer_fallback`)); `InputBisect(score="width", prepare_kw=None)`: `axis_of(box, root)`(정규화 폭 최대 축, 폭 0 제외, 없으면 None → `UNKNOWN(no_split_candidates)`), `children()`은 자식 상자 둘에 `prepare` 재호출(IBP + `inter="crown"` 전체 재계산) → `Domain.inter`; **개정 12차(F11, 9-α-2b): `InputBisect(score, prepare_kw, child_alpha=None)` — `child_alpha = {iters ≥ 1, min_L, max_depth, lr, granularity, layers}`이면 부모 L > min_L·자식 깊이 ≤ max_depth인 자식 prepare에만 `inter_alpha_iters = iters`, `child_alpha_stats{calls, skipped, time_s}` → `stats.inter.alpha_child`(켤 때만); None = 비트 동일**; `resolve_split(rule, input_dim)`: `"auto"` = 입력 ≤ `AUTO_INPUT_DIM`(16) → `InputBisect`, 아니면 `ActivationSplit` | `numpy` |
| `bab/loop.py` | §3.2 루프 | `bab(..., child_mode="candidates"|"attack", child_steps=0, retighten=None) -> BabResult(status, x_star, tree, stats)`; `retighten_domain(problem, domain, abstraction, inter, cfg)`(8d, DECISIONS -75·-77: `retighten={scope: next_layer|next_layer_cone|all_above, every_depth, min_L, chain, max_rows}` — 분할 뉴런의 영향권 행만 `CrownAbstraction.intermediate(rows=)`로 조각 안에서 다시 조여 `inter_override`에 좁아진 원소만 기록; F3 문턱은 부모 L, 원뿔 밖 제외, 교차 원소는 `crossed`로만 셈, R3에서는 연쇄 끔, `child_mode="attack"`이면 자식 공격 뒤·하한 앞; `stats.retighten{calls, rows, time_s, stabilized, improved, crossed, skipped_cap, config}`; 옵션 없음 = 비트 동일(`test_retighten_subset`); **기본 꺼짐, 미채택 옵션**); `_candidates(problem, child, cb, steps)`: L ≤ 0인 조각에서 하한 꼭짓점(`box.center − sign(A)·box.radius`, L을 결정한 행)·중심·`x_best` 투영을 `attack.base.objective`로 한 번에 평가 → k > 0이면 `_run_batch` k 스텝 → U ≤ 0은 `recheck` 뒤 `FALSIFIED(reason="candidate")`; `scope.split/split_rule/child_mode/child_steps`, `stats.split{rule, input_splits, activation_splits, max_input_depth}`, `payload.attack.candidates{checked, hits, rejected, steps, U_best, time_s}`, 트리 노드에 입력 분할 조각의 `box`·`input_splits`(R-15). **개정 12차(9-α-1·2b)**: `verify(..., inter_alpha_iters=0, inter_alpha_lr=0.1, inter_alpha_granularity="target", inter_alpha_layers=None, inter_alpha_child_iters=0, inter_alpha_child_min_L=−1.0, inter_alpha_child_max_depth=8)` — root prepare에만 중간 α(`split.prepare_kw`에는 넘기지 않음), 자식 α는 `InputBisect(child_alpha)`로만; `scope.inter_alpha` = None | {iters, lr, granularity, layers}, `scope.inter_alpha_child` = None | {iters, min_L, max_depth}(활성 분할이면 무시하고 `scope.inter_alpha_child_ignored = True`). **세션 07 추가**: `bab/verify(split_stats=True)` → `stats.split.{layer_hist, root_scores}`(9a -81, 기본 켬, 켬/끔 비트 동일); `verify(cand_extra, local_search, local_search_frac=0.05)` → `attack.candidates.extra`·`stats.local_search{evals, iters, U_start, U_best, time_s, hit, rejected, stop, start, budget_s}`, `_local_search`(root attack 뒤·root bound 앞, 사유 `local_search`; 9e -82·-90); `verify/bab(dump_open)` → `payload.open_domains/open_summary`(9b -83), `verify(split_layers=)`(9c), `stats.retighten.unstable_above_before/after`(호출 누적값, -83). **개정 10차: `verify(…, attack_first=True, sat_margin=0.0, sat_margin_scaled=False)`; `root_falsify(problem, attack, budget, attack_frac, astats, local_search, local_search_frac, local_search_batch, margin)`(F4 — root attack → local search 묶음, 같은 호출·같은 난수열), `bab(…, root_pre=None, sat_margin=0.0, sat_margin_scaled=False)`; attack_first면 지원 검사 → `root_falsify` → 반례면 `Result(FALSIFIED)`(payload bound {}, `stats.inter = {"method", "skipped": "attack_first"}`) → 아니면 prepare → `bab(root_pre)`; `scope.attack_first`; (F5, -99) `_accept_cex`(반례 판정 네 곳이 거치는 한 곳 — margin None/0이면 종전 `recheck`와 같은 호출)·`_margin_result`(판정 치환 한 곳), `stats.sat_margin{delta, scaled, shallow, min_m, replaced}`·`payload.shallow_counterexample{x, y, term, m, delta_eff}`(δ > 0일 때만 키); (F13) `stats.leaf.unstable_hist_proved`(잎이 증명한 domain 기준, `--leaf` 켤 때만); (F14) `scope.engine`** | `time`, 내부 |
| **`attack/base.py`** | **공통 목적·투영·재시작·결과형. `objective(problem, x) = min_k maxᵢ m_{k,i}(x)`(항 k 중 가장 위반에 가까운 것), `project(x, box) = clip(x, lo, hi)`(상자 투영 — ℓ∞ 공이 아니라 VNN-LIB 상자 그대로)** | `Attack.run(problem, domain, time_s=None, patience=20) -> Candidate(x, U, term) | None`; 공격 전 무작위 표본 `samples`개(512개씩 순전파, 시간 예산의 30 % 상한)의 최선점을 첫 시작점으로(-54); `Candidate.U = objective(x)`; U ≤ 0이면 후보 | `torch` |
| **`attack/fgsm.py`** | **한 스텝: x = project(x₀ − ε·sign(∇objective)), 재시작은 상자 안 무작위 시작점** | `Fgsm(restarts=1, seed=0, samples=20000)` | `torch` |
| **`attack/pgd.py`** | **반복 투영 경사(Madry 외 2018). 스텝 크기 = 상자 폭 × 비율, 재시작 k회, 조기 종료(U ≤ 0)** | `Pgd(steps=100, step_frac=0.01, restarts=5, seed=0, samples=20000)` | `torch` |
| **`attack/apgd.py`** | **적응 스텝·체크포인트·모멘텀(Croce & Hein 2020의 APGD를 상자 투영으로 옮김). 손실은 우리 objective(CE·DLR 아님)** | `Apgd(steps=100, restarts=1, rho=0.75, seed=0)` | `torch` |
| **`result.py`** | 결과 열거형·자료형, 재검증. **`recheck`: 상자 안(허용오차 R-06) + onnxruntime 순전파 y에서 어느 한 항 T_k가 전부 성립** | `Status`, `Result`, `recheck(problem, x, atol=1e-6) -> (bool, k)`; `env.git_commit` = 모듈 적재 시점 HEAD(+`dirty`)(9d -87 (3), 긴 실행 중 커밋해도 실행 코드가 찍힘); 예정(F14): `Result.scope.engine`(crown/lirpa)·`scope.arithmetic` 기록 규칙(§3.8); **개정 10차(F14): `DEFAULT_SCOPE = {"arithmetic": "float32, no directed rounding", "engine": "scratch"}` — `scope.engine`은 "scratch" 또는 lirpa의 "auto_LiRPA 5a098e8"** | `onnxruntime`(버전 고정), `json`, `platform`, `importlib.metadata` |
| `certificate.py` | 체커용 덤프 | `dump(tree) -> dict` | `json` |
| `reuse.py` | 재사용 산출물과 훅 | `spec_tree(tree)`, `prune`, `observed_scores`, `ConflictStore.add/subsumed/implied/inherit` | `json` |
| **`io/vnncomp.py`** | **`Result` → out.txt 텍스트(§3.6 표 3-5), 반례 S-식 `((X_i v) … (Y_j v))` 생성(Y는 onnxruntime 출력), instances.csv 읽기, `.onnx.gz`/`.vnnlib.gz` 투명 처리, 결과 CSV 집계** | `write_out(result, path, problem)`, `read_instances(csv) -> list[(onnx, vnnlib, timeout)]`, `run_benchmark(dir, opts) -> csv`, `benchmark_dir(name, year=None)`(8a: `benchmarks/_vnncomp<year>/benchmarks/<name>`, 버전 폴더가 여럿이면 가장 낮은 버전 = VNN-LIB 1.0; **8g: `DEFAULT_BENCHMARK_YEAR = 2026` — year 없음 = 2026 폴더, 없으면 2024 규칙으로 후퇴 + 이름마다 경고 1회, DECISIONS -72**), `benchmark_year_of(path) -> int | None`·`benchmark_commit(year) -> str | None`(git rev-parse, 캐시)·`benchmark_record(path)`·`benchmark_name(bench)`(버전 폴더면 부모 이름; `run_benchmark` CATEGORY·출력 이름용), `run_benchmark` CSV CONFIG 끝에 `bench_year=<연도>;bench_commit=<12자>`, result.json `env.benchmark_year/benchmark_commit/device`, `parse_ce`(1.0 S-식·2.0 텍스트 형식 모두) | `gzip`, `csv`, `onnxruntime` |
| **`run.py`** | CLI | `main()` — `--abstraction ibp|crown|zono --leaf none|z3|milp --backend --attack none|fgsm|pgd|apgd --alpha-iters --alpha-child-iters(8h) --inter ibp|crown|zono --zono-fold/--no-zono-fold --zono-chunk --zono-crown-layers(8c) --retighten "scope=…,every=…,min_L=…,chain=…,max_rows=…"(8d) --device cpu|cuda|cuda:N(8f; CUDA 없으면 error no_cuda, 종료 코드 1) --year(8g) --split auto|input|activation --child-mode --child-steps --timeout --max-domains --init-tree --conflicts-from --vnncomp-out out.txt`; `verify(..., device="cpu")`·`run_instance(..., device="cpu")`는 `set_device` 1회; `presets_to_opts`는 cpu가 아닐 때만 `device` 키; **개정 10차: `--attack-first/--no-attack-first`(F4, 기본 on; `presets_to_opts`는 끌 때만 키), `--sat-margin δ`(F5, 기본 0)·`--sat-margin-scaled`(δ_eff = δ·(1+‖y‖∞); δ > 0일 때만 키), `run_instance(attack_first, sat_margin, sat_margin_scaled)`; 개정 12차: `--inter-alpha-iters N --inter-alpha-lr --inter-alpha-granularity target|shared --inter-alpha-layers 3,4,5,6`(F10-α)·`--inter-alpha-child-iters K --inter-alpha-child-min-L --inter-alpha-child-max-depth`(F11), 모두 기본 0 = 비트 동일, 프리셋 불변(-113 ③ — GPU 실행에서만 인자로 명시)** | `argparse`, `logging` |
| **`scripts/*.sh`** | **VNN-COMP 규약 스크립트(부록 B.6). `run_instance.sh`는 `run.py --vnncomp-out`를 부르는 한 줄** | — | bash |
| `server/app.py` | `POST /verify`, `GET /examples`, `GET /health` | — | `fastapi`, `uvicorn` |
| **`scripts/presets.json`(개정 10차 추가 항목)** | **벤치마크 이름 → run.py 옵션. 추가: `cifar100_2024`·`tinyimagenet_2024`(-100 — `yolo_2023` 꼴: α 20·β 20·activation·후보점 k = 0·표본 5,000·local search 끔), 대회 접미 `default_vnncomp`·`acasxu_2023_vnncomp`·`yolo_2023_vnncomp`·`test_vnncomp`(-99 — 기본 + `--sat-margin 1e-4 --sat-margin-scaled`). `linearizenn_2024`는 이름 없음 → `default`** | — | — |
| **`tests/conftest.py`(개정 10차, F6 — -97)** | **기준 플랫폼 판별과 플랫폼 허용오차 한 곳** | **`REFERENCE_PLATFORM`(환경 변수 `NN_VERIFIER_REFERENCE_PLATFORM`=1/0, 없으면 `platform.system()=="Windows"`), `PLATFORM_TOL`(표 B-3a), `assert_platform_close(actual, desired, kind, what="")`(기준이면 비트 동일, 아니면 허용오차), `REFERENCE_ONNXRUNTIME = "1.30.0"`** | `pytest`, `numpy`, `platform` |

**표 B-3a. `tests/conftest.py PLATFORM_TOL`(개정 10차, F6 — DECISIONS -97).** 값은 (rtol, atol)이다. 비기준 값은 모두 pad 1e-5·(1+|b|)(-45) 안이라 건전성 주장은 바뀌지 않는다. 건전성 테스트(`test_sound_grid`·`test_lp_dominates_crown`·`test_inter_f32_pad`·`test_bab_sound`)에는 허용오차를 두지 않는다.

| 키 | 대상 테스트 | 기준 플랫폼(Windows, 고정판) | 비기준 플랫폼 |
|---|---|---|---|
| `forward_batch` | `test_coverage_net_vs_ort`(배치 vs 한 점씩 순전파) | (1e-6, 1e-6) — 종전 | **(1e-5, 1e-6)** |
| `cone_float32` | `test_inter_cone[float32]`(원뿔 켬/끔 중간 구간·L) | 비트 동일 | **atol 1e-6** |
| `cone_float64` | `test_inter_cone[float64]` | 비트 동일 | **atol 1e-12**(-92에 없던 항목) |

장치 축은 아직 판별하지 않는다(device=cuda를 비기준으로 볼지는 B-결정 3, §8.2 (x)).

**표 B-3b. 개정 13차 — HANDOFF-13·14가 바꾼 시그니처·자료구조(2026-10-28, 14-6 취합).** 표 B-3의 해당 행은 그대로 두고 변경분만 여기 모은다. 기본값은 전부 종전과 비트 동일(옵션·추가 분기)이고, ReLU 망의 역전파 식·커널 순서는 바뀌지 않았다(`test_act_relu_identical`, G1). -128 두 건은 2026-10-20 제안이었고 **2026-10-28 사람 확인(-159 (3))**으로 사양에 반영되었다.

| 모듈 | 변경(출처) | 시그니처·규칙 |
|---|---|---|
| `attack/base.py` | H-13 13-2 attack 2단계(-128 (a), 사람 확인 2026-10-28 -159) | `Attack.run(problem, domain=None, time_s=None, patience=20, state: AttackState \| None = None, max_steps: int \| None = None) -> tuple[Candidate \| None, AttackState]`(종전 `-> Candidate \| None`); `Attack._run_batch(problem, x0, lo, hi, gen, deadline, state=None, max_steps=None) -> (xb, Ub, tb, bstate)`; `AttackState` = 표본 진행·cpu Generator 상태·재시작 번호·개선 카운터·누적 스텝·열린 재시작의 반복 텐서. 기본값(state·max_steps None, `attack_stage1_frac` 0)은 비트 동일(`test_stage1_off_identical`) |
| `abstraction/crown.py` | H-13 13-1 F9b(-128 (b), 사람 확인 2026-10-28 -159) | `CrownAbstraction(alpha_iters, beta_iters, lr, alpha_child_iters, opt_dtype=torch.float64)` — 탐색(α·β 반복) dtype; 최종 평가는 float64 1회. `scope.opt_dtype`(항상), `payload.bound.opt_dtype·opt_final_s`(float32일 때만), `scope.arithmetic += "; opt=float32, final=float64"`. 딸린 F9b-2~F9b-5(OOM 재시도·얇은 보관·최종 평가 chunk + `bound_batch(deadline)`·chunk 사이 deadline, `--no-deadline-cut`) |
| `bab/loop.py` | H-13 13-2 | `root_falsify(..., attack_stage1_frac=0.0)`·`root_stage2(...)`·`bab/verify/run_instance(..., attack_stage1_frac=0.0)`; `stats.attack.stage1_s·stage1_hit·stage1_stop·skipped_stage2`(> 0일 때만), `scope.attack_stage1_frac`(항상) |
| `abstraction/base.py` | H-14 14-1 A(-150) | `ACT_OPS = ("Relu", "Sigmoid")` · `act_inputs(graph)`(ReLU 망에서는 `relu_inputs`와 같은 목록 — α·intermediate·zono 층 목록이 이것을 씀; β·분할 층 번호는 `relu_inputs` 그대로) · `act_op(node)` · `act_live(op, l, u)`(ReLU l < 0 < u / Sigmoid 폭 > 0) · `interval_forward` Sigmoid = (σ(l), σ(u)) · `cone_mask` Sigmoid 통과 · **`sigmoid_relaxation(l, u, alpha) -> (lam_lo, icpt_lo, lam_up, icpt_up)`**(u ≤ 0 볼록: 하한 접선·상한 현 / l ≥ 0 오목: 하한 현·상한 접선 / 혼합: 현 기울기 k ≤ σ′(끝점)이면 현, 아니면 끝점 통과 접선의 접점 t_*·t*(40회 이분법, 건전한 쪽 괄호 끝) — 접점 α ∈ [0, 1]: 순수 구간 t = l + α(u − l), 혼합 t_lo = l + min(2α, 1)(t_* − l) · t_up = u − min(2(1 − α), 1)(u − t*); 0.5 = CROWN 기본) · **`_back_act(node, lam, inter, graph, opts, relax)`**: Λ⁺·lam_lo + Λ⁻·lam_up, 상수항 Λ⁻·icpt_up (+ Λ⁺·icpt_lo가 None이 아닐 때만) — ReLU는 `_relu_relax`(= `relu_relaxation`, icpt_lo None → 항 생략)로 호출해 종전 `_back_relu`와 식·커널 순서 동일(K = 1·K > 1 분기 그대로); `BACKWARD["Sigmoid"] = _back_sigmoid` |
| `abstraction/base.py` | H-14 14-2 B(-152) | `apply_abs` \|W\| 튜플에 ConvTranspose · **`_back_convT(node, lam, …)`**: Λ_in = conv2d(zero_pad(Λ_out, (l, r, t, b)), W, stride s)(padding 0; full = conv_transpose2d(x, W, s, op)의 x 전치가 conv2d(·, W, s)이고 ONNX pads는 full의 가장자리 자르기이므로 Λ를 0으로 되채움), 상수항 Σ_{h,w} Λ·b, 출력 길이 ⌊((H_in−1)s + op)/s⌋ + 1 = H_in 검산 분기 · `cone_mask` 같은 전치 · `BACKWARD["ConvTranspose"]`; zono는 `_lin`/`apply_abs`로 자동 |
| `abstraction/crown.py` | H-14 14-1 A | α 대상 = `act_inputs`; 초기값 `_alpha_init` ReLU 0 · Sigmoid 0.5; Sigmoid 접점 α는 ReLU α와 **같은 dict**(이름 = Sigmoid 입력 텐서, [0,1] clamp)에 넣어 `bound_batch`·Domain 상속·clamp를 그대로 씀(전달서 ⑦ "별도 키 `alpha_act`"와 다른 구현 선택, 결과 동등); `intermediate` 층 목록 = `act_inputs`(Sigmoid 층은 폭 > 0 원소 전부 조임, rows 2·n) |
| `abstraction/zono.py` | H-14 14-1 A | `_deepz_sigmoid(l, u) -> (λ, c0, e)`: λ = min(σ′(l), σ′(u)), c0 = (σ(l)+σ(u) − λ(l+u))/2, e = (σ(u)−σ(l) − λ(u−l))/2 ≥ 0 — [DeepZ(Singh 외 2018)](https://papers.nips.cc/paper/8278-fast-and-effective-robustness-certification) 띠; fold (λc + c0, λG, λr + e), DeepZ는 e > 0 원소마다 새 생성자; 구간 계산 대상 `act_inputs` |
| `model/graph.py` | H-14 14-1·14-2·14-3 | `_normalize` Sigmoid; Tanh는 적재 루프 `_tanh_nodes`가 세 노드(`<out>__x2` Affine scale 2 · `<out>__sig` Sigmoid · `<out>` Affine scale 2 shift −1, `params["orig"]="Tanh"`)로(-150; I-20); `apply_node` `torch.sigmoid`; `receptive_next` Sigmoid 원소별 통과(지시 텐서에 σ를 적용하면 σ(0) = 0.5라 비영 패턴이 깨짐) · `_convtranspose`(W (C_in, C_out, k, k)·b·strides·pads·output_padding; 거부 이름 세분 `ConvTranspose(nd\|group/dilation\|auto_pad\|output_shape\|output_padding\|var params)`), `apply_node` = `conv_transpose2d(x, W, b, stride, output_padding)`(padding 0) 뒤 `[t : H−b, l : W−r]` 자르기(onnxruntime 대조 ≤ 1.9e−6), `_fold_batchnorm` ConvTranspose 허용(채널 축 `W.shape[1]`: `W[:, c] ← W[:, c]·a[c]`), `LINEAR_OPS`에 추가 · `_normalize_forward_only`: Sign; Softmax(axis 속성, opset ≥ 13 기본 −1·< 13은 1, 배치 축이면 `Softmax(batch axis)`); MaxPool(2-D·ceil 0·dilation 1·auto_pad NOTSET·pads < kernel, 아니면 `MaxPool(other)`; −inf pad 뒤 `max_pool2d`); Upsample(nearest·상수 scales·scales[0:2] = 1·정수 배율, `repeat_interleave`; 아니면 `Upsample(other)`; Resize는 범위 밖); `apply_node` Sign = `_SignSTE`(forward `torch.sign`, backward 항등 — [Bengio 외 2013](https://arxiv.org/abs/1308.3432)); 모양 추론이 이 op들을 지나 뒤 BN은 Affine, Reshape/MatMul 차원이 풀림; `receptive_next`는 forward-only op에서 NotImplementedError(attack-only에서는 닿지 않음) |
| `bab/split.py` | H-14 14-1 ⑧⑨(H14-8; **-155 보류**) | `effective_input_dim(box)` = 폭 > 0 차원 수; `resolve_split(rule, input_dim, graph=None)`: `"auto"`의 입력 차원 = **실질 차원**(선언 아님), ReLU 0개 망(`relu_inputs` 빔)에서 activation(auto 포함)은 `InputBisect`로 후퇴(`fallback_reason="no_relu"`; 종전은 `ActivationSplit.children` = [] → `UNKNOWN(no_split_candidates)`). 부작용: collins_rul·metaroom의 auto가 input으로 바뀜(-155, H-15 A/B 뒤 규칙·문턱 결정) |
| `bab/loop.py` | H-14 14-1·14-3(-151·-156) | scope 키 `split_input_dim{declared, effective}`(auto이고 선언 ≠ 실질일 때)·`split_fallback`("no_relu"일 때) · **`attack_only(problem, attack, budget, scope, t0, fo, ms, …)`** — `verify`가 scope를 만든 직후 `check_support`를 불러 `ForwardOnly`면 들어감(`Unsupported`는 종전 ERROR 경로): 뿌리 공격(예산 = timeout **전체**, 표본 시작점, 2단계 없음, patience 없음 `ATTACK_ONLY_PATIENCE`) → 후보 → `_accept_cex`(recheck, sat_margin 규약 그대로) → `FALSIFIED("attack")` / `UNKNOWN("no_abstraction")`; tightening·bound·BaB·local search·잎 호출 없음; **verified 절대 없음**; 위반 항 없는 명세도 UNKNOWN; `--attack none`이면 UNKNOWN. `scope.mode = "attack_only"`, `scope.forward_only_ops`, `payload.forward_only_ops`, `stats.inter.skipped = "attack_only"`, `stats.domains = 0`, `payload.bound = {}` · **`softmax_logit_surrogate(problem) -> Problem \| None`**: 출력 노드가 Softmax(마지막 축)이고 모든 위반 항의 모든 행이 "두 성분·같은 크기·부호 반대·d = 0"(argmax 명세)이면 softmax 입력 z를 출력으로 하는 같은 명세의 Problem(y_j ≥ y_c ⇔ z_j ≥ z_c — 위반 집합 동일; recheck는 원 ONNX·원 명세); `scope.attack_surrogate` = "softmax_logits" \| None(I-21) |
| `prepare.py` · `run.py` | H-14 14-3 | `support_result`: `ForwardOnly` → `Result(UNKNOWN, no_abstraction, payload.forward_only_ops, scope.mode)`; `run_instance`: 지원 검사에서 ForwardOnly는 통과(verify가 처리) |
| `io/vnncomp.py` | H-14 14-0(-154 (1)) | `read_instances(csv, missing_ok=True)` — 없는 onnx/vnnlib는 경로 그대로 돌려 `_run_one`에서 `error exception:FileNotFoundError` 행(인스턴스 수 유지); `missing_ok=False`면 종전 예외 |
| `scripts/presets.json` | H-14 14-2(항목 추가, 값 불변) | `cgan2026_s1` = `default` + `--attack-stage1-frac 0.2`(14-5 비교 짝; 짝 결과 중립 → CPU `default` 0.0 유지 **확정** -159 (4)). `dist_shift_2023`·`cgan2026`·`traffic_signs_recognition_2023`는 항목 없음 → `default` |
| `scripts/tools/*` | H-14 14-0(-154 (2)(3))·14-3(-156 (5)) | `vnncomp_truth.cases_any`(지원 밖 op 뒤 출력 모양을 모르는 망은 onnxruntime 영입력 출력 크기로 n_out)·`longpath()`(`\\?\` 접두, Windows MAX_PATH); `scoring_9f._longpath`·`variant_dir`(가장 긴 경로 > 255자면 사본 폴더 `v<sha1 6자>`)·주최 측 `check_path_for` 감쌈·error 행의 빈 PREPARE_RUNTIME → 0(f3c5fcb, 임시 — `_run_one` 쪽 수정은 H-15 -157 (3)); `support_table.py`: forward-only op는 `op(forward-only)` 표시·참가 허용(`지원(attack-only)`), 일부 망만 없는 벤치마크는 참가 가능(전부 없을 때만 차단), 없는 망의 vnnlib 차원 미확인은 파싱 실패 아님; `chain_9f.BENCH_SETS["h14"]` |

**표 B-3c. 개정 14차 — HANDOFF-15가 바꾼 시그니처·자료구조(2026-11-02, 15-6 취합).** 표 B-3·B-3b의 해당 행은 그대로 두고 변경분만 모은다. 새 인자의 기본값은 전부 종전 동작(identity·apgd·sample·lattice 없음·cfg 없음)이라 계산은 비트 동일이다(G1: `test_ste_default_identical`·`test_lattice_default_identical`·`test_attack_cfg_default_identical` + 기존 동일성 테스트 소스 수정 없이 통과). 기본 경로에서 새로 생기는 결과 키는 `scope.attack_cfg`(전 키 정규 문자열)와 시간 예산 모드 공격의 `payload.attack.history`·`last_improve_r`·`last_improve_s`(기록 전용)뿐이다. 판정·하한 계산 경로(abstraction·BaB)는 바뀌지 않았다.

| 모듈 | 변경(출처) | 시그니처·규칙 |
|---|---|---|
| `model/ste.py`(새) | H-15 15-1 (a)·15-2-fix(-161) | `STE_MODES = ("identity", "clip", "clip-median", "clip-ibp")` · `parse_ste(spec) -> (mode, value)`(`identity` · `clip:<eps>` 고정 폭 · `clip-median:<frac>` 층별 폭 = frac × median\|z\| · `clip-ibp[:<frac>]` 첫 Sign 층은 IBP 마스크, 깊은 층은 clip-median, 기본 frac `IBP_DEEP_FRAC` = 0.1) · `ste_spec(mode, value)`(정규 문자열) · `sign_roles(graph) -> (first, passthrough)`(첫 층 = 조상에 Sign 없음; 항등 통과 = Affine만 거슬러 Sign에 닿는 Sign, 즉 `Sign→Add(0.1)→Sign`의 둘째) · `ibp_keep(graph, box, first)`(첫 Sign 입력 조상 부분 그래프에 `interval_forward` 1회, 0 ∈ [l, u] 마스크) · `SteConfig(mode, value, first, passthrough)`: `bind(box)`(상자 sha1 키 캐시 — `Attack.run` 시작에서 뿌리 상자로 1회), `apply(node, x)` — **입력이 `requires_grad`가 아니면 폭·마스크 계산 없이 `_SignSTE.apply(x)`**(15-2-fix; 표본 평가·recheck forward의 median 비용 제거, 값 = `torch.sign` 동일) · `set_ste(graph, spec) -> SteConfig \| None`(identity면 `graph.ste = None`) |
| `model/graph.py` | H-15 15-1 (a) | `Graph.ste: SteConfig \| None = None`(compare=False); `Graph.run`은 `ste is not None and op == "Sign"`일 때만 `ste.apply` · `_SignSTE.apply(x, width=None, keep=None)`: 순전파는 늘 `torch.sign`; 둘 다 None이면 종전 backward(기울기 그대로), 아니면 g × (\|x\| ≤ width) × keep(1/width 배율 없음) |
| `attack/adam.py`(새) | H-15 15-1 (b) | `ADAM_DEFAULT = (0.25, 0.99)` · `parse_attack_step(spec) -> ("apgd", None) \| ("adam", (lr_frac, decay))`(`adam`만 주면 기본값) · `AdamStep(Attack)._run_batch(problem, x0, lo, hi, gen, deadline, state=None, max_steps=None)` — lr = (hi − lo)/2 × lr_frac(성분별), 매 스텝 `project` 후 lr × decay, β (0.9, 0.999)·eps 1e-8·편향 보정; `AttackState.batch`에 Adam 상태(exp_avg·exp_avg_sq·lr·step)를 넣어 13-2 resume 호환. `Apgd._run_batch`는 불변 |
| `attack/lattice.py`(새) | H-15 15-3 T2(-163) | `LATTICE_DEFAULT = (0.5, 4, 192)` · `LatticeConfig(frac 0.5, k 4, pix 192, stall 6, rand_after 2, multi 8, perturb 8)`(CLI는 frac·k·pix만) · `parse_lattice(spec) -> LatticeConfig \| None`(None·''·'off'·'none' → None) · `lattice_spec(cfg)`('0.5,4,192') · `lattice_ok(lo, hi)`(상자 lo·hi 정수 ∧ 최대 폭 ≥ 2) · `lattice_search(problem, starts, lo, hi, gen, deadline, cfg, eval_batch)`: 시작점마다 반올림·clamp → 화소 묶음의 후보 {x−1, x+1, lo, hi} 배치 평가 → 최소 U 채택(서로 다른 화소 상위 multi개 동시 적용 점이 더 좋으면 그것) → 연속 무개선 stall이면 전체 sweep(1화소 국소 최소 확정) → 시작점 소진 뒤 마감까지 ILS(perturb개 화소 무작위 정수 → 재하강); stop found \| time; stats starts·steps·accepted·multi_accepted·sweeps·ils_rounds·evals·U_best·time_s·stop |
| `attack/base.py` | H-15 15-1 (c)·15-3·15-5(-161·-163·-158 (2)) | `Attack.__init__(restarts=1, seed=0, samples=20000, lattice: LatticeConfig \| None = None)` · `Attack.init`("sample" \| "vertex") · `_vertex(lo, hi, gen)`(`torch.where(rand < ½, hi, lo)`, 폭 0 성분 고정; 시간 모드 r = 0은 종전 시작점, r ≥ 1 꼭짓점) · **격자 phase**: `lattice`가 있고 시간 예산 모드·state None·max_steps None·`lattice_ok`일 때만 경사 마감 = t0 + (1 − frac)·time_s, 재시작마다 `_topk_push`로 `AttackState.topk`(≤ k, U 오름차순) 갱신, 경사가 `time`으로 끝나고 U > 0이면 `_lattice_phase(problem, st, lo, hi, gen, deadline, lat, t0)` → 더 좋으면 `self.best` 교체, U ≤ 0이면 stop `found_lattice`; `last_stats["lattice"]`(돌았을 때만) → `payload.attack.lattice` · **개선 이력**: `AttackState.history: list[{"r", "t_s", "U"}]` + `_note_improve(st, r, t0, U)`(직전 기록보다 U가 작을 때만 append, t_s = 모든 leg 누적 경과 초 소수 3자리; 기록 지점 = 일반 재시작·끊긴 재시작 중간 최선·표본 반례(r = 0)·격자 개선) · 시간 예산 모드 `last_stats`에만 `history`(사본)·`last_improve_r`·`last_improve_s`(고정 재시작 모드는 키 없음). 시간 값은 `_s`로 끝나는 키에 둠(결과 비교 헬퍼의 시간 키 제거 규약) |
| `attack/__init__.py` | H-15 15-1·15-3 | `ATTACK_INITS = ("sample", "vertex")` · `make_attack(name, *, seed=0, samples=20000, step="apgd", init="sample", lattice=None) -> Attack` — step `adam:…`은 `--attack apgd` 자리를 `AdamStep`으로(다른 공격과는 ValueError); 기본이면 종전 `ATTACKS[name](seed, samples)` |
| `attack/config.py`(새) | H-15 15-4(H15-1, -163 ①②) | `AttackConfig(method="apgd", init="sample", step="apgd", ste="identity", lattice=None, loss="auto", fallback_on_zero_grad=False, stage1_frac=0.0)`(frozen dataclass; 필드 기본값 = 종전 CLI 기본값) · `parse_attack_cfg(spec) -> dict`(쌍 구분 쉼표는 다음 토큰이 `key=`일 때만 — 정규식 `,(?=[a-z_][a-z0-9_]*=)`로 `step=adam:0.25,0.99`·`lattice=0.5,4,192` 안 쉼표 보존; 끝 쉼표·모르는 키·중복 키·틀린 값 ValueError) · 값 정규화 `norm_method`·`norm_init`·`norm_step`·`norm_ste`·`norm_lattice`·`norm_loss`·`norm_fallback`·`norm_stage1`(종전 parser 재사용, 멱등) · `AttackConfig.from_flags(method, init, step, ste, lattice, stage1_frac, cfg_spec)`(개별 값 위에 cfg 덮어쓰기 — cfg 우선) · `spec`(전 키 고정 순서 정규 문자열) · `diff_spec`(기본 아닌 키만) · `is_default`. **예약 키**: `loss`는 `LOSSES = ("auto",)`만, `fallback_on_zero_grad`는 false만(구현 H-16). 사양 HANDOFF-15 §0 15-4의 필드 목록에 `lattice`를 더함(15-3 결과 뒤) |
| `run.py` | H-15 15-1·15-3·15-4 | `--ste identity\|clip:<eps>\|clip-median:<frac>\|clip-ibp[:<frac>]`(기본 identity) · `--attack-step apgd\|adam:<lr_frac>,<decay>`(기본 apgd) · `--attack-init sample\|vertex`(기본 sample) · `--attack-lattice <frac>[,<k>[,<pix>]]`(기본 생략 = 없음) · `--attack-cfg key=val,…`(키 method·init·step·ste·lattice·loss·fallback_on_zero_grad·stage1_frac; parse 시 검사, 원문 보존; 개별 플래그와 함께 주면 순서와 무관하게 **cfg가 이김**) · `run_instance(..., ste="identity", attack_step="apgd", attack_init="sample", attack_lattice=None, attack_cfg=None)`이 `AttackConfig.from_flags`로 실효 cfg를 만들어 `set_ste`·`make_attack`·`attack_stage1_frac`에 그 필드만 씀 → `verify(..., attack_cfg_spec=acfg.spec)` |
| `bab/loop.py` | H-15 15-1·15-3·15-4·15-5(-158 (3)) | `attack_cfg_scope(problem, attack) -> dict` — scope 키 `attack_ste`·`attack_step`·`attack_init`·`attack_lattice`는 **기본이 아닐 때만** · `verify(..., attack_cfg_spec: str \| None = None)` → `scope["attack_cfg"]`(기록 전용; 종전 `scope["attack"]` = 방법 이름 문자열은 불변, -163 ①) · `_attack_leg`는 뿌리 공격(domain None 또는 depth 0)일 때만 `history`·`last_improve_*`를 `payload.attack`에 복사(child_mode "attack"의 하위 조각 공격이 덮지 않게; resume leg는 누적값으로 교체) · **attack-only scope 정리**: `ATTACK_ONLY_SCOPE_DROP`(33키 — abstraction·inter·inter_dtype·cone·zono·inter_layers·alpha_iters·alpha_child_iters·beta_iters·split·split_rule·child_mode·child_steps·child_attack·max_domains·split_fallback·split_input_dim·engine·retighten·inter_alpha·inter_alpha_child·inter_alpha_child_ignored·cand_extra·local_search·split_layers·split_layers_ignored·opt_dtype·batch_k·attack_first·attack_stage1_frac·deadline_cut·dump_open·leaf)를 제자리에서 빼고 `scope["arithmetic"] = ATTACK_ONLY_ARITHMETIC`("model float32; attack-only (no bound propagation); counterexample recheck onnxruntime float32; no directed rounding", cuda면 tf32/cudnn 문구 덧붙임). ReLU 경로 scope 불변. `ATTACK_ONLY_PATIENCE = 10⁹` 불변(-164 (1) 기각 제안) |
| `io/vnncomp.py` | H-15 15-1·15-3·15-4 | `presets_to_opts(category, presets_path=PRESETS, device=None, extra_args=None)` — `extra_args`(기본 None = 종전)는 프리셋 인자 뒤에 덧붙이는 run.py 인자(`bench_run --extra-args`); `ste`·`attack_step`·`attack_init`·`attack_lattice` 키는 기본이 아닐 때만; **`--attack-cfg`가 있으면 실효 cfg를 개별 키로 풀어** 같은 규칙으로 넣음(`attack_cfg` 키는 없음 — CONFIG 열이 `--extra-args` 실행과 같은 꼴) |
| `scripts/presets.json` | H-15 15-4(-162·-163, 항목 추가, 기존 값 불변) | `traffic_signs_recognition_2023` = `default` + `--attack-cfg ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5` → `presets_to_opts` 결과 `{ste: clip-ibp, attack_step: adam:0.25,0.99, attack_lattice: 0.5,4,192, …default}`. 항목 수 18 → 19(`_comment` 포함 20) |
| `scripts/tools/*`(H-15) | H-15 15-1~15-5 | `bench_run.py --extra-args "<run.py 인자>"`(프리셋 값 불변 측정) · `attack_compare_bench.py --cfg '<ste>\|<step>\|<init>'`(attack-only 흉내 측정기, verify 경로 아님) · 체인 `h15_T1_chain.py`·`h15_152_chain.py`·`h15_153_chain.py`·`h15_155_chain.py`(O1: 분리 프로세스·`>>`·lock·STOP·cap·resume) · 표 `h15_T1_table.py` · 탐침 `h15_probe_signnet.py` |
| `abstraction/ops/registry.py`·`catalog.py`(새) | H-17 17-1 R1(-184) | `OpSpec(name, engines, kind, leaf, ibp, crown, zono, zono_relax, cone, live, alpha_init, reads_inter)`(frozen) · `register_op(spec)`(중복 등록 ValueError) · `on_register(fn)`(이미 등록된 것에도 호출 — `base.BACKWARD`를 어느 import 순서에서도 채움) · `REGISTRY`(등록 순서) · `ops_where(pred)` · `spec_of(op)`. `catalog.py`가 op 모듈 25개를 표 순서(SUPPORTED_OPS 20 → Mul2 → forward-only 4)로 import; `base.py`는 모듈 끝에서 catalog를 불러 등록을 보장. kind = linear·activation·structure·select·forward_only |
| `abstraction/ops/<op>.py`(새 25 + `_select.py`) | H-17 17-1 R1 | 종전 `base.py`의 `_back_*`·`relu_relaxation`·`sigmoid_relaxation`·`_sigmoid_tangent_root`·`mccormick_planes`·`selection_index`·`_back_select`와 `zono.py`의 `_deepz`·`_deepz_sigmoid`, `interval_forward`·`cone_mask`·zono `_forward`의 op 분기를 **식 그대로**(AST 동일) 옮김. 활성은 `zono_relax(l, u) → (λ, shift, err, mask)`(ReLU (λ, μ, μ, unstable) · Sigmoid (λ, c0, e, e > 0))를 zono.py의 공통 fold/새 생성자 코드가 씀; 구조 op(Add2·Concat·Mul2)는 `zono(ctx, node, name, numel)`(`zono._ZonoCtx`). `base.py` 호환 재수출은 `_COMPAT` + 모듈 `__getattr__`(지연: `relu_relaxation`·`sigmoid_relaxation`·`mccormick_planes`·`_back_*`·`selection_index`·`ACT_OPS`·`SELECT_OPS`), `act_ops()`·`act_live`(spec.live)·`stack_inputs`(spec.reads_inter)는 등록을 읽음. `base.py` 903 → 641줄 |
| `model/support.py`·`model/errors.py`(새) | H-17 17-1 R1 | `SUPPORTED_OPS = (n for n in _ORDER if 세 엔진 전부)`·`PARTIAL_OPS`(일부 엔진)·`FORWARD_ONLY_OPS`(kind forward_only)·`LEAF_OPS`(spec.leaf, `_ORDER` 순서 — 집합은 종전과 같음, 순서만 Gemm·MatMul·Relu·Flatten·Reshape·Affine·Add2) 전부 등록에서 생성, import 시 assert로 종전 표와 대조. 예외 `Unsupported`·`ForwardOnly`는 `errors.py`로 옮기고 재수출(클래스 동일); `graph.py`는 `FORWARD_ONLY_OPS`를 호출 시점에 읽음(`_forward_only_ops()`) |
| `options.py`(새) · `run.py` · `bab/loop.py` | H-17 17-3 R3(-184 H17-5) | `VerifyOptions(bound: BoundOptions, bab: BabOptions, attack: AttackConfig, local_search: LocalSearchOptions, budget: BudgetOptions, seed, samples, device, attack_cfg_arg)` · `from_kwargs(**run_instance 키워드)`(모르는 키 TypeError; 공격 플래그는 `AttackConfig.from_flags` 같은 호출) · `flat()`(같은 dict로 왕복) · `to_verify_kwargs()`(verify 키워드 인자 종전 값 그대로) · `FLAT_KEYS`. `run_instance(..., options=None)`: options가 없으면 개별 키워드로 만들고(CLI·`presets_to_opts`·`bench_run`·체인 호환) 본문은 종전 지역 이름 그대로; `main()`은 `FLAT_KEYS`로 CLI 인자 → options. `verify(..., options=None)`: options가 오면 `to_verify_kwargs()`로 펴서 같은 경로(loop 내부 인자 목록은 R2, H-19). CLI 64개 인자·프리셋 출력(`results/17/presets_opts_pre_R3.json` 19개 스냅샷)·scope 키 불변 |
| docstring(전 모듈) | H-17 17-2 R4 | 모듈 docstring = 보장/비보장(종전 본문 유지) + **Basis 블록**(Literature 저자·연도·arXiv/DOI·절 / Our variant / Reference code “idea only” / History 번호만) — ops/ 전부 · abstraction/{base,crown,ibp,zono,lirpa} · attack/{apgd,adam,lattice,base} · model/ste · bab/{loop,split,search} · spec/vnnlib2 · model/compose; `ruff check`(E4·E7·E9·F·W, pyproject) 통과; 서식은 `ruff format` line-length 150(커밋 4e1552e, `.git-blame-ignore-revs`) |

**표 B-3d. 개정 15차 — HANDOFF-16이 바꾼 시그니처·자료구조(2026-11-05, 16-5 취합).** 표 B-3·B-3b·B-3c의 해당 행은 그대로 두고 변경분만 여기 모은다. 기본값은 전부 종전과 비트 동일(옵션·추가 분기; G1 = ACAS 186 판정 동일·TinyYOLO prop_000375 L_root 비트 동일, EXPERIMENTS #16-2b·#16-2c·#16-6). deadline 전달(16-2 (b))과 반례 우선 recheck(16-2 (c′))는 옵션이 아니라 **항상 켬**이고, deadline 미도달·후보 비위반이면 계산·키가 종전과 같다. 국소 탐색·보폭 옵션(16-6)은 기본 꺼짐. 프리셋 값은 바뀌지 않았다(-181·-182 제안 상태).

| 모듈 | 변경(출처) | 시그니처·규칙 |
|---|---|---|
| `abstraction/crown.py` | H-16 16-2 (b)(-157 (1)·-166 H16-6·-172 (1)) | `CrownAbstraction.intermediate(problem, inter_ibp, masks, batch, …, fp_check=0, deadline: float \| None = None) -> Inter` — deadline = `time.perf_counter()` 절대값. **층 시작 전과 층 안 행 배치(batch행 × 2) 사이**마다 시계를 읽어 ≥ deadline이면 그 자리에서 멈춤(층 경계가 아니라 배치 경계, -172 (1)): 처리한 행은 교집합 결과, 미처리 행·뒤 층은 넘겨받은 구간(IBP 또는 zono) 그대로(둘 다 건전 → 결과 건전, L만 덜 조여짐), 멈춘 뒤 어느 층도 다시 조이지 않음. 기록은 멈췄을 때만: 층별 `"deadline": True`(통째로 건너뛴 층, `skipped` True·`tightened` False)·`"deadline_rows_skipped"`(부분 처리 층), `Inter.stats["deadline"] = {hit: True, layer, rows_skipped, layers_skipped}`. 미도달이면 시계 읽기만 더함(stats 불변). `rows=` 호출(8d 조각별 재조이기, `bab/loop.py` 재조이기 경로)은 deadline을 넘기지 않음(종전) |
| `prepare.py` | H-16 16-2 (b) | `prepare(problem, abstraction, leaf=None, inter=…, …, inter_fp_check=0, deadline: float \| None = None) -> tuple[Problem, Inter] \| Result` — inter "crown"과 zono + `zono_crown_layers` 혼합의 `CrownAbstraction.intermediate`에 그대로 전달. IBP·zono 자체는 한 번 지나는 계산이라 deadline을 보지 않음. None = 비트 동일 |
| `bab/split.py` | H-16 16-2 (b) | `InputBisect.deadline: float \| None = None`(속성, 생성자 인자 아님) · `InputBisect.deadline_stats = {"hits": 0}` — `children`이 자식 `prepare` 인자에 `deadline=float(self.deadline)`을 넣음(None이면 넣지 않음 = 비트 동일); 자식 `Inter.stats`에 `deadline` 키가 있으면 `hits += 1`. 직접 만든 객체·`bab` 직접 호출은 None |
| `bab/loop.py` `verify` | H-16 16-2 (b)(-157 (1)·-172 (2)) | 새 인자 없음 — 종전 `deadline_cut`(F9b-5, 기본 True) 스위치를 공유: `prepare(..., deadline=budget.deadline() if deadline_cut else None)`(뿌리 조이기) · `hasattr(split, "deadline")`이면 호출마다 `split.deadline = budget.deadline() if deadline_cut else None`. `bound_batch(deadline=)` 전달(표 B-3b, H-13 F9b-4 (b))은 **H-16에서 바뀌지 않음**. 조이기가 예산 끝에서 멈추면 그 구간으로 bab에 들어가 종전 규칙대로 끝남 — 예산이 이미 지났으면 `TIMEOUT`(reason = `budget.reason`; `test_verify_budget_exhausted_timeout`), verified는 되지 않음(§2-1). 기록: `payload.stats.inter["deadline"]`(뿌리 조이기가 멈췄을 때만) · `payload.stats.inter["child_deadline_hits"]`(InputBisect 자식이 멈춘 수 > 0일 때만, 새 dict — `Inter.stats` 불변). 실측 cgan 64 px 3건 overshoot 260~307 s → 0.11~0.78 s(#16-2b) |
| `bab/loop.py` `_candidate_result` | H-16 16-2 (c′)(-168 (a)·-169 (2)·-173) | **`_candidate_result(problem, r: BabResult, pre: dict \| None, ms: dict \| None, cand_best: dict \| None = None) -> BabResult`** — `verify`가 `bab` 직후 항상 호출(`bab(..., _pre_out=pre_out)`로 `root_pre`·`ms`·`cand_best`를 받음). `r.status`가 VERIFIED일 때만: 후보 = (a) 뿌리 최선점 `pre["x_best"]`(뿌리 공격·국소 탐색·2단계) + (b) **BaB 조각 후보점 전역 최선 `cand_best{x, U, domain, depth}`**(-173; `bab`이 `_candidates` 뒤 `child.U_best`로, child_mode "attack"이면 하위 조각 공격 `best`로도 갱신; 같은 점이면 하나) → 순서대로 `_accept_cex`(onnxruntime float32 recheck + F5 margin) → 첫 위반에서 `FALSIFIED` reason **`candidate_recheck`**(반례 = 그 점의 float32 값, `tree[0].status = "candidate_falsified"`, `stats.candidate_recheck = {replaced{status, reason}, source "root"\|"bab", U_best, term, m, (bab이면) domain, depth}`); F5 얕은 위반만 있으면 `UNKNOWN` `shallow_counterexample`(`_margin_result`와 같은 규칙, `ms["replaced"].by = "candidate_recheck"`); 후보 없음(공격 없음·attack-only)·위반 없음이면 r 그대로(payload·stats 키 불변 = 비트 동일). 비용 = 조각마다 비교 1회 + 끝에 onnxruntime ≤ 2회. 실측 발동 0(ACAS·TinyYOLO·cgan, #16-2b·#16-2c) |
| `io/vnncomp.py` `_run_one` | H-16 16-2 (c)(-157 (3)) | 예외 행의 PREPARE_RUNTIME 열 `""` → **`"0.000"`**(채점 스크립트의 임시 0 채움 f3c5fcb와 같은 값을 원천에서). 정상 행은 불변 |
| `bab/loop.py` 국소 탐색 | H-16 16-6(-177·-178·-179·-180) | **`LOCAL_SEARCH_OPTS = {"dtype": "float32", "stop": "time", "starts": 1}`**(기본 = 종전) · **`local_search_config(o: dict \| None) -> dict`**: None → 기본, dtype ∈ {float32, float64, hybrid}, stop = `"time"` \| `"stall:<k>"`(k ≥ 1), starts ≥ 1, 모르는 키·틀린 값 ValueError · **`_local_search(problem, x0, time_s, batch, stats, dtype=None, stall: int \| None = None, accept=None) -> (x float64, U)`**: dtype `torch.float64`면 x·lo·hi·h·목적 함수를 float64로(float32 ulp 아래 h_underflow 회피), `stall`회 연속 무개선이면 stop "stall", `accept(x)`가 False인 U ≤ 0 점은 found로 치지 않고 `stats["recheck_fail"] += 1` 뒤 계속 · **`_root_local_search(problem, out, budget, attack_frac, local_search, local_search_frac, local_search_batch, margin, attack=None, ls_opts: dict \| None = None) -> None`**(`root_falsify(..., ls_opts=None)`·`root_stage2(..., ls_opts=None)`가 전달, 둘은 `bab(..., local_search_opts=None)`에서 받음): `o == LOCAL_SEARCH_OPTS`면 종전 호출 그대로(비트 동일); float64 = 좌표 하강 float64 + U ≤ 0 후보 즉시 `recheck`(accept 콜백); **hybrid** = float32로 먼저, U > 0이고 stop ∈ {h_underflow, stall, time}이며 남은 몫 > 5 %면 그 점에서 float64(+ recheck) 마무리 — 시작점 통계에 `phase2{U_start, U_best, stop, iters, evals, time_s, recheck_fail}`·`phase1_stop`, U_best·stop은 더 좋은 쪽; starts k > 1 = 시작점 [공격 최선점] + `attack.last_state.topk`(U 오름차순, 중복 제외) 최대 k개, 남은 예산을 남은 시작점 수로 나눠 차례로, found면 중단. 예산 상한(`budget_s` = timeout × attack_frac × local_search_frac)은 그대로. 기록(기본이 아닐 때만): `payload.stats.local_search`에 최선 시작점 통계 + `dtype`·`stop_rule`(+ starts > 1이면 `starts[]` = 시작점별 {start, U_start, U_best, stop, time_s, evals, iters, recheck_fail, phase2}), float64 경로의 `recheck_fail` · `verify(..., local_search_opts: dict \| None = None)`: `local_search` 켰을 때만 검사, 기본이 아닌 키만 `scope.local_search`에 추가(기본 scope 불변) |
| `attack/base.py` | H-16 16-6(-177) | `objective(problem, x)`: C·d를 **`x.dtype`**으로 맞춰 계산(float32 입력 = 종전 비트 동일, float64 국소 탐색은 float64) · `Attack.topk_k: int = 0`(인스턴스 속성) — > 0이면 격자(lattice)가 없어도 표본 최선점·재시작마다 `_topk_push(st, U, x, k)`로 `AttackState.topk`(≤ k, U 오름차순)를 채움(격자가 있으면 종전대로 `lattice.k`) |
| `attack/adam.py` · `attack/__init__.py` · `attack/config.py` | H-16 16-6 보정(-179, 승인 -180) | `parse_attack_step(spec)`이 `'mix'`·`'mix:<lr_frac>,<decay>'` → `("mix", (lr_frac, decay))`(기본 `ADAM_DEFAULT`) · **`MixStep(Attack)`**(`name = "mix"`, `ORDER = ("apgd", "adam")`, `__init__(steps=100, restarts=1, seed=0, samples=20000, lr_frac=0.25, decay=0.99, lattice=None)`, 하위 `Apgd`·`AdamStep` 객체에 `_run_batch` 위임): 시간 예산 재시작 r(0부터)의 보폭 규칙 = `ORDER[r % 2]` — **첫 재시작 APGD**(종전 sat 유지, `Apgd`와 비트 동일), 둘째부터 Adam 교대; 끊긴 재시작 state에 `"rule"`을 넣어 resume도 같은 규칙; `steps` setter·`__copy__`로 `_candidates`의 사본 스텝 변경이 사본의 하위 객체에만; `step_spec = "mix:<lr>,<decay>"`(→ `scope.attack_step`); `last_stats["rules"]{apgd, adam}`. 고정 재시작 모드(time_s None)는 APGD 한 규칙 · `make_attack(..., step="mix…")` → `MixStep`(`--attack apgd` 자리만, 다른 공격과는 ValueError) · `norm_step`이 `mix:0.25,0.99` 정규 문자열(`AttackConfig.step`·`--attack-cfg step=mix…` 경로) |
| `run.py` | H-16 16-6 | CLI `--local-search-dtype float32\|float64\|hybrid`(기본 float32) · `--local-search-stop time\|stall:<k>`(기본 time) · `--local-search-starts <k>`(기본 1) · `--attack-step mix[:<lr_frac>,<decay>]`(`_attack_step_arg` → `parse_attack_step`이 받음; `--attack-step` help 문구·모듈 docstring에 mix 추가 2026-11-05) → `run_instance(..., local_search_dtype="float32", local_search_stop="time", local_search_starts=1)` → `verify(local_search_opts={"dtype", "stop", "starts"})` · `local_search` 켜짐 ∧ starts > 1이면 `attack_obj.topk_k = starts` |
| `io/vnncomp.py` `presets_to_opts` | H-16 16-6 | `local_search_dtype`·`local_search_stop`·`local_search_starts` 키는 **기본이 아닐 때만**(CONFIG 열 불변; `test_ls_opts_default_identical`). `attack_step` mix는 H-15 규칙(기본이 아닐 때만 키) 그대로 |
| `--retighten scope=all_above` × `bound_batch` | H-16 16-0 (0)단계 | **코드 변경 없음(동작 확인만)** — `all_above` 재조이기가 K > 1 `bound_batch` 경로에서 동작(toy 16/16망 `stats.retighten.calls > 0`, K1 vs K4 L_root 비트 동일, 건전성 위반 0; TinyYOLO 1건 K 4 calls 50; #16-0, 탐침 `scripts/tools/h16_rt_batch_check.py`). 16-1 수단 C로 시험, 효과 0으로 제외(-176·-178) |
| `scripts/presets.json` | H-16 16-6(-182 **승인·적용 2026-11-05**) · 16-3(-181 **(2)(3) 승인·적용 2026-11-05 · (1) 승인·적용 2026-11-06**) | **-181 적용**: `cifar100_2024@cuda` += `--inter-alpha-iters 20 --inter-alpha-layers 6,7,8,9` · `yolo_2023@cuda`·`tinyimagenet_2024@cuda` `--inter-alpha-iters` 5 → 20(tiny는 R4 ia40 = ia20 판정 동일 → 20 포화 확인 뒤). 노트북 셀 8h `run_bench_cuda` 파일 이름 조각 = 항상 `_ia_tag(opts)`(종전: 플래그 비면 `ia0`). **-182 적용**: `default` += cand2 4개 인자(`metaroom_2023`·`cgan2026_s1`·`default_vnncomp`도 default 접두를 따라 같이 받음; `@cuda`·`acasxu_2023`·`traffic_signs_recognition_2023`·yolo·cifar·tiny·test·toy·나머지 `*_vnncomp`는 값 불변) · `soundnessbench_2026` 신설 = -182 이전 default + N2 5개 인자. 불변식(테스트 `test_presets_device`): `default[-8:] == CAND2`, `cgan2026_s1 == default + stage1`, `default_vnncomp == default + sat-margin`, `soundnessbench_2026 == (default − CAND2) + N2`, `<name>@cuda`·traffic_signs 접두 = default − CAND2. 종전 제안 기록: **-181** `tinyimagenet_2024@cuda`·`cifar100_2024@cuda`의 `--inter-alpha-iters` 5 → 20(#16-3-tiny 840 → 900점 · #16-3-cifar 1,080점) · **-182** (1) `default` += cand2 4개 인자 `--attack-step mix:0.25,0.99 --local-search-frac 0.5 --local-search-dtype hybrid --local-search-stop stall:8`(G4 sat 991/991 · 시간 비 1.01 · ACAS 186/186 · 1.002) (2) `soundnessbench_2026` 항목 신설 = `default` + N2 인자(3차 체인 `h16_166_chain3.sh` 실측 인자: `--attack-step adam:0.25,0.99 --local-search-frac 1.0 --local-search-dtype hybrid --local-search-starts 3 --local-search-stop stall:8` = 플래그 5개; DECISIONS -182 (2) "5개 인자"와 같음) |
| `scripts/tools/*`(H-16) | H-16 16-0~16-6 | `h16_targets.py`(대상 표, `--require-1x-timeout`·`--append10`) · `h16_rt_batch_check.py`(16-0 (0)단계) · `bga_diag.py`(16-4 진단, 코드 변경 0) · `h16_161_table.py`(16-1 요인 표) · 체인 `h16_win_chain.py`·`h16_2b_g1.sh`·`h16_sb_probe.sh`·`h16_sb_probe2.sh`·`h16_sb46_chain.sh`·`h16_166_chain.sh`·`h16_166_chain2.sh`·`h16_166_chain3.sh`·`h16_166_chain4.sh`·`h16_166_safenlp.sh`(O1: 분리 프로세스·`>>`·resume) — 측정 비계, 본 코드 경로 아님 |

**표 B-3e. 개정 16차 — HANDOFF-18이 바꾼 시그니처·자료구조(2026-11-12, 18-6 취합).** 앞 표의 해당 행은 그대로 두고 변경분만 모은다. 새 인자의 기본값은 전부 종전과 비트 동일이다(G2 골든 41건).

| 모듈 | 변경(출처) | 시그니처·규칙 |
|---|---|---|
| `model/lower.py`(새) | H-18 18-1·18-2 | `lower(graph: Graph) -> Graph` — `OpSpec kind="rewrite"`인 노드를 `spec.rewrite(node, graph) -> (list[Node], {텐서 이름: 모양})`로 펼친다(마지막 노드가 원 이름 유지). 재작성 op가 없으면 같은 객체 |
| `model/graph.py` | H-18 18-1·18-1′ | `Graph.source: Graph \| None`(원 그래프, compare·repr 제외) · `forward_graph(g) -> Graph`(공격·후보 값 평가는 원 그래프) · `load_graph(..., lower=True)` · `apply_node`에 LeakyRelu·MaxPool·Pow·Resize forward 규칙 · `_normalize_forward_only`(Resize는 nearest·asymmetric·floor·정수 배율만, Pow는 변수 밑·상수 지수만; 그 밖은 `Resize(other)`·`Pow(other)` → Unsupported) |
| `abstraction/ops/registry.py` | H-18 18-1(H18-4) | `OpSpec.kind`에 `"rewrite"` 추가 · 필드 `rewrite: Callable \| None = None` |
| `abstraction/ops/leakyrelu.py`·`maxpool.py`·`pow_.py`·`resize.py` | H-18 18-1·18-2·18-1′ | LeakyRelu·MaxPool = kind rewrite(완화 규칙 없음, 펼친 뒤 Relu·Affine·Add2·Slice·Pad) · Pow·Resize = kind forward_only(engines 빈 튜플 → attack-only). `model/support.py`: `SUPPORTED_OPS`에 LeakyRelu·MaxPool, `FORWARD_ONLY_OPS` = Sign·Softmax·Upsample·Pow·Resize |
| `abstraction/base.py` | H-18 -189 · 4295031 | `MEM_ELEMS = 1 << 28` · `graph_max_numel(graph) -> int`(캐시) · `cap_batch(b, n_max, budget=MEM_ELEMS) -> int` · `act_ops()` 결과 캐시 |
| `abstraction/crown.py` | H-18 -189 · -191 (2) | 조이기 행 묶음 = `cap_batch(batch, n_max, MEM_ELEMS // 2)` + OOM 때 절반 재시도 · 묶음마다 deadline 확인 · `_alpha_rows(..., deadline=None, info=None)` · 층 통계 키 `batch_cap`·`oom_halvings`·`deadline_alpha_hits`(발동했을 때만) |
| `attack/base.py`·`bab/loop.py` | H-18 -189 | 표본·격자·국소 탐색 묶음을 원소 예산으로 상계(키 `sample_batch_cap`은 발동했을 때만) |
| `bab/loop.py`·`attack/config.py`·`options.py`·`run.py`·`io/vnncomp.py` | H-18 -191 (1) | CLI `--attack-stage1-min-steps N`(기본 0) · `root_falsify(..., attack_stage1_min_steps=0, deadline_cut=False)`: 시간 기준 1단계 뒤 같은 `AttackState`를 `max_steps = N − state.steps`로 이어 돌림(시간 상한 = `budget.remaining()`) · `astats["stage1_floor_steps"]`·scope·CONFIG 키는 N > 0일 때만 · `presets_to_opts`는 값이 0보다 클 때만 키 추가 |
| `bab/loop.py` | H-18 -191 (2) | `deadline_cut`일 때만: 예산이 끝났으면 뿌리 `bound()` 생략(`stats["deadline"] = {"root_bound_skipped": True}`, 판정 TIMEOUT) · 2단계 공격 생략(`stage2_skipped_deadline`) · 뿌리 국소 탐색 생략(`skipped_deadline`) |
| `scripts/presets.json` | H-18 -193(사람 승인 2026-11-11, 항목 추가·기존 값 불변) | `challenging_certified_training_2026@cuda` = `default` + `--alpha-iters 20 --beta-iters 20 --samples 5000 --split activation --batch-k 32 --opt-dtype float32 --attack-stage1-frac 0.2 --attack-stage1-min-steps 20` |
| `scripts/tools/*`(H-18) | H-18 | `h18_g5a_chain.sh`·`h18_g5b_chain.sh`(전수 재채점 체인) · `h18_g5b_launch_at.sh`(예약 기동, heartbeat) · `h18_g5b_progress.sh`(진행 표시, 읽기만) · `h18_g5a_harvest.sh`·`h18_g5b_harvest.sh`(공식 채점 + diff) · `h18_g5a_diff.py`(건별 diff) · `h18_score24.py`(24개 점수 표) · `h18_chal_compare.py`(다른 도구 대조) · `h18_mem_cap_table.py` |

**표 B-3f. 개정 17차 — HANDOFF-19가 바꾼 시그니처·자료구조(2026-11-18, 19-6 취합).** 앞 표의 해당 행은 그대로 두고 변경분만 모은다. 새 인자의 기본값은 전부 종전과 비트 동일이다(G2 골든 41건; 프리셋 값 변경 2건은 사람 승인 -202·-205).

| 모듈 | 변경(출처) | 시그니처·규칙 |
|---|---|---|
| `bab/split.py` | H-19 19-2a(-199 A) · 19-2d(-204) | `INPUT_AXIS_SCORES = ("width", "coefg", "sum")` · `InputBisect(score="width")` · `InputBisect.choose_axis(box, root, br=None, problem=None) -> int \| None`: `width` = `axis_of`(종전) · `coefg` = L 결정 행의 \|A_dec,i\| × 폭 최대 축, 후보는 정규화 폭 ≥ 최대/`COEFG_RATIO`(8.0) · `sum` = (Σ_r \|A_r,i\|) × 폭 최대 축, 거르기 없음. 계수가 없거나 점수가 전부 0이면 `axis_of`로 후퇴. `decisive_coef(br, problem, n)` · `sum_coef(br, n)` · `new_axis_stats(score)` · `axis_stats = {"coefg" 또는 "sum", "changed", "fallback"}` · `resolve_split(..., input_score="width")`. 근거: ReluVal(Wang et al. 2018, arXiv:1804.10829 §5.2) smear의 우리 변형 — docstring 참고 |
| `abstraction/base.py` | H-19 19-2d | `BoundResult.A_abs_sum: np.ndarray \| None = None`(Σ_r \|A_r\| (input_dim,), 요청했을 때만) · `coef_abs_sum(A) -> np.ndarray` · `slim_bound(br, row, keep_full=False, abs_sum=False)` |
| `abstraction/crown.py` | H-19 19-2d | `Crown.supports_coef_sum = True` · `bound_batch(problem, batch, inter=None, rows="all", deadline=None, coef_sum=False)`: `rows="decisive"` 사본에 `A_abs_sum`을 같이 남김(전 행 A는 보관하지 않음) |
| `bab/loop.py`·`options.py`·`run.py`·`io/vnncomp.py` | H-19 19-2a·19-2d | CLI `--input-axis {width,coefg,sum}`(기본 `width`) · `verify(..., input_axis="width")` · `VerifyOptions.bab.input_axis` · `scope["input_axis"]`(기본이 아닐 때만; 활성 분할이면 `scope["input_axis_ignored"]`) · `payload.stats.split.axis` · CONFIG 열에는 기본이 아닐 때만 키 |
| `scripts/presets.json` | H-19 -202 · -205 · -208(사람 승인, 값 변경·항목 추가) | `metaroom_2023@cuda` + `--inter-alpha-iters 5 --inter-alpha-layers 0,1,2` · `acasxu_2023`·`acasxu_2023_vnncomp` + `--input-axis coefg`(-205·-208) · 항목 추가 `isomorphic_acasxu_2026` = `default` + `--input-axis sum`(-208) |
| `result.py`·`bab/loop.py`·`options.py`·`run.py`·`io/vnncomp.py`·`spec/types.py` | H-20 20-1(-212·-215) | CLI `--cex-input {legacy,strict}`(기본 `legacy` = 종전과 비트 동일) · `verify(..., cex_input=)` · `VerifyOptions.bab.cex_input` · `Problem.cex_input` · `scope["cex_input"]`(strict일 때만). strict = 반례를 원 상자 안쪽 float32로 자른 뒤(`result.cex_point`) 입력 허용오차 0으로 recheck(`strict_inside`); 상자 안에 float32가 없는 예외 좌표만 float32 동일 비교, 건수는 payload `cex_strict_exception_coords`. 시험 `tests/test_cex_input.py`(`test_recheck_strict_input`) |
| `io/vnncomp.py` + `scripts/tools/bench_run.py`·`scripts/tools/chain_9f.py`·`scripts/tools/scoring_9f.py` | H-20 20-0 | 명세 버전 폴더 선택: `benchmark_dir(name, year, version)` · 환경 변수 `NN_VERIFIER_BENCH_VERSION` · 스크립트 인자 `--bench-version 2.0`. 기본(없음) = 종전(가장 낮은 버전). 고른 버전 폴더가 없으면 None(다른 버전으로 후퇴하지 않음). 시험 `tests/test_bench_version.py` |
| `spec/vnnlib2.py`·`run.py` | H-20 20-2(방안 A, -214) | VNN-LIB 2.0 단일 망 직접 경로: 망 1개 · 입력 선언 1 · 출력 선언 1 · float32/real · 변수 치환 0 · 식 노드 0이면 합성 ONNX를 만들지 않고 원 ONNX를 그대로 엔진에 넘긴다(`Lowered.composite_onnx_path` = 원 망 경로, `scope["direct"] = True`, 캐시 sidecar `mode`). 어긋나면 종전 합성 경로, 선언·망 원소 수나 원소형이 맞지 않으면 `UnsupportedSpec`(run은 error `unsupported_spec`). 반례 출력은 2.0 할당 형식 유지. 시험 `tests/test_vnnlib2_equiv_v1.py` |
| `scripts/tools/golden_compare.py` | H-19 19-5 | `counters run --out <json> [--src <src>]` · `counters compare <기준> <새 것> [--total-tol 0.02]`: 골든 5건의 nn_verifier 함수 호출 수(cProfile) 비교 — 일 함수는 정확 일치, 전체 호출 수는 허용 오차. 종료 0 같음 / 1 다름·과부하·측정 없음 / 2 누락 / 3 환경 불일치. 기준 `results/19/counters_base.json` |
| `results/17/gate.sh` | H-19 -209(사람 승인) | `gate.sh <commit> <tag> [g1\|g2\|g2c\|both]` — `both`(기본) = G1 ‖ (G2 → G2c). G2c = `counters run` → `counters compare <대상 커밋의 results/19/counters_base.json> <새 것>`; 기준 파일이 없는 커밋은 건너뜀. 로그 `results/logs/17-g2c_<tag>.log` · 요약 줄 `17-gate.log` |
| `scripts/tools/*`(H-19) | H-19 | `h19_ext_chain.sh`·`h19_axis_chain.sh`·`h19_sum_chain.sh`(요인·축 측정 체인) + `*_launch.sh`(분리 기동) · `h19_g5_chain.sh`·`h19_g5_launch.sh`·`h19_g5_harvest.sh`(전수 재채점) · `h19_g5_solo.sh`(잃은 판정 단독 재실행) · `h19_input_batch_proto.py`·`h19_diff_probe.py`(측정용 시제품·탐침, 판정 없음) |
| `attack/ort_search.py`(새) · `bab/loop.py` · `options.py` · `run.py` · `io/vnncomp.py` | H-21 21-2(-242 · -243 제안) | CLI `--ort-search {off,rejected,always}`(기본 `off` = 종전과 비트 동일 — 보관·탐색·난수·scope·stats 키 없음) · `--ort-search-n <int>`(기본 1000, 후보 점 수 상한) · `--ort-search-frac <float>`(기본 0.05, 시간 몫 = min(frac × timeout, 남은 예산)) → `run_instance(..., ort_search="off", ort_search_n=1000, ort_search_frac=0.05)` · `VerifyOptions.ort_search: OrtSearchOptions(mode="off", n=1000, frac=0.05)`(flat 키 `ort_search`·`ort_search_n`·`ort_search_frac`) → `verify(..., ort_search: dict \| None = None)`(`{"mode", "n", "frac", "seed"}`, off면 None) · `presets_to_opts`는 켰을 때만 세 키(프리셋 값 불변). `bab/loop.py`: `_ort_search_result(problem, r, pre, ms, cand_best, cfg, budget) -> BabResult`(`_candidate_result` 뒤, VERIFIED일 때만; `rejected` = 신호 A `_ort_signal` = attack.rejected + attack.candidates.rejected + local_search.rejected + 재평가된 U ≤ 0 후보 ≥ 1, `always` = 항상) · 떨어진 후보점 보관 `_ORT_BANK`(켰을 때만 list, 상한 `SEED_CAP` 8, `_accept_cex`에서) · 판정은 `_accept_cex` 통과 때만 FALSIFIED `"ort_search"`(얕은 위반만이면 UNKNOWN `"shallow_counterexample"`) · `scope["ort_search"] = {mode, n, frac}` · `stats["ort_search"]`(켰을 때만). `attack/ort_search.py`: `ORT_SEARCH_MODES` · `ort_search_config(o) -> dict \| None` · `make_rng(seed)` · `f32_box(problem)` · `gen_box(rng, k, a, b)` · `gen_neighbors(rng, seeds32, k, a, b, ulps=4, radii=(1e-6, 1e-4, 1e-2))` · `OrtEval(graph)`(recheck와 같은 세션, 동적 배치 축이면 묶음) · `margins(problem, Y)` · `search(problem, seeds, n, deadline, rng, stats, methods=("neighbor", "box"), seed_share=0.5, batch=256, max_hits=8) -> Iterator[list[dict]]`(판정 없음). 시험 `tests/test_ort_search.py` |
| `scripts/presets.json` | H-21 21-5(-244 사람 승인 2026-12-07, 값 변경) | **모든 항목**(21개: `default` · `*_vnncomp` 4 · 벤치마크별 · `@cuda` 5 · `toy`) 끝에 `--ort-search rejected`(N · 시간 몫은 코드 기본값 1000 · 0.05라 적지 않음; 코드 기본값 `off` 불변) → `presets_to_opts` 결과에 `ort_search: rejected` · `ort_search_n: 1000` · `ort_search_frac: 0.05`. 불변식(시험): `test_presets_unchanged`(모든 항목 `ort_search == "rejected"`, 스냅샷 + -244 세 키) · `test_presets_device` · `test_attack_cfg_cli_and_preset`(끝 두 인자 확인 뒤 떼고 종전 구조 단언) |

#### B.2.2 자료구조

```python
@dataclass
class Node:            name: str; op: str; inputs: list[str]; params: dict
class Graph:           nodes: dict[str, Node]; order: list[str]; consumers: dict[str, list[str]]; hash: str
                       def is_chain(self) -> bool; def forward(self, x) -> np.ndarray
@dataclass
class Box:             lo: np.ndarray; hi: np.ndarray                 # 폭 0 성분 허용
@dataclass
class Objective:       C: np.ndarray; d: np.ndarray                   # m(y) = max_i (C_i·y − d_i)
                       # verified ⇔ ∀x: m(y(x)) > 0 ; 위반 항 T ⇔ 모든 행 ≤ 0   (§3.2)
                       def value(self, y) -> float; def violated(self, y, atol=0.) -> bool
@dataclass
class Problem:         graph: Graph; input_set: Box; objectives: list[Objective]; id: str
                       def refines(self, other) -> bool
@dataclass
class Split:           layer: int; neuron: int; sign: int      # +1: z≥0, −1: z≤0
@dataclass
class Domain:          box: Box; splits: list[Split]; L: float; U: float; alpha: Any; beta: Any; depth: int
                       inter: Inter | None = None            # 8b: 조각 자신의 중간 구간(None = 부모/뿌리 것); 조회는 base.inter_for(domain, inter)
                       input_splits: list[tuple[int, float, float]] = []   # 8b: (axis, lo, hi) 이력; 상자는 base.box_for(domain, problem)
                       x_best: np.ndarray | None = None; U_best: float = inf   # 8b′: 반례 탐색 최선점(뿌리 공격 → 자식 상속·투영)
                       inter_override: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None   # 8d: 재조인 (idx, l, u)만 — inter_for가 덧씌움(옵션, 기본 None)
@dataclass
class Inter:           bounds: dict[str, tuple[np.ndarray, np.ndarray]]   # 노드 이름별 (l, u) — DAG라 list가 아니라 dict
@dataclass
class BoundResult:     L: float; exact: bool; x_star: np.ndarray | None
                       L_rows: np.ndarray | None                       # 행별 하한, L = max(L_rows)
                       A: np.ndarray | None; alpha: Any; beta: Any
                       relevance: np.ndarray | None; out_set: Any | None
@dataclass
class Candidate:       x: np.ndarray; U: float; term: int              # 공격 결과 (§3.5); U = objective(x)
class Status(Enum):    VERIFIED, FALSIFIED, UNKNOWN, TIMEOUT, ERROR
@dataclass
class Result:          status: Status; reason: str; payload: dict; scope: dict; env: dict; time_s: float
                       # payload 키: counterexample · bound · reachable_set · adv_bound · relevance · certificate · spec_tree
                       #   (개정 10차) + shallow_counterexample: {x, y, term, m, delta_eff}   # F5, δ > 0이고 얕은 반례가 있을 때만
                       # scope 키(개정 10차 추가): engine("scratch" | "auto_LiRPA 5a098e8") · attack_first · arithmetic(cuda면 "… pad 2e-05 (cuda)")
                       # stats 키(개정 10차 추가): inter.skipped = "attack_first"(F4, prepare 생략 시)
                       #   · sat_margin: {delta, scaled, shallow, min_m, replaced}(F5, δ > 0일 때만)
                       #   · leaf.unstable_hist_proved: {"구간": 수}(F13, --leaf 켤 때만)
                       def to_vnncomp(self) -> str                      # 'sat' | 'unsat' | 'unknown' | 'timeout' | 'error'
@dataclass
class SpecNode:        id: int; box: Box; splits: list[Split]; L: float; status: str; children: list[int]
class SpecTree:        nodes: dict[int, SpecNode]; root: int; query_id: str; model_hash: str
class ConflictStore:   clauses: list[tuple[str, Box, frozenset[Split]]]
class Abstraction:     name: str; engine: str = "scratch"               # 개정 10차(F14): Result.scope.engine으로 기록, LirpaAbstraction은 "auto_LiRPA 5a098e8"
```

### B.3 패키지·버전(설치 시 확인 후 고정)

**표 B-4. 패키지·버전**

| 용도 | 패키지 | 비고 |
|---|---|---|
| 텐서·자동미분 | `torch` (05 v0.4: Colab 기본 버전; 실제: 2.14.0+cpu) | CPU/GPU 무관. 서버는 CPU 휠. 공격 3종은 전부 `torch.autograd` |
| 배열·LP | `numpy`, `scipy` | 테스트의 `linprog` 대조 |
| 모델 | `onnx`(이 세션 실측: onnx 1.22.0으로 TinyYOLO opset 9 적재 확인), `onnxruntime`(**버전 고정**; 실제: 1.30.0) | vibecheck는 onnx 1.21.0 / onnxruntime 1.26.0 고정 — 하나 골라 `envs/`에 기록 |
| SMT | `z3-solver` | 4.13 이상 |
| MILP | `ortools` (HiGHS·SCIP·CBC 내장) | Gurobi backend는 `gurobipy` 설치 시에만(pip 제한 라이선스) |
| 서버 | `fastapi`, `uvicorn`, `python-multipart` | |
| 테스트 | `pytest` | |
| 학습(GTSRB) | `torch`, `torchvision` | 노트북 05에서만, 후순위 |

환경 기록: 모든 노트북 첫 셀(실제 저장소에는 노트북 없음)과 result.json `env`에 `python`, 패키지 버전, GPU 이름, 커밋 해시.

### B.4 입력 예와 처리 과정, 출력 예

#### 예 1 — 01 문서 장난감 망 (실측값, 첫 테스트)

**입력 ONNX** `benchmarks/toy/toy2x2.onnx`: 입력 2 → Gemm(W=[[1,1],[1,−1]], b=[0.2,0.2]) → Relu → Gemm(W=[[−1,−1]], b=[1]) → 출력 1. **입력 VNN-LIB** `toy2x2_eps025.vnnlib`: X_0, X_1 ∈ [−0.25, 0.25], 반례 조건 `(<= Y_0 0)`.

```
[prepare] support ok (crown: Gemm·Relu) ; objectives: 1, C=[[1]], d=[0] ; inter[1]=([-0.3,-0.3],[0.7,0.7]) unstable=2
[③] pgd: U = 0.1000 at x*=[0.25, 0.0]
[④] crown(alpha_iters=0): L = -0.0500  A=[-1.4, 0.0]   (ibp -0.40, zono -0.05)
    L ≤ 0 ≤ U → BaB
[⑤] split #1 layer1 neuron0 (score 0.42)
     z0≤0: crown+β(β*=0.70) L=0.4400 → 증명됨 (spec_tree 노드 1, status=proved)
     z0≥0: L=-0.0500 → queue
[⑤] split #2 neuron1
     z0≥0,z1≤0: L=0.3000 → 증명됨 · z0≥0,z1≥0: L=0.1000 → 증명됨
[⑤] queue empty, domains=5 (실측; 05 v0.4 기대값은 4), time=0.03s
[⑥] VERIFIED reason=bab_exhausted
```

`result.json`은 v0.2 예 1과 동일(생략). VNN-COMP 출력 `out.txt`는 한 줄 `unsat`. 격자 참값 0.10, LP −0.05, β=0.7에서 0.44 — 01 문서 실측과 일치해야 한다. 같은 root에서 `leaf=Z3Leaf()`면 `BoundResult(L=0.10, exact=True)` 한 번으로 끝나야 한다.

#### 예 2 — ACAS Xu prop_1 / prop_2 (기대값, 정확성 게이트)

VNN-COMP `acasxu_2023/onnx/ACASXU_run2a_1_1_batch_2000.onnx`(5 → 50×6 → 5, ReLU 300개), `prop_1.vnnlib`, `prop_2.vnnlib`(**v0.4 정정: 최상위 assert 4개 = 논리곱 → 항 1 · 행 4, m = maxᵢ(Yᵢ − Y₀)**; 논리합 항 4개는 prop_5·9·10, 입력 상자 2개는 prop_6). prop_1은 대부분 verified(CROWN 단일 패스 unknown → BaB 수십~수천 조각; `leaf=z3`로 불안정 ≤ 40 조각 정확 판정이 06_compare 첫 대상). prop_2는 여러 망에서 falsified(공격 또는 잎 반례 → recheck). 정답표(VNN-COMP 결과 CSV) 대조 → EXPERIMENTS.md #1. **공격 3종 비교의 첫 대상**(§3.5.3).

#### 예 3 — VNN-COMP `yolo_2023` TinyYOLO 객체 탐지 (1순위 실행 예제, 구조는 실측)

이 세션에서 [vnncomp2024_benchmarks](https://github.com/VNN-COMP/vnncomp2024_benchmarks)를 받아 `benchmarks/yolo_2023/`의 ONNX와 VNN-LIB를 직접 열어 확인한 값이다(2026-09-18). 같은 벤치마크가 VNN-COMP 2025에도 확장 트랙으로 포함되어 있고, 제안자는 α,β-CROWN 팀, 모델은 "단순화한 백본의 수정 YOLOv2"로 소개된다([VNN-COMP 2025 보고서, arXiv 2512.19007](https://arxiv.org/abs/2512.19007)).

**표 B-5. TinyYOLO(`yolo_2023`) 구조 실측**

| 항목 | 실측값 |
|---|---|
| 파일 | `onnx/TinyYOLO.onnx.gz`(1개), `vnnlib/TinyYOLO_prop_<id>_eps_1_255.vnnlib.gz`(72개), `instances.csv` 72행, **timeout 300 s/인스턴스** |
| 입력 | `input.1` [1, 3, 52, 52] = 8,112 변수. 값은 정규화 후 좌표(대략 −2.0 ~ 2.2). ε = 1/255(픽셀 단위)이 정규화되어 상자 폭 최대 0.035, **일부 변수는 폭 0**(클리핑) |
| 출력 | `108` [1, 21125] = 125 × 13 × 13을 `Flatten`한 것(채널 우선). 채널 125 = 앵커 5 × (신뢰도 + 위치 4 + 클래스 20) [보고서 설명, 배치 순서는 추정] |
| 연산 | `Conv` 14 (1×1 downsample 3, 3×3 11), `Relu` 7, `Add` 5(**잔차**), `Pad` 2(0 채움), `AveragePool` 2(2×2, stride 2), `Flatten` 1. opset 9. 파라미터 92,093 |
| 활성화 규모 | ReLU 뉴런 총 **167,648**(16×52×52 ×3, 16×26×26 ×2, 32×13×13, 64×13×13). 채널 폭 16 → 16 → 32 → 64 |
| 명세(위반 조건) | 최상위 `assert` 5개 = 논리곱: `(<= Y_84 -1)`, `(<= Y_253 -1)`, `(<= Y_422 -1)`, `(<= Y_591 -1)`, `(<= Y_760 -1)`. 색인 간격 169 = 13×13 → **같은 격자 칸(공간 위치 84 = 행 6, 열 6)의 채널 0~4**. 인스턴스마다 칸 위치만 다름(84·86·96·110 확인) |
| 뜻 | "섭동 상자 안 어떤 입력에서도 그 칸의 **다섯 앵커 중 적어도 하나**는 신뢰도 로짓 > −1(σ(−1) ≈ 0.27)을 유지한다" — 보고서의 "at least one bounding box … confidence above a preset threshold"와 일치 |
| 중심점 출력(실측) | 상자 중심 x₀에서 다섯 로짓 = [−7.16, −6.26, −3.90, −3.72, **0.43**] → 앵커 4개는 이미 −1 아래, 다섯째 하나가 성질을 떠받침. 즉 이 인스턴스의 검증은 사실상 "Y_760 > −1이 상자 전체에서 유지되나"에 가깝지만, 다른 조각에서는 다른 앵커가 이길 수 있으므로 §3.2의 max 의미가 필요 |
| 우리 `Problem` | `Objective(C = I₅ (행 = Y_{84+169a}), d = −1·𝟙₅)` 하나. m(x) = maxₐ (Y_{84+169a} + 1) |

아래는 05 v0.3 시점의 기대 로그이며, 실제 프리셋은 층별 CROWN 중간 구간을 쓴다(§5, §7).

처리 과정(기대):

```
[prepare] support ok (crown: Conv·Relu·Add2·AveragePool·Pad·Flatten) ; DAG(잔차 5) ; objectives 1 (rows 5)
          inter: IBP 순전파, 노드 30개 ; 불안정 ReLU 수 = ? (실측 후 기록)
[③] apgd: U = min_x max_a(Y+1) ≈ ?  — U ≤ 0이면 반례 후보 → recheck
[④] crown(alpha_iters=20): L_rows = [?, ?, ?, ?, ?] → L = max ; L > 0이면 verified(root_bound)
[⑤] BaB: CPU에서 167k 뉴런 역전파 1회가 수 초 [추정] → 300 s 안에 조각 수십 개. 다수 unknown 예상
[⑥] verified / falsified / unknown(timeout) — 세 가지 모두 나올 것이라 예상하며, VNN-COMP 결과 CSV와 대조
```

`out.txt` 예(§3.6 표 3-5): verified → `unsat`; falsified → `sat` + 다음 줄에 `((X_0 v) … (X_8111 v) (Y_0 v) … (Y_21124 v))`.

이 예제가 프로토타입에 요구하는 것(v0.2에 없던 것): DAG 역전파(`Add` 합류), `AveragePool`·`Pad` 전파, 행 5개 `Objective`의 max 의미, 8,112차원 입력에서의 공격(상자 투영), `.gz` 처리, 300 s 예산 관리. 이 여섯이 구현 순서(표 B-8)에 들어간다. GPU 없이도 단일 패스는 가능해야 하고, BaB 깊이는 예산이 결정한다 — 대회 도구는 GPU(A10G)에서 돌렸다는 점을 결과 비교 때 명시한다(R-09).

같은 저장소의 다른 객체 탐지 벤치마크 두 개는 **후순위**다(실측): `collins_aerospace_benchmark`(YOLOv5-nano, 640×640, `LeakyRelu` 57·`Sigmoid`·`Mul`·`Pow`·`Resize`·`MaxPool`, 파라미터 1.77M, 인스턴스 6개, timeout 3,600 s — 명세는 한 상자의 신뢰도 구간 유지 + 클래스 우위, `(or (and …) …)` 17항; SeaDronesSee 데이터, AGPL-3.0)와 `cctsdb_yolo_2023`(패치 공격 모델, 입력 12,296차원, `ScatterND`·`ArgMax`·IoU 계산이 그래프 안에 있어 우리 지원 행렬 밖, 인스턴스 39개, timeout 350 s). 둘 다 6단계 확장 지점(부록 A.2의 `LeakyRelu`·`MaxPool`·`Sigmoid`·`Resize` 행)이다.

#### 예 4 — GTSRB 밝기 명세 (기대값, 3순위)

노트북 05에서 32×32×3 소형 CNN(Conv 2 + FC 2) 학습 → `catalog.build('brightness', …)`. 입력 1차원이라 IBP도 촘촘 → 다수 CROWN 단일 패스 verified. unknown이면 입력 이분이 유리할 수 있음 — `InputBisect` 구현 여부를 여기서 결정(→ 순서 8b로 이동). 이미지별 result.json + δmax 이분 탐색 → safety case E1 표. v0.2 예 3과 같다.

### B.5 테스트(tests/)

**표 B-6. 테스트 전체 목록(05 v0.4 §6)**

| 테스트 | 검사 내용 | 도구 |
|---|---|---|
| `test_toy_numbers` | 예 1의 IBP −0.40, CROWN −0.05, zono −0.05, β=0.7에서 0.44, verified, 조각 5(실측; 05 v0.4 기대값은 4) | 상수 대조 |
| `test_sound_grid` | 무작위 소형 망 100개 × ε: 격자 최소값 ≥ L(ibp/crown/zono). **잔차 Add·AvgPool이 있는 소형 DAG 망 포함** | numpy |
| `test_lp_dominates_crown` | 삼각 완화 LP ≥ CROWN(α=0) | scipy.linprog |
| **`test_dag_backward`** | **소형 DAG(입력 → 두 갈래 Conv → Add → ReLU → Gemm)에서 CROWN 역전파 계수 A가 "합류 노드 계수 합산" 규칙대로 나오는지: 같은 망을 손으로 펼친 등가 사슬 망과 L 일치** | numpy |
| **`test_objective_max`** | **행 2개 Objective에서 (a) L = max(L_rows), (b) "모든 행 > 0" 규칙이면 unknown인데 max 규칙이면 verified인 예, (c) recheck는 위반 항 전체 성립일 때만 True** | numpy, onnxruntime |
| `test_split_union` | 분기 후 두 조각 조건의 합집합 = 원 조각 | 기호적 |
| `test_beta_nonneg` | β 투영 후 ≥ 0, β 증가 시 L 비감소 | — |
| `test_leaf_agree` | 소형 망에서 z3 = milp(HiGHS) = BaB 완전 실행 판정 일치, exact L 일치 | z3, ortools |
| `test_recheck` | 상자 밖 반례·위반 항 미성립 반례 거부 | onnxruntime |
| **`test_attack_box`** | **공격 3종 모두 결과가 상자 안(폭 0 성분 포함), 후보 U = objective(x) 재계산 일치, toy에서 PGD·APGD가 U=0.10에 도달, FGSM은 재시작 없이 그 이상** | torch |
| **`test_attack_cex`** | **반례가 있는 소형 망(ACAS prop_2류)에서 세 공격의 반례가 recheck를 통과; 통과 못 하는 후보는 falsified로 승격되지 않음** | onnxruntime |
| `test_vnnlib_roundtrip` | 파싱 → 직렬화 → 파싱 동일. acasxu 명세 10개 + **TinyYOLO 명세 1개(.gz, 최상위 assert 5개 → 행 5개 Objective 하나)** | — |
| **`test_vnncomp_io`** | **5종 Status → out.txt 첫 줄 매핑; sat일 때 둘째 줄 S-식이 `((X_i v) … (Y_j v))` 형식이고 X 개수 = 입력 차원, Y 개수 = 출력 차원; Y가 onnxruntime 출력과 상대오차 1e-3 이내; instances.csv 3열 파싱** | — |
| `test_support_matrix` | Sigmoid ONNX → `Result(ERROR, unsupported_op)`; **`LeakyRelu`·`MaxPool`(collins) → unsupported_op**; SUPPORT 표와 실제 구현 메서드 존재 일치 | onnx |
| `test_spec_tree_cover` | 덤프한 spec_tree의 잎 `splits` 논리합이 원 성질을 덮음 | 기호적 |
| `test_refines` | box ⊆·해시 동일·목적 동일일 때만 True | — |
| `test_alpha_crown` | α 최적화 CROWN(순서 4 완료 기준, 표 B-8) | — |
| `test_inter_cone` | 원뿔 제한 켬·끔의 결과 동일(순서 4 완료 기준; 순서 6에서 float32 변형 추가) | — |
| `test_bab_sound` | BaB 판정의 건전성(순서 4 완료 기준, 표 B-8) | — |
| `test_inter_f32_pad` | 무작위 망 30개에서 float32 + 여유 구간이 float64 구간을 포함(순서 6) | — |
| `test_attack_budget` | 공격의 시간 준수·조기 종료·seed 재현(순서 6) | — |
| `test_attack_samples` | 공격 전 무작위 표본 단계(`samples`, DECISIONS -54; 순서 6) | — |
| `test_result_json_keys`·`test_child_attack_default`·`test_run_benchmark_resume` 등 | 순서 7(용어 변경 후 result.json 키, 하위 조각 공격 기본값 0.05 s·patience 1, 결과 폴더 분리·resume) | — |
| `test_truth_year_map` | 8a: 연도별 정답표 생성·이름 매핑, 2024 ACAS 정답이 기존 CSV와 동일 | — |
| `test_input_bisect_union` | 8b: 자식 상자 합집합 = 부모, 교집합 = 경계면, 중점 반분, 손자는 다른 축, 자식 Inter ⊆ 뿌리 Inter, 폭 0 축 제외 | 기호적 |
| `test_input_bisect_sound` | 8b: 무작위 사슬 망 30개 × 깊이 3 입력 분할 트리(짝수 망은 깊이 2에 활성 분할 삽입 — 혼합 트리) 잎 240개 모두 L ≤ 잎 상자 안 격자 101² 최소 m(위반 0) | numpy |
| `test_input_bisect_toy` · `test_split_auto` | 8b: toy `split=input` → verified(`bab_exhausted`), 조각 3(활성 분할 5), 트리 노드 box 기록; 5·16 → input, 17·8,112 → activation | — |
| `test_child_candidates_affine` | 8b′: ReLU 없는 어파인 망은 하한 꼭짓점 = 정확한 최소점 → 반례가 있으면 후보점이 반드시 찾음(`candidate`·recheck 통과·hits 1); `attack` 모드 + 공격 없음이면 UNKNOWN | — |
| `test_child_candidates_toy_same` · `_inherit` · `_acas` | 8b′: toy 조각 5·판정 동일, attack 모드만 하위 공격 실행; 부모 최선점 투영·k = 3 스텝; ACAS 1_9 prop_7 falsified `candidate`(조각 158, 4.6 s; 8b 186에서는 116 s timeout) | onnxruntime |
| `test_benchmark_year_default` | 8g: 기본 경로 = `_vnncomp2026/benchmarks/<이름>/1.0`(acasxu·yolo), `benchmark_name` = 이름, yolo 2026 instances.csv 72행, ACAS 1_1 onnx sha256 2026 = 2024, `year=2024` 경로, `benchmark_year_of` 5사례(테스트의 yolo·test는 conftest에서 2024 고정 — §8.2 (q)) | — |
| `test_alpha_child_iters` | 8h: `alpha_child_iters=0`이면 자식 α가 부모 값으로 고정, 분할 없는 자식 α3 = 평가 4회, 분할 있는 자식 = 20회(반복 수 활성 파라미터별) | — |
| `test_inter_zono_sound` · `_run_toy` · `_too_large` · `_mix` + `test_sound_grid` zono 변형 | 8c: fold 중간 구간 ⊇ 격자(3,600회 위반 0), toy `--inter zono` 실행, DeepZ 한도 초과 → `error zono_too_large`, 혼합 층 지정 시 `stats.method="zono+crown"` | numpy |
| `test_retighten_subset` · `test_retighten_sound` · `test_receptive_next` | 8d: `inter_override` ⊆ 부모 구간·옵션 없음/None/발동 안 함 = 비트 동일; 무작위 30망 × 깊이 3에서 재조인 조각 L ≤ 조각 안 격자 최소(위반 0; 변이 검사로 30 % 좁힘을 잡음); `receptive_next` 비영 패턴 = autograd 야코비안 | numpy, torch |
| `test_device_cpu_identical` · `_cli_cpu_identical` · `_no_cuda` · `_invalid_name` | 8f: `device="cpu"` 결과가 종전과 비트 동일(API·CLI), CUDA 없이 `cuda` → `Result(ERROR, "no_cuda")`·종료 코드 1, 잘못된 이름 거부 | — |
| `test_split_stats_record` | 9a(-81): `split_stats` 켬/끔 판정·트리 비트 동일, `stats.split.layer_hist`·`root_scores` 기록 | — |
| `test_test_prop_line_endings` | 9-A-0(-78): 2026 `test_prop.vnnlib.gz`(LF)와 2024(CRLF) 파싱 결과 동일 | — |
| `test_cand_extra_box` · `test_cand_extra_upper` · `test_local_search` | 9e(-82): 확장 후보가 상자 안, 선형 상한 ū ≥ m(격자 대조), 좌표 하강 local search의 발견·멈춤 조건 | numpy, onnxruntime |
| `test_dump_open` · `test_split_layers` · `test_retighten_above_stats` | 9b·9c(-83): 열린 domain 기록, 분할 층 필터(점수 불변·후퇴), 위 층 불안정 통계 | — |
| `test_leaf_agree` · `test_leaf_sound` · `test_leaf_toy_root` · `test_leaf_z3_hard_timeout` | 9d(-84·-89): Z3 = MILP(HiGHS) = BaB 완전 실행 23건, 격자 595,322점 위반 0, toy 뿌리 정확 L = 0.1(float32 표현), Z3 강제 중단 타이머 | z3, ortools |
| `test_vnnlib_many_asserts_linear` | 9f (1)(-86): assert 수에 대해 파싱 시간이 선형 | — |
| `test_probe_opts`(4) | 9d·9e: 측정 탐침 인자 연결 | — |
| `test_local_search_preset` · `test_local_search_budget` | 9e(-90): 프리셋 반영(`default`·`acasxu_2023`·`test` 켬, `yolo_2023`·`toy` 끔), 배치 사이 시간 상한 준수 | — |
| **`test_f1_a`(88)** | **9-C F1-A(-98): 선택·모양 op(slice·gather·transpose·squeeze+unsqueeze) 건전성 4종 × 무작위 망 20 × ε 3 × inter 3 × 추상화 3 = 2,160회 위반 0, onnxruntime 대조(opset 9·11·13, rtol 1e-4), 전치 검산(float64 1e-9), cone_mask ⊇ 비영 패턴, 지원 밖 변형 13 × 3 추상화 → `unsupported_op`, 잎 거부(z3·milp × 4 op)** | **numpy, onnxruntime** |
| **`test_f1_b`(14)** | **9-C F1-B(-98): bn·concat·matmul_left·shape_cast 각 540회 = 2,160회 위반 0, onnxruntime 대조(rtol 1e-4), 전치 검산 9망, 적재기 무변화(181개 모델 order·ops·params·shapes·consumers 0 differ)** | **numpy, onnxruntime** |
| **`test_attack_first`(3)** | **9-C F4: `test_attack_first_equivalent`(toy on/off 시간 키 외 동일) · `_skips_prepare`(test_sat on에서 prepare 호출 0회·같은 반례) · `_cli_and_preset`** | — |
| **`test_sat_margin`(4)** | **9-C F5(-99): δ = 0 falsified / δ = 2\|m\| → unknown `shallow_counterexample` / δ = \|m\|/2 → falsified / toy δ = 1 verified 불변; `_default_identical`(δ 0·δ 0+scaled·인자 없음 = 시간 키 외 동일, 키 없음); `_presets`; `test_accept_cex`** | onnxruntime |
| **`test_inter_pad_device`(2)** | **-102: `test_inter_pad_cpu_identical`(cpu 경로 비트 동일 — stats.pad·arithmetic 문구 불변) · `test_inter_pad_cuda_selection`(cuda면 `INTER_PAD_CUDA`)** | — |
| **`test_engines`(4)** | **08-L F14: `test_lirpa_skip_without_extra` · `test_engine_sound_grid` · `test_engine_oracle_agreement`(두 엔진 하한 대조 — 상시 교차 검사) · `test_engine_unsupported_returns_unknown`; lirpa 미설치면 skip** | auto_LiRPA(선택) |
| **`test_leaf_toy_root`(확장)** | **9-C F13: `stats.leaf.unstable_hist_proved == {"1-5": 1}` 단언 추가** | z3, ortools |
| **`test_inter_cone` · `test_coverage_net_vs_ort` · `test_run_toy_cli`(변경)** | **9-C F6(-97): 기준 플랫폼은 종전 비트 동일·고정 버전 단언, 비기준 플랫폼은 `PLATFORM_TOL`(표 B-3a)** | — |
| **`test_inter_alpha_sound` · `test_inter_alpha_tighter` · `test_inter_alpha_off_identical`(개정 12차)** | **9-E-α F10-α: 무작위 소형 망 × ε에서 α 반복 뒤 구간이 격자 preactivation을 포함(위반 0); α 5회 뒤 Σ(u − l) ≤ α 0; iters 0 = 종전 비트 동일(toy·ACAS·L_root·stats)** | `tests/test_inter_alpha.py` |
| **`test_child_alpha_off_identical` · `test_child_alpha_conditions` · `test_child_alpha_sound` · `test_child_alpha_cli_and_probe`(개정 12차)** | **9-E-α F11: child_alpha 끔 = 비트 동일; min_L·max_depth 조건대로 자식 prepare 선택; 켬에서도 판정 건전; CLI·탐침 연결** | `tests/test_inter_alpha_child.py` |

| **`test_opt_dtype_*`(3) · `test_attack_stage.py`(11)(개정 13차, H-13 — -128 사람 확인 2026-10-28)** | **F9b: `--opt-dtype float32` 탐색 뒤 최종 L이 float64 평가값·기본 float64 = 비트 동일 · attack 2단계: `test_stage1_off_identical`(frac 0 = 변경 전 src와 28건 동일)·`AttackState` resume·`test_stage1_cli_preset`(`@cuda` 4항목 0.2·`cgan2026_s1`)** | — |
| **`test_act_relu_identical.py`(2) · `test_sigmoid_sound.py`(4) · `test_sigmoid.py`(8) · `test_support_matrix.py`(변경: `test_leaf_rejects_sigmoid`)(개정 13차, H-14 14-1)** | **G1 `test_act_relu_identical[lower\|upper]`·`_bound`: toy·ACAS 2_1 prop_3에서 `_back_act` = 종전 `_back_relu`(Λ·상수항 `torch.equal`, Inter·InterStack K 1·3, α 4종, L 동일) · `test_sigmoid_relaxation_sound`(20,000 구간 × 257점 × α 4종 위반 0) · `test_sigmoid_sound_grid[ibp\|crown]`(Gemm-Sigmoid 사슬 30망 × ε 4 × 추상화 3, 표본 20,000 + 2-D 201² 격자 위반 0) · `test_sigmoid_alpha_improves` · `test_sigmoid_batch_equivalence`(K = 2 = 조각별 1e−12) · `test_tanh_as_sigmoid`(변환 적재 forward = torch.tanh ≤ 1e−6) · `test_zono_sigmoid_sound` · `test_split_effective_dim`(792 선언 · 8 실질 → input) · no-ReLU 후퇴 2 · leaf는 Sigmoid 거부** | numpy, torch, onnxruntime |
| **`test_convT_sound.py`(`test_back_convT_adjoint` ×6 · `test_convT_sound_grid[bn False\|True]`) · `test_convT.py`(forward vs onnxruntime ×8, BN 접기 ×6, 거부 ×5 + nd)(개정 13차, H-14 14-2)** | **`_back_convT`가 순전파의 정확한 전치(⟨Λ, y(x)⟩의 x 기울기와 Λ_in 1e−12, Λ·y = Λ_in·x + const 1e−9; stride 1·2·(3,2), pads 대칭·비대칭, output_padding (1,1)·(2,1)) · ConvT-Relu(-BN) 사슬 9망 × ε 3 × inter 3 × 추상화 4 = 324 × BN 유/무 위반 0 · 접은 W·b = float64 계산과 비트 동일, forward 1e−5** | torch, onnxruntime |
| **`test_attack_only.py`(4) · `test_forward_only.py`(9) · `test_support_matrix.py`(변경: MaxPool → ForwardOnly)(개정 13차, H-14 14-3)** | **G3 `test_forward_only_never_verified`(toy unsat에서 unknown/no_abstraction, scope·payload, 위반 항 없음도 unknown, prepare도 unknown) · `test_forward_only_recheck`(sat toy → falsified, recheck 통과, out.txt sat) · `test_forward_only_run_instance`(CLI, `--attack none`) · `test_softmax_logit_surrogate`(포화 Softmax toy에서 surrogate로 반례, 조건 위반 시 None) · forward vs onnxruntime·Softmax axis 규칙·`test_sign_ste_grad`(기울기 항등)·`check_support` 규칙(Unsupported 우선)·leaf·지원 표 불변·거부·모양** | torch, onnxruntime |
| **`test_vnncomp_io_instances_missing_ok`(개정 13차, H-14 14-0)** | **`read_instances(missing_ok=True)`가 없는 파일을 경로 그대로 돌려 인스턴스 수를 유지하고, False면 종전 예외** | — |
| **`tests/test_attack_h15.py`(4: `test_ste_default_identical` · `test_adam_step_resume` · `test_init_vertex_in_box` · `test_ste_nograd_shortcut`)(개정 14차, H-15 15-1·15-2-fix)** | **G1 `--ste identity`(기본) = 종전 결과 동일 · `AdamStep`이 `AttackState` resume으로 끊어 이어도 한 번에 돈 것과 같음 · `--attack-init vertex` 시작점이 정확히 lo·hi 값이고 상자 안(폭 0 성분 고정) · 기울기 없는 입력에서 `SteConfig.apply`가 폭·마스크 계산 없이 `torch.sign`과 같은 값** | torch |
| **`tests/test_h15_T1_table.py`(2: `test_aggregate_known_pattern` · `test_partial_results`)(개정 14차, H-15 15-1)** | **T1 요인 표 스크립트(`scripts/tools/h15_T1_table.py`)의 집계가 알려진 패턴·부분 결과에서 체인 summarize 정의와 같음** | — |
| **`tests/test_attack_lattice.py`(11 함수 · 14 케이스)(개정 14차, H-15 15-3)** | **`test_lattice_parse` · `test_lattice_ok` · `test_lattice_default_identical[Apgd\|AdamStep]`(lattice None이면 topk 비고 "lattice" 키 없음) · `test_lattice_finds_integer_flip[Apgd\|AdamStep]`(정수 상자 Sign 토이에서 found, x 정수·상자 안, 재평가 U ≤ 0) · `test_lattice_deadline` · `test_lattice_skipped_non_integer_box` · `test_lattice_scope_and_opts` · `test_lattice_search_direct` · `test_lattice_sweep_finds_outside_first_chunk` · `test_lattice_multi_worse_keeps_single` · `test_lattice_ils_until_deadline[2]`(예산 + 0.2 s 안, ils_rounds ≥ 1)** | torch |
| **`tests/test_attack_cfg.py`(4: `test_parse_attack_cfg` · `test_attack_cfg_default_identical` · `test_attack_cfg_precedence` · `test_attack_cfg_cli_and_preset`)(개정 14차, H-15 15-4)** | **값 안 쉼표·오류 4종 · G1 cfg 없음 vs 전 키 기본 cfg → 시간 키 제외 결과 JSON 전체 동일(toy·test_sat·test_unsat), `scope.attack_cfg` = 기본 정규 문자열, `scope.attack` = apgd · cfg가 개별 플래그를 이김 · CLI와 프리셋 항목 `traffic_signs_recognition_2023` opts = `default` + 15-2·15-3 `--extra-args`** | — |
| **`tests/test_attack_history.py`(6 함수 · 8 케이스) · `test_attack_only.py::test_attack_only_scope_cleanup`(개정 14차, H-15 15-5)** | **`test_history_found[…]`·`test_history_patience[…]`(개선 이벤트만, U 엄격 감소·r 비감소, patience 종료 시 restarts − last_improve_r = patience) · `test_history_fixed_mode`(고정 재시작 모드는 키 없음) · `test_history_resume`(13-2 resume 누적) · `test_history_run_instance` · `test_history_child_attack_does_not_overwrite`(뿌리만 복사) · attack-only scope에서 `ATTACK_ONLY_SCOPE_DROP` 키가 빠지고 arithmetic이 attack-only 문구** | torch |
| **`test_device.py` · `test_inter_alpha.py`(변경: TIME_KEYS에 `t_s`·`last_improve_s`)(개정 14차, H-15 15-5)** | **이름 열거식 시간 키 집합에 새 시간 키를 더해 결과 비교에서 시간만 뺌** | — |
| **`tests/test_prepare_deadline.py`(5: `test_prepare_deadline_default_identical` · `test_prepare_deadline_sound` · `test_input_bisect_child_deadline` · `test_verify_budget_exhausted_timeout` · `test_candidate_recheck`)(개정 15차, H-16 16-2 (b)(c′))** | **G1 무작위 사슬 20망 `prepare` deadline None vs 먼 deadline 비트 동일 + toy `verify` 기본 vs `deadline_cut=False` 동일 · 가짜 시계로 행 배치 사이 중단 — IBP ⊇ 중단 결과 ⊇ 전부 조인 결과, 원소마다 full 또는 IBP 값, 앞 층 full·뒤 층 IBP, 표본 4,000점 위반 0, 이미 지난 deadline이면 IBP와 비트 동일 · InputBisect 자식 prepare: 이미 지난 deadline이면 `deadline_stats.hits` 2·자식 구간 = 자식 상자 IBP와 비트 동일(⊇ 종전 자식 구간), 먼 deadline이면 hits 0·종전과 비트 동일 · 예산 1 ms로 들어간 `verify` → `TIMEOUT`(VERIFIED 아님) + `stats.inter.deadline.hit` · recheck를 위반으로 바꾸면 toy verified → FALSIFIED `candidate_recheck`(반례 = 뿌리 최선점), attack None이면 `source` "bab"·domain·depth ≥ 1(-173 확장), 되돌리면 verified·키 없음** | onnxruntime |
| **`tests/test_local_search_opts.py`(7: `test_ls_config` · `test_ls_opts_default_identical` · `test_ls_float64_finds` · `test_ls_stall_stop` · `test_ls_starts` · `test_ls_opts_cli` · `test_ls_hybrid`)(개정 15차, H-16 16-6 -177·-178·-179)** | **`local_search_config(None)` = `LOCAL_SEARCH_OPTS`, 정규화·거부 · G1 `local_search_opts`를 기본 dict로 명시 vs 생략 → 판정·payload·scope(시간 키 제외) 동일, `scope.local_search`·`stats.local_search`에 새 키 없음, `presets_to_opts("default")`에 새 키 없음 · float64가 심은 얕은 위반 망에서 반례 발견(recheck 통과, `dtype` float64·`stop` found), float32·float64 목적 함수 값 1e-4 안; recheck를 늘 실패로 바꾸면 `recheck_fail` ≥ 1·FALSIFIED 아님 · `stall:3`이 연속 3회 무개선에 "stall"로 예산보다 일찍 끝남 · starts 3이면 격자 없이도 `AttackState.topk` ≥ 2점, `stats.local_search.starts` 2~3개·U_start 서로 다름·U_best = 최소 · CLI 인자 3개 파싱·기본값·거부 · hybrid: float32 1단계가 찾으면 `phase2` 없음, 위반 없는 망에서 stall 뒤 float64 2단계 기록(`phase1_stop`, `phase2.U_best` ≤ `U_start`)·판정 건전** | torch, onnxruntime |
| **`tests/test_attack_mix.py`(4: `test_mix_parse` · `test_mix_alternates` · `test_mix_first_restart_identical` · `test_mix_candidates_copy`)(개정 15차, H-16 16-6 -179)** | **`parse_attack_step("mix[:lr,decay]")`·`norm_step`·`make_attack(step="mix…")` → `MixStep`(`step_spec` 정규 문자열) · 시간 예산 재시작에서 APGD·Adam이 교대(`last_stats.rules` 차 ≤ 1), 끊긴 재시작 state의 `rule`로 resume · 첫 재시작 결과(점·U·steps)가 `Apgd`와 비트 동일 · `copy.copy` 뒤 `steps` 설정이 하위 객체(APGD·Adam)에만 반영되고 원본 불변(`_candidates` 경로)** | torch |
| **`tests/test_ort_search.py`(6: `test_ort_search_off_identical` · `test_ort_search_toy_finds` · `test_ort_search_no_new_verified` · `test_ort_search_deadline` · `test_ort_search_repro` · `test_ort_search_options`)(H-21 21-2, -242 · -243)** | **옵션 없음 = `off` = `run_instance(ort_search="off")`(payload·stats·scope 같음, 키 없음) · 상쇄 오차 normalizer 장난감 망(실수 margin +5.49e-7, onnxruntime float32 반례 18 %)에서 off verified → always falsified `"ort_search"`(반례 recheck 통과), rejected는 신호 A(재검사에서 떨어지는 후보를 내는 stub 공격)일 때만 · verified 아닌 판정(falsified·unknown·timeout) 불변 · deadline(전체 시간 ≤ timeout + 0.25 s, 남은 시간 0 → 평가 0회) · 같은 seed 같은 후보 · 옵션 왕복·CLI·presets_to_opts** | onnxruntime |

전체 **197개**(2026-10-02, 세션 07 커밋 6681fd8 시점; pytest 항목 수로 173 → 174(9-A-0) → 176(9a 기록 코드) → 190(9b·9c·9d·9e 병합) → 197(파서 1 + 탐침 4 + 프리셋 2); 실측 `197 passed in 364.57s`, Windows, OMP 4스레드·부하 하). `test_leaf_z3_hard_timeout`은 그 뒤 Z3 강제 중단 수정과 함께 추가되었고, 이때는 leaf 테스트만 돌려 22 passed였다(전체 재실행 없음 — 197에 포함되지 않음). 이전 기록: 173개(2026-10-01, 순서 8f 후; 160 + 8g 1 + 8h 1 + 8c 4 + 8d 3 + 8f 4; 실측 `173 passed in 249.66s`).

**(개정 10차) 테스트 수의 변화.** 전체 테스트는 197 → **199**(F6 뒤; 파일 수 불변, 2024 자료 clone으로 skip 0, 맥북 168.0 s) → **304**(F1 병합 지점 41b6003, + `test_f1_a` 88 + `test_f1_b` 14 + `test_attack_first` 3, 199.1 s) → **308**(F5 병합 지점 c15864b, + `test_sat_margin` 4, 208.1 s) → **310**(-102, + `test_inter_pad_device` 2, 202.8 s) → **312 passed · 4 skipped**(08-L 병합 102ad41, + `test_engines` 4; skip 4 = lirpa 미설치 환경의 `test_engines` 4개)로 늘었다. 마지막 값은 맥북 M2 Max 실측 203 s(부하 중)다. 08-L 환경(lirpa 설치, 클라우드 torch 2.11)에서는 `test_engines.py` 4개가 통과했다. 시간은 모두 맥북 부하 중 값이라 Windows 기준선(364.6 s)과 비교하지 않는다. **Windows 기준 플랫폼에서는 병합 뒤 전체 테스트를 아직 실행하지 않았다**(기대 312 passed — 기준 플랫폼이므로 `NN_VERIFIER_REFERENCE_PLATFORM` 없이 종전 비트 동일·고정 버전 단언이 그대로 통과해야 한다; 00_STATUS 절차 1).

**(개정 12차) 테스트 수의 변화.** Windows 기준 플랫폼에서 세션 09 시작 시 전체 테스트는 312 passed · 4 skipped 상당이었다(실행 셸에 `PYTHONPATH=src`가 없어 하위 프로세스 테스트 2개가 `No module named 'nn_verifier'`로 실패했고, 환경 변수를 주고 다시 돌려 통과 — 테스트 결함 아님). 이후 **315**(9-α-1, + `test_inter_alpha` 3) → **319 passed · 4 skipped**(9-α-2b 병합 지점, + `test_inter_alpha_child` 4; Windows 395.5 s, `results/logs/pytest_09_9a2b_win.log`)로 늘었다. skip 4는 lirpa 미설치 `test_engines` 4개다. Colab CUDA 건전성 셀(`test_sound_grid`·`test_lp_dominates_crown`·`test_inter_f32_pad` 등)은 7 passed · 1 skipped(skip = CUDA 기계의 `test_device_no_cuda`)이다. main 병합(2026-10-12, Linux 클라우드에서 수행) 뒤 Windows 전체 테스트는 아직 실행하지 않았다(기대 319 passed · 4 skipped).

**(개정 13차) 테스트 수의 변화(2026-10-28).** Windows 기준 플랫폼(Python 3.12.10 · torch 2.14.0+cpu · onnxruntime 1.30.0): H-13 13-6 병합 지점 main 10a8b5f **365 passed · 4 skipped**(852.7 s) = H-14 14-0 기준선(903.6 s, 병행 부하) → **380**(14-1 병합 40bf8ee, 878 s; 1차 379 + 1 failed는 `test_engines` 예시 op가 Sigmoid였던 테스트 결함 → LeakyRelu로 수정) → **410**(14-2 병합 774c4b3, 891 s) → **469 passed · 4 skipped**(14-3 병합 d472f5c, 920 s; `results/logs/pytest_h14_14-3_win.log`). skip 4는 lirpa 미설치·cuda 없음(종전과 같음). 14-4(지원 표 v5)와 14-5(체인)는 테스트를 더하지 않았다. main 11ed886(14-0~14-4) 병합 뒤 Windows 전체 테스트는 구현 세션 안에서 통과(00_STATUS 2026-10-26 밤 기록).

**(개정 14차) 테스트 수의 변화(2026-11-02).** Windows 기준 플랫폼(같은 버전), 모두 `PYTHONPATH=src`: H-15 15-0 기준선 main 3034b48 **469 passed · 4 skipped**(927.53 s, 탐침과 동시 실행, `results/logs/pytest_h15_base_win.log`) → **489**(15-3 T2 병합 3320f3f, 944.99 s; 15-1 옵션 3 + T1 표 2 + 15-2-fix 1 + 격자 14 포함) → **493**(15-4, worktree a65247d, 951 s; + `test_attack_cfg` 4) → **502 passed · 4 skipped**(15-5 병합 6181939, 990 s; + 이력 8 + scope 1). skip 4는 종전과 같음. 15-1 병합 지점(49ecd11)의 주 checkout 전체 테스트 수는 기록이 없고(worktree 1회 "1 failed, 470 passed, 5 skipped" — 벤치마크 정션 없음), handoff-15 → main 병합 뒤 Windows 전체 테스트는 아직 실행하지 않았다(사람; 기대 502 passed · 4 skipped).

**(개정 15차) 테스트 수의 변화(2026-11-05).** Windows 기준 플랫폼(Python 3.12.10 · torch 2.14.0+cpu · onnxruntime 1.30.0), `PYTHONPATH=src`: H-16 16-0 기준선 **502 passed · 4 skipped**(1,009 s, `results/logs/pytest_h16_base_win.log`) → **507**(16-2 (b)(c′) 80b13e6, 991 s, `pytest_h16_162b_win.log`; + `test_prepare_deadline` 5) → 507(-173 cab0e9a, 988 s, `pytest_h16_173_win.log`; `test_candidate_recheck` 확장, 수 불변) → **513**(16-6 1차 체인 G1, 8c10e6d, 1,008 s, `pytest_h16_166_win.log`; + `test_local_search_opts` 6) → **518 passed · 4 skipped**(16-6 보정 3d5a6e0; 2차 체인 1,010 s `pytest_h16_166b_win.log` · 3차 체인 922 s `pytest_h16_166c_win.log`; + `test_attack_mix` 4 + `test_ls_hybrid` 1). skip 4는 종전과 같음. handoff-16 → main 병합 뒤 Windows 전체 테스트는 아직 실행하지 않았다(기대 518 passed · 4 skipped).

**DECISIONS -92 채택(2026-10-02) — 플랫폼 허용오차(F6).** Colab Linux(torch 2.11.0+cu128의 CPU 경로)에서 `test_coverage_net_vs_ort[9]`·`[13]`(배치 vs 개별 순전파 상대 4.4e-6 > 허용 1e-6)과 `test_inter_cone[float32]`(원뿔 켬/끔 중간 구간 절대 6e-8, 비트 동일 요구)이 실패했다(168 passed · 3 failed · 2 skipped). 원인은 플랫폼·커널별 float32 합산 순서로 본다. 두 테스트를 플랫폼 허용오차(순전파 rtol 1e-5, 원뿔 구간 atol 1e-6)로 완화하되, Windows 기준에서는 비트 동일 단언을 별도로 유지한다. 허용오차 완화는 건전성 주장을 바꾸지 않는다(최종 L은 float64, pad는 그대로 적용). 구현은 HANDOFF-08(F6).

### B.6 VNN-COMP 스크립트 상세 (`scripts/`)

**표 B-7. VNN-COMP 규약 스크립트 3개와 우리 구현**

| 스크립트 | 인자(순서대로) | 해야 할 일 | 우리 구현 |
|---|---|---|---|
| `install_tool.sh` | `v1` | 의존성 설치·컴파일·라이선스. 한 번만 실행 | `pip install -r envs/requirements-server.txt`; 선택 의존성(z3·ortools)도 설치, Gurobi는 없어도 됨 |
| `prepare_instance.sh` | `v1` `<benchmark>` `<onnx>` `<vnnlib>` | 형식 변환·준비만, **분석은 금지**. 제한 10분. 0이 아닌 종료 코드 → 그 벤치마크 전체를 건너뜀 | `run.py --prepare-only`: ONNX 적재 + 지원 행렬 검사(`check_support`) + VNN-LIB 파싱. 지원 밖(collins의 LeakyRelu 등)이면 비영 종료로 정직하게 건너뜀 |
| `run_instance.sh` | `v1` `<benchmark>` `<onnx>` `<vnnlib>` `<out.txt>` `<timeout_s>` | 검증 수행, 결과 파일 작성. `timeout`은 외부에서도 강제됨(KILL) | `run.py --vnncomp-out <out.txt> --timeout <timeout_s> --attack apgd --abstraction crown` (벤치마크 이름별 프리셋은 `scripts/presets.json`) |

호출하는 쪽(주최 측 `run_single_instance.sh`)은 `.onnx.gz`**만** 풀어서 넘기고(**v0.4 정정: `.vnnlib.gz`는 그대로 넘긴다**; 필요 도구 bash·bc·timeout·gzip·sed·tail), `out.txt` 첫 줄을 읽어 CSV `CATEGORY,ONNX,VNNLIB,PREPARE_RUNTIME,RESULT_STR,RUNTIME`을 쌓는다. 빈 파일은 `no_result_in_file`. 우리 `io/vnncomp.py`는 이 CSV를 그대로 읽어 §3.7의 지표 표를 만든다.

### B.7 구현 순서와 완료 기준 (원본 v0.3 표, v0.4 수정 포함)

§3.1의 표 3-1은 이 표를 바탕으로 상태를 덧붙인 것이다. 아래는 05 v0.4 §7의 원본이다.

**표 B-8. 구현 순서와 완료 기준(05 v0.4 §7 원본)**

| 순서 | 작업 | 완료 기준 |
|---|---|---|
| 1 | 저장소 골격, `envs/`, `model/graph.py`(DAG + consumers, .gz), `model/support.py`, `spec/types.py`(max 의미), toy ONNX 생성, **TinyYOLO.onnx 적재** | toy·TinyYOLO 적재·순전파가 onnxruntime과 일치(TinyYOLO 중심점 다섯 로짓 [−7.16, −6.26, −3.90, −3.72, 0.43] 재현); Sigmoid·LeakyRelu ONNX가 prepare에서 error |
| 2 | `abstraction/base·ibp·crown(α 없이)·zono`, `prepare.py` — **사슬 망 먼저, 그다음 add2·avgpool·pad로 DAG** | `test_toy_numbers`, `test_sound_grid`, `test_lp_dominates_crown`, `test_dag_backward`, `test_support_matrix` (= 실험 A) |
| **2b** | **(v0.4 신설) 층별 CROWN 중간 구간의 역전파 원뿔 제한 실측** | 원뿔 제한 = 전체 계산(L_rows 소수 10자리 일치), 시간·메모리 기록 — **완료(EXPERIMENTS #2b)** |
| 3 | `spec/vnnlib.py`(**`load_cases`**), `spec/catalog.py`(3종 + brightness 예약), `result.py`(recheck), **`attack/` 3종** | toy 파싱, acasxu 명세 10개 + TinyYOLO 1개 왕복, `test_objective_max`, `test_attack_box`, `test_attack_cex` |
| 4 | `bab/domain·search·split·loop` + β **+ α(최종 목적, 순서 9에서 이동) + `prepare(inter, cone)`** | toy verified(조각 5), `test_split_union`, `test_beta_nonneg`, **`test_alpha_crown`, `test_inter_cone`, `test_bab_sound`** — **완료(#4)** |
| 5 | `run.py`, result.json, **`io/vnncomp.py`, `scripts/*.sh`**, `certificate.py`, `reuse.py` 뼈대 | 예 1 JSON 그대로 생성 + `out.txt` `unsat`; `test_vnncomp_io`; **[vnncomp2024_benchmarks의 `run_single_instance.sh`](https://github.com/ChristopherBrix/vnncomp2024_benchmarks/blob/main/run_single_instance.sh)로 toy·acasxu 1개씩 실행되어 CSV 행이 생김**(실제: Git Bash `bc` 부재로 보류, `run_benchmark`로 대체 — DECISIONS -42). D10 JSON 형식 확정 |
| **6** | **ACAS Xu 186개(v0.4 재정의, HANDOFF-03)**: 사전 작업 — float32 조이기(H3-1)·공격 변경(H3-3)·ACAS에서 inter ibp/crown 비교 후 기본값 결정(H3-2) | VNN-COMP 2024 결과와 대조, **잘못된 인증 0건**, 공격 3종 비교표 186개로 확장 |
| **7** | **TinyYOLO 72 인스턴스(v0.4: 순서 6 결과 검토 후 HANDOFF-04)** — 기준선: float32 조이기(≈103 s) + α20 + 남은 시간 BaB(300 s 안); 이어서 몇 문제로 "일부 층만 조이기" 비교 | **인스턴스별 result.json + out.txt + CSV; VNN-COMP 결과와 대조(잘못된 인증 0건이 절대 조건, 나머지는 unknown 허용); EXPERIMENTS.md #7a~#7c** |
| 8 | `leaf/z3_leaf.py` → `milp_leaf.py`(HiGHS) → gurobi 옵션 | `test_leaf_agree`, 06_compare 표(ACAS Xu) |
| 9 | **중간 구간용** α 최적화(최종 목적 α는 순서 4로 이동), GTSRB 학습·밝기 명세, `InputBisect` 결정(→ 순서 8b로 이동) | 예 4 결과표, δmax 스크립트 |
| 10 | `server/app.py`, Dockerfile, Koyeb 절차 README | `/docs`에서 toy·acasxu·yolo 프리셋 실행 |
| 6단계 과제(프로토타입 밖) | (a) IVAN reuse·reorder (b) 충돌 절 재사용 (c) 절 최소화 (d) `model/compose.py` (e) 차분 추상화 (f) 인증서 체커 (g) **`LeakyRelu`·`MaxPool`·`Sigmoid`·`Resize` → collins_aerospace_benchmark** (h) Transformer(부록 A.4.3 착수 조건) | 각각 EXPERIMENTS.md에 §3.7 지표로 기록 |

각 순서가 끝나면 "실행 결과 / 기대 결과 / 해석 / 한계 / 설계 영향"을 `docs/EXPERIMENTS.md`에 남기고 `00_STATUS.md`를 갱신한다.
