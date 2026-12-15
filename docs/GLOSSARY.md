# GLOSSARY — 용어와 개념 설명


> **공개판 안내**: 이 문서는 내부 개발 문서를 옮긴 것이다. 본문의 `HANDOFF-nn`·`H-nn`·`DECISIONS -nnn`·`EXPERIMENTS #…`·"순서 N"·"리포트 §…"와 `results/…` 경로는 내부 개발 기록의 번호이며, 그 기록은 이 저장소에 없다.
이 저장소 문서에 나오는 용어를 쉬운 말로 풀어 둔다. 각 항목은 "무엇 · 왜 중요한가 · 이 저장소의 어디". 다른 도구·논문에 관한 서술은 사전 지식이며, 해당 원문을 이 저장소에서 확인한 것은 아니다.

## 검증 일반

| 용어 | 뜻 |
|---|---|
| **검증기 (verifier)** | "입력을 이 범위 안에서 어떻게 흔들어도 출력이 조건을 만족하는가"를 수학적으로 판정하는 도구. 몇 개 예시를 돌려 보는 시험과 달리 범위 안의 **모든** 입력을 다룬다 |
| **판정 5종** | `verified`(성립 증명) · `falsified`(반례 발견, recheck 통과) · `unknown`(결론 없음) · `timeout`(예산 초과) · `error`(지원 밖 등). VNN-COMP `out.txt`의 `unsat`/`sat`/`unknown`/`timeout`/`error`에 1:1 대응(`src/nn_verifier/result.py`) |
| **건전성 (soundness)** | 틀린 "verified"를 절대 내지 않는 성질. 이 프로젝트의 최우선 원칙. 탐색 실패·시간 초과는 verified가 아니다 |
| **완전성 (completeness)** | 시간이 충분하면 결국 verified/falsified 중 하나를 낸다는 성질. BaB가 이것을 되찾는다 |
| **반례 (counterexample)** | 조건을 깨는 실제 입력. 공격이나 잎 판정이 찾은 점은 "후보"이고, onnxruntime으로 다시 계산해 확인(recheck, 순서 3)한 뒤에만 falsified |
| **상자 (Box)** | 입력의 범위 lo ≤ x ≤ hi(성분별). VNN-LIB의 `X_i` 상·하한. 폭 0인 성분도 허용(TinyYOLO에서 클리핑된 픽셀 35개) |

## 명세

| 용어 | 뜻 |
|---|---|
| **VNN-LIB** | 검증 문제를 적는 표준 텍스트 형식(S-식). 입력 상자와 출력의 **위반 조건**을 적는다. 최상위 `assert` 여러 개는 논리곱 |
| **Objective(C, d)** | 위반 항 하나를 행렬로 쓴 것. 값 m(y) = maxᵢ(Cᵢ·y − dᵢ). verified ⇔ 모든 x에서 m > 0 (`spec/types.py`) |
| **max 의미** | 위반 조건 "모든 행 ≤ 0"의 부정은 "**적어도 한 행** > 0" → 행의 최댓값 > 0. "모든 행 > 0"은 지나치게 강한 조건이다(사양 05 §2.1). TinyYOLO: 앵커 5개 중 적어도 하나의 신뢰도 로짓 > −1 |
| **항 (term) · 논리합** | `(or T₁ T₂ …)`의 각 T. 모든 항이 성립해야 verified → 하한은 L = min_k maxᵢ L_{k,i} |
| **violated(y)** | 출력 y가 위반 항을 만족(모든 행 ≤ 0)하는지 검사. recheck의 핵심 조건 |

## 모델·그래프

| 용어 | 뜻 |
|---|---|
| **ONNX · opset** | 신경망 교환 형식과 그 연산 규약 버전. TinyYOLO는 opset 9(`Pad`가 속성 형식) |
| **DAG · 잔차 연결 (residual)** | 계산이 두 갈래로 나뉘었다가 `Add`에서 합쳐지는 구조. 일직선(사슬, `is_chain()`)이 아니다. 우리 이름으로 두 변수 Add = `Add2` |
| **consumers** | 한 텐서를 입력으로 쓰는 노드 목록. 역전파에서 합류 계수 합산에 쓴다(`model/graph.py`) |
| **Affine** | 상수 피연산자 Sub/Div/Mul/Add를 scale·shift로 정규화한 op 이름 |
| **지원 행렬 (SUPPORT)** | (추상화, op) → 지원 여부. 밖이면 예외 대신 `Result(ERROR, unsupported_op)`(`model/support.py`). 지금 11종: Gemm, MatMul(상수), Conv, Relu, Flatten, Reshape, Affine, Add2, AveragePool, GlobalAveragePool, Pad |
| **onnxruntime** | ONNX 표준 실행기. 우리 계산의 대조 기준이자 recheck의 기준. 버전 1.30.0 고정 |
| **float32 · 방향 반올림** | 신경망은 float32로 실행되고 증명은 실수 기준이라 미세한 차이가 남는다. 우리는 방향 반올림을 하지 않으므로 이를 `Result.scope.arithmetic`에 적는다 |

## 하한 계산(추상화)

| 용어 | 뜻 |
|---|---|
| **하한 L** | 상자 안 모든 x에서 m(x) ≥ L이 보장되는 값. L > 0이면 verified. 실제 최솟값보다 크면 안 된다(건전성) |
| **추상화 (abstraction)** | 하한을 구하는 방법의 총칭(경계 전파(bound propagation)로 구현). `abstraction/` 아래 IBP·CROWN·조노토프. **판정의 목표**는 둘 중 하나: 증명(모든 조각에서 L > 0 → verified) 또는 반증(실제 점에서 U ≤ 0 + recheck → falsified); 둘 다 못 하면 unknown/timeout |
| *구 용어: 봉투(envelope) · 되밀기* | 2026-09-29(순서 7-0)까지 코드·문서에서 "추상화"·"역전파"를 이렇게 불렀다. DECISIONS·EXPERIMENTS·세션 기록·HANDOFF-01~04에는 옛 이름이 남아 있다 |
| **IBP** (Interval Bound Propagation) | 층마다 성분별 [최소, 최대]만 앞으로 전달. 가장 빠르고 가장 느슨하다. 변수 사이의 상쇄를 모른다. 우리 설계에서는 중간 구간 생산자 |
| **CROWN** | 출력 목적에서 입력 쪽으로 선형 계수를 **거꾸로 밀어**(역전파, backward) 하한을 구한다. 합류 지점에서는 계수를 더하고, Conv는 conv_transpose2d로 되민다 |
| **조노토프 (zonotope) · DeepZ** | 값을 "중심 + Σ계수×잡음(−1~1)"으로 들고 앞으로 전달. 입력 사이 상관을 유지해 촘촘하지만, 잡음 항이 많아지면 메모리를 많이 쓴다(TinyYOLO에서는 약 2.8 GB 이상으로 생략) |
| **중간 구간 (Inter)** | 각 ReLU 입력의 [l, u]. 이것이 느슨하면 CROWN도 느슨해진다. 지금 설계는 IBP로 한 번(사양 05 §2). TinyYOLO에서 한계가 드러났다(DECISIONS -20·-22) |
| **불안정 ReLU (unstable)** | 입력 범위가 0을 가로지르는(l < 0 < u) ReLU. 켜질지 꺼질지 몰라 근사가 필요하다. TinyYOLO에서 IBP 기준 112,204 / 167,648 |
| **ReLU 완화 (relaxation)** | 불안정 ReLU를 직선 두 개로 가둔다. 상한선 λ(z − l), λ = u/(u − l)(두 끝점 연결, 하나로 정해짐). 하한선 h ≥ αz(0 ≤ α ≤ 1이면 모두 건전) |
| **α (하한 기울기)** | 하한선의 기울기. 대표 선택: 0 · u/(u−l)(원래 CROWN 기본) · 0/1 중 면적 작은 쪽(DeepPoly). 우리는 **α=0 고정**(DECISIONS -1). 뉴런별 최적화는 α-CROWN(순서 9 예정) |
| **β** | 분할 조건(z ≥ 0 또는 z ≤ 0)을 라그랑주 승수로 목적에 넣는 값. β-CROWN, 순서 4 예정 |
| **삼각 완화 LP** | 불안정 ReLU마다 h ≥ 0, h ≥ z, h ≤ λ(z − l) 제약을 두고 선형계획으로 최솟값을 구한 것. 같은 중간 구간에서 CROWN보다 항상 크거나 같다(`test_lp_dominates_crown`) |
| **역전파 원뿔 (backward cone)** | 목표 출력에 0이 아닌 계수로 이어지는 뉴런들의 집합. 원뿔 밖 뉴런의 완화는 L에 영향이 없다 → 중간 구간을 조일 때 건너뛸 수 있다(제안, 미실측) |

## 탐색·공격 (순서 3 이후)

| 용어 | 뜻 |
|---|---|
| **BaB** (Branch and Bound) | 불안정 뉴런을 "켜짐/꺼짐"으로 나눠 조각마다 다시 하한을 구하는 탐색. 모든 조각이 L > 0이면 verified(순서 4) |
| **활성 분할 · BaBSR** | ReLU 활성 여부로 나누는 분할과, 어느 뉴런을 먼저 나눌지 정하는 점수 규칙 |
| **공격 (FGSM · PGD · APGD)** | 경사를 따라 조건을 깨는 입력을 찾는 방법. 한 스텝(FGSM), 반복 투영(PGD), 적응 스텝(APGD). 찾은 점은 후보일 뿐(순서 3) |
| **recheck** | 후보 반례를 onnxruntime 고정 버전·원 모델·원 상자로 다시 계산해 위반 항 전체가 성립하는지 확인. 통과해야 falsified(순서 3) |
| **잎 정확 판정 (leaf: Z3 · MILP)** | 불안정 뉴런이 적은 조각을 SMT·정수계획으로 정확히 푸는 옵션(순서 8) |

## 대회·벤치마크

| 용어 | 뜻 |
|---|---|
| **VNN-COMP** | 신경망 검증 국제 대회. 문제(ONNX + VNN-LIB), 시간 제한, 결과 형식(`out.txt`), 채점(정답 +10, 오답 −150)을 정한다 |
| **yolo_2023 / TinyYOLO** | 1순위 실행 예제. 52×52 입력의 단순화 YOLOv2. 문제 72개, 문제당 300 s. 구조 그림: [figures/TinyYOLO_netron.png](figures/TinyYOLO_netron.png) |
| **ACAS Xu** | 항공기 충돌 회피 망(입력 5, ReLU 300). 정답표가 있는 고전 문제로, 우리 도구의 정확성 게이트(순서 6) |
| **toy2x2** | 손으로 답을 아는 검산용 망(입력 2, ReLU 2). 참 최솟값 0.10; IBP −0.40, CROWN −0.05, zono −0.05 |

## 도구·환경

| 용어 | 뜻 |
|---|---|
| **α,β-CROWN · NeuralSAT** | 대회 상위 검증기. CROWN 계열 중간 구간 + α 최적화 + BaB(β 또는 DPLL(T) 방식)를 GPU에서 쓰는 것으로 알려져 있다(사전 지식, 이 저장소에서 확인하지 않음) |
| **Netron** | ONNX 그래프를 그림으로 보는 도구. 로컬 실행으로 구조 그림을 만들었다(`.venv`에만 설치, requirements에는 없음) |
| **VC++ 재배포 패키지** | Windows에서 torch·onnxruntime의 C++ 내부가 필요로 하는 런타임 DLL. 14.3x 이상 필요(DECISIONS -12) |

---

## 리포트 부록 D(용어)에서 이동 — 2026-10-12

본문과 부록에 반복해서 나오는 말을 한 번만 풀어 둔다(04 핵심 로직 골격 v0.5 §0.1에서 옮김). 정의는 01 배경지식과 같다. 이 리포트의 **추상화**(abstraction)는 경계 전파(bound propagation)로 구현하며, 이전 문서와 현재 코드의 "봉투(envelope)"와 같다. **역전파**(backward bound propagation)는 이전 문서의 "되밀기"와 같고, 학습의 기울기 역전파와는 다르다(§2.4).

**용어 방침(개정 9차).** 2026-10-02부터 본문은 영어 원어를 주로 쓰고 한글을 병기한다(예: per-domain retightening(조각별 재조이기)); 기존 절은 한글 위주 표기를 그대로 두며 이 표로 대응한다. 표 D-2는 이번 개정에서 원어로 쓰기 시작한 용어다.

**표 D-1. 핵심 용어**

| 용어 | 뜻 | 예 |
|---|---|---|
| 여유 함수 m(x) (margin) | 입력 x에서 성질이 위반되기까지 남은 여유. 출력 로짓의 선형식으로, 양수면 성립·0 이하면 위반. 검증은 "B 안의 모든 x에서 m > 0" = "가장 나쁜 x에서도 m > 0"이므로 최소화 문제 min_{x∈B} m(x) > 0이 된다 | 분류: 정답 로짓 − 최강 경쟁 로짓. TinyYOLO: max(앵커 5개 로짓) + 1 (중심 이미지에서 1.43) |
| ε과 δmax | ε은 검사할 입력 상자 B의 반경(무엇을 검사할지), m은 그 안에서 출력이 얼마나 안전한지. ε이 클수록 min m은 작아진다. min m이 0이 되는 ε이 δmax(인증 반경). 검증기가 보고하는 δmax는 "증명할 수 있었던" 반경이라 실제보다 작거나 같다 | — |
| 하한 L · 상한 U | L: 추상화가 "모든 x∈B에서 m(x) ≥ L"을 수학적으로 보장하는 값. U: 공격이 찾은 실제 점 x*의 m. 항상 L ≤ min m ≤ U. L > 0 → verified, U ≤ 0(+재검증) → falsified, 그 사이 → 쪼개거나 unknown | toy: L −0.05, min m 0.10, U 0.10 |
| 불안정 뉴런 (unstable) | ReLU 입력 z의 범위 [l, u]가 0을 걸치는(l < 0 < u) 뉴런. 켜질 수도 꺼질 수도 있어 꺾인 모양이 남는다. 근사와 오차는 이 뉴런에서만 생긴다 | TinyYOLO: IBP 기준 112,204 / 167,648 |
| 중간 구간 (intermediate bounds) | 뉴런별 [l, u]. 어느 뉴런이 불안정인지와 완화 직선의 기울기 λ = u/(u−l)을 정한다. IBP로 한 번(싸고 느슨) 또는 층별 CROWN(뉴런을 잠시 출력으로 보고 역전파; 비싸고 촘촘)으로 구한다. 기본값은 층별 CROWN(원뿔 제한, float32 + 여유 10⁻⁵; 순서 6b, DECISIONS -49)이다. 예: z₁ = x₁+x₂, z₂ = x₁−x₂, w = z₁−z₂, x ∈ [−1,1]²이면 IBP는 w ∈ [−4, 4], CROWN은 w = 2x₂ → [−2, 2] | TinyYOLO L: IBP −38,405 → 층별 CROWN −2.62 |
| 완화 (relaxation) | 불안정 ReLU를 두 직선 사이 영역에 가두는 것. 영역이 꺾인 선을 통째로 덮으므로 틀리지 않고, 넓을수록 헐겁다. 조노토프는 평행한 두 선(파이프), CROWN은 위 선 λ(z−l)에 아래 선을 원점 지나는 αz(문짝, α ∈ [0,1])로 둔다. α-CROWN은 α를 경사 상승으로 고른다 | toy는 계수가 모두 음수라 α가 무효 |
| 삼각 완화와 LP | 삼각 완화 = 꺾인 선 위, 위 직선 아래의 삼각형(꼭짓점 (l,0)·(0,0)·(u,u)). LP(선형 계획법, Linear Programming)는 이 삼각형 제약과 층 식을 전부 넣고 m의 최소를 정확히 푼 값 — "이 완화로 얻을 수 있는 최선의 L". 테스트의 기준값으로만 쓴다(느림) | toy LP = CROWN = −0.05 |
| 역전파 원뿔 (backward cone) | 검증할 출력에 역전파 계수 Λ가 0이 아닐 수 있는 뉴런 집합 = 출력 칸의 수용영역(receptive field), 모델 체킹의 cone of influence. 원뿔 밖 뉴런은 아무리 조여도 L이 변하지 않으므로 건너뛴다(결과 동일) | TinyYOLO 칸 84: 층별 92→5 % |
| IBP의 역할 | 중간 구간을 IBP로만 만드는 설계는 버렸지만 IBP는 남는다: 조일 뉴런 거르기(IBP 불안정만), 층별 CROWN 결과와 교집합(안전망), 원뿔 밖 뉴런의 값, 첫 ReLU 층(입력의 어파인 함수라 IBP가 정확) | 비용 0.005 s |
| BaB (branch and bound) | 불안정 뉴런을 켜짐/꺼짐으로 나눠 조각마다 L을 다시 구한다. ReLU를 정확히 푸는 MILP·SMT는 최악에 2^(불안정 수)개 경우를 보지만, BaB는 필요한 뉴런만 쪼개고 L > 0인 조각은 멈춘다. 모든 조각이 L > 0이면(큐가 비면) 전체가 증명된 것 = "분기 소진(bab_exhausted)" | toy: 조각 5개 |
| β | 조각의 분할 조건(z ≥ 0 등)을 하한 계산에 반영하는 라그랑주 승수(β ≥ 0). 없으면 조각 밖의 점에서 최악을 계산해 쪼갠 의미가 사라진다 | toy z₁ ≤ 0: 0.30 → 0.44 |
| 격자·LP 대조 검사 | 추상화 **코드**의 검사이지 성질의 통계적 검증이 아니다. L은 수학적 보장이지만 코드 버그가 있으면 틀린 L이 나오므로, 다른 경로로 계산한 표본 최소값·LP 값과 대조한다(L이 그보다 크면 버그) | 900회 위반 0 |
| sat / unsat | VNN-COMP 규약. VNN-LIB에는 위반 조건을 적고, `sat` = 위반 입력 존재(falsified), `unsat` = 없음(verified) | toy out.txt = unsat |
| recheck | 공격이 찾은 후보 점을 고정 버전 onnxruntime으로 원 모델·원 상자·원 위반 조건에서 다시 확인. 통과 전에는 falsified가 아니다 | — |

**표 D-2. 원어 표기 용어(개정 9차 추가)**

| 원어 | 한글(기존 표기) | 뜻 |
|---|---|---|
| domain | 조각 | BaB의 단위 = 입력 상자 X + 분할 제약 목록(박스 2-11) |
| root | 뿌리 | 분할 제약이 없는 첫 domain |
| per-domain retightening | 조각별 재조이기 | 분할 뒤 그 domain 안에서 뒤 층 intermediate bounds를 다시 계산(박스 2-6·2-9) |
| intermediate bounds | 중간 구간 | 뉴런별 [l, u](표 D-1) |
| triangle relaxation | 삼각형 완화(삼각 완화) | 불안정 ReLU를 삼각형 영역에 가두는 완화(표 D-1 "삼각 완화와 LP") |
| split score | 분할 점수 | 어느 unstable neuron을 쪼갤지 정하는 점수(BaBSR 계열, `ActivationSplit.scores`) |
| unstable neuron | 불안정 뉴런 | l < 0 < u인 ReLU 뉴런(표 D-1) |
| backward bound propagation | 역전파(되밀기) | 출력 선형식을 입력 쪽으로 밀어 하한을 구하는 것(§2.4) |
| local search | 국소 세밀 탐색 | root attack 최선점에서 좌표 하강으로 얕은 반례를 찾는 단계(§3.5.4, 순서 9e) |
| leaf exact decision | 잎 정확 판정 | domain 하나를 Z3·MILP로 정확히 푸는 것(§3.5.5, 기본 꺼짐) |
| domain batching | 조각 배치화 | 여러 domain의 역전파를 한 텐서 배치로 처리(9-D, F9) |
| pad(inter pad) | 여유(조이기 여유) | float32 tightening 뒤 구간에 더하는 여유 10⁻⁵·(1+\|b\|)(-45). (개정 10차) 장치별 값: `prepare.inter_pad(device)` — cpu 1e-5, cuda 2e-5(-102, §7.10) |
| engine | 엔진 | 하한 계산 구현: `crown`(스크래치) / `lirpa`(auto_LiRPA)(§3.8) |
| FSB | — | Filtered Smart Branching([De Palma 외, 2021](https://arxiv.org/abs/2104.06718)) — 값싼 하한 추정으로 BaBSR 후보를 재평가하는 분할 규칙 |
| attack-first | — | (개정 10차) root attack·local search를 tightening(`prepare`)보다 먼저 돌리는 실행 순서. 반례가 나오면 tightening을 생략한다(F4, `verify(attack_first=True)`, 박스 2-10) |
| shallow counterexample | 얕은 반례 | (개정 10차) recheck는 통과했지만 m이 −δ_eff < m ≤ 0이라 플랫폼 간 반올림 차이로 부호가 뒤집힐 수 있는 반례. 대회 모드에서 sat으로 내지 않고 기록만 한다(F5, §3.6) |
| sat margin δ | 반례 margin | (개정 10차) 얕은 반례를 가르는 문턱. δ_eff = δ, 또는 `--sat-margin-scaled`면 δ·(1+‖y‖∞). 기본 0, 대회 프리셋 1e-4 scaled(-99) |
| BatchNormalization folding | BN 접기 | (개정 10차) 추론 모드 BN의 어파인 a·x + b를 앞 Conv/Gemm/MatMul의 가중치·편향에 합쳐 노드를 없애는 것. 가중치 재반올림 ≤ 2⁻²⁴(F1, -98) |
| selection index | 선택 색인 | (개정 10차) arange를 선택 op(Slice·Gather·Transpose)의 순전파에 통과시켜 얻은 평탄 색인. 역전파를 `index_add` 하나로 만든다(`base.selection_index`, -98) |
| reference platform | 기준 플랫폼 | (개정 10차) 비트 동일·고정 버전 단언을 적용하는 플랫폼 = Windows 고정판(torch 2.14.0+cpu·onnxruntime 1.30.0). `tests/conftest.py REFERENCE_PLATFORM`(-97) |
| platform tolerance | 플랫폼 허용오차 | (개정 10차) 비기준 플랫폼에서 합산 순서 차이만큼 완화한 허용오차(`PLATFORM_TOL`, 표 B-3a). 건전성 테스트에는 두지 않는다 |
| oracle engine | 오라클 엔진 | (개정 10차) 판정 경로에는 쓰지 않고 같은 문제에서 우리 하한과 대조하는 데만 쓰는 독립 구현. 현재 auto_LiRPA(`abstraction/lirpa.py`, -104 제안) |
| conflict(정답표) | 충돌 | (개정 10차) VNN-COMP 결과에서 유효 반례가 있는데 다른 도구가 unsat이라 답한 인스턴스. 2026 soundnessbench 8·sat_relu 15(-95; 정답 대조 `--conflict-as-sat`) |
