"""CrownAbstraction — 출력 목적 행에서 입력까지 DAG 되밀기. 조각(Domain)의 분할 조건은 중간 구간 잘라내기 + β 승수로, 불안정 ReLU
하한 기울기 α(최종 목적에만)와 β를 한 루프에서 투영 경사 상승으로 최적화한다. 층별 CROWN 중간 구간(원뿔 제한)도 여기(intermediate).

보장하는 것: 어떤 α ∈ [0, 1]·β ≥ 0에서도 실수 산술에서 모든 x∈조각에 대해 행별 Cᵢ·y − dᵢ ≥ L_rows[i] (αz ≤ ReLU(z), 분할 조건
  sign·z ≥ 0에서 −β·sign·z ≤ 0). 최종 L은 최적화 중 본 값들의 최댓값이며 각 값이 건전하므로 최댓값도 건전하다.
  핵심 되밀기는 base.backward 하나만 부른다(층별 중간 구간도 같은 함수). 층별 조이기(intermediate)는 기본 float32로 되밀고
  여유 pad·(1+|경계|)를 더한 **뒤** IBP(float64)와 교집합한다(H3-1) — 여유는 #2b·test_inter_f32_pad 실측 기반 경험값이다.
  조각의 상자·중간 구간은 base.box_for·inter_for로 얻는다(입력 분할 자식은 자기 상자와 다시 조인 Inter를 가짐, HANDOFF-05 §2.1).
  조각별 부분 재조이기(순서 8d)는 intermediate(rows=…)를 조각 구간·조각 상자로 부르는 같은 경로다(bab/loop.retighten_domain).
  upper(순서 9e)는 같은 backward 경로의 sense="upper"로 행별 선형 상한 ū(x) ≥ Cᵢ·y − dᵢ를 낸다(후보 확장 (b)의 꼭짓점용; 판정에는 쓰지 않음).
  중간 구간용 α 최적화(순서 9-α-1, F10-α, HANDOFF-09 §2): intermediate(alpha_iters > 0)는 512행 배치마다 α ∈ [0, 1]을 Adam으로 올리며,
  매 반복의 행별 하한이 모두 건전하므로 행별 최선값(반복마다 max)도 건전하다 — 최선값 → pad → IBP 교집합 순서는 α 0과 같다.
  alpha_iters = 0(기본)이면 종전 no_grad·α = 0 경로를 그대로 돈다(비트 동일, test_inter_alpha_off_identical).
  조각 하한은 bound_batch(순서 10-1) 하나로 계산한다 — K개 조각을 한 번에 되밀어도 조각 k의 값은 조각 k의 상자·구간·α·β만 쓰므로 위 보장이
  조각마다 성립하고, bound는 K = 1 포장이라 종전 경로와 비트 동일하다(test_batch_k1_identical_bound).
  opt_dtype(순서 13-1 F9b, HANDOFF-13 §2.1): α·β 탐색(Adam 반복의 되밀기)만 opt_dtype(float32 가능)으로 하고, 반복이 끝나면 최선 α·β를
  float64로 올려 float64 되밀기 1회(no_grad)로 L·L_rows·A·lam_relu를 낸다 — 어떤 α ∈ [0, 1]·β ≥ 0에서도 하한이 유효하므로 보고 L의
  건전성 근거는 전부 float64일 때와 같다(test_opt_dtype_sound·test_opt_dtype_final_f64). 기본 float64면 종전 연산 그대로(비트 동일,
  test_opt_dtype_off_identical). 최종 평가는 항상 조각 범위를 chunk(기본 K/4)로 나눠 같은 α·β로 하고, chunk마다 조각별 결과(rows="decisive"면
  L 결정 행 하나)만 host로 옮긴다(순서 13-4 F9b-4 (a)) — 조각별 값의 식은 같으므로 보장도 같고, record·Λ_in의 K × R행 전체를 장치·host에
  만들지 않는다(test_final_chunks_host_peak). chunk가 CUDA OOM이면 그 chunk만 반씩 다시(test_final_f64_split_on_oom). K = 1이면 종전과 비트 동일.
  deadline(순서 13-4 F9b-4 (b)): bound·bound_batch(deadline=)는 α·β 반복 중 deadline을 넘으면 다음 step 전에 멈추고 그때까지의 최선 α·β로
  최종 평가한다 — 예산을 배치 안까지 지킴(어떤 α ∈ [0, 1]·β ≥ 0도 건전하므로 결과 유효, test_bound_deadline). None·미도달이면 비트 동일.
  F9b-5 D1(DECISIONS -144): 최종 float64 평가도 둘째 chunk부터 시작 전에 deadline을 보고, 지났으면 남은 조각은 None(미평가; 평가 수 =
  last_bound_done) — 평가된 조각 값은 같은 식(비트 동일), 미평가 조각은 L이 없으므로 bab이 열린 채 큐에 둔다(test_final_eval_deadline_open).
  rows(순서 13-4 F9b-3 (b)): bound_batch(rows="decisive")는 최종 평가 텐서에서 조각별 L 결정 행(base.decisive_row) 하나만 독립 사본으로
  꺼내 A·lam_relu (1, …)·row를 채운다 — 같은 텐서의 같은 행이라 값은 rows="all" 결과의 그 행과 비트 동일하고(L·L_rows·α·β 동일),
  K × (R행 전체) numpy 사본을 만들지 않는다(test_bound_batch_rows_decisive_values). 기본 "all"은 종전 경로 그대로.
  intermediate 행 묶음(DECISIONS -189): batch를 원소 예산(base.MEM_ELEMS/2 ÷ 최대 활성 크기)으로 상계하고 CUDA OOM이면 같은 행을 반 묶음으로
  다시 한다 — 행은 서로 독립이라 행별 값의 식·건전성은 같다(상계·OOM이 없으면 종전 경로 비트 동일; 층 stats에 batch_cap·oom_halvings는 그때만).
  intermediate deadline 보충(DECISIONS -191 (2)): 층의 첫 행 배치 앞과 중간 구간 α 반복 사이에서도 시계를 읽어 멈춘다 — 멈춘 행·층은
  넘겨받은 구간(IBP), α는 행별 최선(반복 0 포함)이라 건전. 미도달이면 시계만 읽고 비트 동일. 근거 = EXPERIMENTS #18-4e·#18-4g·#18-G184
  (제한 30 s 건 40.0 s·33.3 s); -140·-157 deadline 전달의 보충; 우리 변형(문헌 기법 아님 — 시계 검사만, bound 식·건전성 불변).
보장하지 않는 것: opt_dtype = float32 탐색이 float64 탐색과 같은 α·β를 찾는다는 것(보고 L이 ±ε 다를 수 있음 — 판정 동일은 실측 대상),
  재조이기가 L을 올린다는 것(설정·빈도는 bab의 retighten), 최적화의 수렴, 중간 구간 α가 다음 층·최종 L을 단조로 좁힌다는 것
  (한 층의 행별 최선은 반복 0(α = 0) 이상이지만 다음 층·분할 점수에 주는 효과는 실측 대상), float32 반올림 오차가 여유 안에 든다는 증명
  (경험값 — Result.scope.arithmetic에 명시), K > 1 배치 결과가 조각별 bound와 비트 동일함(float64 상대차 시험, test_batch_equivalence;
  최종 평가 chunk도 K > 1에서는 마지막 비트만 다를 수 있음), deadline을 정확히 지킨다는 것(진행 중 반복 1회·최종 float64 평가 chunk 1개·결과 만들기
  시간만큼 넘을 수 있음 — F9b-5 D1 뒤; intermediate는 진행 중 행 배치 1개 또는 α 반복 1회), deadline으로 멈춘 L이 끝까지 돈 L만큼 조여진다는 것.

Basis
  Literature: Zhang, H. et al. (2018). Efficient Neural Network Robustness Certification with General Activation Functions (CROWN).
    NeurIPS 2018. arXiv:1811.00866 (§3: backward linear bounds).
    Xu, K. et al. (2021). Fast and Complete: Enabling Complete Neural Network Verification with Rapid and Massively Parallel
    Incomplete Verifiers (α-CROWN). ICLR 2021. arXiv:2011.13824 (optimised lower slopes α by gradient ascent).
    Wang, S. et al. (2021). Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Complete and Incomplete
    Neural Network Verification. NeurIPS 2021. arXiv:2103.06624 (β multipliers for split constraints).
  Our variant: one projected gradient ascent loop optimises α and β together.
    Per-layer intermediate tightening covers only the backward cone of the objective.
    opt_dtype allows a float32 α·β search; the final evaluation is always float64 (F9b).
    bound_batch checks the deadline inside the α·β loop and before each final-evaluation chunk.
  Reference code: auto_LiRPA, alpha-beta-CROWN — idea only, no code copied.
  History: 순서 2, 4, 7a, 7-0, 8b, 8d, 8h, 9e, 9-α-1 (F10-α), 10-0, 10-1, 13-1 (F9b), 13-4 (F9b-3, F9b-4), 14-1, 16e-3, 16-2,
    17-1, 18-4; H3-1; DECISIONS -140, -144, -157, -191.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np
import torch

from nn_verifier.abstraction.base import (
    DTYPE,
    BoundResult,
    Abstraction,
    Inter,
    InterStack,
    backward,
    box_for,
    combine_rows,
    combine_rows_t,
    decisive_row,
    get_device,
    inter_for,
    linear_lower_t,
    release_device_memory,
    relu_inputs,
    act_inputs,
    act_ops,
    act_live,
    act_op,
    cap_batch,
    coef_abs_sum,
    graph_max_numel,
    stack_inputs,
    stack_objectives,
    tt,
)
from nn_verifier.abstraction import base as _base  # -189: MEM_ELEMS는 호출 시점 값(시험 monkeypatch)
from nn_verifier.abstraction.ops.registry import spec_of
from nn_verifier.spec.types import Problem


def apply_splits(inter: Inter, graph, splits) -> Inter:
    """조각의 분할 조건을 중간 구간 복사본에 반영: sign=+1 → l ← max(l, 0), sign=−1 → u ← min(u, 0). 나머지는 뿌리 그대로(상위 집합)."""
    if not splits:
        return inter
    names = relu_inputs(graph)
    bounds = dict(inter.bounds)
    touched: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in splits:
        t = names[s.layer]
        if t not in touched:
            l, u = bounds[t]
            touched[t] = (l.copy(), u.copy())
        l, u = touched[t]
        if s.sign > 0:
            l.reshape(-1)[s.neuron] = max(l.reshape(-1)[s.neuron], 0.0)
        else:
            u.reshape(-1)[s.neuron] = min(u.reshape(-1)[s.neuron], 0.0)
    bounds.update(touched)
    return Inter(bounds, inter.stats)


def _beta_arg(splits, names: list[str], beta_vals: torch.Tensor, dev, owner: list[int] | None = None, numel: dict[str, int] | None = None) -> dict:
    """분할 조건 목록 + β 값 텐서 → backward의 opts["beta"] 형식 {텐서 이름: (idx, sign, β)} (bound·upper 공통).
    순서 10-1(배치): owner(분할별 조각 번호)와 numel(텐서 이름 → 원소 수)을 주면 색인은 평탄 (K·numel) 공간의 owner·numel(t) + neuron
    (base.backward의 InterStack 규약). 주지 않으면 neuron 그대로(현행).
    sign의 dtype = beta_vals의 dtype(순서 13-1 F9b: float32 탐색에서 β·sign 곱이 float64로 올라가 index_add가 깨지지 않게; float64면 종전 DTYPE와 같음)."""
    out: dict[str, list] = {}
    for i, s in enumerate(splits):
        t = names[s.layer]
        out.setdefault(t, [[], [], []])
        out[t][0].append(s.neuron if owner is None else owner[i] * numel[t] + s.neuron)
        out[t][1].append(float(s.sign))
        out[t][2].append(i)
    return {
        t: (
            torch.as_tensor(v[0], dtype=torch.long, device=dev),
            torch.as_tensor(v[1], dtype=beta_vals.dtype, device=dev),
            beta_vals[torch.as_tensor(v[2], dtype=torch.long, device=dev)],
        )
        for t, v in out.items()
    }


def _piece(problem: Problem, domain: Any | None, inter: Inter | None):
    """조각의 (상자, 분할 반영 중간 구간, 분할 목록) — bound·upper 공통(box_for·inter_for·apply_splits)."""
    from nn_verifier.abstraction.ibp import IbpAbstraction

    box = box_for(domain, problem)  # 입력 분할 조각은 자기 상자(HANDOFF-05 §2.1)
    inter = inter_for(domain, inter)  # 조각 자신의 중간 구간이 있으면 그것(H5-5)
    if inter is None:
        inter = IbpAbstraction().intermediate(dataclasses.replace(problem, input_set=box))
    splits = list(domain.splits) if domain is not None else []
    return box, apply_splits(inter, problem.graph, splits), splits


def _alpha_init(g, t: str, shape: tuple, dtype: torch.dtype, dev) -> torch.Tensor:
    """α 초기값(H-14 14-1): ReLU 입력은 0(종전 — 하한 기울기 0, CROWN 기본), Sigmoid 입력은 0.5(접점 매개변수의 CROWN 기본,
    base.sigmoid_relaxation). ReLU 망에서는 torch.zeros 그대로(비트 동일)."""
    v = spec_of(act_op(g, t)).alpha_init  # 17-1 R1: ops/relu.py 0.0 · ops/sigmoid.py 0.5
    if v == 0.0:
        return torch.zeros(tuple(shape), dtype=dtype, device=dev)
    return torch.full(tuple(shape), v, dtype=dtype, device=dev)


class CrownAbstraction(Abstraction):
    name = "crown"
    supports_coef_sum = True  # 순서 19-2d: bound_batch(coef_sum=True) — rows="decisive" 사본에 Σ_r |A_r| (input_dim,)를 같이 남김
    supports_rows = True  # 순서 13-4 F9b-3 (b): bound_batch(rows="decisive") 지원 — bab.bound_many가 이 표시로 고른다
    supports_deadline = True  # 순서 13-4 F9b-4 (b): bound·bound_batch(deadline=) 지원 — bab이 이 표시가 있을 때만 넘긴다

    def __init__(
        self,
        alpha_iters: int = 0,
        beta_iters: int = 0,
        lr: float = 0.1,
        alpha_child_iters: int | None = None,
        opt_dtype: torch.dtype = torch.float64,
        final_chunk_div: int = 4,
    ):
        """alpha_iters: 뿌리(depth 0) 조각의 α 반복. alpha_child_iters: 하위 조각(depth ≥ 1)의 α 반복 — None이면 alpha_iters와 같음
        (순서 8h 이전 동작), 0이면 뿌리에서만 α를 최적화하고 하위 조각은 부모 α를 물려받아 고정(HANDOFF-06 §2 "뿌리에서만"; 분할 조건이
        있으면 β 반복은 그대로 돈다).
        opt_dtype(순서 13-1 F9b): bound_batch의 α·β 탐색 산술(기본 float64 = 종전과 비트 동일). float32면 탐색만 float32이고 최종 평가
        1회는 float64(bound_batch 참고). last_opt_final_s = 직전 bound_batch의 최종 평가 시간(초).
        final_chunk_div(순서 13-4 F9b-4 (a)): 최종 float64 평가의 조각(chunk) 크기 = max(1, K // final_chunk_div) — 항상 이 크기로 나눠 평가한다.
        last_opt_final_chunks = 그 명목 chunk 수 ceil(K / chunk), last_opt_final_splits = 실제로 돈 chunk 평가 수(OOM으로 chunk를 더 쪼개면
        명목보다 큼; K = 1이면 1). last_opt_deadline_hit·last_opt_iters_done(F9b-4 (b)) = 직전 bound_batch에서 deadline으로 α·β 반복을
        멈췄는지·그때까지의 Adam step 수(멈추지 않았으면 False·max(iters_k))."""
        if opt_dtype not in (torch.float64, torch.float32):
            raise ValueError(f"opt_dtype must be torch.float64 or torch.float32, got {opt_dtype!r}")
        if int(final_chunk_div) < 1:
            raise ValueError(f"final_chunk_div must be >= 1, got {final_chunk_div!r}")
        self.alpha_iters, self.beta_iters, self.lr = int(alpha_iters), int(beta_iters), lr
        self.alpha_child_iters = int(alpha_child_iters) if alpha_child_iters is not None else None
        self.opt_dtype = opt_dtype
        self.final_chunk_div = int(final_chunk_div)
        self.last_history: list[float] = []
        self.last_opt_final_s = 0.0
        self.last_opt_final_splits = 1
        self.last_opt_final_chunks = 1
        self.last_opt_deadline_hit = False
        self.last_opt_iters_done = 0
        self.last_bound_done = 0  # 순서 13-4 F9b-5 D1: 직전 bound_batch에서 최종 평가를 받은 앞 조각 수(deadline 미도달이면 K)

    # ------------------------------------------------------------ 조각 하한 (α·β)

    def bound(self, problem: Problem, domain: Any | None = None, inter: Inter | None = None, deadline: float | None = None) -> BoundResult:
        """조각 하나의 하한 = K = 1 배치(bound_batch(problem, DomainBatch([domain]), inter, deadline=deadline)[0]). 1-domain 전용 경로는 없다
        (HANDOFF-10 H10-3) — K = 1 배치는 reshape 없이 현행 식 그대로라 종전 결과와 비트 동일하다(test_batch_k1_identical_bound).
        deadline(F9b-4 (b)): bound_batch 참고 — None이거나 도달하지 않으면 종전과 비트 동일. F9b-5 D1: 첫 chunk는 deadline과 무관하게
        항상 평가하므로 K = 1 결과는 항상 있다(None 아님)."""
        from nn_verifier.bab.domain import DomainBatch  # bab → crown 순환 import를 피해 호출 시점에

        r = self.bound_batch(problem, DomainBatch([domain]), inter, deadline=deadline)[0]
        assert r is not None, "bound: first final chunk must always be evaluated"  # F9b-5 D1
        return r

    def bound_batch(
        self,
        problem: Problem,
        batch: Any,
        inter: Inter | None = None,
        rows: str = "all",
        deadline: float | None = None,
        coef_sum: bool = False,
    ) -> list[BoundResult | None]:
        """조각 K개(batch: bab.domain.DomainBatch)의 하한을 한 번의 배치 되밀기로(순서 10-1, HANDOFF-10 §2.1·사양 batching-10-1 §4).
        Λ (K·R, …) 하나로 되밀고 조각 k의 행 [k·R, (k+1)·R)은 조각 k의 상자·중간 구간(분할 반영)·α (K, *shape)의 k행·β(owner == k)만 쓴다.
        α·β 최적화는 손실 Σ_k L_k(조각끼리 독립 → 각자 최적화와 같음)를 Adam으로 올리고, 반복 수는 조각별 iters_k(현행 규칙)이다 —
        it ≥ iters_k인 조각(및 α/β가 그 조각에서 비활성인 성분)은 opt.step() 뒤 직전 값으로 되돌려 움직이지 않게 하고, 최선값은 it ≤ iters_k
        에서만 갱신한다. 각 조각의 반환값은 최적화 중 본 건전한 값들의 최댓값이므로 건전하다(bound와 같은 보장). K = 1이면 현행과 같은
        연산 순서(같은 파라미터 목록·같은 손실 L).
        opt_dtype(순서 13-1 F9b, HANDOFF-13 §2.1): α·β 텐서와 반복 중 되밀기(iters = 0의 평가 포함)는 self.opt_dtype로 한다. 반복이 끝나면
        최선 α·β를 float64로 올려 float64 되밀기 1회(no_grad, 아래 "최종 평가")로 L·L_rows·A·lam_relu·alpha를 낸다 — 보고값은 항상 float64
        평가이고 어떤 α ∈ [0, 1]·β ≥ 0에서도 유효하다. 최선값 고르기(best_L)는 탐색 dtype 값으로 한다. opt_dtype = float64면 .to(float64)는
        같은 텐서를 돌려주므로 종전 연산 그대로(비트 동일). 최종 평가 시간 → self.last_opt_final_s.
        최종 평가 = 항상 chunk(순서 13-4 F9b-4 (a), DECISIONS -139·-140): 최종 평가 직전에 탐색 루프의 참조(마지막 반복의 L·Λ와 그 autograd
        그래프, Adam 상태, 탐색 α·β 텐서와 .grad, 고정 성분 사본)를 끊는다(뒤에서 읽지 않는 것만 — 값 불변, F9b-2). 그다음 조각 범위를
        chunk [i, j)(크기 max(1, K // final_chunk_div), 기본 K/4)로 나눠 chunk마다 같은 α·β의 부분 배치(InterStack.of(pieces[i:j])·α[i:j]·
        β owner 재색인)를 float64로 되밀고(record 포함), chunk의 L_rows (n·R,)만 host로 옮겨 조각별 BoundResult를 **바로** 만든 뒤 chunk의
        장치 텐서를 버린다 — record·Λ_in의 K × R행 전체를 장치·host 어디에도 만들지 않고 chunk끼리 torch.cat 하지 않는다(종전 F9b-2
        _final_split의 host cat이 Colab RSS 8.3 GB의 원인, -139). chunk 평가가 CUDA OOM이면 except 밖에서 release_device_memory() 뒤 그 chunk만
        반씩 나눠 다시(재귀; 조각 1개에서 OOM이면 올림; 탐색은 다시 하지 않음). K = 1이면 chunk = 배치 전체 = 종전과 같은 텐서 연산(비트 동일).
        K > 1이면 조각 k의 값은 같은 식(조각 k의 상자·구간·α·β만 씀)이고 배치 모양에 따른 float64 합산 순서 차이(마지막 비트, 상대 1e-12
        이내 — 종전 OOM 분할과 같은 성격)만 있다(test_final_chunks_values). last_opt_final_chunks = 명목 chunk 수, last_opt_final_splits =
        실제 chunk 평가 수.
        rows(순서 13-4 F9b-3 (b), DECISIONS -136): "all"(기본) = 종전 그대로 A (R, input_dim)·lam_relu (R, …) 전체 행, row = None(뿌리 bound()와
        cand_extra "rows" 소비자). "decisive" = 조각 k마다 row_k = decisive_row(L_rows_k, term)(bab.slim_bound와 같은 함수)를 host의 chunk
        L_rows로 구하고, 장치 위 chunk 텐서에서 행 r0 + row_k 하나((1, …))만 host로 옮겨(.cpu().numpy().copy() 독립 사본) BoundResult(row =
        row_k)를 낸다 — slim_bound(rows="all" 결과, row_k)와 같은 숫자이고 L·L_rows·alpha·beta는 "all"과 같은 식. host로 가는 최대 단위 = 1행
        × 층 크기(또는 chunk L_rows, α 1조각)(test_final_chunks_host_peak). 탐색·최종 평가·last_history·last_opt_final_*는 rows와 무관하다.
        deadline(순서 13-4 F9b-4 (b), DECISIONS -140; time.perf_counter() 절대값): α·β Adam 반복에서 반복 it의 평가·최선값 갱신 뒤, 다음 반복으로
        가는 backward·opt.step 전에 perf_counter() ≥ deadline이면 반복을 멈추고(last_opt_deadline_hit = True, last_opt_iters_done = it = 그때까지
        opt.step 수) 그때까지의 최선 α·β로 위 최종 float64 평가를 한다 — 반복 0의 평가는 항상 하므로 best_*가 있고, 어떤 α ∈ [0, 1]·β ≥ 0도
        건전하므로 결과는 유효하다(L이 덜 조여질 뿐). 최종 평가·결과 만들기 시간만큼은 deadline을 넘을 수 있다. deadline = None이거나 도달하지
        않으면 시계만 읽어 종전 연산 그대로(비트 동일, test_bound_deadline).
        F9b-5 D1(DECISIONS -144): 최종 float64 평가 chunk 루프도 첫 chunk는 항상 평가하고, 둘째 이후 chunk를 시작하기 전에 perf_counter() ≥
        deadline이면 남은 chunk를 평가하지 않는다 — 반환 길이는 K 그대로, 평가된 앞 j개는 BoundResult, 나머지 자리는 None(미평가 표지;
        호출자는 L 없는 열린 조각으로 다뤄야 함), last_bound_done = j(미도달이면 K), last_opt_final_splits = 실제 chunk 평가 수. 평가된
        조각의 값은 끝까지 평가할 때와 비트 동일. deadline = None이거나 미도달이면 시계만 읽어 종전과 비트 동일. OOM 반분 재귀
        (_final_range) 안에서는 deadline을 보지 않는다."""
        if rows not in ("all", "decisive"):
            raise ValueError(f"rows must be 'all' or 'decisive', got {rows!r}")
        g = problem.graph
        odt = self.opt_dtype
        doms = list(batch.domains)
        K = len(doms)
        if K == 0:
            return []
        pieces = [_piece(problem, dm, inter) for dm in doms]
        boxes = [p[0] for p in pieces]
        splits_l = [p[2] for p in pieces]
        C, d, term = stack_objectives(problem)
        R = C.shape[0]
        names = relu_inputs(g)  # β·분할 층 번호(relu_inputs 순서)
        a_names = act_inputs(g)  # H-14 14-1: α·중간 구간 스택(ReLU 망에서는 names와 같음)
        stack = InterStack.of([p[1] for p in pieces], stack_inputs(g))  # H16e-3: + Mul2 입력
        dev = get_device()  # 순서 8f: α·β·분할 색인도 모듈 장치에

        # α: ReLU 입력 텐서별 (K, *shape) (불안정 자리만 의미). 조각 k의 행 = 부모 값(물려받음) 또는 0(순서 2와 연속)
        alpha: dict[str, torch.Tensor] = {}
        inherited = [((dm.alpha if dm is not None and dm.alpha else None) or {}) for dm in doms]
        for t in a_names:
            alpha[t] = torch.stack([(tt(i[t], odt).clone() if i.get(t) is not None else _alpha_init(g, t, g.shapes[t], odt, dev)) for i in inherited])
        # β: 모든 조각의 분할을 이어 붙인 (S,), owner = 조각 번호. 부모 값을 물려받고 새 분할은 0
        inherited_beta = [((dm.beta if dm is not None and dm.beta else None) or {}) for dm in doms]
        flat_splits = [s for sp in splits_l for s in sp]
        owner = [k for k, sp in enumerate(splits_l) for _ in sp]
        offs = [int(v) for v in np.cumsum([0] + [len(sp) for sp in splits_l])]
        beta_vals = torch.tensor([float(inherited_beta[k].get(s, 0.0)) for s, k in zip(flat_splits, owner)], dtype=odt, device=dev)
        numel = {t: int(np.prod(g.shapes[t])) for t in names}

        # 조각별 활성 파라미터·반복 수(현행 규칙): α가 있으면 alpha_iters(뿌리)·alpha_child_iters(하위), β(분할 조건)가 있으면 beta_iters
        # — 둘 다면 max(8h). 분할 조건 없는 조각에서 alpha_child_iters가 beta_iters를 따라가지 않는다.
        a_act, b_act, iters_k = [], [], []
        for dm, sp in zip(doms, splits_l):
            is_root = dm is None or (getattr(dm, "depth", 0) == 0 and not sp)
            a_it = self.alpha_iters if (is_root or self.alpha_child_iters is None) else self.alpha_child_iters
            a_act.append(a_it > 0)
            b_act.append(self.beta_iters > 0 and bool(sp))
            iters_k.append(max(a_it if a_it > 0 else 0, self.beta_iters if b_act[-1] else 0) if (a_act[-1] or b_act[-1]) else 0)
        params = []
        if any(a_act):
            for t in a_names:
                alpha[t].requires_grad_(True)
                params.append(alpha[t])
        if any(b_act):
            beta_vals.requires_grad_(True)
            params.append(beta_vals)

        def beta_dict():
            return _beta_arg(flat_splits, names, beta_vals, dev, owner, numel)

        def evaluate(record=None, dtype=odt):
            lam_in, const = backward(g, C, d, stack, record=record, alpha=alpha, beta=beta_dict(), dtype=dtype)
            L_rows = linear_lower_t(lam_in, const, boxes)
            return [combine_rows_t(L_rows[k * R : (k + 1) * R], term) for k in range(K)], L_rows, lam_in

        def _eval_chunk(i: int, j: int):
            """13-4 F9b-4 (a): 조각 [i, j)의 float64 최종 평가(no_grad 안에서 부름) — 같은 α·β의 부분 배치(i = 0, j = K면 배치 전체 객체 그대로
            = 종전 evaluate(record, float64)와 같은 연산). 반환 (L_rows host numpy (n·R,), Λ_in 장치 텐서, record 장치 텐서 dict)."""
            if i == 0 and j == K:
                st, sub_alpha, sub_beta, bx = stack, alpha, beta_dict(), boxes
            else:
                st = InterStack.of([p[1] for p in pieces[i:j]], stack_inputs(g))
                sub_alpha = {t: alpha[t][i:j] for t in a_names}
                sub_beta = _beta_arg(
                    flat_splits[offs[i] : offs[j]], names, beta_vals[offs[i] : offs[j]], dev, [o - i for o in owner[offs[i] : offs[j]]], numel
                )
                bx = boxes[i:j]
            rec = {t: None for t in a_names}
            lam, const = backward(g, C, d, st, record=rec, alpha=sub_alpha, beta=sub_beta, dtype=torch.float64)
            L_rows = linear_lower_t(lam, const, bx)
            return L_rows.cpu().numpy(), lam, rec

        iters = max(iters_k)
        self.last_history = []  # 조각 0의 반복별 L(K = 1이면 현행과 같음)
        best_L: list[float | None] = [None] * K
        best_alpha = {t: a.detach().clone() for t, a in alpha.items()}
        best_beta = beta_vals.detach().clone()
        self.last_opt_deadline_hit, self.last_opt_iters_done = False, iters
        if iters == 0:
            with torch.no_grad():
                Ls, _, _ = evaluate()
            best_L = [float(x) for x in Ls]
            self.last_history.append(best_L[0])
        else:
            opt = torch.optim.Adam(params, lr=self.lr)
            for it in range(iters + 1):
                Ls, _, _ = evaluate()
                Lv = [float(x.detach()) for x in Ls]
                if it <= iters_k[0]:
                    self.last_history.append(Lv[0])
                for k in range(K):  # 최선값: 개선된 조각만, 그 조각의 반복 범위 안에서만
                    if it <= iters_k[k] and (best_L[k] is None or Lv[k] > best_L[k]):
                        best_L[k] = Lv[k]
                        for t in a_names:
                            best_alpha[t][k] = alpha[t][k].detach()
                        best_beta[offs[k] : offs[k + 1]] = beta_vals[offs[k] : offs[k + 1]].detach()
                if it == iters:
                    break
                if deadline is not None and time.perf_counter() >= deadline:  # 13-4 F9b-4 (b): 다음 반복(backward·step) 전에 멈춤
                    self.last_opt_deadline_hit, self.last_opt_iters_done = True, it  # best_*는 반복 0..it의 평가로 이미 있음
                    break
                opt.zero_grad()
                (-(Ls[0] if K == 1 else torch.stack(Ls).sum())).backward()
                # 이번 step에서 움직이면 안 되는 성분: 반복이 끝난 조각(it ≥ iters_k) 또는 그 조각에서 비활성인 α/β
                fa = [k for k in range(K) if not a_act[k] or it >= iters_k[k]] if any(a_act) else []
                fb = [k for k in range(K) if (not b_act[k] or it >= iters_k[k]) and offs[k + 1] > offs[k]] if any(b_act) else []
                keep_a = {t: alpha[t][fa].detach().clone() for t in a_names} if fa else None
                keep_b = [(offs[k], offs[k + 1], beta_vals[offs[k] : offs[k + 1]].detach().clone()) for k in fb]
                opt.step()
                with torch.no_grad():  # 투영: α ∈ [0, 1], β ≥ 0 — 각 점의 L이 건전한 조건
                    for t in a_names:
                        alpha[t].clamp_(0.0, 1.0)
                    beta_vals.clamp_(min=0.0)
                    if keep_a is not None:  # 고정 성분 복원(Adam 모멘텀이 밀어도 직전 값으로)
                        for t in a_names:
                            alpha[t][fa] = keep_a[t]
                    for a0, a1, v in keep_b:
                        beta_vals[a0:a1] = v
        # 최종 평가: 최선의 α·β에서 한 번 더 되밀어 L_rows·A·ReLU 입력 Λ를 같은 점에서 얻는다 — 항상 float64(13-1 F9b; opt_dtype가
        # float64면 .to는 같은 텐서를 돌려줘 종전 연산 그대로). float32 값의 float64 캐스팅은 정확하므로 보고 α·β = 탐색이 고른 α·β.
        # 13-4 F9b-2(DECISIONS -130): 최종 평가 전에 탐색 루프가 남긴 참조를 끊는다 — 뒤에서 읽지 않는 것만이라 값은 그대로.
        #   Ls·_(마지막 반복의 L·L_rows·Λ_in: it == iters에서 backward 없이 break하므로 autograd 그래프 전체를 붙잡고 있음), opt(Adam 상태
        #   exp_avg·exp_avg_sq), params(탐색 α·β 텐서 — 아래에서 alpha[t]·beta_vals를 최선값으로 바꾸면 이것이 마지막 참조)와 그 .grad,
        #   keep_a·keep_b(고정 성분 사본).
        Ls = _ = opt = keep_a = keep_b = None
        for p_ in params:
            p_.grad = None
        params = None
        own = (lambda a: a) if K == 1 else (lambda a: a.copy())  # K > 1: 조각별 결과가 chunk 배열 전체를 붙잡지 않게 복사
        out: list[BoundResult] = []

        def _emit(i: int, L_np: np.ndarray, lam: torch.Tensor, rec: dict) -> None:
            """13-4 F9b-4 (a): chunk [i, i + n)의 평가 결과로 조각별 BoundResult를 바로 만든다(host로는 조각 단위만 옮김)."""
            for kk in range(L_np.shape[0] // R):
                k, r0, r1 = i + kk, kk * R, (kk + 1) * R
                L_rows = own(L_np[r0:r1])
                common = dict(
                    L=combine_rows(L_rows, term),
                    L_rows=L_rows,
                    alpha={t: own(alpha[t][k].cpu().numpy()) for t in a_names},
                    beta={s: float(beta_vals[offs[k] + q]) for q, s in enumerate(splits_l[k])},
                )
                if rows == "decisive":  # 13-4 F9b-3 (b): L 결정 행 하나만 장치에서 꺼내 독립 사본으로
                    row = decisive_row(L_rows, term)
                    i0 = r0 + row
                    out.append(
                        BoundResult(
                            **common,
                            A=lam[i0 : i0 + 1].reshape(1, -1).cpu().numpy().copy(),
                            lam_relu={t: v[i0 : i0 + 1].cpu().numpy().copy() for t, v in rec.items() if v is not None},
                            row=row,
                            # 19-2d: 전 행 A는 host에 잠깐만(이 조각의 R × n), 보관은 합 벡터 하나(coef_sum=False면 None = 종전)
                            A_abs_sum=coef_abs_sum(lam[r0:r1].reshape(R, -1).cpu().numpy()) if coef_sum else None,
                        )
                    )
                else:
                    out.append(
                        BoundResult(
                            **common,
                            A=own(lam[r0:r1].reshape(R, -1).cpu().numpy()),
                            lam_relu={t: own(v[r0:r1].cpu().numpy()) for t, v in rec.items() if v is not None},
                        )
                    )

        def _final_range(i: int, j: int) -> int:
            """13-4 F9b-4 (a): chunk [i, j) 평가 → _emit. CUDA OOM이면 except 밖에서 release_device_memory() 뒤 반씩 재귀(조각 1개면 올림).
            반환 = 실제 평가 수. 실패한 호출의 프레임(부분 record)은 예외를 이름에 묶지 않아 except를 나오며 풀린다(F9b-2 규율)."""
            res = None
            try:
                res = _eval_chunk(i, j)
            except torch.OutOfMemoryError:
                if j - i == 1:
                    raise
            if res is None:
                release_device_memory()
                m = (i + j) // 2
                return _final_range(i, m) + _final_range(m, j)
            _emit(i, *res)
            return 1

        t_fin = time.perf_counter()
        fc = max(1, K // self.final_chunk_div)
        with torch.no_grad():
            for t in a_names:
                alpha[t] = best_alpha[t].to(torch.float64)
            beta_vals = best_beta.to(torch.float64)
            n_eval, j_done = 0, K  # j_done = 최종 평가를 받은 앞 조각 수(F9b-5 D1)
            for i in range(0, K, fc):
                if i > 0 and deadline is not None and time.perf_counter() >= deadline:  # F9b-5 D1: 첫 chunk는 항상, 이후는 시작 전 검사
                    j_done = i
                    break
                n_eval += _final_range(i, min(i + fc, K))
        out.extend([None] * (K - j_done))  # 미평가 표지(호출자가 열린 조각으로 둔다)
        if len(out) != K:  # 조각을 빠뜨리지 않게(건전성): 평가 j_done + 미평가 K − j_done = K
            raise RuntimeError(f"bound_batch: {len(out) - (K - j_done)} bounds + {K - j_done} skipped for {K} domains")
        self.last_bound_done = j_done
        self.last_opt_final_splits = n_eval
        self.last_opt_final_chunks = -(-K // fc)
        self.last_opt_final_s = time.perf_counter() - t_fin
        return out

    # ------------------------------------------------------------ 조각 상한 선형 함수 (순서 9e, 후보 확장 (b))

    def upper(
        self, problem: Problem, domain: Any | None = None, inter: Inter | None = None, br: BoundResult | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """행별 선형 상한 ūᵢ(x) = Āᵢ·x + c̄ᵢ: 모든 x∈조각에서 Cᵢ·y(x) − dᵢ ≤ ūᵢ(x). 반환 (Ā (R, input_dim), c̄ (R,)).
        base.backward(sense="upper") 한 번 — 하한과 같은 경로·같은 조각 구간(_piece)이고 α·β는 br(같은 조각의 bound 결과)의 값을
        쓴다(br가 없으면 α = 0, β = 0). 어떤 α ∈ [0, 1]·β ≥ 0에서도 건전하다(최적화는 하지 않음 — 비용은 되밀기 1회)."""
        g = problem.graph
        box, inter_d, splits = _piece(problem, domain, inter)
        C, d, _ = stack_objectives(problem)
        names = relu_inputs(g)
        dev = get_device()
        alpha_np = (br.alpha if br is not None and br.alpha else None) or {}
        alpha = {t: (tt(alpha_np[t]) if t in alpha_np else _alpha_init(g, t, g.shapes[t], DTYPE, dev)) for t in act_inputs(g)}
        beta_np = (br.beta if br is not None and br.beta else None) or {}
        beta_vals = torch.tensor([float(beta_np.get(s, 0.0)) for s in splits], dtype=DTYPE, device=dev)
        with torch.no_grad():
            lam_in, const = backward(g, C, d, inter_d, alpha=alpha, beta=_beta_arg(splits, names, beta_vals, dev), sense="upper")
        return lam_in.reshape(lam_in.shape[0], -1).cpu().numpy(), const.cpu().numpy()

    # ------------------------------------------------------------ 층별 CROWN 중간 구간 (순서 2b 탐침 → 제품 코드)

    def intermediate(
        self,
        problem: Problem,
        inter_ibp: Inter,
        cone: dict[str, np.ndarray] | None = None,
        batch: int = 512,
        skip_layer0: bool = True,
        log=None,
        dtype: torch.dtype = torch.float32,
        pad: float = 1e-5,
        layers: set[int] | None = None,
        rows: dict[str, np.ndarray] | None = None,
        alpha_iters: int = 0,
        alpha_lr: float = 0.1,
        alpha_granularity: str = "target",
        alpha_layers: set[int] | None = None,
        fp_check: int = 0,
        deadline: float | None = None,
    ) -> Inter:
        """ReLU 입력 층을 앞에서부터 조인다: IBP-불안정(∩ 원뿔) 원소마다 행 2개(하한·상한)를 base.backward로 입력까지 되밀어
        IBP와 교집합(둘 다 건전 → 교집합도 건전). 다음 층은 조인 구간을 쓴다. 0층은 x의 어파인 함수라 IBP가 정확하므로 생략.
        alpha_iters = 0(기본)이면 α = 0(종전 경로 그대로, 비트 동일).
        alpha_iters > 0(순서 9-α-1, F10-α, HANDOFF-09 §2): 조이는 층 k(alpha_layers = None이면 전부, 주면 그 번호만)에서 앞쪽 ReLU 입력
        텐서(t의 조상 중 지금 구간에 불안정 원소가 있는 것)마다 α를 만들어 Adam(lr alpha_lr)으로 Σ행 L_r을 올린다 — 하한 행(+eⱼ)과
        상한 행(−eⱼ)이 서로 독립이라 합의 최대화 = 행별 최대화. 반복마다 α ∈ [0, 1] 투영, 반복 0(α = 0)부터 **행별 최선값**을 따로 취함(H9-3).
          · alpha_granularity "target"(기본, H9-2): α 모양 (R, *층 shape[1:]) — 대상 행마다 따로(α-CROWN 원형). "shared": (*층 shape[1:]) 하나.
          · α는 512행 배치 안에서 만들고 그 배치의 l·u를 얻은 뒤 버림(저장·상속 없음, §2.1). dtype은 되밀기와 같음(기본 float32).
          · 메모리(추정): TinyYOLO 층 2 target α ≈ 1,024행 × 43,264 × 4 B ≈ 177 MB/앞 층 + Adam 상태 ×2 + 기울기 — 배치마다 해제.
          · 순서 고정: 되밀기(α 반복) → 행별 최선 → pad → IBP 교집합(§2.2).
          · 층별 stats에 "alpha" = {rows, improved_rows(최선 > 반복 0인 행 수), mean_gain(뉴런당 (u0−l0)−(u−l), pad 전), time_s, tensors}
            (α 루프가 돈 층만); 반환 stats["alpha"] = {iters, lr, granularity, layers, time_s, improved_rows, mean_gain}(iters > 0일 때만).
        dtype: 되밀기 산술(기본 float32, H3-1). pad: float32 반올림 여유 — l ← l − pad·(1+|l|), u ← u + pad·(1+|u|)를
        **IBP와 교집합하기 전에** 준다(교집합 뒤에 주면 IBP보다 넓어질 수 있음). 결과 구간은 항상 float64로 보관한다.
        layers: 조일 층 번호(relu_inputs 순서, 0부터) 집합 — None이면 전부(현행). 지정되지 않은 층은 IBP 구간을 그대로 두고
        다음 층의 되밀기는 그 IBP 구간을 쓴다(두 구간 모두 건전 → 결과도 건전). 층별 stats에 tightened 기록(HANDOFF-04 §3.2, H4-4).
        fp_check(순서 10-0 (b)′, DECISIONS -117): 0(기본)이면 종전과 비트 동일. n > 0이면 조이는 층마다 앞 n개 행 배치(−1 = 전부)에서
          **같은 장치·같은 α로 float64 되밀기를 한 번 더** 하여 float32 행별 하한이 float64 값을 넘은 양(부족분 short = max(0, L32 − L64);
          α 반복이 있으면 반복마다 재고 행별 최대)을 pad·(1+|L64|)에 대한 비율로 기록한다 — 층별 stats["fp_check"] = {rows, max_short,
          max_ratio, n_over_half, p99_ratio}, 반환 stats["fp_check"] = 전체 최대. CPU vs CUDA 비교(셀 8c 1차)는 α 경로에서 두 장치의
          α 궤적이 달라 쓸 수 없고, 이 검사가 pad가 덮어야 할 반올림 오차를 직접 잰다. 구간 자체는 바꾸지 않는다(기록 전용).
        inter_ibp 자리에는 건전한 Inter면 무엇이든 올 수 있다(순서 8c 혼합: zono 구간) — 결과는 그 구간과의 교집합이라 좁아지기만 하고,
        그때 층별 unstable_before는 넘겨받은 구간 기준이다.
        rows(순서 8d 조각별 부분 재조이기): {ReLU 입력 텐서 이름: 평탄 색인} — 주면 그 텐서들의 그 색인(∩ 불안정 ∩ 원뿔)만 조이고 나머지 층은
        건너뛴다(skip_layer0·layers 무시). inter_ibp 자리에 조각의 구간(apply_splits 반영)을, problem.input_set에 조각 상자를 주면
        같은 되밀기 경로로 조각 안에서만 성립하는 구간을 얻는다(교집합 대상도 그 조각 구간).
        deadline(HANDOFF-16 16-2 (b), DECISIONS -157 (1)·-166 H16-6; time.perf_counter() 절대값, 기본 None = 종전과 비트 동일): 층을 시작할 때와
          층 안 행 배치(batch행 × 2) 사이마다 시계를 읽어 perf_counter() ≥ deadline이면 **그 자리에서 조이기를 멈춘다** — 처리한 행은 교집합
          결과를 그대로 쓰고 아직 처리하지 않은 행·뒤 층은 넘겨받은 구간(IBP)을 그대로 둔다. 두 구간 모두 건전하므로 결과도 건전하고 L이
          덜 조여질 뿐이다(HANDOFF-16 §2.3). 멈춘 뒤에는 어느 층도 다시 조이지 않는다(뒤 층의 되밀기가 앞 층의 덜 조인 구간을 쓰는 것은 건전).
          기록(멈췼을 때만 키): 층별 stats에 "deadline": True(통째로 건너뛴 층)·"deadline_rows_skipped"(부분 처리 층), 반환
          stats["deadline"] = {"hit": True, "layer": 멈춘 층 번호, "rows_skipped": 건너뛴 행 수 합, "layers_skipped": 통째로 건너뛴 층 수}.
          미도달이면 시계만 읽고 종전 연산·stats 그대로(test_prepare_deadline_default_identical).
          DECISIONS -191 (2) 보충: 행 배치 검사는 층의 첫 배치 앞에서도 한다 — 한 행도 못 조인 층은 층 시작 건너뛰기와 같은 기록("deadline": True,
          layers_skipped에 셈). 중간 구간 α(_alpha_rows)에도 같은 deadline을 넘겨 반복 사이에서 멈추고 행별 최선(건전)을 쓴다 — 멈춘 배치 수
          층별 "deadline_alpha_hits"(그때만 키), 그 층에서 조이기를 끝낸 것으로 친다(stats["deadline"].layer = 그 층)."""
        if alpha_granularity not in ("target", "shared"):
            raise ValueError(f"alpha_granularity must be 'target' or 'shared', got {alpha_granularity!r}")
        if int(alpha_iters) < 0:
            raise ValueError(f"alpha_iters must be >= 0, got {alpha_iters!r}")
        alpha_iters = int(alpha_iters)
        g, box = problem.graph, problem.input_set
        bounds = dict(inter_ibp.bounds)
        layer_stats = []
        dl_cut: int | None = None  # 16-2 (b): deadline에 멈춘 층 번호(None = 아직)
        dl_rows, dl_layers = 0, 0
        t_all = time.perf_counter()
        # DECISIONS -189: 행 묶음 상계(되밀기 행 = 2·b, 각 행이 앞 활성 크기) — 상계가 걸리지 않으면 b_eff == batch(종전 그대로)
        b_eff = cap_batch(batch, graph_max_numel(g), _base.MEM_ELEMS // 2)
        for k, t in enumerate(act_inputs(g)):  # H-14 14-1: Sigmoid 입력 층도 조인다(ReLU 망에서는 relu_inputs와 같은 번호)
            l, u = bounds[t]
            unstable = act_live(g, t, l, u).ravel()  # Sigmoid: 폭 > 0인 원소 전부
            n_ibp = int(unstable.sum())
            sel = unstable & cone[t].ravel() if cone is not None else unstable
            skip = (t not in rows) if rows is not None else ((skip_layer0 and k == 0) or (layers is not None and k not in layers))
            if skip:
                layer_stats.append(
                    {
                        "layer": k,
                        "tensor": t,
                        "unstable_before": n_ibp,
                        "rows": 0,
                        "unstable_after": n_ibp,
                        "time_s": 0.0,
                        "skipped": True,
                        "tightened": False,
                    }
                )
                continue
            if rows is not None:
                want = np.zeros(sel.size, dtype=bool)
                want[np.asarray(rows[t], dtype=np.int64)] = True
                sel = sel & want
            idx = np.flatnonzero(sel)
            if dl_cut is not None or (deadline is not None and time.perf_counter() >= deadline):  # 16-2 (b): 층 시작 전 예산 끝 → 이 층은 IBP 그대로
                if dl_cut is None:
                    dl_cut = k
                dl_rows, dl_layers = dl_rows + 2 * len(idx), dl_layers + 1
                layer_stats.append(
                    {
                        "layer": k,
                        "tensor": t,
                        "unstable_before": n_ibp,
                        "rows": 0,
                        "unstable_after": n_ibp,
                        "time_s": 0.0,
                        "skipped": True,
                        "tightened": False,
                        "deadline": True,
                    }
                )
                continue
            l, u = l.copy(), u.copy()
            sub = dataclasses.replace(g, output_name=t)
            numel = int(np.prod(g.shapes[t]))
            lo, hi = np.empty(len(idx)), np.empty(len(idx))
            # F10-α: 이 층에서 α를 돌릴 앞 텐서(조상 ReLU 입력 중 지금 구간에 불안정 원소가 있는 것) — 없으면 종전 경로
            a_names = _alpha_tensors(g, t, bounds) if alpha_iters > 0 and (alpha_layers is None or k in alpha_layers) else []
            a_improved, a_gain = 0, 0.0
            fp_short, fp_ref = [], []  # fp_check: 배치별 (행별 부족분, 행별 |L64|)
            t0 = time.perf_counter()
            n_full = len(idx)
            # -189 (4): 묶음 순서 (bi, s)는 종전 for와 같다(OOM이 없고 상계가 없으면 s = 0, b, 2b, …). CUDA OOM이면 같은 행을 반 묶음으로
            # 다시(except 밖에서 release_device_memory — bab.bound_many와 같은 방식); 묶음이 이미 1행이면 그대로 올린다.
            b_cur, n_halv, bi, s = b_eff, 0, 0, 0
            a_dl = 0  # -191 (2): α 반복이 deadline에서 멈춘 배치 수
            dl_whole = False  # -191 (2): 첫 배치 전에 예산 끝 → 층 시작 건너뛰기와 같은 기록
            while s < len(idx):
                # 16-2 (b): 배치 사이 예산 끝 → 남은 행은 IBP 그대로. -191 (2): 첫 배치(bi = 0) 앞에서도 읽는다(층 시작 검사 뒤 첫 배치가 통째로 돌던 빈틈)
                if deadline is not None and time.perf_counter() >= deadline:
                    if s == 0:
                        dl_whole = True
                        break
                    dl_cut, dl_rows = k, dl_rows + 2 * (n_full - s)
                    idx, lo, hi = idx[:s], lo[:s], hi[:s]
                    break
                j = idx[s : s + b_cur]
                check = bool(fp_check) and (fp_check < 0 or bi < fp_check) and dtype != torch.float64
                oom = False
                try:
                    Cm = np.zeros((2 * len(j), numel))
                    Cm[np.arange(len(j)), j] = 1.0
                    Cm[len(j) + np.arange(len(j)), j] = -1.0
                    if a_names:
                        a_info: dict = {}
                        Lr, L0, chk = _alpha_rows(
                            sub,
                            Cm,
                            bounds,
                            box,
                            a_names,
                            g.shapes,
                            alpha_iters,
                            alpha_lr,
                            alpha_granularity,
                            dtype,
                            fp_check=check,
                            deadline=deadline,
                            info=a_info,
                        )
                        a_dl += int(bool(a_info.get("deadline_hit")))
                    else:
                        with torch.no_grad():
                            lam, const = backward(sub, Cm, np.zeros(2 * len(j)), Inter(bounds), alpha=0.0, dtype=dtype)
                            Lr_t = linear_lower_t(lam, const, box)
                            chk = None
                            if check:
                                lam64, const64 = backward(sub, Cm, np.zeros(2 * len(j)), Inter(bounds), alpha=0.0, dtype=torch.float64)
                                L64 = linear_lower_t(lam64, const64, box)
                                chk = (Lr_t.to(torch.float64) - L64).clamp(min=0).cpu().numpy(), L64.abs().cpu().numpy()
                        Lr = Lr_t.detach().cpu().numpy().astype(np.float64)
                except torch.OutOfMemoryError:
                    if b_cur <= 1:
                        raise
                    oom = True
                if oom:  # 예외는 위 블록을 나오며 풀렸다(이름에 묶지 않음) — 같은 행 s부터 반 묶음으로
                    Cm = lam = const = Lr_t = None
                    release_device_memory()
                    b_cur, n_halv = max(1, b_cur // 2), n_halv + 1
                    continue
                if a_names:
                    a_improved += int((Lr > L0).sum())
                    a_gain += float((Lr - L0).sum())  # 뉴런별 (u0−l0)−(u−l) = (l−l0) + (u0−u): 하한·상한 행 이득의 합
                if chk is not None:
                    fp_short.append(chk[0]), fp_ref.append(chk[1])
                lo[s : s + len(j)], hi[s : s + len(j)] = Lr[: len(j)], -Lr[len(j) :]
                s, bi = s + len(j), bi + 1
            if dl_whole:  # -191 (2): 이 층은 한 행도 조이지 않음 → 층 시작에서 건너뛴 층과 같은 기록·구간(IBP 그대로)
                dl_cut = k if dl_cut is None else dl_cut
                dl_rows, dl_layers = dl_rows + 2 * n_full, dl_layers + 1
                layer_stats.append(
                    {
                        "layer": k,
                        "tensor": t,
                        "unstable_before": n_ibp,
                        "rows": 0,
                        "unstable_after": n_ibp,
                        "time_s": 0.0,
                        "skipped": True,
                        "tightened": False,
                        "deadline": True,
                    }
                )
                continue
            if a_dl and dl_cut is None:  # -191 (2): α 반복이 예산 끝에서 멈춤 → 뒤 층은 조이지 않음(층 시작 검사와 같은 효과)
                dl_cut = k
            t_alpha = time.perf_counter() - t0
            if pad > 0:  # 여유는 교집합 **전에**(H3-1 순서 고정)
                lo, hi = lo - pad * (1 + np.abs(lo)), hi + pad * (1 + np.abs(hi))
            lf, uf = l.reshape(-1), u.reshape(-1)
            lf[idx], uf[idx] = np.maximum(lf[idx], lo), np.minimum(uf[idx], hi)
            bounds[t] = (lf.reshape(l.shape), uf.reshape(u.shape))
            layer_stats.append(
                {
                    "layer": k,
                    "tensor": t,
                    "unstable_before": n_ibp,
                    "rows": 2 * len(idx),
                    "unstable_after": int(act_live(g, t, lf, uf).sum()),
                    "time_s": time.perf_counter() - t0,
                    "tightened": True,
                }
            )
            if dl_cut == k and len(idx) < n_full:  # 16-2 (b): 이 층을 부분 처리하고 멈춤(그때만 키)
                layer_stats[-1]["deadline_rows_skipped"] = 2 * (n_full - len(idx))
            if a_dl:  # -191 (2): α 반복이 deadline에서 멈춘 배치 수(그때만 키)
                layer_stats[-1]["deadline_alpha_hits"] = a_dl
            if b_eff < batch:  # -189 (1): 원소 예산 상계가 걸렸을 때만 키(종전 JSON 불변)
                layer_stats[-1]["batch_cap"] = b_eff
            if n_halv:  # -189 (4): OOM 반감 재시도가 있었을 때만 키
                layer_stats[-1]["oom_halvings"] = n_halv
            if fp_short:  # 10-0 (b)′: float32 vs float64(같은 α) 부족분/pad — 기록 전용
                sh, rf = np.concatenate(fp_short), np.concatenate(fp_ref)
                ratio = sh / (pad * (1.0 + rf)) if pad > 0 else sh
                layer_stats[-1]["fp_check"] = {
                    "rows": int(sh.size),
                    "max_short": float(sh.max()),
                    "max_ratio": float(ratio.max()),
                    "n_over_half": int((ratio > 0.5).sum()),
                    "p99_ratio": float(np.quantile(ratio, 0.99)),
                }
            if a_names and len(idx):  # F10-α 층별 기록(α 루프가 돈 층만 — 조일 행이 없으면 키 없음)
                layer_stats[-1]["alpha"] = {
                    "rows": 2 * len(idx),
                    "improved_rows": a_improved,
                    "mean_gain": a_gain / len(idx),
                    "time_s": t_alpha,
                    "tensors": len(a_names),
                }
            if log:
                log(layer_stats[-1])
        stats = {
            "method": "crown",
            "cone": cone is not None,
            "batch": batch,
            "dtype": str(dtype).replace("torch.", ""),
            "pad": float(pad),
            "layers": layer_stats,
            "layers_sel": sorted(layers) if layers is not None else None,
            "unstable_before": sum(x["unstable_before"] for x in layer_stats),
            "unstable_after": sum(x["unstable_after"] for x in layer_stats),
            "time_s": time.perf_counter() - t_all,
        }
        fcs = [x["fp_check"] for x in layer_stats if "fp_check" in x]
        if fcs:  # 10-0 (b)′: fp_check를 켠 실행에서만 키
            stats["fp_check"] = {
                "batches": int(fp_check),
                "rows": sum(c["rows"] for c in fcs),
                "max_ratio": max(c["max_ratio"] for c in fcs),
                "n_over_half": sum(c["n_over_half"] for c in fcs),
                "layers": {x["layer"]: x["fp_check"]["max_ratio"] for x in layer_stats if "fp_check" in x},
            }
        if dl_cut is not None:  # 16-2 (b): deadline에 멈췄을 때만 키(미도달이면 stats 종전 그대로)
            stats["deadline"] = {"hit": True, "layer": int(dl_cut), "rows_skipped": int(dl_rows), "layers_skipped": int(dl_layers)}
        if alpha_iters > 0:  # F10-α: 켤 때만 키(끄면 stats 종전 그대로)
            al = [x["alpha"] for x in layer_stats if "alpha" in x]
            gains = [a["mean_gain"] for a in al if a["rows"] > 0]
            stats["alpha"] = {
                "iters": alpha_iters,
                "lr": float(alpha_lr),
                "granularity": alpha_granularity,
                "layers": sorted(alpha_layers) if alpha_layers is not None else None,
                "time_s": sum(a["time_s"] for a in al),
                "improved_rows": sum(a["improved_rows"] for a in al),
                "mean_gain": float(np.mean(gains)) if gains else 0.0,
            }
        return Inter(bounds, stats)


# ---------------------------------------------------------------- 중간 구간 α (순서 9-α-1, F10-α)


def _alpha_tensors(g, t: str, bounds: dict) -> list[str]:
    """층 t를 되밀 때 지나는 ReLU(= t의 조상 Relu 노드)의 입력 텐서 중 지금 구간에 불안정 원소가 있는 것(graph.order 순).
    안정 원소의 α는 relu_relaxation이 무시하므로 불안정 원소가 없는 텐서에는 α를 만들지 않음. 조상이 아닌 텐서(다른 가지·뒤 층)는
    되밀기가 방문하지 않으므로 제외(기울기 없는 α를 만들지 않음)."""
    seen, stack = set(), [t]
    while stack:
        n = stack.pop()
        if n in seen:
            continue
        seen.add(n)
        node = g.nodes.get(n)
        if node is not None:
            stack.extend(node.inputs)
    out: list[str] = []
    aops = act_ops()
    for n in g.order:
        node = g.nodes[n]
        if node.op not in aops or n not in seen:
            continue
        ti = node.inputs[0]
        l, u = bounds[ti]
        live = act_live(g, ti, l, u)  # H-14 14-1: Sigmoid는 폭 > 0인 원소
        if ti not in out and bool(live.any()):
            out.append(ti)
    return out


def _alpha_rows(
    sub,
    Cm: np.ndarray,
    bounds: dict,
    box,
    a_names: list[str],
    shapes: dict,
    iters: int,
    lr: float,
    granularity: str,
    dtype: torch.dtype,
    fp_check: bool = False,
    deadline: float | None = None,
    info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, Any]:
    """한 배치(R = Cm 행 수)의 α 반복. 반환 (행별 최선 L (R,), 반복 0(α = 0)의 L (R,), fp_check 결과) — 둘 다 float64, pad 전.
    fp_check=True(10-0 (b)′)면 반복마다 **같은 α**로 float64 되밀기를 한 번 더 하여 short = max_it max(0, L32_it − L64_it)(행별)를 재고
    (행별 최선 L32는 어느 반복의 값이므로 그 반복의 부족분 ≤ short), (short (R,), |L64| 최대 (R,))를 셋째 값으로 돌려준다; False면 None.
    α 반복 자체는 바꾸지 않는다(기록 전용; False면 종전과 비트 동일).
    α는 이 함수 안에서만 산다(배치가 끝나면 버림, HANDOFF-09 §2.1). 모든 반복의 α가 [0, 1] 안이라 각 반복의 행별 L이 건전하고
    행별 max도 건전(H9-3). 반복 0은 α = 0 텐서 — 종전 스칼라 α = 0과 같은 완화 계수.
    deadline(DECISIONS -191 (2), time.perf_counter() 절대값; 기본 None = 종전과 비트 동일): 반복의 평가(·fp_check) 뒤, 다음 backward·
    optimizer step 전에 시계를 읽어 perf_counter() ≥ deadline이면 멈추고 그때까지의 행별 최선(반복 0의 α = 0 포함)을 돌려준다 — 어느
    반복의 α도 [0, 1] 안이라 건전(반복 0은 항상 돈다). 멈췄으면 info(주면)에 "deadline_hit" = True·"iters_done"(마친 α 갱신 수)."""
    R, dev = Cm.shape[0], get_device()
    alpha: dict[str, torch.Tensor] = {}
    for ti in a_names:
        shp = tuple(shapes[ti][1:])
        alpha[ti] = _alpha_init(sub, ti, (R, *shp) if granularity == "target" else shp, dtype, dev).requires_grad_(True)
    opt = torch.optim.Adam(list(alpha.values()), lr=lr)
    C_t, d_t = tt(Cm, dtype), tt(np.zeros(R), dtype)
    inter = Inter(bounds)
    best = L0 = None
    short = ref = None
    for it in range(iters + 1):
        lam, const = backward(sub, C_t, d_t, inter, alpha=alpha, dtype=dtype)
        Lr = linear_lower_t(lam, const, box)
        if it == 0:
            L0 = Lr.detach().clone()
            best = L0.clone()
        else:
            best = torch.maximum(best, Lr.detach())  # 행별 최선(행마다 자기 최선 반복)
        if fp_check:  # 같은 α로 float64 — 부족분 = L32 − L64 (> 0만)
            with torch.no_grad():
                a64 = {k: v.detach().to(torch.float64) for k, v in alpha.items()}
                lam64, const64 = backward(sub, C_t.to(torch.float64), d_t.to(torch.float64), inter, alpha=a64, dtype=torch.float64)
                L64 = linear_lower_t(lam64, const64, box)
                d_it = (Lr.detach().to(torch.float64) - L64).clamp(min=0)
                short = d_it if short is None else torch.maximum(short, d_it)
                ref = L64.abs() if ref is None else torch.maximum(ref, L64.abs())
        if it == iters:
            break
        if deadline is not None and time.perf_counter() >= deadline:  # -191 (2): 예산 끝 → 최선(건전)으로 끝냄
            if info is not None:
                info.update(deadline_hit=True, iters_done=it)
            break
        opt.zero_grad()
        (-Lr.sum()).backward()
        opt.step()
        with torch.no_grad():  # 투영: α ∈ [0, 1] — 각 반복의 L이 건전한 조건
            for a in alpha.values():
                a.clamp_(0.0, 1.0)
    chk = (short.cpu().numpy(), ref.cpu().numpy()) if fp_check else None
    return best.cpu().numpy().astype(np.float64), L0.cpu().numpy().astype(np.float64), chk
