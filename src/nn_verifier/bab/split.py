"""분할 규칙 두 가지와 선택(HANDOFF-05 §2.1, H5-3).

ActivationSplit — 불안정 뉴런마다 절편 점수 s_j = Λ⁻_j·λ_j·l_j ≥ 0(Λ⁻ ≤ 0은 ReLU 출력에 걸린 음의 계수, l < 0;
그 뉴런의 상한선 절편 −λl이 L을 깎는 양 |Λ⁻|·λ·(−l). HANDOFF-02 §4.4의 "−Λ⁻λl"은 부호 표기 차이)를 매기고
최대 점수 뉴런을 z ≥ 0 / z ≤ 0 두 조각으로 나눈다. BaBSR(Bunel 외 2020) 계열의 단순화판이며 원 논문의 정확한 식은 아니다.
InputBisect — 조각 상자의 **정규화 폭**(현재 폭 / 뿌리 폭)이 가장 큰 축을 중점에서 반분하고, 자식마다 `prepare`를 자식 상자로
다시 호출해 IBP·CROWN 중간 구간을 전체 재계산한다(ReluVal·Bunel 외 2018; ACAS는 8 ms). resolve_split("auto")는 입력 차원 ≤ 16이면
input, 아니면 activation(H5-3; 경계값은 실험 뒤 조정 가능). HANDOFF-14 14-1: 입력 차원 = **폭 > 0인 차원 수**(effective_input_dim —
dist_shift는 선언 792·실질 8), graph를 주면 ReLU가 하나도 없는 망(분할할 활성 후보 0)에서 activation 규칙을 InputBisect로 바꾼다
(객체의 fallback_reason = "no_relu"; verify가 scope["split_fallback"]에 기록).

보장하는 것: 활성 분할 — 두 자식 조각의 조건 합집합 = 부모 조각(z_j ≥ 0 ∨ z_j ≤ 0은 항상 참, test_split_union); 분할 대상은 조각의
  중간 구간에서 불안정(l < 0 < u)이고 아직 분할되지 않은 뉴런뿐; 점수가 같으면 층·색인이 작은 쪽; 원뿔 밖(Λ = 0) 뉴런은 점수 0.
  입력 분할 — 두 자식 상자의 합집합 = 부모 상자, 교집합은 경계면뿐(test_input_bisect_union); 폭 0 축은 나누지 않음; 자식의 Inter는
  자식 상자에서 새로 계산한 건전한 구간이고 활성 분할 이력(splits)은 그대로 상속되어 bound에서 교집합된다(test_input_bisect_sound).
  두 규칙 모두 자식은 부모의 box·inter·input_splits를 물려받는다(활성 분할은 그대로, 입력 분할은 새 값). 재조인 구간 inter_override(순서 8d)는
  활성 분할 자식만 물려받고(조건이 더 많은 조각이므로 그대로 유효), 입력 분할 자식은 None — 부모 override도 자식 상자에서 유효하지만
  자식 Inter를 처음부터 다시 만들어 기준이 바뀌므로 버린다(그만큼 덜 조일 수 있음, 건전성과 무관).
  기록(순서 9a): children은 그 호출의 scores 목록을 last_scores에 남길 뿐 선택에 쓰는 목록과 같은 객체이고 선택 결과는 바뀌지 않는다.
  층 필터(순서 9c, `layers`): 점수 계산은 그대로이고 children이 최대 점수를 고를 후보만 지정 층으로 거른다(지정 층에 후보가 없으면 전체
  후보로 후퇴하고 last_fallback = True). layers=None이면 종전과 비트 동일. last_scores는 거르기 **전** 전체 목록이다.
  자식 조건부 중간 α(순서 9-α-2b, F11, HANDOFF-09 §2.4): child_alpha=None이면 종전과 비트 동일; 켜면 조건을 만족한 자식의 prepare에만
  inter_alpha_iters>0(건전성은 prepare의 것). 조건 = 부모 조각 L > min_L 그리고 자식 깊이(부모 depth + 1) ≤ max_depth — 두 자식 모두
  같은 판정. 집계 child_alpha_stats = {calls(α를 켠 자식 prepare 수), skipped(조건 불충족 자식 수), time_s(α 켠 prepare 벽시계 합)}.
  얇은 BoundResult(순서 13-4 F9b-3): br.row가 있으면(bab이 보관 전에 slim_bound로 L 결정 행 하나만 남긴 사본) scores는 lam_relu의 0번 행을
  읽고 br.row == decisive_row(L_rows, term)를 확인한다(다르면 RuntimeError) — 전체 배열의 그 행과 같은 숫자라 점수·선택이 비트 동일.
  입력 분할 축 점수(순서 19-2a, DECISIONS -199 A; InputBisect(score=…)): "width"(기본) = axis_of 그대로(종전과 비트 동일).
  "coefg" = L 결정 행(decisive_row — scores·loop._candidates와 같은 행)의 CROWN 입력 계수 |A_dec,i| × 축 폭 최대 축, 후보는 정규화 폭
  ≥ (최대 정규화 폭)/COEFG_RATIO인 축만(width guard); br·A가 없거나 모양이 다르거나 비유한 값이거나 후보 점수가 모두 0이면 axis_of로 후퇴.
  "sum"(순서 19-2d, DECISIONS -204 — 축 규칙 v2) = 전 목적 행의 계수 절댓값 합 Σ_r |A_r,i| × 축 폭 최대 축, 후보 거르기 없음(뿌리 폭 0 축만 제외).
  얇은 사본이면 BoundResult.A_abs_sum(bab이 bound 직후 남긴 (n,) 벡터)을 읽고, 없으면(전 행 A도 없으면) axis_of로 후퇴.
  축 선택은 건전성과 무관하다 — 어느 축이든 두 자식 상자의 합집합 = 부모 상자(test_input_axis); 탐색 순서·조각 수만 바뀐다.
보장하지 않는 것: 점수의 최적성. prior(IVAN 훅)는 s ← (1−θ)s + θ·prior로 섞을 뿐. 입력 분할에서 α·β의 최적성(부모 값을 시작점으로만 씀).
  coefg 축 규칙이 조각 수를 줄인다는 것(시제품 실측 ACAS Xu ≈ 200배, EXPERIMENTS #19-1b/#19-1c — 제품 경로 측정은 별도); COEFG_RATIO 8은 미조정 값.
  sum 축 규칙의 효과(시제품 실측 isomorphic 12/46 closed · acasxu 35/56, EXPERIMENTS #19-2a — 제품 측정은 #19-2d); 거르기가 없어 계수가 큰 축만 계속 나눌 수 있다.

Basis
  Literature: Bunel, R. et al. (2020). Branch and Bound for Piecewise Linear Neural Network Verification. JMLR 21(42)
    (input bisection; BaBSR activation split score).
    De Palma, A. et al. (2021). Improved Branch and Bound for Neural Network Verification via Lagrangian Decomposition.
    arXiv:2104.06718 (FSB) — not used (F12 is out of scope).
    Wang, S., Pei, K., Whitehouse, J., Yang, J., Jana, S. (2018). Formal Security Analysis of Neural Networks using Symbolic
    Intervals (ReluVal). USENIX Security 2018, arXiv:1804.10829, §5.2 influence analysis (input axis choice: smear = gradient
    bound × input interval width). Bibliographic data and section title checked on arXiv 2026-11-16; the exact formula was read
    only via a summary (PDF not compared).
  Our variant: intercept score s_j = Λ⁻_j·λ_j·l_j (순서 4). The auto rule picks input split when the input dimension ≤ 16 (H5-3).
    A layer filter restricts the split candidates (9c).
    Input axis "coefg" (19-2a): |CROWN linear lower-bound input coefficient of the decisive objective row| × axis width instead of
    ReluVal's interval-gradient smear, plus a width guard (candidates = axes with normalized width ≥ max/COEFG_RATIO; 8 is an untuned
    value from the measurement prototype scripts/tools/h19_input_batch_proto.py, EXPERIMENTS #19-1b/#19-1c). Default "width" unchanged.
  Reference code: none copied (α,β-CROWN not consulted for the input axis rule).
  History: 순서 4, 7-0, 8b, 8b′, 8d, 8h, 9a, 9b, 9c, 9-α-1, 9-α-2b, 13-4, 14-1, 16-2, 19-2a; H5-3.
"""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

from nn_verifier.bab.domain import Domain, Split
from nn_verifier.abstraction.base import Inter, coef_abs_sum, decisive_row, inter_for, relu_inputs, stack_objectives
from nn_verifier.abstraction.crown import apply_splits
from nn_verifier.spec.types import Box

AUTO_INPUT_DIM = 16  # H5-3: split="auto" — 입력 차원 ≤ 16이면 input, 아니면 activation
SPLIT_RULES = ("activation", "input", "auto")
INPUT_AXIS_SCORES = ("width", "coefg", "sum")  # 순서 19-2a: InputBisect 축 점수(기본 width = 종전); 19-2d(-204): sum = 축 규칙 v2
COEFG_RATIO = 8.0  # 19-2a: coefg 후보 축 = 정규화 폭 ≥ 최대/COEFG_RATIO(시제품 값, 미조정 — EXPERIMENTS #19-1b/#19-1c)


class ActivationSplit:
    name = "activation_split"

    def __init__(self, prior: Any = None, alpha: float = 0.5, theta: float = 0.0, layers: set[int] | None = None):
        """layers(순서 9c, HANDOFF-07 §5.1): 분할 후보를 이 층들(relu_inputs 순서 0부터, -61)로만 거른다 — 점수 계산은 그대로.
        None = 거르지 않음(종전과 비트 동일)."""
        self.prior, self.alpha, self.theta = prior, alpha, theta
        self.layers = None if layers is None else {int(k) for k in layers}

    def scores(self, problem, domain: Domain, br, inter: Inter) -> list[tuple[float, int, int]]:
        """[(점수, layer, neuron)] — 조각 중간 구간에서 불안정이고 미분할인 뉴런만. Λ는 L을 결정한 행의 것."""
        g = problem.graph
        names = relu_inputs(g)
        inter_d = apply_splits(inter_for(domain, inter), g, domain.splits)
        C, d, term = stack_objectives(problem)
        L_rows = np.asarray(br.L_rows)
        row = decisive_row(L_rows, term)
        slim = getattr(br, "row", None) is not None  # 13-4 F9b-3: slim_bound 사본이면 Λ는 그 행 하나((1, …))
        if slim and br.row != row:
            raise RuntimeError(f"slim BoundResult row {br.row} != decisive row {row}")
        done = {(s.layer, s.neuron) for s in domain.splits}
        out = []
        for k, t in enumerate(names):
            if br.lam_relu is None or t not in br.lam_relu:
                continue
            l, u = (a.reshape(-1) for a in inter_d.bounds[t])
            lam = np.asarray(br.lam_relu[t]).reshape(1, -1)[0] if slim else np.asarray(br.lam_relu[t]).reshape(len(L_rows), -1)[row]
            unstable = (l < 0) & (u > 0)
            neg = np.minimum(lam, 0.0)
            lam_up = np.where(unstable, u / np.where(unstable, u - l, 1.0), 0.0)
            s = np.where(unstable, neg * lam_up * l, 0.0)  # Λ⁻ ≤ 0, l < 0 → s ≥ 0 (= 상한선 절편이 L을 깎는 양)
            if self.prior is not None and t in self.prior:
                s = (1 - self.theta) * s + self.theta * np.asarray(self.prior[t]).reshape(-1)
            for j in np.flatnonzero(unstable):
                if (k, int(j)) not in done:
                    out.append((float(s[j]), k, int(j)))
        return out

    last_scores: list[tuple[float, int, int]] | None = None  # 순서 9a: 마지막 children의 scores 결과(기록 전용 — bab이 뿌리 점수 분포에 재사용)

    last_fallback: bool = False  # 순서 9c: 마지막 children에서 지정 층(layers)에 후보가 없어 전체 후보로 후퇴했는가(bab이 layer_fallback으로 셈)

    def children(self, domain: Domain, br, problem=None, inter: Inter | None = None) -> list[Domain]:
        cands = self.scores(problem, domain, br, inter)
        self.last_scores = cands  # 9a: 점수는 여기서 한 번만 계산 — 기록은 이 목록(거르기 전 전체)을 읽기만 한다
        self.last_fallback = False
        if not cands:
            return []
        pool = cands
        if self.layers is not None:  # 9c: 후보만 지정 층으로(점수 불변); 없으면 전체 후보로 후퇴
            pool = [c for c in cands if c[1] in self.layers]
            if not pool:
                pool, self.last_fallback = cands, True
        best = max(pool, key=lambda c: (c[0], -c[1], -c[2]))  # 최대 점수, 동점이면 층·색인 작은 쪽
        _, layer, neuron = best
        kids = []
        for sign in (+1, -1):
            s = Split(layer, neuron, sign)
            beta = dict(br.beta or {})
            beta[s] = 0.0
            kids.append(
                Domain(
                    domain.box,
                    domain.splits + [s],
                    L=domain.L,
                    U=domain.U,
                    alpha=br.alpha,
                    beta=beta,
                    depth=domain.depth + 1,
                    inter=domain.inter,
                    input_splits=list(domain.input_splits),  # 상자·Inter·입력 이력 상속
                    x_best=domain.x_best,
                    U_best=domain.U_best,
                    inter_override=dict(domain.inter_override) if domain.inter_override else None,
                )
            )  # 8d: 재조인 구간 상속
        return kids


class InputBisect:
    """입력 분할(HANDOFF-05 §2.1). prepare_kw: 자식 상자에서 prepare를 다시 부를 때의 인자(verify가 채움; None이면 부모 Inter.stats에서 복원).
    child_alpha(순서 9-α-2b, F11): None(끔) | {"iters" ≥ 1, "min_L", "max_depth", "lr", "granularity", "layers"} — 조건부 자식 중간 α.
    score(순서 19-2a): "width"(기본, axis_of = 종전) | "coefg"(choose_axis 참고). axis_stats = {"coefg"(계수로 고른 수), "changed"(그중 width
    규칙과 다른 축), "fallback"(axis_of로 후퇴한 수)} — 늘 있음; 보고는 score != "width"일 때만(verify). score="sum"(순서 19-2d)이면 첫 키가
    "sum"(new_axis_stats)."""

    name = "input_bisect"
    fallback_reason: str | None = None  # 14-1: resolve_split이 activation 대신 고른 이유("no_relu"), 직접 만들었으면 None

    def __init__(self, score: str = "width", prepare_kw: dict | None = None, child_alpha: dict | None = None):
        if score not in INPUT_AXIS_SCORES:
            raise ValueError(f"InputBisect score must be one of {INPUT_AXIS_SCORES}, got {score!r}")
        self.score, self.prepare_kw = score, prepare_kw
        self.axis_stats = self.new_axis_stats(score)
        self.child_alpha = child_alpha
        self.child_alpha_stats = {"calls": 0, "skipped": 0, "time_s": 0.0}  # 늘 있음; 보고는 child_alpha가 켜졌을 때만(verify)
        # HANDOFF-16 16-2 (b)(-157 (1)): 자식 prepare에 넘길 deadline(perf_counter 절대값). verify가 호출마다 budget.deadline()으로 둔다
        # (deadline_cut=False면 None); 직접 만든 객체·bab 직접 호출은 None = 종전과 비트 동일. deadline_stats["hits"] = 조이기가 멈춘 자식 수.
        self.deadline: float | None = None
        self.deadline_stats = {"hits": 0}

    @staticmethod
    def new_axis_stats(score: str) -> dict:
        """축 집계의 빈 틀: 첫 키 = 계수로 고른 수("sum"이면 "sum", 그 밖 — width·coefg — 은 종전대로 "coefg")."""
        return {("sum" if score == "sum" else "coefg"): 0, "changed": 0, "fallback": 0}

    @staticmethod
    def axis_of(box: Box, root: Box) -> int | None:
        """정규화 폭(현재 폭 / 뿌리 폭)이 가장 큰 축(동점이면 작은 색인). 폭 0(뿌리에서도 0) 축은 제외. 나눌 축이 없으면 None."""
        w, rw = box.hi - box.lo, root.hi - root.lo
        norm = np.where(rw > 0, w / np.where(rw > 0, rw, 1.0), 0.0)
        if not np.any(norm > 0):
            return None
        return int(np.argmax(norm))

    @staticmethod
    def decisive_coef(br, problem, n: int) -> np.ndarray | None:
        """L 결정 행의 CROWN 입력 계수 |A_dec| (n,) — 없으면 None(호출자가 width 규칙으로 후퇴).
        행 = decisive_row(br.L_rows, term)(ActivationSplit.scores·loop._candidates와 같은 정의); br.row가 정수면(slim_bound·bound_batch
        rows="decisive" 사본) A는 그 행 하나((1, n))이고 br.row == 결정 행을 확인한다(다르면 RuntimeError — scores와 같은 규약).
        A는 그 조각 상자의 입력 좌표 계수(crown.bound_batch: L_rows = linear_lower_t(Λ_in, c, 조각 상자)). None 조건: br·A·L_rows·problem 없음,
        모양이 (·, n)이 아님, 비유한 값."""
        if br is None or problem is None or getattr(br, "A", None) is None or getattr(br, "L_rows", None) is None:
            return None
        L_rows = np.asarray(br.L_rows).reshape(-1)
        term = stack_objectives(problem)[2]
        if L_rows.shape != term.shape:
            return None
        row = decisive_row(L_rows, term)
        A = np.asarray(br.A)
        if A.ndim < 2 or A.shape[0] == 0 or A.size != A.shape[0] * n:
            return None
        A = A.reshape(A.shape[0], n)
        if getattr(br, "row", None) is not None:
            if br.row != row:
                raise RuntimeError(f"slim BoundResult row {br.row} != decisive row {row}")
            if A.shape[0] != 1:
                return None
            a = A[0]
        else:
            if A.shape[0] != L_rows.shape[0]:
                return None
            a = A[row]
        a = np.abs(a.astype(np.float64))
        if not np.all(np.isfinite(a)):
            return None
        return a

    @staticmethod
    def sum_coef(br, n: int) -> np.ndarray | None:
        """전 목적 행의 CROWN 입력 계수 절댓값 합 Σ_r |A_r| (n,) — 없으면 None(호출자가 width 규칙으로 후퇴). 순서 19-2d.
        br.A_abs_sum이 있으면(얇은 사본 — bab이 slim_bound(abs_sum=True)·bound_batch(coef_sum=True)로 남긴 벡터) 그것, 없고 br.row가 None이면
        (전체 행 A — 뿌리 br 등) coef_abs_sum(A); 얇은 사본인데 합이 없으면 None(결정 행 하나로 대신하지 않는다 — 그러면 다른 규칙이 됨).
        None 조건: br·A 없음, 모양이 (·, n)이 아님, 비유한 값."""
        if br is None:
            return None
        a = getattr(br, "A_abs_sum", None)
        if a is None:
            if getattr(br, "row", None) is not None or getattr(br, "A", None) is None:
                return None
            A = np.asarray(br.A)
            if A.ndim < 2 or A.shape[0] == 0 or A.size != A.shape[0] * n:
                return None
            a = coef_abs_sum(A)
        a = np.asarray(a, dtype=np.float64).reshape(-1)
        if a.shape != (n,) or not np.all(np.isfinite(a)):
            return None
        return a

    def choose_axis(self, box: Box, root: Box, br=None, problem=None) -> int | None:
        """나눌 축. score="width"면 axis_of(box, root) 그대로(종전과 비트 동일).
        score="coefg"(순서 19-2a): norm_i = axis_of와 같은 정규화 폭(뿌리 폭 0 축은 0), 후보 = norm_i > 0 그리고 norm_i ≥ max(norm)/COEFG_RATIO,
        점수 s_i = |A_dec,i|·(hi_i − lo_i)(decisive_coef), 후보 중 최대(동점이면 작은 색인). decisive_coef가 None이거나 후보 점수가 모두 0(또는
        비유한)이면 axis_of로 후퇴. 건전성과 무관(두 자식의 합집합 = 부모 상자) — 탐색 순서·크기만 바뀐다.
        score="sum"(순서 19-2d, DECISIONS -204): 점수 s_i = (Σ_r |A_r,i|)·(hi_i − lo_i)(sum_coef; 뿌리 폭 0 축은 0), 후보 거르기 없음, 최대(동점이면
        작은 색인). sum_coef가 None이거나 점수가 모두 0(또는 비유한)이면 axis_of로 후퇴. 시제품 h19_input_batch_proto.py --axis sum과 같은 식.

        Basis
          Literature: Wang, Pei, Whitehouse, Yang, Jana (2018). Formal Security Analysis of Neural Networks using Symbolic Intervals
            (ReluVal). USENIX Security 2018, arXiv:1804.10829, §5.2 influence analysis — split the input whose smear
            (gradient bound × input interval width) is largest. Bibliographic data and section title checked on arXiv 2026-11-16;
            the exact formula was read only via a summary (PDF not compared).
          Our variant: the gradient bound is replaced by |CROWN linear lower-bound input coefficient of the decisive objective row|
            (the row that sets L, base.decisive_row), and candidates are restricted to axes within 1/COEFG_RATIO of the largest
            normalized width (width guard; 8 = untuned prototype value, EXPERIMENTS #19-1b/#19-1c — without it the rule never picks
            axes whose effect on L goes only through intermediate bounds).
            score="sum" (axis rule v2, our variant, no separate literature): the same smear idea summed over all objective rows,
            s_i = (Σ_r |A_r,i|) × width_i, with no width guard. Reason (EXPERIMENTS #19-2c/#19-2a): with a multi-term objective
            (L = min over terms of max over rows) the decisive row alone ignores the other terms, and the guard hides narrow axes with
            large coefficients — prototype: isomorphic_acasxu_2026 closed 0/46 with coefg vs 12/46 with sum. It is a heuristic for
            search order only; no optimality claim.
          Reference code: none copied (α,β-CROWN not consulted)."""
        axis_w = self.axis_of(box, root)
        if self.score == "width" or axis_w is None:
            return axis_w
        if self.score == "sum":
            a = self.sum_coef(br, int(np.asarray(box.lo).size))
            if a is not None:
                w, rw = box.hi - box.lo, root.hi - root.lo
                s = a * np.where(rw > 0, w, 0.0)
                if np.all(np.isfinite(s)) and np.any(s > 0):
                    ax = int(np.argmax(s))
                    self.axis_stats["sum"] += 1
                    self.axis_stats["changed"] += int(ax != axis_w)
                    return ax
            self.axis_stats["fallback"] += 1
            return axis_w
        a = self.decisive_coef(br, problem, int(np.asarray(box.lo).size))
        if a is not None:
            w, rw = box.hi - box.lo, root.hi - root.lo
            norm = np.where(rw > 0, w / np.where(rw > 0, rw, 1.0), 0.0)
            cand = (norm > 0) & (norm >= norm.max() / COEFG_RATIO)
            s = np.where(cand, a * w, 0.0)
            if np.all(np.isfinite(s)) and np.any(s > 0):
                ax = int(np.argmax(s))
                self.axis_stats["coefg"] += 1
                self.axis_stats["changed"] += int(ax != axis_w)
                return ax
        self.axis_stats["fallback"] += 1
        return axis_w

    def _prepare_kw(self, inter: Inter | None) -> dict:
        if self.prepare_kw is not None:
            return self.prepare_kw
        st = (inter.stats if inter is not None else {}) or {}
        # stats["alpha"](9-α-1 F10-α)는 일부러 복원하지 않음 — 자식 α는 child_alpha 조건부로만(F11, 9-α-2b)
        method = st.get("method", "crown")
        if method in ("zono", "zono+crown"):  # 순서 8c: 같은 fold·chunk·dtype(·혼합 층)으로 자식 상자에서 다시
            return {
                "inter": "zono",
                "cone": bool(st.get("cone", True)),
                "batch": int(st.get("batch", 512)),
                "inter_dtype": st.get("dtype", "float32"),
                "inter_layers": None,
                "zono_fold": bool(st.get("fold", True)),
                "zono_chunk": int(st.get("chunk") or 1024),
                "zono_crown_layers": (set(st["layers_sel"]) if method == "zono+crown" and st.get("layers_sel") is not None else None),
                "abstraction": "crown",
            }
        return {
            "inter": "crown" if method == "crown" else "ibp",
            "cone": bool(st.get("cone", True)),
            "batch": int(st.get("batch", 512)),
            "inter_dtype": st.get("dtype", "float32"),
            "inter_layers": (set(st["layers_sel"]) if st.get("layers_sel") is not None else None),
            "abstraction": "crown",
        }

    def children(self, domain: Domain, br, problem=None, inter: Inter | None = None) -> list[Domain]:
        from nn_verifier.prepare import prepare
        from nn_verifier.result import Result

        axis = self.choose_axis(domain.box, problem.input_set, br, problem)  # 19-2a: width면 axis_of 그대로
        if axis is None:
            return []
        mid = (float(domain.box.lo[axis]) + float(domain.box.hi[axis])) / 2.0
        kw = dict(self._prepare_kw(inter))
        abstraction = kw.pop("abstraction", "crown")
        if self.deadline is not None:  # 16-2 (b): 자식 조이기도 예산 끝에서 멈춘다(미도달이면 비트 동일)
            kw["deadline"] = float(self.deadline)
        ca, apply_alpha = self.child_alpha, False
        if ca is not None:  # F11: 부모 L > min_L 그리고 자식 깊이 ≤ max_depth
            apply_alpha = (domain.L > float(ca["min_L"])) and (domain.depth + 1 <= int(ca["max_depth"]))
            if apply_alpha:
                kw.update(
                    inter_alpha_iters=int(ca["iters"]),
                    inter_alpha_lr=float(ca.get("lr", 0.1)),
                    inter_alpha_granularity=ca.get("granularity", "target"),
                    inter_alpha_layers=ca.get("layers"),
                )
        kids = []
        for side in (0, 1):
            lo, hi = domain.box.lo.copy(), domain.box.hi.copy()
            if side == 0:
                hi[axis] = mid
            else:
                lo[axis] = mid
            box = Box(lo, hi)
            if apply_alpha:
                t_a = time.perf_counter()
                out = prepare(dataclasses.replace(problem, input_set=box), abstraction, None, **kw)
                self.child_alpha_stats["calls"] += 1
                self.child_alpha_stats["time_s"] += time.perf_counter() - t_a
            else:
                if ca is not None:
                    self.child_alpha_stats["skipped"] += 1
                out = prepare(dataclasses.replace(problem, input_set=box), abstraction, None, **kw)
            if isinstance(out, Result) and out.reason == "zono_too_large":
                child_inter = domain.inter if domain.inter is not None else inter  # 부모 구간 ⊇ 자식 상자의 값 → 건전(8c DeepZ)
            elif isinstance(out, Result):  # 뿌리에서 통과한 지원 검사가 자식에서 실패할 수는 없다
                raise RuntimeError(f"prepare failed on child box: {out.reason}")
            else:
                _, child_inter = out
                if (child_inter.stats or {}).get("deadline"):  # 16-2 (b): 자식 조이기가 deadline에 멈춤(기록 전용)
                    self.deadline_stats["hits"] += 1
            xb = None if domain.x_best is None else np.clip(np.asarray(domain.x_best, dtype=np.float64), lo, hi)  # 부모 최선점 투영
            kids.append(
                Domain(
                    box,
                    list(domain.splits),
                    L=domain.L,
                    U=domain.U,
                    alpha=br.alpha,
                    beta=dict(br.beta or {}),
                    depth=domain.depth + 1,
                    inter=child_inter,
                    input_splits=domain.input_splits + [(axis, float(lo[axis]), float(hi[axis]))],
                    x_best=xb,
                    U_best=float("inf") if xb is None else domain.U_best,
                    inter_override=None,
                )
            )  # 8d: 자식 Inter를 새로 만들므로 부모 재조인 구간은 버린다(유효하지만 기준이 바뀜)
        return kids


def effective_input_dim(box: Box) -> int:
    """HANDOFF-14 14-1: 폭 > 0(hi > lo)인 입력 차원 수 — resolve_split("auto")가 보는 입력 차원(verify가 이 함수로 넘긴다).
    모든 차원의 폭이 양수면 선언 차원(box.lo.size)과 같다(종전 규칙과 같은 결과)."""
    return int(np.count_nonzero(np.asarray(box.hi) > np.asarray(box.lo)))


def resolve_split(
    rule: str | None,
    input_dim: int,
    prepare_kw: dict | None = None,
    layers: set[int] | None = None,
    child_alpha: dict | None = None,
    graph=None,
    input_score: str = "width",
):
    """문자열 분할 규칙 → 객체. None·"activation" → ActivationSplit, "input" → InputBisect, "auto" → 입력 차원 ≤ AUTO_INPUT_DIM이면 input.
    input_dim: verify는 effective_input_dim(상자) — 폭 > 0인 차원 수(14-1)를 넘긴다.
    layers(순서 9c): 활성 분할이면 ActivationSplit(layers=…)로 넘기고 입력 분할이면 무시한다(auto 규칙 불변; 기록은 verify의 scope).
    child_alpha(순서 9-α-2b, F11): 입력 분할이면 InputBisect(child_alpha=…)로 넘기고 활성 분할이면 무시한다(기록은 verify의 scope).
    graph(14-1, 선택): 주면 relu_inputs(graph)가 빈 망(ReLU 0개 — 활성 분할 후보가 늘 0이라 bab은 뿌리에서 unknown
    no_split_candidates로 끝난다)에서 activation(auto의 activation 포함)을 InputBisect로 바꾸고 fallback_reason = "no_relu"를 단다.
    None이면 종전과 같다.
    input_score(순서 19-2a): 입력 분할이면 InputBisect(score=…)로 넘기고(기본 "width" = 종전) 활성 분할이면 무시한다(값 검사는 항상)."""
    if input_score not in INPUT_AXIS_SCORES:
        raise ValueError(f"input_score must be one of {INPUT_AXIS_SCORES}, got {input_score!r}")
    rule = rule or "activation"
    if rule not in SPLIT_RULES:
        raise ValueError(f"split must be one of {SPLIT_RULES}, got {rule!r}")
    if rule == "auto":
        rule = "input" if int(input_dim) <= AUTO_INPUT_DIM else "activation"
    fallback = None
    if rule == "activation" and graph is not None and not relu_inputs(graph):
        rule, fallback = "input", "no_relu"
    if rule == "input":
        obj = InputBisect(score=input_score, prepare_kw=prepare_kw, child_alpha=child_alpha)
        if fallback is not None:
            obj.fallback_reason = fallback
        return obj
    return ActivationSplit(layers=layers)
