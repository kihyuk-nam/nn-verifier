"""verify(problem, search, split, abstraction, leaf, attack, budget, init_tree, store) → Result — 05 §2 흐름 그대로. Budget · bab.

보장하는 것: FALSIFIED는 recheck(onnxruntime)를 통과한 반례가 있을 때만(뿌리 공격 "attack", 뿌리 국소 탐색 "local_search" 또는 하위 조각
  후보점 "candidate"); VERIFIED는 뿌리 L > 0(root_bound) 또는 큐가 빌 때만(bab_exhausted); 예산이 끝나면 TIMEOUT(시간) 또는 UNKNOWN(max_domains, 원인 코드).
  탐색 실패·예산 초과는 절대 verified가 아니다. 하위 조각의 반례 탐색은 기본이 후보점 검사(child_mode="candidates", DECISIONS -69):
  하한이 지목한 꼭짓점·중심·부모 최선점을 순전파로 평가(+ 경사 child_steps회) — 조각마다 독립 재시작하는 이전 방식은 child_mode="attack".
  조각별 부분 재조이기(retighten, 순서 8d)는 조각 안에서 성립하는 구간만 만들고 부모 구간과 교집합해 inter_override에 둔다(retighten_domain).
  분할 통계 기록(split_stats, 순서 9a)은 기록 전용 — 켬/끔에서 트리·L·판정이 비트 동일하고 기록 중 예외는 판정을 바꾸지 않는다.
  후보 확장(cand_extra)·뿌리 국소 탐색(local_search, 순서 9e)은 끄면(bab·verify 기본) 현행과 비트 동일, 켜도 후보는 조각/뿌리 상자 안의 점이고
  반례는 recheck 뒤. 국소 탐색은 프리셋 default·acasxu_2023·test에서 켜고(§7.4 채택) 시간 상한을 배치 사이에서도 검사한다.
  열린 조각 기록(dump_open, 순서 9b)도 기록 전용 — 루프가 끝난 뒤 큐를 읽기만 하며 0(기본)이면 키가 없다. 분할 층 필터(split_layers,
  순서 9c)는 ActivationSplit이 후보만 거르고(점수 불변) None이면 종전과 비트 동일.
  잎 정확 판정(leaf, 순서 9d): 잎 반례도 recheck 통과 시에만 FALSIFIED("leaf"), 잎 증명은 exact and L > leaf_eps일 때만(조각 status
  "leaf_proved"); leaf=None이면 현행과 비트 동일(stats에 "leaf" 키 없음).
  반례 margin(sat_margin δ, 순서 9-C F5, 대회 모드 제안): recheck 통과점도 m ≤ −δ_eff일 때만 FALSIFIED, 더 얕으면 탐색을 계속하고 끝내
  UNKNOWN "shallow_counterexample"(verified도 주장하지 않음); δ = 0(기본)이면 현행과 비트 동일(stats·scope·payload에 키 없음).
  attack 2단계(attack_stage1_frac, 순서 13-2): 0(기본)이면 현행과 같은 호출·결과(stats 키 불변, scope["attack_stage1_frac"] = 0.0만 더해짐).
  > 0이면 짧은 1단계 공격 → (반례 없으면) 뿌리 하한 → L > 0이면 VERIFIED(2단계 생략), 아니면 1단계 상태를 이어 2단계 공격(resume) →
  국소 탐색 → 종전 흐름. 어느 단계의 반례도 recheck(_accept_cex) 통과 뒤에만 FALSIFIED이고, 생략한 2단계는 판정에 쓰이지 않는다.
  얇은 보관(SLIM_BOUND, 순서 13-4 F9b-3, 기본 켬): 자식 BoundResult는 bound_many 직후 L 결정 행(decisive_row) 하나만 남긴 사본
  (base.slim_bound — A·lam_relu (1, …) 독립 사본, L·L_rows·alpha·beta는 공유)으로 바꿔 후보점·잎·br_of 보관에 쓴다. 소비자(_candidates의
  A 행·split.scores의 Λ 행)는 원래도 그 행만 읽으므로 숫자가 같아 판정·L·트리·stats가 비트 동일(test_bound_slim_identical). cand_extra
  "rows"(A 전체 행)면 얇게 하지 않는다. 뿌리 br는 전체 그대로. 열린 조각당 보관량이 R(목적 행 수)배 줄어든다(#13-4-f9b3).
  (b)(BOUND_ROWS = "decisive", 기본): supports_rows 추상화(crown)는 bound_batch(rows="decisive")가 처음부터 그 행만 사본으로 만든다 —
  같은 텐서의 같은 행이라 숫자가 같고(test_bound_rows_bab_identical), 배치 안 K × (R행) numpy 사본이 생기지 않는다.
  예산을 배치 안까지 지킴(순서 13-4 F9b-4 (b), DECISIONS -140): supports_deadline 추상화(crown)에는 뿌리 bound·모든 bound_batch(OOM 반감 재시도
  포함)에 deadline = Budget.deadline()을 넘겨 α·β 반복이 예산 끝에서 멈추게 한다 — 멈춘 하한도 건전(어떤 α·β도 유효)하고, 예산이 남아
  있으면 종전과 비트 동일(test_bab_deadline_identical). 멈춘 배치 수는 stats.batch.deadline_hits(> 0일 때만 키), 뿌리는
  payload.bound.opt_deadline_hit(True일 때만 키). F9b-5(DECISIONS -144): 최종 float64 평가 도중 deadline(D1) 또는 OOM 반감 재귀 중 예산 끝(D3)으로
  하한을 못 받은 자식(None)은 L 없이 열린 채 큐에 넣고 루프를 끝낸다 — 열린 조각이 있으므로 VERIFIED가 아님. 수 = stats.batch.final_eval_skipped
  (발생 시에만 키).
  공격 개선 기록(순서 15-5, DECISIONS -158 (2), 기록 전용): 뿌리 공격 astats(payload.attack)에 history([{"r", "t_s", "U"}, …] — 최선 U가 나아진
  재시작 번호·누적 경과 초·U)·last_improve_r·last_improve_s(attack.base 참고). 판정·하한·공격 계산은 불변이고 키만 더해진다.
  attack-only scope(15-5, -158 (3)): ATTACK_ONLY_SCOPE_DROP의 bound·BaB 키를 빼고 arithmetic을 attack-only 문구로 바꾼다(attack_only 참고).
  뿌리 국소 탐색 묶음(DECISIONS -189): local_search batch는 원소 예산(abstraction.base.cap_batch)으로 상계 — 걸렸을 때만 batch_cap 키.
  1단계 하한(attack_stage1_min_steps N, 순서 18-4, DECISIONS -191 (1)): attack 2단계에서 1단계가 반례·patience·인스턴스 마감 없이 끝나면
  누적 경사 스텝 N까지 같은 공격을 이어(resume, max_steps) 달린다 — 0(기본)이면 종전과 비트 동일(호출·난수·stats·scope 키 불변).
  근거 = EXPERIMENTS #18-4e·#18-4f·#18-4h(제한 30 s·큰 망에서 1단계 경사 스텝 0); 우리 변형(문헌 기법 아님 — 공격 일정 조정일 뿐:
  공격 알고리즘 APGD/PGD의 스텝 식은 불변, 판정 규칙(recheck 뒤에만 falsified) 불변).
  deadline 빈틈 4곳 닫기(순서 18-4, DECISIONS -191 (2); deadline_cut일 때만, 끄면 종전): 예산이 이미 끝났으면 (1) 뿌리 bound를 부르지 않고
  TIMEOUT "timeout"(stats["deadline"] = {"root_bound_skipped": True}, bound = {} — 계산하지 않은 하한으로 증명·반증하지 않음),
  (3) attack 2단계 leg를 부르지 않음(astats["stage2_skipped_deadline"]), (4) 뿌리 국소 탐색을 하지 않음(lstats["skipped_deadline"]);
  (2) 조이기 첫 행 배치·중간 구간 α는 crown.intermediate 참고. 키는 건너뛸 때만. 예산 안이면 시계만 읽어 비트 동일.
  근거 = EXPERIMENTS #18-4e·#18-4g·#18-G184(제한 30 s 건 40.0 s·33.3 s); -140·-157 deadline 전달의 보충; 우리 변형(문헌 기법 아님 —
  시계 검사만, bound 식·건전성 불변).
보장하지 않는 것: 완전성(예산 안에서), 잎 판정의 시간(불안정 수 상한·시간 상한으로만 막음), IVAN·충돌 절(init_tree·store 훅만),
  재조이기의 이득(설정·빈도는 측정으로 정한다, HANDOFF-05 §4.3·§4.5). attack 2단계에서 반례를 찾는 시각(뿌리 하한 뒤로 밀릴 수 있음)과,
  1단계 마감이 벽시계로 정해지므로 2단계 결과가 frac = 0의 한 번 공격과 같은 점이라는 것. 예산을 정확히 지킨다는 것 — deadline 뒤에도
  진행 중인 것 하나(α·β 반복 1회·최종 float64 평가 chunk 1개·조이기 행 배치 1개·공격 스텝 1개, 예산 안에서 시작한 국소 탐색은 budget_s 끝까지)와
  배치의 후처리(후보점·잎·push)·배치 앞 단계(분할·재조이기)는 끝까지 돌아 그 시간만큼 넘을 수 있다(stats.batch.overshoot_s).
  모델 적재·recheck(onnxruntime)·결과 만들기 시간도 예산 검사 밖이다(-191 (2) 뒤 남은 초과 원인).
  1단계 하한(18-4)이 반례를 찾는다는 것, 그리고 공격 몫(timeout × attack_frac) 안에 머문다는 것 — 하한 leg는 공격 몫을 넘을 수 있고
  인스턴스 남은 예산으로만 상계된다(2단계 몫은 그만큼 줄어 0이 될 수 있음).

Basis
  Literature: Bunel, R., Turkaslan, I., Torr, P. H. S., Kohli, P., Kumar, M. P. (2018). A Unified View of Piecewise Linear Neural
    Network Verification. NeurIPS 2018. arXiv:1711.00455 (branch and bound).
    Wang, S. et al. (2021). Beta-CROWN. NeurIPS 2021. arXiv:2103.06624 (BaB with split constraints in the bound).
  Our variant: the attack runs before the bound (F4). Child domains check candidate points (DECISIONS -69).
    A root local search runs after the attack (9e). The deadline cuts batches (DECISIONS -140, -149; always on since H-16 16-2). Attack-only mode has no verified (-151).
    A two-stage attack is optional (13-2).
  Reference code: alpha-beta-CROWN — idea only, no code copied.
  History: 순서 4, 6a, 6b, 6d, 7, 7a, 7-0, 8b, 8b′, 8d, 8h, 9a~9e, 9-C, 9-α-1, 9-α-2b, 10-0, 10-2, 10-5, 13-2, 13-4, 14-1, 14-3,
    15-1, 15-3~15-5, 16-2, 16-6, 18-4; DECISIONS -69, -140, -144, -151, -157, -158, -191.
"""

from __future__ import annotations

import copy
import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from nn_verifier.abstraction.base import box_for, cone_mask, decisive_row, inter_for, release_device_memory, relu_inputs, slim_bound, stack_objectives
from nn_verifier.bab.domain import Domain, DomainBatch
from nn_verifier.result import Counterexample, Result, Status, cex_point, collect_env, recheck
from nn_verifier.spec.types import Problem


SLIM_BOUND = True  # 순서 13-4 F9b-3: 자식 BoundResult를 L 결정 행 하나만 남긴 사본으로 보관(base.slim_bound; 값 불변 → 비트 동일). False = 종전(전체 행 보관, 시험용 스위치)
BOUND_ROWS = "decisive"  # 순서 13-4 F9b-3 (b): SLIM_BOUND일 때 bound_batch(rows=…)로 L 결정 행만 받는다(supports_rows 추상화만; 값 불변 → 비트 동일). "all" = (a)만(시험용 스위치)
BATCH_K_CUDA = (
    32  # 순서 10-2(H10-1): --batch-k 기본값(cuda) = K* 32(10-5 E-A1 실측 포화점, DECISIONS -120 사람 승인 2026-10-13) cpu 기본은 1(종전과 비트 동일)
)
# HANDOFF-21 21-2(-243): recheck에서 떨어진 후보점 보관(ort_search seed) — verify가 ort_search를 켰을 때만 list, 끄면 None(보관·계산 없음).
_ORT_BANK: list | None = None


class Budget:
    def __init__(self, timeout_s: float = 60.0, max_domains: int = 100000):
        self.timeout_s, self.max_domains = float(timeout_s), int(max_domains)
        self.t0 = time.perf_counter()
        self.domains = 0

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def remaining(self) -> float:
        return max(0.0, self.timeout_s - self.elapsed())

    def deadline(self) -> float:
        """예산 끝의 time.perf_counter() 절대값(순서 13-4 F9b-4 (b)) — bound_batch(deadline=)에 넘긴다."""
        return self.t0 + self.timeout_s

    @property
    def timed_out(self) -> bool:
        return self.elapsed() >= self.timeout_s

    def ok(self) -> bool:
        return not self.timed_out and self.domains < self.max_domains

    @property
    def reason(self) -> str:
        return "timeout" if self.timed_out else "max_domains"


@dataclass
class BabResult:
    status: Status
    reason: str
    x_star: np.ndarray | None = None
    cex: Counterexample | None = None
    tree: list = field(default_factory=list)  # [{id, parent, splits, L, status, children}]
    stats: dict = field(default_factory=dict)
    bound: dict = field(default_factory=dict)
    open: dict = field(default_factory=dict)  # 순서 9b: {"open_domains": [...], "open_summary": {...}} — dump_open > 0이고 열린 조각이 있을 때만
    shallow: dict | None = None  # F5: 얕은 반례(m이 가장 작은 것) {x, y, term, m, delta_eff} — sat_margin > 0이고 기록이 있을 때만


# ---------------------------------------------------------------- 대회 모드 반례 margin δ (순서 9-C F5, 리포트 §3.6, HANDOFF-08 H8-5)


def _new_margin_stats(delta: float, scaled: bool = False) -> dict:
    """F5 공유 기록(bab·root_falsify·verify가 같은 객체를 넘긴다): {"delta", "scaled", "shallow"(얕은 반례 횟수), "min_m", "point"}."""
    delta = float(delta)
    if not delta >= 0:
        raise ValueError(f"sat_margin must be >= 0, got {delta}")
    return {"delta": delta, "scaled": bool(scaled), "shallow": 0, "min_m": None, "point": None}


def _accept_cex(problem: Problem, x, margin=None) -> tuple[bool, int | None, np.ndarray, float | None, bool]:
    """recheck 뒤 반례 판정을 한 곳에서(순서 9-C F5). 반환 (ok, k, y, m, shallow).
    margin이 None·0(또는 delta 0인 dict)이면 recheck(problem, x) 한 번과 같은 (ok, k, y)에 m = None, shallow = False — 종전과 같은 호출·결과.
    margin = δ > 0(float, 절대) 또는 _new_margin_stats dict({"delta", "scaled"}; scaled면 δ_eff = δ·(1 + ‖y‖∞), 아니면 δ_eff = δ):
    recheck가 통과한 점에서 성립한 항들 중 m_k = maxᵢ(C_{k,i}·y − d_{k,i})(= problem.objectives[k].value(y), ≤ 0)가 가장 작은 항 k를 고르고
    m ≤ −δ_eff면 (True, k, y, m, False), −δ_eff < m ≤ 0이면 얕은 반례 (False, k, y, m, True) — dict면 횟수·m 최소점을 기록한다.
    recheck 실패는 (False, None, y, None, False)(얕은 반례가 아니다). y는 onnxruntime 출력(recheck와 같은 값)."""
    ok, k, y = recheck(problem, x)
    if not ok and _ORT_BANK is not None:  # 21-2: ort_search 켬일 때만 떨어진 점 보관(상한 SEED_CAP; 끄면 None → 이 블록 없음과 같음)
        _ort_bank_add(x)
    rec = margin if isinstance(margin, dict) else None
    delta = float(rec["delta"]) if rec is not None else float(margin or 0.0)
    if not ok or delta <= 0:
        return ok, k, y, None, False
    # F5: 성립한 항 중 가장 깊은 항(m 최소)으로 판정 — 한 항이 얕아도 다른 항이 깊으면 그 점은 반례다
    m, k = min((float(obj.value(y)), j) for j, obj in enumerate(problem.objectives) if obj.violated(y, atol=0.0))
    d_eff = delta * (1.0 + float(np.max(np.abs(y)))) if (rec is not None and rec.get("scaled")) else delta
    if m <= -d_eff:
        return True, k, y, m, False
    if rec is not None:
        rec["shallow"] += 1
        if rec["min_m"] is None or m < rec["min_m"]:
            pt = Counterexample(cex_point(problem, x).astype(np.float64), y, int(k)).to_dict()
            rec["min_m"], rec["point"] = m, {**pt, "m": m, "delta_eff": d_eff}
    return False, k, y, m, True


def _margin_stats(ms: dict | None) -> dict:
    """stats에 붙일 {"sat_margin": {delta, scaled, shallow, min_m(, replaced)}} — ms가 None(δ = 0)이면 {}(현행 stats 키 그대로)."""
    return {} if ms is None else {"sat_margin": {k: v for k, v in ms.items() if k != "point"}}


def _margin_result(r: "BabResult", ms: dict | None) -> "BabResult":
    """bab의 모든 반환에 F5 판정을 한 곳에서: 얕은 반례가 기록됐고 깊은 반례가 없으면(VERIFIED·TIMEOUT·UNKNOWN) UNKNOWN
    "shallow_counterexample"로 바꾸고 원래 판정을 stats.sat_margin.replaced에 남긴다. VERIFIED도 바꾸는 이유: 추상화가 모든 조각 L > 0을
    보였는데 onnxruntime 점이 m ≤ 0이면 float32 경계 사례(합산 순서 차이)이므로 어느 쪽도 주장하지 않는다(보수적). FALSIFIED(깊은 반례)는 그대로."""
    if ms is None:
        return r
    if ms["shallow"] > 0:
        r.shallow = ms["point"]
        if r.status in (Status.VERIFIED, Status.TIMEOUT, Status.UNKNOWN):
            ms["replaced"] = {"status": r.status.value, "reason": r.reason}
            r.status, r.reason = Status.UNKNOWN, "shallow_counterexample"
    r.stats.update(_margin_stats(ms))
    return r


def _candidate_result(problem: Problem, r: "BabResult", pre: dict | None, ms: dict | None, cand_best: dict | None = None) -> "BabResult":
    """HANDOFF-16 16-2 (c′)(DECISIONS -168 (a)·-169 (2), ext #16e-4 adaptive_cruise instance_12): **반례 우선 recheck** — bab이 VERIFIED를
    내기 직전에 뿌리 공격(·국소 탐색·2단계)이 남긴 최선 후보점 pre["x_best"](float64 모델 평가로는 U > 0이라 반례가 아니었던 점)를 onnxruntime
    float32로 다시 평가해(_accept_cex = recheck + F5 margin) 위반이면 FALSIFIED "candidate_recheck"로 바꾼다 — 대회 규약(ONNX float32 의미)에서
    verified가 −150이 되는 float32 경계 사례를 막는다(개발 규칙 §2-2·§2-5). 항상 켬: 후보점이 없거나(공격 없음·attack-only) 위반이 아니면
    r을 그대로 돌려준다(payload·stats 키 불변 = 비트 동일). F5 margin이 켜져 있고 얕은 위반이면 _margin_result와 같이 UNKNOWN
    "shallow_counterexample". 후보 = (a) 뿌리 pre["x_best"] + (b) BaB 조각 후보점 검사(_candidates)·하위 조각 공격이 남긴 **전역 최선점**
    cand_best{"x", "U", "domain", "depth"}(bab이 조각마다 갱신; DECISIONS -173: 뿌리만 보던 -172 (3)은 기각) — 두 점이 같으면 한 번만.
    기록 stats["candidate_recheck"]{replaced, source "root"|"bab", U_best, term, m, domain, depth}."""
    if r.status is not Status.VERIFIED:
        return r
    cands: list[tuple[str, np.ndarray, float | None, dict]] = []
    if pre and pre.get("x_best") is not None:
        cands.append(("root", np.asarray(pre["x_best"], dtype=np.float64), pre.get("U_best"), {}))
    if cand_best and cand_best.get("x") is not None:
        xb = np.asarray(cand_best["x"], dtype=np.float64)
        if not any(np.array_equal(xb, c[1]) for c in cands):
            cands.append(("bab", xb, cand_best.get("U"), {"domain": cand_best.get("domain"), "depth": cand_best.get("depth")}))
    if not cands:
        return r
    shallow_seen = False
    for src, x, U, extra in cands:
        ok, k, y, m, shallow = _accept_cex(problem, x, ms)
        if ok:
            cex = Counterexample(cex_point(problem, x).astype(np.float64), y, int(k))
            r.stats["candidate_recheck"] = {
                "replaced": {"status": r.status.value, "reason": r.reason},
                "source": src,
                "U_best": None if U is None else float(U),
                "term": int(k),
                "m": None if m is None else float(m),
                **extra,
            }
            r.status, r.reason, r.cex, r.x_star = Status.FALSIFIED, "candidate_recheck", cex, cex.x
            if r.tree:
                r.tree[0]["status"] = "candidate_falsified"
            return r
        shallow_seen = shallow_seen or shallow
    if shallow_seen and ms is not None:  # F5: 얕은 위반 — verified도 주장하지 않는다(_margin_result와 같은 규칙)
        r.shallow = ms["point"]
        ms["replaced"] = {"status": r.status.value, "reason": r.reason, "by": "candidate_recheck"}
        r.status, r.reason = Status.UNKNOWN, "shallow_counterexample"
        r.stats.update(_margin_stats(ms))
    return r


def _ort_bank_add(x) -> None:
    """21-2: recheck에서 떨어진 후보점을 _ORT_BANK에 넣는다(float64 사본, 같은 점은 한 번, 상한 SEED_CAP — 앞의 것부터)."""
    from nn_verifier.attack.ort_search import SEED_CAP

    if len(_ORT_BANK) >= SEED_CAP:
        return
    xs = np.asarray(x, dtype=np.float64).ravel().copy()
    if not any(np.array_equal(xs, b) for b in _ORT_BANK):
        _ORT_BANK.append(xs)


def _ort_signal(r: "BabResult", pre: dict | None, cand_best: dict | None) -> dict:
    """21-2 신호 A(-242): 이 실행에서 반례 후보(torch 평가 U ≤ 0)가 onnxruntime 재검사에서 떨어진 횟수 — 조사 스크립트
    h21_tiny_l_survey.py와 같은 세 기록(attack.rejected · attack.candidates.rejected · local_search.rejected) + _candidate_result가 다시
    평가했지만 위반이 아니었던 후보 중 U ≤ 0인 것(VERIFIED로 돌아왔으므로 그 후보들은 전부 떨어졌다). U > 0 후보(최선점일 뿐)는 세지 않는다."""
    a = r.stats.get("attack") or {}
    pre, cand_best = pre or {}, cand_best or {}
    us = [pre.get("U_best") if pre.get("x_best") is not None else None, cand_best.get("U") if cand_best.get("x") is not None else None]
    cr = sum(1 for U in us if U is not None and float(U) <= 0.0)
    return {
        "attack": int(a.get("rejected") or 0),
        "candidates": int((a.get("candidates") or {}).get("rejected") or 0),
        "local_search": int((r.stats.get("local_search") or {}).get("rejected") or 0),
        "candidate_recheck": cr,
    }


def _ort_search_result(
    problem: Problem, r: "BabResult", pre: dict | None, ms: dict | None, cand_best: dict | None, cfg: dict, budget: "Budget"
) -> "BabResult":
    """HANDOFF-21 21-2(-242 · -243): **verified 직전 onnxruntime float32 후보 탐색**(_candidate_result 뒤, verify가 cfg(켬)일 때만 부름).
    r이 VERIFIED가 아니면 그대로. mode "rejected"는 신호 A(_ort_signal 합 ≥ 1)일 때만, "always"는 항상 발동. 시간 몫 =
    min(frac × timeout, 남은 예산), 후보 수 상한 n. 후보 seed = 떨어진 점 보관(_ORT_BANK) + pre["x_best"] + cand_best["x"](같은 점은 한 번).
    탐색(attack.ort_search.search)이 m ≤ 0으로 본 점을 낮은 m 순으로 _accept_cex(recheck + strict 입력 · 2.0 엄격 재검사 · F5 margin)에
    넣고 통과한 첫 점으로 FALSIFIED "ort_search"(꼴은 _candidate_result와 같음; tree[0].status "ort_search_falsified"). 얕은 위반만 있으면
    _candidate_result와 같은 규칙으로 UNKNOWN "shallow_counterexample". 못 찾으면 r 그대로(VERIFIED). 새 verified를 만들지 않는다.
    기록 stats["ort_search"] = {mode, n, frac, triggered, trigger_reason, signal, seeds, budget_s, evals, batches, hits, m_min, stop,
    batched, accept_checks, accept_rejected, hit, source, m, term, time_s}."""
    if r.status is not Status.VERIFIED:
        return r
    from nn_verifier.attack import ort_search as osm

    t0 = time.perf_counter()
    sig = _ort_signal(r, pre, cand_best)
    if cfg["mode"] == "always":
        trig, why = True, "always"
    else:
        trig = sum(sig.values()) >= 1
        why = "signal_a" if trig else None
    st = {"mode": cfg["mode"], "n": cfg["n"], "frac": cfg["frac"], "triggered": trig, "trigger_reason": why, "signal": sig}
    r.stats["ort_search"] = st
    if not trig:
        st["time_s"] = time.perf_counter() - t0
        return r
    seeds: list[np.ndarray] = list(_ORT_BANK or [])
    for x in ((pre or {}).get("x_best"), (cand_best or {}).get("x")):
        if x is not None:
            xs = np.asarray(x, dtype=np.float64).ravel()
            if not any(np.array_equal(xs, s) for s in seeds):
                seeds.append(xs)
    share = min(cfg["frac"] * budget.timeout_s, budget.remaining())
    st.update(seeds=len(seeds), budget_s=share, accept_checks=0, accept_rejected=0, hit=False)
    sstats: dict = {}
    shallow_seen = False
    gen = osm.search(problem, seeds, cfg["n"], time.perf_counter() + share, osm.make_rng(cfg["seed"]), sstats)
    try:
        for hits in gen:
            for h in hits:
                if time.perf_counter() >= budget.deadline():
                    break
                st["accept_checks"] += 1
                ok, k, y, m, shallow = _accept_cex(problem, h["x"], ms)
                if ok:
                    cex = Counterexample(cex_point(problem, h["x"]).astype(np.float64), y, int(k))
                    st.update(hit=True, source=h["source"], m=float(h["m"]), term=int(k))
                    st["replaced"] = {"status": r.status.value, "reason": r.reason}
                    r.status, r.reason, r.cex, r.x_star = Status.FALSIFIED, "ort_search", cex, cex.x
                    if r.tree:
                        r.tree[0]["status"] = "ort_search_falsified"
                    break
                st["accept_rejected"] += int(not shallow)
                shallow_seen = shallow_seen or shallow
            if st["hit"] or time.perf_counter() >= budget.deadline():
                break
    finally:
        gen.close()
    st.update(sstats)
    if st["hit"]:
        st["stop"] = "found"
    if not st["hit"] and shallow_seen and ms is not None:  # F5: 얕은 위반 — _candidate_result와 같은 규칙
        r.shallow = ms["point"]
        ms["replaced"] = {"status": r.status.value, "reason": r.reason, "by": "ort_search"}
        r.status, r.reason = Status.UNKNOWN, "shallow_counterexample"
        r.stats.update(_margin_stats(ms))
    st["time_s"] = time.perf_counter() - t0
    return r


def _attack_once(problem: Problem, attack, domain, time_s: float | None, stats: dict, patience: int = 20, margin=None):
    """공격 → recheck. 통과한 반례만 돌려준다(후보는 후보일 뿐). time_s가 있으면 시간 예산 재시작(patience, H3-3)."""
    return _attack_leg(problem, attack, domain, time_s, stats, patience, margin)[0]


def _attack_leg(
    problem: Problem, attack, domain, time_s: float | None, stats: dict, patience: int = 20, margin=None, state=None, max_steps: int | None = None
):
    """_attack_once + AttackState(순서 13-2). 반환 (반례 | None, state | None). state를 주면 그 공격을 이어 달린다(resume leg):
    stats에는 이번 leg의 **증분**(누적 last_stats − 앞 leg의 누적)만 더하고 runs는 세지 않으며, stops는 앞 leg의 사유를 빼고 이번 사유를
    넣는다 — 두 leg를 합친 astats가 한 번의 공격처럼 보이게(runs 1, stops는 최종 사유 하나).
    HANDOFF-15 15-5(기록 전용): 뿌리 공격(domain None 또는 depth 0)이 시간 예산 모드면 last_stats의 history·last_improve_r·last_improve_s를
    stats에 같은 이름으로 옮긴다(resume leg는 누적 기록으로 교체). 고정 재시작 모드·하위 조각 공격은 키를 건드리지 않는다.
    max_steps(18-4, DECISIONS -191 (1); None = 종전과 같은 호출 — attack.run에 키워드를 넘기지 않음): 주면 attack.run(max_steps=)로 그대로
    (1단계 하한 leg). 반례는 같은 recheck(_accept_cex) 뒤에만 돌려준다."""
    if attack is None:
        return None, None
    if state is not None and state.terminal:  # 끝난 공격(found·patience…): 같은 후보를 다시 recheck하지 않는다
        return None, state
    prev = None if state is None else dict(state.stats)
    mkw = {} if max_steps is None else {"max_steps": int(max_steps)}  # 18-4: None이면 종전 호출 그대로
    cand, state = attack.run(problem, domain, time_s=time_s, patience=patience, state=state, **mkw)
    attack.last_state = state  # 16-6: 뿌리 국소 탐색이 topk 시작점을 읽는다(기록 전용)
    ls = attack.last_stats
    if prev is None:
        stats["runs"] += 1
        stats["steps"] += int(ls.get("steps", 0))
        stats["restarts"] += int(ls.get("restarts", 0))
        stats["samples"] += int(ls.get("samples", 0))
        stats["time_s"] += float(ls.get("time_s", 0.0))
    else:
        for key, cast in (("steps", int), ("restarts", int), ("samples", int), ("time_s", float)):
            stats[key] += cast(ls.get(key, 0)) - cast(prev.get(key, 0))
        old = prev.get("stop")
        if old and stats["stops"].get(old):
            stats["stops"][old] -= 1
            if not stats["stops"][old]:
                del stats["stops"][old]
    stop = ls.get("stop")
    if stop:
        stats["stops"][stop] = stats["stops"].get(stop, 0) + 1
    stats["U_best"] = min(stats["U_best"], float(attack.best.U)) if attack.best is not None else stats["U_best"]
    if "lattice" in ls:  # 15-3: 격자 phase가 돌았을 때만(기본 경로는 키 없음 — astats 불변)
        stats["lattice"] = ls["lattice"]
    if "history" in ls and (domain is None or getattr(domain, "depth", 0) == 0):
        # 15-5(-158 (2), 기록 전용): 뿌리 공격(시간 예산 모드)의 개선 기록 — resume leg는 누적 값이므로 앞 leg의 사본을 **바꿔 넣는다**.
        # 하위 조각 공격(child_mode "attack", depth ≥ 1)은 뿌리 기록을 덮지 않게 건너뛴다.
        stats["history"] = [dict(h) for h in ls["history"]]
        stats["last_improve_r"], stats["last_improve_s"] = ls.get("last_improve_r"), ls.get("last_improve_s")
    if cand is None:
        return None, state
    ok, k, y, _, shallow = _accept_cex(problem, cand.x, margin)
    if not ok:
        if not shallow:  # F5: 얕은 반례는 recheck 실패로 세지 않는다(stats.sat_margin)
            stats["rejected"] += 1
        return None, state
    return Counterexample(cex_point(problem, cand.x).astype(np.float64), y, int(k)), state


ROOT_ATTACK_FRAC = 0.1  # 뿌리 공격 예산 = timeout × 이 값(박스 2-10 ②; bab(attack_frac) 기본값, verify attack_first 경로도 같은 값)


def _new_attack_stats(
    attack, child_attack_s: float, child_attack_frac: float, child_patience: int, child_mode: str, child_steps: int, extra
) -> tuple[dict, dict]:
    """stats["attack"](astats)와 후보점 통계 cstats(child_mode="candidates"면 astats["candidates"]와 같은 객체). bab와
    verify(attack_first)가 같은 꼴을 만들도록 한 곳에."""
    astats = {
        "name": getattr(attack, "name", None),
        "runs": 0,
        "steps": 0,
        "restarts": 0,
        "samples": 0,
        "stops": {},
        "time_s": 0.0,
        "rejected": 0,
        "U_best": float("inf"),
        "child_budget": {"max_s": child_attack_s, "frac": child_attack_frac, "patience": child_patience},
        "child_mode": child_mode,
        "child_steps": int(child_steps),
    }
    cstats = {"checked": 0, "hits": 0, "rejected": 0, "steps": 0, "U_best": float("inf"), "time_s": 0.0}
    if child_mode == "candidates":
        astats["candidates"] = cstats
        if extra:  # 9e: 켰을 때만 키(끄면 현행과 같은 stats)
            cstats["extra"] = _new_extra_stats(extra)
    return astats, cstats


def root_falsify(
    problem: Problem,
    attack,
    budget: Budget,
    attack_frac: float,
    astats: dict,
    local_search: bool = False,
    local_search_frac: float = 0.05,
    local_search_batch: int = 512,
    margin: dict | None = None,
    attack_stage1_frac: float = 0.0,
    ls_opts: dict | None = None,
    attack_stage1_min_steps: int = 0,
    deadline_cut: bool = False,
) -> dict:
    """뿌리 falsification 묶음(리포트 박스 2-10 ②③, 순서 9-C F4): 뿌리 공격(예산 timeout × attack_frac, patience 20, 표본 시작점) →
    반례 없으면 (옵션) 국소 탐색(9e). 반환 {"cex": Counterexample | None, "reason": "attack" | "local_search" | None,
    "x_best", "U_best"(후보점 씨앗), "lstats"(국소 탐색 통계 | None)}. bab가 뿌리 하한 직전에 부르거나(종전 순서) verify(attack_first=True)가
    prepare(조이기) 앞에 부른다 — 어느 쪽이든 같은 호출·같은 난수열이라 결과가 같다(test_attack_first_equivalent).
    margin(F5): _new_margin_stats 기록(None = δ 0, 현행) — 반례 판정은 _accept_cex, 얕은 반례면 계속(국소 탐색)하고 기록은 반환 "shallow"로.
    attack_stage1_frac(순서 13-2, HANDOFF-13 §2.2; 기본 0 = 위와 같은 호출·같은 결과, astats 키 불변): > 0이면 **1단계만** —
    공격 run(time_s = timeout × attack_frac × stage1_frac, state 없음) → recheck 통과면 반례(reason "attack", 위와 같은 꼴). 아니면 국소
    탐색은 미루고 반환에 "state"(AttackState)·"stage2"(True)·1단계 최선점(씨앗)을 담는다 — 나머지는 bab이 뿌리 하한 뒤에 root_stage2로
    (L > 0이면 2단계·국소 탐색 생략). astats["stage1_s"](1단계 벽시계 시간)·["stage1_hit"]·["stage1_stop"]. attack이 None이면 나눌 것이
    없으므로 0과 같다(키 없음).
    attack_stage1_min_steps N(18-4, DECISIONS -191 (1); 기본 0 = 종전과 같은 호출·결과, astats 키 불변): 1단계가 반례 없이·terminal 아닌
    state로 끝났고 누적 경사 스텝 < N이면 같은 state를 이어(resume) attack.run(time_s = 인스턴스 남은 예산, max_steps = N − 누적)을 한 번 더
    — "k스텝 + resume == 한 번"(Attack.run)이라 궤적은 끊지 않은 N스텝과 같다. 반례는 같은 recheck 뒤. stage1_s·stage1_hit·stage1_stop은
    하한 leg까지 포함한 값, astats["stage1_floor_steps"](하한 leg가 한 스텝 수)는 그 leg가 돌았을 때만 키. 남은 예산 0이면 건너뜀.
    deadline_cut(DECISIONS -191 (2); 기본 False = 종전): 국소 탐색에 넘김(_root_local_search — 남은 예산 0이면 생략)."""
    n_floor = stage1_min_steps_config(attack_stage1_min_steps, attack_stage1_frac)
    root = Domain(problem.input_set, [], depth=0, id=0)
    out = {"cex": None, "reason": None, "x_best": None, "U_best": None, "lstats": None, "shallow": margin}
    if attack_stage1_frac and attack is not None:  # 13-2: 1단계(짧은 공격)만 — 2단계는 뿌리 하한 뒤
        if not 0.0 < float(attack_stage1_frac) <= 1.0:
            raise ValueError(f"attack_stage1_frac must be in [0, 1], got {attack_stage1_frac}")
        t1 = time.perf_counter()
        cex, state = _attack_leg(problem, attack, root, budget.timeout_s * attack_frac * float(attack_stage1_frac), astats, margin=margin)
        if cex is None and n_floor > 0 and state is not None and not state.terminal and int(state.steps) < n_floor:
            cap = budget.remaining()  # 18-4: 하한은 공격 몫이 아니라 인스턴스 남은 예산까지만(Budget.remaining은 0 아래로 안 감)
            if cap > 0.0:
                s0 = int(state.steps)
                cex, state = _attack_leg(problem, attack, root, cap, astats, margin=margin, state=state, max_steps=n_floor - s0)
                astats["stage1_floor_steps"] = int(state.steps) - s0
        astats["stage1_s"] = time.perf_counter() - t1
        astats["stage1_hit"] = cex is not None
        astats["stage1_stop"] = attack.last_stats.get("stop")
        if cex is not None:
            out.update(cex=cex, reason="attack")
            return out
        out.update(state=state, stage2=True)
        if getattr(attack, "best", None) is not None:  # 1단계 최선점(2단계가 바꿀 수 있음)
            out["x_best"], out["U_best"] = np.asarray(attack.best.x, dtype=np.float64), float(attack.best.U)
        return out
    cex = _attack_once(problem, attack, root, budget.timeout_s * attack_frac, astats, margin=margin)
    if cex is not None:
        out.update(cex=cex, reason="attack")
        return out
    if attack is not None and getattr(attack, "best", None) is not None:  # 뿌리 공격의 최선점 → 후보점 검사의 씨앗
        out["x_best"], out["U_best"] = np.asarray(attack.best.x, dtype=np.float64), float(attack.best.U)
    _root_local_search(
        problem,
        out,
        budget,
        attack_frac,
        local_search,
        local_search_frac,
        local_search_batch,
        margin,
        attack=attack,
        ls_opts=ls_opts,
        deadline_cut=deadline_cut,
    )
    return out


def stage1_min_steps_config(n, stage1_frac) -> int:
    """18-4(DECISIONS -191 (1)) attack_stage1_min_steps 검사: 정수 ≥ 0(bool·실수·음수는 ValueError). N > 0인데 stage1_frac = 0이면
    늘릴 1단계가 없으므로 ValueError. 반환 int(N)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"attack_stage1_min_steps must be an int >= 0, got {n!r}")
    if int(n) > 0 and not float(stage1_frac):
        raise ValueError(f"attack_stage1_min_steps={int(n)} needs attack_stage1_frac > 0 (the floor extends attack stage 1)")
    return int(n)


def root_stage2(
    problem: Problem,
    attack,
    budget: Budget,
    attack_frac: float,
    astats: dict,
    pre: dict,
    local_search: bool = False,
    local_search_frac: float = 0.05,
    local_search_batch: int = 512,
    margin: dict | None = None,
    ls_opts: dict | None = None,
    deadline_cut: bool = False,
) -> dict:
    """attack 2단계(순서 13-2): root_falsify 1단계의 AttackState를 이어(resume — 표본·첫 스텝을 되풀이하지 않음) 남은 뿌리 공격 예산
    (min(timeout × attack_frac − stage1_s, 전체 남은 시간), 0 아래면 0) 동안 달리고 → recheck → 반례 없으면 (옵션) 국소 탐색(1단계 없는 root_falsify와 같은
    코드). pre(root_falsify 반환)를 제자리에서 고쳐 돌려준다(cex·reason·x_best·U_best·lstats; "stage2" → False). astats["skipped_stage2"] = False.
    deadline_cut(DECISIONS -191 (2); 기본 False = 종전): True이고 인스턴스 남은 예산이 0이면 2단계 attack.run을 부르지 않는다
    (astats["stage2_skipped_deadline"] = True, 그때만 키) — 공격 몫만 0이고 인스턴스 예산이 남으면 종전대로 부른다. 국소 탐색도 같은 규칙."""
    astats["skipped_stage2"] = False
    pre["stage2"] = False
    rest = max(0.0, min(budget.timeout_s * attack_frac - float(astats.get("stage1_s", 0.0)), budget.remaining()))
    if deadline_cut and budget.remaining() <= 0.0:  # -191 (2): 예산 끝 → 2단계 leg 생략(time_s = 0이어도 run은 1스텝 이상 돎)
        astats["stage2_skipped_deadline"] = True
    else:
        cex, pre["state"] = _attack_leg(
            problem, attack, Domain(problem.input_set, [], depth=0, id=0), rest, astats, margin=margin, state=pre["state"]
        )
        if cex is not None:
            pre.update(cex=cex, reason="attack")
            return pre
        if getattr(attack, "best", None) is not None:
            pre["x_best"], pre["U_best"] = np.asarray(attack.best.x, dtype=np.float64), float(attack.best.U)
    _root_local_search(
        problem,
        pre,
        budget,
        attack_frac,
        local_search,
        local_search_frac,
        local_search_batch,
        margin,
        attack=attack,
        ls_opts=ls_opts,
        deadline_cut=deadline_cut,
    )
    return pre


LOCAL_SEARCH_OPTS = {"dtype": "float32", "stop": "time", "starts": 1}  # 16-6(-177·-178) 기본 = 종전과 비트 동일


def local_search_config(o: dict | None) -> dict:
    """16-6 국소 탐색 옵션 정규화: None → 기본(종전). dtype ∈ {float32, float64, hybrid}; stop = "time" | "stall:<k>"(k ≥ 1); starts ≥ 1.
    hybrid(16-6 보정, #16-6 S1 실측: float64 전용은 반복당 ≈ 5× 느려 같은 예산에 반복 1/4): float32로 내려가다 h_underflow·stall로 멈추면
    남은 예산을 그 점에서 float64(+ 즉시 recheck)로 잇는다."""
    out = {**LOCAL_SEARCH_OPTS, **(o or {})}
    bad = set(out) - set(LOCAL_SEARCH_OPTS)
    if bad:
        raise ValueError(f"unknown local_search option keys {sorted(bad)}")
    if out["dtype"] not in ("float32", "float64", "hybrid"):
        raise ValueError(f"local_search dtype must be float32, float64 or hybrid, got {out['dtype']!r}")
    s = str(out["stop"])
    if s != "time":
        if not s.startswith("stall:") or not s[6:].isdigit() or int(s[6:]) < 1:
            raise ValueError(f"local_search stop must be 'time' or 'stall:<k≥1>', got {s!r}")
    out["stop"] = s
    out["starts"] = int(out["starts"])
    if out["starts"] < 1:
        raise ValueError(f"local_search starts must be ≥ 1, got {out['starts']}")
    return out


def _root_local_search(
    problem: Problem,
    out: dict,
    budget: Budget,
    attack_frac: float,
    local_search: bool,
    local_search_frac: float,
    local_search_batch: int,
    margin,
    attack=None,
    ls_opts: dict | None = None,
    deadline_cut: bool = False,
) -> None:
    """뿌리 국소 탐색 묶음(root_falsify·root_stage2 공통, 9e): out의 x_best를 씨앗으로 _local_search → out 갱신(cex·reason·lstats).
    deadline_cut(DECISIONS -191 (2); 기본 False = 종전): True이고 인스턴스 남은 예산이 0이면 국소 탐색을 하지 않는다 — out["lstats"] =
    {"budget_s", "hit": False, "rejected": 0, "skipped_deadline": True}(그때만 키). 예산이 남으면 budget_s를 남은 예산으로 줄이지 않는다(종전 그대로).
    16-6(-177·-178, 옵션; 기본 = 종전 호출과 비트 동일): ls_opts = local_search_opts(...) —
      dtype "float64": 좌표 하강·목적 함수를 float64로(_local_search dtype), U ≤ 0 후보는 **그 자리에서** onnxruntime float32 recheck
        (accept 콜백) — 통과해야 found, 실패면 lstats["recheck_fail"] += 1 하고 계속 내려간다(정답 반례 깊이 −1e-7 수준, #16-sb46 h_underflow).
      dtype "hybrid"(16-6 보정): float32로 먼저(빠름), h_underflow·stall·time으로 멈추고 U > 0이며 예산이 남으면 그 점에서 float64(+recheck)로
        마무리 — lstats["phase2"]{U_start, U_best, stop, iters, evals, time_s, recheck_fail}·["phase1_stop"] 기록, U_best·stop은 둘 중 더 좋은 쪽.
      stop "stall:<k>": 연속 k회 무개선(h 반감)이면 stop "stall"(예산 상한은 그대로).
      starts k > 1: 시작점 = 공격 최선점 + attack.last_state.topk의 다른 점(U 오름차순, 중복 제외) 최대 k개, 남은 예산을 남은 시작점 수로
        나눠 차례로; lstats에는 최선 시작점의 통계 + "starts"(시작점별 {U_start, U_best, stop, time_s, evals}) 기록."""
    if local_search:  # 9e §7.2: 뿌리에서만, 하한 전
        o = local_search_config(ls_opts)
        lstats = {"budget_s": budget.timeout_s * attack_frac * float(local_search_frac), "hit": False, "rejected": 0}
        if deadline_cut and budget.remaining() <= 0.0:  # -191 (2): 예산 끝 → 국소 탐색 생략(반례 없음 = 판정 영향 없음)
            lstats["skipped_deadline"] = True
            out["lstats"] = lstats
            return
        if o == LOCAL_SEARCH_OPTS:  # 종전 경로 그대로(비트 동일)
            xl, Ul = _local_search(problem, out["x_best"], lstats["budget_s"], local_search_batch, lstats)
        else:
            import torch

            stall = int(o["stop"][6:]) if o["stop"].startswith("stall:") else None
            accept64 = lambda x: recheck(problem, x)[0]

            def _ls_one(x0, share):
                """시작점 하나: dtype float32/float64는 _local_search 한 번; hybrid는 float32 → (h_underflow·stall이면) 남은 예산 float64."""
                st_i: dict = {}
                if o["dtype"] == "float64":
                    xi, Ui = _local_search(problem, x0, share, local_search_batch, st_i, dtype=torch.float64, stall=stall, accept=accept64)
                    return xi, Ui, st_i
                t_i = time.perf_counter()
                xi, Ui = _local_search(problem, x0, share, local_search_batch, st_i, dtype=torch.float32, stall=stall)
                if o["dtype"] == "hybrid" and Ui > 0 and st_i.get("stop") in ("h_underflow", "stall", "time"):
                    left = share - (time.perf_counter() - t_i)
                    if left > 0.05 * share:  # 남은 예산이 있을 때만 float64 마무리
                        st2: dict = {}
                        x2, U2 = _local_search(problem, xi, left, local_search_batch, st2, dtype=torch.float64, stall=stall, accept=accept64)
                        st_i["phase2"] = {k: st2.get(k) for k in ("U_start", "U_best", "stop", "iters", "evals", "time_s", "recheck_fail")}
                        st_i["phase1_stop"] = st_i["stop"]
                        if U2 < Ui or st2.get("stop") == "found":
                            xi, Ui = x2, U2
                            st_i["U_best"], st_i["stop"] = U2, st2.get("stop")
                        st_i["iters"] = st_i.get("iters", 0) + st2.get("iters", 0)
                        st_i["evals"] = st_i.get("evals", 0) + st2.get("evals", 0)
                        st_i["time_s"] = time.perf_counter() - t_i
                return xi, Ui, st_i

            starts = [out["x_best"]]
            st = getattr(attack, "last_state", None) if attack is not None else None
            for _, xk in sorted(getattr(st, "topk", None) or [], key=lambda e: e[0]):
                if len(starts) >= o["starts"]:
                    break
                xk = np.asarray(xk, dtype=np.float64)
                if not any(s0 is not None and np.array_equal(xk, np.asarray(s0, dtype=np.float64)) for s0 in starts):
                    starts.append(xk)
            t_start = time.perf_counter()
            runs, best = [], None
            for i, x0 in enumerate(starts):
                left = lstats["budget_s"] - (time.perf_counter() - t_start)
                if left <= 0 and i > 0:
                    break
                share = max(0.0, left) / (len(starts) - i)
                xi, Ui, st_i = _ls_one(x0, share)
                runs.append({k: st_i.get(k) for k in ("start", "U_start", "U_best", "stop", "time_s", "evals", "iters", "recheck_fail", "phase2")})
                if best is None or Ui < best[1]:
                    best = (xi, Ui, st_i)
                if Ui <= 0 and st_i.get("stop") == "found":
                    break
            xl, Ul, st_b = best
            lstats.update(st_b)
            lstats["dtype"], lstats["stop_rule"] = o["dtype"], o["stop"]
            if o["starts"] > 1:
                lstats["starts"] = runs
        if out["U_best"] is None or Ul < out["U_best"]:
            out["x_best"], out["U_best"] = xl, Ul
        if Ul <= 0:
            lstats["hit"] = True
            ok, kk, y, _, shallow = _accept_cex(problem, xl, margin)
            if ok:
                out.update(cex=Counterexample(cex_point(problem, xl).astype(np.float64), y, int(kk)), reason="local_search")
            elif not shallow:  # F5: 얕은 반례는 recheck 실패로 세지 않는다
                lstats["rejected"] += 1
        out["lstats"] = lstats


CAND_EXTRA_KINDS = ("rows", "upper")


def cand_extra_config(spec) -> frozenset[str]:
    """후보 확장 종류(순서 9e, HANDOFF-07 §7.1) 정규화: None·""·"none"·빈 집합 → frozenset()(끔, 현행 (i)(ii)(iii)과 비트 동일);
    "rows,upper"·{"rows"} 등 → 종류 집합. 모르는 이름은 ValueError."""
    if spec is None:
        return frozenset()
    if isinstance(spec, str):
        spec = [p.strip() for p in spec.split(",")]
    kinds = frozenset(str(k).strip().lower() for k in spec if str(k).strip()) - {"none"}
    bad = kinds - set(CAND_EXTRA_KINDS)
    if bad:
        raise ValueError(f"cand_extra kinds must be among {CAND_EXTRA_KINDS} (or 'none'), got {sorted(bad)}")
    return kinds


def _new_extra_stats(kinds) -> dict:
    """stats["candidates"]["extra"]: 종류별 evals(평가한 점 수)·le0(U ≤ 0인 점 수, recheck 전)·hits(조각의 최선 후보가 그 종류이고
    U ≤ 0 — recheck로 넘긴 횟수)·skipped·time_s(그 종류의 점을 만드는 시간; upper는 상한 되밀기 포함). upper는 calls(상한 되밀기 수)·
    sure(maxⱼ ūⱼ(x̄ᵢ) ≤ 0인 x̄ᵢ 수 — "반례 확실" 표시일 뿐, 판정은 순전파 + recheck)도. skipped: rows는 A 없음, upper는 상한 없는 추상화."""
    out = {}
    for k in sorted(kinds):
        out[k] = {"evals": 0, "le0": 0, "hits": 0, "skipped": 0, "time_s": 0.0}
        if k == "upper":
            out[k].update({"calls": 0, "sure": 0})
    return out


def _candidates(
    problem: Problem, child, cb, attack, k: int, stats: dict, gen, extra: frozenset = frozenset(), abstraction=None, inter=None, margin=None
):
    """후보점 검사(DECISIONS -69): 하한의 최소점(L을 결정한 행의 꼭짓점 = 중심 − sign(Λ)·반지름)·조각 중심·부모 최선점(자식 상자로 투영)을
    순전파로 평가하고, k > 0이면 최선점에서 공격의 경사 스텝 k번(부모에서 이어받은 점이 있으면 처음부터 재시작하지 않음)을 더한다.
    U ≤ 0인 점은 recheck를 거쳐야만 반례다. 조각의 x_best/U_best를 갱신하고 통과한 반례를 돌려준다.
    extra(순서 9e, 기본 빈 집합 = 위와 비트 동일): "rows" — L을 결정한 행 외의 각 행 i의 꼭짓점 중심 − sign(Aᵢ)·반지름(cb.A 없으면 건너뜀);
    "upper" — abstraction.upper(같은 조각의 상한 되밀기 1회)의 행별 ūᵢ 최소 꼭짓점 x̄ᵢ(R개). 확장 점은 기존 점 **뒤에** 붙여 같은 묶음으로
    순전파한다(argmin 동점이면 기존 점이 이김). 확장 점은 조각 상자 안으로 np.clip. 무작위 점은 없다(-69). stats["extra"]는 extra가
    있을 때 bab이 만든다(_new_extra_stats)."""
    import torch
    from nn_verifier.abstraction.base import get_device, linear_upper_argmin
    from nn_verifier.attack.base import _box_t, objective

    t0 = time.perf_counter()
    box = child.box
    pts = [box.center]
    kinds = ["base"]
    row = None
    if cb is not None and cb.A is not None and cb.L_rows is not None:
        C, d, term = stack_objectives(problem)
        row = decisive_row(cb.L_rows, term)
        if cb.row is not None:  # 13-4 F9b-3: slim_bound 사본 — A는 그 행 하나((1, input_dim))
            if cb.row != row:
                raise RuntimeError(f"slim BoundResult row {cb.row} != decisive row {row}")
            A = np.asarray(cb.A)[0].reshape(-1)
        else:
            A = np.asarray(cb.A)[row].reshape(-1)
        pts.insert(0, box.center - np.sign(A) * box.radius)  # min_{x∈box} Λ·x + c 를 이루는 꼭짓점
        kinds.insert(0, "base")
    if child.x_best is not None:
        pts.append(np.clip(np.asarray(child.x_best, dtype=np.float64), box.lo, box.hi))
        kinds.append("base")
    ext = stats.setdefault("extra", _new_extra_stats(extra)) if extra else None
    if extra and "rows" in extra:
        te = time.perf_counter()
        if row is not None:
            if cb.row is not None:  # bab은 "rows"면 slim_bound(keep_full=True) — 얇은 사본이 오면 버그
                raise RuntimeError("cand_extra 'rows' needs the full A (BoundResult was slimmed)")
            Aall = np.asarray(cb.A).reshape(np.shape(cb.A)[0], -1)
            for i in range(Aall.shape[0]):
                if i != row:
                    pts.append(np.clip(box.center - np.sign(Aall[i]) * box.radius, box.lo, box.hi))
                    kinds.append("rows")
        else:
            ext["rows"]["skipped"] += 1
        ext["rows"]["time_s"] += time.perf_counter() - te
    if extra and "upper" in extra:
        te = time.perf_counter()
        up = getattr(abstraction, "upper", None)
        if up is None:
            ext["upper"]["skipped"] += 1
        else:
            Au, cu = up(problem, child, inter, cb)
            ext["upper"]["calls"] += 1
            xs_u = np.clip(linear_upper_argmin(Au, box), box.lo, box.hi)
            _, _, term = stack_objectives(problem)
            ubar = xs_u @ Au.T + cu[None, :]  # (점 i, 행 j) = ūⱼ(x̄ᵢ)
            mbar = np.min([ubar[:, term == t].max(axis=1) for t in np.unique(term)], axis=0)
            ext["upper"]["sure"] += int((mbar <= 0).sum())
            for x in xs_u:
                pts.append(x)
                kinds.append("upper")
        ext["upper"]["time_s"] += time.perf_counter() - te
    xs = torch.as_tensor(np.stack(pts), dtype=torch.float32, device=get_device())
    with torch.no_grad():
        U, t = objective(problem, xs)
    i = int(torch.argmin(U))
    best_x, best_U, _ = xs[i], float(U[i]), int(t[i])
    stats["checked"] += len(pts)
    if extra:
        Un = U.detach().cpu().numpy()
        kind_arr = np.array(kinds)
        for kk in extra:
            sel = kind_arr == kk
            ext[kk]["evals"] += int(sel.sum())
            ext[kk]["le0"] += int((Un[sel] <= 0).sum())
        if kinds[i] in extra and best_U <= 0:
            ext[kinds[i]]["hits"] += 1
    if k > 0 and attack is not None and best_U > 0:
        la = copy.copy(attack)
        if hasattr(la, "steps"):
            la.steps = int(k)
        la.last_stats = {}
        lo, hi = _box_t(box)
        xb, Ub, tb, _ = la._run_batch(problem, best_x[None].clone(), lo, hi, gen, None)
        stats["steps"] += int(la.last_stats.get("steps", 0))
        if float(Ub[0]) < best_U:
            best_x, best_U, _ = xb[0].detach(), float(Ub[0]), int(tb[0])
    x64 = best_x.cpu().numpy().astype(np.float64)
    child.x_best, child.U_best = x64, best_U
    stats["U_best"] = min(stats["U_best"], best_U)
    stats["time_s"] += time.perf_counter() - t0
    if best_U > 0:
        return None
    stats["hits"] += 1
    ok, kk, y, _, shallow = _accept_cex(problem, x64, margin)
    if not ok:
        if not shallow:  # F5: 얕은 반례는 recheck 실패로 세지 않는다
            stats["rejected"] += 1
        return None
    return Counterexample(cex_point(problem, x64).astype(np.float64), y, int(kk))


# ---------------------------------------------------------------- 뿌리 국소 세밀 탐색 (순서 9e, HANDOFF-07 §7.2)

LOCAL_SEARCH_H0 = 1e-3  # 시작 반경 = 1e-3 × 상자 폭(축별, #8e 척도)


def _local_search(problem: Problem, x0: np.ndarray | None, time_s: float, batch: int, stats: dict, dtype=None, stall: int | None = None, accept=None):
    """뿌리 국소 세밀 탐색: x0(뿌리 표본/공격 최선점; None이면 상자 중심) 주변 좌표 하강. 축별 스텝 h = LOCAL_SEARCH_H0 × 폭(폭 0 축 제외),
    매 반복 모든 활성 축의 x ± hᵢeᵢ(상자로 자름)를 배치 순전파(한 묶음 ≤ batch 점)해 가장 좋은 점으로 이동, 개선이 없으면 h ← h/2(스텝 하한
    없음). 멈춤: U ≤ 0(found) · 시간 time_s(time) · float32에서 모든 시험점이 x와 같아짐(h_underflow). 계산은 float32(공격과 같은 목적 함수).
    시간 검사는 반복 시작과 **배치 사이**(순서 9e 채택 시 안전장치): 한 반복 안에서 상한을 넘으면 남은 배치를 버리고 그때까지 본 점 중
    최선점(현재 x보다 나으면)으로 옮긴 뒤 stop "time" — 시험점 묶음은 배치마다 만들므로(2·d × d 행렬 없음) 입력 차원이 큰 망에서도
    time_s는 상한 + 배치 1회분을 크게 넘지 않는다. 시험점의 값과 배치 구성은 종전(전체 행렬 → project → 잘라 순전파)과 같고, 마지막 배치
    뒤에는 검사하지 않으므로(다음 반복 시작에서 검사) 상한 안에 한 반복이 끝나면 종전과 같은 점열이다.
    반환 (x float64, U). stats를 채운다: evals·iters·U_start·U_best·time_s·stop·start("x_best" | "center").
    16-6(-177; 기본 None/None/None = 종전과 비트 동일): dtype(torch.float64면 x·lo·hi·h·목적 함수를 float64로 — 입력 해상도가 float32
    ulp 아래로 내려가 #16-sb46의 h_underflow를 피함; 반환 x는 float64 점이고 recheck는 그 float32 반올림을 평가함), stall(연속 stall회
    무개선이면 stop "stall"), accept(U ≤ 0인 점에 대해 accept(x)가 False면 found로 치지 않고 stats["recheck_fail"] += 1 뒤 계속 내려감 —
    float64 모드에서 onnxruntime float32 recheck를 그 자리에서 거는 용도).
    DECISIONS -189: batch는 원소 예산(abstraction.base.cap_batch, 최대 활성 크기 기준)으로 상계 — 걸렸을 때만 stats["batch_cap"]
    (시험점 집합은 같고 묶음만 작아짐; 안 걸리면 종전 비트 동일)."""
    import torch
    from nn_verifier.abstraction.base import cap_batch, get_device, graph_max_numel
    from nn_verifier.attack.base import _box_t, objective, project
    from nn_verifier.model.graph import forward_graph

    t0 = time.perf_counter()
    box = problem.input_set
    dt = torch.float32 if dtype is None else dtype
    if dt is torch.float32:
        lo, hi = _box_t(box)
    else:
        dev = get_device()
        lo, hi = torch.as_tensor(box.lo, dtype=dt, device=dev), torch.as_tensor(box.hi, dtype=dt, device=dev)
    stats["start"] = "center" if x0 is None else "x_best"
    x = project(torch.as_tensor(box.center if x0 is None else np.asarray(x0, dtype=np.float64), dtype=dt, device=get_device()).reshape(-1), (lo, hi))
    with torch.no_grad():
        U, _ = objective(problem, x[None])
    Ux = float(U[0])
    evals, iters, stop = 1, 0, "time"
    stats["U_start"] = Ux
    axes = np.flatnonzero(box.hi > box.lo)
    n_ax = len(axes)
    h = torch.as_tensor(LOCAL_SEARCH_H0 * (box.hi - box.lo)[axes], dtype=dt, device=x.device)
    ax_t = torch.as_tensor(axes, dtype=torch.long, device=x.device)
    ax2 = torch.cat([ax_t, ax_t])  # 시험점 k: 축 ax2[k]만 바뀐 x(앞 n_ax개 +h, 뒤 n_ax개 −h)
    lo2, hi2 = lo[ax2], hi[ax2]
    batch = max(1, int(batch))
    b_cap = cap_batch(batch, max(graph_max_numel(problem.graph), graph_max_numel(forward_graph(problem.graph))))  # -189 원소 예산
    if b_cap < batch:  # 걸렸을 때만 키·묶음 변경(안 걸리면 종전 그대로)
        stats["batch_cap"], batch = b_cap, b_cap
    if n_ax == 0:
        stop = "no_axes"
    found = Ux <= 0 and (accept is None or bool(accept(x.cpu().numpy().astype(np.float64))))  # 시작점이 이미 위반이면(종전: 루프 생략)
    if Ux <= 0 and not found:
        stats["recheck_fail"] = stats.get("recheck_fail", 0) + 1
    no_improve = 0
    while n_ax and not found:
        if time.perf_counter() - t0 >= time_s:
            stop = "time"
            break
        if stall is not None and no_improve >= stall:
            stop = "stall"
            break
        iters += 1
        xa = x[ax2]
        vals = torch.maximum(torch.minimum(torch.cat([x[ax_t] + h, x[ax_t] - h]), hi2), lo2)  # = project(x ± hᵢeᵢ)의 바뀐 성분
        if not bool((vals != xa).any()):
            stop = "h_underflow"
            break
        bU, bx, cut = float("inf"), None, False
        with torch.no_grad():
            for s in range(0, 2 * n_ax, batch):  # 시험점 묶음은 배치마다 만든다(2·d × d 행렬을 한 번에 두지 않음)
                k = min(batch, 2 * n_ax - s)
                cb = x[None].repeat(k, 1)
                cb[torch.arange(k, device=x.device), ax2[s : s + k]] = vals[s : s + k]
                Uc, _ = objective(problem, cb)
                evals += int(Uc.shape[0])
                j = int(torch.argmin(Uc))
                if float(Uc[j]) < bU:
                    bU, bx = float(Uc[j]), cb[j].clone()
                if s + k < 2 * n_ax and time.perf_counter() - t0 >= time_s:
                    cut = True  # 배치 사이 시간 검사(안전장치): 남은 배치를 버리고 지금까지의 최선점으로
                    break
        if bU < Ux:
            x, Ux = bx, bU
            no_improve = 0
        else:
            h = h / 2
            no_improve += 1
        if Ux <= 0:
            if accept is None or bool(accept(x.cpu().numpy().astype(np.float64))):
                found = True
            else:  # 16-6: float64로는 ≤ 0인데 onnxruntime float32에서는 위반이 아님 → 계속
                stats["recheck_fail"] = stats.get("recheck_fail", 0) + 1
        if cut and not found:
            stop = "time"
            break
    if found:
        stop = "found"
    stats.update({"evals": evals, "iters": iters, "U_best": Ux, "time_s": time.perf_counter() - t0, "stop": stop})
    return x.cpu().numpy().astype(np.float64), Ux


# ---------------------------------------------------------------- 조각별 부분 재조이기 C (순서 8d, HANDOFF-05 §4)

RETIGHTEN_SCOPES = ("next_layer", "next_layer_cone", "all_above")
RETIGHTEN_DEFAULTS = {"scope": "next_layer_cone", "every_depth": 1, "min_L": None, "chain": 0, "max_rows": None}


def retighten_config(cfg: dict | None) -> dict | None:
    """retighten 설정 정규화: None → None(끔, 현행과 비트 동일). 키 scope ∈ RETIGHTEN_SCOPES(R1 next_layer · R2 next_layer_cone ·
    R3 all_above), every_depth d ≥ 1(F2; 1 = 매 조각 = F1), min_L(F3: 부모 조각의 L > min_L일 때만; None = 조건 없음),
    chain ≥ 0(안정화된 뉴런의 다음 층 영향권을 몇 단계 더), max_rows(조각 하나의 재조이기 행 수 상한 N_max, 행 = 뉴런당 2; None = 없음)."""
    if cfg is None:
        return None
    bad = set(cfg) - set(RETIGHTEN_DEFAULTS)
    if bad:
        raise ValueError(f"unknown retighten keys {sorted(bad)}; allowed {sorted(RETIGHTEN_DEFAULTS)}")
    out = {**RETIGHTEN_DEFAULTS, **cfg}
    if out["scope"] not in RETIGHTEN_SCOPES:
        raise ValueError(f"retighten scope must be one of {RETIGHTEN_SCOPES}, got {out['scope']!r}")
    out["every_depth"], out["chain"] = int(out["every_depth"]), int(out["chain"])
    if out["every_depth"] < 1 or out["chain"] < 0:
        raise ValueError(f"retighten every_depth must be ≥ 1 and chain ≥ 0, got {out}")
    out["min_L"] = None if out["min_L"] is None else float(out["min_L"])
    out["max_rows"] = None if out["max_rows"] is None else int(out["max_rows"])
    return out


def _merge_override(old, idx: np.ndarray, lo: np.ndarray, hi: np.ndarray):
    """(idx, l, u) 얇은 사본 합치기: 같은 색인은 새 값(부모 구간과 교집합해 얻었으므로 ⊆ 옛 값)이 이긴다. 색인 오름차순."""
    if old is None:
        return idx.astype(np.int64), lo.astype(np.float64), hi.astype(np.float64)
    i = np.concatenate([np.asarray(old[0], np.int64), idx])
    l, u = np.concatenate([old[1], lo]), np.concatenate([old[2], hi])
    _, first_rev = np.unique(i[::-1], return_index=True)
    pos = len(i) - 1 - first_rev  # 각 색인의 마지막 등장(= 새 값)
    return i[pos], l[pos], u[pos]


def _rt_stats(cfg: dict | None, stats: dict) -> dict:
    """bab 결과 stats에 붙일 {"retighten": {...통계, config}} — 끈 경우 {}(현행 stats 키 그대로)."""
    return {} if cfg is None else {"retighten": {**stats, "config": cfg}}


def retighten_domain(problem: Problem, child: Domain, inter, cfg: dict, stats: dict, state: dict) -> None:
    """활성 분할로 막 만든 조각 child(마지막 분할 = 층 k의 뉴런 j)에서 위 층 대상 뉴런의 구간을 다시 조여 child.inter_override에 합친다.

    대상(cfg["scope"]): R2 next_layer_cone = receptive_next(j)(j에 가중치 비영 경로로 의존하는 다음 ReLU 입력 원소), R1 next_layer = 그
    다음 ReLU 입력 텐서(들) 전체, R3 all_above = 층 > k의 모든 ReLU 입력. 모두 ∩ 조각 구간에서 불안정(l < 0 < u) ∩ 되밀기 원뿔(state["cone"];
    원뿔 밖 뉴런은 최종 L에 기여하지 않으므로 항상 제외). 조이기 = CrownAbstraction.intermediate(rows=대상) — 뿌리 층별 조이기와 같은
    base.backward 경로(행 2개/뉴런: e_j·z, −e_j·z를 입력까지 되밀어 linear_lower)이고, 시작 구간은 apply_splits(inter_for(child), splits)
    (분할 조건은 잘린 구간으로 들어간다; β 없음), 상자는 box_for(child). dtype·pad·batch는 기준 Inter.stats(뿌리와 같은 규칙, H3-1).
    결과는 조각 구간과 교집합된 것이고 그중 **좁아진 원소만** override에 기록(l > u로 교차한 원소는 기록하지 않고 crossed로 셈 — 빈 조각
    신호지만 float32 여유가 경험값이라 증명에 쓰지 않는다). 연쇄(chain ≥ 1, R3 제외): 이번에 안정(l ≥ 0 또는 u ≤ 0)이 된 뉴런들의
    receptive_next를 다음 대상으로 한 번 더(누적 행 수 ≤ max_rows; 넘치는 행은 층 순서 뒤쪽부터 버리고 skipped_cap에 행 수로 셈).
    건전성: 조각 안의 모든 x에서 분할 조건이 성립하므로 잘린 구간은 조각 안에서 건전하고, 그 구간으로 되민 행도 조각 안에서 건전하다.
    기록(순서 9c, HANDOFF-07 §5.1): 분할 층보다 위(names[k+1:], 원뿔 제한 없음) 조각 구간의 불안정 수를 재조이기 전(부모 구간 + 새 분할)·
    후로 세어 stats["unstable_above_before"/"unstable_above_after"]에 누적한다(덧씌우기는 교집합이라 after ≤ before)."""
    import torch
    from nn_verifier.abstraction.crown import CrownAbstraction, apply_splits
    from nn_verifier.model.graph import receptive_next
    from nn_verifier.prepare import inter_pad

    t0 = time.perf_counter()
    g = problem.graph
    names = relu_inputs(g)
    base = inter_for(child, inter)
    if base is None or not child.splits:
        return
    s = child.splits[-1]
    st = base.stats or {}
    dtype = torch.float64 if st.get("dtype") == "float64" else torch.float32
    pad = float(st.get("pad", inter_pad() if dtype is torch.float32 else 0.0))
    batch = int(st.get("batch", 512))
    sub = dataclasses.replace(problem, input_set=box_for(child, problem))
    cone = state.get("cone")
    tk = names[s.layer]
    want: dict[str, np.ndarray | None]
    if cfg["scope"] == "next_layer_cone":
        want = dict(receptive_next(g, tk, s.neuron))
    elif cfg["scope"] == "next_layer":
        nxt = state.setdefault("next", {})
        if tk not in nxt:
            nxt[tk] = list(receptive_next(g, tk, np.arange(int(np.prod(g.shapes[tk])))))
        want = {t: None for t in nxt[tk]}
    else:
        want = {t: None for t in names[s.layer + 1 :]}
    above = names[s.layer + 1 :]  # 9c: 분할 층보다 위(출력 쪽) ReLU 입력 텐서들
    stats["unstable_above_before"] = stats.get("unstable_above_before", 0) + _count_unstable(
        apply_splits(inter_for(child, inter), g, child.splits), above
    )
    left = float("inf") if cfg["max_rows"] is None else float(cfg["max_rows"])
    rounds = 1 + (cfg["chain"] if cfg["scope"] != "all_above" else 0)
    for _ in range(rounds):
        if not want:
            break
        piece = apply_splits(inter_for(child, inter), g, child.splits)
        rows: dict[str, np.ndarray] = {}
        for t in names:  # 층 순서(아래 층을 먼저 조여 위 층 되밀기가 쓰게)
            if t not in want or (cone is not None and t not in cone):
                continue
            l, u = piece.bounds[t]
            sel = ((l < 0) & (u > 0)).ravel()
            if cone is not None:
                sel = sel & cone[t].ravel()
            if want[t] is not None:
                m = np.zeros(sel.size, dtype=bool)
                m[want[t]] = True
                sel = sel & m
            idx = np.flatnonzero(sel)
            if 2 * len(idx) > left:
                keep = int(left // 2)
                stats["skipped_cap"] += 2 * (len(idx) - keep)
                idx = idx[:keep]
            if len(idx):
                rows[t] = idx
                left -= 2 * len(idx)
        if not rows:
            break
        with torch.no_grad():
            ni = CrownAbstraction().intermediate(sub, piece, None, batch, skip_layer0=False, dtype=dtype, pad=pad, rows=rows)
        stats["rows"] += 2 * sum(len(i) for i in rows.values())
        ov = dict(child.inter_override or {})
        stab: dict[str, np.ndarray] = {}
        changed = False
        for t, idx in rows.items():
            lp, up = (a.reshape(-1)[idx] for a in piece.bounds[t])
            ln, un = (a.reshape(-1)[idx] for a in ni.bounds[t])
            ok = ln <= un
            stats["crossed"] += int((~ok).sum())
            better = ok & ((ln > lp) | (un < up))
            if not better.any():
                continue
            j, lj, uj = idx[better], ln[better], un[better]
            stats["improved"] += int(len(j))
            ov[t] = _merge_override(ov.get(t), j, lj, uj)
            changed = True
            sj = j[(lj >= 0) | (uj <= 0)]
            if len(sj):
                stab[t] = sj
        if changed:
            child.inter_override = ov  # 새 dict로 바꿔 끼움(제자리 수정 금지 → inter_cache 무효화)
        stats["stabilized"] += int(sum(len(v) for v in stab.values()))
        want = {}
        for t, sj in stab.items():  # 연쇄: 안정이 된 뉴런의 다음 영향권
            for t2, i2 in receptive_next(g, t, sj).items():
                want[t2] = np.union1d(want[t2], i2) if t2 in want else i2
    stats["unstable_above_after"] = stats.get("unstable_above_after", 0) + _count_unstable(
        apply_splits(inter_for(child, inter), g, child.splits), above
    )  # override는 l = max, u = min → after ≤ before
    stats["calls"] += 1
    stats["time_s"] += time.perf_counter() - t0


def _count_unstable(piece, names) -> int:
    """조각 구간 piece에서 텐서들 names의 불안정(l < 0 < u) 원소 수."""
    n = 0
    for t in names:
        l, u = piece.bounds[t]
        n += int(np.count_nonzero((l < 0) & (u > 0)))
    return n


# ---------------------------------------------------------------- 열린 조각 기록 (순서 9b, HANDOFF-07 §4)

WIDTH_LIST_MAX_DIM = 256  # 입력 차원이 이보다 크면 항목의 차원별 width_norm 리스트는 None(요약 max/min/mean만) — result.json 크기 보호


def _quart(v) -> dict | None:
    """최소/사분위/최대 {min, q1, median, q3, max}(값이 없으면 None)."""
    if len(v) == 0:
        return None
    q = np.quantile(np.asarray(v, dtype=np.float64), [0.0, 0.25, 0.5, 0.75, 1.0])
    return {"min": float(q[0]), "q1": float(q[1]), "median": float(q[2]), "q3": float(q[3]), "max": float(q[4])}


def _open_domain_info(problem: Problem, d: Domain, inter, names: list[str], root_w: np.ndarray) -> dict:
    """열린 조각 하나의 기록: 정규화 폭(조각 상자 폭 / 뿌리 상자 폭, 뿌리 폭 0 차원은 0 — min·mean은 뿌리 폭 > 0 차원만)·
    층별 불안정 수(조각 구간 = apply_splits(inter_for(d, inter), g, d.splits); 분할한 뉴런은 잘린 구간이라 안정으로 셈)."""
    from nn_verifier.abstraction.crown import apply_splits

    box = box_for(d, problem)
    pos = root_w > 0
    wn = np.where(pos, (box.hi - box.lo) / np.where(pos, root_w, 1.0), 0.0)
    wp = wn[pos]
    base = inter_for(d, inter)
    ubl = None
    if base is not None:
        piece = apply_splits(base, problem.graph, d.splits)
        ubl = {k: _count_unstable(piece, [t]) for k, t in enumerate(names)}
    return {
        "id": None if (d.depth > 0 and d.id == 0) else int(d.id),  # id None = 예산이 끝나 하한 없이 큐에 들어간 자식(L = 부모 L)
        "depth": int(d.depth),
        "L": float(d.L),
        "n_input_splits": len(d.input_splits),
        "n_act_splits": len(d.splits),
        "width_norm": [float(x) for x in wn] if wn.size <= WIDTH_LIST_MAX_DIM else None,
        "width_norm_max": float(wn.max()) if wn.size else None,
        "width_norm_min": float(wp.min()) if wp.size else None,
        "width_norm_mean": float(wp.mean()) if wp.size else None,
        "unstable_by_layer": ubl,
        "unstable_total": None if ubl is None else int(sum(ubl.values())),
    }


def _open_record(problem: Problem, bank: list, inter, n: int, extra: list | None = None) -> dict:
    """순서 9b(기록 전용): 큐 bank(+ extra, 예: 분할 후보가 없어 멈춘 조각)에 남은 열린 조각 중 L 상위 n개(L 내림차순, 같으면 id 오름차순)를
    {"open_domains": [...], "open_summary": {...}}로. 요약은 큐 전체(count, L 최소/중앙/최대, unstable_total·width_norm_max·depth 분위).
    n ≤ 0이거나 열린 조각이 없으면 {}. 예외는 삼키고 {"open_summary": {"record_error": ...}}(판정 불변)."""
    if n <= 0:
        return {}
    t0 = time.perf_counter()
    try:
        doms = [item[2] for item in bank] + list(extra or [])
        if not doms:
            return {}
        names = relu_inputs(problem.graph)
        root_w = problem.input_set.hi - problem.input_set.lo
        infos = [_open_domain_info(problem, d, inter, names, root_w) for d in doms]
        order = sorted(range(len(infos)), key=lambda i: (-infos[i]["L"], infos[i]["id"] if infos[i]["id"] is not None else -1))
        top = [infos[i] for i in order[: int(n)]]
        Ls = [x["L"] for x in infos]
        ut = [x["unstable_total"] for x in infos if x["unstable_total"] is not None]
        summ = {
            "count": len(infos),
            "recorded": len(top),
            "L_min": float(np.min(Ls)),
            "L_median": float(np.median(Ls)),
            "L_max": float(np.max(Ls)),
            "unstable_total": _quart(ut),
            "width_norm_max": _quart([x["width_norm_max"] for x in infos if x["width_norm_max"] is not None]),
            "depth": _quart([x["depth"] for x in infos]),
            "record_s": time.perf_counter() - t0,
        }
        return {"open_domains": top, "open_summary": summ}
    except Exception as e:  # 기록이 판정을 바꾸지 않게
        return {"open_summary": {"record_error": repr(e)}}


def _score_summary(cands) -> dict[int, dict] | None:
    """순서 9a: ActivationSplit.scores 목록 [(점수, layer, neuron)] → {layer: {unstable, max, median, zeros}}(층 = relu_inputs 순서
    0부터, -61). unstable = 그 층의 후보(불안정·미분할·Λ 있음) 수, zeros = 점수가 정확히 0인 후보 수. cands가 None이면 None."""
    if cands is None:
        return None
    by: dict[int, list[float]] = {}
    for sc, layer, _ in cands:
        by.setdefault(int(layer), []).append(float(sc))
    return {
        k: {"unstable": len(v), "max": float(np.max(v)), "median": float(np.median(v)), "zeros": int(sum(1 for x in v if x == 0.0))}
        for k, v in sorted(by.items())
    }


LEAF_STATS_KEYS = ("calls", "applicable", "proved", "falsified", "rejected", "timeouts", "undecided")


def _leaf_stats_new() -> dict:
    """stats["leaf"] 초기값. unstable_hist = 호출(applicable 검사) 기준 불안정 수 구간별 횟수, unstable_hist_proved = 그중 잎이 **증명한
    조각** 기준(순서 9-C F13, DECISIONS -89 (b): "잎이 이기는 불안정 구간"을 호출 분포가 아니라 증명 분포로 읽기 위해)."""
    return {**{k: 0 for k in LEAF_STATS_KEYS}, "time_s": 0.0, "unstable_hist": {}, "unstable_hist_proved": {}}


def _lf_stats(leaf, lstats: dict) -> dict:
    """bab 결과 stats에 붙일 {"leaf": {...}} — leaf가 None이면 {}(현행 stats 키 그대로)."""
    return {} if leaf is None else {"leaf": lstats}


def _leaf_step(problem: Problem, leaf, dom: Domain, br, inter, lstats: dict, budget: Budget, margin=None):
    """잎 훅 한 번(순서 9d): applicable(dom, br) → bound(problem, dom, inter, time_s=min(leaf.time_s, 남은 예산)) → 판정.
    반환 (kind, extra): kind = None(적용 안 됨: 불안정 수 초과·지원 밖 그래프) | "timeout"(시간 상한·None 결과 — 통상 경로) |
    "falsified"(x_star가 recheck(허용오차 0) 통과, extra = Counterexample) | "rejected"(x_star가 recheck 실패 — 조각은 열어 둔다) |
    "proved"(lb.exact and lb.L > leaf.leaf_eps, extra = 잎 L — Z3 기본은 +inf) | "undecided"(그 밖 — 열어 둔다). 통계는 lstats에 누적."""
    from nn_verifier.leaf.common import hist_key

    t0 = time.perf_counter()
    try:
        lstats["calls"] += 1
        ok = leaf.applicable(dom, br)
        n = getattr(leaf, "last_unstable", None)
        hk = hist_key(int(n)) if n is not None else None
        if hk is not None:
            lstats["unstable_hist"][hk] = lstats["unstable_hist"].get(hk, 0) + 1
        if not ok:
            return None, None
        lstats["applicable"] += 1
        limit = budget.remaining()
        if getattr(leaf, "time_s", None) is not None:
            limit = min(limit, float(leaf.time_s))
        if limit <= 0:
            lstats["timeouts"] += 1
            return "timeout", None
        lb = leaf.bound(problem, dom, inter, time_s=limit)
        if lb is None:
            lstats["timeouts"] += 1
            return "timeout", None
        if lb.x_star is not None:
            ok, k, y, _, _ = _accept_cex(problem, lb.x_star, margin)  # F5: 얕은 잎 반례는 "rejected"(조각을 열어 둠)
            if ok:
                lstats["falsified"] += 1
                return "falsified", Counterexample(cex_point(problem, lb.x_star).astype(np.float64), y, int(k))
            lstats["rejected"] += 1
            return "rejected", None
        if lb.exact and lb.L > leaf.leaf_eps:
            lstats["proved"] += 1
            if hk is not None:  # F13: 증명 조각 기준 분포(-89 (b))
                lstats["unstable_hist_proved"][hk] = lstats["unstable_hist_proved"].get(hk, 0) + 1
            return "proved", float(lb.L)
        lstats["undecided"] += 1
        return "undecided", None
    finally:
        lstats["time_s"] += time.perf_counter() - t0


def bab(
    problem: Problem,
    search,
    split,
    abstraction,
    leaf,
    attack,
    budget: Budget,
    inter,
    init_tree=None,
    store=None,
    attack_frac: float = ROOT_ATTACK_FRAC,
    child_attack_s: float = 0.05,
    child_attack_frac: float = 0.02,
    child_patience: int = 1,
    child_mode: str = "candidates",
    child_steps: int = 0,
    retighten: dict | None = None,
    split_stats: bool = True,
    cand_extra: set[str] | str | None = None,
    local_search: bool = False,
    local_search_frac: float = 0.05,
    local_search_batch: int = 512,
    dump_open: int = 0,
    root_pre: dict | None = None,
    sat_margin: float = 0.0,
    sat_margin_scaled: bool = False,
    batch_k: int = 1,
    attack_stage1_frac: float = 0.0,
    deadline_cut: bool = True,
    _ms: dict | None = None,
    attack_stage1_min_steps: int = 0,
    _pre_out: dict | None = None,
    local_search_opts: dict | None = None,
) -> BabResult:
    """05 §2 루프. inter는 prepare가 만든 뿌리 중간 구간(활성 분할 조각은 이것을 자르기만 하고, 입력 분할 자식은 자기 Inter를 가짐 — base.inter_for).
    뿌리 공격 예산 = timeout × attack_frac(patience 20, 표본 시작점), 하위 조각 = min(child_attack_s, 남은 시간 × child_attack_frac)에
    patience child_patience, 표본 없음(뿌리와 같은 상자) — DECISIONS -50 채택(-55), 기본값 0.05 s·patience 1은 -56·-59 확정(순서 7a, H4-2).
    child_mode(순서 8b′, DECISIONS -69): "candidates"(기본) = 하위 조각에서 경사 공격 대신 후보점 검사(하한 꼭짓점·중심·부모 최선점) + 경사
    스텝 child_steps회; "attack" = 이전 방식(조각마다 독립 재시작 공격, 위 예산). 뿌리 공격은 두 방식이 같다.
    retighten(순서 8d): None이면 현행. dict면 retighten_config 규칙으로 — 활성 분할 자식이고 깊이 % every_depth == 0이고 (min_L이 있으면)
    부모 L > min_L일 때 그 자식의 하한 계산 직전에 retighten_domain. 통계는 stats["retighten"]{calls, rows, time_s, stabilized,
    skipped_cap, improved, crossed, config}(분할을 시작한 뒤의 모든 반환 경로; 끄면 키 없음).
    split_stats(순서 9a, 기록 전용): True면 stats["split"]에 layer_hist {층: 활성 분할 자식 수}(단위는 activation_splits와 같음 — 분할
    한 번이 자식 둘; 입력 분할은 세지 않고 input_splits에 있음)와 root_scores(깊이 0 조각의 첫 분할에서 split.last_scores를 층별로 묶은
    _score_summary; 뿌리가 입력 분할이거나 split에 last_scores가 없으면 None)를 더한다. 점수는 다시 계산하지 않는다. False면 두 키 없음.
    기록 중 예외는 삼키고 stats["split"]["record_error"]에 남긴다(판정 불변).
    cand_extra(순서 9e, HANDOFF-07 §7.1): None·"none" = 현행 (i)(ii)(iii)과 비트 동일. {"rows","upper"}의 부분집합이면 child_mode=
    "candidates"의 후보점에 행별 꼭짓점·상한 선형 함수 최소점을 더한다(_candidates) — 통계는 attack.candidates.extra(켰을 때만 키).
    local_search(순서 9e, §7.2): True면 뿌리 공격이 반례 없이 끝난 뒤(하한 전) 공격 최선점(없으면 상자 중심) 주변 좌표 하강
    (_local_search; 시간 상한 = timeout × attack_frac × local_search_frac, 배치 local_search_batch). U ≤ 0이면 recheck 통과 시에만
    FALSIFIED(reason "local_search"). 개선된 점은 뿌리 x_best(후보점 씨앗)가 된다. 하위 조각에서는 하지 않는다. 통계 stats["local_search"]
    {evals, iters, U_start, U_best, time_s, hit, rejected, stop, start, budget_s}; False면 키 없음(현행과 비트 동일).
    split.layers(순서 9c, ActivationSplit(layers=…))가 있으면 stats["split"]["layer_fallback"] = 지정 층에 후보가 없어 전체 후보로 후퇴한
    분할 횟수(split.last_fallback을 셈); layers가 없으면 키 없음. 재조이기가 켜져 있으면 stats["retighten"]에 unstable_above_before/after
    (retighten_domain 참고).
    dump_open(순서 9b, 기록 전용): > 0이면 분할을 시작한 뒤 열린 조각이 남은 반환 경로(timeout·max_domains·no_split_candidates·하위 조각
    falsified)에서 BabResult.open = _open_record(큐 + 멈춘 조각, L 상위 dump_open개). 0이면 {}(종전과 비트 동일).
    leaf(순서 9d): None이면 현행과 비트 동일(stats에 "leaf" 키 없음). 있으면 bind(problem, inter) 뒤 (1) 뿌리 하한 L ≤ 0일 때 분할 전에
    한 번(사양 예 1: toy 뿌리에서 한 번으로 끝남 — 증명이면 VERIFIED "root_leaf"), (2) 하위 조각마다 후보점 검사 뒤 _leaf_step.
    잎 반례는 recheck 통과 시에만 FALSIFIED "leaf"; 실패(rejected)·미결(undecided)·시간 상한(timeout)은 조각을 통상 경로(분할)로
    돌린다. 증명된 조각은 tree status "leaf_proved"(node["leaf_L"] = 잎 L; node["L"]은 추상화 L 그대로), 잎 반례 조각은
    "leaf_falsified", 잎이 적용됐지만 열어 둔 조각은 node["leaf"] = kind. stats["leaf"]{calls,
    applicable, proved, falsified, rejected, timeouts, undecided, time_s, unstable_hist, unstable_hist_proved(F13: 증명 조각 기준)}.
    root_pre(순서 9-C F4): verify(attack_first=True)가 prepare 앞에 root_falsify로 미리 돌린 뿌리 falsification 결과(+ "astats"·"cstats").
    None이면 여기서 뿌리 하한 직전에 root_falsify를 부른다(종전 순서, 비트 동일).
    sat_margin·sat_margin_scaled(순서 9-C F5, 대회 모드 제안): δ > 0이면 반례 판정 네 곳(뿌리 공격·국소 탐색·하위 조각 후보점/공격·잎)이
    _accept_cex로 m ≤ −δ_eff인 점만 FALSIFIED로 받고, 얕은 점은 기록만 하고 탐색을 계속한다. 끝까지 깊은 반례가 없으면 VERIFIED·TIMEOUT·
    UNKNOWN 모두 UNKNOWN "shallow_counterexample"(_margin_result; verified도 주장하지 않는 이유는 그 docstring). 기록은 root_pre["shallow"]
    (verify가 만든 것)를 이어받고, stats["sat_margin"]·BabResult.shallow에 남는다. δ = 0(기본)이면 종전과 비트 동일(키 없음).
    batch_k(순서 10-2, HANDOFF-10 §2.3, H10-1): 한 번의 abstraction.bound_batch에 넣는 자식 조각 수 K. 큐에서 부모를 꺼내 자식을 "대기 목록"에
    모으되 대기 목록이 K개 미만일 때만 다음 부모를 꺼내고, 대기 목록 앞에서 K개(또는 남은 만큼)를 한 배치로 하한을 구한 뒤 종전 순서대로
    처리한다(후보점 → 잎 → push). K = 1이면 부모 하나의 자식을 하나씩 — 종전과 같은 호출 순서(비트 동일, test_batch_k1_identical). K > 1이면
    자식이 큐에 들어가는 시점이 달라져 탐색 순서·트리가 달라질 수 있다(설계상; 판정·L_root·건전성은 같다). 시간 예산은 배치 앞에서만 본다
    (마지막 배치가 timeout을 조금 넘길 수 있음 — stats.batch.overshoot_s = 넘긴 시간; max_domains는 배치 크기를 남은 수로 잘라 넘기지 않는다). 하위 조각 공격(child_mode="attack")·재조이기·subsumed 검사는
    배치 전에 조각별로, 후보점·잎은 배치 뒤에 조각별로(종전 순서 유지). stats["batch"] = {k, batches, mean_fill, oom_halvings,
    overshoot_s}(K = 1이어도 키는 둔다 — 시간 키 외 비트 동일 비교에서 제외하지 않도록 k·batches·mean_fill만 결정적). CUDA
    OutOfMemoryError가 나면 K를 반으로 줄여 같은 배치를 다시 돈다(H10-6; 조각 1개에서 나면 그대로 올린다; 재시도는 except 밖에서 — 13-4 F9b-2,
    bound_many 참고). 최종 float64 평가를 OOM으로 명목 chunk보다 더 쪼갠 배치가 있으면 stats.batch.opt_final_split_batches
    (그 수; 없으면 키 없음 — CrownAbstraction.bound_batch 참고; F9b-4 (a)부터 chunk 평가 자체는 기본 경로라 세지 않음).
    deadline(13-4 F9b-4 (b)): 추상화가 supports_deadline이면 뿌리 bound와 모든 bound_batch(반감 재시도 포함)에 deadline = budget.deadline()을
    넘긴다 — α·β 반복이 예산 끝에서 멈추고 최선 α·β로 최종 평가(건전). 멈춘 배치 수 stats.batch.deadline_hits(> 0일 때만 키), 뿌리가 멈췄으면
    payload.bound.opt_deadline_hit = True·opt_iters_done(그때만 키). 예산 안이면 종전과 비트 동일.
    deadline_cut(F9b-5 스위치, DECISIONS -149; 기본 True = 위 deadline 전달): False면 bound·bound_batch에 deadline을 넘기지 않아 α·β 반복·최종
    평가·OOM 조각이 끝까지 돈다(F9b-3 동작; 마지막 배치만큼 예산을 넘김 — 개발 실행에서 옛 동작·overshoot 전후 비교용). supports_deadline이
    없는 추상화에는 영향 없음. True이면 추가로(18-4, DECISIONS -191 (2), 추상화 종류와 무관): 뿌리 bound 직전에 예산이 끝났으면 bound를
    부르지 않고 BabResult(TIMEOUT, "timeout", tree = 뿌리 "open"·L None, stats {domains, max_depth 0, attack, [local_search], [leaf], queue 1,
    deadline {"root_bound_skipped": True}}, bound {}) — 정상 timeout과 달리 split·batch·retighten 키와 bound의 L_root·L_last 등이 없다.
    attack 2단계·뿌리 국소 탐색도 남은 예산 0이면 생략(root_stage2·_root_local_search 참고). False면 이 셋 모두 종전.
    F9b-5 D1·D3(DECISIONS -144): bound_batch가 최종 평가 도중 deadline으로 남긴 미평가 자리(None)·OOM 반감 재귀에서 예산 끝으로 부르지 않은 조각(None)은
    L 기록·후보점·잎·분할 없이 열린 채(트리 node "open"·L None, budget.domains 세지 않음) search.push로 큐에 넣고, 그 배치의 (4)단계 뒤 루프를
    끝낸다 — 큐가 비지 않으므로 VERIFIED가 아니다(TIMEOUT/UNKNOWN). 수 = stats.batch.final_eval_skipped(발생 시에만 키).
    attack_stage1_frac(순서 13-2, HANDOFF-13 §2.2): 0(기본)이면 종전과 같은 호출·결과. > 0이면 뿌리 공격을 둘로 — 1단계(root_falsify,
    예산 timeout × attack_frac × frac)에서 반례가 없으면 뿌리 하한을 먼저 구하고, L > 0이면 VERIFIED "root_bound"(2단계·국소 탐색 생략,
    stats.attack.skipped_stage2 = True), L ≤ 0이면 root_stage2(1단계 AttackState를 이어 남은 예산 동안 → recheck → 국소 탐색) — 반례면
    FALSIFIED("attack"·"local_search"; bound·tree에 뿌리 L이 남음), 아니면 그 최선점을 뿌리 씨앗으로 종전 흐름(잎 → 분할). root_pre에
    "stage2"가 있으면(verify attack_first 경로) 같은 처리를 여기서 한다. 반례 판정은 두 단계 모두 _accept_cex(F5 margin 포함).
    attack_stage1_min_steps(순서 18-4, DECISIONS -191 (1); 기본 0 = 종전): root_falsify로 그대로 — 1단계 하한 N 경사 스텝(root_falsify 참고).
    SLIM_BOUND(모듈 스위치, 순서 13-4 F9b-3, 기본 True): 배치 하한 직후 자식 BoundResult를 slim_bound(cb, decisive_row(L_rows, term))로 바꾼다
    — 이후 후보점(A의 L 결정 행)·잎(br 안 읽음)·br_of 보관 → split.children(Λ의 L 결정 행·α·β)이 모두 같은 숫자를 읽는다(비트 동일).
    cand_extra에 "rows"가 있으면(A 전체 행이 필요) 얇게 하지 않는다. 뿌리 br는 바꾸지 않는다.
    BOUND_ROWS(모듈 스위치, 13-4 F9b-3 (b), 기본 "decisive"): 위 조건에서 추상화가 supports_rows면 bound_batch(rows="decisive")로 부른다
    (배치 안 K × (R행) numpy 사본 제거; 결과는 rows="all" + slim_bound와 같은 숫자). "all"이면 (a)만(bound_batch는 전체 행).
    _ms는 내부용(바깥 호출이 기록 객체를 넘겨 자신을 다시 부른다 — 모든 반환 경로를 _margin_result 한 곳에서 고치기 위해).
    _pre_out(HANDOFF-16 16-2 (c′), 내부용): dict를 주면 뿌리 falsification 결과(root_pre; "root_pre")와 F5 기록 객체("ms"), BaB 조각 후보점의
    전역 최선점("cand_best" {x, U, domain, depth}; -173)을 넣어 준다 —
    verify가 VERIFIED 직전 반례 우선 recheck(_candidate_result)에 쓴다. None이면 아무것도 쓰지 않는다(종전 호출 그대로)."""
    if sat_margin and _ms is None:  # F5: 기록 객체를 정하고 자신을 다시 불러 모든 반환을 한 곳에서 판정
        args = dict(locals())
        args["_ms"] = (root_pre or {}).get("shallow") or _new_margin_stats(sat_margin, sat_margin_scaled)
        return _margin_result(bab(**args), args["_ms"])
    ms = _ms
    if child_mode not in ("attack", "candidates"):
        raise ValueError(f"child_mode must be 'attack' or 'candidates', got {child_mode!r}")
    extra = cand_extra_config(cand_extra)
    rt = retighten_config(retighten)
    rstats = {
        "calls": 0,
        "rows": 0,
        "time_s": 0.0,
        "stabilized": 0,
        "skipped_cap": 0,
        "improved": 0,
        "crossed": 0,
        "unstable_above_before": 0,
        "unstable_above_after": 0,
    }
    rstate = {"cone": cone_mask(problem.graph, stack_objectives(problem)[0])} if rt is not None else {}
    if root_pre is None:
        astats, cstats = _new_attack_stats(attack, child_attack_s, child_attack_frac, child_patience, child_mode, child_steps, extra)
    else:
        astats, cstats = root_pre["astats"], root_pre["cstats"]
    lfstats = _leaf_stats_new()
    if leaf is not None and hasattr(leaf, "bind"):
        leaf.bind(problem, inter)
    tree: list[dict] = []
    root = Domain(problem.input_set, [], depth=0, id=0)
    tree.append({"id": 0, "parent": None, "splits": [], "L": None, "status": "open", "children": []})

    # 뿌리: ②③ falsification 묶음(공격 → 국소 탐색; root_falsify) → ④ 추상화. attack_first면 verify가 조이기 전에 미리 돌려 root_pre로 준다.
    if root_pre is None:
        root_pre = root_falsify(
            problem,
            attack,
            budget,
            attack_frac,
            astats,
            local_search,
            local_search_frac,
            local_search_batch,
            margin=ms,
            attack_stage1_frac=attack_stage1_frac,
            ls_opts=local_search_opts,
            attack_stage1_min_steps=attack_stage1_min_steps,
            deadline_cut=deadline_cut,
        )
    cand_best: dict = {
        "x": None,
        "U": float("inf"),
        "domain": None,
        "depth": None,
    }  # 16-2 (c′, -173): BaB 조각 후보점의 전역 최선(기록·recheck용, 판정 불변)
    if _pre_out is not None:  # 16-2 (c′): verify의 후보점 recheck용(root_stage2는 같은 dict를 제자리에서 고침)
        _pre_out["root_pre"], _pre_out["ms"], _pre_out["cand_best"] = root_pre, ms, cand_best
    lstats = root_pre["lstats"]
    ls_stats = {} if lstats is None else {"local_search": lstats}
    if root_pre["cex"] is not None:
        cex = root_pre["cex"]
        return BabResult(
            Status.FALSIFIED,
            root_pre["reason"],
            cex.x,
            cex,
            tree,
            {"domains": 1, "max_depth": 0, "attack": astats, **ls_stats, **_lf_stats(leaf, lfstats)},
        )
    if root_pre["x_best"] is not None:
        root.x_best, root.U_best = root_pre["x_best"], root_pre["U_best"]
    if deadline_cut and budget.timed_out:  # -191 (2): 뿌리 하한 전에 예산 끝(공격·조이기가 다 씀) → bound를 부르지 않고 TIMEOUT(증명 없음)
        if root_pre.get("stage2"):  # 13-2: 2단계(뿌리 하한 뒤 차례)도 예산이 없어 돌지 않음 — 그때만 키
            astats["stage2_skipped_deadline"] = True
        stats = {
            "domains": budget.domains,
            "max_depth": 0,
            "attack": astats,
            **ls_stats,
            **_lf_stats(leaf, lfstats),
            "queue": 1,
            "deadline": {"root_bound_skipped": True},
        }
        return BabResult(Status.TIMEOUT, "timeout", None, None, tree, stats, {}, {})
    t_root = time.perf_counter()
    dl_kw = (
        {"deadline": budget.deadline()} if deadline_cut and getattr(abstraction, "supports_deadline", False) else {}
    )  # 13-4 F9b-4 (b); deadline_cut=False면 안 넘김(F9b-3 동작)
    br = abstraction.bound(problem, root, inter, **dl_kw)
    root_bound_s = time.perf_counter() - t_root  # 8h: 뿌리 하한(α 반복 포함) 시간
    root.L, root.alpha, root.beta = float(br.L), br.alpha, br.beta
    tree[0]["L"] = root.L
    budget.domains += 1
    bound = {
        "L_root": root.L,
        "L_rows_root": [float(v) for v in np.asarray(br.L_rows).ravel()],
        "root_bound_s": root_bound_s,
        "alpha_history_root": [float(v) for v in getattr(abstraction, "last_history", [])],
    }
    if opt_dtype_name(abstraction) != "float64":  # 13-1 F9b: float32 탐색일 때만 키(기본 float64면 payload 불변)
        bound.update(
            opt_dtype=opt_dtype_name(abstraction),
            opt_final_s=float(getattr(abstraction, "last_opt_final_s", 0.0)),
            opt_final_splits=int(getattr(abstraction, "last_opt_final_splits", 1)),
        )  # 13-4 F9b-2: 1 = 쪼개지 않음
    if dl_kw and getattr(abstraction, "last_opt_deadline_hit", False):  # 13-4 F9b-4 (b): 뿌리 α·β 반복이 예산 끝에서 멈춤(그때만 키)
        bound.update(opt_deadline_hit=True, opt_iters_done=int(getattr(abstraction, "last_opt_iters_done", 0)))
    if br.L > 0:
        tree[0]["status"] = "proved"
        if root_pre.get("stage2"):  # 13-2: 뿌리 하한이 증명 — attack 2단계·국소 탐색 생략
            astats["skipped_stage2"] = True
        return BabResult(
            Status.VERIFIED,
            "root_bound",
            None,
            None,
            tree,
            {"domains": 1, "max_depth": 0, "attack": astats, **ls_stats, **_lf_stats(leaf, lfstats)},
            bound,
        )
    if root_pre.get("stage2"):  # 13-2: L ≤ 0 → attack 2단계(resume) → (옵션) 국소 탐색 → 종전 흐름
        root_stage2(
            problem,
            attack,
            budget,
            attack_frac,
            astats,
            root_pre,
            local_search,
            local_search_frac,
            local_search_batch,
            margin=ms,
            ls_opts=local_search_opts,
            deadline_cut=deadline_cut,
        )
        lstats = root_pre["lstats"]
        ls_stats = {} if lstats is None else {"local_search": lstats}
        if root_pre["cex"] is not None:  # 뿌리 공격 FALSIFIED와 같은 꼴 + 뿌리 L(tree·bound)
            cex = root_pre["cex"]
            return BabResult(
                Status.FALSIFIED,
                root_pre["reason"],
                cex.x,
                cex,
                tree,
                {"domains": 1, "max_depth": 0, "attack": astats, **ls_stats, **_lf_stats(leaf, lfstats)},
                bound,
            )
        if root_pre["x_best"] is not None:
            root.x_best, root.U_best = root_pre["x_best"], root_pre["U_best"]
    if leaf is not None:  # 9d: 뿌리에서도 잎 한 번(사양 예 1) — 적용 조건은 하위 조각과 같다
        kind, cex = _leaf_step(problem, leaf, root, br, inter, lfstats, budget, margin=ms)
        if kind == "falsified":
            tree[0]["status"] = "leaf_falsified"
            return BabResult(
                Status.FALSIFIED, "leaf", cex.x, cex, tree, {"domains": 1, "max_depth": 0, "attack": astats, **ls_stats, "leaf": lfstats}, bound
            )
        if kind == "proved":
            tree[0]["status"], tree[0]["leaf_L"] = "leaf_proved", cex
            return BabResult(
                Status.VERIFIED, "root_leaf", None, None, tree, {"domains": 1, "max_depth": 0, "attack": astats, **ls_stats, "leaf": lfstats}, bound
            )
        if kind is not None:
            tree[0]["leaf"] = kind
    tree[0]["status"] = "split"

    child_attack = None
    if attack is not None and child_mode == "attack":
        child_attack = copy.copy(attack)
        child_attack.restarts = 1  # 하위 조각에서는 재시작 1회(05 §10.2-5)
        child_attack.samples = 0  # 표본은 뿌리에서만(-54); 시작점은 조각 상자 안(입력 분할이면 자식 상자)
    import torch

    cgen = torch.Generator().manual_seed(int(getattr(attack, "seed", 0) or 0))  # 후보점 경사 스텝용(APGD는 난수를 쓰지 않음)
    bank = search.new(init_tree.leaves() if init_tree is not None else root)
    br_of = {0: br}
    term_all = stack_objectives(problem)[2]  # 13-4 F9b-3: slim_bound 행 선택용(decisive_row)
    keep_full = "rows" in extra  # cand_extra "rows"만 A 전체 행을 읽는다(_candidates)
    rows_kw = (
        SLIM_BOUND
        and not keep_full
        and BOUND_ROWS == "decisive"  # 13-4 F9b-3 (b): bound_batch가 L 결정 행만 만든다
        and getattr(abstraction, "supports_rows", False)
    )
    # 19-2d(-204): 입력 분할 축 점수 "sum"은 전 목적 행 Σ_r |A_r|가 필요 — 얇은 사본에 합 벡터 (input_dim,) 하나만 남긴다(그 밖은 종전 호출 그대로).
    want_sum = getattr(split, "score", None) == "sum"
    if want_sum and rows_kw and not getattr(abstraction, "supports_coef_sum", False):
        rows_kw = False  # 전체 행을 받아 slim_bound(abs_sum=True)가 합을 남김
    max_depth, last_L = 0, root.L
    sstats = {"rule": getattr(split, "name", None), "input_splits": 0, "activation_splits": 0, "max_input_depth": 0}
    if split_stats:  # 9a: 기록 전용 키
        sstats["layer_hist"], sstats["root_scores"] = {}, None
    root_scored = not split_stats
    layer_filter = getattr(split, "layers", None) is not None  # 9c: 층 필터가 있을 때만 layer_fallback 키
    if layer_filter:
        sstats["layer_fallback"] = 0
    opened = (lambda extra=None: _open_record(problem, bank, inter, dump_open, extra)) if dump_open > 0 else (lambda extra=None: {})
    batch_k = max(1, int(batch_k or 1))
    bstats = {"k": batch_k, "batches": 0, "mean_fill": 0.0, "oom_halvings": 0, "overshoot_s": 0.0}
    fill_sum = 0

    def finish_stats(extra=None):
        if bstats["batches"]:
            bstats["mean_fill"] = fill_sum / bstats["batches"]
        bstats["overshoot_s"] = max(0.0, budget.elapsed() - budget.timeout_s) if budget.timed_out else 0.0
        return {
            "domains": budget.domains,
            "max_depth": max_depth,
            "attack": astats,
            "split": sstats,
            "batch": bstats,
            **_rt_stats(rt, rstats),
            **ls_stats,
            **_lf_stats(leaf, lfstats),
        }

    def bound_many(children):
        """자식 K개의 하한(10-2): bound_batch; CUDA OOM이면 K를 반으로 줄여 다시(H10-6).
        반감 재시도는 except 블록 **밖**에서 한다(13-4 F9b-2, DECISIONS -130): except 안에서는 처리 중인 예외(sys.exc_info)의 traceback이
        실패한 bound_batch 프레임(α·Λ·autograd 그래프)을 붙잡아 empty_cache()가 못 비운다 — 그래서 except에서는 판단(조각 1개면 다시 올림)만
        하고 예외를 이름에 묶지 않으며, 블록을 나온 뒤 release_device_memory()(gc.collect + empty_cache)를 부르고 K/2 조각으로 다시 부른다.
        조각 폭은 그 수준에서 고정(step)한다 — 종전 코드는 안쪽 재귀가 nonlocal batch_k를 더 줄이면 바깥 루프가 range(…, 옛 K)로 돌면서
        children[i:i + 새 K]만 잘라 조각을 빠뜨렸다(중첩 반감 때만; zip(batch, cbs)가 빠진 자식을 트리·큐에서 조용히 지움 → 건전성 위험).
        다시 올리는 조건은 조각 1개일 때만(종전: batch_k == 1도) — 중첩 반감으로 batch_k가 이미 1이어도 바깥 형제 구간(조각 2개 이상)은 더 쪼갠다.
        OOM이 없으면 bound_batch 한 번 그대로(종전과 같은 호출·결과).
        13-4 F9b-3 (b): 얇은 보관을 쓰고(SLIM_BOUND, cand_extra "rows" 없음) BOUND_ROWS == "decisive"이며 추상화가 supports_rows면
        bound_batch(…, rows="decisive")로 L 결정 행만 받는다(반감 재시도도 같은 호출) — 아래 slim_bound는 row가 이미 있으면 그대로 돌려주므로
        보관 결과는 rows="all" + slim_bound와 같은 숫자다. 그 밖(ibp·zono·lirpa 등)은 종전 호출.
        F9b-5: 반환 목록에 None(하한 미평가)이 섞일 수 있다 — D1 bound_batch 최종 평가 deadline, D3 반감 재귀에서 둘째 이후 조각을 부르기 전
        budget.timed_out이면 남은 조각 전부 None(첫 조각은 항상 부름). 길이는 항상 len(children). None 처리·통계는 배치 루프에서."""
        nonlocal batch_k
        try:
            kw = dict(dl_kw)  # 13-4 F9b-4 (b): deadline(supports_deadline일 때만)
            if rows_kw:
                kw["rows"] = "decisive"
                if want_sum:
                    kw["coef_sum"] = True
            res = abstraction.bound_batch(problem, DomainBatch(children), inter, **kw)
        except torch.OutOfMemoryError:
            if len(children) == 1:
                raise
        else:
            # 13-4 F9b-2·F9b-4 (a): 최종 float64 평가를 OOM으로 명목 chunk보다 더 쪼갠 배치 수(있을 때만 키; chunk 자체는 기본 경로)
            if getattr(abstraction, "last_opt_final_splits", 1) > getattr(abstraction, "last_opt_final_chunks", 1):
                bstats["opt_final_split_batches"] = bstats.get("opt_final_split_batches", 0) + 1
            if dl_kw and getattr(abstraction, "last_opt_deadline_hit", False):  # 13-4 F9b-4 (b): α·β 반복이 deadline에서 멈춘 배치 수
                bstats["deadline_hits"] = bstats.get("deadline_hits", 0) + 1
            return res
        # 여기 오면 OOM이고 조각 2개 이상 — 예외는 위 블록을 나오며 풀렸다(이름에 묶지 않음)
        batch_k = max(1, min(batch_k, len(children)) // 2)  # 설정 K를 반으로(덜 찬 마지막 배치면 그 크기 기준)
        bstats["oom_halvings"] += 1
        bstats["k_effective"] = batch_k
        release_device_memory()
        step = batch_k  # 이 수준의 조각 폭 고정: 안쪽 재귀가 batch_k를 더 줄여도 조각을 건너뛰지 않게
        out = []
        for i in range(0, len(children), step):
            if i > 0 and budget.timed_out:  # F9b-5 D3: 예산 끝 → 남은 조각은 미평가(None, 열린 조각으로)
                out.extend([None] * (len(children) - i))
                break
            out.extend(bound_many(children[i : i + step]))
        if len(out) != len(children):  # zip(batch, cbs)가 조각을 조용히 빠뜨리지 않게(건전성)
            raise RuntimeError(f"bound_many: {len(out)} bounds for {len(children)} domains")
        return out

    pending: list[Domain] = []  # 하한을 아직 구하지 않은 자식(큐 순서대로)
    while (bank or pending) and budget.ok():
        # (1) 대기 목록이 K개 미만이면 부모를 꺼내 자식을 만든다(K = 1: 부모 하나의 자식 둘을 하나씩 처리하고 나서야 다음 부모)
        while len(pending) < batch_k and bank:
            d = search.pop(bank)
            kids = split.children(d, br_of.pop(d.id, br), problem, inter)
            if layer_filter and kids:
                sstats["layer_fallback"] += int(bool(getattr(split, "last_fallback", False)))
            if not root_scored and d.depth == 0:  # 9a: 뿌리 첫 분할의 점수 분포(children이 남긴 목록 재사용)
                root_scored = True
                try:
                    is_in = bool(kids) and len(kids[0].input_splits) > len(d.input_splits)
                    sstats["root_scores"] = None if is_in else _score_summary(getattr(split, "last_scores", None))
                except Exception as e:  # 기록이 판정을 바꾸지 않게
                    sstats["root_scores"], sstats["record_error"] = None, repr(e)
            if not kids:  # 분할할 불안정 뉴런(또는 폭 > 0 축)이 없는데 L ≤ 0 → 정밀도 한계
                tree[d.id]["status"] = "stuck"
                return BabResult(Status.UNKNOWN, "no_split_candidates", None, None, tree, finish_stats(), bound, opened([d]))
            for child in kids:
                child._parent = d  # (2)에서 트리 등록·재조이기 문턱이 부모를 본다(처리 뒤 지움)
                pending.append(child)
        if not pending:
            break
        # (2) 배치 앞 단계(조각별, 종전 순서): 예산 → subsumed → 하위 조각 공격 → 재조이기
        batch: list[Domain] = []
        k_now = min(batch_k, max(1, budget.max_domains - budget.domains))  # max_domains를 K − 1만큼 넘기지 않게
        while pending and len(batch) < k_now:
            if not budget.ok():
                break
            child = pending.pop(0)
            d = child._parent
            del child._parent
            # 트리 등록·분할 통계는 예산 검사를 지난 자식만(종전: 예산이 끝나 push만 한 자식은 트리에 없다 — K = 1 비트 동일)
            child.id = len(tree)
            is_input = len(child.input_splits) > len(d.input_splits)
            node = {
                "id": child.id,
                "parent": d.id,
                "splits": [(s.layer, s.neuron, s.sign) for s in child.splits],
                "L": None,
                "status": "open",
                "children": [],
            }
            if child.input_splits:  # 입력 분할 조각만 상자를 기록(R-15 호환, HANDOFF-05 §2.1)
                node["input_splits"] = [(int(a), float(lo), float(hi)) for a, lo, hi in child.input_splits]
                node["box"] = [child.box.lo.tolist(), child.box.hi.tolist()]
            tree.append(node)
            tree[d.id]["children"].append(child.id)
            max_depth = max(max_depth, child.depth)
            sstats["input_splits" if is_input else "activation_splits"] += 1
            if split_stats and not is_input:  # 9a: 층별 활성 분할 수(새 분할 = child.splits[-1])
                try:
                    if len(child.splits) > len(d.splits):
                        lk = int(child.splits[-1].layer)
                        sstats["layer_hist"][lk] = sstats["layer_hist"].get(lk, 0) + 1
                except Exception as e:
                    sstats["record_error"] = repr(e)
            sstats["max_input_depth"] = max(sstats["max_input_depth"], len(child.input_splits))
            if store is not None and store.subsumed(child):
                tree[child.id]["status"] = "subsumed"
                continue
            if child_mode == "attack":  # 이전 방식: 공격 → 하한
                cex = _attack_once(
                    problem,
                    child_attack,
                    child,
                    min(child_attack_s, budget.remaining() * child_attack_frac),
                    astats,
                    patience=child_patience,
                    margin=ms,
                )
                if cex is not None:
                    tree[child.id]["status"] = "falsified"
                    return BabResult(Status.FALSIFIED, "attack", cex.x, cex, tree, finish_stats(), bound, opened())
                cb_ = getattr(child_attack, "best", None)  # -173: 하위 조각 공격의 최선점도 전역 후보로
                if cb_ is not None and float(cb_.U) < cand_best["U"]:
                    cand_best.update(x=np.asarray(cb_.x, dtype=np.float64), U=float(cb_.U), domain=child.id, depth=child.depth)
            if (
                rt is not None
                and not is_input
                and child.splits
                and child.depth % rt["every_depth"] == 0
                and (rt["min_L"] is None or d.L > rt["min_L"])
            ):  # 8d: F1/F2(깊이)·F3(부모 L 문턱)
                retighten_domain(problem, child, inter, rt, rstats, rstate)
            batch.append(child)
        if not batch:
            if budget.ok():  # 전부 subsumed → 다음 부모로
                continue
            for child in pending:  # 예산이 끝나 꺼내지 못함 → 남은 자식은 큐로(종전: push 뒤 break)
                del child._parent
                search.push(bank, child)
            pending = []
            break
        # (3) 배치 하한
        cbs = bound_many(batch)
        skipped = [child for child, cb in zip(batch, cbs) if cb is None]  # F9b-5 D1·D3: 하한 미평가(deadline·예산 끝) 자식
        if SLIM_BOUND and not keep_full:  # 13-4 F9b-3: 소비자가 읽기 전에 L 결정 행만 남긴 사본으로(전체 배열은 여기서 놓음)
            cbs = [
                slim_bound(cb, decisive_row(cb.L_rows, term_all), abs_sum=want_sum) if cb is not None and cb.L_rows is not None else cb for cb in cbs
            ]
        bstats["batches"] += 1
        fill_sum += len(batch)
        for child, cb in zip(batch, cbs):  # 배치 전체의 L을 먼저 적는다(도중 반환해도 트리에 남게)
            if cb is None:
                continue
            child.L, child.alpha, child.beta = float(cb.L), cb.alpha, cb.beta
            tree[child.id]["L"] = child.L
        if skipped:  # F9b-5: L 없이 열린 채 큐로(트리 node는 등록됨 — "open"·L None 그대로;
            bstats["final_eval_skipped"] = bstats.get("final_eval_skipped", 0) + len(
                skipped
            )  # budget.domains 세지 않음). (4)가 도중 반환해도 큐에 있게 여기서
            for child in skipped:
                search.push(bank, child)
        # (4) 배치 뒤 단계(조각별, 종전 순서): 증명 → 후보점 → 잎 → push
        for child, cb in zip(batch, cbs):
            if cb is None:  # F9b-5: 위에서 열린 채 큐에 넣음
                continue
            budget.domains += 1
            last_L = child.L
            if cb.L > 0:
                tree[child.id]["status"] = "proved"
                if store is not None:
                    store.add(problem.id, child.box, child.splits)
                continue
            if child_mode == "candidates":  # -69: 하한 → 하한이 지목한 후보점 검사(+ 경사 k스텝)
                cex = _candidates(problem, child, cb, attack, child_steps, cstats, cgen, extra, abstraction, inter, margin=ms)
                if cex is not None:
                    tree[child.id]["status"] = "falsified"
                    return BabResult(Status.FALSIFIED, "candidate", cex.x, cex, tree, finish_stats(), bound, opened())
                if child.x_best is not None and child.U_best < cand_best["U"]:  # -173: 조각 후보점의 전역 최선(값·점) 추적
                    cand_best.update(x=np.asarray(child.x_best, dtype=np.float64), U=float(child.U_best), domain=child.id, depth=child.depth)
            if leaf is not None:  # 9d: 잎 정확 판정(반례는 recheck, 증명은 exact and L > leaf_eps)
                kind, cx = _leaf_step(problem, leaf, child, cb, inter, lfstats, budget, margin=ms)
                if kind == "falsified":
                    tree[child.id]["status"] = "leaf_falsified"
                    return BabResult(Status.FALSIFIED, "leaf", cx.x, cx, tree, finish_stats(), bound, opened())
                if kind == "proved":
                    tree[child.id]["status"], tree[child.id]["leaf_L"] = "leaf_proved", cx
                    if store is not None:
                        store.add(problem.id, child.box, child.splits)
                    continue
                if kind is not None:  # rejected·undecided·timeout → 열어 두고 통상 경로(분할)
                    tree[child.id]["leaf"] = kind
            tree[child.id]["status"] = "split"
            br_of[child.id] = cb
            search.push(bank, child, cb)
        if skipped:
            # F9b-5: 미평가 자식이 있으면 deadline이 지난 것이라 구성상 budget.timed_out이고 루프 조건으로도 끝나지만, Budget.deadline을 예산과
            # 다르게 바꾼 경우(시험의 monkeypatch 등)에도 열린 조각을 다시 꺼내 분할하지 않도록 여기서 끝낸다(뒤 코드가 열린 조각을 센다).
            break
    for child in pending:  # 예산이 끝났는데 하한 전인 자식 → 큐로(열린 조각으로 센다)
        del child._parent
        search.push(bank, child)
    stats = {**finish_stats(), "queue": len(bank)}
    if bstats.get("final_eval_skipped") and not bank:  # F9b-5: 미평가(열린) 조각은 큐에 남아 있어야 함 — VERIFIED 금지(건전성)
        raise RuntimeError("bab: final_eval_skipped domains missing from the queue")
    bound["L_last"] = last_L
    if bank:
        bound["L_min_open"] = float(min(item[0] for item in bank))
    if not bank:
        return BabResult(Status.VERIFIED, "bab_exhausted", None, None, tree, stats, bound)
    return BabResult(Status.TIMEOUT if budget.timed_out else Status.UNKNOWN, budget.reason, None, None, tree, stats, bound, opened())


def opt_dtype_name(abstraction) -> str:
    """하한 α·β 탐색 산술 이름(순서 13-1 F9b): abstraction.opt_dtype(없으면 float64 — ibp·zono·lirpa) → "float64" | "float32"."""
    import torch

    return str(getattr(abstraction, "opt_dtype", torch.float64)).replace("torch.", "")


def leaf_arithmetic_note(leaf) -> str:
    """scope.arithmetic 덧붙임 문구(순서 9d, 개발 규칙 §2-5)."""
    name = getattr(leaf, "name", None)
    if name == "z3":
        return (
            "leaf z3: exact rationals over float32 weights (stable/unstable split and If from float32 intermediate bounds); "
            "leaf counterexamples rechecked in float32 (onnxruntime)"
        )
    if name == "milp":
        return (
            f"leaf milp ({getattr(leaf, 'backend', '?')}): float64 solver with tolerances, big-M from float32 intermediate "
            f"bounds; proof only if dual bound > leaf_eps={getattr(leaf, 'leaf_eps', None):g}; counterexamples rechecked"
        )
    return f"leaf {name}"


def _cex_strict_payload(problem: Problem) -> dict:
    """제안 -212: strict 반례가 예외 좌표(상자 안에 float32가 없어 float32 동일 비교로 통과한 좌표)를 지나면
    {"cex_strict_exception_coords": 그 수} — 공식 검사에서 허용오차 등급이 될 수 있는 반례를 벤치마크별로 세기 위한 기록. 그 밖에는 {}."""
    if getattr(problem, "cex_input", "legacy") != "strict":
        return {}
    from nn_verifier.result import strict_exception_coords

    n = strict_exception_coords(problem.input_set)
    return {"cex_strict_exception_coords": n} if n else {}


ATTACK_ONLY_PATIENCE = 10**9  # H-14 14-3: attack-only 모드의 공격은 patience로 멈추지 않는다(마감까지)
# 15-5(DECISIONS -158 (3)): attack-only 결과 scope에서 빼는 키 — bound 전파·BaB·하위 조각·잎 설정이라 이 모드에서 쓰이지 않는다.
ATTACK_ONLY_SCOPE_DROP = (
    "abstraction",
    "inter",
    "inter_dtype",
    "cone",
    "zono",
    "inter_layers",
    "alpha_iters",
    "alpha_child_iters",
    "beta_iters",
    "split",
    "split_rule",
    "child_mode",
    "child_steps",
    "child_attack",
    "max_domains",
    "split_fallback",
    "split_input_dim",
    "engine",
    "retighten",
    "inter_alpha",
    "inter_alpha_child",
    "inter_alpha_child_ignored",
    "cand_extra",
    "local_search",
    "split_layers",
    "split_layers_ignored",
    "opt_dtype",
    "batch_k",
    "attack_first",
    "attack_stage1_frac",
    "attack_stage1_min_steps",
    "deadline_cut",
    "dump_open",
    "leaf",
    "input_axis",
    "input_axis_ignored",
)
ATTACK_ONLY_ARITHMETIC = "model float32; attack-only (no bound propagation); counterexample recheck onnxruntime float32; no directed rounding"


def softmax_logit_surrogate(problem: Problem) -> Problem | None:
    """HANDOFF-14 14-3 ⑤(traffic_signs 캘리브레이션 교훈): 출력 노드가 Softmax이고 모든 위반 항의 모든 행이 "두 성분, 같은 크기, 부호 반대,
    d = 0"(y_j − y_c ≥ 0 꼴의 argmax 명세)이면, softmax 입력 z로 바꾼 같은 명세의 Problem을 돌려준다 — y_j ≥ y_c ⇔ z_j ≥ z_c(softmax는
    y_j/y_c = e^{z_j − z_c})라 **위반 집합이 정확히 같다**. 공격이 포화된 확률(one-hot → 기울기 0, 여유 1.0 고정) 대신 logit 여유를 따라
    내려가게 하는 장치이며, 반례 판정(recheck)은 원 ONNX(onnxruntime 확률 출력)로 원 명세를 검사하므로 건전성과 무관하다.
    조건이 하나라도 어긋나면 None(원 Problem 그대로). 출력 Softmax가 아니거나 축이 마지막 축이 아니면 None."""
    import dataclasses

    g = problem.graph
    out = g.nodes.get(g.output_name)
    if out is None or out.op != "Softmax":
        return None
    shp = tuple(g.shapes.get(g.output_name, ()))
    ax = int(out.params.get("axis", -1))
    if len(shp) < 2 or ax not in (-1, len(shp) - 1) or any(d != 1 for d in shp[1:-1]):
        return None
    for obj in problem.objectives:
        C, d = np.asarray(obj.C), np.asarray(obj.d)
        if np.any(d != 0):
            return None
        for row in C:
            nz = np.flatnonzero(row)
            if len(nz) != 2 or row[nz[0]] != -row[nz[1]] or row[nz[0]] == 0:
                return None
    z = out.inputs[0]
    if tuple(g.shapes.get(z, ())) != shp:
        return None
    src = g.source  # HANDOFF-18 18-1: 재작성 그래프면 원 그래프(공격 forward)의 출력도 같은 z로(z는 원 텐서 이름 — 재작성 마지막 노드가 이름 유지)
    src = None if src is None else dataclasses.replace(src, output_name=z)
    return dataclasses.replace(problem, graph=dataclasses.replace(g, output_name=z, source=src))


def attack_cfg_scope(problem: Problem, attack) -> dict:
    """HANDOFF-15 15-1 공격 설정의 scope 키 — 기본값이 아닌 것만: attack_ste(graph.ste의 정규 문자열), attack_step(AdamStep의
    'adam:<lr_frac>,<decay>'), attack_init('vertex'), attack_lattice(15-3, 켰을 때 정규 문자열 'frac,k,pix'). 전부 기본이면 {}(종전 scope와
    같음; scope["attack"]은 종전처럼 공격 이름)."""
    out = {}
    ste = getattr(problem.graph, "ste", None)
    if ste is not None:
        out["attack_ste"] = ste.spec
    if attack is not None and getattr(attack, "step_spec", "apgd") != "apgd":
        out["attack_step"] = attack.step_spec
    if attack is not None and getattr(attack, "init", "sample") != "sample":
        out["attack_init"] = attack.init
    if attack is not None and getattr(attack, "lattice", None) is not None:
        from nn_verifier.attack.lattice import lattice_spec

        out["attack_lattice"] = lattice_spec(attack.lattice)
    return out


def attack_only(
    problem: Problem,
    attack,
    budget: "Budget",
    scope: dict,
    t0: float,
    fo,
    ms=None,
    child_attack_s: float = 0.0,
    child_attack_frac: float = 0.0,
    child_patience: int = 1,
    child_mode: str = "candidates",
    child_steps: int = 0,
    cand_extra=None,
) -> Result:
    """HANDOFF-14 14-3 C — attack-only 모드(DECISIONS -151): 그래프에 forward 전용 op(support.FORWARD_ONLY_OPS: Sign·Softmax·MaxPool·
    Upsample, H-18 18-1′ LeakyRelu·Pow·Resize)가 있어 완화(abstraction)가 없을 때의 흐름 = 뿌리 공격(예산 = timeout **전체**, patience 20, 표본 시작점; 2단계 없음) →
    후보 → recheck(_accept_cex, onnxruntime) → FALSIFIED("attack") / 아니면 UNKNOWN("no_abstraction").
    tightening·bound·BaB·국소 탐색·잎은 부르지 않는다. **VERIFIED는 절대 내지 않는다**(개발 규칙 §2-1; 위반 항이 없는 명세도 UNKNOWN —
    증명 능력이 없는 모드라 "자명하게 성립"도 주장하지 않는다). scope["mode"] = "attack_only", scope["forward_only_ops"] = 그 op 목록,
    payload["forward_only_ops"]도 같은 목록(§2.3). 공격 통계는 bab의 stats["attack"]과 같은 꼴(astats), stats["inter"] = skipped.
    scope 정리(15-5, DECISIONS -158 (3); 기록 전용 — 공격 계산·판정 불변): verify가 만든 scope에서 ATTACK_ONLY_SCOPE_DROP 키(abstraction·
    inter·inter_dtype·cone·zono·inter_layers·alpha_iters·alpha_child_iters·beta_iters·split·split_rule·child_mode·child_steps·
    child_attack·max_domains·split_fallback·split_input_dim·engine·retighten·inter_alpha·inter_alpha_child·inter_alpha_child_ignored·
    cand_extra·local_search·split_layers·split_layers_ignored·opt_dtype·batch_k·attack_first·attack_stage1_frac·deadline_cut·
    dump_open·leaf)를 제자리에서 빼고, arithmetic을 ATTACK_ONLY_ARITHMETIC(+ cuda면 "; tf32 off, cudnn benchmark off (cuda)")로 바꾼다.
    남는 키: arithmetic·attack·samples·timeout_s·(attack_ste·attack_step·attack_init·attack_lattice·attack_cfg·sat_margin — 있을 때)·
    mode·forward_only_ops·attack_surrogate."""
    from nn_verifier.abstraction.base import cuda_arithmetic_note

    for k in ATTACK_ONLY_SCOPE_DROP:
        scope.pop(k, None)
    cuda_note = cuda_arithmetic_note()
    scope["arithmetic"] = ATTACK_ONLY_ARITHMETIC + ("; " + cuda_note if cuda_note else "")
    scope["mode"] = "attack_only"
    scope["forward_only_ops"] = list(fo.ops)
    astats, _ = _new_attack_stats(
        attack, child_attack_s, child_attack_frac, child_patience, child_mode, int(child_steps), cand_extra_config(cand_extra)
    )
    cex = None
    sur = softmax_logit_surrogate(problem)  # 출력 Softmax + argmax 명세면 logit 여유로 공격(위반 집합 동일)
    scope["attack_surrogate"] = "softmax_logits" if sur is not None else None
    if attack is not None and problem.objectives:
        # patience 없음(ATTACK_ONLY_PATIENCE): 이 모드는 조이기·BaB에 쓸 시간이 없으므로 마감까지 재시작을 잇는다(캘리브레이션 1·2차: patience 20이
        # 15~46 s에 멈춰 300 s 중 대부분을 버림 — Sign 망은 logit이 정수라 개선이 드물다).
        cex, _ = _attack_leg(sur if sur is not None else problem, attack, None, budget.timeout_s, astats, patience=ATTACK_ONLY_PATIENCE, margin=ms)
    stats = {"domains": 0, "max_depth": 0, "attack": astats, "time_s": time.perf_counter() - t0, "inter": {"method": None, "skipped": "attack_only"}}
    payload = {
        "bound": {},
        "stats": stats,
        "attack": astats,
        "forward_only_ops": list(fo.ops),
        "unsupported": {"op": fo.op, "node": fo.node, "detail": fo.detail},
    }
    if ms is not None:
        stats.update(_margin_stats(ms))
        if ms["point"] is not None:
            payload["shallow_counterexample"] = ms["point"]
    if cex is not None:
        payload["counterexample"] = cex.to_dict()
        payload.update(_cex_strict_payload(problem))  # 제안 -212: strict·예외 좌표 있을 때만 키
        return Result(Status.FALSIFIED, "attack", payload, scope, collect_env(), time.perf_counter() - t0)
    return Result(Status.UNKNOWN, "no_abstraction", payload, scope, collect_env(), time.perf_counter() - t0)


def verify(
    problem: Problem,
    search=None,
    split=None,
    abstraction=None,
    leaf=None,
    attack=None,
    budget: Budget | None = None,
    init_tree=None,
    store=None,
    inter: str = "crown",
    cone: bool = True,
    batch: int = 512,
    inter_dtype: str = "float32",
    child_attack_s: float = 0.05,
    child_attack_frac: float = 0.02,
    child_patience: int = 1,
    inter_layers: set[int] | None = None,
    child_mode: str = "candidates",
    child_steps: int = 0,
    zono_fold: bool = True,
    zono_chunk: int = 1024,
    zono_crown_layers: set[int] | None = None,
    retighten: dict | None = None,
    device: str | None = "cpu",
    attack_first: bool = True,
    split_stats: bool = True,
    cand_extra: set[str] | str | None = None,
    local_search: bool = False,
    local_search_frac: float = 0.05,
    dump_open: int = 0,
    split_layers: set[int] | None = None,
    local_search_opts: dict | None = None,
    sat_margin: float = 0.0,
    sat_margin_scaled: bool = False,
    inter_alpha_iters: int = 0,
    inter_alpha_lr: float = 0.1,
    inter_alpha_granularity: str = "target",
    inter_alpha_layers: set[int] | None = None,
    inter_alpha_child_iters: int = 0,
    inter_alpha_child_min_L: float = -1.0,
    inter_alpha_child_max_depth: int = 8,
    batch_k: int | None = None,
    attack_stage1_frac: float = 0.0,
    deadline_cut: bool = True,
    attack_cfg_spec: str | None = None,
    options=None,
    attack_stage1_min_steps: int = 0,
    input_axis: str = "width",
    cex_input: str = "legacy",
    ort_search: dict | None = None,
) -> Result:
    """05 §2: prepare(지원 검사·중간 구간) → 뿌리 공격·추상화 → BaB. 결과에 payload(bound·stats·attack·counterexample)·scope·env.
    ort_search(HANDOFF-21 21-2, DECISIONS -242 · -243): None 또는 {"mode": "off"}(기본) = 종전과 비트 동일(보관·탐색·난수·키 없음).
    {"mode": "rejected" | "always", "n", "frac"(, "seed" — 없으면 attack.seed)}면 VERIFIED 직전(_candidate_result 뒤) onnxruntime float32
    후보 탐색(_ort_search_result, attack.ort_search) — verified → falsified("ort_search", recheck 통과 때만)로만 바뀐다.
    scope["ort_search"] = {mode, n, frac}, stats["ort_search"](켰을 때만 키).
    batch_k(순서 10-2, H10-1): 자식 조각 배치 크기 K. None(기본)이면 장치가 cpu면 1(종전과 비트 동일), cuda면 BATCH_K_CUDA(64 — 10-5 K sweep 뒤
    K*로 조정). scope["batch_k"]에 기록. bab 참고.
    inter_dtype: inter="crown" 조이기 산술(H3-1) — scope.arithmetic에 그대로 적는다.
    opt_dtype(순서 13-1 F9b): abstraction.opt_dtype(CrownAbstraction 인자; 없으면 float64)를 scope["opt_dtype"]에 항상 적고, float32면
    scope.arithmetic에 "; opt=float32, final=float64"를, payload["bound"]에 opt_dtype·opt_final_s(뿌리 최종 평가 시간)·opt_final_splits(뿌리 최종
    평가의 부분 평가 수, 13-4 F9b-2 — 뿌리는 K = 1이라 항상 1)를 더한다(float64면 셋 다 없음).
    inter_alpha_iters·inter_alpha_lr·inter_alpha_granularity·inter_alpha_layers(순서 9-α-1, F10-α): 뿌리 prepare의 층별 CROWN 조이기 안
    α 최적화(prepare 참고). 0(기본) = 종전과 비트 동일, scope["inter_alpha"] = None; 켜면 {"iters", "lr", "granularity", "layers"}.
    입력 분할 자식 prepare(split.prepare_kw)에는 넘기지 않음 — 자식 α는 아래 inter_alpha_child_*로만.
    inter_alpha_child_iters·inter_alpha_child_min_L·inter_alpha_child_max_depth(순서 9-α-2b, F11, HANDOFF-09 §2.4):
    - 0(기본) = 종전과 비트 동일, scope["inter_alpha_child"] = None, stats.inter에 alpha_child 키 없음.
    - 켜면 InputBisect.child_alpha — 부모 L > min_L 그리고 자식 깊이 ≤ max_depth인 자식의 prepare만 α iters회.
    - lr·granularity·layers는 뿌리 inter_alpha_lr·inter_alpha_granularity·inter_alpha_layers 값을 그대로 씀(뿌리 iters 0이어도).
    - scope["inter_alpha_child"] = {"iters", "min_L", "max_depth"}; 활성 분할이면 무시하고 scope["inter_alpha_child_ignored"] = True.
    - payload stats.inter = {**뿌리 Inter.stats, "alpha_child": {calls, skipped, time_s}}(새 dict, Inter.stats는 그대로).
    split: 객체(ActivationSplit·InputBisect) 또는 문자열 "activation"|"input"|"auto"(HANDOFF-05 §2.1; auto = 입력 차원 ≤ 16이면 input).
    InputBisect의 자식 prepare 인자(inter·cone·batch·inter_dtype·inter_layers·zono_fold·zono_chunk·abstraction)는 여기서 채운다.
    zono_fold·zono_chunk·zono_crown_layers: inter="zono"(순서 8c)의 fold·생성자 조각 크기·혼합 CROWN 층 — prepare로 그대로 넘긴다.
    retighten: 조각별 부분 재조이기 설정(순서 8d, bab·retighten_config 참고) — None이면 현행과 비트 동일; scope["retighten"]에 정규화 값.
    device(순서 8f, HANDOFF-05 §6.1): "cpu"(기본) | "cuda" | "cuda:N" — 시작할 때 abstraction.base.set_device로 모듈 장치를 정한다(None이면
    지금 장치 그대로). CUDA가 없으면 예외 대신 Result(ERROR, reason="no_cuda"); 이름이 틀리면 ValueError. 장치 이름은 env.device.
    split_stats(순서 9a): payload stats.split의 layer_hist·root_scores 기록(기록 전용, 끄면 두 키 없음 — bab 참고).
    local_search_opts(16-6, -177·-178): {"dtype": float32|float64, "stop": time|stall:<k>, "starts": k} — bab/_root_local_search 참고;
    None·기본값은 종전과 비트 동일, 기본이 아닌 키만 scope["local_search"]에 더함(local_search가 켜져 있을 때만 의미).
    cand_extra·local_search·local_search_frac(순서 9e): bab 참고 — 기본(None·False)은 현행과 비트 동일. scope["cand_extra"](정렬 목록,
    끄면 []), scope["local_search"](끄면 None, 켜면 {"frac", "h0"}). 국소 탐색 배치 = batch.
    dump_open(순서 9b): > 0이면 열린 조각이 남은 반환에서 payload["open_domains"](L 상위 N개)·payload["open_summary"](큐 전체 요약) —
    기록 전용, 0(기본)이면 키 없음(bab·_open_record 참고).
    split_layers(순서 9c): 활성 분할 후보를 이 층들(relu_inputs 순서 0부터, -61)로만 거른다(점수 불변, 후보 없으면 전체로 후퇴 —
    stats.split.layer_fallback). split이 문자열·None이면 resolve_split에 넘기고, ActivationSplit 객체면 그 layers를 덮어쓴다. 입력 분할이면
    무시하고 scope["split_layers_ignored"]에 요청값을 적는다. scope["split_layers"] = 실제 적용된 층(없으면 None).
    split 문자열 해석(HANDOFF-14 14-1): resolve_split(규칙, effective_input_dim(상자) = 폭 > 0인 차원 수, graph=problem.graph) — auto에서
    선언 ≠ 실질 차원이면 scope["split_input_dim"] = {declared, effective}; ReLU 0개 망의 activation은 입력 분할로 바뀌고
    scope["split_fallback"] = "no_relu"(두 키 모두 그때만 — ReLU 망·모든 폭 > 0이면 scope 불변).
    leaf(순서 9d): None | Z3Leaf | MilpLeaf(nn_verifier.leaf) — 지원 검사(prepare의 check_support)에 함께 들어가고, scope["leaf"] = 설정,
    scope["arithmetic"]에 잎 산술 문구를 덧붙인다(끄면 둘 다 현행 그대로). 훅은 bab 참고.
    attack_first(순서 9-C F4, 리포트 박스 2-10, 기본 True): 뿌리 공격·국소 탐색(②③)을 prepare(① 조이기) **앞에** 돌린다 — 공격은 중간
    구간을 쓰지 않으므로 반례를 찾으면 조이기(TinyYOLO ≈ 100 s)를 통째로 건너뛰고(stats.inter = {"method", "skipped": "attack_first"},
    bound = {}), 못 찾으면 같은 일을 순서만 바꿔 하므로 판정·bound·stats가 attack_first=False(종전 순서)와 같다(test_attack_first_equivalent).
    scope["attack_first"]에 기록.
    sat_margin·sat_margin_scaled(순서 9-C F5, 대회 모드 제안 — 기본 0 = 종전과 비트 동일): bab 참고. δ > 0이면 scope["sat_margin"] =
    {"delta", "scaled"}, payload stats.sat_margin, 얕은 반례가 있으면 payload["shallow_counterexample"] = {x, y, term, m, delta_eff}.
    attack_stage1_frac(순서 13-2, 기본 0.0 = 종전과 같은 호출·결과): > 0이면 attack 2단계 — bab 참고. attack_first 경로에서는 1단계만 여기서
    (반례면 조이기 생략, 종전 뿌리 공격 반례와 같은 꼴), 2단계는 bab이 뿌리 하한 뒤에. scope["attack_stage1_frac"]에 늘 기록.
    attack_stage1_min_steps(순서 18-4, DECISIONS -191 (1); 기본 0 = 종전과 같은 호출·결과): 1단계 하한 N 경사 스텝(root_falsify 참고) —
    attack_first 경로·bab 경로 모두 같은 root_falsify로. N > 0이면 scope["attack_stage1_min_steps"] = N(0이면 키 없음); 정수 ≥ 0이 아니거나
    N > 0인데 attack_stage1_frac = 0이면 ValueError.
    deadline_cut(F9b-5 스위치, DECISIONS -149; 기본 True = 종전): False면 bab이 bound_batch에 deadline을 넘기지 않음(α·β 반복·최종 평가·OOM
    조각이 끝까지; F9b-3 동작) — scope["deadline_cut"] = False는 그때만 키(기본이면 scope 불변).
    HANDOFF-16 16-2 (b)(-157 (1)·H16-6, 항상 켬): 같은 스위치로 뿌리 prepare(층별 조이기)와 InputBisect 자식 prepare(split.deadline)에도
    budget.deadline()을 넘긴다 — 예산이 끝나면 조이기가 배치 경계에서 멈추고 남은 행·층은 IBP(건전); 미도달이면 비트 동일. 멈췼을 때만
    stats.inter["deadline"](뿌리)·["child_deadline_hits"](자식 수) 키. 16-2 (c′)(-169 (2)): bab이 VERIFIED를 내면 뿌리 공격 최선 후보점을
    onnxruntime float32로 다시 평가해 위반이면 FALSIFIED "candidate_recheck"(_candidate_result; 후보 없음·위반 아님이면 비트 동일) —
    후보 = 뿌리 최선점 + BaB 조각 후보점 검사·하위 조각 공격의 전역 최선점(-173).
    attack_cfg_spec(HANDOFF-15 15-4, 기록 전용): run_instance가 넘기는 AttackConfig.spec(전 키 정규 문자열) — 주면 scope["attack_cfg"]에
    그대로 적고(계산 불변), None(기본·직접 호출)이면 키 없음. 실제 공격 설정은 attack 객체·graph.ste·attack_stage1_frac이 정한다.
    input_axis(순서 19-2a, DECISIONS -199 A): 입력 분할 축 점수. "width"(기본) = 종전과 비트 동일(InputBisect 객체·scope·payload 불변).
    "coefg"면 문자열 split은 resolve_split(input_score="coefg"), 호출자가 준 InputBisect 객체는 score를 덮어쓰고(axis_stats 초기화)
    scope["input_axis"] = "coefg", payload.stats.split.axis = axis_stats(coefg·changed·fallback); 입력 분할이 아니면
    scope["input_axis_ignored"] = "coefg"(child_alpha·split_layers의 *_ignored와 같은 규약). "sum"(순서 19-2d, DECISIONS -204)도 같은 규약이고
    axis_stats의 첫 키만 "sum"이다; bab은 자식 BoundResult에 Σ_r |A_r| 벡터(A_abs_sum)를 남긴다(want_sum — 그 밖의 값이면 종전 호출 그대로).
    cex_input(DECISIONS 제안 -212): 반례 입력 규칙. "legacy"(기본) = 종전과 비트 동일(problem·scope 불변). "strict"면
    problem = dataclasses.replace(problem, cex_input="strict") — 모든 반례 검사(_accept_cex·recheck)와 기록(Counterexample)이 result.cex_point로
    상자 안쪽 float32 점을 쓰고 입력 허용오차 0으로 검사한다(result 참고); scope["cex_input"] = "strict"."""
    if options is not None:  # 17-3 R3: VerifyOptions(run.py 경계) → 종전 키워드 인자로 펴서 같은 경로(options가 오면 개별 키워드는 무시)
        return verify(problem, search, split, abstraction, leaf, attack, budget, init_tree=init_tree, store=store, **options.to_verify_kwargs())
    from nn_verifier.result import CEX_INPUT_MODES

    if cex_input not in CEX_INPUT_MODES:
        raise ValueError(f"cex_input must be one of {CEX_INPUT_MODES}, got {cex_input!r}")
    if cex_input != "legacy":  # 제안 -212: 기본이면 problem 객체 그대로(비트 동일)
        problem = dataclasses.replace(problem, cex_input=cex_input)
    global _ORT_BANK
    ort_cfg = None
    if ort_search is not None:  # 21-2: None(기본)이면 이 블록 없음과 같음
        from nn_verifier.attack.ort_search import ort_search_config

        ort_cfg = ort_search_config({"seed": int(getattr(attack, "seed", 0) or 0), **ort_search})  # mode "off"면 None
    _ORT_BANK = [] if ort_cfg is not None else None  # 21-2: 켰을 때만 떨어진 점 보관(이전 호출의 보관은 버림)
    from nn_verifier.abstraction.base import NoCuda, cuda_arithmetic_note, set_device

    if device is not None:
        try:
            set_device(device)
        except NoCuda as e:
            return Result(Status.ERROR, "no_cuda", {"device": str(device), "detail": str(e)}, env=collect_env())
    from nn_verifier.bab.search import MinLowerBoundFirst
    from nn_verifier.bab.split import ActivationSplit, effective_input_dim, resolve_split
    from nn_verifier.abstraction.crown import CrownAbstraction
    from nn_verifier.prepare import arithmetic_note, prepare

    search = search or MinLowerBoundFirst()
    abstraction = abstraction or CrownAbstraction(alpha_iters=0, beta_iters=20)
    from nn_verifier.bab.split import InputBisect

    split_rule = split if isinstance(split, str) else (None if split is None else getattr(split, "name", None))
    child_alpha = (
        None
        if int(inter_alpha_child_iters) <= 0
        # 순서 9-α-2b F11: None = 끔
        else {
            "iters": int(inter_alpha_child_iters),
            "min_L": float(inter_alpha_child_min_L),
            "max_depth": int(inter_alpha_child_max_depth),
            "lr": float(inter_alpha_lr),
            "granularity": inter_alpha_granularity,
            "layers": set(inter_alpha_layers) if inter_alpha_layers is not None else None,
        }
    )
    split_dim = None  # 14-1: auto가 본 입력 차원(선언 ≠ 실질일 때만 scope에 기록)
    if split is None or isinstance(split, str):
        n_eff = effective_input_dim(problem.input_set)  # 14-1: 폭 > 0인 차원 수(모든 폭 > 0이면 선언 차원과 같음)
        if split == "auto" and n_eff != problem.input_set.lo.size:
            split_dim = {"declared": int(problem.input_set.lo.size), "effective": n_eff}
        split = resolve_split(
            split, n_eff, layers=split_layers, child_alpha=child_alpha, graph=problem.graph, input_score=input_axis
        )  # 19-2a: input_score는 입력 분할일 때만 쓰임(기본 width = 종전)
    elif split_layers is not None and isinstance(split, ActivationSplit):
        split.layers = {int(k) for k in split_layers}
    if child_alpha is not None and isinstance(split, InputBisect):  # 호출자가 준 객체에도 덮어씀(집계 초기화)
        split.child_alpha = child_alpha
        split.child_alpha_stats = {"calls": 0, "skipped": 0, "time_s": 0.0}
    child_alpha_on = child_alpha is not None and isinstance(split, InputBisect)
    from nn_verifier.bab.split import INPUT_AXIS_SCORES

    if input_axis not in INPUT_AXIS_SCORES:  # 19-2a: split 객체를 받은 경우에도 값 검사
        raise ValueError(f"input_axis must be one of {INPUT_AXIS_SCORES}, got {input_axis!r}")
    axis_on = input_axis != "width" and isinstance(split, InputBisect)  # 19-2a: 기본이면 객체·기록 불변
    if axis_on and split.score != input_axis:  # 호출자가 준 객체에도 덮어씀(집계 초기화)
        split.score = input_axis
        split.axis_stats = InputBisect.new_axis_stats(input_axis)
    if getattr(split, "prepare_kw", "n/a") is None:
        split.prepare_kw = {
            "inter": inter,
            "cone": cone,
            "batch": batch,
            "inter_dtype": inter_dtype,
            "zono_fold": zono_fold,
            "zono_chunk": zono_chunk,
            "zono_crown_layers": zono_crown_layers,
            "inter_layers": inter_layers,
            "abstraction": abstraction,
        }
        # inter_alpha_*는 일부러 넣지 않음: 입력 분할 자식 α는 InputBisect.child_alpha 조건부로만(F11, 9-α-2b)
    budget = budget or Budget()
    if hasattr(split, "deadline"):  # 16-2 (b): InputBisect 자식 prepare도 예산 끝에서 멈춘다(호출마다 새로 둠)
        split.deadline = budget.deadline() if deadline_cut else None
    t0 = time.perf_counter()
    from nn_verifier.abstraction.base import get_device

    if batch_k is None:  # 10-2: 장치별 기본 K(H10-1 — 분기는 K 하나, 장치는 기본값만 정한다)
        batch_k = BATCH_K_CUDA if get_device().type == "cuda" else 1
    batch_k = max(1, int(batch_k))
    cuda_note = cuda_arithmetic_note()  # 10-0 (a): cuda면 "tf32 off, cudnn benchmark off (cuda)", cpu면 ""
    scope = {
        "arithmetic": arithmetic_note(inter, inter_dtype) + ("; " + cuda_note if cuda_note else ""),
        "abstraction": getattr(abstraction, "name", None),
        "batch_k": batch_k,
        "inter": inter,
        "inter_dtype": inter_dtype if inter in ("crown", "zono") else None,
        "cone": cone,
        "zono": (
            {"fold": bool(zono_fold), "chunk": int(zono_chunk), "crown_layers": sorted(zono_crown_layers) if zono_crown_layers is not None else None}
            if inter == "zono"
            else None
        ),
        "inter_layers": sorted(inter_layers) if inter_layers is not None else None,
        "alpha_iters": getattr(abstraction, "alpha_iters", 0),
        "alpha_child_iters": getattr(abstraction, "alpha_child_iters", None),
        "beta_iters": getattr(abstraction, "beta_iters", 0),
        "attack": getattr(attack, "name", None),
        "samples": getattr(attack, "samples", None),
        "child_attack": {"max_s": child_attack_s, "frac": child_attack_frac, "patience": child_patience},
        "split": getattr(split, "name", None),
        "split_rule": split_rule or "activation",
        "child_mode": child_mode,
        "child_steps": int(child_steps),
        "timeout_s": budget.timeout_s,
        "max_domains": budget.max_domains,
    }
    if getattr(split, "fallback_reason", None):  # 14-1: ReLU 0개 망 — activation 대신 입력 분할(키는 그때만)
        scope["split_fallback"] = split.fallback_reason
    if split_dim is not None:  # 14-1: auto 입력 차원 = 실질(폭 > 0) 차원(키는 다를 때만)
        scope["split_input_dim"] = split_dim
    scope["engine"] = getattr(abstraction, "engine", "scratch")  # HANDOFF-08-L F14-1: 하한 엔진(스크래치/lirpa, 검토 v0.3 §4.6)
    scope["retighten"] = retighten_config(retighten)  # 순서 8d: None = 끔
    scope["inter_alpha"] = (
        None
        if not inter_alpha_iters
        # 순서 9-α-1 F10-α: None = 끔
        else {
            "iters": int(inter_alpha_iters),
            "lr": float(inter_alpha_lr),
            "granularity": inter_alpha_granularity,
            "layers": sorted(inter_alpha_layers) if inter_alpha_layers is not None else None,
        }
    )
    scope["inter_alpha_child"] = (
        None
        if child_alpha is None
        # 순서 9-α-2b F11: None = 끔
        else {k: child_alpha[k] for k in ("iters", "min_L", "max_depth")}
    )
    if child_alpha is not None and not child_alpha_on:
        scope["inter_alpha_child_ignored"] = True  # 활성 분할에서는 무시
    scope["cand_extra"] = sorted(cand_extra_config(cand_extra))  # 순서 9e: [] = 끔
    scope["local_search"] = {"frac": float(local_search_frac), "h0": LOCAL_SEARCH_H0} if local_search else None
    lso = local_search_config(local_search_opts) if local_search else None  # 16-6: 검사는 켰을 때만
    if lso is not None and lso != LOCAL_SEARCH_OPTS:  # 16-6: 기본이 아닐 때만 scope 키(기본 scope 불변)
        scope["local_search"].update({k: v for k, v in lso.items() if v != LOCAL_SEARCH_OPTS[k]})
    eff_layers = getattr(split, "layers", None) if isinstance(split, ActivationSplit) else None
    scope["split_layers"] = sorted(eff_layers) if eff_layers is not None else None  # 순서 9c: 실제 적용된 층 필터
    if split_layers is not None and eff_layers is None:
        scope["split_layers_ignored"] = sorted(int(k) for k in split_layers)  # 입력 분할(auto 포함)에서는 무시
    if dump_open:
        scope["dump_open"] = int(dump_open)  # 순서 9b: 기록 전용(0이면 키 없음)
    if leaf is not None:  # 순서 9d: 끄면 키·문구 그대로(비트 동일)
        scope["leaf"] = leaf.config() if hasattr(leaf, "config") else {"name": getattr(leaf, "name", None)}
        scope["arithmetic"] += "; " + leaf_arithmetic_note(leaf)
    scope["attack_first"] = bool(attack_first)
    scope["opt_dtype"] = opt_dtype_name(abstraction)  # 13-1 F9b: 하한 α·β 탐색 산술(기본 float64)
    if scope["opt_dtype"] != "float64":  # 탐색 float32 + 최종 평가 float64(개발 규칙 §2-5)
        scope["arithmetic"] += "; opt=float32, final=float64"
    if not 0.0 <= float(attack_stage1_frac) <= 1.0:
        raise ValueError(f"attack_stage1_frac must be in [0, 1], got {attack_stage1_frac}")
    scope["attack_stage1_frac"] = float(attack_stage1_frac)  # 순서 13-2: 0.0 = attack 한 단계(종전)
    if stage1_min_steps_config(attack_stage1_min_steps, attack_stage1_frac):  # 18-4: N > 0일 때만 키(0 = scope 불변)
        scope["attack_stage1_min_steps"] = int(attack_stage1_min_steps)
    if not deadline_cut:  # F9b-5 스위치(-149): 끌 때만 키(기본 scope 불변)
        scope["deadline_cut"] = False
    if input_axis != "width":  # 19-2a: 기본이 아닐 때만 키(기본 scope 불변; deadline_cut·attack_stage1_min_steps와 같은 규약)
        scope["input_axis" if axis_on else "input_axis_ignored"] = input_axis
    if cex_input != "legacy":  # 제안 -212: strict일 때만 키(기본 scope 불변)
        scope["cex_input"] = cex_input
    if ort_cfg is not None:  # 21-2: 켰을 때만 키(기본 scope 불변)
        scope["ort_search"] = {k: ort_cfg[k] for k in ("mode", "n", "frac")}
    scope.update(attack_cfg_scope(problem, attack))  # HANDOFF-15 15-1: 기본(identity·apgd·sample)이면 키 없음(scope 불변)
    if attack_cfg_spec is not None:  # HANDOFF-15 15-4: 기록 전용(run_instance는 늘 넘김)
        scope["attack_cfg"] = attack_cfg_spec
    ms = _new_margin_stats(sat_margin, sat_margin_scaled) if sat_margin else None
    if ms is not None:  # F5: δ > 0일 때만 키(δ = 0이면 scope 불변)
        scope["sat_margin"] = {"delta": ms["delta"], "scaled": ms["scaled"]}
    from nn_verifier.model.support import ForwardOnly, Unsupported, check_support

    try:  # H-14 14-3: forward 전용 op → attack-only 모드(조이기·BaB 없음)
        check_support(problem.graph, abstraction, leaf)
    except ForwardOnly as fo:
        return attack_only(
            problem, attack, budget, scope, t0, fo, ms, child_attack_s, child_attack_frac, child_patience, child_mode, child_steps, cand_extra
        )
    except Unsupported:
        pass  # 종전 경로: support_result/prepare가 Result(ERROR, unsupported_op)
    root_pre = None
    if attack_first:  # 순서 9-C F4: ②③ → ① (지원 검사만 먼저, prepare와 같은 error 경로)
        from nn_verifier.prepare import support_result

        err = support_result(problem, abstraction, leaf)
        if err is not None:
            err.scope, err.time_s = scope, time.perf_counter() - t0
            return err
        if not problem.objectives:  # 위반 항이 없으면 성질은 자명하게 성립(prepare 뒤 검사와 같은 결과)
            return Result(Status.VERIFIED, "no_objectives", {}, scope, collect_env(), time.perf_counter() - t0)
        astats, cstats = _new_attack_stats(
            attack, child_attack_s, child_attack_frac, child_patience, child_mode, int(child_steps), cand_extra_config(cand_extra)
        )
        root_pre = root_falsify(
            problem,
            attack,
            budget,
            ROOT_ATTACK_FRAC,
            astats,
            local_search,
            local_search_frac,
            batch,
            margin=ms,
            attack_stage1_frac=attack_stage1_frac,
            ls_opts=local_search_opts,
            attack_stage1_min_steps=attack_stage1_min_steps,
            deadline_cut=deadline_cut,
        )
        root_pre.update(astats=astats, cstats=cstats)
        if root_pre["cex"] is not None:  # 조이기 생략 — payload는 bab 경로의 뿌리 FALSIFIED와 같은 꼴
            tree = [{"id": 0, "parent": None, "splits": [], "L": None, "status": "open", "children": []}]
            ls_stats = {} if root_pre["lstats"] is None else {"local_search": root_pre["lstats"]}
            stats = {
                "domains": 1,
                "max_depth": 0,
                "attack": astats,
                **ls_stats,
                **_lf_stats(leaf, _leaf_stats_new()),
                "time_s": time.perf_counter() - t0,
                "inter": {"method": inter, "skipped": "attack_first"},
            }
            cex = root_pre["cex"]
            payload = {"bound": {}, "stats": stats, "attack": astats, "tree": tree, "counterexample": cex.to_dict()}
            payload.update(_cex_strict_payload(problem))  # 제안 -212: strict·예외 좌표 있을 때만 키
            if ms is not None:  # F5: 깊은 반례 — 앞서 얕은 점이 있었으면 함께 남긴다
                stats.update(_margin_stats(ms))
                if ms["point"] is not None:
                    payload["shallow_counterexample"] = ms["point"]
            return Result(Status.FALSIFIED, root_pre["reason"], payload, scope, collect_env(), time.perf_counter() - t0)
    out = prepare(
        problem,
        abstraction,
        leaf,
        inter=inter,
        cone=cone,
        batch=batch,
        inter_dtype=inter_dtype,
        inter_layers=inter_layers,
        zono_fold=zono_fold,
        zono_chunk=zono_chunk,
        zono_crown_layers=zono_crown_layers,
        inter_alpha_iters=inter_alpha_iters,
        inter_alpha_lr=inter_alpha_lr,
        inter_alpha_granularity=inter_alpha_granularity,
        inter_alpha_layers=inter_alpha_layers,
        deadline=budget.deadline() if deadline_cut else None,
    )  # 16-2 (b)(-157 (1)): 뿌리 조이기도 예산 안에서(미도달 비트 동일)
    if isinstance(out, Result):
        out.scope, out.time_s = scope, time.perf_counter() - t0
        return out
    problem, inter_obj = out
    if not problem.objectives:  # 위반 항이 없으면 성질은 자명하게 성립
        return Result(Status.VERIFIED, "no_objectives", {}, scope, collect_env(), time.perf_counter() - t0)
    pre_out: dict = {}
    r = bab(
        problem,
        search,
        split,
        abstraction,
        leaf,
        attack,
        budget,
        inter_obj,
        init_tree,
        store,
        child_attack_s=child_attack_s,
        child_attack_frac=child_attack_frac,
        child_patience=child_patience,
        child_mode=child_mode,
        child_steps=child_steps,
        retighten=retighten,
        split_stats=split_stats,
        cand_extra=cand_extra,
        local_search=local_search,
        local_search_frac=local_search_frac,
        local_search_batch=batch,
        dump_open=int(dump_open or 0),
        root_pre=root_pre,
        sat_margin=sat_margin,
        sat_margin_scaled=sat_margin_scaled,
        batch_k=batch_k,
        attack_stage1_frac=attack_stage1_frac,
        deadline_cut=deadline_cut,
        _pre_out=pre_out,
        local_search_opts=local_search_opts,
        attack_stage1_min_steps=attack_stage1_min_steps,
    )
    r = _candidate_result(
        problem, r, pre_out.get("root_pre"), pre_out.get("ms"), pre_out.get("cand_best")
    )  # 16-2 (c′)(-169 (2)·-173): VERIFIED 직전 반례 우선 recheck(뿌리 + BaB 후보)
    if ort_cfg is not None:  # 21-2(-242·-243): 켰을 때만 — VERIFIED 직전 onnxruntime float32 후보 탐색(끄면 이 블록 없음과 같음)
        r = _ort_search_result(problem, r, pre_out.get("root_pre"), pre_out.get("ms"), pre_out.get("cand_best"), ort_cfg, budget)
        _ORT_BANK = None
    inter_stats = (
        inter_obj.stats
        if not child_alpha_on  # F11: 켜면 새 dict(Inter.stats 불변)
        else {**(inter_obj.stats or {}), "alpha_child": dict(split.child_alpha_stats)}
    )
    dl_hits = int((getattr(split, "deadline_stats", None) or {}).get("hits", 0))
    if dl_hits:  # 16-2 (b): 자식 조이기가 deadline에 멈춘 수(그때만 키, Inter.stats 불변)
        inter_stats = {**(inter_stats or {}), "child_deadline_hits": dl_hits}
    run_stats = r.stats
    if axis_on and isinstance(run_stats.get("split"), dict):  # 19-2a: coefg일 때만 축 선택 집계(기본 payload 불변)
        run_stats = {**run_stats, "split": {**run_stats["split"], "axis": dict(split.axis_stats)}}
    payload = {
        "bound": r.bound,
        "stats": {**run_stats, "time_s": time.perf_counter() - t0, "inter": inter_stats},
        "attack": r.stats.get("attack"),
        "tree": r.tree,
    }
    payload.update(r.open)  # 9b: open_domains·open_summary(dump_open > 0이고 열린 조각이 있을 때만)
    if r.shallow is not None:  # F5: 얕은 반례(m 최소점) — sat_margin > 0일 때만
        payload["shallow_counterexample"] = r.shallow
    if r.cex is not None:
        payload["counterexample"] = r.cex.to_dict()
        payload.update(_cex_strict_payload(problem))  # 제안 -212: strict·예외 좌표 있을 때만 키
    return Result(r.status, r.reason, payload, scope, collect_env(), time.perf_counter() - t0)
