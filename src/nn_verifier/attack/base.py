"""공격 공통부: 목적 f(x) = min_k maxᵢ m_{k,i}(x) (torch float32, 미분 가능) · 상자 투영 · 재시작 루프 · Candidate.

보장하는 것: 돌려주는 점은 항상 상자 안(성분별 clamp, 폭 0 성분 포함)이고, Candidate.U는 그 점에서 f를 float32로 다시 계산한 값이다.
  U ≤ 0인 후보만 Candidate로 돌려주며, 그것은 **후보일 뿐**이다 — recheck(onnxruntime) 통과 전에는 falsified가 아니다(호출자 몫).
  time_s가 주어지면(H3-3) 그 시간 동안 재시작을 반복한다: 첫 시작점은 상자 중심, 이후는 균등 무작위; U ≤ 0이면 즉시 종료(found),
  연속 patience회 재시작 동안 최선 U가 나아지지 않으면 시간이 남아도 종료(patience), 아니면 마감(time). 종료 사유·재시작 수는 last_stats.
  samples > 0이면(DECISIONS -54) 공격 전에 상자 안 균등 무작위 표본을 순전파해 최선점(U 최소)을 **첫 시작점**으로 쓴다(표본이 이미
  U ≤ 0이면 그 점을 즉시 후보로 — stop "found_sample"); 표본 평가는 time_s의 30 %를 넘지 않는다. 표본도 상자 안이므로 후보 조건은 같다.
보장하지 않는 것: 공격 실패는 아무 정보도 아니다(04 §2). 조각(Domain)의 활성 분할 조건은 강제하지 않는다(05 §10.2-4).
  시간 예산 모드의 재시작 수는 실행 속도에 따라 달라지므로, 같은 seed라도 마감(time)으로 끝나면 결과가 같지 않을 수 있다.
  장치(순서 8f): 상자·표본·시작점 텐서는 base.get_device()에 둔다. 난수는 늘 cpu Generator로 뽑아 장치로 옮기므로 같은 seed의 표본·시작점은
  장치와 무관하게 같은 값이다(그 뒤 순전파·경사의 반올림은 장치마다 다를 수 있다).
  이어 달리기(resume, 순서 13-2, HANDOFF-13 §2.2): run은 (후보, AttackState)를 돌려준다. 같은 state를 다시 넘기면 표본을 다시 뽑지 않고
  재시작도 처음부터 하지 않고 멈춘 곳(열린 재시작의 반복 상태·cpu Generator 상태·재시작 번호·개선 카운터·누적 스텝)에서 잇는다 —
  max_steps로 끊은 실행 + resume은 끊지 않은 한 번의 실행과 같은 최선점·U·스텝 수·재시작 수·종료 사유(test_attack_resume_equivalent).
  state=None·max_steps=None이면 종전과 같은 텐서 연산·같은 순서(비트 동일). 이어 달려도 후보 조건(상자 안·U ≤ 0·recheck는 호출자 몫)은 같다.
  표본 단계는 끊을 수 없다(한 run 안에서 끝까지 — 시간 예산 30 % 상한 규칙은 그대로이고, 그 상한으로 잘린 표본은 resume에서 다시 돌리지
  않는다). 마감(time)으로 끊긴 재시작도 state에 열린 채로 남아 다음 run에서 이어진다(그 run의 반환·last_stats는 종전과 같다).
  마감으로 끊긴 실행 + resume의 결과는 끊긴 시점(벽시계)에 따라 달라질 수 있다 — 결정적 동치는 max_steps로 끊었을 때만 보장한다.
  HANDOFF-15 15-1: init = "vertex"(`--attack-init`, 기본 "sample" = 종전 비트 동일)면 균등 무작위 시작점 자리에 무작위 상자 꼭짓점(성분이
  정확히 lo 또는 hi)을 쓴다 — 시간 예산 모드는 재시작 0(표본 최선점, 없으면 중심)만 종전, r ≥ 1은 전부 꼭짓점; 고정 모드는 중심 다음부터.
  problem.graph.ste(`--ste`, model.ste)가 있으면 run 시작에서 뿌리 상자(problem.input_set)로 bind한다(clip-ibp 마스크; None이면 아무것도 안 함).
  HANDOFF-18 18-1: 목적 값(objective)은 model.graph.forward_graph(problem.graph)로 계산한다 — 재작성 그래프(LeakyRelu 펼침)면 원 그래프
  (원 op, apply_node)로, 재작성이 없으면 problem.graph 그대로(종전 비트 동일).
  HANDOFF-15 15-3 T2: lattice(`--attack-lattice`, attack.lattice.LatticeConfig; 기본 None = 종전 비트 동일 — 분기는 lattice가 있을 때만)가 있고
  시간 예산 모드·새 실행(state None)·max_steps None·상자가 정수 격자(lattice_ok)면 phase 2: 경사 재시작 마감을 t0 + (1 − frac) × time_s로
  당기고, 재시작 결과·표본 최선점의 상위 k(AttackState.topk)를 모아, 경사 phase가 마감(time)으로 끝났고 반례가 없으면 원 마감까지
  lattice_search(정수 1화소 flip greedy + 전체 sweep·다화소 채택·마감까지 ILS). 더 좋으면 best 교체, U ≤ 0이면 stop "found_lattice"
  (terminal), 마감이면 "time"("lattice_stall" = 격자가 마감 전에 끝남 — 지금 lattice_search는 found|time만 내므로 예비). last_stats["lattice"] = 격자 통계(돌았을 때만 키). resume(state 인자)·max_steps 경로는 격자를
  건너뛴다(단순화). 격자가 돌고 반례가 없으면 state는 경사 phase가 남긴 그대로(열린 재시작 포함)이고 st.best만 격자 최선일 수 있다.
  HANDOFF-15 15-5(DECISIONS -158 (2), 기록 전용 — 계산·난수·종료 판정 불변): 시간 예산 모드에서 최선 U가 **나아질 때마다**
  AttackState.history에 {"r", "t_s", "U"}를 덧붙인다(시간 값은 이름이 _s로 끝나는 키에 — 저장소 규약, 결과 비교의 시간 키 제거 규칙과
  맞춤) — r = 그 점을 낸 재시작 번호(1부터 — st.n_restarts 증가 뒤 값; 표본 최선점이 곧 반례인
  found_sample은 r = 0; 격자 phase 개선은 r = 그때까지의 재시작 수 — last_stats["lattice"]["improved"]로 구분), t_s = 모든 leg 누적 경과
  초(소수 3자리, last_stats["time_s"]와 같은 기준), U = 그 최선 U. 직전 기록보다 U가 작을 때만 넣으므로 U는 엄격히 감소·r는 비감소
  (끊긴 재시작의 중간 최선이 기록된 뒤 resume으로 같은 재시작이 더 내려가면 같은 r로 한 줄 더). 무개선 재시작은 기록하지 않는다.
  시간 예산 모드의 last_stats에만 "history"(사본)·"last_improve_r"·"last_improve_s"(마지막 기록의 r·t_s, 기록이 없으면 None) —
  고정 재시작 모드(time_s=None)의 last_stats는 종전 그대로(bab의 astats 사본은 뿌리 공격만 — bab.loop._attack_leg).
  last_stats 키(시간 예산 모드): name·samples·sample_U_min·sample_time_s·restarts·steps·time_s·U_best·stop·time_budget_s·(lattice)·
  history·last_improve_r·last_improve_s. 고정 모드: 같은 목록에서 history·last_improve_* 없음.
  DECISIONS -189: 표본·격자 순전파 묶음(SAMPLE_BATCH)은 원소 예산(abstraction.base.cap_batch)으로 상계한다 — 표본 수·후보 조건은 같고
  묶음 크기만 줄어든다(걸리면 난수 뽑는 묶음 모양이 달라 표본 값이 달라질 수 있음; 안 걸리면 종전 비트 동일). 걸렸을 때만
  last_stats["sample_batch_cap"]·last_stats["lattice"]["eval_batch_cap"].

Basis
  Literature: Madry, A. et al. (2018). Towards Deep Learning Models Resistant to Adversarial Attacks (PGD). ICLR 2018.
    arXiv:1706.06083 (§2: projected gradient steps, random restarts).
    Goodfellow, I., Shlens, J., Szegedy, C. (2015). Explaining and Harnessing Adversarial Examples (FGSM). ICLR 2015.
    arXiv:1412.6572.
  Our variant: all attacks share one objective f = min_k max_i m_{k,i} and one restart loop.
    A point is only a Candidate. onnxruntime recheck decides falsified (개발 규칙 §2-2).
  Reference code: none copied.
  History: 순서 3, 6a, 6d, 8d, 8f, 13-2, 15-1, 15-3, 15-5, 16-6; H3-3; DECISIONS -54, -158.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from nn_verifier.abstraction.base import cap_batch, get_device, graph_max_numel
from nn_verifier.attack.lattice import LatticeConfig, lattice_ok, lattice_search
from nn_verifier.model.graph import forward_graph
from nn_verifier.spec.types import Box, Problem


@dataclass
class Candidate:
    x: np.ndarray  # float32 값(평탄화, float64 배열로 보관)
    U: float  # objective(x), float32 계산
    term: int  # min을 이룬 항 k


@dataclass
class AttackState:
    """run을 멈춘 곳에서 다시 잇는 데 필요한 모든 것(순서 13-2). 평범한 dataclass — 텐서는 모듈 장치(get_device()) 위, 피클 요구 없음.
    run이 제자리에서 고쳐 돌려준다(같은 객체). terminal이면 더 할 일이 없다(found·found_sample·patience·fixed 완료) — 다시 넘기면 즉시 반환."""

    mode: str  # "fixed"(time_s=None) | "time"(시간 예산 재시작) — resume은 같은 mode로만
    phase: str = "sampling"  # "sampling" | "batch" | "done"(terminal)
    n_sampled: int = 0  # 평가한 표본 수
    sample_x: Any = None  # 표본 최선점 (n,) 텐서 | None
    sample_U: float = float("inf")
    sample_term: int = 0
    first: Any = None  # 첫 시작점(표본 최선점, U > 0일 때) | None
    gen_state: Any = None  # cpu torch.Generator.get_state() (ByteTensor) — leg가 끝날 때
    n_restarts: int = 0  # 시작한 재시작 수(열린 재시작 포함 — 종전 last_stats["restarts"]와 같은 셈)
    since_improve: int = 0  # 확정된(닫힌 재시작까지의) 무개선 연속 횟수
    steps: int = 0  # 누적 경사 스텝(모든 leg)
    best: Candidate | None = None  # 지금까지의 최선(열린 재시작의 중간 최선 포함 — 반환·U_best용)
    best_committed: Candidate | None = None  # 닫힌 재시작까지의 최선(열린 재시작을 이을 때 self.best를 이것으로 되돌림)
    batch: dict | None = None  # 열린 재시작의 _run_batch 반복 상태(하위 클래스별 키) | None = 열린 재시작 없음
    stop: str | None = None  # 마지막 leg의 종료 사유(found·found_sample·patience·time·fixed·max_steps)
    terminal: bool = False
    elapsed_s: float = 0.0  # 모든 leg의 누적 경과 시간
    legs: int = 0  # run 호출 수
    stats: dict = field(default_factory=dict)  # 마지막 leg가 끝날 때의 last_stats 사본(resume이 이어서 누적)
    topk: list = field(default_factory=list)  # 15-3 격자 시작점 후보 [(U, x numpy float64), …] U 오름차순 ≤ k개 — 격자를 켰을 때만 채운다
    history: list = field(default_factory=list)  # 15-5 최선 U 개선 기록 [{"r", "t_s", "U"}, …](시간 예산 모드만; U 엄격 감소·r 비감소·t_s 누적)


def _box_t(box: Box) -> tuple[torch.Tensor, torch.Tensor]:
    dev = get_device()
    return torch.as_tensor(box.lo, dtype=torch.float32, device=dev), torch.as_tensor(box.hi, dtype=torch.float32, device=dev)


def project(x: torch.Tensor, box: Box | tuple) -> torch.Tensor:
    """상자 투영 clamp(x, lo, hi). box는 Box 또는 (lo, hi) 텐서 쌍. 폭 0 성분은 자동으로 그 값에 고정된다."""
    lo, hi = _box_t(box) if isinstance(box, Box) else box
    return torch.maximum(torch.minimum(x, hi), lo)


def objective(problem: Problem, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: (N, input_dim) float32(또는 float64 — 16-6 float64 국소 탐색; 가중치·C·d를 x.dtype으로 올려 계산). 반환 (U (N,), term (N,)) —
    U = min_k maxᵢ(C_{k,i}·y − d_{k,i}), 미분 가능. float32 입력이면 종전과 비트 동일."""
    g = forward_graph(problem.graph)  # HANDOFF-18 18-1: 재작성 그래프면 원 그래프(원 op forward; 재작성 없으면 problem.graph 그대로)
    y = g.run(x.reshape(x.shape[0], *g.input_shape[1:])).reshape(x.shape[0], -1)
    ms = []
    for obj in problem.objectives:
        C = torch.as_tensor(obj.C, dtype=x.dtype, device=x.device)  # 16-6: x의 dtype(float32 = 종전 그대로; float64 국소 탐색은 float64)
        d = torch.as_tensor(obj.d, dtype=x.dtype, device=x.device)
        ms.append((y @ C.T - d).max(dim=1).values)
    M = torch.stack(ms, dim=1)  # (N, K)
    U, term = M.min(dim=1)
    return U, term


def _fwd_numel(problem: Problem) -> int:
    """-189: 순전파 묶음 상계의 n_max = 재작성 그래프와 원 그래프(forward_graph) 중 큰 최대 활성 크기(더 엄격한 쪽)."""
    g = problem.graph
    return max(graph_max_numel(g), graph_max_numel(forward_graph(g)))


def objective_np(problem: Problem, x) -> tuple[float, int]:
    with torch.no_grad():
        U, t = objective(problem, torch.as_tensor(np.asarray(x, dtype=np.float32), device=get_device()).reshape(1, -1))
    return float(U[0]), int(t[0])


class Attack:
    """공통 인터페이스. 하위 클래스는 `_run_batch(problem, x0, lo, hi, gen, deadline, state=None, max_steps=None)`를 구현한다:
    x0 (R, n) 시작점 묶음 → (x_best (R, n), U_best (R,), term_best (R,), bstate). 조기 종료는 이 안에서 U ≤ 0을 보고 한다.
    bstate(순서 13-2): None = 이 재시작이 끝남(스텝 소진·U ≤ 0), dict = 마감 또는 max_steps로 끊김(dict["reason"] = "time" |
    "max_steps") — 그 dict를 state로 다시 넘기면 x0 없이 같은 반복을 잇는다. last_stats["steps"] = **이 호출에서** 한 스텝 수.
    state=None·max_steps=None이면 종전과 같은 연산·순서."""

    name = "base"

    SAMPLE_BATCH = 512  # 표본 순전파 묶음(메모리: TinyYOLO 입력 8,112 × 512 × 4 B ≈ 17 MB)
    SAMPLE_TIME_FRAC = 0.3  # 표본 평가에 쓰는 time_s 비율 상한
    init = "sample"  # HANDOFF-15 15-1 (c) `--attack-init`: "sample"(종전 — 균등 무작위 시작점) | "vertex"(무작위 꼭짓점)
    step_spec = "apgd"  # HANDOFF-15 15-1 (b) `--attack-step`: 보폭 규칙 표기(scope 기록용; AdamStep이 덮어씀)

    def __init__(self, restarts: int = 1, seed: int = 0, samples: int = 20000, lattice: LatticeConfig | None = None):
        self.restarts, self.seed, self.samples = restarts, seed, int(samples)
        self.lattice = lattice  # HANDOFF-15 15-3 `--attack-lattice`(None = 종전; 하위 클래스는 make_attack이 속성으로 준다)
        self.last_stats: dict[str, Any] = {}
        self.best: Candidate | None = None
        self.topk_k: int = 0  # 16-6(-177): > 0이면 격자 없이도 AttackState.topk에 상위 k점을 모은다(뿌리 국소 탐색 시작점; 0 = 종전)

    def _sample_best(
        self, problem: Problem, lo: torch.Tensor, hi: torch.Tensor, gen: torch.Generator, deadline: float | None
    ) -> tuple[torch.Tensor, float, int, int]:
        """상자 안 균등 무작위 self.samples점(묶음 512, 마감의 SAMPLE_TIME_FRAC까지)을 순전파해 (최선 x, U, term, 평가 수)."""
        best_x, best_U, best_t, n = None, float("inf"), 0, 0
        t_end = None if deadline is None else time.perf_counter() + (deadline - time.perf_counter()) * self.SAMPLE_TIME_FRAC
        sb = cap_batch(self.SAMPLE_BATCH, _fwd_numel(problem))  # -189: 원소 예산 상계(안 걸리면 SAMPLE_BATCH 그대로)
        if sb < self.SAMPLE_BATCH:
            self.last_stats["sample_batch_cap"] = sb  # 걸렸을 때만 키
        with torch.no_grad():
            while n < self.samples:
                m = min(sb, self.samples - n)
                xs = lo + (hi - lo) * torch.rand((m, lo.numel()), generator=gen).to(lo.device)  # 난수는 cpu Generator(8f)
                U, t = objective(problem, xs)
                i = int(torch.argmin(U))
                if float(U[i]) < best_U:
                    best_x, best_U, best_t = xs[i].clone(), float(U[i]), int(t[i])
                n += m
                if best_U <= 0 or (t_end is not None and time.perf_counter() >= t_end):
                    break
        return best_x, best_U, best_t, n

    def _starts(self, box: Box, gen: torch.Generator) -> torch.Tensor:
        lo, hi = _box_t(box)
        xs = [((lo + hi) / 2)]
        for _ in range(self.restarts - 1):
            if self.init == "vertex":  # 15-1 (c): 균등 무작위 대신 무작위 꼭짓점
                xs.append(self._vertex(lo, hi, gen))
                continue
            xs.append(lo + (hi - lo) * torch.rand(lo.shape, generator=gen).to(lo.device))
        return torch.stack(xs)

    @staticmethod
    def _vertex(lo: torch.Tensor, hi: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        """HANDOFF-15 15-1 (c) 무작위 상자 꼭짓점: 성분마다 lo 또는 hi(확률 ½, cpu Generator — 균등 시작점과 같은 난수 수를 쓴다).
        torch.where로 고르므로 값이 정확히 lo·hi이고(lo + (hi − lo)·1의 반올림 없음) 폭 0 성분은 그 값에 고정된다."""
        b = (torch.rand(lo.shape, generator=gen) < 0.5).to(lo.device)
        return torch.where(b, hi, lo)

    def run(
        self,
        problem: Problem,
        domain: Any | None = None,
        time_s: float | None = None,
        patience: int = 20,
        state: AttackState | None = None,
        max_steps: int | None = None,
    ) -> tuple[Candidate | None, AttackState]:
        """domain이 있으면 domain.box, 없으면 problem.input_set. 반환 (후보 | None, AttackState) — 후보는 U ≤ 0일 때만(종전 반환과 같은 뜻).
        time_s=None: 고정 재시작(self.restarts개 시작점을 한 묶음으로, 05 §10.2) — last_stats["stop"] = "fixed".
        time_s 주어짐: 시간 예산 재시작(H3-3) — 시작점 하나씩(중심 → 균등 무작위), 종료 사유 found | patience | time.
        state(순서 13-2): 앞선 run이 돌려준 AttackState — 표본·재시작을 다시 하지 않고 그 지점에서 잇는다(cpu Generator 상태 복원, 열린
        재시작은 그 반복 상태에서). time_s는 **이번 leg**의 예산(표본 단계는 첫 leg에서만). state.mode("fixed"·"time")와 time_s 유무가
        다르면 ValueError. terminal state면 아무것도 하지 않고 즉시 반환. state는 제자리에서 고쳐 같은 객체를 돌려준다.
        max_steps(None = 종전): 이번 leg에서 경사 스텝을 이만큼 더 하면(재시작을 가로질러) 멈추고 stop "max_steps"로 state를 돌려준다 —
        벽시계 마감 없이 "k스텝 + resume == 한 번"을 결정적으로 시험·구동하기 위한 훅(≥ 1). 표본 평가는 스텝으로 세지 않는다.
        마감으로 재시작이 끊기면 종전처럼 그 재시작의 중간 최선을 반영해 반환·last_stats(patience → time 순서)를 내되, state에는 그 재시작을
        열린 채로(확정 최선·개선 카운터는 끊기기 전 값) 남긴다.
        last_stats: name·restarts(실제 시작점 수)·steps·time_s·U_best·stop·samples… — resume한 leg는 **누적** 값(steps·restarts·time_s)."""
        if max_steps is not None and int(max_steps) < 1:
            raise ValueError(f"max_steps must be >= 1 or None, got {max_steps}")
        box = domain.box if domain is not None and hasattr(domain, "box") else problem.input_set
        ste = getattr(forward_graph(problem.graph), "ste", None)  # 18-1: forward가 도는 그래프의 설정(set_ste가 두 그래프에 같은 객체)
        if ste is not None:  # 15-1 (a) clip-ibp: 뿌리 상자의 IBP 마스크(캐시; 조각 상자 ⊂ 뿌리 상자)
            ste.bind(problem.input_set)
        lo, hi = _box_t(box)
        t0 = time.perf_counter()
        deadline = None if time_s is None else t0 + float(time_s)
        mode = "fixed" if time_s is None else "time"
        lat = None  # 15-3: 격자 phase 2(기본 None — 아래 분기는 lat가 있을 때만)
        if self.lattice is not None and mode == "time" and state is None and max_steps is None and lattice_ok(lo, hi):
            lat = self.lattice
        if state is None:
            gen = torch.Generator().manual_seed(self.seed)
            self.last_stats = {"name": self.name, "samples": 0}
            st = AttackState(mode=mode)
            if self.samples > 0:  # 표본 최선점(-54): 첫 시작점 — 끊지 않고 이 leg에서 끝낸다
                sx, sU, st_, n = self._sample_best(problem, lo, hi, gen, deadline)
                self.last_stats.update({"samples": n, "sample_U_min": sU, "sample_time_s": time.perf_counter() - t0})
                st.n_sampled, st.sample_x, st.sample_U, st.sample_term = n, sx, sU, st_
                if sU <= 0:
                    self.best = Candidate(sx.cpu().numpy().astype(np.float64), sU, st_)
                    self.last_stats.update(
                        {"restarts": 0, "steps": 0, "time_s": time.perf_counter() - t0, "U_best": sU, "stop": "found_sample", "time_budget_s": time_s}
                    )
                    if mode == "time":  # 15-5: 표본 최선점 = 첫(유일한) 개선, r = 0(기록 전용)
                        self._note_improve(st, 0, t0, sU)
                        self._history_stats(st)
                    st.best = st.best_committed = self.best
                    st.phase, st.stop, st.terminal = "done", "found_sample", True
                    self._close_leg(st, gen, t0)
                    return self.best, st
                st.first = sx
                if (lat is not None or self.topk_k > 0) and sx is not None:  # 16-6: 격자 없이도 상위 k점 수집(topk_k > 0)
                    self._topk_push(st, sU, sx.cpu().numpy().astype(np.float64), lat.k if lat is not None else self.topk_k)
            st.phase = "batch"
        else:
            st = state
            if st.mode != mode:
                raise ValueError(f"resume mode mismatch: state.mode={st.mode!r} but time_s={time_s!r}")
            gen = torch.Generator()
            gen.set_state(st.gen_state)  # 다음 무작위 시작점이 끊지 않은 실행과 같게
            self.last_stats = dict(st.stats)
            self.best = st.best
            if st.terminal:
                return (self.best if self.best is not None and self.best.U <= 0 else None), st
        first = st.first
        if mode == "fixed":
            if st.batch is None:
                x0 = self._starts(box, gen)
                if first is not None:
                    x0 = torch.cat([first[None], x0])
                xb, Ub, tb, bs = self._run_batch(problem, x0, lo, hi, gen, None, max_steps=max_steps)
                st.n_restarts = int(x0.shape[0])
            else:
                bs_in, st.batch = st.batch, None
                xb, Ub, tb, bs = self._run_batch(problem, None, lo, hi, gen, None, state=bs_in, max_steps=max_steps)
            st.steps += int(self.last_stats.get("steps", 0))
            self.last_stats["steps"] = st.steps
            i = int(torch.argmin(Ub))
            self.best = Candidate(xb[i].detach().cpu().numpy().astype(np.float64), float(Ub[i]), int(tb[i]))
            st.batch, st.terminal = bs, bs is None
            n_restarts, stop = st.n_restarts, ("fixed" if bs is None else "max_steps")
            if bs is None:
                st.best_committed = self.best
        else:
            self.best = st.best_committed if st.batch is not None else st.best  # 새 실행이면 None(종전과 같음)
            since_improve, leg_steps, stop = st.since_improve, 0, "time"
            gdl = deadline  # 경사 재시작의 마감(격자를 켜면 앞당김)
            if lat is not None:
                gdl = t0 + (1.0 - lat.frac) * float(time_s)
            while True:
                rem = None if max_steps is None else int(max_steps) - leg_steps
                if st.batch is not None:  # 열린 재시작을 그 반복 상태에서 잇는다(13-2) — 재시작 수는 이미 셌다
                    bs_in, st.batch = st.batch, None
                    xb, Ub, tb, bs = self._run_batch(problem, None, lo, hi, gen, gdl, state=bs_in, max_steps=rem)
                else:
                    if st.n_restarts == 0 and first is not None:
                        x0 = first[None]
                    elif self.init == "vertex" and st.n_restarts >= 1:  # 15-1 (c): 재시작 r ≥ 1은 무작위 꼭짓점(r = 0은 종전)
                        x0 = self._vertex(lo, hi, gen)[None]
                    elif st.n_restarts == (0 if first is None else 1):
                        x0 = ((lo + hi) / 2)[None]
                    else:
                        x0 = (lo + (hi - lo) * torch.rand(lo.shape, generator=gen).to(lo.device))[None]
                    xb, Ub, tb, bs = self._run_batch(problem, x0, lo, hi, gen, gdl, max_steps=rem)
                    st.n_restarts += 1
                leg_steps += int(self.last_stats.get("steps", 0))
                cand = Candidate(xb[0].detach().cpu().numpy().astype(np.float64), float(Ub[0]), int(tb[0]))
                if lat is not None or self.topk_k > 0:  # 16-6: 격자 없이도 상위 k점 수집(국소 탐색 시작점용)
                    self._topk_push(st, cand.U, cand.x, lat.k if lat is not None else self.topk_k)
                if bs is not None:  # 끊긴 재시작: 확정 상태는 그대로, 중간 최선은 반환·통계용
                    st.batch, st.best_committed, st.since_improve = bs, self.best, since_improve
                    if self.best is None or cand.U < self.best.U:
                        self.best, since_improve = cand, 0
                        self._note_improve(st, st.n_restarts, t0, cand.U)  # 15-5: 끊긴 재시작의 중간 최선(기록 전용)
                    else:
                        since_improve += 1
                    if bs.get("reason") == "max_steps":
                        stop = "max_steps"
                    else:  # 마감: 종전 판정 순서(found 불가 → patience → time) 그대로
                        stop = "patience" if since_improve >= patience else "time"
                    break
                if self.best is None or cand.U < self.best.U:
                    self.best, since_improve = cand, 0
                    self._note_improve(st, st.n_restarts, t0, cand.U)  # 15-5: 개선 기록(기록 전용)
                else:
                    since_improve += 1
                if self.best.U <= 0:
                    stop, st.terminal = "found", True
                    break
                if since_improve >= patience:
                    stop, st.terminal = "patience", True
                    break
                if time.perf_counter() >= gdl:
                    stop = "time"
                    break
                if max_steps is not None and leg_steps >= int(max_steps):
                    stop = "max_steps"
                    break
            if st.batch is None:
                st.since_improve, st.best_committed = since_improve, self.best
            if lat is not None and stop == "time" and self.best.U > 0 and time.perf_counter() < deadline:
                stop = self._lattice_phase(problem, st, lo, hi, gen, deadline, lat, t0)
            st.steps += leg_steps
            self.last_stats["steps"] = st.steps
            n_restarts = st.n_restarts
        st.best, st.stop = self.best, stop
        if st.terminal:
            st.phase = "done"
        self.last_stats.update(
            {
                "name": self.name,
                "restarts": n_restarts,
                "time_s": st.elapsed_s + time.perf_counter() - t0,
                "U_best": self.best.U,
                "stop": stop,
                "time_budget_s": time_s,
            }
        )
        if mode == "time":  # 15-5: 개선 기록(고정 재시작 모드는 키 없음 — 종전 last_stats)
            self._history_stats(st)
        self._close_leg(st, gen, t0)
        return (self.best if self.best.U <= 0 else None), st

    def _lattice_phase(
        self,
        problem: Problem,
        st: AttackState,
        lo: torch.Tensor,
        hi: torch.Tensor,
        gen: torch.Generator,
        deadline: float,
        lat: LatticeConfig,
        t0: float | None = None,
    ) -> str:
        """15-3 phase 2: st.topk에서 lattice_search(원 마감까지) → 더 좋으면 self.best 교체. 반환 종료 사유
        found_lattice(U ≤ 0, terminal) | lattice_stall(시작점을 다 쓰고 시간이 남음) | time. last_stats["lattice"] = 격자 통계."""
        starts = [(x, U) for U, x in st.topk]
        eb = cap_batch(self.SAMPLE_BATCH, _fwd_numel(problem))  # -189: 원소 예산 상계(안 걸리면 SAMPLE_BATCH 그대로)
        xb, Ub, tb, ls = lattice_search(problem, starts, lo, hi, gen, deadline, lat, eval_batch=eb)
        if eb < self.SAMPLE_BATCH:
            ls["eval_batch_cap"] = eb  # 걸렸을 때만 키
        ls["k"], ls["frac"], ls["pix"], ls["U_grad"] = lat.k, lat.frac, lat.pix, float(self.best.U)  # U_grad = 경사 phase 최선
        ls["improved"] = bool(xb is not None and Ub < self.best.U)
        self.last_stats["lattice"] = ls
        if ls["improved"]:
            self.best = Candidate(xb, float(Ub), int(tb))
            if t0 is not None:  # 15-5: 격자 개선 기록(r = 그때까지의 재시작 수, 기록 전용)
                self._note_improve(st, st.n_restarts, t0, float(Ub))
        if self.best.U <= 0:
            st.terminal = True
            return "found_lattice"
        return "time" if ls["stop"] == "time" else "lattice_stall"

    @staticmethod
    def _note_improve(st: AttackState, r: int, t0: float, U: float) -> None:
        """15-5 기록 전용: 직전 기록보다 U가 작으면 st.history에 {"r", "t_s", "U"}를 덧붙인다(t_s = 모든 leg 누적 경과 초, 소수 3자리)."""
        U = float(U)
        if not st.history or U < st.history[-1]["U"]:
            st.history.append({"r": int(r), "t_s": round(st.elapsed_s + time.perf_counter() - t0, 3), "U": U})

    def _history_stats(self, st: AttackState) -> None:
        """15-5: 시간 예산 모드 last_stats에 history(사본)·last_improve_r·last_improve_s(마지막 기록의 r·t_s, 없으면 None)."""
        last = st.history[-1] if st.history else None
        self.last_stats.update(
            {
                "history": [dict(h) for h in st.history],
                "last_improve_r": None if last is None else last["r"],
                "last_improve_s": None if last is None else last["t_s"],
            }
        )

    def _close_leg(self, st: AttackState, gen: torch.Generator, t0: float) -> None:
        """leg 끝(13-2): cpu Generator 상태·누적 시간·leg 수·last_stats 사본을 state에 남긴다(반환값·last_stats는 바꾸지 않음)."""
        st.gen_state = gen.get_state()
        st.elapsed_s += time.perf_counter() - t0
        st.legs += 1
        st.stats = dict(self.last_stats)

    @staticmethod
    def _topk_push(st: AttackState, U: float, x: np.ndarray, k: int) -> None:
        """15-3: (U, x)를 st.topk(U 오름차순 ≤ k개, 같은 x는 한 번)에 넣는다."""
        if any(np.array_equal(x, x2) for _, x2 in st.topk):
            return
        st.topk.append((float(U), x))
        st.topk.sort(key=lambda e: e[0])
        del st.topk[k:]

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        raise NotImplementedError


def grad_of(problem: Problem, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(∇ₓ Σ U, U, term) — 표본별로 독립이라 합의 경사 = 각 표본의 경사."""
    x = x.detach().requires_grad_(True)
    U, term = objective(problem, x)
    (g,) = torch.autograd.grad(U.sum(), x)
    return g, U.detach(), term
