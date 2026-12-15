"""추상화 공통부: Inter · BoundResult · Abstraction, DAG 구간 순전파(IBP 규칙), DAG 되밀기(CROWN 규칙), 목적 행 처리.

보장하는 것: 실수 산술에서 모든 x∈B에 대해 m(x) ≥ L (L = min_k maxᵢ L_{k,i}); 되밀기는 위상 역순으로 방문하며 한 텐서를 여러 노드가
  소비하면 계수를 합산(Add2는 복사)하고, 불안정 ReLU는 하한선 αz(α=0 기본) / 상한선 λ(z−l)로 완화한다. 계산은 float64(기본, DTYPE); 되밀기는 `dtype` 옵션으로
  float32도 가능하며(층별 중간 구간 조이기용, H3-1) 그때는 호출자가 여유(pad)를 더해야 한다. 되밀기의 sense="upper"(순서 9e)는 같은
  경로·같은 완화 계수에서 선택만 바꿔 행별 선형 **상한**(모든 x∈B: Cᵢ·y − dᵢ ≤ Λ̄ᵢ·x + c̄ᵢ)을 낸다; 기본 "lower" 경로는 9e 이전과 비트 동일.
  텐서 장치(순서 8f, HANDOFF-05 §6.1)는 이 모듈의 DEVICE 하나(set_device)로 정하고 tt()·장치 상수 생성이 모두 그것을 따른다 — 기본 cpu는
  종전과 같은 연산 순서·dtype이라 결과가 비트 동일하다(test_device_cpu_identical).
  배치 되밀기(순서 10-1, InterStack): K개 조각을 Λ (K·R, …) 한 텐서로 되밀어도 조각 k의 행은 조각 k의 l·u·α·β만 쓰므로 각 조각의 보장이
  그대로 성립한다; Inter(또는 K = 1 스택)를 주면 현행 식 그대로(비트 동일, test_batch_k1_identical_bound).
  decisive_row·slim_bound(순서 13-4 F9b-3): L 결정 행 계산은 decisive_row 한 곳; slim_bound는 값을 바꾸지 않고 A·lam_relu를 그 행 하나의
  독립 사본으로 줄인 보관용 BoundResult(row 필드)를 만든다(L·L_rows·α·β 공유).
  MEM_ELEMS·graph_max_numel·cap_batch(DECISIONS -189): "개수 × 활성 크기" 묶음을 원소 예산 안으로 상계 — 행·표본 수만 줄이고 값의 식은 같다.
보장하지 않는 것: float32 실행 결과와의 비트 단위 일치(Result.scope.arithmetic 참고), float32 되밀기의 반올림 오차 상계, 촘촘함(tightness),
  cuda 결과가 cpu 결과와 비트 동일함(커널·합산 순서가 다르다 — 같은 건전성 규칙의 다른 반올림), K > 1 배치 결과가 조각별 결과와
  비트 동일함(배치 모양에 따른 커널·합산 순서 차이 — float64 상대 1e-12 이내를 시험, test_batch_equivalence).

Basis
  Literature: Gowal, S. et al. (2018). On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models (IBP).
    arXiv:1810.12715 (§3: interval propagation through affine layers and monotone activations).
    Zhang, H., Weng, T.-W., Chen, P.-Y., Hsieh, C.-J., Daniel, L. (2018). Efficient Neural Network Robustness Certification with
    General Activation Functions (CROWN). NeurIPS 2018. arXiv:1811.00866 (§3: backward propagation of linear bounds).
    Wang, S. et al. (2021). Beta-CROWN: Efficient Bound Propagation with Per-neuron Split Constraints for Complete and Incomplete
    Neural Network Verification. NeurIPS 2021. arXiv:2103.06624 (β injection of split constraints into the backward pass).
    Xu, K. et al. (2020). Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond (auto_LiRPA).
    NeurIPS 2020. arXiv:2002.12920 (bound propagation on a general computation graph, DAG).
  Our variant: the DAG backward pass sums coefficients at join tensors (a tensor with several consumers).
    InterStack batching lets K domains share one Λ tensor. sense="upper" gives a linear upper bound on the same path.
    A cone mask restricts tightening to neurons that reach the objective. Op rules live in abstraction/ops/ (registry).
  Reference code: auto_LiRPA — idea only, no code copied.
  History: 순서 2, 7-0, 8b, 8d, 8f, 9e, 9-C, 9-α-1, 10-0, 10-1, 13-4 (F9b-3), 14-0~14-2, 16e-3, 17-1 (R1); H3-1.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import torch

from nn_verifier.abstraction.ops.registry import REGISTRY, on_register, ops_where, spec_of
from nn_verifier.model.graph import Graph, Node, apply_node, weight_tensor
from nn_verifier.spec.types import Box, Problem

DTYPE = torch.float64


# ---------------------------------------------------------------- 텐서 장치 (순서 8f)

DEVICE = torch.device("cpu")  # 되밀기·순전파·공격 텐서가 만들어지는 장치. 바꾸는 곳은 set_device 하나
_DEVICE_RE = re.compile(r"^(cpu|cuda(:\d+)?)$")


class NoCuda(RuntimeError):
    """cuda 장치를 요청했는데 CUDA가 없음(또는 그 번호의 장치가 없음) — run_instance가 error 판정(reason no_cuda)으로 바꾼다."""


def parse_device(name: str | torch.device | None) -> torch.device:
    """ "cpu" | "cuda" | "cuda:N"(대소문자·앞뒤 공백 무시) → torch.device. 그 밖의 문자열은 ValueError. CUDA 존재는 보지 않는다."""
    if isinstance(name, torch.device):
        name = str(name)
    s = "cpu" if name is None else str(name).strip().lower()
    if not _DEVICE_RE.match(s):
        raise ValueError(f"device must be 'cpu', 'cuda' or 'cuda:N', got {name!r}")
    return torch.device(s)


def set_device(name: str | torch.device | None = "cpu") -> torch.device:
    """모듈 장치 DEVICE를 바꾸고 돌려준다. cuda인데 torch.cuda.is_available()이 False이거나 번호가 장치 수 이상이면 NoCuda
    (DEVICE는 바꾸지 않는다). "cuda"(번호 없음)는 현재 cuda 장치 번호로 고정한다(env에 기록할 이름이 하나로 정해지게)."""
    global DEVICE
    dev = parse_device(name)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise NoCuda(
                f"device {str(dev)!r} requested but torch.cuda.is_available() is False (torch {torch.__version__}, CUDA build {torch.version.cuda})"
            )
        n = torch.cuda.device_count()
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        if idx >= n:
            raise NoCuda(f"device {str(dev)!r} requested but only {n} CUDA device(s)")
        dev = torch.device("cuda", idx)
        force_exact_cuda()  # 10-0 (a), DECISIONS -114: TF32·cuDNN 자동 튜닝 끔(cpu 경로 불변)
    DEVICE = dev
    return dev


# 10-0 (a)(HANDOFF-10, DECISIONS -114): CUDA에서 float32 matmul·conv가 TF32(가수 10비트)로 내려가면 조이기 반올림 오차가 pad(2e-5)를
# 넘을 수 있다. set_device("cuda")가 아래를 강제하고, Result.scope.arithmetic에 cuda_arithmetic_note()를 덧붙인다(F8·#9-α-4 결과는 모두
# Colab 기본값(allow_tf32 matmul False·cudnn True)에서 나왔다 — 이 강제는 cudnn 쪽만 실제로 바꾼다).
CUDA_EXACT = {"allow_tf32_matmul": False, "allow_tf32_cudnn": False, "cudnn_benchmark": False}


def force_exact_cuda() -> dict:
    """torch.backends의 TF32·cudnn.benchmark 플래그를 CUDA_EXACT로 맞추고 적용된 값을 돌려준다. CUDA가 없는 빌드에서도 안전(플래그만)."""
    torch.backends.cuda.matmul.allow_tf32 = CUDA_EXACT["allow_tf32_matmul"]
    torch.backends.cudnn.allow_tf32 = CUDA_EXACT["allow_tf32_cudnn"]
    torch.backends.cudnn.benchmark = CUDA_EXACT["cudnn_benchmark"]
    return cuda_flags()


def cuda_flags() -> dict:
    return {
        "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
    }


def cuda_arithmetic_note(dev: torch.device | None = None) -> str:
    """scope.arithmetic 덧붙임 문구. 장치가 cuda가 아니면 빈 문자열(cpu 경로의 scope 문자열은 종전과 같다)."""
    dev = DEVICE if dev is None else dev
    if dev.type != "cuda":
        return ""
    f = cuda_flags()
    return (
        ("tf32 off" if not (f["allow_tf32_matmul"] or f["allow_tf32_cudnn"]) else "tf32 ON")
        + (", cudnn benchmark off" if not f["cudnn_benchmark"] else ", cudnn benchmark ON")
        + " (cuda)"
    )


def get_device() -> torch.device:
    """현재 모듈 장치(다른 모듈은 `from … import DEVICE`로 묶지 말고 이것을 호출 시점에 부른다)."""
    return DEVICE


def release_device_memory() -> None:
    """CUDA OOM 뒤 재시도 직전 정리(순서 13-4 F9b-2): gc.collect()로 순환 참조(실패한 호출의 traceback 프레임 등)를 끊고
    torch.cuda.empty_cache()로 캐시 블록을 돌려준다. CUDA를 초기화하지 않은 프로세스(cpu)에서 empty_cache는 아무 일도 하지 않는다.
    호출자는 except 블록 **밖**에서 부른다 — except 안에서는 처리 중인 예외(sys.exc_info)의 traceback이 실패한 프레임의 텐서를 붙잡고 있다."""
    import gc

    gc.collect()
    torch.cuda.empty_cache()


# 원소 예산(DECISIONS -189): "개수 × 활성 크기" 텐서 하나의 원소 수 상한 = 2^28(float32 1 GiB). 오늘 통과하는 가장 큰 경우
# (층별 조이기 1,024행 × 2^18)와 같게 잡아 기존 벤치마크에서는 상계가 걸리지 않는다. 시험은 base.MEM_ELEMS를 monkeypatch한다.
MEM_ELEMS = 1 << 28
_NUMEL_CACHE: dict[int, tuple] = {}  # id(shapes) → (shapes, input_shape, n_max) — graph_max_numel 기억(작게 유지)


def graph_max_numel(graph: Graph) -> int:
    """그래프 텐서 중 가장 큰 원소 수 = max(prod(input_shape), prod(shapes[t]) …)(모양은 배치 1). 모양이 정수가 아닌 텐서는 건너뛴다.
    DECISIONS -189 원소 예산 상계(cap_batch)의 n_max. intermediate·공격은 domain마다 불릴 수 있으므로(입력 분할 BaB) shapes 객체 단위로
    기억한다(#18-G5a act_ops 교훈: domain당 재계산 금지) — 키 = id(shapes), 값에 shapes 강한 참조를 같이 둬 id 재사용을 막는다. Graph에
    필드는 더하지 않는다(dataclasses.replace(g, output_name=…)는 같은 shapes 객체를 공유하므로 그대로 적중)."""
    hit = _NUMEL_CACHE.get(id(graph.shapes))
    if hit is not None and hit[0] is graph.shapes and hit[1] == tuple(graph.input_shape):
        return hit[2]
    best = 1
    for s in (graph.input_shape, *graph.shapes.values()):
        try:
            best = max(best, int(np.prod([int(d) for d in s])))
        except (TypeError, ValueError):
            continue
    if len(_NUMEL_CACHE) >= 16:  # 그래프 몇 개(원·재작성)만 오간다 — 넘치면 비운다
        _NUMEL_CACHE.clear()
    _NUMEL_CACHE[id(graph.shapes)] = (graph.shapes, tuple(graph.input_shape), best)
    return best


def cap_batch(b: int, n_max: int, budget: int | None = None) -> int:
    """묶음 크기 상계 = max(1, min(b, budget // n_max)); budget 기본 = 호출 시점의 MEM_ELEMS.
    근거: DECISIONS -189; 자원 봉투 (1): 메모리는 K·chunk에 비례; 우리 변형(문헌 기법 아님 — 묶음 크기 상계일 뿐, bound 값·건전성에 영향
    없음: 행·표본은 서로 독립). 상계가 걸리지 않으면(반환 == b) 호출자는 종전 경로 그대로 돈다."""
    budget = MEM_ELEMS if budget is None else int(budget)
    return max(1, min(int(b), budget // max(1, int(n_max))))


def device_name(dev: torch.device | None = None) -> str:
    """Result.env.device 문자열: "cpu" 또는 "cuda:N <장치 이름>"."""
    dev = DEVICE if dev is None else dev
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        return f"cuda:{idx} {torch.cuda.get_device_name(idx)}"
    return str(dev)


@dataclass
class Inter:
    bounds: dict[str, tuple[np.ndarray, np.ndarray]]  # 텐서 이름 → (l, u), 모양 = 배치 1 텐서 모양. 입력은 graph.input_name
    stats: dict = field(default_factory=dict)  # 방식(ibp|crown)·원뿔·층별 불안정 전/후·행 수·시간 (순서 4, payload stats.inter)


@dataclass
class InterStack:
    """K개 조각의 중간 구간을 한 배치로 쌓은 것(순서 10-1, HANDOFF-10 §2.1·사양 batching-10-1 §1): ReLU 입력 텐서 이름 → (l, u),
    각각 모양 (K, *shape)(shape = Inter.bounds[t][0].shape, 배치 1 텐서 모양). backward(_back_relu)가 읽는 것은 ReLU 입력뿐이라 그것만 담는다.
    조각 k의 구간은 [k] 원소다. Inter 하나는 K = 1 스택과 같다(of([inter])는 원소 복사 없이 l[None] view)."""

    bounds: dict[str, tuple[np.ndarray, np.ndarray]]
    K: int

    @staticmethod
    def of(inters: list[Inter], names: list[str] | None = None) -> "InterStack":
        """inters(K개)를 np.stack으로 쌓는다. names: 담을 텐서 이름(보통 relu_inputs(graph)) — None이면 inters[0]의 모든 키."""
        if not inters:
            raise ValueError("InterStack.of needs at least one Inter")
        keys = list(names) if names is not None else list(inters[0].bounds)
        if len(inters) == 1:
            b = inters[0].bounds
            return InterStack({t: (np.asarray(b[t][0])[None], np.asarray(b[t][1])[None]) for t in keys}, 1)
        return InterStack({t: (np.stack([i.bounds[t][0] for i in inters]), np.stack([i.bounds[t][1] for i in inters])) for t in keys}, len(inters))


def inter_k(inter: Any) -> int:
    """backward에 넘긴 중간 구간의 조각 수 K: InterStack이면 그 K, Inter(또는 그 밖)면 1."""
    return inter.K if isinstance(inter, InterStack) else 1


@dataclass
class BoundResult:
    L: float
    exact: bool = False
    x_star: np.ndarray | None = None
    L_rows: np.ndarray | None = None  # 모든 목적의 행별 하한(목적 순서대로 이어 붙임)
    A: np.ndarray | None = None  # CROWN: 입력 계수 (rows, input_dim)
    alpha: Any = None  # CROWN: ReLU 입력 텐서 이름 → α 텐서(불안정 자리만 의미), 순서 4
    beta: Any = None  # CROWN: {Split: β ≥ 0}, 순서 4
    relevance: np.ndarray | None = None
    out_set: Any | None = None
    lam_relu: dict | None = None  # CROWN: ReLU 입력 텐서 이름 → 완성된 Λ (rows, *shape) — 분할 점수용(순서 4 추가 필드)
    row: int | None = None  # 순서 13-4 F9b-3: None = A·lam_relu 전체 행; 정수 = slim_bound가 그 행 하나만 남긴 사본((1, …))
    A_abs_sum: np.ndarray | None = (
        None  # 순서 19-2d(-204): Σ_r |A_r| (input_dim,) float64 — 요청했을 때만(InputBisect score="sum"); 얇은 사본이 전 행 A 대신 듦
    )


class Abstraction:
    name: str = "base"
    engine: str = "scratch"  # Result.scope.engine(HANDOFF-08-L F14-1): 스크래치 = 기준·건전 경로, lirpa = "auto_LiRPA <커밋>"

    def bound(self, problem: Problem, domain: Any | None, inter: Inter | None) -> BoundResult:
        raise NotImplementedError


def inter_for(domain: Any | None, inter: Inter | None) -> Inter | None:
    """조각이 쓸 중간 구간(H5-5, HANDOFF-05 §2.1·§4.2): 조각 자신의 것(`domain.inter`, 입력 분할 자식이 prepare를 다시 돌린 결과)이 있으면
    그것, 없으면 부모/뿌리 것(inter). 되밀기·분할 점수·β가 모두 이 접근자를 거친다(핵심 계산을 복사하지 않기 위해 한 곳).
    순서 8d: `domain.inter_override`(텐서 이름 → (평탄 색인, l, u), 조각별 부분 재조이기의 얇은 사본)가 비어 있지 않으면 그 기준 Inter 위에
    덧씌운 새 Inter를 돌려준다(overlay_inter; l = max, u = min이라 결과 ⊆ 기준). 만든 Inter는 `domain.inter_cache`에 (기준, override, 결과)로
    두어 같은 조각의 반복 조회(bound·분할 점수)가 다시 만들지 않는다 — override dict는 **바꿔 끼우기만 하고 제자리 수정하지 않는다**는 규약
    (`is` 비교로 무효화). override가 없으면 기준 객체를 그대로 돌려준다(현행과 동일)."""
    own = getattr(domain, "inter", None) if domain is not None else None
    base = own if own is not None else inter
    ov = getattr(domain, "inter_override", None) if domain is not None else None
    if not ov or base is None:
        return base
    cache = getattr(domain, "inter_cache", None)
    if cache is not None and cache[0] is base and cache[1] is ov:
        return cache[2]
    out = overlay_inter(base, ov)
    domain.inter_cache = (base, ov, out)
    return out


def overlay_inter(base: Inter, override: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Inter:
    """base 위에 override(텐서 이름 → (평탄 색인 idx, l, u))를 덧씌운 Inter: 덧씌운 텐서만 배열을 복사하고 idx 자리를
    l ← max(l_base, l), u ← min(u_base, u)로 바꾼다(교집합 — override가 base보다 넓어도 base보다 넓어지지 않는다). 나머지 텐서는
    base 배열을 공유한다. stats는 base 것 그대로."""
    bounds = dict(base.bounds)
    for t, (idx, lo, hi) in override.items():
        l, u = (a.copy() for a in base.bounds[t])
        lf, uf = l.reshape(-1), u.reshape(-1)
        idx = np.asarray(idx, dtype=np.int64)
        lf[idx] = np.maximum(lf[idx], lo)
        uf[idx] = np.minimum(uf[idx], hi)
        bounds[t] = (l, u)
    return Inter(bounds, base.stats)


def box_for(domain: Any | None, problem: Problem) -> Box:
    """조각의 입력 상자: 조각이 있으면 domain.box(입력 분할로 좁아질 수 있음), 없으면 problem.input_set."""
    box = getattr(domain, "box", None) if domain is not None else None
    return box if box is not None else problem.input_set


# ---------------------------------------------------------------- 목적 행


def stack_objectives(problem: Problem) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """모든 Objective의 행을 쌓는다 → C (R, out_dim), d (R,), term (R,) (행이 속한 항 번호)."""
    if not problem.objectives:
        raise ValueError("problem has no objectives")
    C = np.concatenate([o.C for o in problem.objectives])
    d = np.concatenate([o.d for o in problem.objectives])
    term = np.concatenate([np.full(o.rows, k) for k, o in enumerate(problem.objectives)])
    return C, d, term


def combine_rows(L_rows: np.ndarray, term: np.ndarray) -> float:
    """항 k 안에서는 max(05 §2.1), 항 사이(논리합 = 모든 항이 성립해야 verified)는 min."""
    return float(min(L_rows[term == k].max() for k in np.unique(term)))


def decisive_row(L_rows: np.ndarray, term: np.ndarray) -> int:
    """L을 결정한 행(분할 점수 Λ·후보점 꼭짓점이 쓰는 행, 순서 13-4 F9b-3에서 split.scores·loop._candidates의 같은 식을 한 곳으로):
    항별 max가 가장 작은 항(동점이면 np.unique 순서상 앞 항 — argmin 첫 값) 안에서 L_rows 최대 행(동점이면 앞 행 — argmax 첫 값)."""
    L_rows = np.asarray(L_rows)
    terms = np.unique(term)
    worst = terms[np.argmin([L_rows[term == t].max() for t in terms])]
    return int(np.argmax(np.where(term == worst, L_rows, -np.inf)))


def coef_abs_sum(A) -> np.ndarray:
    """Σ_r |A_r| (input_dim,), float64 — 전 목적 행의 CROWN 입력 계수 절댓값 합(순서 19-2d, 축 점수 "sum"용). crown.bound_batch(coef_sum=True)·
    slim_bound(abs_sum=True)·split.InputBisect.sum_coef가 모두 이 함수 하나로 계산한다 — 같은 (R, n) 배열이면 경로와 무관하게 같은 숫자."""
    A = np.asarray(A)
    return np.abs(A.reshape(A.shape[0], -1).astype(np.float64)).sum(axis=0)


def slim_bound(br: "BoundResult", row: int, keep_full: bool = False, abs_sum: bool = False) -> "BoundResult":
    """보관용 얇은 사본(순서 13-4 F9b-3): A와 lam_relu[t]를 행 `row` 하나((1, …) — 독립 사본, 큰 부모 배열을 붙잡는 view가 아님)만 남기고
    row 필드에 그 행 번호를 적는다. L·L_rows·alpha·beta·exact·x_star 등 나머지는 같은 객체를 그대로 공유한다(얕은 사본).
    keep_full이면(또는 이미 얇거나 L_rows가 없으면) br를 그대로 돌려준다. 값은 바꾸지 않는다 — 소비자(split.scores·loop._candidates)는
    row가 있으면 0번 행을 읽고 row == decisive_row(L_rows, term)를 확인한다(같은 숫자 → 판정·트리 비트 동일).
    abs_sum(순서 19-2d, 기본 False = 종전과 같은 객체·값): True면 전 행 A를 버리기 전에 A_abs_sum = coef_abs_sum(A) (input_dim,)를 남긴다
    (이미 있으면 그대로) — 열린 domain이 드는 것은 벡터 하나라 메모리가 목적 행 수 R에 비례하지 않는다."""
    if keep_full or br.row is not None or br.L_rows is None:
        return br
    if abs_sum and br.A_abs_sum is None and br.A is not None:
        br = dataclasses.replace(br, A_abs_sum=coef_abs_sum(br.A))
    A = None if br.A is None else np.asarray(br.A)[row : row + 1].copy()
    lam = None if br.lam_relu is None else {t: np.asarray(v)[row : row + 1].copy() for t, v in br.lam_relu.items()}
    return dataclasses.replace(br, A=A, lam_relu=lam, row=int(row))


# ---------------------------------------------------------------- 선형 op 도우미


def tt(a: np.ndarray, dtype: torch.dtype | None = None, device: torch.device | None = None) -> torch.Tensor:
    """numpy → torch(dtype 기본 DTYPE, 장치 기본 DEVICE). cpu에서는 종전 torch.as_tensor와 같은 값·dtype."""
    return torch.as_tensor(np.asarray(a), dtype=dtype or DTYPE, device=DEVICE if device is None else device)


def _abs_param(p: dict, key: str) -> np.ndarray:
    """|p[key]|를 params에 한 번만 만들어 둔다(값은 np.abs 그대로 — 매 호출 새 배열이면 cuda에서 weight_tensor 캐시가 듣지 않음).
    p[key]가 다른 객체로 바뀌어 끼워지면 다시 만든다."""
    c = p.get("_abs_" + key)
    if c is None or c[0] is not p[key]:
        c = (p[key], np.abs(p[key]))
        p["_abs_" + key] = c
    return c[1]


def apply_abs(node: Node, r: torch.Tensor) -> torch.Tensor:
    """선형 op의 |W|로 반폭을 전파(상수항 없음). AvgPool·Pad·Reshape 등 음이 아닌 선형 op는 그대로. 장치는 r을 따른다."""
    p = node.params
    if node.op in ("Gemm", "MatMul", "Conv", "ConvTranspose"):  # 14-2: ConvTranspose도 |W|(선형, 상수항 없음)
        return apply_node(Node(node.name, node.op, node.inputs, {**p, "W": _abs_param(p, "W")}), [r], bias=False)
    if node.op == "Affine":
        return r * weight_tensor(_abs_param(p, "scale"), DTYPE, r.device)
    if node.op == "MatMulLeft":  # F1-B: |W| @ r
        return apply_node(Node(node.name, node.op, node.inputs, {**p, "W": _abs_param(p, "W")}), [r], bias=False)
    if node.op == "Concat":  # F1-B: 다중 입력 — 호출 측(interval_forward·zono·receptive_next) 분기가 처리
        raise TypeError("apply_abs takes one input; Concat is handled by its callers")
    return apply_node(node, [r], bias=False)


def _sum_to(t: torch.Tensor, shape: tuple) -> torch.Tensor:
    """브로드캐스트로 커진 계수를 입력 모양(행 축 제외)으로 합산."""
    while t.dim() > len(shape) + 1:
        t = t.sum(dim=1)
    for i, s in enumerate(shape):
        if s == 1 and t.shape[i + 1] != 1:
            t = t.sum(dim=i + 1, keepdim=True)
    return t


def _pad_rows(G: torch.Tensor, k: int) -> torch.Tensor:
    """조노토프 생성자 G를 0행으로 채워 k행으로(Add2·Concat 규칙과 zono가 공유; 17-1 R1에서 zono.py에서 옮김 — ops/가 zono를 import하면 순환)."""
    return G if G.shape[0] == k else torch.cat([G, G.new_zeros(k - G.shape[0], *G.shape[1:])])


# ---------------------------------------------------------------- DAG 구간 순전파 (IBP)


def interval_forward(graph: Graph, box: Box) -> Inter:
    """위상 순서로 모든 텐서의 (l, u). 선형 op는 중심·반폭 형식(c' = f(c), r' = |f|(r)); 등록된 ibp 규칙이 있는 op(ops/: Add2 구간 합,
    Concat 이어 붙이기, Relu clamp …)는 그 규칙."""
    shape = graph.input_shape
    lo, hi = tt(box.lo).reshape(shape), tt(box.hi).reshape(shape)
    b: dict[str, tuple[torch.Tensor, torch.Tensor]] = {graph.input_name: (lo, hi)}
    for n in graph.order:
        node = graph.nodes[n]
        spec = REGISTRY.get(node.op)  # 17-1 R1: 등록된 op는 자기 IBP 규칙(Relu·Sigmoid·Add2·Concat·Mul2), 없으면 아래 선형 generic
        if spec is not None and spec.ibp is not None:
            b[n] = spec.ibp(node, b, graph)
        else:
            l, u = b[node.inputs[0]]
            c, r = (l + u) / 2, (u - l) / 2
            c2, r2 = apply_node(node, [c]), apply_abs(node, r)
            b[n] = (c2 - r2, c2 + r2)
    return Inter({k: (l.cpu().numpy(), u.cpu().numpy()) for k, (l, u) in b.items()})


# ---------------------------------------------------------------- DAG 되밀기 (CROWN)
# 규칙: (node, Λ_out (R, *out), inter, graph, opts) → ([Λ_in 각 입력], 상수항 기여 (R,))


def _bias_term(lam: torch.Tensor, b: np.ndarray) -> torch.Tensor:
    return (lam * weight_tensor(b, lam.dtype, lam.device)).reshape(lam.shape[0], -1).sum(1)


def _crop(t: torch.Tensor, pads: tuple, in_hw: tuple) -> torch.Tensor:
    top, left = pads[0], pads[1]
    return t[..., top : top + in_hw[0], left : left + in_hw[1]]


def _back_act(node, lam, inter, graph, opts, relax=None):
    """활성 함수 되밀기(H-14 14-1 일반화: 종전 _back_relu의 식을 relax()가 주는 네 계수로). relax(l, u, alpha) → (하한 기울기 lam_lo,
    하한 절편 icpt_lo | None, 상한 기울기 lam_up, 상한 절편 icpt_up): 모든 z ∈ [l, u]에서 lam_lo·z + icpt_lo ≤ act(z) ≤ lam_up·z + icpt_up.
    완화 선택은 opts["sense"](backward 참고). "lower"(기본): 양의 계수는 하한선, 음의 계수는 상한선 — 상수항에 Λ⁻·icpt_up(+ Λ⁺·icpt_lo) 누적.
    "upper"(순서 9e): 반대로 양의 계수는 상한선(상수항 Λ⁺·icpt_up + Λ⁻·icpt_lo), 음의 계수는 하한선.
    ReLU(relax = _relu_relax): icpt_lo = None이라 그 항이 생략되어 계산 그래프·커널 순서가 종전 _back_relu와 같다(비트 동일, H-14 §2.1;
    test_act_relu_identical). Sigmoid(relax = sigmoid_relaxation): 절편 둘 다 있음.
    opts["alpha"]: 스칼라(모든 층 공통; Sigmoid는 무시하고 0.5) 또는 {활성 입력 텐서 이름: α 텐서}. ReLU는 어떤 α ∈ [0, 1]이든 αz ≤ ReLU(z),
    Sigmoid는 α가 접점 범위 안 매개변수라 둘 다 건전하다. α 텐서 모양은 층 shape(또는 shape[1:]) — 모든 행 공통 — 또는 (R, *shape[1:]) —
    행별 α(순서 9-α-1 F10-α); relax가 broadcast한다.
    순서 10-1(배치): inter가 InterStack(K개 조각)이면 Λ는 (K·R, *shape[1:])(조각 k의 행 = [k·R, (k+1)·R)), l·u는 (K, *shape), α 텐서는 선두
    축 K — (K, *shape) 또는 (K, R, *shape[1:]). K > 1이면 Λ를 (K, R, …), l·u·α를 (K, 1|R, …)로 reshape해 같은 식을 broadcast하고 (K·R, …)로
    되돌린다. K == 1이면 reshape 없이 아래 현행 식 그대로(비트 동일 — reduce 모양이 바뀌면 커널이 달라질 수 있어서)."""
    if relax is None:  # 17-1 R1: default = ReLU relaxation, now in ops/relu.py (lazy import: ops modules import base)
        from nn_verifier.abstraction.ops.relu import _relu_relax as relax
    stack = isinstance(inter, InterStack)
    K = inter.K if stack else 1
    l, u = inter.bounds[node.inputs[0]]
    alpha = opts.get("alpha", 0.0)
    if isinstance(alpha, dict):
        alpha = alpha.get(node.inputs[0], 0.0)
    upper = opts.get("sense", "lower") == "upper"
    if K == 1:  # 현행 식(K = 1 비트 동일 규칙)
        if stack:  # (1, *shape) → shape (view), α는 선두 K = 1 축을 뺀 view
            l, u = l[0], u[0]
            if isinstance(alpha, torch.Tensor):
                alpha = alpha.reshape(alpha.shape[1:])
        l, u = (tt(a, lam.dtype, lam.device) for a in (l, u))
        lam_lo, icpt_lo, lam_up, icpt_up = relax(l, u, alpha)
        pos, neg = lam.clamp(min=0), lam.clamp(max=0)
        if upper:
            new = pos * lam_up + neg * lam_lo
            c = pos * icpt_up
            if icpt_lo is not None:
                c = c + neg * icpt_lo
            return [new], c.reshape(lam.shape[0], -1).sum(1)
        new = pos * lam_lo + neg * lam_up
        c = neg * icpt_up
        if icpt_lo is not None:
            c = c + pos * icpt_lo
        return [new], c.reshape(lam.shape[0], -1).sum(1)
    # K > 1: Λ (K·R, *s) → (K, R, *s); l·u (K, *shape) → (K, 1, *s); α (K, *shape) → (K, 1, *s) | (K, R, *s) → (K, R, *s)
    KR, s = lam.shape[0], tuple(lam.shape[1:])
    R = KR // K
    l, u = (tt(a, lam.dtype, lam.device).reshape(K, 1, *s) for a in (l, u))
    if isinstance(alpha, torch.Tensor):
        per = int(np.prod(s))
        if alpha.numel() == K * per:
            alpha = alpha.reshape(K, 1, *s)
        elif alpha.numel() == K * R * per:
            alpha = alpha.reshape(K, R, *s)
        else:
            raise ValueError(f"batched alpha for {node.inputs[0]!r} must have K={K} leading rows, got shape {tuple(alpha.shape)}")
    lam_lo, icpt_lo, lam_up, icpt_up = relax(l, u, alpha)
    lam3 = lam.reshape(K, R, *s)
    pos, neg = lam3.clamp(min=0), lam3.clamp(max=0)
    if upper:
        new = pos * lam_up + neg * lam_lo
        c = pos * icpt_up
        if icpt_lo is not None:
            c = c + neg * icpt_lo
        const = c.reshape(KR, -1).sum(1)
    else:
        new = pos * lam_lo + neg * lam_up
        c = neg * icpt_up
        if icpt_lo is not None:
            c = c + pos * icpt_lo
        const = c.reshape(KR, -1).sum(1)
    return [new.reshape(KR, *s)], const


BACKWARD: dict[str, Callable] = {}  # 17-1 R1: op → crown 규칙. 모두 ops/의 등록에서 채운다(아래 on_register 훅)


# 17-1 R1: 등록된 op의 crown 규칙은 등록 시점에 BACKWARD로(어느 모듈이 먼저 import되어도 같은 결과; ops/registry.on_register).
on_register(lambda spec: BACKWARD.__setitem__(spec.name, spec.crown) if spec.crown is not None else None)


# 순전파(IBP·조노토프)는 등록된 ibp·zono 규칙이 없는 op를 apply_node/apply_abs(선형)로 처리 — 규칙 존재는 test_support_matrix의 실행 검사가 확인.
# 선택 op(Slice·Gather·Transpose)의 selection_index·_back_select는 ops/_select.py(17-1 R1), SELECT_OPS는 아래 __getattr__.


def backward(graph: Graph, C: np.ndarray, d: np.ndarray, inter: Inter, record: dict | None = None, **opts) -> tuple[torch.Tensor, torch.Tensor]:
    """출력 목적 Λ = C에서 입력까지 되밀기. 반환 (Λ_in (R, *input_shape[1:]), 상수항 c (R,)) —
    모든 x∈B: Cᵢ·y(x) − dᵢ ≥ Λ_in,ᵢ·x + cᵢ (행별). 합류 텐서는 소비자들의 계수를 합산한 뒤 통과.

    opts["alpha"]: ReLU 하한 기울기(스칼라 또는 층별 텐서 dict — 텐서는 층 shape 또는 행별 (R, *shape[1:]), _back_relu 참고).
    opts["beta"]: {텐서 이름 z: (idx LongTensor, sign Tensor, β Tensor)} — 분할 조건 sign·z_j ≥ 0이 성립하는 조각에서
      f ≥ f − β_j·sign·z_j (β ≥ 0)이므로, z의 계수가 완성된 뒤 그 노드를 통과하기 직전에 Λ_z[:, j] += −β_j·sign을 더한다(β-CROWN).
    record: {ReLU 입력 텐서 이름: None}을 주면 그 ReLU의 **출력**에 걸린 완성된 Λ(완화 계수를 곱하기 전, β 주입 전)를 채워
      돌려준다 — 분할 점수(절편 기여 Λ⁻·λ·l)와 원뿔 검산용.
    opts["dtype"]: 되밀기 산술(기본 DTYPE=float64). float32면 가중치·중간 구간·계수를 모두 float32로 계산한다(H3-1: 층별
      조이기용; 반올림이 구간을 좁힐 수 있으므로 호출자가 여유를 더한다). C·d가 torch 텐서면 그대로 쓴다(미분 가능).
    opts["sense"](순서 9e): "lower"(기본, 위 보장) | "upper" — 같은 경로로 **상한**: 모든 x∈B에서 Cᵢ·y(x) − dᵢ ≤ Λ_in,ᵢ·x + cᵢ.
      선형 op 규칙은 부호와 무관하고 바뀌는 것은 ReLU 완화 선택(_back_relu)과 β 주입 부호(+β·sign: 조각에서 f ≤ f + β·sign·z)뿐이다.
      −backward(−C, −d)와 같은 값이다(test_cand_extra_upper). "lower" 경로의 연산은 9e 이전과 같다(비트 동일).

    순서 10-1(배치, HANDOFF-10 §2.1·사양 batching-10-1 §2): inter가 InterStack(K개 조각)이면 모든 조각이 같은 목적 행 C (R, out)을 쓰고
      Λ는 (K·R, *shape)(조각 k의 행 = [k·R, (k+1)·R)) — 반환 Λ_in (K·R, *input_shape[1:]), c (K·R,). 선형 op 규칙은 선두 차원에 무관해
      그대로 통과하고, 조각별로 다른 것은 ReLU 완화(_back_relu: l·u·α가 (K, …))와 β 주입뿐이다. opts["beta"]의 idx는 평탄 (K·numel)
      공간의 색인(조각 k의 뉴런 j → k·numel + j). record는 (K·R, *shape) 그대로 채운다(호출자가 K로 나눈다). Inter(또는 K = 1 스택)면
      반복·reshape 없이 현행 식 그대로(비트 동일)."""
    K = inter_k(inter)
    R = C.shape[0]
    upper = opts.get("sense", "lower") == "upper"
    if opts.get("sense", "lower") not in ("lower", "upper"):
        raise ValueError(f"sense must be 'lower' or 'upper', got {opts.get('sense')!r}")
    dtype = opts.get("dtype") or DTYPE
    C_t = C if isinstance(C, torch.Tensor) else tt(C, dtype)
    d_t = d if isinstance(d, torch.Tensor) else tt(d, dtype)
    out_s = tuple(graph.output_shape[1:])
    if K == 1:  # 현행 식(K = 1 비트 동일 규칙)
        lam: dict[str, torch.Tensor] = {graph.output_name: C_t.reshape(R, *out_s)}
        const = -d_t
    else:  # 조각마다 같은 목적 행: (K·R, *out), 상수항 (K·R,)
        lam = {graph.output_name: C_t.reshape(R, *out_s).repeat(K, *([1] * len(out_s)))}
        const = (-d_t).repeat(K)
    RK = K * R
    beta = opts.get("beta") or {}
    for n in reversed(graph.order):
        if n not in lam:
            continue
        node = graph.nodes[n]
        cur = lam.pop(n)
        if record is not None and node.op == "Relu" and node.inputs[0] in record:
            record[node.inputs[0]] = cur  # ReLU 출력에 걸린 Λ (키는 ReLU 입력 텐서 이름)
        if n in beta:
            idx, sign, b = beta[n]
            if K == 1:  # 현행 식: flat (R, numel) + add (numel,)
                flat = cur.reshape(R, -1)
                add = torch.zeros(flat.shape[1], dtype=cur.dtype, device=cur.device)
                add = add.index_add(0, idx, b * sign if upper else -b * sign)
                cur = (flat + add).reshape(cur.shape)
            else:  # idx는 평탄 (K·numel) 색인 → add (K, numel)을 조각 k의 R행에 broadcast
                flat = cur.reshape(K, R, -1)
                numel = flat.shape[2]
                add = torch.zeros(K * numel, dtype=cur.dtype, device=cur.device)
                add = add.index_add(0, idx, b * sign if upper else -b * sign).reshape(K, numel)
                cur = (flat + add[:, None, :]).reshape(cur.shape)
        outs, c = BACKWARD[node.op](node, cur, inter, graph, opts)
        const = const + c
        for i, li in zip(node.inputs, outs):
            lam[i] = lam[i] + li if i in lam else li
    lam_in = lam.get(graph.input_name, torch.zeros(RK, *graph.input_shape[1:], dtype=dtype, device=C_t.device))
    return lam_in, const


def linear_lower_t(lam_in: torch.Tensor, const: torch.Tensor, boxes: Box | list[Box]) -> torch.Tensor:
    """min_{x∈B} Λ·x + c = Λ·x₀ + c − |Λ|·r (행별, torch·미분 가능). 폭 0 성분은 기여 0.
    순서 10-1: boxes가 Box 목록(K개 조각)이면 lam_in (K·R, …)·const (K·R,)의 조각 k 행 [k·R, (k+1)·R)에 상자 k로 **같은 식을 K번** 적용해
    이어 붙인다(bmm으로 바꾸지 않음 — 합산 순서가 바뀌면 K = 1 비트 동일이 깨진다; 사양 batching-10-1 §3). Box 하나 또는 1개 목록 = 현행 식."""
    if isinstance(boxes, (list, tuple)):
        if len(boxes) == 1:
            return linear_lower_t(lam_in, const, boxes[0])
        R = lam_in.shape[0] // len(boxes)
        return torch.cat([linear_lower_t(lam_in[k * R : (k + 1) * R], const[k * R : (k + 1) * R], b) for k, b in enumerate(boxes)])
    box = boxes
    A = lam_in.reshape(lam_in.shape[0], -1)
    return A @ tt(box.center, device=A.device).to(A.dtype) + const - A.abs() @ tt(box.radius, device=A.device).to(A.dtype)


def linear_lower(lam_in: torch.Tensor, const: torch.Tensor, box: Box) -> np.ndarray:
    return linear_lower_t(lam_in, const, box).detach().cpu().numpy()


def linear_upper_argmin(A: np.ndarray, box: Box) -> np.ndarray:
    """행별 선형 함수 Aᵢ·x + cᵢ의 상자 위 최소 꼭짓점 xᵢ = 중심 − sign(Aᵢ)·반지름 (rows, input_dim)(순서 9e; 하한 꼭짓점 x*와 같은 식).
    계수 0인 축은 중심. 폭 0 축은 그 값. 중심 ± 반지름의 반올림(1 ulp)으로 상자를 벗어나지 않게 np.clip."""
    A = np.asarray(A, dtype=np.float64).reshape(np.shape(A)[0], -1)
    return np.clip(box.center[None, :] - np.sign(A) * box.radius[None, :], box.lo, box.hi)


def combine_rows_t(L_rows: torch.Tensor, term: np.ndarray) -> torch.Tensor:
    """combine_rows의 torch 판: min_k max_{i∈k} L_rows[i]."""
    return torch.stack([L_rows[torch.as_tensor(term == k, device=L_rows.device)].max() for k in np.unique(term)]).min()


# ---------------------------------------------------------------- 되밀기 원뿔(backward cone) 마스크 — 순서 2b 탐침에서 옮김


def cone_mask(graph: Graph, C: np.ndarray) -> dict[str, np.ndarray]:
    """출력 목적 C의 0이 아닌 열에서 시작해 BACKWARD와 같은 역순으로 "계수가 0이 아닐 수 있는 원소"의 부울 마스크를 전파한다.
    가중치의 0 패턴만 쓰는 구조적 상계이므로 실제 (Λ ≠ 0) ⊆ 마스크가 보장된다. 반환: 텐서 이름 → 마스크(배치 1 모양).
    원뿔 밖 뉴런의 완화는 L에 기여하지 않으므로 중간 구간을 조일 때 건너뛸 수 있다(HANDOFF-02 §2b.2).
    구조(0 패턴)만 보는 한 번짜리 전처리라 장치(DEVICE)와 무관하게 늘 cpu에서 계산한다(순서 8f)."""
    masks: dict[str, torch.Tensor] = {graph.output_name: torch.as_tensor((np.asarray(C) != 0).any(0)).reshape(graph.output_shape)}

    def merge(name: str, m: torch.Tensor) -> None:
        masks[name] = (masks[name] | m) if name in masks else m

    for n in reversed(graph.order):
        if n not in masks:
            continue
        node = graph.nodes[n]
        m = masks[n]
        spec = REGISTRY.get(node.op)  # 17-1 R1: 모든 op가 자기 원뿔 규칙(ops/*.py cone)
        if spec is not None and spec.cone is not None:
            for name, mi in spec.cone(node, m, graph):
                merge(name, mi)
        else:
            raise NotImplementedError(node.op)
    return {k: v.numpy() for k, v in masks.items()}


def relu_inputs(graph: Graph) -> list[str]:
    """graph.order 순서의 Relu 노드들의 입력 텐서 이름(Split.layer 색인 기준)."""
    return [graph.nodes[n].inputs[0] for n in graph.order if graph.nodes[n].op == "Relu"]


# HANDOFF-14 14-1: 비선형 활성 op(완화 규칙이 있는 것). ReLU 외는 Sigmoid(Tanh는 적재에서 Affine∘Sigmoid∘Affine으로 바뀐다).
# 17-1 R1: the list comes from the registry (kind "activation"). It is read at call time, because the catalog loads at the end of
# this module. The old constant name ACT_OPS is served by the module __getattr__ below.
# 18-G5a: the tuple is cached. act_ops is called ~24 times per BaB domain (act_live → act_op, crown.intermediate); rebuilding it
# from the registry each time (~670 lambda calls per domain) cost ~0.2 ms per domain. Every registration clears the cache
# (on_register hook), so the result is always the same as ops_where(...) on the current registry.
_ACT_OPS_CACHE: list[tuple[str, ...] | None] = [None]
on_register(lambda spec: _ACT_OPS_CACHE.__setitem__(0, None))


def act_ops() -> tuple[str, ...]:
    c = _ACT_OPS_CACHE[0]
    if c is None:
        c = _ACT_OPS_CACHE[0] = ops_where(lambda s: s.kind == "activation")
    return c


def act_inputs(graph: Graph) -> list[str]:
    """graph.order 순서의 활성(ACT_OPS) 노드들의 입력 텐서 이름 — α 텐서·층별 tightening·zono 구간 계산 대상. ReLU만 있는 망에서는
    relu_inputs와 같은 목록(비트 동일 경로); relu_inputs(분할·β·split layer 번호)는 그대로 ReLU만 센다."""
    aops = act_ops()
    return [graph.nodes[n].inputs[0] for n in graph.order if graph.nodes[n].op in aops]


def stack_inputs(graph: Graph) -> list[str]:
    """InterStack(K개 조각 구간)에 담을 텐서: act_inputs(graph) 다음에 Mul2 입력 텐서(H16e-3 — _back_mul2가 읽음; 중복 없음).
    Mul2가 없는 망에서는 act_inputs와 같은 목록(비트 동일)."""
    out = act_inputs(graph)
    for n in graph.order:
        spec = REGISTRY.get(graph.nodes[n].op)
        if spec is not None and spec.reads_inter:  # 17-1 R1: Mul2(ops/mul2.py)
            out += [t for t in graph.nodes[n].inputs if t not in out]
    return out


def act_op(graph: Graph, t: str) -> str:
    """텐서 t를 먹는 활성 노드의 op("Relu" | "Sigmoid"). act_inputs(graph)의 이름에만 쓴다."""
    aops = act_ops()
    for c in graph.consumers.get(t, []):
        op = graph.nodes[c].op
        if op in aops:
            return op
    raise KeyError(f"{t!r} is not an activation input")


def act_live(graph: Graph, t: str, l, u):
    """활성 입력 t에서 "완화가 의미 있는" 원소 마스크(층별 tightening 대상·α 대상·stats의 unstable 수): ReLU는 불안정(l < 0 < u),
    Sigmoid는 폭 > 0(u > l). numpy·torch 모두 받는다."""
    return spec_of(act_op(graph, t)).live(l, u)  # 17-1 R1: ops/relu.live_relu · ops/sigmoid.live_sigmoid


# ---------------------------------------------------------------- 연산 핸들러 등록(HANDOFF-17 17-1 R1)
# ops 패키지는 이 모듈의 이름(tt·InterStack·_back_act …)을 쓰므로 모듈 끝에서 불러온다(그때는 이름이 다 정의되어 있다). 등록된 crown 규칙은
# BACKWARD에 들어간다(등록 결과를 읽는 쪽). 종전 이름의 호환 재수출은 그 아래(테스트·crown.py가 base에서 가져오던 이름).
from nn_verifier.abstraction.ops import catalog as _catalog  # noqa: E402, F401 — 모든 op가 등록되게 보장(BACKWARD는 on_register 훅이 채운다)

_COMPAT = {
    "mccormick_planes": "nn_verifier.abstraction.ops.mul2",
    "relu_relaxation": "nn_verifier.abstraction.ops.relu",
    "_relu_relax": "nn_verifier.abstraction.ops.relu",
    "_back_relu": "nn_verifier.abstraction.ops.relu",
    "sigmoid_relaxation": "nn_verifier.abstraction.ops.sigmoid",
    "_back_sigmoid": "nn_verifier.abstraction.ops.sigmoid",
    "_sigmoid_tangent_root": "nn_verifier.abstraction.ops.sigmoid",
    "_back_gemm": "nn_verifier.abstraction.ops.gemm",
    "_back_conv": "nn_verifier.abstraction.ops.conv",
    "_back_reshape": "nn_verifier.abstraction.ops.reshape",
    "_back_affine": "nn_verifier.abstraction.ops.affine",
    "_back_add2": "nn_verifier.abstraction.ops.add2",
    "_back_avgpool": "nn_verifier.abstraction.ops.averagepool",
    "_back_gap": "nn_verifier.abstraction.ops.globalaveragepool",
    "_back_pad": "nn_verifier.abstraction.ops.pad",
    "selection_index": "nn_verifier.abstraction.ops._select",
    "_back_select": "nn_verifier.abstraction.ops._select",
    "_back_concat": "nn_verifier.abstraction.ops.concat",
    "_back_matmul_left": "nn_verifier.abstraction.ops.matmulleft",
    "_back_convT": "nn_verifier.abstraction.ops.convtranspose",
}  # base에서 가져오던 op 전용 이름 → 지금 있는 곳(지연 import: 순환 방지)


def __getattr__(name: str):
    """호환 재수출(PEP 562). `from nn_verifier.abstraction.base import mccormick_planes`처럼 종전 자리에서 가져오는 코드를 그대로 둔다."""
    if name == "ACT_OPS":  # 17-1 R1: registry-driven (act_ops())
        return act_ops()
    if name == "SELECT_OPS":  # 17-1 R1: registry-driven (kind "select": Slice · Gather · Transpose)
        return ops_where(lambda s: s.kind == "select")
    mod = _COMPAT.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(mod), name)
