"""판정 결과형: Status(5종) · Result · to_vnncomp() · collect_env() · recheck(onnxruntime) · Counterexample.

보장하는 것: 판정은 5종뿐이고 VNN-COMP 첫 줄(unsat/sat/unknown/timeout/error)로 1:1 대응한다; recheck는 후보 x를 float32로 바꾼 값이
  원 상자 안(허용오차 atol_in·(1+|경계|))에 있고, onnxruntime(고정 버전)으로 **원 ONNX 바이트**를 실행한 출력 y에서 어느 한 위반 항의
  모든 행이 ≤ 0(여유 0)일 때만 True를 준다. 우리 torch 순전파는 쓰지 않는다.
  반례 입력 규칙 problem.cex_input(DECISIONS 제안 -212): "legacy"(기본 = 종전과 비트 동일) | "strict" — cex_point가 float32 반례를 원 상자
  [lo, hi] 안쪽 float32 격자점으로 옮기고(clip to [⌈lo⌉₃₂, ⌊hi⌋₃₂]) recheck가 옮긴 점에서 입력 허용오차 0(실수 비교)으로 검사한다 — 옮긴 점이
  recheck를 통과하지 못하면 반례가 아니다. 상자 안에 float32가 없는 좌표(폭 < 1 ulp, 예: lo = hi가 float32로 표현되지 않음; "예외 좌표")만
  float32 동일 비교(round-to-nearest float32(lo) ≤ x ≤ float32(hi) — 2026 채점 코드의 비교)로 통과시킨다(어떤 float32 입력도 실수로는 만족 못
  함). 예외 좌표 수는 strict_exception_coords로 세어 결과 payload에 남긴다(공식 검사에서는 허용오차 등급이 될 수 있어서).
  problem.post_check(HANDOFF-20 20-4; 기본 None = 종전): 위 검사를 통과한 점에서만 post_check(x32, y)를 부르고 False면 반례가 아니다 —
  2.0 명세의 원 식을 엄격 부등식 글자 그대로 평가(spec.vnnlib2.StrictEvaluator). 통과 조건을 더할 뿐이라 반례 집합을 줄이기만 한다.
보장하지 않는 것: VNN-COMP 채점의 허용오차(입력 상대 1e-3, 제약 절대 1e-4)는 적용하지 않는다 — 우리는 더 엄격하다(HANDOFF-02 H2-3).
  strict는 2026 채점 코드(입력 1e-4·출력 0, float32 비교)와 2026 보고서 §3.2 본문(입력 0·출력 1e-4)의 교집합(입력 0·출력 0)이다 —
  어느 쪽 규칙으로 채점해도 통과하도록 고른 것이지, 2027 규칙을 아는 것은 아니다. 다른 하드웨어의 onnxruntime 출력 차이는 다루지 않는다(sat_margin).
"""

from __future__ import annotations

import platform
import subprocess
import sys
from dataclasses import dataclass, field
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from nn_verifier.spec.types import Problem


class Status(Enum):
    VERIFIED = "verified"
    FALSIFIED = "falsified"
    UNKNOWN = "unknown"
    TIMEOUT = "timeout"
    ERROR = "error"


_VNNCOMP = {Status.VERIFIED: "unsat", Status.FALSIFIED: "sat", Status.UNKNOWN: "unknown", Status.TIMEOUT: "timeout", Status.ERROR: "error"}

DEFAULT_SCOPE = {"arithmetic": "float32, no directed rounding", "engine": "scratch"}  # engine: HANDOFF-08-L F14-1


@dataclass
class Result:
    status: Status
    reason: str = ""
    payload: dict = field(default_factory=dict)
    scope: dict = field(default_factory=lambda: dict(DEFAULT_SCOPE))
    env: dict = field(default_factory=dict)
    time_s: float = 0.0

    def to_vnncomp(self) -> str:
        return _VNNCOMP[self.status]


@dataclass
class Counterexample:
    """recheck를 통과한 반례. x는 onnxruntime에 넣은 float32 값(float64 배열로 보관), y는 onnxruntime 출력, term은 성립한 항 k."""

    x: np.ndarray
    y: np.ndarray
    term: int

    def to_dict(self) -> dict:
        # X는 repr(17자리)로 써서 다시 읽었을 때 float32 값이 같게 한다(HANDOFF-02 §3.3-4)
        return {"x": [repr(float(v)) for v in self.x.ravel()], "y": [repr(float(v)) for v in self.y.ravel()], "term": int(self.term)}

    @classmethod
    def from_dict(cls, d: dict) -> "Counterexample":
        return cls(np.array([float(v) for v in d["x"]]), np.array([float(v) for v in d["y"]]), int(d["term"]))


# ---------------------------------------------------------------- recheck

_SESSIONS: dict[str, object] = {}


def ort_session(onnx_bytes: bytes, key: str | None = None):
    """onnxruntime 세션(바이트 기준 캐시)."""
    import onnxruntime as ort

    key = key or str(hash(onnx_bytes))
    if key not in _SESSIONS:
        if len(_SESSIONS) > 8:
            _SESSIONS.clear()
        _SESSIONS[key] = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def ort_forward(graph, x: np.ndarray) -> np.ndarray:
    """원 ONNX 바이트를 onnxruntime으로 실행(입력 하나, float32). 반환은 평탄화된 float32 출력."""
    if graph.onnx_bytes is None:
        raise ValueError("graph has no onnx bytes — load it with load_graph(path)")
    sess = ort_session(graph.onnx_bytes, graph.hash)
    x32 = np.asarray(x, dtype=np.float32).reshape(graph.onnx_input_shape)
    return np.asarray(sess.run(None, {sess.get_inputs()[0].name: x32})[0], dtype=np.float32).ravel()


CEX_INPUT_MODES = ("legacy", "strict")


def f32_inner(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """좌표별 [lo, hi](float64) 안의 가장 작은·큰 float32 (a = ⌈lo⌉₃₂, b = ⌊hi⌋₃₂; float64 배열로). a > b인 좌표는 그 구간에 float32가 없다
    (그때 b < lo ≤ hi < a이고 a·b는 이웃한 두 float32)."""
    lo = np.asarray(lo, dtype=np.float64).ravel()
    hi = np.asarray(hi, dtype=np.float64).ravel()
    a = lo.astype(np.float32)
    a = np.where(a.astype(np.float64) < lo, np.nextafter(a, np.float32(np.inf)), a)
    b = hi.astype(np.float32)
    b = np.where(b.astype(np.float64) > hi, np.nextafter(b, np.float32(-np.inf)), b)
    return a.astype(np.float64), b.astype(np.float64)


def strict_exception_coords(box) -> int:
    """상자 안에 float32가 하나도 없는 좌표 수(f32_inner의 a > b) — strict에서 float32 동일 비교로만 통과하는 "예외 좌표"."""
    a, b = f32_inner(box.lo, box.hi)
    return int(np.sum(a > b))


def cex_point(problem: "Problem", x) -> np.ndarray:
    """반례로 쓰고 기록할 float32 입력(평탄화). legacy(기본)는 float32 반올림만(종전 np.asarray(x, float32)와 같은 값).
    strict는 원 상자 안쪽 float32 격자점으로 자른다(clip to [a, b] = [⌈lo⌉₃₂, ⌊hi⌋₃₂]; 1 ulp 이동이 아니라 경계 안쪽 float32로 자름).
    예외 좌표(a > b)는 [float32(lo), float32(hi)](round-to-nearest)로 자른다. recheck·Counterexample이 같은 점을 쓰도록 둘 다 이 함수를
    부른다. 옮긴 점의 출력은 recheck가 onnxruntime으로 다시 계산하므로 건전성은 recheck가 지킨다."""
    x32 = np.asarray(x, dtype=np.float32).ravel()
    if getattr(problem, "cex_input", "legacy") != "strict" or x32.size != problem.input_set.lo.size:
        return x32  # 크기가 다르면 recheck가 ValueError로 거부
    box = problem.input_set
    a, b = f32_inner(box.lo, box.hi)
    ok = a <= b
    lo32 = box.lo.astype(np.float32).astype(np.float64)  # round-to-nearest(단조라 lo32 ≤ hi32)
    hi32 = box.hi.astype(np.float32).astype(np.float64)
    xd = x32.astype(np.float64)
    xs = np.where(ok, np.clip(xd, np.minimum(a, b), np.maximum(a, b)), np.clip(xd, lo32, hi32))
    return xs.astype(np.float32)


def strict_inside(problem: "Problem", x32: np.ndarray) -> bool:
    """strict 입력 검사: float32 x가 원 상자 안(허용오차 0, 실수 비교). 예외 좌표(상자 안에 float32가 없음)만 float32 동일 비교
    float32(lo) ≤ x ≤ float32(hi)(round-to-nearest — 2026 채점 코드와 같은 비교)로 통과."""
    box = problem.input_set
    xd = np.asarray(x32, dtype=np.float32).ravel().astype(np.float64)
    a, b = f32_inner(box.lo, box.hi)
    ok = a <= b
    lo32 = box.lo.astype(np.float32).astype(np.float64)
    hi32 = box.hi.astype(np.float32).astype(np.float64)
    return bool(np.all(np.where(ok, (xd >= box.lo) & (xd <= box.hi), (xd >= lo32) & (xd <= hi32))))


def recheck(problem: "Problem", x, atol_in: float = 1e-6, onnx_bytes: bytes | None = None) -> tuple[bool, int | None, np.ndarray]:
    """(통과, 항 k, onnxruntime 출력 y). 판정은 x를 float32로 바꾼 값으로 한다(onnxruntime이 실제로 먹는 값).
    problem.cex_input == "strict"면 cex_point로 상자 안쪽 float32 점으로 옮긴 뒤 입력 허용오차 0(strict_inside)으로 검사한다(atol_in 무시)."""
    g = problem.graph
    if onnx_bytes is not None and onnx_bytes != g.onnx_bytes:
        import dataclasses

        g = dataclasses.replace(g, onnx_bytes=onnx_bytes, hash=f"override-{hash(onnx_bytes)}")
    x32 = cex_point(problem, x)
    if x32.size != g.input_dim:
        raise ValueError(f"x has {x32.size} elements, input dim is {g.input_dim}")
    box = problem.input_set
    xd = x32.astype(np.float64)
    if getattr(problem, "cex_input", "legacy") == "strict":
        inside = strict_inside(problem, x32)
    else:
        inside = np.all(xd >= box.lo - atol_in * (1 + np.abs(box.lo))) and np.all(xd <= box.hi + atol_in * (1 + np.abs(box.hi)))
    y = ort_forward(g, x32)
    if not inside:
        return False, None, y
    for k, obj in enumerate(problem.objectives):
        if obj.violated(y, atol=0.0):
            post = getattr(problem, "post_check", None)  # 20-4: 기본 None = 종전(호출 없음)
            if post is not None and not post(x32, y if g is problem.graph else None):
                return False, None, y  # 원 2.0 식(엄격 부등식 글자 그대로)이 거짓 → 반례 아님(recheck 실패와 같은 경로)
            return True, k, y
    return False, None, y


# ---------------------------------------------------------------- 환경


def _read_git_commit() -> str | None:
    """`git rev-parse HEAD`(+ `src/`에 미커밋 변경이 있으면 "+dirty"). 실패하면 None."""
    try:
        here = Path(__file__).resolve().parent
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        sha = out.stdout.strip() or None
        if sha is None:
            return None
        st = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here, capture_output=True, text=True, timeout=5)
        return sha + ("+dirty" if st.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


_GIT_COMMIT_AT_IMPORT = _read_git_commit()  # 순서 9d(DECISIONS -87 (3)): 실행 코드의 커밋 = 모듈을 적재한 시점 — 결과마다 다시 읽지 않는다


def _git_commit() -> str | None:
    """env.git_commit: 이 프로세스가 nn_verifier을 적재했을 때의 HEAD(장시간 일괄 실행 중 커밋이 들어가도 바뀌지 않음)."""
    return _GIT_COMMIT_AT_IMPORT


def collect_env() -> dict:
    """python·torch·numpy·scipy·onnx·onnxruntime 버전, CPU, OS, git commit, 텐서 장치(device: "cpu" | "cuda:N <이름>", 순서 8f)."""
    from nn_verifier.abstraction.base import device_name

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "git_commit": _git_commit(),
    }
    for pkg in ("torch", "numpy", "scipy", "onnx", "onnxruntime"):
        try:
            env[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            env[pkg] = None
    env["device"] = device_name()
    return env
