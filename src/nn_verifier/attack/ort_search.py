"""onnxruntime float32 반례 후보 탐색(HANDOFF-21 21-2, DECISIONS -242 · -243) — verified 직전 후처리의 **탐색만**.

보장하는 것: 이 모듈은 판정하지 않는다 — 원 ONNX를 onnxruntime(recheck와 같은 세션 캐시 result.ort_session)으로 묶음 평가해
  m(y) = min_k maxᵢ(C_{k,i}·y − d_{k,i}) ≤ 0으로 보이는 점을 "후보"로 내줄 뿐이고, 판정 변경은 호출자(bab.loop._ort_search_result)가
  _accept_cex(recheck + strict 입력 검사 · 2.0 엄격 재검사 · margin) 통과 때만 한다. 그래서 새 verified를 만들지 않는다(verified →
  falsified로만). 후보 점은 늘 원 상자 안의 float32 점이다(float32 안쪽 상자 [⌈lo⌉₃₂, ⌊hi⌋₃₂]로 자름; 상자 안에 float32가 없는 좌표만
  [float32(lo), float32(hi)]). 묶음마다 deadline을 확인하고 남은 시간이 0이면 평가 0회로 끝난다. 메모리는 묶음 크기(상한 BATCH_MAX ·
  입력 크기 상한 BATCH_NUMEL)에만 비례한다. 난수는 seed에서 파생한 독립 numpy Generator(make_rng)만 쓴다 — 같은 seed면 같은 후보, 공격의
  난수 흐름은 소비하지 않는다. 옵션 끔(mode "off")이면 호출자가 이 모듈을 부르지 않는다(비트 동일).
보장하지 않는 것: float32 반례가 있어도 찾는다는 보장은 없다 — 못 찾음은 아무 정보도 아니다(verified는 종전 근거 그대로).
  묶음 평가와 단건 평가(recheck)의 반올림이 다를 수 있다 — 그래서 후보는 recheck가 단건으로 다시 판정한다.

Basis
  Literature: Jia, K. & Rinard, M. (2021). "Exploiting Verified Neural Networks via Floating Point Numerical Error", arXiv:2003.03021 v4,
    §4 Algorithm 1 — 완전 검증기(MIPVerify)가 robust라 한 점 근처에서 작은 균등 난수(크기 2e-7) 언덕 오르기로 float32 실행 반례를 찾음
    (원문 1~5절 확인, 2026-12-04).
  Our variant: 언덕 오르기 대신 seed 이웃(float32 격자 이웃 np.nextafter 몇 걸음 + 상자 폭 대비 작은 상대 반경 균등 난수) + 상자 안 균등
    난수의 묶음 평가 · verified 직전 후처리 · 판정은 recheck 통과 때만 바뀜 · 대상 실행은 onnxruntime float32(원 ONNX).
  Reference code: none (코드 복사 없음).
  History: HANDOFF-21 21-2 (DECISIONS -242 발동 조건 (가) 신호 A · -243 이름 제안).
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence

import numpy as np

ORT_SEARCH_MODES = ("off", "rejected", "always")
ORT_SEARCH_DEFAULTS = {"mode": "off", "n": 1000, "frac": 0.05}
SEED_CAP = 8  # 떨어진 후보점 보관 상한(bab.loop._ORT_BANK)
BATCH_MAX = 256  # 묶음 크기 상한
BATCH_NUMEL = 1 << 22  # 묶음 하나의 입력 원소 수 상한(float32 16 MiB)
METHODS = ("neighbor", "box")  # ① seed 이웃 ② 상자 균등 난수(③ 공격 궤적 상위 점은 하지 않음)
ULPS = 4  # float32 격자 이웃: 좌표마다 −ULPS..+ULPS 걸음
RADII = (1e-6, 1e-4, 1e-2)  # 상대 반경(상자 폭 대비) 후보
_SALT = 0x0127_5EA2  # 공격 Generator와 다른 흐름(seed에서 파생)


def ort_search_config(o: dict | None) -> dict | None:
    """옵션 검사·정규화. None 또는 mode "off" → None(끔). 그 밖은 {"mode", "n", "frac", "seed"}(seed 없으면 0).
    mode ∈ ORT_SEARCH_MODES, n 정수 ≥ 0, 0 ≤ frac ≤ 1 — 어기면 ValueError."""
    if o is None:
        return None
    d = {**ORT_SEARCH_DEFAULTS, "seed": 0, **o}
    if d["mode"] not in ORT_SEARCH_MODES:
        raise ValueError(f"ort_search mode must be one of {ORT_SEARCH_MODES}, got {d['mode']!r}")
    if d["mode"] == "off":
        return None
    n = d["n"]
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 0:
        raise ValueError(f"ort_search_n must be an int >= 0, got {n!r}")
    if not 0.0 <= float(d["frac"]) <= 1.0:
        raise ValueError(f"ort_search_frac must be in [0, 1], got {d['frac']!r}")
    return {"mode": d["mode"], "n": int(n), "frac": float(d["frac"]), "seed": int(d["seed"] or 0)}


def make_rng(seed: int) -> np.random.Generator:
    """seed에서 파생한 독립 Generator(공격·후보점의 torch Generator와 별개 흐름)."""
    return np.random.default_rng([int(seed) & 0xFFFFFFFF, _SALT])


def f32_box(problem) -> tuple[np.ndarray, np.ndarray]:
    """후보를 자를 float32 상자(float64 배열): 좌표마다 [⌈lo⌉₃₂, ⌊hi⌋₃₂], 그 구간에 float32가 없으면 [float32(lo), float32(hi)]
    (result.cex_point와 같은 규칙 — legacy·strict 어느 쪽 recheck에서도 상자 안)."""
    from nn_verifier.result import f32_inner

    box = problem.input_set
    a, b = f32_inner(box.lo, box.hi)
    ok = a <= b
    lo32 = box.lo.astype(np.float32).astype(np.float64).ravel()
    hi32 = box.hi.astype(np.float32).astype(np.float64).ravel()
    return np.where(ok, a, lo32), np.where(ok, b, hi32)


def _clip32(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[a, b](float32로 표현되는 값)로 자른 뒤 float32 — a·b가 float32라 반올림해도 상자 밖으로 나가지 않는다."""
    return np.clip(np.asarray(x, dtype=np.float64), a, b).astype(np.float32)


def gen_box(rng: np.random.Generator, k: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """② 상자 안 균등 난수 k개 (k, n) float32."""
    return _clip32(a + rng.random((k, a.size)) * (b - a), a, b)


def gen_neighbors(
    rng: np.random.Generator, seeds32: np.ndarray, k: int, a: np.ndarray, b: np.ndarray, ulps: int = ULPS, radii: Sequence[float] = RADII
) -> np.ndarray:
    """① seed 이웃 k개 (k, n) float32: 앞 절반은 float32 격자 이웃(좌표마다 −ulps..+ulps 걸음 np.nextafter), 뒤 절반은 상대 반경 r ∈ radii
    (상자 폭 대비) 균등 난수. seed는 행마다 균등하게 고른다. 상자로 자른다."""
    s = seeds32[rng.integers(0, seeds32.shape[0], size=k)].astype(np.float32)
    k1 = k // 2
    out = np.empty_like(s)
    if k1:
        steps = rng.integers(-int(ulps), int(ulps) + 1, size=(k1, s.shape[1]))
        x = s[:k1].copy()
        for t in range(int(ulps)):
            x = np.where(steps > t, np.nextafter(x, np.float32(np.inf)), x)
            x = np.where(steps < -t, np.nextafter(x, np.float32(-np.inf)), x)
        out[:k1] = x
    if k - k1:
        r = np.asarray(radii, dtype=np.float64)[rng.integers(0, len(radii), size=(k - k1, 1))]
        out[k1:] = (s[k1:].astype(np.float64) + rng.uniform(-1.0, 1.0, (k - k1, s.shape[1])) * r * (b - a)).astype(np.float32)
    return _clip32(out, a, b)


class OrtEval:
    """원 ONNX(problem.graph)의 onnxruntime 묶음 평가 — recheck와 같은 세션(result.ort_session(graph.onnx_bytes, graph.hash)).
    입력 첫 축이 동적이고 2-D 이상이면 묶음, 아니면(고정 배치 · 1-D 입력 · 묶음 실행 실패) 한 점씩 result.ort_forward."""

    def __init__(self, graph):
        from nn_verifier.result import ort_session

        self.graph = graph
        self.sess = ort_session(graph.onnx_bytes, graph.hash)
        inp = self.sess.get_inputs()[0]
        self.name = inp.name
        shp = tuple(graph.onnx_input_shape)
        self.batched = len(shp) >= 2 and len(inp.shape) == len(shp) and not isinstance(inp.shape[0], int)
        self.rest = shp[1:]

    def __call__(self, X32: np.ndarray) -> np.ndarray:
        """(B, n) float32 → (B, out) float32."""
        from nn_verifier.result import ort_forward

        B = X32.shape[0]
        if self.batched and B > 1:
            try:
                out = np.asarray(self.sess.run(None, {self.name: X32.reshape((B,) + self.rest)})[0], dtype=np.float32)
                if out.shape and out.shape[0] == B:
                    return out.reshape(B, -1)
            except Exception:  # 묶음이 안 되는 망(형상 고정 Reshape 등) → 한 점씩으로 영구 후퇴
                pass
            self.batched = False
        return np.stack([ort_forward(self.graph, X32[i]) for i in range(B)])


def margins(problem, Y: np.ndarray) -> np.ndarray:
    """m(y) = min_k maxᵢ(C_{k,i}·y − d_{k,i}) (B,) float64 — m ≤ 0이면 어느 항의 모든 행이 ≤ 0(recheck의 violated(y, atol=0)와 같은 뜻)."""
    m = np.full(Y.shape[0], np.inf)
    for obj in problem.objectives:
        m = np.minimum(m, np.atleast_1d(obj.value(Y.reshape(Y.shape[0], -1))))
    return m


def search(
    problem,
    seeds: Sequence[np.ndarray],
    n: int,
    deadline: float,
    rng: np.random.Generator,
    stats: dict,
    methods: Sequence[str] = METHODS,
    seed_share: float = 0.5,
    batch: int = BATCH_MAX,
    max_hits: int = 8,
    evaluator: OrtEval | None = None,
) -> Iterator[list[dict]]:
    """후보 생성 + onnxruntime 묶음 평가. 묶음마다 m ≤ 0인 점들(낮은 m 순, 최대 max_hits)을 [{x (float64, float32 값), m, source}]로
    yield한다(위반으로 보이는 점이 없는 묶음은 yield하지 않음). 판정은 호출자 몫 — 호출자가 받아들이면 generator를 닫는다.
    후보 수: seed가 있고 methods에 "neighbor"가 있으면 n × seed_share개를 seed 이웃으로(먼저), 나머지를 상자 균등 난수로("box"가 없으면
    전부 이웃; seed가 없으면 전부 상자). 묶음 크기 = min(batch, BATCH_NUMEL // 입력 크기)(≥ 1). 묶음 전마다 deadline(perf_counter 절대값)을
    확인하고, 지난 묶음 한 점당 시간으로 이번 묶음이 deadline을 넘을 것 같으면 묶음을 줄인다(0이면 멈춤).
    stats(제자리 갱신): evals · batches · hits(m ≤ 0으로 본 점 수) · m_min · stop("n" | "deadline" | 호출자가 닫으면 그대로) · batched."""
    a, b = f32_box(problem)
    nin = a.size
    ev = evaluator or OrtEval(problem.graph)
    seeds32 = np.stack([_clip32(np.asarray(s, dtype=np.float64).ravel(), a, b) for s in seeds]) if len(seeds) else np.zeros((0, nin), np.float32)
    use_nb = seeds32.shape[0] > 0 and "neighbor" in methods
    use_box = "box" in methods
    n = int(n)
    n_nb = (n if not use_box else int(round(n * float(seed_share)))) if use_nb else 0
    n_box = n - n_nb if use_box else 0
    plan = [("neighbor", n_nb), ("box", n_box)]
    bmax = max(1, min(int(batch), BATCH_NUMEL // max(1, nin)))
    stats.update(evals=0, batches=0, hits=0, m_min=None, stop="n", batched=bool(ev.batched))
    per_pt = None
    for src, total in plan:
        done = 0
        while done < total:
            now = time.perf_counter()
            left = deadline - now
            if left <= 0:
                stats["stop"] = "deadline"
                return
            k = min(bmax, total - done)
            if per_pt is None:
                k = 1  # 첫 평가는 한 점(시간 추정)
            else:
                k = min(k, int(left / max(per_pt, 1e-9)))
                if k <= 0:
                    stats["stop"] = "deadline"
                    return
            X = gen_neighbors(rng, seeds32, k, a, b) if src == "neighbor" else gen_box(rng, k, a, b)
            t1 = time.perf_counter()
            Y = ev(X)
            per_pt = (time.perf_counter() - t1) / k
            m = margins(problem, Y)
            done += k
            stats["evals"] += k
            stats["batches"] += 1
            mm = float(np.min(m))
            stats["m_min"] = mm if stats["m_min"] is None else min(stats["m_min"], mm)
            idx = np.flatnonzero(m <= 0.0)
            if idx.size:
                stats["hits"] += int(idx.size)
                idx = idx[np.argsort(m[idx], kind="stable")][: int(max_hits)]
                yield [{"x": X[i].astype(np.float64), "m": float(m[i]), "source": src} for i in idx]
    stats["batched"] = bool(ev.batched)


__all__ = [
    "BATCH_MAX",
    "METHODS",
    "ORT_SEARCH_DEFAULTS",
    "ORT_SEARCH_MODES",
    "OrtEval",
    "SEED_CAP",
    "f32_box",
    "gen_box",
    "gen_neighbors",
    "make_rng",
    "margins",
    "ort_search_config",
    "search",
]
