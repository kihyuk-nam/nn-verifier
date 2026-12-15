"""Sign 망(BNN) 공격용 STE(straight-through estimator) 폭 설정 — HANDOFF-15 15-1 (a), `--ste`. Graph.ste에 붙여 Graph.run의 Sign 역전파만 바꾼다.

보장하는 것: 순전파 값은 설정과 무관하게 torch.sign(종전·ONNX와 같음)이고 바뀌는 것은 공격이 쓰는 기울기뿐이다 — 반례 판정(recheck)·건전성과 무관.
  "identity"(기본)면 set_ste가 graph.ste = None으로 두어 Graph.run이 종전과 같은 연산(비트 동일). Sign이 없는 망(ReLU 등)에는 무영향.
보장하지 않는 것: 기울기가 sign의 미분이라는 것(공격 방향 휴리스틱) · 공격 성공. clip-ibp의 [l, u]는 첫 Sign 층 입력의 IBP 구간으로,
  앞에 Conv·Affine만 있으면 정확하고 MaxPool 등이 끼면 상계(느슨 — 통과 유닛이 늘어날 뿐)다. 하위 조각 상자에도 뿌리 상자의 마스크를 쓴다.

모드(`--ste`):
  identity         종전 항등 STE(모든 유닛 기울기 1).
  clip:<eps>       |z| ≤ eps인 유닛만 기울기 1(고정 폭; 15-0 ③ — 망 30 |z| median ≈ 597, 망 48·64 ≈ 0.69라 망마다 뜻이 다름).
  clip-median:<f>  폭 = f × median|z|(그 층 텐서의 현재 배치 전체 median, 호출마다 다시 계산; vibecheck 꼴).
  clip-ibp[:<f>]   첫 Sign 층(Sign 조상이 없는 Sign)은 상자 IBP [l, u]에서 0 ∈ [l, u]인 유닛만 기울기 1(공격 검토 v0.2 §5), 깊은 층은
                   clip-median:<f>(f 기본 0.1)로 후퇴. IBP는 상자마다 한 번 계산해 캐시(bind).
  identity가 아닌 모드에서 `Sign → Affine(Add·Mul 상수)… → Sign`의 둘째 Sign은 항등 통과(vibecheck `_SignPass` 꼴; 15-0 ②: 둘째 Sign 입력
  ±1 + 0.1에 clip을 걸면 기울기 0). 패턴이 없으면 해당 없음.

Basis
  Literature: Bengio, Y., Léonard, N., Courville, A. (2013). Estimating or Propagating Gradients Through Stochastic Neurons for
    Conditional Computation. arXiv:1308.3432 (straight-through estimator).
    Hubara, I., Courbariaux, M., Soudry, D., El-Yaniv, R., Bengio, Y. (2016). Binarized Neural Networks. NeurIPS 2016.
    arXiv:1602.02830 (clipped STE: gradient 1 only for |z| ≤ 1).
  Our variant: four width modes (identity, clip, clip-median, clip-ibp). The second Sign of a Sign → Affine → Sign chain passes through.
  Reference code: vibecheck (_SignPass, median clip) — idea only, no code copied.
  History: 순서 15-1, 15-2.
"""

from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch

from nn_verifier.model.graph import Graph, Node, _SignSTE

STE_MODES = ("identity", "clip", "clip-median", "clip-ibp")
IBP_DEEP_FRAC = 0.1  # clip-ibp 깊은 층의 clip-median frac 기본값


def parse_ste(spec: str | None) -> tuple[str, float | None]:
    """'identity' | 'clip:<eps>' | 'clip-median:<frac>' | 'clip-ibp[:<frac>]' → (mode, 값). 값은 > 0. 틀리면 ValueError."""
    s = "identity" if spec is None else str(spec).strip()
    mode, _, val = s.partition(":")
    if mode not in STE_MODES:
        raise ValueError(f"--ste: unknown mode {mode!r} (choose from {', '.join(STE_MODES)})")
    if mode == "identity":
        if val:
            raise ValueError("--ste identity takes no value")
        return mode, None
    if mode == "clip-ibp" and not val:
        return mode, IBP_DEEP_FRAC
    if not val:
        raise ValueError(f"--ste {mode} needs a value ({mode}:<number>)")
    v = float(val)
    if not v > 0 or not np.isfinite(v):
        raise ValueError(f"--ste {mode}: value must be a finite number > 0, got {val!r}")
    return mode, v


def ste_spec(mode: str, value: float | None) -> str:
    """정규화한 설정 문자열(scope 기록·cfg 열): identity · clip:5 · clip-median:0.1 · clip-ibp(frac 기본이면 값 생략)."""
    if mode == "identity":
        return "identity"
    if mode == "clip-ibp" and value == IBP_DEEP_FRAC:
        return "clip-ibp"
    return f"{mode}:{value:g}"


def sign_roles(graph: Graph) -> tuple[frozenset[str], frozenset[str]]:
    """(첫 층 Sign, 항등 통과 Sign). 첫 층 = 조상에 Sign이 없는 Sign. 항등 통과 = 입력에서 Affine(변수 입력 1개)만 거슬러 올라가 Sign에
    닿는 Sign(`Sign → Add(c) → Sign`의 둘째)."""
    signs = [n for n in graph.order if graph.nodes[n].op == "Sign"]
    has_sign_anc: dict[str, bool] = {}
    for n in graph.order:  # 위상 순서: 입력의 값이 먼저 정해진다
        node = graph.nodes[n]
        has_sign_anc[n] = any(has_sign_anc.get(i, False) or (i in graph.nodes and graph.nodes[i].op == "Sign") for i in node.inputs)
    first = frozenset(s for s in signs if not has_sign_anc[s])
    passthrough = set()
    for s in signs:
        cur = graph.nodes[s].inputs[0]
        while cur in graph.nodes and graph.nodes[cur].op == "Affine" and len(graph.nodes[cur].inputs) == 1:
            cur = graph.nodes[cur].inputs[0]
        if cur != graph.nodes[s].inputs[0] and cur in graph.nodes and graph.nodes[cur].op == "Sign":
            passthrough.add(s)
    return first, frozenset(passthrough)


def _box_key(box) -> str:
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(box.lo, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(box.hi, dtype=np.float64).tobytes())
    return h.hexdigest()


def ibp_keep(graph: Graph, box, first: frozenset[str]) -> dict[str, torch.Tensor]:
    """첫 층 Sign마다 0 ∈ [l, u]인 유닛 마스크(1, *모양[1:]) float32 cpu. 구간은 abstraction.base.interval_forward(저장소 IBP)를
    첫 층 Sign 입력의 조상만 남긴 그래프에 한 번 적용해 얻는다(뒤쪽 forward 전용 op는 계산하지 않음)."""
    from nn_verifier.abstraction.base import interval_forward

    need = {graph.nodes[s].inputs[0] for s in first}
    anc, stack = set(), list(need)
    while stack:
        t = stack.pop()
        if t in anc or t not in graph.nodes:
            continue
        anc.add(t)
        stack.extend(graph.nodes[t].inputs)
    sub = dataclasses.replace(graph, order=[n for n in graph.order if n in anc], ste=None)
    inter = interval_forward(sub, box)
    out = {}
    for s in first:
        l, u = inter.bounds[graph.nodes[s].inputs[0]]
        out[s] = torch.as_tensor(((l <= 0) & (u >= 0)).astype(np.float32))
    return out


@dataclass
class SteConfig:
    """Graph.ste에 붙는 설정(set_ste가 만든다). apply(node, x)가 Graph.run의 Sign 하나를 실행한다. bind(box)는 clip-ibp의 상자를 정한다
    (상자별 마스크 캐시 — 같은 상자는 다시 계산하지 않음; 다른 모드면 아무것도 안 함)."""

    mode: str
    value: float | None
    first: frozenset[str]
    passthrough: frozenset[str]
    _graph: Graph | None = field(default=None, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)  # box key → {Sign 이름: 마스크}
    _keep: dict | None = field(default=None, repr=False)  # 지금 묶인 상자의 마스크

    @property
    def spec(self) -> str:
        return ste_spec(self.mode, self.value)

    def bind(self, box) -> None:
        if self.mode != "clip-ibp" or not self.first:
            return
        k = _box_key(box)
        if k not in self._cache:
            self._cache[k] = ibp_keep(self._graph, box, self.first)
        self._keep = self._cache[k]

    def apply(self, node: Node, x: torch.Tensor) -> torch.Tensor:
        name = node.name
        if not x.requires_grad:  # 15-2-fix: 기울기 없는 forward(표본 평가·recheck)는 폭(median)·마스크
            return _SignSTE.apply(x)  #   계산 없이 값만(torch.sign, 동일) — #15-2 ts 30 시간 2배의 원인 제거
        if name in self.passthrough:
            return _SignSTE.apply(x)
        if self.mode == "clip":
            return _SignSTE.apply(x, self.value)
        if self.mode == "clip-ibp" and name in self.first:
            if self._keep is None:
                if x.requires_grad:
                    raise RuntimeError("--ste clip-ibp: no box bound (SteConfig.bind) before a gradient forward")
                return _SignSTE.apply(x)  # 순전파만(값은 같음)
            keep = self._keep[name]
            return _SignSTE.apply(x, None, keep.to(device=x.device, dtype=x.dtype))
        w = self.value * x.detach().abs().median()  # clip-median, clip-ibp 깊은 층
        return _SignSTE.apply(x, w)


def set_ste(graph: Graph, spec: str | None) -> SteConfig | None:
    """graph.ste를 spec대로 설정해 돌려준다. identity(·None)면 graph.ste = None(종전, 비트 동일)으로 되돌리고 None을 돌려준다.
    HANDOFF-18 18-1: graph.source(재작성 전 원 그래프)가 있으면 거기에도 같은 값을 둔다."""
    mode, value = parse_ste(spec)
    src = getattr(graph, "source", None)  # HANDOFF-18 18-1: 재작성 그래프면 원 그래프(공격 forward가 도는 쪽)에도 같은 설정 객체
    if mode == "identity":
        graph.ste = None
        if src is not None:
            src.ste = None
        return None
    first, passthrough = sign_roles(graph)
    # HANDOFF-18 18-2: clip-ibp 마스크(ibp_keep)는 원 그래프(src)로 계산 — MaxPool이 재작성 op가 된 뒤에도 traffic_signs(MaxPool + Sign)의
    # 마스크가 종전(원 MaxPool 노드의 generic 구간 규칙)과 비트 동일하도록(재작성 그래프의 running-max IBP는 구간이 달라 마스크가 바뀜).
    cfg = SteConfig(mode, value, first, passthrough, _graph=src if src is not None else graph)
    graph.ste = cfg
    if src is not None:
        src.ste = cfg  # 같은 객체: bind(상자 IBP 마스크 — 원 그래프로 계산)가 두 그래프에 함께 적용. Sign 이름은 두 그래프에서 같다
    return cfg
