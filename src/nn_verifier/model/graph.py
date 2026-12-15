"""ONNX → Graph(DAG): 노드 정규화, 위상 정렬, consumers, 순전파(torch, float32), 해시.

보장하는 것: 지원 op는 onnxruntime과 같은 함수를 float32로 계산하도록 정규화하며(테스트로 대조), 지원 밖 op는 적재는 하되
  원래 op 이름(또는 'MatMul(var×var)' 같은 표시)으로 남겨 check_support가 거부하게 한다. receptive_next(순서 8d)는 가중치 비영 경로가
  있는 다음 ReLU 입력 원소를 빠짐없이 돌려준다(구조적 상위 집합).
  가중치(params의 numpy)는 실행 텐서의 장치·dtype으로 바꿔 쓴다(weight_tensor; cpu는 종전과 같은 torch.as_tensor, 그 밖의 장치는
  배열별 캐시 — 순서 8f). 적재·모양 추론·영향권(receptive_next)은 늘 cpu.
  HANDOFF-14 14-1: Sigmoid는 op "Sigmoid"(torch.sigmoid), ONNX Tanh는 세 노드 Affine(2x) → Sigmoid → Affine(2s − 1)로 적재한다.
  HANDOFF-14 14-2: ConvTranspose(2-D, group 1, dilation 1)는 op "ConvTranspose" — F.conv_transpose2d(padding 0, output_padding) 뒤
  pads(t, l, b, r)만큼 잘라 ONNX 의미(출력 = (H−1)·s − t − b + k + op)와 같게 한다(비대칭 pads 포함). 뒤 BN은 W[:, c]에 접힌다.
  HANDOFF-14 14-3: forward-only op(support.FORWARD_ONLY_OPS — 완화 없음, attack-only 모드용)도 적재·순전파·모양 추론을 한다:
  Sign(torch.sign; backward = straight-through estimator 항등, Bengio 외 2013 arXiv:1308.3432), Softmax(axis; opset < 13은 axis 기본 1·
  2-D 강제 의미), MaxPool(2-D, ceil 0, pads는 −inf 채움), Upsample(nearest, 상수 정수 scales [1,1,sh,sw] — repeat_interleave로 정확).
  그래서 그 뒤 BatchNormalization·Reshape·MatMul의 모양도 정해진다. receptive_next는 이 op를 만나면 NotImplementedError.
  HANDOFF-15 15-1 (a): Graph.ste(기본 None = 종전 항등 STE, Graph.run 연산 비트 동일)에 model.ste.SteConfig를 붙이면 Graph.run의 Sign만
  그 설정의 clip STE로 실행한다(순전파 값은 늘 torch.sign — 바뀌는 것은 공격 기울기뿐). apply_node는 바뀌지 않는다.
  HANDOFF-16-ext 16e-3: Mul(var,var, 같은 모양) → "Mul2"(원소별 곱), Sub(var,var, 같은 모양) → Affine(−1)·y + Add2, Neg → Affine(−1),
  ReduceSum(rank 2, axes [1|−1], keepdims 1) → Gemm(W = 1행, b = 0). 브로드캐스트 Mul2·그 밖의 ReduceSum은 지원 밖 표시 이름.
  HANDOFF-18 18-1′(collins_aerospace_benchmark attack-only): forward-only op 3개 더 — LeakyRelu(alpha; F.leaky_relu), Pow(변수 밑·상수
  지수; torch.pow), Resize(nearest·asymmetric·floor·상수 정수 scales [1,1,sh,sw]만 — Upsample과 같은 repeat_interleave 규칙, 정확).
  ONNX Split(상수 split·axis ≥ 1·입력 모양 앎)은 적재에서 출력마다 Slice 노드 하나로 바뀌어(_split_nodes) 노드 이름이 따로 없다.
  HANDOFF-18 18-1: load_graph(lower=True, 기본)는 끝에서 model.lower.lower로 재작성 op(OpSpec kind "rewrite" — LeakyRelu)를 등록 op로
  펼친 그래프를 돌려주고 원 그래프를 Graph.source에 둔다. apply_node의 LeakyRelu 규칙은 원 그래프 forward(forward_graph)용으로 남는다.
보장하지 않는 것: 실수 산술과의 일치(float32, 방향 반올림 없음), 배치 차원이 1이 아닌 ONNX, opset 9~13 밖의 의미.
  F1-B: 변수 텐서의 Cast(float16·float64)는 항등으로 본다(float16 반올림을 모형화하지 않음 — onnxruntime 값과 그만큼 다를 수 있다).
"""

from __future__ import annotations

import gzip
import hashlib
import weakref
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper

from nn_verifier.model.errors import Unsupported


def _forward_only_ops() -> tuple[str, ...]:
    """support.FORWARD_ONLY_OPS, read at call time (17-1: support imports the op registry, which imports base → this module)."""
    from nn_verifier.model.support import FORWARD_ONLY_OPS

    return FORWARD_ONLY_OPS


def _rewrite_ops() -> tuple[str, ...]:
    """HANDOFF-18 18-1: 등록된 재작성 op(OpSpec kind "rewrite" — model/lower가 펼친다), 호출 시점에 읽는다(_forward_only_ops와 같은 이유).
    적재(_normalize)는 이 op를 forward-only op와 같은 규칙(_normalize_forward_only)으로 정규화한다."""
    from nn_verifier.abstraction.ops.catalog import REGISTRY

    return tuple(n for n, sp in REGISTRY.items() if sp.kind == "rewrite")


LINEAR_OPS = ("Gemm", "MatMul", "Conv", "Flatten", "Reshape", "Affine", "AveragePool", "GlobalAveragePool", "Pad")
LINEAR_OPS = LINEAR_OPS + ("Slice", "Gather", "Transpose", "Squeeze", "Unsqueeze")  # F1-A
LINEAR_OPS = LINEAR_OPS + ("ConvTranspose",)  # HANDOFF-14 14-2


@dataclass
class Node:
    name: str  # 이 노드의 출력 텐서 이름(= Inter.bounds의 키)
    op: str  # 정규화된 op 이름(support.SUPPORTED_OPS) 또는 지원 밖 op 이름
    inputs: list[str]  # 변수 입력 이름만(상수는 params로 접힘)
    params: dict  # 가중치 numpy(float32)·attrs·onnx_name


@dataclass
class Graph:
    nodes: dict[str, Node]
    order: list[str]
    consumers: dict[str, list[str]]
    input_name: str
    input_shape: tuple
    output_name: str
    hash: str
    opset: int = 0
    shapes: dict[str, tuple] = field(default_factory=dict)  # 각 텐서의 모양(배치 1). 지원 밖 op 이후는 비어 있을 수 있음
    onnx_bytes: bytes | None = None  # 원 ONNX 바이트(풀린 것) — recheck가 onnxruntime으로 실행할 때 쓴다(순서 3)
    onnx_input_shape: tuple = ()  # ONNX 파일이 선언한 입력 모양(배치 축이 없는 1-D 입력이면 input_shape와 다르다)
    path: str | None = None
    ste: object = field(default=None, compare=False, repr=False)  # HANDOFF-15 15-1: model.ste.SteConfig | None(= 항등 STE, 종전)
    # HANDOFF-18 18-1: lower()가 만든 재작성 그래프면 원 그래프(LeakyRelu 등 원 op), 아니면 None. 값 평가는 forward_graph(g)로 원 그래프를 쓴다
    source: Graph | None = field(default=None, compare=False, repr=False)

    @property
    def input_dim(self) -> int:
        return int(np.prod(self.input_shape))

    @property
    def output_shape(self) -> tuple:
        return self.shapes[self.output_name]

    def is_chain(self) -> bool:
        """모든 노드가 변수 입력 1개이고, 모든 중간 텐서의 소비자가 1개."""
        if any(len(self.nodes[n].inputs) != 1 for n in self.order):
            return False
        return all(len(self.consumers.get(n, [])) == 1 for n in [self.input_name, *self.order] if n != self.output_name)

    def run(self, x: torch.Tensor, keep_all: bool = False) -> dict[str, torch.Tensor] | torch.Tensor:
        """x: (N, *input_shape[1:]) torch 텐서. keep_all이면 모든 텐서 값 dict, 아니면 출력만."""
        vals = {self.input_name: x}
        ste = self.ste
        for n in self.order:
            node = self.nodes[n]
            if ste is not None and node.op == "Sign":  # 15-1 (a): Sign 역전파만 설정대로(순전파 값은 같은 torch.sign)
                vals[n] = ste.apply(node, vals[node.inputs[0]])
                continue
            vals[n] = apply_node(node, [vals[i] for i in node.inputs])
        return vals if keep_all else vals[self.output_name]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """float32 순전파. x의 원소 수가 입력 차원과 같으면 (1, …) 하나, 배수면 배치 (N, …)로 본다. 출력은 (N, *out[1:])."""
        x = np.asarray(x, dtype=np.float32)
        n = x.size // self.input_dim
        if n * self.input_dim != x.size:
            raise ValueError(f"input size {x.size} is not a multiple of {self.input_dim}")
        xt = torch.from_numpy(x.reshape(n, *self.input_shape[1:]).copy())
        with torch.no_grad():
            return self.run(xt).cpu().numpy()


def forward_graph(g: Graph) -> Graph:
    """HANDOFF-18 18-1: 값 평가(공격·후보 평가)에 쓸 그래프 = g.source(재작성 전 원 op) 또는 g(재작성 없음 — 종전 그대로).
    재작성은 실수에서만 항등식이라(float32 ulp 차이) forward는 원 op(apply_node)로 돈다. 추상화·분할·잎·원뿔은 g(재작성 그래프)를 읽는다."""
    return g.source if g.source is not None else g


# ---------------------------------------------------------------- 노드 실행 (순전파 · 추상화의 선형 부분이 공유)

_WCACHE: dict[int, tuple] = {}  # id(가중치 배열) → (weakref, {(dtype, device): 텐서}) — cpu 밖 장치에서만(순서 8f)


def weight_tensor(a, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """모델 상수(가중치·편향·scale 등, 바뀌지 않는 numpy 배열) → (dtype, device) 텐서. cpu면 종전 그대로 torch.as_tensor(a, …)
    (float32 배열을 float32로 쓰면 메모리 공유, 결과 비트 동일). cpu가 아니면 배열마다 한 번만 옮겨 캐시한다 — 배열이 사라지면
    weakref 콜백으로 항목도 지운다(그래프를 여럿 적재해도 쌓이지 않음). 돌려준 텐서를 제자리에서 고치면 안 된다(공유됨).
    **제자리에서 고쳐질 수 있는 배열(중간 구간 등)에는 쓰지 않는다** — 그런 값은 base.tt로 매번 옮긴다."""
    if device.type == "cpu" or not isinstance(a, np.ndarray):
        return torch.as_tensor(a, dtype=dtype, device=device)
    k = id(a)
    ent = _WCACHE.get(k)
    if ent is None or ent[0]() is not a:
        ent = (weakref.ref(a, lambda _r, k=k: _WCACHE.pop(k, None)), {})
        _WCACHE[k] = ent
    t = ent[1].get((dtype, device))
    if t is None:
        t = ent[1][(dtype, device)] = torch.as_tensor(a, dtype=dtype, device=device)
    return t


def _t(a: np.ndarray, like: torch.Tensor) -> torch.Tensor:
    return weight_tensor(a, like.dtype, like.device)


class _SignSTE(torch.autograd.Function):
    """HANDOFF-14 14-3: forward = torch.sign(x)(ONNX Sign과 같음, sign(0) = 0), backward = 들어온 기울기 그대로(straight-through
    estimator, Bengio·Léonard·Courville 2013, arXiv:1308.3432). 공격(PGD·APGD)이 Sign 망(BNN)에서 0 기울기에 막히지 않게 하는 용도 —
    기울기는 sign의 미분이 아니므로 공격 방향의 휴리스틱일 뿐이고, 반례는 늘 recheck(onnxruntime)를 거친다.
    HANDOFF-15 15-1 (a) 폭 인자: width(스칼라 또는 x에 브로드캐스트되는 텐서)를 주면 |x| ≤ width인 유닛만 기울기 1, 나머지 0(clip STE,
    Hubara 외 2016 · vibecheck `_SignSTE` 꼴 — 1/width 배율은 두지 않음). keep(0/1 텐서, x에 브로드캐스트)을 주면 그 마스크를 곱한다
    (clip-ibp 첫 층). 둘 다 None(기본·종전 호출 `apply(x)`)이면 종전과 같이 기울기 그대로(비트 동일)."""

    @staticmethod
    def forward(ctx, x, width=None, keep=None):
        ctx.clip = width is not None or keep is not None
        if ctx.clip:
            m = torch.ones_like(x) if width is None else (x.abs() <= width).to(x.dtype)
            ctx.save_for_backward(m if keep is None else m * keep)
        return torch.sign(x)

    @staticmethod
    def backward(ctx, g):
        if not ctx.clip:
            return g, None, None
        (m,) = ctx.saved_tensors
        return g * m, None, None


def apply_node(node: Node, xs: list[torch.Tensor], bias: bool = True) -> torch.Tensor:
    """정규화된 노드 하나를 실행. bias=False면 선형 op의 상수항(편향·shift)을 뺀 선형 부분만 계산한다
    (조노토프 생성자·되밀기 검산에 쓰임). 배치 차원은 첫 축."""
    op, p = node.op, node.params
    x = xs[0] if xs else None
    if op in ("Gemm", "MatMul"):
        y = torch.matmul(x, _t(p["W"], x).T)
        return y + _t(p["b"], x) if bias else y
    if op == "Conv":
        t, l, b_, r = p["pads"]
        if (t, l) != (b_, r):
            x = F.pad(x, (l, r, t, b_))
            t = l = 0
        return F.conv2d(x, _t(p["W"], x), _t(p["b"], x) if bias else None, stride=p["strides"], padding=(t, l))
    if op == "ConvTranspose":  # HANDOFF-14 14-2: 전체 출력(padding 0) → pads만큼 자르기(ONNX 의미)
        t, l, b_, r = p["pads"]
        y = F.conv_transpose2d(x, _t(p["W"], x), _t(p["b"], x) if bias else None, stride=p["strides"], output_padding=p["output_padding"])
        return y[..., t : y.shape[-2] - b_, l : y.shape[-1] - r]
    if op == "Relu":
        return torch.relu(x)
    if op == "Sigmoid":  # HANDOFF-14 14-1 (Tanh는 적재에서 Affine∘Sigmoid∘Affine)
        return torch.sigmoid(x)
    if op == "Affine":
        y = x * _t(p["scale"], x)
        return y + _t(p["shift"], x) if bias else y
    if op == "Add2":
        return xs[0] + xs[1]
    if op == "Mul2":  # H16e-3: 두 변수 입력 원소별 곱(모양 같음 — _shape_checked)
        return xs[0] * xs[1]
    if op == "Flatten":
        return x.reshape(x.shape[0] * int(np.prod(x.shape[1 : p["axis"]], dtype=np.int64)), -1)
    if op == "Reshape":
        return x.reshape(_reshape_target(p["shape"], tuple(x.shape)))
    # F1-A: 순수 선택/재배치 op(Slice·Gather·Transpose) — 축은 x의 계수(rank)로 정규화, 배치 축(0) 대상이면 Unsupported
    #   (배치 1·N 모두 같은 계수라 _infer_step에서 한 번 걸러지면 실행 중에는 나지 않는다 — _infer_step의 F1-A 분기 참고)
    if op == "Slice":
        for ax, st, en, sp in zip(p["axes"], p["starts"], p["ends"], p["steps"]):
            ax = _f1a_axis(node, ax, x.dim(), "Slice", allow_batch=True)
            if ax == 0:  # 배치 축: ONNX(배치 1)에서 그 축 전체를 고르는 slice만 항등으로 허용
                if list(range(*_slice_bounds(1, st, en, sp))) != [0]:
                    raise Unsupported("Slice(batch axis)", p.get("onnx_name", node.name), "Slice selecting a part of the batch axis 0")
                continue
            idx = range(*_slice_bounds(int(x.shape[ax]), st, en, sp))
            x = x.index_select(ax, torch.as_tensor(list(idx), dtype=torch.long, device=x.device))
        return x
    if op == "Gather":
        ax = _f1a_axis(node, p["axis"], x.dim(), "Gather")
        ind = np.asarray(p["indices"], dtype=np.int64)
        dim = int(x.shape[ax])
        if ind.size and (ind.min() < -dim or ind.max() >= dim):
            raise ValueError(f"Gather indices out of range [-{dim}, {dim}) at node {p.get('onnx_name', node.name)!r}")
        flat = torch.as_tensor(np.where(ind < 0, ind + dim, ind).reshape(-1), dtype=torch.long, device=x.device)
        return x.index_select(ax, flat).reshape(*x.shape[:ax], *ind.shape, *x.shape[ax + 1 :])
    if op == "Transpose":
        return x.permute(*p["perm"])
    if op == "Squeeze":
        axes = {_f1a_axis(node, a, x.dim(), "Squeeze") for a in p["axes"]}
        if any(x.shape[a] != 1 for a in axes):
            raise ValueError(f"Squeeze of a non-1 axis at node {p.get('onnx_name', node.name)!r}: {tuple(x.shape)}, {p['axes']}")
        return x.reshape(*[s for i, s in enumerate(x.shape) if i not in axes])
    if op == "Unsqueeze":
        r = x.dim() + len(p["axes"])
        for a in sorted(_f1a_axis(node, a, r, "Unsqueeze") for a in p["axes"]):
            x = x.unsqueeze(a)
        return x
    if op == "Pad":
        return F.pad(x, p["torch_pads"])
    if op == "AveragePool":
        t, l, b_, r = p["pads"]
        k = p["kernel"]
        if any(p["pads"]):
            s = F.avg_pool2d(F.pad(x, (l, r, t, b_)), k, p["strides"]) * (k[0] * k[1])
            return s / _t(p["divisor"], x)
        return F.avg_pool2d(x, k, p["strides"])
    if op == "GlobalAveragePool":
        return x.mean(dim=tuple(range(2, x.dim())), keepdim=True)
    # F1-B: Concat(변수 입력 여럿, axis ≥ 1 — 배치 축 0은 그대로), MatMulLeft(상수 W (n,k) @ x (N,…,k,m), 배치 축 브로드캐스트, 상수항 없음)
    if op == "Concat":
        return torch.cat(xs, dim=p["axis"])
    if op == "MatMulLeft":
        return torch.matmul(_t(p["W"], x), x)
    # HANDOFF-14 14-3: forward-only op(FORWARD_ONLY_OPS — 완화 규칙 없음, attack-only 모드에서 graph.run으로만 쓰인다)
    if op == "Sign":
        return _SignSTE.apply(x)
    if op == "Softmax":
        ax = _f1a_axis(node, p["axis"], x.dim(), "Softmax")  # 배치 축(0)이면 Unsupported('Softmax(batch axis)')
        if p["coerce2d"] and ax != x.dim() - 1:  # opset < 13: [∏ s[:ax], ∏ s[ax:]]로 펴서 둘째 축 softmax
            return torch.softmax(x.reshape(*x.shape[:ax], -1), dim=-1).reshape(x.shape)
        return torch.softmax(x, dim=ax)
    if op == "MaxPool":
        if x.dim() != 4:
            raise ValueError(f"MaxPool expects a 4-D input, got {tuple(x.shape)} at node {p.get('onnx_name', node.name)!r}")
        t, l, b_, r = p["pads"]
        if any(p["pads"]):
            x = F.pad(x, (l, r, t, b_), value=float("-inf"))  # 채운 자리는 최대가 되지 않는다(ONNX 의미)
        return F.max_pool2d(x, p["kernel"], p["strides"])
    if op in ("Upsample", "Resize"):  # 18-1′: Resize(nearest·asymmetric·floor·정수 scales)는 같은 규칙(_normalize_forward_only 참고)
        if x.dim() != 4:
            raise ValueError(f"{op} expects a 4-D input, got {tuple(x.shape)} at node {p.get('onnx_name', node.name)!r}")
        sh, sw = p["scales"]
        return x.repeat_interleave(sh, dim=2).repeat_interleave(sw, dim=3)  # nearest·정수 배율: out[i] = in[i // s] 정확
    if op == "LeakyRelu":  # 18-1′: z ≥ 0 → z, z < 0 → alpha·z(ONNX LeakyRelu); 기울기는 autograd(거의 어디서나 미분 가능)
        return F.leaky_relu(x, p["alpha"])
    if op == "Pow":  # 18-1′: 변수 밑 x, 상수 지수(float32, numpy식 브로드캐스트 — ONNX Pow)
        return torch.pow(x, _t(p["exponent"], x))
    raise Unsupported(op, p.get("onnx_name", node.name), p.get("detail", "no forward rule"))


def _reshape_target(shape: list[int], xshape: tuple) -> tuple:
    """ONNX Reshape(allowzero=0)을 배치 1 기준으로 풀고, 결과 첫 축이 1이면 배치 N으로 바꾼다."""
    n = xshape[0]
    s1 = (1, *xshape[1:])
    tgt = [s1[i] if v == 0 else int(v) for i, v in enumerate(shape)]
    if -1 in tgt:
        known = int(np.prod([v for v in tgt if v != -1], dtype=np.int64))
        tgt[tgt.index(-1)] = int(np.prod(s1, dtype=np.int64)) // known
    if tgt[0] == 1:
        tgt[0] = n
    elif n != 1:
        raise ValueError(f"Reshape to {tgt} cannot carry batch {n}")
    return tuple(tgt)


# F1-A: 선택/모양 op 도우미
F1A_OPS = ("Slice", "Gather", "Transpose", "Squeeze", "Unsqueeze")


def _f1a_axis(node: Node, ax: int, rank: int, op: str, allow_batch: bool = False) -> int:
    """ONNX 축(음수 허용)을 계수 rank 기준 0..rank-1로. 배치 축(0)이면 Unsupported('<op>(batch axis)')(allow_batch면 0을 돌려줌),
    범위 밖이면 ValueError."""
    a = int(ax) + rank if int(ax) < 0 else int(ax)
    if not 0 <= a < rank:
        raise ValueError(f"{op} axis {ax} out of range for rank {rank} at node {node.params.get('onnx_name', node.name)!r}")
    if a == 0 and not allow_batch:
        raise Unsupported(f"{op}(batch axis)", node.params.get("onnx_name", node.name), f"{op} on the batch axis 0")
    return a


def _slice_bounds(dim: int, start: int, end: int, step: int) -> tuple[int, int, int]:
    """ONNX Slice(opset 10+ 의미, opset < 10은 step 1)의 한 축 → python range(start, end, step) 인자. 음수 start·end는 dim을 더하고,
    step > 0이면 [0, dim], step < 0이면 start ∈ [0, dim−1]·end ∈ [−1, dim−1]로 자른다(end = −1은 '0까지 포함')."""
    if step == 0:
        raise ValueError("Slice step 0")
    start, end = int(start), int(end)
    start = start + dim if start < 0 else start
    end = end + dim if end < 0 else end
    if step > 0:
        return min(max(start, 0), dim), min(max(end, 0), dim), int(step)
    return min(max(start, 0), dim - 1), min(max(end, -1), dim - 1), int(step)


# ---------------------------------------------------------------- 적재


def _read_model(path: str | Path) -> tuple[onnx.ModelProto, bytes]:
    path = Path(path)
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    return onnx.load_from_string(raw), raw


def _attrs(n: onnx.NodeProto) -> dict:
    return {a.name: onnx.helper.get_attribute_value(a) for a in n.attribute}


def _fold_constant(n: onnx.NodeProto, consts: dict[str, np.ndarray], opset: int) -> list[np.ndarray]:
    """입력이 모두 상수인 노드를 onnx 참조 구현으로 미리 계산(예: Reshape의 shape 계산)."""
    from onnx.reference import ReferenceEvaluator

    ins = [i for i in n.input if i]
    g = onnx.helper.make_graph(
        [n],
        "fold",
        [onnx.helper.make_tensor_value_info(i, onnx.helper.np_dtype_to_tensor_dtype(consts[i].dtype), consts[i].shape) for i in ins],
        [onnx.helper.make_tensor_value_info(o, onnx.TensorProto.UNDEFINED, None) for o in n.output],
    )
    m = onnx.helper.make_model(g, opset_imports=[onnx.helper.make_opsetid("", opset)])
    return ReferenceEvaluator(m).run(None, {i: consts[i] for i in ins})


def load_graph(path: str | Path, lower: bool = True) -> Graph:
    """.onnx 또는 .onnx.gz를 적재해 정규화된 DAG를 만든다. 지원 밖 op도 노드로 남긴다(거부는 check_support).
    HANDOFF-18 18-1: lower(기본 True)면 끝에서 model.lower.lower를 불러 재작성 op(LeakyRelu …)를 등록 op로 펼친 그래프를 돌려준다
    (원 그래프는 .source; 재작성 op가 없으면 같은 객체 — 종전과 같음). lower=False는 원 그래프 그대로(ORT 비교 테스트·탐침용).
    F1-B: 모양은 적재 루프 안에서 노드마다 배치 1 영입력 순전파로 바로 추론한다(_infer_step; 지원 밖 op 이후는 비움 — 종전
    _infer_shapes와 같은 규칙). 그래서 변수 텐서의 Shape는 int64 상수로 접히고(_shape_const) 뒤따르는 상수 체인은 _fold_constant로
    접힌다. Cast(float 계열)는 별칭, 추론 모드 BatchNormalization은 Affine으로 만든 뒤 적재 끝에 앞 Conv/Gemm/MatMul에 접는다."""
    model, raw = _read_model(path)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)
    g = model.graph
    consts: dict[str, np.ndarray] = {t.name: np.array(numpy_helper.to_array(t)) for t in g.initializer}  # 쓰기 가능 사본
    real_inputs = [i for i in g.input if i.name not in consts]
    if len(real_inputs) != 1:
        raise ValueError(f"exactly one variable input expected, got {[i.name for i in real_inputs]}")
    inp = real_inputs[0]
    dims = [d.dim_value if d.dim_value > 0 else 1 for d in inp.type.tensor_type.shape.dim]
    input_name, onnx_input_shape = inp.name, tuple(dims)
    # 1-D 입력(배치 축 없음, 예: VNN-COMP test_nano [1])은 앞에 배치 축을 붙여 (1, d)로 다룬다 — HANDOFF-02 D-B
    input_shape = (1, dims[0]) if len(dims) == 1 else onnx_input_shape

    alias: dict[str, str] = {}
    nodes: dict[str, Node] = {}

    def res(name: str) -> str:
        while name in alias:
            name = alias[name]
        return name

    # F1-B: 진행 중 모양 추론(배치 1 영입력) — 종전 _infer_shapes를 루프 안으로 옮김. infer[0]이 False가 되면(지원 밖 op) 그 뒤는 비운다
    shapes: dict[str, tuple] = {input_name: input_shape}
    vals: dict[str, torch.Tensor] = {input_name: torch.zeros(input_shape)}
    infer = [True]
    for n in g.node:
        a = _attrs(n)
        ins = [res(i) for i in n.input if i]
        out = n.output[0]
        oname = n.name or out
        if n.op_type == "Constant":
            consts[out] = numpy_helper.to_array(a["value"])
            continue
        if all(i in consts for i in ins):
            for o, v in zip(n.output, _fold_constant(n, consts, opset)):
                consts[o] = np.asarray(v)
            continue
        var = [i for i in ins if i not in consts]
        if n.op_type in ("Identity", "Dropout"):
            alias[out] = var[0]
            continue
        if n.op_type in ("Slice", "Resize"):  # F1-A: 선택 입력(axes·steps)은 자리로 구분되므로 빈 이름을 지우지 않은 목록을 함께 넘긴다
            # 18-1′: Resize(X, [roi], [scales], [sizes])도 같은 이유. 이 키는 _normalize의 Slice·Resize 규칙만 읽는다 → 다른 op 불변
            a = {**a, "_raw_inputs": [res(i) if i else "" for i in n.input]}
        # F1-B: Cast(float 계열 → 값은 float32로 계속)는 별칭, Shape(변수 입력)는 모양을 아는 동안 int64 상수
        if n.op_type == "Cast" and a.get("to") in _FLOAT_CASTS:
            alias[out] = var[0]
            continue
        if n.op_type == "Shape":
            s = _shape_const(a, var[0], shapes, input_name, onnx_input_shape, vec_mode=len(dims) == 1)
            if s is not None:
                consts[out] = s
                continue
        if n.op_type == "BatchNormalization" and sum(1 for o in n.output if o) > 1:  # F1-B: 평균·분산 출력 = 학습 모드
            a["training_mode"] = 1
        if n.op_type == "MaxPool" and sum(1 for o in n.output if o) > 1:  # 14-3: Indices 출력은 지원 밖
            a["_indices_out"] = 1
        if n.op_type == "Tanh" and len(var) == 1:  # HANDOFF-14 14-1: tanh(x) = 2σ(2x) − 1
            for node in _tanh_nodes(out, var[0], oname):
                nodes[node.name] = node
                if infer[0]:
                    infer[0] = _infer_step(node, vals, shapes)
            continue
        if (
            n.op_type == "Sub" and len(var) == 2 and all(v in shapes for v in var) and shapes[var[0]] == shapes[var[1]]
        ):  # H16e-3: x − y = Add2(x, Affine(−1)·y)
            for node in _sub2_nodes(out, var[0], var[1], oname):
                nodes[node.name] = node
                if infer[0]:
                    infer[0] = _infer_step(node, vals, shapes)
            continue
        if n.op_type == "Split":  # HANDOFF-18 18-1′: 출력 k마다 Slice 노드 하나(Slice는 ibp·crown·zono 전부 지원 → Split은 지원 표 행이 필요 없다)
            for node in _split_nodes(n, a, ins, var, consts, shapes, opset, oname, vec_mode=len(dims) == 1):
                nodes[node.name] = node
                if infer[0]:
                    infer[0] = _infer_step(node, vals, shapes)
            continue
        op, params = _normalize(n.op_type, a, ins, var, consts, opset, vec_mode=len(dims) == 1)
        op, params = _shape_checked(op, params, var, shapes)  # F1-B: 입력 rank가 필요한 규칙
        params["onnx_name"] = oname
        nodes[out] = Node(out, op, var, params)
        if infer[0]:  # F1-B
            infer[0] = _infer_step(nodes[out], vals, shapes)
    del vals

    output_name = res(g.output[0].name)
    _fold_batchnorm(nodes, shapes, output_name)  # F1-B
    order = _toposort(nodes, input_name)
    consumers: dict[str, list[str]] = {input_name: []}
    for nm in order:
        consumers.setdefault(nm, [])
        for i in nodes[nm].inputs:
            consumers.setdefault(i, []).append(nm)
    graph = Graph(
        nodes,
        order,
        consumers,
        input_name,
        input_shape,
        output_name,
        hashlib.sha256(raw).hexdigest(),
        opset,
        shapes=shapes,
        onnx_bytes=raw,
        onnx_input_shape=onnx_input_shape,
        path=str(path),
    )
    if lower:
        from nn_verifier.model.lower import lower as _lower  # 지연 import: lower는 이 모듈과 op 등록(catalog)을 쓴다

        graph = _lower(graph)
    return graph


# ---------------------------------------------------------------- 영향권(receptive set) — 순서 8d 조각별 부분 재조이기


def receptive_next(graph: Graph, tensor: str, idx) -> dict[str, np.ndarray]:
    """`tensor`의 평탄 색인 idx(정수 또는 정수 배열)에 의존하는 **다음 ReLU 입력 텐서(들)**의 평탄 색인 → {텐서 이름: 정렬된 색인}.

    방식(정적, 정확): idx 자리만 1인 지시 텐서(float64)를 위상 순서로 순전파한다 — 선형 op는 base.apply_abs(|W|, 상수항 없음), Add2는 합,
    Relu를 만나면 그 **입력** 텐서에 기록하고 더 넘어가지 않는다. 모든 값이 음이 아니라 상쇄가 없으므로 출력이 0이 아닌 자리 =
    가중치 비영 경로가 있는 자리(Gemm/MatMul은 W의 비영 열, Conv는 커널·stride·pad·채널 창, Flatten/Reshape/Pad/AvgPool은 색인 사상,
    Add2 지름길은 합류). 한 선형 구간 안에서 경로가 여럿이면 실제 야코비안은 우연히 상쇄될 수 있으므로 결과는 그 비영 패턴의 상위 집합이다
    (일반 위치의 가중치에서는 같음 — test_receptive_next).
    tensor가 ReLU **입력**이면 그 ReLU의 출력에서 시작한다(활성 분할이 바꾸는 것은 그 ReLU의 완화뿐; 같은 텐서의 ReLU 아닌 소비자 경로는
    따라가지 않는다). ReLU 출력·그래프 입력이면 그 텐서에서 시작한다. 다음 ReLU를 만나기 전에 출력에 닿는 경로는 기록하지 않는다."""
    from nn_verifier.abstraction.base import apply_abs  # base가 이 모듈을 가져오므로 지연 import(선형 op의 |W| 규칙을 한 곳에 둠)

    relu_of: dict[str, list[str]] = {}
    for n in graph.order:
        if graph.nodes[n].op == "Relu":
            relu_of.setdefault(graph.nodes[n].inputs[0], []).append(n)
    shape = graph.shapes[tensor]
    ind = torch.zeros(int(np.prod(shape)), dtype=torch.float64)
    ind[torch.as_tensor(np.atleast_1d(np.asarray(idx, dtype=np.int64)))] = 1.0
    ind = ind.reshape(shape)
    vals: dict[str, torch.Tensor] = {s: ind for s in relu_of.get(tensor, [tensor])}
    out: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for n in graph.order:
            node = graph.nodes[n]
            ins = [vals.get(i) for i in node.inputs]
            if n in vals or all(v is None for v in ins):
                continue
            if node.op == "Relu":
                t = node.inputs[0]
                out[t] = out[t] + ins[0] if t in out else ins[0]
                continue
            if node.op in ("Add2", "Mul2"):  # H16e-3: Mul2 출력은 두 입력 모두에 의존 — 지시 합(구조적 상위 집합)
                vals[n] = sum(v for v in ins if v is not None)
            elif node.op == "Sigmoid":  # HANDOFF-14 14-1: 원소별 단조 — 지시 패턴 그대로(분할 대상 아님, 통과)
                vals[n] = ins[0]
            elif node.op in _forward_only_ops():  # HANDOFF-14 14-3: attack-only 모드에서는 여기 오지 않는다
                raise NotImplementedError(
                    f"receptive_next: forward-only op {node.op!r} at node "
                    f"{node.params.get('onnx_name', n)!r} (no abstraction; attack-only graphs have no BaB)"
                )
            elif node.op == "Concat":  # F1-B: 지시가 없는 입력은 0으로 채워 이어 붙임(색인 사상)
                vals[n] = torch.cat(
                    [v if v is not None else torch.zeros(graph.shapes[i], dtype=torch.float64) for i, v in zip(node.inputs, ins)],
                    dim=node.params["axis"],
                )
            else:
                vals[n] = apply_abs(node, ins[0])
    return {t: np.flatnonzero(m.reshape(-1).cpu().numpy() > 0) for t, m in out.items()}


def _toposort(nodes: dict[str, Node], input_name: str) -> list[str]:
    indeg = {n: sum(1 for i in nodes[n].inputs if i in nodes) for n in nodes}
    users: dict[str, list[str]] = {}
    for n, node in nodes.items():
        for i in node.inputs:
            users.setdefault(i, []).append(n)
    q = deque(n for n in nodes if indeg[n] == 0)
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for u in users.get(n, []):
            indeg[u] -= 1
            if indeg[u] == 0:
                q.append(u)
    if len(order) != len(nodes):
        raise ValueError("graph has a cycle or dangling inputs")
    return order


def _tanh_nodes(out: str, x: str, oname: str) -> list[Node]:
    """HANDOFF-14 14-1: ONNX Tanh(x) → 세 노드 `<out>__x2` = Affine(2x), `<out>__sig` = Sigmoid, `<out>` = Affine(2s − 1)
    (tanh(x) = 2σ(2x) − 1, 실수에서 같은 함수 — float32 반올림 차이는 onnxruntime 대비 ≤ 수 ulp, test_tanh_as_sigmoid).
    params는 상수 Affine과 같은 꼴(scale·shift float32 스칼라 배열, orig "Tanh"), 세 노드 모두 onnx_name = 원 노드 이름."""
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    x2, sig = f"{out}__x2", f"{out}__sig"
    return [
        Node(x2, "Affine", [x], {"scale": f32(2.0), "shift": f32(0.0), "orig": "Tanh", "onnx_name": oname}),
        Node(sig, "Sigmoid", [x2], {"onnx_name": oname}),
        Node(out, "Affine", [sig], {"scale": f32(2.0), "shift": f32(-1.0), "orig": "Tanh", "onnx_name": oname}),
    ]


def _sub2_nodes(out: str, x: str, y: str, oname: str) -> list[Node]:
    """H16e-3: ONNX Sub(x, y)(두 변수, 같은 모양) → `<out>__neg` = Affine(−1·y), `<out>` = Add2(x, `<out>__neg`) — 실수에서 같은 함수,
    float32에서도 x + (−y) = x − y(부호 뒤집기는 정확). 모양이 다르거나 모르면 적재 루프가 이 경로를 타지 않는다('Sub(var,var)' 지원 밖)."""
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    neg = f"{out}__neg"
    return [
        Node(neg, "Affine", [y], {"scale": f32(-1.0), "shift": f32(0.0), "orig": "Sub", "onnx_name": oname}),
        Node(out, "Add2", [x, neg], {"onnx_name": oname}),
    ]


def _split_nodes(
    n: onnx.NodeProto, a: dict, ins: list[str], var: list[str], consts: dict, shapes: dict[str, tuple], opset: int, oname: str, vec_mode: bool
) -> list[Node]:
    """HANDOFF-18 18-1′: ONNX Split(x) → 출력 k마다 Node(n.output[k], "Slice", [x], starts [s_k] · ends [s_k + split_k] · axes [axis] ·
    steps [1], orig "Split", onnx_name "<원 이름>[k]") — Slice와 같은 함수(연속 구간 선택)라 값은 onnxruntime과 비트 동일(복사만).
    split 크기: 속성 `split`(opset ≤ 12) → 상수 둘째 입력(opset 13+) → 없으면 균등 분할(축 길이가 출력 수로 나누어질 때만; opset 18
    num_outputs의 나누어떨어지지 않는 경우는 범위 밖). axis(기본 0, 음수 허용)는 입력 rank로 정규화한다 — 입력 모양을 모르거나
    (지원 밖 op 뒤) 배치 축(0)·범위 밖·크기 합 불일치·크기 ≤ 0·변수 split·1-D 벡터 모델이면 출력[0] 이름의 지원 밖 노드 하나
    'Split(<사유>)'(check_support → Unsupported; 다른 출력의 소비자는 입력이 없는 노드가 되어 그 뒤 모양 추론도 멈춘다 — 종전과 같음)."""

    def bad(tag: str, detail: str) -> list[Node]:
        return [Node(n.output[0], f"Split({tag})", list(var), {"detail": detail, "onnx_name": oname})]

    if vec_mode:
        return bad("vector model", "Split in a 1-D (no batch axis) input model")
    if len(var) != 1 or ins[0] != var[0]:
        return bad("var split", "Split needs a variable data input and a constant split")
    x = var[0]
    if x not in shapes:
        return bad("shape unknown", "input shape not inferred (after an unsupported op)")
    shape = shapes[x]
    r = len(shape)
    ax = int(a.get("axis", 0))
    ax = ax + r if ax < 0 else ax
    if not 0 < ax < r:
        return bad("axis 0", f"axis {a.get('axis', 0)} of rank {r} (batch axis or out of range)")
    dim, k = int(shape[ax]), len(n.output)
    if "split" in a:  # opset ≤ 12
        sizes = [int(v) for v in a["split"]]
    elif opset >= 13 and len(n.input) > 1 and n.input[1]:
        sizes = [int(v) for v in np.asarray(consts[ins[1]], dtype=np.int64).ravel()]  # 변수면 위 len(var) 검사에서 걸림
    elif dim % k == 0:
        sizes = [dim // k] * k
    else:
        return bad("uneven", f"no split given and axis length {dim} is not divisible by {k} outputs")
    if len(sizes) != k or sum(sizes) != dim or min(sizes) <= 0:
        return bad("other", f"split {sizes} vs {k} outputs, axis {ax} length {dim}")
    out: list[Node] = []
    s = 0
    for j, (o, sz) in enumerate(zip(n.output, sizes)):
        if o:  # 빈 출력 이름(쓰지 않는 출력)은 노드를 만들지 않는다
            p = {"starts": [s], "ends": [s + sz], "axes": [ax], "steps": [1], "orig": "Split", "onnx_name": f"{oname}[{j}]"}
            out.append(Node(o, "Slice", [x], p))
        s += sz
    return out


def _infer_step(node: Node, vals: dict[str, torch.Tensor], shapes: dict[str, tuple]) -> bool:
    """노드 하나를 배치 1 영입력 값(vals)으로 실행해 모양을 shapes에 기록(F1-B: 종전 _infer_shapes의 본문을 적재 루프 안으로 옮김 —
    모양 추론은 이 함수 한 곳). 지원 밖 op·모르는 입력이면 False(호출자가 그 뒤 추론을 멈춘다 — 종전과 같은 규칙)."""
    with torch.no_grad():
        try:
            if node.op == "AveragePool" and any(node.params["pads"]):
                _avgpool_divisor(node, tuple(vals[node.inputs[0]].shape))
            vals[node.name] = apply_node(node, [vals[i] for i in node.inputs])
        except (Unsupported, KeyError) as e:
            # F1-A: 계수(rank)를 알아야 정해지는 지원 밖 변형(배치 축 대상 등)은 노드 op를 표시 이름으로 바꿔 check_support가 거부하게 한다
            if isinstance(e, Unsupported) and (node.op in F1A_OPS or node.op == "Softmax"):  # 14-3: Softmax(batch axis)
                node.op, node.params["detail"] = e.op, e.detail
            return False
    shapes[node.name] = tuple(vals[node.name].shape)
    return True


def _avgpool_divisor(node: Node, xshape: tuple) -> None:
    p = node.params
    k = p["kernel"]
    if p["count_include_pad"]:
        p["divisor"] = np.float32(k[0] * k[1])
        return
    t, l, b_, r = p["pads"]
    ones = F.pad(torch.ones(1, 1, *xshape[2:]), (l, r, t, b_))
    p["divisor"] = (F.avg_pool2d(ones, k, p["strides"]) * (k[0] * k[1])).numpy().astype(np.float32)


def _normalize(op: str, a: dict, ins: list[str], var: list[str], consts: dict, opset: int, vec_mode: bool = False) -> tuple[str, dict]:
    """ONNX 노드 → (정규화 op 이름, params). 지원 밖이면 (표시 이름, {'detail': …})."""
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    c = [consts[i] for i in ins if i in consts]
    if op == "Gemm":
        if a.get("transA", 0) or len(var) != 1 or ins[0] != var[0]:
            return "Gemm(var B or transA)", {"detail": "Gemm needs variable A, constant B, transA=0"}
        B = consts[ins[1]]
        W = f32(a.get("alpha", 1.0) * (B if a.get("transB", 0) else B.T))  # (out, in)
        C = consts[ins[2]] if len(ins) > 2 else np.zeros(W.shape[0])
        if C.size not in (1, W.shape[0]):
            return "Gemm(C broadcast)", {"detail": f"bias shape {C.shape}"}
        b = np.array(np.broadcast_to(a.get("beta", 1.0) * np.ravel(C), (W.shape[0],)), dtype=np.float32)
        return "Gemm", {"W": W, "b": b}
    if op == "MatMul":
        if len(var) == 2:
            return "MatMul(var×var)", {"detail": "both MatMul inputs are variables (Transformer-style, 후순위)"}
        if ins[0] == var[0] and consts[ins[1]].ndim == 2:  # x @ W
            W = f32(consts[ins[1]].T)
        elif vec_mode and ins[1] == var[0] and consts[ins[0]].ndim == 2:  # W @ x — 1-D(벡터) 입력 모델에서만(HANDOFF-02 D-B)
            W = f32(consts[ins[0]])
        elif ins[1] == var[0] and consts[ins[0]].ndim == 2:  # F1-B: W @ x 일반형(x rank ≥ 3은 _shape_checked가 확인)
            return "MatMulLeft", {"W": f32(consts[ins[0]])}
        else:
            return "MatMul(const×var)", {"detail": "only x @ W or W @ x with constant 2-D W"}
        return "MatMul", {"W": W, "b": np.zeros(W.shape[0], np.float32)}
    if op in ("Add", "Sub", "Mul", "Div"):
        if len(var) == 2:
            if op == "Add":
                return "Add2", {}
            if op == "Mul":  # H16e-3: 모양 같음 확인은 _shape_checked
                return "Mul2", {}
            return f"{op}(var,var)", {"detail": f"{op} of two variables"}
        k = f32(c[0])
        first_var = ins[0] == var[0]
        if op == "Add":
            return "Affine", {"scale": np.ones_like(k), "shift": k, "orig": op}
        if op == "Sub":
            return "Affine", (
                {"scale": np.ones_like(k), "shift": -k, "orig": op} if first_var else {"scale": -np.ones_like(k), "shift": k, "orig": op}
            )
        if op == "Mul":
            return "Affine", {"scale": k, "shift": np.zeros_like(k), "orig": op}
        if not first_var:
            return "Div(const/var)", {"detail": "c / x is nonlinear"}
        return "Affine", {"scale": f32(1.0 / k), "shift": np.zeros_like(k), "orig": op}
    if op == "Conv":
        W = consts[ins[1]]
        if W.ndim != 4:
            return "Conv(nd)", {"detail": "only 2-D Conv"}
        if a.get("group", 1) != 1 or any(d != 1 for d in a.get("dilations", [1, 1])):
            return "Conv(group/dilation)", {"detail": "group=1, dilation=1 only"}
        if a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            return "Conv(auto_pad)", {"detail": "auto_pad not supported"}
        pads = list(a.get("pads", [0, 0, 0, 0]))
        b = consts[ins[2]] if len(ins) > 2 else np.zeros(W.shape[0])
        return "Conv", {
            "W": f32(W),
            "b": f32(b),
            "has_bias": len(ins) > 2,
            "strides": tuple(a.get("strides", [1, 1])),
            "pads": (pads[0], pads[1], pads[2], pads[3]),
        }
    if op == "ConvTranspose":  # HANDOFF-14 14-2
        return _convtranspose(a, ins, consts)
    if op == "Neg":  # H16e-3: −x = Affine(scale −1)
        return "Affine", {"scale": f32(-1.0), "shift": f32(0.0), "orig": "Neg"}
    if op == "ReduceSum":  # H16e-3: 모양을 알아야 정해짐 → _shape_checked가 Gemm(1행)으로
        if len(ins) > 1 and ins[1] in consts:
            axes = [int(v) for v in np.ravel(consts[ins[1]])]
        elif len(ins) > 1:
            return "ReduceSum(var axes)", {"detail": "ReduceSum axes must be a constant"}
        else:
            axes = [int(v) for v in a.get("axes", [])]
        if not axes:
            return "ReduceSum(all axes)", {"detail": "ReduceSum without axes (noop_with_empty_axes / reduce-all)"}
        return "ReduceSum", {"axes": axes, "keepdims": int(a.get("keepdims", 1)), "orig": "ReduceSum"}
    if op == "Relu":
        return "Relu", {}
    if op == "Sigmoid":  # HANDOFF-14 14-1
        return "Sigmoid", {}
    if op == "Flatten":
        return "Flatten", {"axis": max(1, a.get("axis", 1))}  # 배치 1이라 axis=0과 axis=1의 결과 모양이 같다
    if op == "Reshape":
        return "Reshape", {"shape": [int(v) for v in consts[ins[1]]]}
    if op in F1A_OPS:  # F1-A
        return _normalize_f1a(op, a, ins, var, consts, opset, vec_mode)
    if op == "Pad":
        mode = a.get("mode", b"constant")
        mode = mode.decode() if isinstance(mode, bytes) else mode
        if opset < 11:
            pads, value = list(a["pads"]), a.get("value", 0.0)
        else:
            pads = [int(v) for v in consts[ins[1]]]
            value = float(consts[ins[2]].ravel()[0]) if len(ins) > 2 and ins[2] in consts else 0.0
            if len(ins) > 3:
                return "Pad(axes)", {"detail": "Pad with axes input"}
        r = len(pads) // 2
        if mode != "constant" or value != 0.0 or min(pads) < 0 or pads[0] or pads[r]:
            return "Pad(non-zero)", {"detail": f"mode={mode}, value={value}, pads={pads}"}
        torch_pads: list[int] = []
        for d in reversed(range(r)):
            torch_pads += [pads[d], pads[d + r]]
        return "Pad", {"pads": pads, "torch_pads": tuple(torch_pads)}
    if op == "AveragePool":
        k = tuple(a["kernel_shape"])
        if len(k) != 2 or a.get("ceil_mode", 0) or a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
            return "AveragePool(other)", {"detail": "2-D, ceil_mode=0, auto_pad=NOTSET only"}
        pads = list(a.get("pads", [0, 0, 0, 0]))
        return "AveragePool", {
            "kernel": k,
            "strides": tuple(a.get("strides", [1, 1])),
            "pads": (pads[0], pads[1], pads[2], pads[3]),
            "count_include_pad": int(a.get("count_include_pad", 0)),
        }
    if op == "GlobalAveragePool":
        return "GlobalAveragePool", {}
    if op in _forward_only_ops() or op in _rewrite_ops():  # HANDOFF-14 14-3 · 18-1: 재작성 op(LeakyRelu)도 적재 규칙은 같다(lower가 뒤에 펼침)
        return _normalize_forward_only(op, a, ins, var, consts, opset, vec_mode)
    # F1-B ---------------------------------------------------------------------------------------------------------
    if op == "BatchNormalization":
        return _batchnorm(a, ins, var, consts)
    if op == "Concat":
        if len(var) != len(ins):
            return "Concat(const input)", {"detail": "Concat with constant inputs (only all-variable inputs)"}
        if vec_mode:
            return "Concat(vector model)", {"detail": "Concat in a 1-D vector-input model"}
        return "Concat", {"axis": int(a["axis"])}  # 음의 축·axis 0 거부는 _shape_checked(rank 필요)
    if op == "Cast":  # float 계열은 적재 루프가 별칭으로 처리 — 여기 오면 정수 등
        return "Cast(non-float)", {"detail": f"Cast to TensorProto type {a.get('to')}"}
    return op, {"detail": f"op {op} is outside the support matrix"}


def _convtranspose(a: dict, ins: list[str], consts: dict) -> tuple[str, dict]:
    """HANDOFF-14 14-2: ONNX ConvTranspose(x, W (C_in, C_out, kh, kw), b?) → ("ConvTranspose", W·b(없으면 0)·has_bias·strides·
    pads (t, l, b, r)·output_padding (oh, ow)). 지원 밖(표시 이름): 2-D 아님 · group ≠ 1 · dilation ≠ 1 · auto_pad · output_shape 속성 ·
    output_padding ≥ stride. 변수 W·b(상수가 아님)도 지원 밖."""
    f32 = lambda v: np.asarray(v, dtype=np.float32)
    if len(ins) < 2 or ins[1] not in consts or (len(ins) > 2 and ins[2] not in consts):
        return "ConvTranspose(var params)", {"detail": "W and B must be constants"}
    W = consts[ins[1]]
    if W.ndim != 4:
        return "ConvTranspose(nd)", {"detail": "only 2-D ConvTranspose"}
    if a.get("group", 1) != 1 or any(d != 1 for d in a.get("dilations", [1, 1])):
        return "ConvTranspose(group/dilation)", {"detail": "group=1, dilation=1 only"}
    if a.get("auto_pad", b"NOTSET") not in (b"NOTSET", "NOTSET"):
        return "ConvTranspose(auto_pad)", {"detail": "auto_pad not supported"}
    if "output_shape" in a:
        return "ConvTranspose(output_shape)", {"detail": "output_shape attribute not supported (use pads/output_padding)"}
    strides = tuple(int(v) for v in a.get("strides", [1, 1]))
    op_ = tuple(int(v) for v in a.get("output_padding", [0, 0]))
    pads = [int(v) for v in a.get("pads", [0, 0, 0, 0])]
    if len(strides) != 2 or len(op_) != 2 or len(pads) != 4 or min(pads) < 0 or any(o < 0 or o >= s for o, s in zip(op_, strides)):
        return "ConvTranspose(output_padding)", {"detail": f"strides={strides} output_padding={op_} pads={pads} (output_padding < stride, pads >= 0)"}
    b = consts[ins[2]] if len(ins) > 2 else np.zeros(W.shape[1])
    return "ConvTranspose", {
        "W": f32(W),
        "b": f32(b),
        "has_bias": len(ins) > 2,
        "strides": strides,
        "pads": (pads[0], pads[1], pads[2], pads[3]),
        "output_padding": op_,
    }


def _normalize_forward_only(op: str, a: dict, ins: list[str], var: list[str], consts: dict, opset: int, vec_mode: bool) -> tuple[str, dict]:
    """HANDOFF-14 14-3: forward-only op → (정규화 op 이름, params). 지원 밖 변형은 표시 이름(check_support가 Unsupported로 거부):
    Sign → ("Sign", {}).
    Softmax → ("Softmax", {"axis", "coerce2d"}): axis 속성, 없으면 opset ≥ 13은 −1, opset < 13은 1(ONNX 기본값); opset < 13은 입력을
      [∏ s[:axis], ∏ s[axis:]]로 펴서 둘째 축 softmax(coerce2d). 음의 축 정규화·배치 축(0) 거부는 apply_node(_f1a_axis) →
      'Softmax(batch axis)'. 1-D 벡터 입력 모델은 'Softmax(vector model)'(ONNX 축과 내부 축이 어긋남).
    MaxPool → ("MaxPool", {"kernel", "strides", "pads" (t, l, b, r)}): 2-D kernel, ceil_mode 0, dilations 1, auto_pad NOTSET,
      storage_order 0, Indices 출력 없음, 0 ≤ pad < kernel만; 아니면 'MaxPool(other)'.
    Upsample → ("Upsample", {"scales": (sh, sw)}): mode nearest, scales = 속성(opset ≤ 8) 또는 상수 둘째 입력(opset 9~), [1, 1, sh, sw]·
      sh, sw 정수 ≥ 1만; 아니면 'Upsample(other)'.
    HANDOFF-18 18-1′: LeakyRelu → ("LeakyRelu", {"alpha"}) (기본 0.01). Pow → ("Pow", {"exponent": float32 상수 배열, 모양 그대로}) —
      밑이 변수(첫 입력)·지수가 상수일 때만, 아니면 'Pow(other)'. Resize → _resize(nearest·asymmetric·floor·정수 scales만, 아니면
      'Resize(other)')."""
    if len(var) != 1 or ins[0] != var[0]:
        return f"{op}(other)", {"detail": f"{op} needs exactly one variable data input (first)"}
    if op == "Sign":
        return "Sign", {}
    if op == "Softmax":
        if vec_mode:
            return "Softmax(vector model)", {"detail": "Softmax in a 1-D (no batch axis) input model"}
        return "Softmax", {"axis": int(a.get("axis", -1 if opset >= 13 else 1)), "coerce2d": opset < 13}
    if op == "MaxPool":
        k = tuple(int(v) for v in a.get("kernel_shape", ()))
        pads = [int(v) for v in a.get("pads", [0] * (2 * len(k)))]
        strides = tuple(int(v) for v in a.get("strides", [1] * len(k)))
        ok = (
            len(k) == 2
            and len(strides) == 2
            and len(pads) == 4
            and not a.get("ceil_mode", 0)
            and all(int(d) == 1 for d in a.get("dilations", [1, 1]))
            and a.get("auto_pad", b"NOTSET") in (b"NOTSET", "NOTSET")
            and not a.get("storage_order", 0)
            and not a.get("_indices_out", 0)
            and min(pads) >= 0
            and all(pads[i] < k[i % 2] for i in range(4))
        )
        if not ok:
            extra = {kk: v for kk, v in a.items() if kk not in ("kernel_shape", "strides", "pads")}
            return "MaxPool(other)", {
                "detail": f"2-D, ceil_mode=0, dilations=1, auto_pad=NOTSET, storage_order=0, no Indices, "
                f"0 <= pads < kernel only (kernel={k}, strides={strides}, pads={pads}, {extra})"
            }
        return "MaxPool", {"kernel": k, "strides": strides, "pads": (pads[0], pads[1], pads[2], pads[3])}
    if op == "LeakyRelu":  # 18-1′: ONNX 기본 alpha 0.01
        return "LeakyRelu", {"alpha": float(a.get("alpha", 0.01))}
    if op == "Pow":  # 18-1′: 위 검사로 ins[0] = 변수 밑, ins[1] = 상수 지수(Constant 노드·initializer 모두 consts에 있음)
        if len(ins) != 2:
            return "Pow(other)", {"detail": f"Pow needs a base and an exponent input, got {len(ins)} inputs"}
        return "Pow", {"exponent": np.asarray(consts[ins[1]], dtype=np.float32)}
    if op == "Resize":
        return _resize(a, consts, opset)
    # Upsample
    mode = a.get("mode", b"nearest")
    mode = mode.decode() if isinstance(mode, bytes) else mode
    if "scales" in a:
        sc = a["scales"]
    elif len(ins) > 1 and ins[1] in consts:
        sc = consts[ins[1]]
    else:
        return "Upsample(other)", {"detail": "scales must be a constant (attribute or initializer/Constant input)"}
    sc = np.asarray(sc, dtype=np.float64).ravel()
    if mode != "nearest" or sc.size != 4 or sc[0] != 1 or sc[1] != 1 or any(v < 1 or v != np.round(v) for v in sc[2:]):
        return "Upsample(other)", {"detail": f"mode={mode!r}, scales={sc.tolist()} (nearest, [1, 1, sh, sw] integer >= 1 only)"}
    return "Upsample", {"scales": (int(sc[2]), int(sc[3]))}


def _resize(a: dict, consts: dict, opset: int) -> tuple[str, dict]:
    """HANDOFF-18 18-1′: ONNX Resize(opset 10+) → ("Resize", {"scales": (sh, sw)}) — Upsample과 같은 params(apply_node가 같은
    repeat_interleave 규칙을 쓴다). 입력은 자리로 읽는다(a["_raw_inputs"], 빈 이름 = 생략된 선택 입력):
      opset 10: (X, scales), 속성 mode만 — coordinate_transformation_mode·nearest_mode가 없고 의미는 opset 9 Upsample(원 좌표 = i / s,
        최근접 = floor)과 같다고 본다(정수 scales ≥ 1 = 확대·항등).
      opset 11+: (X, roi, scales, sizes) — roi·scales·sizes는 opset 13+에서 선택.
    받는 것(전부 만족할 때만): mode "nearest" · coordinate_transformation_mode "asymmetric"(opset 11+ 기본은 half_pixel이라 속성이 있어야
      함) · nearest_mode "floor"(opset 11+ 기본 round_prefer_floor는 거부 — 아래) · scales 상수 [1, 1, sh, sw], sh·sw 정수 ≥ 1 · sizes 없음
      (빈 이름 또는 원소 0개 상수) · roi 없음 또는 원소 0개 상수 · antialias 0 · exclude_outside 0 · axes 없음 ·
      keep_aspect_ratio_policy "stretch". cubic_coeff_a(cubic 전용)·extrapolation_value(tf_crop_and_resize 전용)는 이 경우 의미가 없어 보지 않는다.
    정확성: asymmetric이면 출력 색인 i의 원 좌표 = i / s. 정수 s에서 i = q·s + r(0 ≤ r < s)이면 i / s = q + r/s이고 floor = q = i // s —
      repeat_interleave(s)의 out[i] = in[i // s]와 같다(s가 2의 거듭제곱이면 float32 나눗셈도 정확; 그 밖의 정수 s는 i < 2^22 범위에서
      나눗셈 반올림이 정수 경계를 넘지 않음). 출력 길이 = floor(H·s) = H·s.
    round_prefer_floor를 거부하는 이유(보수적 선택 — 사람 판단 대상): round_prefer_floor(q + r/s)는 r/s ≤ ½이면 q, r/s > ½이면 q + 1이다.
      s ∈ {1, 2}면 r/s ∈ {0, ½}라 floor와 같고, s ≥ 3이면 r = s − 1에서 r/s > ½라 다르다(예 s = 3, i = 2 → floor 0, round_prefer_floor 1).
      즉 s ≤ 2에서는 받아도 정확하지만 collins는 floor라 필요 없고, 받는 집합을 최소로 둔다(필요해지면 s ≤ 2 조건으로 넓힐 수 있음).
      round_prefer_ceil·ceil은 s = 2에서도 다르다(r/s = ½ → q + 1)."""
    s_ = lambda k, d: (lambda v: v.decode() if isinstance(v, bytes) else v)(a.get(k, d))
    raw = a.get("_raw_inputs", [])
    opt = lambda k: raw[k] if len(raw) > k and raw[k] else None
    mode = s_("mode", "nearest")
    if opset >= 11:
        ctm, nm = s_("coordinate_transformation_mode", "half_pixel"), s_("nearest_mode", "round_prefer_floor")
        roi, sc_name, sz_name = opt(1), opt(2), opt(3)
    else:
        ctm, nm = "asymmetric", "floor"
        roi, sc_name, sz_name = None, opt(1), None
    other = lambda d: ("Resize(other)", {"detail": d})
    if mode != "nearest" or ctm != "asymmetric" or nm != "floor":
        return other(f"mode={mode!r}, coordinate_transformation_mode={ctm!r}, nearest_mode={nm!r} (nearest, asymmetric, floor only)")
    if a.get("antialias", 0) or a.get("exclude_outside", 0) or "axes" in a or s_("keep_aspect_ratio_policy", "stretch") != "stretch":
        extra = {k: a[k] for k in ("antialias", "exclude_outside", "axes", "keep_aspect_ratio_policy") if k in a}
        return other(f"non-default attributes {extra}")
    empty = lambda nm_: nm_ is None or (nm_ in consts and np.asarray(consts[nm_]).size == 0)
    if not empty(roi):
        return other("roi must be empty or absent")
    if not empty(sz_name):
        return other("sizes input not supported (scales only)")
    if sc_name is None or sc_name not in consts:
        return other("scales must be a constant input (initializer or Constant node)")
    sc = np.asarray(consts[sc_name], dtype=np.float64).ravel()
    if sc.size != 4 or sc[0] != 1 or sc[1] != 1 or any(v < 1 or v != np.round(v) for v in sc[2:]):
        return other(f"scales={sc.tolist()} ([1, 1, sh, sw] integer >= 1 only)")
    return "Resize", {"scales": (int(sc[2]), int(sc[3]))}


def _normalize_f1a(op: str, a: dict, ins: list[str], var: list[str], consts: dict, opset: int, vec_mode: bool) -> tuple[str, dict]:
    """F1-A: Slice · Gather(상수 색인) · Transpose · Squeeze · Unsqueeze → (정규화 op 이름, params). 변수 입력은 데이터(첫 입력) 하나여야
    한다. 축의 음수 정규화·배치 축 검사는 계수(rank)가 필요하므로 apply_node에서 한다(_infer_step이 걸러 op 이름을 바꾼다).
    1-D(벡터) 입력 모델은 ONNX 축과 내부 축(배치 축을 붙임)이 어긋나므로 지원 밖으로 둔다."""
    if vec_mode:
        return f"{op}(vector model)", {"detail": f"{op} in a 1-D (no batch axis) input model"}
    if len(var) != 1 or ins[0] != var[0]:
        name = "Gather(var indices)" if op == "Gather" else f"{op}(var params)"
        return name, {"detail": f"{op} needs a variable data input and constant other inputs"}
    ints = lambda v: [int(t) for t in np.asarray(v, dtype=np.int64).ravel()]
    if op == "Slice":
        if opset < 10:
            starts, ends = ints(a["starts"]), ints(a["ends"])
            axes = ints(a["axes"]) if "axes" in a else list(range(len(starts)))
            steps = [1] * len(starts)
        else:
            raw = a.get("_raw_inputs", ins)
            opt = lambda k: consts[raw[k]] if len(raw) > k and raw[k] else None
            starts, ends = ints(opt(1)), ints(opt(2))
            axes = ints(opt(3)) if opt(3) is not None else list(range(len(starts)))
            steps = ints(opt(4)) if opt(4) is not None else [1] * len(starts)
        if not (len(starts) == len(ends) == len(axes) == len(steps)) or 0 in steps:
            return "Slice(other)", {"detail": f"starts={starts} ends={ends} axes={axes} steps={steps}"}
        return "Slice", {"starts": starts, "ends": ends, "axes": axes, "steps": steps}
    if op == "Gather":
        return "Gather", {"axis": int(a.get("axis", 0)), "indices": np.asarray(consts[ins[1]], dtype=np.int64)}
    if op == "Transpose":
        perm = a.get("perm")
        if perm is None or int(perm[0]) != 0:
            return "Transpose(batch axis)", {"detail": f"perm={None if perm is None else list(perm)} (perm[0] must be 0)"}
        return "Transpose", {"perm": [int(v) for v in perm]}
    # Squeeze · Unsqueeze: axes는 opset < 13이면 속성, 아니면 두 번째(상수) 입력
    axes = (ints(a["axes"]) if "axes" in a else None) if opset < 13 else (ints(consts[ins[1]]) if len(ins) > 1 else None)
    if axes is None:
        return f"{op}(no axes)", {"detail": f"{op} without axes (would act on the batch axis of a batch-1 ONNX tensor)"}
    return op, {"axes": axes}


# ---------------------------------------------------------------- F1-B: BatchNormalization · Shape · Cast · rank 확인

_FLOAT_CASTS = (onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE, onnx.TensorProto.FLOAT16)


def _batchnorm(a: dict, ins: list[str], var: list[str], consts: dict) -> tuple[str, dict]:
    """추론 모드 BatchNormalization(x, scale, B, mean, var) → Affine(채널별 a = scale/√(var+ε), b = B − mean·a; float64로 계산 뒤
    float32). scale·shift는 여기서 (C,) — 입력 rank에 맞춘 (C,1,…,1) 모양은 _shape_checked가, 앞 Conv/Gemm/MatMul로 접기는
    _fold_batchnorm이 한다(접기는 float64 a·b(_bn64)를 쓴다). 학습 모드·변수 통계·spatial=0은 지원 밖."""
    if a.get("training_mode", 0):
        return "BatchNormalization(training)", {"detail": "training_mode=1 or running mean/var outputs used"}
    if len(var) != 1 or ins[0] != var[0] or len(ins) != 5:
        return "BatchNormalization(var params)", {"detail": "scale, B, mean, var must be constants"}
    if a.get("spatial", 1) != 1:
        return "BatchNormalization(spatial=0)", {"detail": "per-element statistics (opset < 9 spatial=0)"}
    sc, B, mean, v = (np.asarray(consts[i], dtype=np.float64).ravel() for i in ins[1:])
    eps = float(a.get("epsilon", 1e-5))
    if not (sc.size == B.size == mean.size == v.size) or np.any(v + eps <= 0):
        return "BatchNormalization(params)", {"detail": "inconsistent channel params or var + eps <= 0"}
    a64 = sc / np.sqrt(v + eps)
    b64 = B - mean * a64
    return "Affine", {"scale": a64.astype(np.float32), "shift": b64.astype(np.float32), "orig": "BatchNormalization", "_bn64": (a64, b64)}


def _shape_const(a: dict, x: str, shapes: dict[str, tuple], input_name: str, onnx_input_shape: tuple, vec_mode: bool) -> np.ndarray | None:
    """변수 텐서 x의 Shape(opset 15 start·end 포함)를 int64 상수로. 모양은 ONNX 선언 기준: 1-D 벡터 모델은 그래프 입력만
    onnx_input_shape(배치 축 없음 — 중간 텐서의 ONNX 모양은 보장하지 못해 접지 않는다), 그 밖은 배치 1 모양(동적 축 = 1;
    배치 1을 담은 Reshape 목표는 _reshape_target이 배치 N으로 옮긴다). 모양을 모르면 None(→ 지원 밖 'Shape' 노드로 남음)."""
    if vec_mode:
        s = onnx_input_shape if x == input_name else None
    else:
        s = shapes.get(x)
    if s is None:
        return None
    s = list(s)
    start, end = a.get("start", 0), a.get("end", None)
    return np.array(s[start:end] if end is not None else s[start:], dtype=np.int64)


def _shape_checked(op: str, params: dict, var: list[str], shapes: dict[str, tuple]) -> tuple[str, dict]:
    """입력 rank가 있어야 확정되는 규칙(BatchNormalization의 채널 축 모양, Concat 음의 축·axis 0, MatMulLeft의 x rank ≥ 3)을
    진행 중 모양(shapes, 배치 1)으로 확인·확정한다. 모양을 모르면(지원 밖 op 뒤) 지원 밖 이름으로 둔다."""
    if not (op in ("Concat", "MatMulLeft", "Mul2", "ReduceSum") or (op == "Affine" and params.get("orig") == "BatchNormalization")):
        return op, params
    xs = [shapes.get(v) for v in var]
    if any(s is None for s in xs):
        return f"{params.get('orig', op)}(shape unknown)", {"detail": "input shape not inferred (after an unsupported op)"}
    s = xs[0]
    if op == "Mul2":  # H16e-3: 브로드캐스트 없는 원소별 곱만(lsnc·adaptive_cruise 합성은 모양 같음)
        if xs[0] != xs[1]:
            return "Mul(var,var broadcast)", {"detail": f"Mul of two variables with shapes {xs[0]} and {xs[1]} (equal shapes only)"}
        return op, params
    if op == "ReduceSum":  # H16e-3: (1, n) 마지막 축 합, keepdims 1 → Gemm W = 1 (1, n), b = 0
        r = len(s)
        ax = sorted({x % r for x in params["axes"]}) if all(-r <= x < r for x in params["axes"]) else None
        if r != 2 or ax != [1] or params["keepdims"] != 1:
            return "ReduceSum(other)", {
                "detail": f"only rank-2 input, axes=[1|-1], keepdims=1 (input {s}, axes {params['axes']}, keepdims {params['keepdims']})"
            }
        return "Gemm", {"W": np.ones((1, s[1]), np.float32), "b": np.zeros(1, np.float32), "orig": "ReduceSum"}
    if op == "MatMulLeft":
        if len(s) < 3 or s[-2] != params["W"].shape[1]:
            return "MatMul(const×var)", {"detail": f"W {params['W'].shape} @ x {s}: needs x rank >= 3 (batch kept)"}
        return op, params
    if op == "Concat":
        r = len(s)
        if params["axis"] < -r or params["axis"] >= r or params["axis"] % r == 0:
            return "Concat(axis 0)", {"detail": f"axis {params['axis']} of rank {r} (batch axis or out of range)"}
        return op, {**params, "axis": params["axis"] % r}
    C = params["scale"].size  # BatchNormalization → Affine
    if len(s) < 2 or s[1] != C:
        return "BatchNormalization(shape)", {"detail": f"input {s} vs {C} channels"}
    bshape = (C,) + (1,) * (len(s) - 2)
    return op, {**params, "scale": params["scale"].reshape(bshape), "shift": params["shift"].reshape(bshape)}


def _fold_batchnorm(nodes: dict[str, Node], shapes: dict[str, tuple], output_name: str) -> None:
    """적재 뒤 패스: BatchNormalization에서 온 Affine의 변수 입력을 만든 노드가 Conv/Gemm/MatMul(출력 rank 2 — 채널 축 1 = W 출력 축)
    또는 ConvTranspose(H-14 14-2 — 출력 채널 축 = W.shape[1], W[:, c] ← W[:, c]·a[c])
    이고 그 텐서의 소비자가 이 BN 하나뿐이며 그래프 출력이 아니면, W[c] ← W[c]·a[c], b[c] ← b[c]·a[c] + b_bn[c](float64로 계산 뒤
    float32, Conv·ConvTranspose는 has_bias=True)로 접고 BN 노드를 없앤다 — 접힌 노드의 이름은 BN 출력 텐서 이름(Node.name = 출력 텐서 규약),
    앞 노드의 출력 텐서는 사라진다(shapes에서도 뺀다). 연쇄 BN은 ONNX 순서대로 차례로 접힌다. 못 접으면 Affine 그대로."""
    cnt: dict[str, int] = {}
    for node in nodes.values():
        for i in node.inputs:
            cnt[i] = cnt.get(i, 0) + 1
    for name in list(nodes):
        bn = nodes[name]
        if bn.op != "Affine" or bn.params.get("orig") != "BatchNormalization":
            continue
        p = bn.inputs[0]
        prod = nodes.get(p)
        if prod is None or prod.op not in ("Conv", "Gemm", "MatMul", "ConvTranspose") or cnt.get(p, 0) != 1 or p == output_name:
            continue
        if prod.op not in ("Conv", "ConvTranspose") and len(shapes.get(p, ())) != 2:
            continue
        a64, b64 = bn.params["_bn64"]
        pp = dict(prod.params)
        W = np.asarray(pp["W"], dtype=np.float64)
        if prod.op == "ConvTranspose":  # H-14 14-2: W (C_in, C_out, kh, kw) — 출력 채널 축 1
            if W.shape[1] != a64.size:
                continue
            pp["W"] = (W * a64.reshape(1, -1, 1, 1)).astype(np.float32)
        else:
            if W.shape[0] != a64.size:
                continue
            pp["W"] = (W * a64.reshape((-1,) + (1,) * (W.ndim - 1))).astype(np.float32)
        pp["b"] = (np.asarray(pp["b"], dtype=np.float64) * a64 + b64).astype(np.float32)
        if prod.op in ("Conv", "ConvTranspose"):
            pp["has_bias"] = True
        pp["folded_bn"] = bn.params.get("onnx_name", name)
        nodes[name] = Node(name, prod.op, prod.inputs, pp)
        del nodes[p]
        shapes.pop(p, None)
