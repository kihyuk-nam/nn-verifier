"""LirpaAbstraction — auto_LiRPA(α,β-CROWN 팀, BSD-3) 오라클 어댑터(HANDOFF-08-L F14-1). 우리 Graph를 torch nn.Module로 옮겨
BoundedModule에 넣고, 같은 조각 상자·같은 중간 구간(Inter, ReLU 입력만 주입)에서 IBP / backward(CROWN) / CROWN-Optimized(α) 하한을 낸다.
우리 엔진(crown·ibp)과 대조하는 **검사용**이며, 판정 경로(run·loop)에는 아직 연결하지 않는다.

보장하는 것: 변환 모듈이 무작위 3점에서 graph.run과 상대오차 1e-5 이내로 같고(아니면 EngineUnsupported), ReLU 입력 이름 매핑이 모양·값으로
  확인되며, 상자·주입 구간을 float32로 바꿀 때 바깥쪽으로 반올림한다(구간이 좁아지지 않는다). 지원 밖 op·변환 불일치는 조용히 넘기지 않고
  EngineUnsupported(reason)로 알린다.
보장하지 않는 것: auto_LiRPA 자체의 건전성(외부 코드 — float32, 방향 반올림 없음, 여유 pad 없음), 우리 crown과 같은 값(완화 선택이 다를 수 있음;
  backward는 우리 α0과 맞추려 'zero-lb' 하한 기울기를 쓴다), 분할 조각의 β(1차 범위는 분할 반영 중간 구간 주입만 — 상위 집합이라 건전).

Basis
  Literature: Xu, K. et al. (2020). Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond (auto_LiRPA).
    NeurIPS 2020. arXiv:2002.12920.
  Our variant: none. This module is an adapter only. It calls the auto_LiRPA library as an oracle engine (F14).
  Reference code: auto_LiRPA — called as a library, no code copied.
  History: F14-1, F14-2, F14-4 (HANDOFF-08-L); DECISIONS -104.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from nn_verifier.abstraction.base import Abstraction, BoundResult, Inter, combine_rows, relu_inputs, stack_objectives
from nn_verifier.abstraction.crown import _piece
from nn_verifier.spec.types import Problem

try:
    from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
    from auto_LiRPA.patches import Patches

    HAS_LIRPA = True
except ImportError:  # 선택 의존(pip install .[lirpa]) — import 자체는 성공하고 생성 시 EngineUnsupported
    BoundedModule = BoundedTensor = PerturbationLpNorm = Patches = None
    HAS_LIRPA = False

LIRPA_OPS = ("Gemm", "MatMul", "Conv", "Relu", "Affine", "Add2", "Flatten", "Reshape", "Pad", "AveragePool", "GlobalAveragePool")
METHODS = ("IBP", "backward", "CROWN-Optimized")
CONVERT_RTOL = 1e-5


class EngineUnsupported(RuntimeError):
    """reason 문자열: "lirpa_unsupported_op:<op>" | "lirpa_not_installed" | "lirpa_shape_mismatch:<tensor>" |
    "lirpa_convert_mismatch" | "lirpa_name_map_mismatch:<tensor>" 등."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason, self.detail = reason, detail
        super().__init__(reason + (f" — {detail}" if detail else ""))


# ---------------------------------------------------------------- float64 → float32 바깥 캐스트


def outward_f32(l: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """l32 ≤ l, u32 ≥ u가 되게 float32로(가까운 값으로 바꾼 뒤 안쪽으로 들어갔으면 한 칸 바깥으로)."""
    l, u = np.asarray(l, np.float64), np.asarray(u, np.float64)
    l32, u32 = l.astype(np.float32), u.astype(np.float32)
    l32 = np.where(l32.astype(np.float64) > l, np.nextafter(l32, np.float32(-np.inf)), l32).astype(np.float32)
    u32 = np.where(u32.astype(np.float64) < u, np.nextafter(u32, np.float32(np.inf)), u32).astype(np.float32)
    return l32, u32


class _default_dtype:
    """double_fp: α,β-CROWN의 --double_fp처럼 torch 기본 dtype을 float64로(그들 내부가 만드는 상수 텐서까지 float64가 되게;
    F14-4 실측에서 기본 dtype이 float32면 concretize_constant에서 float×double 불일치가 났다). 블록을 나가면 복구."""

    def __init__(self, on: bool):
        self.on = on

    def __enter__(self):
        self.prev = torch.get_default_dtype()
        if self.on:
            torch.set_default_dtype(torch.float64)

    def __exit__(self, *a):
        torch.set_default_dtype(self.prev)


# ---------------------------------------------------------------- Graph → nn.Module


def _zero_pad(x: torch.Tensor, eye: torch.Tensor, l: int, r: int, t: int, b: int) -> torch.Tensor:
    """NCHW 0-채움(왼·오른·위·아래). 설치본 BoundPad는 이 torch에서 F.pad/ZeroPad2d 추적이 실패하므로(BoundPad.forward 인자 누락)
    항등 1×1 Conv(대칭 padding) + Slice로 같은 값을 만든다 — 둘 다 auto_LiRPA가 선형으로 정확히 다루는 연산."""
    if not (l or r or t or b):
        return x
    ph, pw = max(t, b), max(l, r)
    y = F.conv2d(x, eye, padding=(ph, pw))
    H, W = x.shape[2] + t + b, x.shape[3] + l + r
    return y[:, :, ph - t : ph - t + H, pw - l : pw - l + W]


class _GraphModule(nn.Module):
    """graph.order를 그대로 도는 forward. 가중치는 nn.Parameter(requires_grad=False). 마지막에 평탄화(C는 평탄 출력 차원 기준)."""

    def __init__(self, graph, dtype: torch.dtype):
        super().__init__()
        self.g = graph
        self.steps: list[tuple[str, str, list[str], dict]] = []
        self._k = 0
        for n in graph.order:
            node = graph.nodes[n]
            if node.op not in LIRPA_OPS:
                raise EngineUnsupported(f"lirpa_unsupported_op:{node.op}", node.params.get("onnx_name", n))
            self.steps.append((n, node.op, list(node.inputs), self._prepare(node, dtype)))

    def _buf(self, a, dtype) -> str:
        name = f"w{self._k}"
        self._k += 1
        # Parameter(requires_grad=False)로 둔다 — buffer면 설치본 backward_bound.get_sparse_C(539행)의 list(self.parameters())[0]이
        # 비어 IndexError(Conv 망의 자체 중간 구간·CROWN-Optimized 경로에서 실측, F14-2 TinyYOLO).
        self.register_parameter(name, nn.Parameter(torch.as_tensor(np.asarray(a), dtype=dtype).clone(), requires_grad=False))
        return name

    def _eye(self, c: int, dtype) -> str:
        return self._buf(np.eye(c).reshape(c, c, 1, 1), dtype)

    def _prepare(self, node, dtype) -> dict:
        op, p, g = node.op, node.params, self.g
        in_shape = g.shapes.get(node.inputs[0]) if node.inputs else None
        out_shape = g.shapes.get(node.name)
        if op in ("Gemm", "MatMul"):
            return {"W": self._buf(p["W"], dtype), "b": self._buf(p["b"], dtype)}
        if op == "Conv":
            t, l, b_, r = p["pads"]
            q = {"W": self._buf(p["W"], dtype), "b": self._buf(p["b"], dtype), "stride": tuple(p["strides"])}
            if (t, l) == (b_, r):
                q["pad"] = (t, l)
            else:
                q["pad"], q["zp"] = (0, 0), (l, r, t, b_)
                q["eye"] = self._eye(in_shape[1], dtype)
            return q
        if op == "Affine":
            return {"scale": self._buf(p["scale"], dtype), "shift": self._buf(p["shift"], dtype)}
        if op in ("Flatten", "Reshape"):
            if out_shape is None or out_shape[0] != 1:
                raise EngineUnsupported(f"lirpa_unsupported_op:{op}(batch axis {out_shape})", node.name)
            return {"shape": tuple(out_shape)}
        if op == "Pad":
            tp = tuple(p["torch_pads"])  # 마지막 축부터 (앞, 뒤) 쌍
            if len(in_shape or ()) != 4 or any(tp[4:]):
                raise EngineUnsupported(f"lirpa_unsupported_op:Pad(non-spatial {tp})", node.name)
            tp = tp + (0,) * (4 - len(tp))
            return {"zp": (tp[0], tp[1], tp[2], tp[3]), "eye": self._eye(in_shape[1], dtype)}
        if op == "AveragePool":
            t, l, b_, r = p["pads"]
            k = tuple(p["kernel"])
            q = {"k": k, "stride": tuple(p["strides"])}
            if any(p["pads"]):  # 0-채움 후 합 / divisor (graph.apply_node와 같은 식, count_include_pad 반영)
                q["zp"], q["eye"] = (l, r, t, b_), self._eye(in_shape[1], dtype)
                q["mul"] = self._buf(np.float32(k[0] * k[1]) / np.asarray(p["divisor"], np.float32), dtype)
            return q
        if op == "GlobalAveragePool":
            if len(in_shape or ()) != 4:
                raise EngineUnsupported("lirpa_unsupported_op:GlobalAveragePool(non-2D)", node.name)
            return {"k": tuple(in_shape[2:])}
        return {}  # Relu, Add2

    def forward_all(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        v = {self.g.input_name: x}
        for n, op, ins, q in self.steps:
            a = v[ins[0]] if ins else None
            B = lambda k: getattr(self, q[k])  # noqa: E731
            if op in ("Gemm", "MatMul"):
                y = F.linear(a, B("W"), B("b"))
            elif op == "Conv":
                if "zp" in q:
                    a = _zero_pad(a, B("eye"), *q["zp"])
                y = F.conv2d(a, B("W"), B("b"), stride=q["stride"], padding=q["pad"])
            elif op == "Relu":
                y = torch.relu(a)
            elif op == "Affine":
                y = a * B("scale") + B("shift")
            elif op == "Add2":
                y = v[ins[0]] + v[ins[1]]
            elif op in ("Flatten", "Reshape"):
                y = a.reshape(q["shape"])
            elif op == "Pad":
                y = _zero_pad(a, B("eye"), *q["zp"])
            elif op == "AveragePool":
                if "zp" in q:
                    y = F.avg_pool2d(_zero_pad(a, B("eye"), *q["zp"]), q["k"], q["stride"]) * B("mul")
                else:
                    y = F.avg_pool2d(a, q["k"], q["stride"])
            elif op == "GlobalAveragePool":
                y = F.avg_pool2d(a, q["k"])
            else:  # _prepare에서 걸렀으므로 오지 않는다
                raise EngineUnsupported(f"lirpa_unsupported_op:{op}", n)
            v[n] = y
        return v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_all(x)[self.g.output_name].reshape(1, -1)


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return float((a - b).abs().max() / max(1.0, float(b.abs().max()))) if b.numel() else 0.0


@dataclass
class LirpaNet:
    module: _GraphModule
    bm: Any  # BoundedModule
    name_map: dict[str, str]  # 우리 ReLU 입력 텐서 이름 → 그들 노드 이름
    input_node: str
    final_node: str
    dtype: torch.dtype
    relu_option: str
    info: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 어댑터


class LirpaAbstraction(Abstraction):
    name = "lirpa"
    engine = "auto_LiRPA 5a098e8"
    arithmetic = "float32, no pad, no directed rounding (auto_LiRPA)"

    def __init__(
        self,
        method: str = "backward",
        iters: int = 20,
        lr: float = 0.1,
        lr_decay: float | None = None,
        double_fp: bool = False,
        relu_option: str | None = None,
        early_stop_patience: int | None = None,
        bound_opts: dict | None = None,
    ):
        """relu_option: auto_LiRPA activation_bound_option. None이면 backward·IBP는 'zero-lb'(불안정 ReLU 하한 기울기 0 = 우리 α0와 같은
        완화), CROWN-Optimized는 그들 기본 'adaptive'(α 초기값). early_stop_patience: None이면 그들 기본(10)."""
        if not HAS_LIRPA:
            raise EngineUnsupported("lirpa_not_installed", "pip install .[lirpa]")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}: {method!r}")
        self.method, self.iters, self.lr, self.lr_decay = method, int(iters), float(lr), lr_decay
        self.double_fp = bool(double_fp)
        self.relu_option = relu_option or ("adaptive" if method == "CROWN-Optimized" else "zero-lb")
        self.early_stop_patience = early_stop_patience
        self.bound_opts = dict(bound_opts or {})  # 그 밖의 BoundedModule bound_opts(예: crown_batch_size — F14-2 TinyYOLO OOM 대응 실험)
        if double_fp:
            self.arithmetic = "float64, no pad, no directed rounding (auto_LiRPA)"
        self._cache: dict[tuple, LirpaNet] = {}
        self.last_info: dict = {}

    @property
    def _dtype(self) -> torch.dtype:
        return torch.float64 if self.double_fp else torch.float32

    def opt_args(self) -> dict:
        """bound_opts['optimize_bound_args']에 넣는 값 — 키 이름은 설치본 optimized_bounds.default_optimize_bound_args."""
        a = {"iteration": self.iters, "lr_alpha": self.lr}
        if self.lr_decay is not None:
            a["lr_decay"] = float(self.lr_decay)
        if self.early_stop_patience is not None:
            a["early_stop_patience"] = int(self.early_stop_patience)
        return a

    # ------------------------------------------------------------ 변환·매핑

    def convert(self, graph) -> LirpaNet:
        key = (graph.hash, self.relu_option, self.double_fp, tuple(sorted(self.bound_opts.items())))
        net = self._cache.get(key)
        if net is not None:
            return net
        with _default_dtype(self.double_fp):
            return self._convert(graph, key)

    def _convert(self, graph, key) -> LirpaNet:
        dt = self._dtype
        module = _GraphModule(graph, dt).eval()
        rng = np.random.default_rng(0)
        xs = [torch.as_tensor(rng.normal(size=graph.input_shape), dtype=dt) for _ in range(3)]
        # (1) 값 검증: 변환 모듈 vs graph.run (출력 텐서, 평탄화 전)
        with torch.no_grad():
            for x in xs:
                ours = graph.run(x.float(), keep_all=True)
                theirs = module.forward_all(x)
                for t in (graph.output_name,):
                    if tuple(theirs[t].shape) != tuple(ours[t].shape):
                        raise EngineUnsupported(f"lirpa_shape_mismatch:{t}", f"{tuple(theirs[t].shape)} vs {tuple(ours[t].shape)}")
                    e = _rel_err(theirs[t], ours[t])
                    if e > CONVERT_RTOL:
                        raise EngineUnsupported("lirpa_convert_mismatch", f"{t}: rel err {e:.3g}")
        opts = {"activation_bound_option": self.relu_option, "verbosity": 0, "optimize_bound_args": self.opt_args(), **self.bound_opts}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                bm = BoundedModule(module, xs[0].clone(), bound_opts=opts, device="cpu")
            except EngineUnsupported:
                raise
            except Exception as e:  # 그들 추적·연산자 지원 실패
                raise EngineUnsupported("lirpa_trace_failed", f"{type(e).__name__}: {str(e)[:200]}") from e
        # (2) 이름 매핑: BoundRelu(위상 순, bound_general 535행) 입력 노드 ↔ relu_inputs(graph)
        ours_names = relu_inputs(graph)
        their_relu_in = [r.inputs[0] for r in bm.relus]
        if len(their_relu_in) != len(ours_names):
            raise EngineUnsupported("lirpa_name_map_mismatch:count", f"{len(their_relu_in)} relus vs ours {len(ours_names)}")
        name_map = {o: n.name for o, n in zip(ours_names, their_relu_in)}
        with torch.no_grad():
            for x in xs[:2]:
                bm(x.clone())
                ours = graph.run(x.float(), keep_all=True)
                for o, n in zip(ours_names, their_relu_in):
                    fv = n.forward_value
                    if tuple(fv.shape) != tuple(ours[o].shape):
                        raise EngineUnsupported(f"lirpa_name_map_mismatch:{o}", f"shape {tuple(fv.shape)} vs {tuple(ours[o].shape)}")
                    e = _rel_err(fv, ours[o])
                    if e > CONVERT_RTOL:
                        raise EngineUnsupported(f"lirpa_name_map_mismatch:{o}", f"rel err {e:.3g}")
        net = LirpaNet(module, bm, name_map, bm.input_name[0], bm.output_name[0], dt, self.relu_option)
        self._cache[key] = net
        return net

    # ------------------------------------------------------------ 하한

    def _bounded_input(self, net: LirpaNet, box, shape) -> Any:
        l32, u32 = outward_f32(box.lo, box.hi) if not self.double_fp else (box.lo, box.hi)
        xL = torch.as_tensor(np.asarray(l32).reshape(shape), dtype=net.dtype)
        xU = torch.as_tensor(np.asarray(u32).reshape(shape), dtype=net.dtype)
        return BoundedTensor((xL + xU) / 2, PerturbationLpNorm(norm=np.inf, x_L=xL, x_U=xU))

    def _interm(self, net: LirpaNet, inter: Inter, graph) -> dict:
        out = {}
        for o, n in net.name_map.items():
            if o == graph.input_name:  # ReLU가 입력에 바로 붙은 경우 — 상자가 이미 그 구간
                continue
            l, u = inter.bounds[o]
            if self.double_fp:
                l32, u32 = np.asarray(l, np.float64), np.asarray(u, np.float64)
            else:
                l32, u32 = outward_f32(l, u)
            shp = tuple(net.bm[n].output_shape) if getattr(net.bm[n], "output_shape", None) is not None else l.shape
            if int(np.prod(shp)) != l32.size:
                raise EngineUnsupported(f"lirpa_shape_mismatch:{o}", f"{shp} vs {l.shape}")
            out[n] = (torch.as_tensor(l32.reshape(shp), dtype=net.dtype), torch.as_tensor(u32.reshape(shp), dtype=net.dtype))
        return out

    def bound(self, problem: Problem, domain: Any | None = None, inter: Inter | None = None) -> BoundResult:
        g = problem.graph
        t0 = time.perf_counter()
        hit = (g.hash, self.relu_option, self.double_fp, tuple(sorted(self.bound_opts.items()))) in self._cache
        net = self.convert(g)
        t_convert = 0.0 if hit else time.perf_counter() - t0
        inject = not (inter is None and domain is None)
        if inject:
            box, inter_d, splits = _piece(problem, domain, inter)
        else:
            from nn_verifier.abstraction.base import box_for

            box, inter_d, splits = box_for(None, problem), None, []
        C, d, term = stack_objectives(problem)
        x = self._bounded_input(net, box, g.input_shape)
        info = {
            "method": self.method,
            "iters": self.iters if self.method == "CROWN-Optimized" else 0,
            "relu_option": self.relu_option,
            "splits": len(splits),
            "beta": False,
            "t_convert": t_convert,
            "dtype": str(net.dtype).replace("torch.", ""),
        }
        A = None
        t1 = time.perf_counter()
        with warnings.catch_warnings(), _default_dtype(self.double_fp):
            warnings.simplefilter("ignore")
            if self.method == "IBP":
                # 그들 IBP_general은 C가 있으면 마지막 Linear에 C를 접어 넣는다(interval_bound.py 57행) — 우리 IbpAbstraction과
                # 같은 식(출력 구간에 C)을 대조하려고 C 없이 출력 구간만 받아 C는 여기서(float64) 적용한다. 주입 없음.
                lb, ub = net.bm.compute_bounds(x=(x,), method="IBP")
                l, u = lb.detach().double().numpy().reshape(-1), ub.detach().double().numpy().reshape(-1)
                info["interm_injected"] = False
                Lr32 = np.clip(C, 0, None) @ l + np.clip(C, None, 0) @ u
                L_rows = Lr32 - d
            else:
                interm = self._interm(net, inter_d, g) if inject else None
                info["interm_injected"] = bool(interm)
                if self.method == "CROWN-Optimized":
                    net.bm.set_bound_opts({"optimize_bound_args": self.opt_args()})
                C_t = torch.as_tensor(C, dtype=net.dtype).unsqueeze(0)
                ret = net.bm.compute_bounds(
                    x=(x,),
                    method=self.method,
                    C=C_t,
                    interm_bounds=interm,
                    bound_upper=False,
                    return_A=True,
                    needed_A_dict={net.final_node: [net.input_node]},
                )
                lb, A_dict = ret[0], ret[-1]
                Lr32 = lb[0].detach().double().numpy()
                L_rows = Lr32 - d
                lA = A_dict[net.final_node][net.input_node]["lA"]
                if isinstance(lA, Patches):
                    lA = lA.to_matrix(tuple(net.bm[net.input_node].output_shape)).transpose(0, 1)
                A = lA.detach().double().reshape(lb.shape[0], C.shape[0], -1)[0].numpy()
        info["t_bound"] = time.perf_counter() - t1
        info["L_rows_f32"] = np.asarray(Lr32, np.float32) if net.dtype == torch.float32 else np.asarray(Lr32)
        if self.method == "CROWN-Optimized":
            info["opt_args"] = dict(net.bm.bound_opts["optimize_bound_args"], loss_reduction_func=None, stop_criterion_func=None)
            info["opt_args"] = {
                k: info["opt_args"][k]
                for k in ("iteration", "lr_alpha", "lr_decay", "early_stop_patience", "keep_best", "fix_interm_bounds", "init_alpha")
            }
        self.last_info = info
        return BoundResult(L=combine_rows(L_rows, term), L_rows=L_rows, A=A, alpha=None, beta=None, lam_relu=None)
