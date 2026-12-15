"""ZonoAbstraction — 어파인 형식(중심 + 잡음 생성자 + 구간 나머지) DAG 순전파, ReLU는 DeepZ, 출력에서 L·relevance·out_set.
층별 중간 구간(inter="zono", 순서 8c)도 여기(intermediate) — 순전파 핵심은 이 모듈의 _forward 하나다.

보장하는 것: 실수 산술에서 모든 x∈B, 모든 텐서 t에 대해 t(x) ∈ c + G·e + [−r, r] (e ∈ [−1,1]^k, r ≥ 0 뉴런별), m(x) ≥ L.
  불안정 ReLU는 λ = u/(u−l), 중심 이동 μ = −λl/2, 오차 ±μ(DeepZ) — fold=False면 새 생성자, fold=True면 r에 접는다(생성자 수 = 입력
  생성자 k0로 고정). l,u는 조노토프 구간(+ float32면 여유 pad·(1+|b|))과 IBP 구간의 교집합(둘 다 건전). intermediate()는 모든 텐서의 그 구간.
  Sigmoid(HANDOFF-14 14-1)는 DeepZ 규칙 σ(z) ∈ λz + c0 ± e(λ = 양 끝 기울기 중 작은 값, _deepz_sigmoid) — 오차 e를 ReLU의 μ와 같은
  자리(fold=False 새 생성자 / fold=True r)에 둔다. ReLU만 있는 망은 연산·순서가 종전과 같다(act_inputs = relu_inputs).
보장하지 않는 것: float32 생성자 산술의 반올림 오차 상계(여유는 crown과 같은 경험값, H3-1·DECISIONS -45), fold 구간이 DeepZ보다
  촘촘함(보통 더 헐거움), 큰 망에서의 DeepZ 실행(추정 메모리가 max_bytes를 넘으면 ZonoTooLarge), 원뿔 제한(순전파는 모든 뉴런).

Basis
  Literature: Ghorbal, K., Goubault, E., Putot, S. (2009). The Zonotope Abstract Domain Taylor1+. CAV 2009 (affine forms).
    Singh, G., Gehr, T., Mirman, M., Püschel, M., Vechev, M. (2018). Fast and Effective Robustness Certification (DeepZ).
    NeurIPS 2018 (zonotope transformers for ReLU and sigmoid).
  Our variant: fold=True puts the activation error into the interval remainder r, so the generator count stays fixed (순서 8c).
    Sigmoid uses the DeepZ band. Generators propagate in chunks. A size guard raises ZonoTooLarge before a large allocation.
  Reference code: ERAN (DeepZ) — idea only, no code copied.
  History: 순서 7-0, 8c, 8d, 8h, 9-C, 14-1, 16e-3, 17-1; H3-1; DECISIONS -45.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from nn_verifier.abstraction.ops.registry import REGISTRY
from nn_verifier.abstraction.base import (
    DTYPE,
    BoundResult,
    Abstraction,
    Inter,
    _pad_rows,  # noqa: F401 — re-export (17-1 R1: moved to base.py, shared by ops/add2.py and ops/concat.py)
    act_inputs,
    act_live,
    apply_abs,
    combine_rows,
    get_device,
    stack_objectives,
    tt,
)
from nn_verifier.abstraction.ops.relu import _deepz  # noqa: F401 — re-export (17-1 R1: moved to ops/relu.py)
from nn_verifier.abstraction.ops.sigmoid import _deepz_sigmoid  # noqa: F401 — re-export (17-1 R1: moved to ops/sigmoid.py)
from nn_verifier.model.graph import apply_node
from nn_verifier.spec.types import Problem


class ZonoTooLarge(MemoryError):
    """조밀 생성자 행렬의 추정 크기가 한도를 넘음 — 보고에 '생략'으로 기록할 대상."""


def _abs_sum(G: torch.Tensor, chunk: int | None) -> torch.Tensor:
    """Σ_k |G_k| (생성자 축 합, keepdim) — float64로 누적, chunk개씩(작업 메모리 ≤ chunk × numel)."""
    k = G.shape[0]
    step = k if chunk is None else max(1, int(chunk))
    acc = None
    for s in range(0, k, step):
        part = G[s : s + step].abs().sum(0, keepdim=True, dtype=torch.float64)
        acc = part if acc is None else acc + part
    return acc


def _lin(node, G: torch.Tensor, chunk: int | None, out_shape: tuple) -> torch.Tensor:
    """선형 op의 선형 부분(편향 없음)을 생성자마다 적용 — 생성자 축을 배치로 보고 chunk개씩."""
    k = G.shape[0]
    if node.op in ("Flatten", "Reshape") or chunk is None or k <= chunk:
        return apply_node(node, [G], bias=False)
    out = torch.empty((k, *out_shape[1:]), dtype=G.dtype, device=G.device)
    for s in range(0, k, chunk):
        out[s : s + chunk] = apply_node(node, [G[s : s + chunk]], bias=False)
    return out


class _ZonoCtx:
    """What a structure-op zonotope rule (ops/*.py, OpSpec.zono) may touch inside ZonoAbstraction._forward (HANDOFF-17 17-1 R1).
    Z: tensor name → (c, G, r); B: tensor name → (l, u); fold / gdtype / chunk / isz: the _forward settings;
    check(k, numel, where, isz): size guard (ZonoTooLarge); bound_of(name); can_inplace(name): in-place G update allowed."""

    __slots__ = ("Z", "B", "fold", "gdtype", "chunk", "isz", "check", "bound_of", "can_inplace")

    def __init__(self, Z, B, fold, gdtype, chunk, isz, check, bound_of, can_inplace):
        self.Z, self.B, self.fold, self.gdtype, self.chunk, self.isz = Z, B, fold, gdtype, chunk, isz
        self.check, self.bound_of, self.can_inplace = check, bound_of, can_inplace


class ZonoAbstraction(Abstraction):
    name = "zono"

    def __init__(self, max_bytes: float = 2e9):
        self.max_bytes = max_bytes

    def _check(self, k: int, numel: int, where: str, itemsize: int = 8) -> None:
        need = float(k) * numel * itemsize
        if need > self.max_bytes:
            raise ZonoTooLarge(f"zonotope at {where}: {k} generators × {numel} elements ≈ {need / 1e9:.1f} GB > {self.max_bytes / 1e9:.1f} GB")

    # ------------------------------------------------------------ 순전파 핵심 (bound·intermediate 공통)

    def _forward(
        self,
        problem: Problem,
        inter: Inter | None,
        fold: bool = False,
        chunk: int | None = None,
        gdtype: torch.dtype = DTYPE,
        pad: float = 0.0,
        collect: bool = False,
    ) -> dict:
        """조노토프 DAG 순전파. 텐서마다 (c (1,*s) float64, G (k,*s) gdtype, r (1,*s) float64 | None).
        fold=False(DeepZ): 불안정 ReLU마다 새 생성자 행(μ), r 없음. fold=True: 생성자 k0 고정, r' = λr + μ(불안정)·r(활성)·0(비활성).
        선형 op: c' = f(c), G' = f_lin(G)(chunk개씩), r' = |f_lin|(r). Add2: 합. 구간: c ∓ (Σ|G| + r) → pad → inter와 교집합.
        Sigmoid(14-1): _deepz_sigmoid의 (λ, c0, e) — fold=False면 e > 0 뉴런마다 새 생성자 행(e), fold=True면 (λc + c0, λG, λr + e).
        collect=True면 모든 텐서의 구간을, 아니면 활성(ReLU·Sigmoid) 입력만 계산한다. fold=True에서는 소비자가 하나 남은(별칭 없는) 텐서의 G를
        ReLU·Add2가 제자리에서 고친다(메모리 절약)."""
        g, box = problem.graph, problem.input_set
        rin = box.radius
        idx = np.flatnonzero(rin > 0)
        k0 = max(len(idx), 1)
        isz = torch.empty((), dtype=gdtype).element_size()
        self._check(k0, g.input_dim, g.input_name, isz)
        G0 = torch.zeros(k0, g.input_dim, dtype=gdtype, device=get_device())  # 순서 8f: 생성자도 모듈 장치에
        G0[torch.arange(len(idx), device=G0.device), torch.as_tensor(idx, dtype=torch.long, device=G0.device)] = tt(rin[idx], gdtype)
        c0 = tt(box.center).reshape(g.input_shape)
        Z: dict[str, tuple] = {g.input_name: (c0, G0.reshape(k0, *g.input_shape[1:]), torch.zeros_like(c0) if fold else None)}
        owners: dict[int, int] = {}  # 저장소 → 그것을 쓰는 살아 있는 텐서 수(Reshape 뷰·제자리 연산 별칭)

        def own(G: torch.Tensor, d: int) -> None:
            p = G.untyped_storage().data_ptr()
            owners[p] = owners.get(p, 0) + d
            if owners[p] <= 0:
                owners.pop(p)

        def live_bytes() -> int:
            seen, tot = set(), 0
            for _, G, _ in Z.values():
                p = G.untyped_storage().data_ptr()
                if p not in seen:
                    seen.add(p)
                    tot += G.untyped_storage().nbytes()
            return tot

        own(Z[g.input_name][1], 1)
        remaining = {n: len(c) for n, c in g.consumers.items()}
        act_in = set(act_inputs(g))  # 14-1: ReLU만 있는 망에서는 종전 relu_inputs와 같은 집합
        B: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

        def bound_of(name: str) -> None:
            c, G, r = Z[name]
            rad = _abs_sum(G, chunk)
            if r is not None:
                rad = rad + r
            l, u = c - rad, c + rad
            if pad > 0:  # 여유는 교집합 **전에**(H3-1 순서, crown과 같음)
                l, u = l - pad * (1 + l.abs()), u + pad * (1 + u.abs())
            if inter is not None and name in inter.bounds:
                li, ui = (tt(a, device=l.device) for a in inter.bounds[name])
                l, u = torch.maximum(l, li), torch.minimum(u, ui)
            B[name] = (l, u)

        def can_inplace(name: str) -> bool:
            G = Z[name][1]
            return fold and remaining.get(name, 0) == 1 and name != g.output_name and owners.get(G.untyped_storage().data_ptr(), 0) == 1

        ctx = _ZonoCtx(Z, B, fold, gdtype, chunk, isz, self._check, bound_of, can_inplace)  # 17-1 R1: 구조 op 규칙(ops/)에 넘기는 문맥

        if collect:
            bound_of(g.input_name)
        K = k0
        segs: list[dict] = []  # 활성(ReLU·Sigmoid) 입력 텐서마다 (그 텐서까지의 구간) 시간·추정 피크
        seg_t0, seg_peak, peak = time.perf_counter(), live_bytes(), live_bytes()
        for n in g.order:
            node = g.nodes[n]
            numel = int(np.prod(g.shapes[n]))
            temp = 0
            spec = REGISTRY.get(
                node.op
            )  # 17-1 R1: 등록된 구조 op(Add2·Concat·Mul2)는 자기 조노토프 규칙(ctx 문맥), 활성은 zono_relax, 나머지는 선형 generic
            if spec is not None and spec.zono is not None:
                Z[n] = spec.zono(ctx, node, n, numel)
            elif spec is not None and spec.zono_relax is not None:
                # 17-1 R1: activation (ops/relu.py DeepZ ReLU(z) ∈ λz + μ ± μ; ops/sigmoid.py DeepZ σ(z) ∈ λz + c0 ± e, H-14 14-1).
                # zono_relax gives (λ, shift, error, new-generator mask); fold=False adds one generator row per masked neuron.
                c, G, r = Z[node.inputs[0]]
                if node.inputs[0] not in B:
                    bound_of(node.inputs[0])
                l, u = B[node.inputs[0]]
                lam, shift, err, mask = spec.zono_relax(l, u)
                if fold:
                    lg = lam.to(gdtype)
                    if can_inplace(node.inputs[0]):
                        G = G.mul_(lg)
                    else:
                        G = G * lg
                    Z[n] = (lam * c + shift, G, lam * r + err)
                else:
                    pos = torch.nonzero(mask.reshape(-1)).ravel()
                    self._check(K + len(pos), numel, n, isz)
                    E = torch.zeros(len(pos), numel, dtype=gdtype, device=G.device)
                    E[torch.arange(len(pos), device=pos.device), pos] = err.reshape(-1)[pos].to(gdtype)
                    Z[n] = (lam * c + shift, torch.cat([lam.to(gdtype) * G, E.reshape(len(pos), *c.shape[1:])]), None)
                    K += len(pos)
            else:
                c, G, r = Z[node.inputs[0]]
                self._check(G.shape[0], numel, n, isz)
                Z[n] = (apply_node(node, [c]), _lin(node, G, chunk, g.shapes[n]), None if r is None else apply_abs(node, r))
                if chunk is not None and G.shape[0] > chunk:
                    temp = chunk * numel * (isz + 8)  # 조각 출력 + |·| float64 합 임시
            own(Z[n][1], 1)
            if collect or n in act_in:
                bound_of(n)
            lb = live_bytes()
            seg_peak = max(seg_peak, lb + temp)
            peak = max(peak, lb + temp)
            if n in act_in:
                segs.append({"tensor": n, "time_s": time.perf_counter() - seg_t0, "peak_bytes": int(seg_peak)})
                seg_t0, seg_peak = time.perf_counter(), lb
            for i in node.inputs:  # 모든 소비자가 끝난 텐서는 버린다
                remaining[i] -= 1
                if remaining[i] == 0 and i != g.output_name and i in Z:
                    own(Z[i][1], -1)
                    Z.pop(i)
        c, G, r = Z[g.output_name]
        return {
            "c": c,
            "G": G,
            "r": r,
            "k_in": len(idx),
            "idx": idx,
            "k0": k0,
            "K": K,
            "bounds": B,
            "segs": segs,
            "tail_time_s": time.perf_counter() - seg_t0,
            "peak_bytes": int(peak),
        }

    def forward(self, problem: Problem, inter: Inter | None = None):
        """DeepZ(fold 없음, float64). 반환 (중심 (1,*out), 생성자 (k,*out), 입력 생성자 수 k0, 입력 생성자 위치 idx)."""
        out = self._forward(problem, inter)
        return out["c"], out["G"], out["k_in"], out["idx"]

    def bound(self, problem: Problem, domain: Any | None = None, inter: Inter | None = None) -> BoundResult:
        if domain is not None and getattr(domain, "splits", None):
            raise NotImplementedError("활성 분할 조각(splits)의 조노토프 하한은 범위 밖(조노토프 추상화는 뿌리·입력 상자 전용, 순서 2)")
        g = problem.graph
        import dataclasses
        from nn_verifier.abstraction.base import box_for

        box = box_for(domain, problem)  # 뿌리 Domain·입력 분할 조각: 자기 상자 위의 조노토프
        c, G, k_in, idx = self.forward(problem if box is problem.input_set else dataclasses.replace(problem, input_set=box), inter)
        C, d, term = stack_objectives(problem)
        Ct = tt(C)
        c_out, G_out = c.reshape(-1), G.reshape(G.shape[0], -1)
        CG = G_out @ Ct.T  # (k, R): 행별 잡음 계수
        L_rows = (Ct @ c_out - tt(d) - CG.abs().sum(0)).cpu().numpy()
        terms = np.unique(term)
        worst = terms[np.argmin([L_rows[term == t].max() for t in terms])]  # L을 결정하는 항
        best = int(np.argmax(np.where(term == worst, L_rows, -np.inf)))  # 그 항에서 이기는 행
        rel = np.zeros(g.input_dim)
        rel[idx] = CG[:k_in, best].abs().cpu().numpy()
        return BoundResult(
            L=combine_rows(L_rows, term),
            L_rows=L_rows,
            relevance=rel.reshape(g.input_shape),
            out_set={"center": c_out.cpu().numpy(), "generators": G_out.cpu().numpy()},
        )

    # ------------------------------------------------------------ 층별 중간 구간 (inter="zono", 순서 8c)

    def intermediate(
        self, problem: Problem, inter_ibp: Inter, fold: bool = True, chunk: int | None = 1024, dtype: torch.dtype = torch.float32, pad: float = 1e-5
    ) -> Inter:
        """조노토프 순전파 한 번으로 **모든 텐서**의 (l, u)(배치 1 모양, float64 보관)를 만든다 — 각 텐서에서 조노토프 구간에
        여유를 더한 **뒤** IBP와 교집합(crown.intermediate와 같은 순서), ReLU 완화도 그 교집합 구간을 쓴다. 원뿔 제한 없음.
        dtype: 생성자 G의 저장·산술(기본 float32; 중심 c·나머지 r·Σ|G|는 float64). pad: float32 반올림 여유(float64면 0).
        stats 키는 crown과 같은 모양(method·cone·dtype·pad·layers[layer·tensor·unstable_before·unstable_after·rows·time_s]·
        unstable_before·unstable_after·time_s)에 fold·chunk·k_generators·k_final·peak_bytes_est(추정)·tail_time_s를 더한다."""
        t_all = time.perf_counter()
        out = self._forward(problem, inter_ibp, fold=fold, chunk=chunk, gdtype=dtype, pad=pad, collect=True)
        bounds = dict(inter_ibp.bounds)
        for name, (l, u) in out["bounds"].items():
            bounds[name] = (l.cpu().numpy(), u.cpu().numpy())
        seg = {s["tensor"]: s for s in out["segs"]}  # ReLU가 입력 텐서에 바로 붙으면 구간 없음 → 0
        layers = []
        g = problem.graph
        for k, t in enumerate(act_inputs(g)):  # 14-1: 층 번호 = crown.intermediate·zono_crown_layers와 같은 규약(act_inputs)
            li, ui = inter_ibp.bounds[t]
            l, u = bounds[t]
            layers.append(
                {
                    "layer": k,
                    "tensor": t,
                    "unstable_before": int(act_live(g, t, li, ui).sum()),
                    "rows": 0,
                    "unstable_after": int(act_live(g, t, l, u).sum()),
                    "time_s": seg.get(t, {}).get("time_s", 0.0),
                    "peak_bytes_est": seg.get(t, {}).get("peak_bytes", 0),
                    "tightened": True,
                }
            )
        stats = {
            "method": "zono",
            "cone": False,
            "fold": bool(fold),
            "chunk": chunk,
            "dtype": str(dtype).replace("torch.", ""),
            "pad": float(pad),
            "k_generators": int(out["k0"]),
            "k_final": int(out["K"]),
            "layers": layers,
            "layers_sel": None,
            "unstable_before": sum(x["unstable_before"] for x in layers),
            "unstable_after": sum(x["unstable_after"] for x in layers),
            "peak_bytes_est": out["peak_bytes"],
            "tail_time_s": out["tail_time_s"],
            "time_s": time.perf_counter() - t_all,
        }
        return Inter(bounds, stats)
