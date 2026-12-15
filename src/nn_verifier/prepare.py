"""prepare(problem, abstraction, leaf, inter, cone, batch, inter_dtype[, deadline]): 지원 검사 → (논리합 정규화는 파서가 함) → 중간 구간 한 번.

보장하는 것: 지원 행렬 밖 op가 있으면 예외 대신 Result(ERROR, reason='unsupported_op')를 돌려준다; 통과하면 모든 추상화가 공유하는
  건전한 중간 구간 Inter를 만든다 — inter="crown"(기본, 순서 6b 결정; 층별 CROWN, cone=True면 되밀기 원뿔 제한) 또는 inter="ibp"(05 §2 원안;
  원뿔 밖 뉴런은 L에 기여하지 않으므로 결과가 같다 — HANDOFF-02 §4.6). inter="crown"의 조이기는 inter_dtype(기본 "float32")로
  되밀고 여유 1e-5·(1+|경계|)를 더한 뒤 IBP와 교집합한다(H3-1). inter="zono"(순서 8c)는 조노토프 순전파 한 번으로 모든 텐서 구간
  (fold=True: 입력 생성자만 심볼, 불안정 ReLU 오차는 뉴런별 구간 나머지; 생성자 inter_dtype + 같은 여유)을 만들어 IBP와 교집합하고,
  DeepZ(fold=False)가 메모리 한도를 넘으면 Result(ERROR, reason='zono_too_large')를 돌려준다. zono_crown_layers를 주면 그 zono 구간
  위에서 지정 층만 층별 CROWN으로 다시 조여 교집합한다(혼합, HANDOFF-05 §3.3 규칙 (2); 교집합이라 좁아지기만 함). 통계는 Inter.stats.
  inter_alpha_iters > 0(순서 9-α-1, F10-α)이면 층별 CROWN 조이기 안에서 α를 최적화한다(행별 최선 → pad → 교집합; 0 = 종전과 비트 동일).
보장하지 않는 것: 중간 구간의 촘촘함(IBP는 깊은 망에서 매우 느슨), 조각마다 다시 조이기, float32 반올림 오차의 상계(여유는 경험값).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from nn_verifier.abstraction.base import Inter, act_inputs, act_live, cone_mask
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.model.support import ForwardOnly, Unsupported, check_support
from nn_verifier.result import Result, Status, collect_env
from nn_verifier.spec.types import Problem


def _unstable_stats(problem: Problem, inter: Inter) -> dict:
    layers = []
    for k, t in enumerate(act_inputs(problem.graph)):  # 14-1: 층 번호 규약 = crown.intermediate(act_inputs; ReLU 망은 종전과 같음)
        l, u = inter.bounds[t]
        n = int(act_live(problem.graph, t, l, u).sum())
        layers.append({"layer": k, "tensor": t, "unstable_before": n, "unstable_after": n, "rows": 0, "time_s": 0.0})
    return {
        "method": "ibp",
        "cone": False,
        "layers": layers,
        "unstable_before": sum(x["unstable_before"] for x in layers),
        "unstable_after": sum(x["unstable_after"] for x in layers),
        "time_s": 0.0,
    }


INTER_DTYPES = {"float32": torch.float32, "float64": torch.float64}
INTER_PAD = 1e-5  # H3-1: float32 조이기 여유 계수 — pad·(1+|경계|), 교집합 전 (cpu, 기준 플랫폼)
INTER_PAD_CUDA = 2e-5  # DECISIONS -102(채택 2026-10-03, F8 실측: CUDA 중간 구간이 CPU보다 좁아진 양 ≤ pad의 0.198) — cuda 장치에서만


def inter_pad(device=None) -> float:
    """float32 조이기 여유 계수: 장치가 cuda면 INTER_PAD_CUDA, 아니면 INTER_PAD(cpu 경로는 종전과 비트 동일). device=None이면 모듈 장치
    (base.get_device(), verify가 set_device로 정한 것). 호출 시점에 읽는다(장치는 verify마다 바뀔 수 있음)."""
    from nn_verifier.abstraction.base import get_device

    dev = get_device() if device is None else torch.device(device)
    return INTER_PAD_CUDA if dev.type == "cuda" else INTER_PAD


def arithmetic_note(inter: str, inter_dtype: str = "float32") -> str:
    """Result.scope.arithmetic 문자열(H3-1 §1-4). inter="ibp"면 기존 문자열. inter="zono"는 생성자 산술이 inter_dtype
    (중심·구간 나머지·Σ|G|는 float64)이고 여유 규약이 crown과 같다(순서 8c)."""
    if inter not in ("crown", "zono"):
        return "float32, no directed rounding"
    if inter_dtype == "float64":
        return f"model float32; intermediate bounds ({inter}) float64; final bound float64; no directed rounding"
    pad = inter_pad()
    dev = " (cuda)" if pad != INTER_PAD else ""
    return f"model float32; intermediate bounds ({inter}) float32 + pad {pad:g}{dev}·(1+|b|); final bound float64; no directed rounding"


def support_result(problem: Problem, abstraction: Any, leaf: Any | None = None) -> Result | None:
    """지원 검사만(prepare의 첫 단계와 같은 검사·같은 Result(ERROR, 'unsupported_op') payload). 통과하면 None.
    순서 9-C F4: verify(attack_first=True)가 조이기 전에 뿌리 공격을 돌리기 위해 이것만 먼저 부른다."""
    try:
        check_support(problem.graph, abstraction, leaf)
    except ForwardOnly as e:  # H-14 14-3: 완화 없음·forward 가능 — prepare는 할 일이 없다(공격은 verify.attack_only)
        return Result(
            Status.UNKNOWN,
            reason="no_abstraction",
            payload={"forward_only_ops": list(e.ops), "op": e.op, "node": e.node, "detail": e.detail},
            scope={"mode": "attack_only", "forward_only_ops": list(e.ops)},
            env=collect_env(),
        )
    except Unsupported as e:
        return Result(Status.ERROR, reason="unsupported_op", payload={"op": e.op, "node": e.node, "detail": e.detail}, env=collect_env())
    return None


def prepare(
    problem: Problem,
    abstraction: Any,
    leaf: Any | None = None,
    inter: str = "crown",
    cone: bool = True,
    batch: int = 512,
    inter_dtype: str = "float32",
    inter_layers: set[int] | None = None,
    zono_fold: bool = True,
    zono_chunk: int = 1024,
    zono_crown_layers: set[int] | None = None,
    device: str | None = None,
    inter_alpha_iters: int = 0,
    inter_alpha_lr: float = 0.1,
    inter_alpha_granularity: str = "target",
    inter_alpha_layers: set[int] | None = None,
    inter_fp_check: int = 0,
    deadline: float | None = None,
) -> tuple[Problem, Inter] | Result:
    """성공하면 (Problem, Inter), 지원 밖이면 Result(ERROR). inter_dtype은 inter="crown"의 되밀기 산술("float32" 기본 | "float64";
    float64면 여유 0). inter_layers: inter="crown"에서 조일 층 번호 집합(None = 전부; 사양 §3.1에 없는 선택 인자, HANDOFF-04 §3.2·DECISIONS 기록).
    zono_fold·zono_chunk: inter="zono"의 fold(기본 True, HANDOFF-05 §3.1)와 생성자 조각 크기(기본 1024). inter_dtype은 zono의 생성자
    산술에도 쓴다. DeepZ(zono_fold=False)의 ZonoTooLarge는 Result(ERROR, reason='zono_too_large')로 바꾼다.
    zono_crown_layers: inter="zono"에서 zono 구간을 만든 뒤 층별 CROWN(cone·batch·inter_dtype·여유는 crown과 같음)으로 다시 조일 층
    번호 집합 — 번호는 inter_layers와 같은 규약(relu_inputs 순서, 0부터; 0층은 늘 생략). None이면 zono만. stats.method="zono+crown".
    inter_alpha_iters·inter_alpha_lr·inter_alpha_granularity·inter_alpha_layers(순서 9-α-1, F10-α): 층별 CROWN 조이기(inter="crown"과
    zono_crown_layers 혼합)의 중간 구간 α 최적화 — CrownAbstraction.intermediate의 alpha_* 인자로 그대로 넘김. iters 0(기본) = 종전과
    비트 동일(stats에 alpha 키 없음). 층 번호는 inter_layers와 같은 규약.
    device(순서 8f): None(기본)이면 지금 모듈 장치 그대로(verify가 정한 것 — InputBisect 자식 prepare도 이 경로), 주면 set_device;
    CUDA가 없으면 Result(ERROR, reason='no_cuda').
    deadline(HANDOFF-16 16-2 (b), -157 (1); perf_counter 절대값, None = 종전과 비트 동일): 층별 CROWN 조이기(inter="crown"·zono_crown_layers
    혼합)에 그대로 넘긴다 — 예산이 끝나면 배치 경계에서 멈추고 남은 행·층은 IBP(또는 zono) 구간 그대로(건전, CrownAbstraction.intermediate 참고).
    IBP·zono 자체는 한 번 지나는 계산이라 deadline을 보지 않는다. verify는 budget.deadline()을, InputBisect 자식 prepare는 verify가 둔
    split.deadline을 넘긴다."""
    if device is not None:
        from nn_verifier.abstraction.base import NoCuda, set_device

        try:
            set_device(device)
        except NoCuda as e:
            return Result(Status.ERROR, reason="no_cuda", payload={"device": str(device), "detail": str(e)}, env=collect_env())
    err = support_result(problem, abstraction, leaf)
    if err is not None:
        return err
    ibp = IbpAbstraction().intermediate(problem)
    ibp.stats = _unstable_stats(problem, ibp)
    akw = {
        "alpha_iters": int(inter_alpha_iters),
        "alpha_lr": float(inter_alpha_lr),  # F10-α(9-α-1): crown 조이기에만
        "fp_check": int(inter_fp_check),  # 10-0 (b)′: 0 = 종전과 비트 동일
        "alpha_granularity": inter_alpha_granularity,
        "alpha_layers": set(inter_alpha_layers) if inter_alpha_layers is not None else None,
    }
    if inter == "ibp" or not problem.objectives:  # 위반 항이 없으면 조일 목적도 원뿔도 없다(verify는 no_objectives로 끝남)
        return problem, ibp
    if inter == "crown":
        from nn_verifier.abstraction.crown import CrownAbstraction

        masks = None
        if cone and problem.objectives:
            masks = cone_mask(problem.graph, np.concatenate([o.C for o in problem.objectives]))
        if inter_dtype not in INTER_DTYPES:
            raise ValueError(f"inter_dtype must be 'float32' or 'float64', got {inter_dtype!r}")
        dt = INTER_DTYPES[inter_dtype]
        return problem, CrownAbstraction().intermediate(
            problem,
            ibp,
            masks,
            batch,
            dtype=dt,
            pad=inter_pad() if dt is torch.float32 else 0.0,
            layers=set(inter_layers) if inter_layers is not None else None,
            deadline=deadline,
            **akw,
        )
    if inter == "zono":
        from nn_verifier.abstraction.zono import ZonoAbstraction, ZonoTooLarge

        if inter_dtype not in INTER_DTYPES:
            raise ValueError(f"inter_dtype must be 'float32' or 'float64', got {inter_dtype!r}")
        dt = INTER_DTYPES[inter_dtype]
        pad = inter_pad() if dt is torch.float32 else 0.0
        try:
            zi = ZonoAbstraction().intermediate(problem, ibp, fold=bool(zono_fold), chunk=int(zono_chunk), dtype=dt, pad=pad)
        except ZonoTooLarge as e:
            return Result(
                Status.ERROR,
                reason="zono_too_large",
                payload={"detail": str(e), "zono_fold": bool(zono_fold), "zono_chunk": int(zono_chunk)},
                env=collect_env(),
            )
        if zono_crown_layers is None:
            return problem, zi
        from nn_verifier.abstraction.crown import CrownAbstraction  # 혼합: zono 구간을 기반으로 지정 층만 CROWN 조이기(교집합)

        masks = cone_mask(problem.graph, np.concatenate([o.C for o in problem.objectives])) if cone else None
        ci = CrownAbstraction().intermediate(problem, zi, masks, batch, dtype=dt, pad=pad, layers=set(zono_crown_layers), deadline=deadline, **akw)
        zs, cs = zi.stats, ci.stats
        for lz, lc in zip(zs["layers"], cs["layers"]):
            lc["unstable_ibp"], lc["unstable_zono"], lc["zono_time_s"] = lz["unstable_before"], lz["unstable_after"], lz["time_s"]
        stats = {
            **cs,
            "method": "zono+crown",
            "fold": zs["fold"],
            "chunk": zs["chunk"],
            "k_generators": zs["k_generators"],
            "k_final": zs["k_final"],
            "peak_bytes_est": zs["peak_bytes_est"],
            "unstable_before": zs["unstable_before"],
            "unstable_zono": zs["unstable_after"],
            "zono_time_s": zs["time_s"],
            "crown_time_s": cs["time_s"],
            "time_s": zs["time_s"] + cs["time_s"],
        }
        return problem, Inter(ci.bounds, stats)
    raise ValueError(f"inter must be 'ibp', 'crown' or 'zono', got {inter!r}")


def load_spec_cases(path, graph) -> list[Problem] | Result:
    """VNN-LIB → 상자별 Problem 목록. 파서의 UnsupportedSpec은 예외 대신 Result(ERROR, reason='unsupported_spec')로(HANDOFF-02 §3.1-7)."""
    from nn_verifier.spec.vnnlib import UnsupportedSpec, load_cases

    try:
        return load_cases(path, graph)
    except UnsupportedSpec as e:
        return Result(Status.ERROR, reason="unsupported_spec", payload={"detail": str(e), "path": str(path)}, env=collect_env())
