"""CLI: python -m nn_verifier.run <onnx> <vnnlib> [옵션] → result.json (+ --vnncomp-out out.txt). 문자열 옵션 → 객체 조립 → verify().

보장하는 것: 여러 입력 상자(case)는 예산을 나눠 차례로 돌리고 §3.1-5로 결합한다(모두 verified → verified, 하나라도 falsified →
  falsified(그 반례), 나머지 unknown/timeout); result.json은 D10 형식(DECISIONS)이며 scope·env(onnxruntime 버전, 벤치마크 연도·커밋 포함)를 담는다.
  --prepare-only는 적재 + 지원 검사 + 파싱만 하고 지원 밖이면 종료 코드 ≠ 0.
  --device(순서 8f): 텐서 장치 cpu(기본)|cuda|cuda:N — CUDA가 없으면 적재 전에 error(reason no_cuda) result.json을 쓰고 종료 코드 1.
  --cand-extra·--local-search(순서 9e)는 생략하면 현행과 같은 계산(scope에 cand_extra []·local_search None만 더해짐). CLI 기본은 끔이고,
  --local-search는 scripts/presets.json의 default·acasxu_2023·test 프리셋에서 켠다(§7.4 채택; 켜면 scope.local_search = {frac, h0},
  시간 상한은 반복 시작과 배치 사이에서 검사).
  --dump-open N(순서 9b, 기록 전용)·--split-layers(순서 9c, 후보 필터)는 기본값이면 종전과 같다; result.json payload는 tree만 빼므로
  open_domains·open_summary는 그대로 들어간다.
  --leaf none|z3|milp --leaf-max N --leaf-time S --backend highs|scip|gurobi(순서 9d): 잎 정확 판정 — 기본 none은 현행과 같다.
  --sat-margin δ [--sat-margin-scaled](순서 9-C F5, 대회 모드 제안): recheck 통과점도 m ≤ −δ(·(1+‖y‖∞))일 때만 sat, 더 얕으면 unknown
  (reason shallow_counterexample) — 기본 0은 현행과 같다(scope·payload에 키 없음). 대회 프리셋 접미 *_vnncomp에서만 켠다(값은 제안).
  --inter-alpha-iters N [--inter-alpha-lr --inter-alpha-granularity target|shared --inter-alpha-layers](순서 9-α-1, F10-α): 뿌리 층별 CROWN
  조이기 안 α 최적화 — 기본 0은 현행과 같은 계산(scope.inter_alpha = None만 더해짐), 켜면 scope.inter_alpha·stats.inter.alpha.
  --inter-alpha-child-iters K [--inter-alpha-child-min-L --inter-alpha-child-max-depth](순서 9-α-2b, F11): 입력 분할 자식 조건부 중간 α —
  기본 0은 현행과 같은 계산(scope.inter_alpha_child = None만 더해짐), 켜면 scope.inter_alpha_child·stats.inter.alpha_child.
  --attack-stage1-frac F(순서 13-2): 뿌리 공격을 1단계(예산 × F) · 뿌리 하한 · (L ≤ 0이면) 2단계 resume로 — 기본 0은 현행과 같은 계산
  (scope.attack_stage1_frac = 0.0만 더해짐). 프리셋에는 아직 넣지 않는다(13-3·13-4 측정 뒤).
  --attack-stage1-min-steps N(순서 18-4, DECISIONS -191 (1)): 1단계 하한 — 1단계가 경사 스텝 N 전에 시간으로 끝나면 같은 공격을 N스텝까지
  이어 달림(인스턴스 남은 예산까지만). 기본 0 = 종전과 같은 계산(scope·attack_cfg 키 없음).
  --no-deadline-cut(F9b-5 스위치, -149): bab이 bound_batch에 deadline을 넘기지 않음(F9b-3 동작: 마지막 배치 끝까지, 예산 초과) — 개발 실행의
  옛 동작·overshoot 전후 비교용. 기본 켬 = 비트 동일(scope.deadline_cut은 끌 때만 False).
  --ste identity|clip:<eps>|clip-median:<frac>|clip-ibp[:<frac>] · --attack-step apgd|adam:<lr_frac>,<decay>|mix[:<lr_frac>,<decay>] · --attack-init sample|vertex
  (HANDOFF-15 15-1, Sign 망 공격 보완): 기본(identity·apgd·sample)이면 종전과 같은 계산이고 scope 키도 없다; 기본이 아닐 때만
  scope.attack_ste·attack_step·attack_init에 기록(model.ste·attack.adam·attack.base 참고).
  --attack-lattice <frac>[,<k>[,<pix>]](HANDOFF-15 15-3 T2): 시간 예산 공격의 정수 격자 flip phase 2(attack.lattice) — 기본(생략)이면 종전과
  같은 계산이고 scope 키도 없다; 켜면 scope.attack_lattice = 정규 문자열('0.5,4,192'), payload.attack.lattice = 격자 통계(돌았을 때만).
  --attack-cfg key=val,…(HANDOFF-15 15-4, H15-1): 위 공격 옵션 6개를 한 문자열로(attack.config.AttackConfig; 키 method·init·step·ste·lattice·
  loss·fallback_on_zero_grad·stage1_frac) — 종전 개별 옵션은 그대로 쓰이고 둘 다 주면 cfg가 이긴다. 생략하면 종전과 같은 계산이고
  scope.attack_cfg(전 키 정규 문자열)만 더해진다.
보장하지 않는 것: 서버(순서 10)·잎 판정의 시간(측정은 9d §6.3)·GPU에서의 속도·조각 배치화(GPU 실측 뒤 결정, H5-8).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from nn_verifier.attack import ATTACK_INITS, ATTACKS, make_attack, parse_lattice
from nn_verifier.attack.config import norm_lattice, norm_step, norm_ste, parse_attack_cfg
from nn_verifier.bab import Budget, MinLowerBoundFirst, verify
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.model.support import ForwardOnly, Unsupported, check_support
from nn_verifier.options import FLAT_KEYS, VerifyOptions
from nn_verifier.prepare import load_spec_cases
from nn_verifier.result import Result, Status, collect_env

ABSTRACTIONS = {"crown": CrownAbstraction, "ibp": IbpAbstraction, "zono": ZonoAbstraction}
OPT_DTYPES = {"float64": torch.float64, "float32": torch.float32}  # 순서 13-1 F9b: --opt-dtype → CrownAbstraction(opt_dtype=)
_ORDER = {Status.FALSIFIED: 0, Status.ERROR: 1, Status.TIMEOUT: 2, Status.UNKNOWN: 3, Status.VERIFIED: 4}


def combine(cases: list[Result]) -> Result:
    """§3.1-5: 하나라도 FALSIFIED면 그것(반례 포함), 모두 VERIFIED면 VERIFIED, 아니면 가장 약한 판정."""
    if not cases:
        raise ValueError("no cases")
    worst = min(cases, key=lambda r: _ORDER[r.status])
    if worst.status is Status.VERIFIED:
        return Result(Status.VERIFIED, "all_cases", {"cases": len(cases)}, worst.scope, worst.env, sum(r.time_s for r in cases))
    reason = worst.reason if worst.status is Status.FALSIFIED else f"{worst.reason}"
    payload = dict(worst.payload)
    payload["case_index"] = cases.index(worst)
    return Result(worst.status, reason, payload, worst.scope, worst.env, sum(r.time_s for r in cases))


def _to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return str(o)
    if isinstance(o, Status):
        return o.value
    return o


def result_json(combined: Result, cases: list[Result], info: dict) -> dict:
    """D10 result.json(HANDOFF-02 §5.5). env에 benchmark_year·benchmark_commit(onnx 경로의 `_vnncomp<연도>` 폴더, 없으면 None; 순서 8g).
    case payload는 `tree`만 뺀다(spec_tree·certificate가 대신 들어감) — 9b의 open_domains·open_summary는 걸러지지 않는다."""
    from nn_verifier.io.vnncomp import benchmark_record

    def case_dict(i, r):
        payload = {k: v for k, v in r.payload.items() if k != "tree"}
        return {"box_index": i, "status": r.status.value, "reason": r.reason, "time_s": r.time_s, "payload": payload}

    env = {**(combined.env or {}), **benchmark_record(info.get("onnx"))}
    return _to_jsonable(
        {
            "status": combined.status.value,
            "reason": combined.reason,
            "time_s": combined.time_s,
            "cases": [case_dict(i, r) for i, r in enumerate(cases)],
            "problem": info,
            "scope": combined.scope,
            "env": env,
        }
    )


def run_instance(
    onnx_path,
    vnnlib_path,
    *,
    abstraction: str = "crown",
    attack: str | None = "apgd",
    timeout: float = 60.0,
    max_domains: int = 100000,
    alpha_iters: int = 0,
    beta_iters: int = 20,
    inter: str = "crown",
    alpha_child_iters: int | None = None,
    cone: bool = True,
    batch: int = 512,
    inter_dtype: str = "float32",
    seed: int = 0,
    samples: int = 20000,
    child_attack_s: float = 0.05,
    child_attack_frac: float = 0.02,
    child_patience: int = 1,
    inter_layers: set[int] | None = None,
    split: str = "activation",
    child_mode: str = "candidates",
    child_steps: int = 0,
    zono_fold: bool = True,
    zono_chunk: int = 1024,
    zono_crown_layers: set[int] | None = None,
    prepare_only: bool = False,
    json_path=None,
    vnncomp_out=None,
    retighten: dict | None = None,
    device: str = "cpu",
    cand_extra: str | set[str] | None = None,
    local_search: bool = False,
    local_search_frac: float = 0.05,
    batch_k: int | None = None,
    local_search_dtype: str = "float32",
    local_search_stop: str = "time",
    local_search_starts: int = 1,
    dump_open: int = 0,
    split_layers: set[int] | None = None,
    leaf: str = "none",
    leaf_max: int = 40,
    leaf_time: float | None = None,
    backend: str = "highs",
    attack_first: bool = True,
    sat_margin: float = 0.0,
    sat_margin_scaled: bool = False,
    inter_alpha_iters: int = 0,
    inter_alpha_lr: float = 0.1,
    inter_alpha_granularity: str = "target",
    inter_alpha_layers: set[int] | None = None,
    inter_alpha_child_iters: int = 0,
    inter_alpha_child_min_L: float = -1.0,
    inter_alpha_child_max_depth: int = 8,
    opt_dtype: str = "float64",
    attack_stage1_frac: float = 0.0,
    deadline_cut: bool = True,
    ste: str = "identity",
    attack_step: str = "apgd",
    attack_init: str = "sample",
    attack_lattice: str | None = None,
    attack_cfg: str | None = None,
    attack_stage1_min_steps: int = 0,
    input_axis: str = "width",
    cex_input: str = "legacy",
    v2_strict_recheck: bool = False,
    ort_search: str = "off",
    ort_search_n: int = 1000,
    ort_search_frac: float = 0.05,
    options: VerifyOptions | None = None,
) -> tuple[Result, list[Result], dict]:
    """한 인스턴스 실행. 반환 (결합 Result, case별 Result, problem 정보).
        device(순서 8f): 모델 적재 **전에** set_device — CUDA가 없으면 예외 대신 Result(ERROR, "no_cuda")(unsupported_op와 같은 경로).
        dump_open(순서 9b)·split_layers(순서 9c)는 verify로 그대로 — 기본값(0·None)이면 종전과 같다.
    한 인스턴스 실행. 반환 (결합 Result, case별 Result, problem 정보).
        device(순서 8f): 모델 적재 **전에** set_device — CUDA가 없으면 예외 대신 Result(ERROR, "no_cuda")(unsupported_op와 같은 경로).
        leaf(순서 9d): "none"(기본, 현행) | "z3" | "milp" — leaf_max = 불안정 수 상한, leaf_time = 잎 호출 하나의 시간 상한(초, None = 없음;
        루프가 남은 예산과 min), backend = milp 솔버(highs|scip|gurobi). 잎 지원 행렬(LEAF_OPS) 밖 망이면 시작 전에 error unsupported_op.
        attack_first(순서 9-C F4, 기본 True): 뿌리 공격·국소 탐색을 조이기 앞에(verify 참고); False = 종전 순서.
        sat_margin·sat_margin_scaled(순서 9-C F5): 반례 margin δ(verify 참고) — 기본 0.0 = 종전과 같다.
        inter_alpha_*(순서 9-α-1, F10-α): 뿌리 중간 구간 α 최적화(verify·prepare 참고) — 기본 0 = 종전과 같은 계산.
        inter_alpha_child_*(순서 9-α-2b, F11): 입력 분할 자식 조건부 중간 α(verify·InputBisect 참고) — 기본 0 = 종전과 같은 계산.
        opt_dtype(순서 13-1 F9b): "float64"(기본, 종전과 같은 계산) | "float32" — crown 하한 α·β 탐색 산술(최종 평가는 float64;
        CrownAbstraction·verify 참고). crown이 아닌 abstraction에서는 쓰지 않는다.
        attack_stage1_frac(순서 13-2): attack 2단계(verify·bab 참고) — 기본 0.0 = 종전과 같은 호출(scope.attack_stage1_frac = 0.0만 더해짐).
        attack_stage1_min_steps(순서 18-4, DECISIONS -191 (1)): 1단계 하한 N 경사 스텝(root_falsify 참고) — 기본 0 = 종전과 같은 호출·결과
        (scope·attack_cfg 키 없음). > 0이면 attack_stage1_frac > 0이어야 한다.
        input_axis(순서 19-2a, DECISIONS -199 A): 입력 분할 축 점수 "width"(기본 = 종전과 같은 호출·결과, scope 키 없음) | "coefg"
        (split.InputBisect.choose_axis; scope.input_axis = "coefg", 활성 분할이면 scope.input_axis_ignored).
        cex_input(DECISIONS 제안 -212): 반례 입력 규칙 "legacy"(기본 = 종전과 같은 호출·결과, scope 키 없음) | "strict"(입력 허용오차 0 —
        float32 반례를 원 상자 안쪽 격자점으로 옮겨 recheck·out.txt에 같은 점; result.cex_point·verify 참고; scope.cex_input = "strict").
        v2_strict_recheck(HANDOFF-20 20-4): False(기본 = 종전, Problem.post_check = None, scope·payload 키 없음) | True — 명세가 VNN-LIB 2.0이면
        case마다 post_check = spec.vnnlib2.StrictEvaluator(원 2.0 식을 `<`·`>`·`!=` 글자 그대로·허용오차 0, 원 망 onnxruntime 출력으로 평가)를 달아
        recheck 통과 점 중 원 식이 거짓인 점을 반례에서 뺀다(탐색 계속). scope.v2_strict_recheck = True, payload·info의 v2_strict_evals·
        v2_strict_rejected = 평가·기각 횟수. 1.0 명세면 무시. 평가기가 지원하지 않는 식이면 error unsupported_spec.
        ort_search·ort_search_n·ort_search_frac(HANDOFF-21 21-2, DECISIONS -242 · -243): "off"(기본 = 종전과 같은 호출·결과, scope·stats 키 없음) |
        "rejected"(반례 후보가 onnxruntime 재검사에서 떨어진 적이 있을 때만) | "always" — VERIFIED 직전 onnxruntime float32 후보 탐색
        (attack.ort_search; 후보 수 상한 n, 시간 몫 = min(frac × timeout, 남은 예산)); recheck 통과 때만 falsified "ort_search"(verify 참고).
        ste·attack_step·attack_init(HANDOFF-15 15-1): 기본 identity·apgd·sample = 종전과 같은 계산(graph.ste = None, Apgd, 균등 시작점).
        attack_lattice(HANDOFF-15 15-3): None(기본) = 종전 | '<frac>[,<k>[,<pix>]]' = 정수 격자 phase 2(attack.lattice.parse_lattice).
        attack_cfg(HANDOFF-15 15-4): None(기본) = 개별 인자(attack·attack_init·attack_step·ste·attack_lattice·attack_stage1_frac) 그대로 |
        'key=val,…' = 그 위에 덮어씀(cfg 우선, attack.config.AttackConfig.from_flags). 실제 값은 cfg의 필드로만 쓰고 scope.attack_cfg = cfg.spec.
        VNN-LIB 2.0(HANDOFF-16-ext 16e-1): vnnlib가 `(vnnlib-version <2.0>)`이면 onnx_path는 instances.csv onnx 칸(경로 또는
        `[('f', …), ('g', …)]` 문자열)이고 spec.vnnlib2.lower가 만든 합성 ONNX·1.0 텍스트로 돈다. info["onnx"] = 원 칸, info["lowered"]·
        Result.scope["spec_v2"] = 환원 기록, out.txt sat 반례는 2.0 텍스트 할당 형식. 1.0 명세는 종전 경로 그대로."""
    from nn_verifier.certificate import dump as cert_dump
    from nn_verifier.reuse import spec_tree
    from nn_verifier.abstraction.base import NoCuda, set_device

    t0 = time.perf_counter()
    if options is None:  # 17-3 R3: 개별 키워드(CLI·presets_to_opts·bench_run 호환) → VerifyOptions; options가 오면 그것이 전부
        options = VerifyOptions.from_kwargs(
            abstraction=abstraction,
            attack=attack,
            timeout=timeout,
            max_domains=max_domains,
            alpha_iters=alpha_iters,
            beta_iters=beta_iters,
            inter=inter,
            alpha_child_iters=alpha_child_iters,
            cone=cone,
            batch=batch,
            inter_dtype=inter_dtype,
            seed=seed,
            samples=samples,
            child_attack_s=child_attack_s,
            child_attack_frac=child_attack_frac,
            child_patience=child_patience,
            inter_layers=inter_layers,
            split=split,
            child_mode=child_mode,
            child_steps=child_steps,
            zono_fold=zono_fold,
            zono_chunk=zono_chunk,
            zono_crown_layers=zono_crown_layers,
            retighten=retighten,
            device=device,
            cand_extra=cand_extra,
            local_search=local_search,
            local_search_frac=local_search_frac,
            batch_k=batch_k,
            local_search_dtype=local_search_dtype,
            local_search_stop=local_search_stop,
            local_search_starts=local_search_starts,
            dump_open=dump_open,
            split_layers=split_layers,
            leaf=leaf,
            leaf_max=leaf_max,
            leaf_time=leaf_time,
            backend=backend,
            attack_first=attack_first,
            sat_margin=sat_margin,
            sat_margin_scaled=sat_margin_scaled,
            inter_alpha_iters=inter_alpha_iters,
            inter_alpha_lr=inter_alpha_lr,
            inter_alpha_granularity=inter_alpha_granularity,
            inter_alpha_layers=inter_alpha_layers,
            inter_alpha_child_iters=inter_alpha_child_iters,
            inter_alpha_child_min_L=inter_alpha_child_min_L,
            inter_alpha_child_max_depth=inter_alpha_child_max_depth,
            opt_dtype=opt_dtype,
            attack_stage1_frac=attack_stage1_frac,
            deadline_cut=deadline_cut,
            ste=ste,
            attack_step=attack_step,
            attack_init=attack_init,
            attack_lattice=attack_lattice,
            attack_cfg=attack_cfg,
            attack_stage1_min_steps=attack_stage1_min_steps,
            input_axis=input_axis,
            cex_input=cex_input,
            v2_strict_recheck=v2_strict_recheck,
            ort_search=ort_search,
            ort_search_n=ort_search_n,
            ort_search_frac=ort_search_frac,
        )
    _fl = options.flat()  # 아래 본문은 종전 지역 이름 그대로 쓴다(값은 options에서; 공격 플래그는 acfg로)
    abstraction = _fl["abstraction"]
    timeout = _fl["timeout"]
    max_domains = _fl["max_domains"]
    alpha_iters = _fl["alpha_iters"]
    beta_iters = _fl["beta_iters"]
    inter = _fl["inter"]
    alpha_child_iters = _fl["alpha_child_iters"]
    cone = _fl["cone"]
    batch = _fl["batch"]
    inter_dtype = _fl["inter_dtype"]
    seed = _fl["seed"]
    samples = _fl["samples"]
    child_attack_s = _fl["child_attack_s"]
    child_attack_frac = _fl["child_attack_frac"]
    child_patience = _fl["child_patience"]
    inter_layers = _fl["inter_layers"]
    split = _fl["split"]
    child_mode = _fl["child_mode"]
    child_steps = _fl["child_steps"]
    zono_fold = _fl["zono_fold"]
    zono_chunk = _fl["zono_chunk"]
    zono_crown_layers = _fl["zono_crown_layers"]
    retighten = _fl["retighten"]
    device = _fl["device"]
    cand_extra = _fl["cand_extra"]
    local_search = _fl["local_search"]
    local_search_frac = _fl["local_search_frac"]
    batch_k = _fl["batch_k"]
    local_search_dtype = _fl["local_search_dtype"]
    local_search_stop = _fl["local_search_stop"]
    local_search_starts = _fl["local_search_starts"]
    dump_open = _fl["dump_open"]
    split_layers = _fl["split_layers"]
    leaf = _fl["leaf"]
    leaf_max = _fl["leaf_max"]
    leaf_time = _fl["leaf_time"]
    backend = _fl["backend"]
    attack_first = _fl["attack_first"]
    sat_margin = _fl["sat_margin"]
    sat_margin_scaled = _fl["sat_margin_scaled"]
    inter_alpha_iters = _fl["inter_alpha_iters"]
    inter_alpha_lr = _fl["inter_alpha_lr"]
    inter_alpha_granularity = _fl["inter_alpha_granularity"]
    inter_alpha_layers = _fl["inter_alpha_layers"]
    inter_alpha_child_iters = _fl["inter_alpha_child_iters"]
    inter_alpha_child_min_L = _fl["inter_alpha_child_min_L"]
    inter_alpha_child_max_depth = _fl["inter_alpha_child_max_depth"]
    opt_dtype = _fl["opt_dtype"]
    deadline_cut = _fl["deadline_cut"]
    acfg = options.attack  # 15-4: AttackConfig.from_flags(cfg 우선)는 VerifyOptions.from_kwargs 안에서 같은 호출
    try:
        set_device(device)
    except NoCuda as e:
        info = {"onnx": str(onnx_path), "onnx_sha256": None, "vnnlib": str(vnnlib_path), "cases": 0}
        r = Result(Status.ERROR, "no_cuda", {"device": str(device), "detail": str(e)}, env=collect_env(), time_s=time.perf_counter() - t0)
        return _finish(r, [r], info, json_path, vnncomp_out)
    lowered = None  # HANDOFF-16-ext 16e-1: VNN-LIB 2.0이면 (합성 ONNX, 1.0 텍스트)로 환원
    spec_path = vnnlib_path
    from nn_verifier.spec.vnnlib2 import sniff_v2

    if Path(vnnlib_path).exists() and sniff_v2(vnnlib_path):  # 1.0 명세는 이 분기에 들어오지 않는다(종전 경로 그대로)
        from nn_verifier.spec.vnnlib import UnsupportedSpec
        from nn_verifier.spec.vnnlib2 import lower

        try:
            lowered = lower(vnnlib_path, onnx_path)
        except UnsupportedSpec as e:
            info = {"onnx": str(onnx_path), "onnx_sha256": None, "vnnlib": str(vnnlib_path), "cases": 0}
            r = Result(
                Status.ERROR, "unsupported_spec", {"detail": str(e), "path": str(vnnlib_path)}, env=collect_env(), time_s=time.perf_counter() - t0
            )
            return _finish(r, [r], info, json_path, vnncomp_out)
        spec_path = lowered.vnnlib1_path
    graph = load_graph(lowered.composite_onnx_path if lowered else onnx_path)
    n_net_out = int(np.prod(graph.output_shape)) if lowered is not None else 0
    if lowered is not None and lowered.scope.get("direct") and (graph.input_dim, n_net_out) != (lowered.scope["n_in"], lowered.scope["n_out"]):
        # 20-2 직접 경로: 2.0 선언의 입력·출력 원소 수와 적재한 원 망이 다르면 좌표 대응을 믿을 수 없다 → error(동적 모양 망은 여기서 걸린다)
        info = {"onnx": str(onnx_path), "onnx_sha256": graph.hash, "vnnlib": str(vnnlib_path), "cases": 0}
        detail = f"declared input/output have {lowered.scope['n_in']}/{lowered.scope['n_out']} elements, network has {graph.input_dim}/{n_net_out}"
        r = Result(Status.ERROR, "unsupported_spec", {"detail": detail, "path": str(vnnlib_path)}, env=collect_env(), time_s=time.perf_counter() - t0)
        return _finish(r, [r], info, json_path, vnncomp_out)
    if acfg.ste != "identity":  # HANDOFF-15 15-1 (a): 기본이면 graph.ste = None 그대로(종전)
        from nn_verifier.model.ste import set_ste

        set_ste(graph, acfg.ste)
    info = {"onnx": str(onnx_path), "onnx_sha256": graph.hash, "vnnlib": str(vnnlib_path), "cases": 0}
    if lowered is not None:  # onnx_sha256는 합성 ONNX의 해시(20-2 직접 경로면 원 ONNX의 해시 = 1.0 경로와 같은 값)
        info["lowered"] = dict(lowered.scope, composite_onnx=str(lowered.composite_onnx_path), vnnlib1=str(lowered.vnnlib1_path))
    if opt_dtype not in OPT_DTYPES:
        raise ValueError(f"opt_dtype must be one of {sorted(OPT_DTYPES)}, got {opt_dtype!r}")
    env_obj = (
        ABSTRACTIONS[abstraction](
            alpha_iters=alpha_iters, beta_iters=beta_iters, alpha_child_iters=alpha_child_iters, opt_dtype=OPT_DTYPES[opt_dtype]
        )
        if abstraction == "crown"
        else ABSTRACTIONS[abstraction]()
    )
    from nn_verifier.leaf import make_leaf

    leaf_obj = make_leaf(leaf, max_unstable=leaf_max, time_s=leaf_time, backend=backend)
    try:
        check_support(graph, env_obj, leaf_obj)
    except ForwardOnly:  # H-14 14-3: forward 전용 op → verify의 attack-only 모드(sat 또는 unknown)
        pass
    except Unsupported as e:
        r = Result(
            Status.ERROR, "unsupported_op", {"op": e.op, "node": e.node, "detail": e.detail}, env=collect_env(), time_s=time.perf_counter() - t0
        )
        return _finish(r, [r], info, json_path, vnncomp_out, lowered)
    cases = load_spec_cases(spec_path, graph)
    if isinstance(cases, Result):
        cases.time_s = time.perf_counter() - t0
        return _finish(cases, [cases], info, json_path, vnncomp_out, lowered)
    info["cases"] = len(cases)
    strict_ev = None
    if options.v2_strict_recheck and lowered is not None:  # 20-4: 켰고 2.0 명세일 때만(기본 = 이 블록 없음과 같음)
        from nn_verifier.spec.vnnlib import UnsupportedSpec
        from nn_verifier.spec.vnnlib2 import StrictEvaluator

        try:
            direct = bool(lowered.scope.get("direct"))
            nets = {lowered.scope["nets"][0]: (graph.onnx_bytes, graph.hash)} if direct else None  # 직접 경로: recheck와 같은 세션
            strict_ev = StrictEvaluator(vnnlib_path, lowered, nets=nets, reuse_y=direct)
            strict_ev.holds(cases[0].input_set.center)  # 시험 평가 한 번(모양·자료형 문제를 탐색 전에 error로; 세지 않음)
        except UnsupportedSpec as e:
            r = Result(
                Status.ERROR, "unsupported_spec", {"detail": str(e), "path": str(vnnlib_path)}, env=collect_env(), time_s=time.perf_counter() - t0
            )
            return _finish(r, [r], info, json_path, vnncomp_out, lowered)
        cases = [dataclasses.replace(p, post_check=strict_ev) for p in cases]
    info["prepare_s"] = time.perf_counter() - t0
    if prepare_only:
        r = Result(Status.UNKNOWN, "prepare_only", {"cases": len(cases)}, env=collect_env(), time_s=info["prepare_s"])
        return _finish(r, [r], info, json_path, None)
    attack_obj = (
        make_attack(acfg.method, seed=seed, samples=samples, step=acfg.step, init=acfg.init, lattice=parse_lattice(acfg.lattice))
        if acfg.method != "none"
        else None
    )  # 기본(apgd·sample)이면 종전 ATTACKS[attack](seed, samples)
    if attack_obj is not None and local_search and int(local_search_starts) > 1:  # 16-6: 국소 탐색 시작점용 상위 k점 수집(기본 0 = 종전)
        attack_obj.topk_k = int(local_search_starts)
    per_case = max(1e-3, (timeout - info["prepare_s"]) / len(cases))
    results = []
    for p in cases:
        r = verify(
            p,
            MinLowerBoundFirst(),
            split,
            env_obj,
            leaf_obj,
            attack_obj,
            Budget(per_case, max_domains),
            options=options,  # 17-3 R3: verify가 options.to_verify_kwargs()로 종전 키워드 인자를 편다
        )
        if "tree" in r.payload:
            r.payload["spec_tree"] = spec_tree(r.payload["tree"], p.id, graph.hash, p.input_set).to_dict()
            r.payload["certificate"] = cert_dump(r.payload["tree"])
        results.append(r)
        if r.status is Status.FALSIFIED:
            break
    combined = combine(results)
    combined.time_s = time.perf_counter() - t0
    if lowered is not None:  # 16e-1: 환원 사실을 적용 범위(scope)에 남긴다
        for r in [combined] + results:
            r.scope = dict(r.scope, spec_v2=lowered.scope)
    if strict_ev is not None:  # 20-4: 켰을 때만 키
        stats = {"v2_strict_evals": strict_ev.evals, "v2_strict_rejected": strict_ev.rejected}
        for r in [combined] + results:
            r.scope = dict(r.scope, v2_strict_recheck=True)
        combined.payload.update(stats)
        info.update(stats)
    return _finish(combined, results, info, json_path, vnncomp_out, lowered)


def _finish(combined, cases, info, json_path, vnncomp_out, lowered=None):
    from nn_verifier.io.vnncomp import write_out

    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(result_json(combined, cases, info), indent=1, ensure_ascii=False), encoding="utf-8")
    if vnncomp_out:
        Path(vnncomp_out).parent.mkdir(parents=True, exist_ok=True)
        write_out(combined, vnncomp_out, lowered=lowered)
    return combined, cases, info


def _ste_arg(s: str) -> str:
    """--ste 값 검사·정규화(HANDOFF-15 15-1): model.ste.parse_ste → ste_spec(예 'clip:5.0' → 'clip:5')."""
    try:
        return norm_ste(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _attack_step_arg(s: str) -> str:
    """--attack-step 값 검사·정규화(HANDOFF-15 15-1): 'apgd' | 'adam:<lr_frac>,<decay>' | 'mix[:<lr_frac>,<decay>]'('adam'·'mix'만 주면 기본 0.25,0.99; mix는 HANDOFF-16 16-6 — 첫 재시작 APGD, 이후 Adam 교대)."""
    try:
        return norm_step(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _attack_lattice_arg(s: str) -> str | None:
    """--attack-lattice 값 검사·정규화(HANDOFF-15 15-3): '<frac>[,<k>[,<pix>]]' → 'frac,k,pix'; 'off'·'none' → None."""
    try:
        return norm_lattice(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _attack_cfg_arg(s: str) -> str | None:
    """--attack-cfg 값 검사(HANDOFF-15 15-4): parse_attack_cfg로 키·값을 검사하고 문자열을 그대로 돌려준다(빈 문자열 → None).
    정규화·개별 옵션과의 합성은 run_instance(AttackConfig.from_flags)에서 — 옵션 순서와 무관하게 cfg가 이긴다."""
    try:
        parse_attack_cfg(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return s.strip() or None


def parse_layers(s: str | None) -> set[int] | None:
    """'3,4,5,6' → {3, 4, 5, 6}; ''·None → None(전부)."""
    if s is None or not str(s).strip():
        return None
    return {int(x) for x in str(s).split(",") if x.strip()}


def parse_retighten(s: str | None) -> dict | None:
    """--retighten(순서 8d): 'scope=next_layer_cone,every=1,min_L=-0.3,chain=1,max_rows=2000' 또는 JSON 객체 문자열 → dict.
    약칭 every = every_depth. ''·'none'·None → None(끔). 값 검사는 bab.retighten_config가 한다(여기서도 한 번 불러 즉시 거부)."""
    from nn_verifier.bab.loop import retighten_config

    if s is None or not str(s).strip() or str(s).strip().lower() in ("none", "off"):
        return None
    txt = str(s).strip()
    if txt.startswith("{"):
        cfg = json.loads(txt)
    else:
        cfg = {}
        for part in txt.split(","):
            if not part.strip():
                continue
            k, _, v = part.partition("=")
            k, v = k.strip(), v.strip()
            k = {"every": "every_depth", "N_max": "max_rows", "n_max": "max_rows"}.get(k, k)
            if k == "scope":
                cfg[k] = v
            elif v.lower() in ("none", ""):
                cfg[k] = None
            elif k == "min_L":
                cfg[k] = float(v)
            else:
                cfg[k] = int(v)
    try:
        return retighten_config(cfg)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def parse_cand_extra(s: str | None) -> frozenset[str]:
    """--cand-extra(순서 9e): 'none' | 'rows' | 'upper' | 'rows,upper' → 종류 집합(빈 집합 = 끔). 검사는 bab.cand_extra_config."""
    from nn_verifier.bab.loop import cand_extra_config

    try:
        return cand_extra_config(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def parse_device_arg(s: str) -> str:
    """--device 값 검사(cpu | cuda | cuda:N). CUDA 존재는 여기서 보지 않는다(없으면 run_instance가 error no_cuda)."""
    from nn_verifier.abstraction.base import parse_device

    try:
        return str(parse_device(s))
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m nn_verifier.run", description="verifier 프로토타입 CLI")
    ap.add_argument("onnx")
    ap.add_argument("vnnlib")
    ap.add_argument("--abstraction", choices=sorted(ABSTRACTIONS), default="crown")
    ap.add_argument("--attack", choices=["none", *sorted(ATTACKS)], default="apgd")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--max-domains", type=int, default=100000)
    ap.add_argument("--alpha-iters", type=int, default=0)
    ap.add_argument(
        "--alpha-child-iters",
        type=int,
        default=None,
        help="하위 조각(depth ≥ 1)의 α 반복(8h): 생략 = --alpha-iters와 같음, 0 = 뿌리에서만 α 최적화(자식은 부모 α 고정)",
    )
    ap.add_argument("--beta-iters", type=int, default=20)
    ap.add_argument("--inter", choices=["ibp", "crown", "zono"], default="crown")
    ap.add_argument(
        "--zono-fold",
        dest="zono_fold",
        action="store_true",
        default=True,
        help="inter=zono: 불안정 ReLU 오차를 뉴런별 구간 나머지로 접는다(기본, 순서 8c)",
    )
    ap.add_argument(
        "--no-zono-fold", dest="zono_fold", action="store_false", help="inter=zono: DeepZ(새 생성자; 큰 망에서 error zono_too_large 가능)"
    )
    ap.add_argument("--zono-chunk", type=int, default=1024, help="inter=zono: 선형 op에 한 번에 통과시킬 생성자 수")
    ap.add_argument(
        "--zono-crown-layers",
        type=parse_layers,
        default=None,
        help="inter=zono: zono 구간 위에서 층별 CROWN으로 다시 조일 층(쉼표, --inter-layers와 같은 번호, 예: 3,4,5,6; 생략 = zono만)",
    )
    ap.add_argument("--cone", dest="cone", action="store_true", default=True)
    ap.add_argument("--no-cone", dest="cone", action="store_false")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--inter-dtype", choices=["float32", "float64"], default="float32")
    ap.add_argument(
        "--inter-layers", type=parse_layers, default=None, help="inter=crown에서 조일 층 번호(쉼표, 예: 3,4,5,6; 생략 = 전부, HANDOFF-04 §3.2)"
    )
    ap.add_argument(
        "--split",
        choices=["activation", "input", "auto"],
        default="activation",
        help="분할 규칙: activation(현행) | input(InputBisect) | auto(입력 ≤ 16차원이면 input, HANDOFF-05 §2.1)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=20000, help="뿌리 공격 전 무작위 표본 수(0이면 끔, DECISIONS -54)")
    ap.add_argument("--child-attack-s", type=float, default=0.05, help="하위 조각 공격 예산 상한(초, DECISIONS -55·-56 확정)")
    ap.add_argument("--child-attack-frac", type=float, default=0.02, help="하위 조각 공격 예산 = min(상한, 남은 시간 × frac)")
    ap.add_argument("--child-patience", type=int, default=1, help="하위 조각 공격 patience(DECISIONS -56 확정)")
    ap.add_argument(
        "--child-mode",
        choices=["attack", "candidates"],
        default="candidates",
        help="하위 조각 반례 탐색: candidates(하한 꼭짓점·중심·부모 최선점 검사, DECISIONS -69) | attack(이전 방식: 조각마다 공격)",
    )
    ap.add_argument("--child-steps", type=int, default=0, help="child-mode=candidates에서 최선 후보점에 더하는 경사 스텝 수(0 = 순전파만)")
    ap.add_argument(
        "--retighten",
        type=parse_retighten,
        default=None,
        help="조각별 부분 재조이기(순서 8d): 'scope=next_layer|next_layer_cone|all_above,every=1,min_L=-0.3,chain=1,"
        "max_rows=2000' 또는 JSON; 생략 = 끔(현행)",
    )
    ap.add_argument(
        "--cand-extra",
        type=parse_cand_extra,
        default=None,
        help="후보점 확장(순서 9e): none(기본, 현행) | rows(행별 꼭짓점) | upper(상한 선형 함수 최소점) | rows,upper",
    )
    ap.add_argument(
        "--local-search",
        action="store_true",
        help="뿌리 공격 뒤 최선점 주변 좌표 하강(순서 9e; 반경 1e-3×폭, 스텝 절반, 시간 = 뿌리 공격 예산 × --local-search-frac)",
    )
    ap.add_argument("--local-search-frac", type=float, default=0.05, help="국소 탐색 시간 상한 = 뿌리 공격 예산 × 이 값(기본 0.05)")
    ap.add_argument(
        "--local-search-dtype",
        choices=["float32", "float64", "hybrid"],
        default="float32",
        help="16-6: 국소 탐색 산술(float64 = 좌표 하강·목적 함수 float64 + U ≤ 0 후보 즉시 onnxruntime recheck; hybrid = float32로 내려가다 "
        "멈추면 남은 예산을 float64 마무리; 기본 float32 = 종전)",
    )
    ap.add_argument(
        "--local-search-stop", default="time", help="16-6: 국소 탐색 종료 규칙 time(기본) | stall:<k>(연속 k회 무개선이면 멈춤; 예산 상한은 그대로)"
    )
    ap.add_argument("--local-search-starts", type=int, default=1, help="16-6: 국소 탐색 시작점 수(공격 최선점 + 공격 상위 k점; 기본 1 = 종전)")
    ap.add_argument(
        "--device", type=parse_device_arg, default="cpu", help="텐서 장치(순서 8f): cpu(기본) | cuda | cuda:N — CUDA가 없으면 error(no_cuda)"
    )
    ap.add_argument(
        "--batch-k",
        type=int,
        default=None,
        help="자식 조각 배치 크기 K(순서 10-2, HANDOFF-10 F9): 한 번의 되밀기에 K개 조각. 기본 = cpu 1(종전과 비트 동일)·cuda 64",
    )
    ap.add_argument(
        "--input-axis",
        choices=["width", "coefg", "sum"],
        default="width",
        help="입력 분할 축 점수(순서 19-2a, DECISIONS -199 A): width(기본 = 종전, 정규화 폭 최대 축) | coefg(L 결정 행 CROWN 입력 계수 "
        "|A|×폭 최대 축, 정규화 폭 ≥ 최대/8 축만; A가 없으면 width로 후퇴) | sum(순서 19-2d, -204: 전 목적 행 Σ|A|×폭 최대 축, 거르기 없음). "
        "활성 분할이면 무시(scope.input_axis_ignored)",
    )
    ap.add_argument(
        "--cex-input",
        choices=["legacy", "strict"],
        default="legacy",
        help="반례 입력 규칙(DECISIONS 제안 -212): legacy(기본 = 종전, 입력 상대 허용오차 1e-6) | strict(입력 허용오차 0 — float32 반례를 "
        "원 상자 안쪽 float32 격자점으로 옮겨 recheck·out.txt에 같은 점을 쓴다; 출력 허용오차는 둘 다 0)",
    )
    ap.add_argument(
        "--v2-strict-recheck",
        action="store_true",
        help="VNN-LIB 2.0 엄격 재검사(HANDOFF-20 20-4): recheck를 통과한 반례 점에서 원 2.0 assert 식을 <·>·!= 글자 그대로, 허용오차 0으로 "
        "다시 평가(출력은 원 망마다 onnxruntime)하고 거짓이면 반례로 쓰지 않는다(탐색 계속). 1.0 명세면 무시. 기본 끔 = 종전. "
        "--cex-input strict와 함께 쓰는 옵션(입력 원자도 허용오차 0)",
    )
    ap.add_argument(
        "--ort-search",
        choices=["off", "rejected", "always"],
        default="off",
        help="verified 직전 onnxruntime float32 반례 후보 탐색(HANDOFF-21 21-2, DECISIONS -242 · -243): off(기본 = 종전) | rejected(이 실행에서 "
        "반례 후보가 onnxruntime 재검사에서 떨어진 적이 있을 때만) | always(실험용). 후보는 떨어진 점·최선점 이웃 + 상자 균등 난수, "
        "recheck 통과 때만 falsified(verified를 새로 만들지 않음)",
    )
    ap.add_argument("--ort-search-n", type=int, default=1000, help="21-2: 후보 점 수 상한(기본 1000)")
    ap.add_argument("--ort-search-frac", type=float, default=0.05, help="21-2: 시간 몫 상한 = timeout × 이 값(기본 0.05), 남은 예산 안에서만")
    ap.add_argument(
        "--dump-open",
        type=int,
        default=0,
        help="열린 조각 기록(순서 9b): 끝날 때 큐에 남은 조각 중 L 상위 N개의 정규화 폭·깊이·L·층별 불안정 수를 "
        "payload.open_domains에, 큐 요약을 open_summary에(기록 전용; 0 = 끔, 기본)",
    )
    ap.add_argument(
        "--split-layers",
        type=parse_layers,
        default=None,
        help="활성 분할 후보를 이 층들로만(순서 9c; 쉼표, relu_inputs 순서 0부터, 예: 3 또는 3,4) — 점수 계산 불변, "
        "후보가 없으면 전체로 후퇴(stats.split.layer_fallback); 입력 분할이면 무시(scope.split_layers_ignored)",
    )
    ap.add_argument(
        "--leaf",
        choices=["none", "z3", "milp"],
        default="none",
        help="잎 정확 판정(순서 9d): none(기본, 현행) | z3 | milp — 불안정 ReLU ≤ --leaf-max인 조각에서만, 뿌리 포함",
    )
    ap.add_argument("--leaf-max", type=int, default=40, help="잎 적용 조건: 조각 구간의 불안정 ReLU 수 상한(원뿔 안·밖 모두)")
    ap.add_argument("--leaf-time", type=float, default=None, help="잎 호출 하나의 시간 상한(초; 생략 = 없음, 남은 예산과 min)")
    ap.add_argument(
        "--backend",
        choices=["highs", "scip", "gurobi"],
        default="highs",
        help="--leaf milp의 솔버(OR-Tools pywraplp): highs(기본) | scip | gurobi(gurobipy 있을 때만)",
    )
    ap.add_argument(
        "--attack-first",
        dest="attack_first",
        action="store_true",
        default=True,
        help="뿌리 공격·국소 탐색을 중간 구간 조이기 앞에(순서 9-C F4, 기본; 반례를 찾으면 조이기 생략)",
    )
    ap.add_argument("--no-attack-first", dest="attack_first", action="store_false", help="종전 순서(조이기 → 공격)")
    ap.add_argument(
        "--sat-margin",
        type=float,
        default=0.0,
        help="대회 모드 반례 margin δ(순서 9-C F5, 제안): recheck 통과점도 m ≤ −δ일 때만 sat, 더 얕으면 unknown "
        "(shallow_counterexample, 탐색은 계속). 기본 0 = 현행",
    )
    ap.add_argument("--sat-margin-scaled", action="store_true", help="--sat-margin을 출력 규모로 늘린다: δ_eff = δ·(1 + ‖y‖∞)(y = onnxruntime 출력)")
    ap.add_argument(
        "--inter-alpha-iters",
        type=int,
        default=0,
        help="중간 구간 α 최적화 반복(순서 9-α-1 F10-α): 뿌리 층별 CROWN 조이기 안에서 Adam, 행별 최선값. 0 = 현행(기본)",
    )
    ap.add_argument("--inter-alpha-lr", type=float, default=0.1, help="중간 구간 α의 Adam 학습률(기본 0.1)")
    ap.add_argument(
        "--inter-alpha-granularity",
        choices=["target", "shared"],
        default="target",
        help="중간 구간 α 입도: target(대상 행마다, 기본) | shared(층마다 하나 — 메모리·시간 ↓)",
    )
    ap.add_argument(
        "--inter-alpha-layers", type=parse_layers, default=None, help="중간 구간 α를 돌릴 층(쉼표, --inter-layers와 같은 번호; 생략 = 조이는 모든 층)"
    )
    ap.add_argument(
        "--inter-alpha-child-iters",
        type=int,
        default=0,
        help="입력 분할 자식 조건부 중간 α 반복(순서 9-α-2b F11): 조건을 만족한 자식 prepare만. 0 = 현행(기본)",
    )
    ap.add_argument(
        "--inter-alpha-child-min-L", dest="inter_alpha_child_min_L", type=float, default=-1.0, help="자식 α 조건: 부모 조각 L > 이 값(기본 -1.0)"
    )
    ap.add_argument("--inter-alpha-child-max-depth", type=int, default=8, help="자식 α 조건: 자식 깊이(부모 depth + 1) ≤ 이 값(기본 8)")
    ap.add_argument(
        "--opt-dtype",
        choices=sorted(OPT_DTYPES),
        default="float64",
        help="crown 하한 α·β 탐색 산술(13-1 F9b; 기본 float64 = 종전, float32면 최종 평가 1회만 float64)",
    )
    ap.add_argument(
        "--no-deadline-cut",
        dest="deadline_cut",
        action="store_false",
        default=True,
        help="F9b-5 스위치(DECISIONS -149): bab이 bound_batch에 deadline을 넘기지 않음 — α·β 반복·최종 평가·OOM 조각이 끝까지(F9b-3 동작, "
        "마지막 배치만큼 예산 초과). 기본 켬 = 예산 준수(비트 동일)",
    )
    ap.add_argument(
        "--attack-stage1-frac",
        type=float,
        default=0.0,
        help="attack 2단계(순서 13-2): 1단계 = 뿌리 공격 예산 × 이 값, 반례 없으면 뿌리 하한 뒤 L ≤ 0일 때만 이어서(resume) 2단계. 0 = 종전",
    )
    ap.add_argument(
        "--attack-stage1-min-steps",
        type=int,
        default=0,
        help="attack 1단계 하한(순서 18-4, DECISIONS -191 (1)): 1단계가 반례·patience 없이 끝났는데 누적 경사 스텝 < N이면 같은 공격을 "
        "N스텝까지 이어 달림(인스턴스 남은 예산까지만). --attack-stage1-frac > 0 필요. 0 = 종전",
    )
    ap.add_argument(
        "--ste",
        type=_ste_arg,
        default="identity",
        help="Sign 역전파 STE 폭(HANDOFF-15 15-1): identity(기본, 종전) | clip:<eps> | clip-median:<frac> | clip-ibp[:<frac>]",
    )
    ap.add_argument(
        "--attack-step",
        type=_attack_step_arg,
        default="apgd",
        help="공격 보폭 규칙(HANDOFF-15 15-1): apgd(기본, 종전) | adam:<lr_frac>,<decay>(--attack apgd 자리를 Adam으로) | mix[:<lr_frac>,<decay>](16-6: 첫 재시작 APGD, 이후 Adam 교대)",
    )
    ap.add_argument(
        "--attack-init",
        choices=list(ATTACK_INITS),
        default="sample",
        help="공격 시작점(HANDOFF-15 15-1): sample(기본, 종전 균등) | vertex(재시작 r ≥ 1은 무작위 상자 꼭짓점)",
    )
    ap.add_argument(
        "--attack-lattice",
        type=_attack_lattice_arg,
        default=None,
        help="정수 격자 flip 탐색(HANDOFF-15 15-3 T2): '<frac>[,<k>[,<pix>]]'(예 0.5 = 0.5,4,192) — 시간 예산 공격의 마지막 frac을 "
        "상위 k 시작점의 1화소 ±1·lo·hi flip greedy에(상자 lo·hi 정수·폭 ≥ 2일 때만). 생략 = 종전",
    )
    ap.add_argument(
        "--attack-cfg",
        type=_attack_cfg_arg,
        default=None,
        help="공격 설정 한 개(HANDOFF-15 15-4) 'key=val,…' — 키 method·init·step·ste·lattice·loss(auto만)·fallback_on_zero_grad(false만)·"
        "stage1_frac(예 ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5). 종전 --attack·--attack-init·--attack-step·--ste·"
        "--attack-lattice·--attack-stage1-frac는 유지되고 cfg가 우선. 생략 = 종전",
    )
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--vnncomp-out", default=None)
    ap.add_argument("--json", default="result.json")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    options = VerifyOptions.from_kwargs(**{k: getattr(args, k) for k in FLAT_KEYS})  # 17-3 R3: CLI 인자 이름 = 옵션 이름
    combined, cases, info = run_instance(
        args.onnx,
        args.vnnlib,
        prepare_only=args.prepare_only,
        json_path=args.json,
        vnncomp_out=args.vnncomp_out,
        options=options,
    )
    print(f"{combined.status.value} ({combined.reason}) time {combined.time_s:.2f}s cases {info.get('cases')}")
    if args.prepare_only:
        return 0 if combined.status is not Status.ERROR else 2
    return 0 if combined.status is not Status.ERROR else 1


if __name__ == "__main__":
    sys.exit(main())
