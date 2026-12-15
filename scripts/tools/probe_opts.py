"""순서 9d·9e 실험 코드(HANDOFF-07 §6.3·§7.3) — 탐침(acas_run.py·split_compare.py) 공통 인자: 잎 정확 판정·후보 확장·국소 탐색. 제품 코드 아님.

보장하는 것: 인자를 하나도 주지 않으면 search_opts()는 빈 dict — 프리셋 opts·CSV CONFIG 열이 종전과 같다(9b dump_open과 같은 규칙:
  기본값이 아닐 때만 키를 넣는다). --leaf가 none이 아니면 presets_to_opts와 같이 leaf·leaf_max·leaf_time·backend 넷을 함께 넣고,
  --local-search면 local_search·local_search_frac 둘을 함께 넣는다(CONFIG에 실제 값이 남도록). --cand-extra는 정렬한 문자열("rows,upper").
  --inter-alpha-iters(순서 9-α-1 F10-α)를 주면 inter_alpha_iters·lr·granularity·layers 넷을 함께 넣는다(생략한 하위 인자는 run.py 기본값).
  --inter-alpha-child-iters(순서 9-α-2b F11)를 주면 inter_alpha_child_iters·min_L·max_depth 셋을 함께 넣는다(생략한 것은 run.py 기본값);
  --inter-alpha-iters 없이 줄 수 있다(자식 α만, 뿌리 α 0 — 자식 lr·입도·층은 run.py 기본값).
  --opt-dtype(순서 13-1 F9b)를 주면 opt_dtype 하나를 넣는다(float64를 명시해도 키가 남아 13-3 두 실행의 CONFIG 열이 구분됨).
보장하지 않는 것: 값의 의미 검사(run.py 파서·bab이 한다) — 여기서는 켜지 않은 옵션의 하위 인자(--leaf-max 등)만 오류로 막는다.
"""

from __future__ import annotations

import argparse


def _run_defaults() -> dict:
    """run.py 파서의 기본값(leaf_max·backend·local_search_frac) — 두 곳에 숫자를 따로 두지 않는다."""
    from nn_verifier.run import build_parser

    p = build_parser()
    return {
        k: p.get_default(k)
        for k in (
            "leaf_max",
            "leaf_time",
            "backend",
            "local_search_frac",
            "inter_alpha_lr",
            "inter_alpha_granularity",
            "inter_alpha_layers",
            "inter_alpha_child_min_L",
            "inter_alpha_child_max_depth",
        )
    }


def add_search_args(ap: argparse.ArgumentParser) -> None:
    """--leaf --leaf-max --leaf-time --backend(9d) · --cand-extra --local-search --local-search-frac(9e) ·
    --inter-alpha-iters --inter-alpha-lr --inter-alpha-granularity --inter-alpha-layers(9-α-1) ·
    --inter-alpha-child-iters --inter-alpha-child-min-L --inter-alpha-child-max-depth(9-α-2b). 생략 = 프리셋(현행)."""
    from nn_verifier.run import parse_cand_extra

    g = ap.add_argument_group("9d·9e (생략 = 현행, CONFIG 불변)")
    g.add_argument("--leaf", choices=["none", "z3", "milp"], default="none", help="잎 정확 판정(9d; 기본 none = 현행)")
    g.add_argument("--leaf-max", type=int, default=None, help="잎 적용 불안정 수 상한(생략 = run.py 기본 40; --leaf 필요)")
    g.add_argument("--leaf-time", type=float, default=None, help="잎 호출 하나의 시간 상한 초(생략 = 없음; --leaf 필요)")
    g.add_argument("--backend", choices=["highs", "scip", "gurobi"], default=None, help="--leaf milp 솔버(생략 = highs; --leaf 필요)")
    g.add_argument("--cand-extra", type=parse_cand_extra, default=None, help="후보점 확장(9e): none | rows | upper | rows,upper (생략·none = 현행)")
    g.add_argument("--local-search", action="store_true", help="뿌리 국소 세밀 탐색(9e)")
    g.add_argument("--local-search-frac", type=float, default=None, help="국소 탐색 시간 = 뿌리 공격 예산 × 이 값(생략 = 0.05; --local-search 필요)")
    from nn_verifier.run import parse_layers

    h = ap.add_argument_group("9-α-1 F10-α 중간 구간 α (생략 = 현행, CONFIG 불변)")
    h.add_argument("--inter-alpha-iters", type=int, default=None, help="중간 구간 α 반복(생략 = 프리셋, 현행 0)")
    h.add_argument("--inter-alpha-lr", type=float, default=None, help="중간 구간 α Adam lr(생략 = 0.1; --inter-alpha-iters 필요)")
    h.add_argument(
        "--inter-alpha-granularity", choices=["target", "shared"], default=None, help="중간 구간 α 입도(생략 = target; --inter-alpha-iters 필요)"
    )
    h.add_argument(
        "--inter-alpha-layers", type=parse_layers, default=None, help="중간 구간 α 층(쉼표; 생략 = 조이는 모든 층; --inter-alpha-iters 필요)"
    )
    h.add_argument(
        "--inter-alpha-child-iters",
        type=int,
        default=None,
        help="입력 분할 자식 조건부 중간 α 반복(9-α-2b F11; 생략 = 현행 0; --inter-alpha-iters 없이도 됨)",
    )
    h.add_argument(
        "--inter-alpha-child-min-L",
        dest="inter_alpha_child_min_L",
        type=float,
        default=None,
        help="자식 α 조건 부모 L > 값(생략 = -1.0; --inter-alpha-child-iters 필요)",
    )
    h.add_argument(
        "--inter-alpha-child-max-depth", type=int, default=None, help="자식 α 조건 자식 깊이 ≤ 값(생략 = 8; --inter-alpha-child-iters 필요)"
    )
    o = ap.add_argument_group("13-1 F9b 하한 α·β 탐색 산술 (생략 = 현행 float64, CONFIG 불변)")
    o.add_argument(
        "--opt-dtype",
        choices=["float64", "float32"],
        default=None,
        help="crown 하한 α·β 탐색 dtype(float32면 최종 평가 1회만 float64; 생략 = 프리셋·현행 float64)",
    )
    o.add_argument("--attack-stage1-frac", type=float, default=None, help="attack 2단계 1단계 예산 비율(13-2; 생략 = 프리셋·현행 0 = 한 단계)")


def search_opts(args: argparse.Namespace, ap: argparse.ArgumentParser | None = None) -> dict:
    """add_search_args로 받은 값 → run_instance 키워드 dict(기본값이 아닌 것만). 켜지 않은 옵션의 하위 인자는 오류."""

    def fail(msg):
        if ap is not None:
            ap.error(msg)
        raise SystemExit(msg)

    d = _run_defaults()
    out: dict = {}
    if args.leaf != "none":
        out.update(
            leaf=args.leaf,
            leaf_max=d["leaf_max"] if args.leaf_max is None else int(args.leaf_max),
            leaf_time=d["leaf_time"] if args.leaf_time is None else float(args.leaf_time),
            backend=d["backend"] if args.backend is None else args.backend,
        )
    elif any(v is not None for v in (args.leaf_max, args.leaf_time, args.backend)):
        fail("--leaf-max/--leaf-time/--backend need --leaf z3|milp")
    if args.cand_extra:  # frozenset — 빈 집합(none)은 현행
        out["cand_extra"] = ",".join(sorted(args.cand_extra))
    if args.local_search:
        out.update(local_search=True, local_search_frac=d["local_search_frac"] if args.local_search_frac is None else float(args.local_search_frac))
    elif args.local_search_frac is not None:
        fail("--local-search-frac needs --local-search")
    if args.inter_alpha_iters is not None:  # 9-α-1: 준 때만 넷 함께(CONFIG에 실제 값)
        out.update(
            inter_alpha_iters=int(args.inter_alpha_iters),
            inter_alpha_lr=d["inter_alpha_lr"] if args.inter_alpha_lr is None else float(args.inter_alpha_lr),
            inter_alpha_granularity=(d["inter_alpha_granularity"] if args.inter_alpha_granularity is None else args.inter_alpha_granularity),
            inter_alpha_layers=d["inter_alpha_layers"] if args.inter_alpha_layers is None else args.inter_alpha_layers,
        )
    elif any(v is not None for v in (args.inter_alpha_lr, args.inter_alpha_granularity, args.inter_alpha_layers)):
        fail("--inter-alpha-lr/--inter-alpha-granularity/--inter-alpha-layers need --inter-alpha-iters")
    if args.inter_alpha_child_iters is not None:  # 9-α-2b: 준 때만 셋 함께(뿌리 α 없이도 됨)
        out.update(
            inter_alpha_child_iters=int(args.inter_alpha_child_iters),
            inter_alpha_child_min_L=(d["inter_alpha_child_min_L"] if args.inter_alpha_child_min_L is None else float(args.inter_alpha_child_min_L)),
            inter_alpha_child_max_depth=(
                d["inter_alpha_child_max_depth"] if args.inter_alpha_child_max_depth is None else int(args.inter_alpha_child_max_depth)
            ),
        )
    elif any(v is not None for v in (args.inter_alpha_child_min_L, args.inter_alpha_child_max_depth)):
        fail("--inter-alpha-child-min-L/--inter-alpha-child-max-depth need --inter-alpha-child-iters")
    if getattr(args, "opt_dtype", None) is not None:  # 13-1 F9b: 준 때만(명시한 float64도 CONFIG에 남김)
        out["opt_dtype"] = args.opt_dtype
    if getattr(args, "attack_stage1_frac", None) is not None:  # 13-2: 준 때만(0을 명시해도 CONFIG에 남김 — 13-3 (c) 대조용)
        out["attack_stage1_frac"] = float(args.attack_stage1_frac)
    return out
