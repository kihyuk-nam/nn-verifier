"""순서 9-α-2a 실험 코드(HANDOFF-09 §0·§2.5·§4) — ACAS root 중간 α 설정별 186 실행을 9e ls 기준선과 비교해 EXPERIMENTS용 표를 만든다. 제품 코드 아님.

보장하는 것: 결과 CSV(run_benchmark 형식)·정답 대조 CSV(acas_compare.py)·result.json만 읽는다(검증기 실행 없음, torch·onnx import 없음).
  잃은/얻은 판정은 alpha_compare.py full과 같은 규칙(기준이 판정(unsat·sat)인데 새 결과가 다르면 잃은, 기준이 판정이 아닌데 새 결과가
  판정이면 얻은; 새 CSV에 없는 인스턴스는 세지 않음). 잘못된 인증은 대조 CSV의 class WRONG_CERTIFICATION(반례 m ≤ 0 확인)을 쓰고,
  대조 CSV가 없으면 원시 대조(우리 unsat·정답 sat)로 대신하며 그 사실을 열 이름(wrong_cert_raw)으로 구분한다.
보장하지 않는 것: 판정의 건전성(정답표와의 일치는 검사이지 증명이 아니다 — 개발 규칙 §2.6) · 시간 수치의 재현성(Windows 단독 4×2 1회).

함수(analyze·prop_table 등)는 scripts/tools/chain_9alpha.py가 import해서 요약 CSV 한 줄을 만든다(계산을 두 곳에 두지 않음).
사용:  python scripts/tools/inter_alpha_table.py [--summary results/acasxu_2023_9a2_summary.csv] [--baseline results/acasxu_2023_9e_ls.csv]
           [--baseline-dir results/acasxu_2023_9e_ls] [--baseline-wall 1939.8] [--truth results/acasxu_2023_truth_2026.csv]
           [--out results/acasxu_2023_9a2_table.md | none] [--data-root <저장소 경로>]
       요약 CSV의 csv·results_dir·compare_csv 열(저장소 기준 상대 경로)로 설정별 파일을 찾는다. 표는 표준 출력 + --out(파생 표라 덮어씀).
       --data-root(순서 9-α-4): 상대 경로의 기준(기본 이 저장소) — 작업 트리 사본에서 본 checkout의 results/를 읽을 때.
       자식 α 열(순서 9-α-4): result.json의 stats.inter.alpha_child = {calls, skipped, time_s}(F11, 9-α-2b) 합 — 키가 없는 설정은 "—".
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

from alpha_compare import fnum, md_table, natural_key, read_csv  # noqa: E402  (torch·onnx를 import하지 않음)
from nn_verifier.io.vnncomp import instance_stem  # noqa: E402  (-137: 키 규칙 한 곳)

DECIDED = ("unsat", "sat")
VERDICTS = ("unsat", "sat", "timeout", "unknown", "error")
TOL = 1e-9
BASE_LABEL = "9e ls (기준)"
DEFAULT_SUMMARY = ROOT / "results" / "acasxu_2023_9a2_summary.csv"
DEFAULT_BASELINE = ROOT / "results" / "acasxu_2023_9e_ls.csv"
DEFAULT_BASELINE_DIR = ROOT / "results" / "acasxu_2023_9e_ls"
DEFAULT_TRUTH = ROOT / "results" / "acasxu_2023_truth_2026.csv"
DATA_ROOT = ROOT  # resolve()의 상대 경로 기준(--data-root로 바꿈)
BASELINE_WALL_S = 1939.8  # EXPERIMENTS #9e: acas_run.py --workers 4 --threads 2 --local-search → wall 1,939.8 s(실측, 부하 있음)


# ------------------------------------------------------------------ 읽기


def resolve(p: str | Path | None) -> Path | None:
    if p in (None, ""):
        return None
    p = Path(p)
    return p if p.is_absolute() else DATA_ROOT / p


def load_run(p: Path | None) -> dict[str, dict]:
    """run_benchmark CSV → {onnx stem__vnnlib stem: 행} (중복 키는 첫 행; resume 재실행에서도 한 번만)."""
    out: dict[str, dict] = {}
    if p is None or not p.is_file() or p.stat().st_size == 0:
        return out
    for r in read_csv(p):
        out.setdefault(instance_stem(r["ONNX"], r["VNNLIB"]), r)
    return out


def load_truth(p: Path) -> dict[str, str]:
    return {r["instance"]: r["truth"] for r in read_csv(p)}


def load_compare(p: Path | None) -> dict[str, str] | None:
    """acas_compare.py 출력 → {instance: class}. 없으면 None."""
    if p is None or not p.is_file():
        return None
    return {r["instance"]: r["class"] for r in read_csv(p)}


def config_of(row: dict) -> dict[str, str]:
    out = {}
    for tok in (row.get("CONFIG") or "").split(";"):
        k, sep, v = tok.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def _inter_alpha_time(inter: dict) -> float | None:
    """stats.inter 안의 중간 α 시간(키 이름은 구현에 따라: alpha.time_s · alpha_time_s · alpha_s). 없으면 None."""
    a = inter.get("alpha")
    if isinstance(a, dict):
        v = fnum(a.get("time_s"))
        if v is not None:
            return v
    for k in ("alpha_time_s", "alpha_s"):
        v = fnum(inter.get(k))
        if v is not None:
            return v
    return None


def json_info(rdir: Path | None, key: str) -> dict | None:
    """result.json → status, L_root(case 중 최소), L_min_open(case 중 최소 = 가장 나쁜 열린 조각), inter_s(root 중간 구간 시간 합),
    inter_alpha_s(중간 α 시간 합; 기록이 없으면 None), child_calls·child_s(자식 중간 α stats.inter.alpha_child의 calls·time_s를
    case에 걸쳐 합; 키가 없으면 None — 9-α-2b F11 이전 실행). 파일이 없으면 None."""
    if rdir is None:
        return None
    jp = rdir / f"{key}.json"
    if not jp.is_file():
        return None
    try:
        d = json.loads(jp.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    Lr, Lo, it, ia, cc, cs = [], [], [], [], [], []
    for c in d.get("cases") or []:
        pl = c.get("payload") or {}
        bd = pl.get("bound") or {}
        inter = (pl.get("stats") or {}).get("inter") or {}
        ac = inter.get("alpha_child")
        ac = ac if isinstance(ac, dict) else {}
        for lst, v in (
            (Lr, bd.get("L_root")),
            (Lo, bd.get("L_min_open")),
            (it, inter.get("time_s")),
            (ia, _inter_alpha_time(inter)),
            (cc, ac.get("calls")),
            (cs, ac.get("time_s")),
        ):
            v = fnum(v)
            if v is not None:
                lst.append(v)
    return {
        "status": d.get("status"),
        "L_root": min(Lr) if Lr else None,
        "L_min_open": min(Lo) if Lo else None,
        "inter_s": sum(it) if it else None,
        "inter_alpha_s": sum(ia) if ia else None,
        "child_calls": int(sum(cc)) if cc else None,
        "child_s": sum(cs) if cs else None,
    }


def child_cols(rj: dict[str, dict], keys=None) -> list[str]:
    """자식 중간 α(stats.inter.alpha_child) → [calls 합, calls > 0 인스턴스 수/기록 수, time_s 합]. 기록이 하나도 없으면 "—" 셋."""
    js = [rj[k] for k in (keys if keys is not None else rj) if k in rj and rj[k].get("child_calls") is not None]
    if not js:
        return ["—", "—", "—"]
    return [
        f"{sum(j['child_calls'] for j in js):,}",
        f"{sum(1 for j in js if j['child_calls'] > 0)}/{len(js)}",
        f"{sum(j['child_s'] or 0.0 for j in js):.4g}",
    ]


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def dist3(xs) -> str:
    xs = [x for x in xs if x is not None]
    return "—" if not xs else f"{min(xs):.3g} · {statistics.median(xs):.3g} · {max(xs):.3g} (n={len(xs)})"


def prop_of(key: str) -> str:
    return key.split("__")[1]


# ------------------------------------------------------------------ 계산


def pairwise(base: dict[str, dict], new: dict[str, dict]) -> tuple[list, list]:
    """alpha_compare.py full 규칙: lost = 기준 판정 & 새 결과 ≠ 기준, gained = 기준 비판정 & 새 결과 판정(새 CSV에 있는 것만)."""
    lost, gained = [], []
    for k in sorted(new, key=natural_key):
        rb = base[k]["RESULT_STR"] if k in base else "missing"
        rn = new[k]["RESULT_STR"]
        if rb in DECIDED and rn != rb:
            lost.append((k, rb, rn))
        elif rb not in DECIDED and rn in DECIDED:
            gained.append((k, rb, rn))
    return lost, gained


def agreement(run: dict[str, dict], truth: dict[str, str], cmp: dict[str, str] | None) -> dict:
    """정답 일치·잘못된 인증. cmp(acas_compare class)가 있으면 그것을, 없으면 원시 대조."""
    raw_wrong = sum(1 for k, r in run.items() if r["RESULT_STR"] == "unsat" and truth.get(k) == "sat")
    sat_vs_unsat = sum(1 for k, r in run.items() if r["RESULT_STR"] == "sat" and truth.get(k) == "unsat")
    if cmp is not None:
        c = Counter(cmp.get(k, "") for k in run)
        return {
            "agree_truth": c["agree"],
            "wrong_cert": c["WRONG_CERTIFICATION"],
            "wrong_cert_raw": raw_wrong,
            "ours_sat_truth_unsat": sat_vs_unsat,
            "agree_source": "compare",
        }
    agree = sum(1 for k, r in run.items() if r["RESULT_STR"] in DECIDED and r["RESULT_STR"] == truth.get(k))
    return {"agree_truth": agree, "wrong_cert": "", "wrong_cert_raw": raw_wrong, "ours_sat_truth_unsat": sat_vs_unsat, "agree_source": "raw"}


def json_map(rdir: Path | None, keys) -> dict[str, dict]:
    out = {}
    for k in keys:
        j = json_info(rdir, k)
        if j is not None:
            out[k] = j
    return out


def lroot_delta(bj: dict[str, dict], nj: dict[str, dict], keys=None) -> dict:
    """ΔL_root = new − base (둘 다 L_root가 있는 인스턴스). improved > TOL, worse < −TOL, 나머지 equal."""
    ks = [k for k in (keys if keys is not None else nj) if k in bj and k in nj and bj[k]["L_root"] is not None and nj[k]["L_root"] is not None]
    ds = [nj[k]["L_root"] - bj[k]["L_root"] for k in ks]
    return {
        "n": len(ds),
        "median": med(ds),
        "improved": sum(d > TOL for d in ds),
        "worse": sum(d < -TOL for d in ds),
        "equal": sum(abs(d) <= TOL for d in ds),
    }


def analyze(
    new_csv: Path,
    new_dir: Path | None,
    base_csv: Path,
    base_dir: Path | None,
    truth_csv: Path,
    compare_csv: Path | None = None,
    base_run: dict | None = None,
    base_json: dict | None = None,
    truth: dict | None = None,
) -> dict:
    """설정 하나의 요약 수치(요약 CSV 한 줄의 계산 부분). 기준선 읽기는 base_run·base_json으로 재사용할 수 있다."""
    new = load_run(new_csv)
    base = base_run if base_run is not None else load_run(base_csv)
    truth = truth if truth is not None else load_truth(truth_csv)
    cmp = load_compare(compare_csv)
    vc = Counter(r["RESULT_STR"] for r in new.values())
    lost, gained = pairwise(base, new)
    nj = json_map(new_dir, new)
    bj = base_json if base_json is not None else json_map(base_dir, base)
    dl = lroot_delta(bj, nj)
    cfg = Counter(config_of(r).get("inter_alpha_iters", "missing") for r in new.values())
    out = {
        "n_rows": len(new),
        **{v: vc.get(v, 0) for v in VERDICTS},
        "other": sum(v for k, v in vc.items() if k not in VERDICTS),
        **agreement(new, truth, cmp),
        "lost_vs_9e": len(lost),
        "gained_vs_9e": len(gained),
        "L_root_median_delta_vs_9e": "" if dl["median"] is None else f"{dl['median']:.6g}",
        "L_root_n": dl["n"],
        "L_root_improved": dl["improved"],
        "L_root_worse": dl["worse"],
        "L_root_equal": dl["equal"],
        "inter_time_median_s": _fmt(med([j["inter_s"] for j in nj.values()])),
        "inter_alpha_time_median_s": _fmt(med([j["inter_alpha_s"] for j in nj.values()])),
        "n_json": len(nj),
        "config_inter_alpha_iters": ";".join(f"{k}x{v}" for k, v in sorted(cfg.items())),
        "lost_list": " ".join(f"{k}:{a}>{b}" for k, a, b in lost),
        "gained_list": " ".join(f"{k}:{a}>{b}" for k, a, b in gained),
    }
    return out


def _fmt(x, nd=4) -> str:
    return "" if x is None else f"{x:.{nd}g}"


# ------------------------------------------------------------------ 표


def per_prop(run: dict[str, dict], truth: dict[str, str], cmp: dict[str, str] | None) -> dict[str, dict]:
    P: dict[str, dict] = defaultdict(lambda: {"c": Counter(), "agree": 0})
    for k, r in run.items():
        p = P[prop_of(k)]
        p["c"][r["RESULT_STR"]] += 1
        if cmp is not None:
            p["agree"] += cmp.get(k) == "agree"
        else:
            p["agree"] += r["RESULT_STR"] in DECIDED and r["RESULT_STR"] == truth.get(k)
    return P


def prop1_row(label: str, run: dict, base: dict, rj: dict, bj: dict) -> list[str]:
    keys = [k for k in run if prop_of(k) == "prop_1"]
    c = Counter(run[k]["RESULT_STR"] for k in keys)
    trans = [k for k in keys if base.get(k, {}).get("RESULT_STR") == "timeout" and run[k]["RESULT_STR"] in DECIDED]
    back = [k for k in keys if base.get(k, {}).get("RESULT_STR") in DECIDED and run[k]["RESULT_STR"] == "timeout"]
    to = [k for k in keys if run[k]["RESULT_STR"] == "timeout"]
    Lo = [rj[k]["L_min_open"] for k in to if k in rj]
    both = [
        k
        for k in to
        if base.get(k, {}).get("RESULT_STR") == "timeout"
        and k in rj
        and k in bj
        and rj[k]["L_min_open"] is not None
        and bj[k]["L_min_open"] is not None
    ]
    dLo = med([rj[k]["L_min_open"] - bj[k]["L_min_open"] for k in both])
    dl = lroot_delta(bj, rj, keys)
    return [
        label,
        len(keys),
        f"{c['unsat']}/{c['sat']}/{c['timeout']}",
        f"{len(trans)}" + (f" (역방향 {len(back)})" if back else ""),
        dist3(Lo),
        "—" if dLo is None else f"{dLo:+.3g} (n={len(both)})",
        "—" if dl["median"] is None else f"{dl['median']:+.3g} ({dl['improved']}↑/{dl['worse']}↓/{dl['equal']}=)",
        child_cols(rj, keys)[0],
    ]


def build_table(summary_p: Path, base_csv: Path, base_dir: Path | None, truth_p: Path, base_wall: float | None) -> str:
    truth = load_truth(truth_p)
    base = load_run(base_csv)
    bj = json_map(base_dir if base_dir and base_dir.is_dir() else None, base)
    srows = read_csv(summary_p) if summary_p.is_file() else []
    runs = []  # (label, summary row, run, json, cmp)
    for s in srows:
        run = load_run(resolve(s.get("csv")))
        rdir = resolve(s.get("results_dir"))
        runs.append((s["setting"], s, run, json_map(rdir if rdir and rdir.is_dir() else None, run), load_compare(resolve(s.get("compare_csv")))))
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"기준 {base_csv.name} ({len(base)}행, result.json {len(bj)}) · 정답 {truth_p.name} · 요약 {summary_p.name} ({len(srows)} 설정)\n")
        print(
            "표 1. 설정 × 판정(ACAS 186, 4×2 병렬, 116 s). 일치·잘못된 인증 = acas_compare.py 대조(기준 행은 원시 대조), "
            "잃은·얻은 = 9e ls 대비(alpha_compare full 규칙), ΔL_root = 설정 − 9e ls(둘 다 L_root 있는 인스턴스, ↑개선/↓악화/=같음, tol 1e-9), "
            "자식 α = stats.inter.alpha_child(F11) calls·time_s 합, 호출>0 인스턴스 = calls > 0인 수/기록 있는 result.json 수(— = 기록 없음)"
        )
        hdr = [
            "설정",
            "inter α iters",
            "입도",
            "행",
            "unsat",
            "sat",
            "timeout",
            "기타",
            "일치",
            "잘못된 인증",
            "잃은",
            "얻은",
            "wall s",
            "ΔL_root 중앙(↑/↓/=)",
            "root inter s 중앙",
            "중간 α s 중앙",
            "자식 α calls 합",
            "호출>0 인스턴스",
            "자식 α s 합",
        ]
        rows = []
        bvc = Counter(r["RESULT_STR"] for r in base.values())
        bag = agreement(base, truth, None)
        rows.append(
            [
                BASE_LABEL,
                "0",
                "—",
                len(base),
                bvc["unsat"],
                bvc["sat"],
                bvc["timeout"],
                sum(v for k, v in bvc.items() if k not in ("unsat", "sat", "timeout")),
                bag["agree_truth"],
                f"{bag['wrong_cert_raw']}(원시)",
                "—",
                "—",
                "—" if base_wall is None else f"{base_wall:,.1f}",
                "—",
                _fmt(med([j["inter_s"] for j in bj.values()])) or "—",
                "—",
                *child_cols(bj),
            ]
        )
        for label, s, run, rj, cmp in runs:
            vc = Counter(r["RESULT_STR"] for r in run.values())
            ag = agreement(run, truth, cmp)
            lost, gained = pairwise(base, run)
            dl = lroot_delta(bj, rj)
            wc = ag["wrong_cert"] if cmp is not None else f"{ag['wrong_cert_raw']}(원시)"
            wall = fnum(s.get("wall_s"))
            rows.append(
                [
                    label,
                    s.get("inter_alpha_iters", ""),
                    s.get("granularity", ""),
                    len(run),
                    vc["unsat"],
                    vc["sat"],
                    vc["timeout"],
                    sum(v for k, v in vc.items() if k not in ("unsat", "sat", "timeout")),
                    ag["agree_truth"],
                    wc,
                    len(lost),
                    len(gained),
                    "—" if wall is None else f"{wall:,.1f}" + (" (상한)" if str(s.get("cap_hit")) == "1" else ""),
                    "—" if dl["median"] is None else f"{dl['median']:+.3g} ({dl['improved']}/{dl['worse']}/{dl['equal']})",
                    _fmt(med([j["inter_s"] for j in rj.values()])) or "—",
                    _fmt(med([j["inter_alpha_s"] for j in rj.values()])) or "—",
                    *child_cols(rj),
                ]
            )
        md_table(hdr, rows)
        for label, s, run, rj, cmp in runs:
            lost, gained = pairwise(base, run)
            if lost or gained:
                print(
                    f"\n- {label}: 잃은 {len(lost)} {[f'{k} {a}→{b}' for k, a, b in lost]} · 얻은 {len(gained)} {[f'{k} {a}→{b}' for k, a, b in gained]}"
                )
        if base_wall is not None:
            for label, s, *_ in runs:
                w = fnum(s.get("wall_s"))
                if w is not None:
                    print(
                        f"- {label}: wall 증가 {100 * (w / base_wall - 1):+.1f} % (채택 문턱 ≤ +20 %, HANDOFF-09 §2.5; 기준 9e는 부하 있는 측정 — #9e)"
                    )

        print("\n표 2. 성질별 정답 일치 수(괄호 = unsat/sat/timeout).")
        bp = per_prop(base, truth, None)
        rp = [(label, per_prop(run, truth, cmp)) for label, s, run, rj, cmp in runs]
        props = sorted(set(bp) | {p for _, P in rp for p in P}, key=natural_key)
        hdr2 = ["prop", "n", "정답 u/s", BASE_LABEL] + [label for label, _ in rp]
        rows2 = []
        for p in props:
            tu = sum(1 for k, v in truth.items() if prop_of(k) == p and v == "unsat")
            ts = sum(1 for k, v in truth.items() if prop_of(k) == p and v == "sat")

            def cell(P):
                x = P.get(p)
                return "—" if x is None else f"{x['agree']} ({x['c']['unsat']}/{x['c']['sat']}/{x['c']['timeout']})"

            rows2.append([p, sum(bp[p]["c"].values()) if p in bp else "—", f"{tu}/{ts}", cell(bp)] + [cell(P) for _, P in rp])
        md_table(hdr2, rows2)

        print(
            "\n표 3. prop_1(정답 unsat 45). timeout→판정 = 9e ls timeout이 이 설정에서 unsat/sat이 된 수, "
            "열린 최소 L = 이 설정 timeout의 bound.L_min_open 최소·중앙·최대, ΔL_min_open = 둘 다 timeout인 인스턴스의 (설정 − 9e) 중앙, "
            "prop_1 자식 α calls 합 = prop_1 인스턴스의 stats.inter.alpha_child.calls 합(— = 기록 없음)"
        )
        hdr3 = ["설정", "n", "u/s/t", "timeout→판정", "열린 최소 L (timeout)", "ΔL_min_open 중앙", "ΔL_root 중앙(↑/↓/=)", "prop_1 자식 α calls 합"]
        rows3 = [prop1_row(BASE_LABEL, base, base, bj, bj)]
        rows3[0][3], rows3[0][5], rows3[0][6] = "—", "—", "—"
        rows3 += [prop1_row(label, run, base, rj, bj) for label, s, run, rj, cmp in runs]
        md_table(hdr3, rows3)
        if not bj:
            print("\n(주의) 기준 result.json 폴더가 없어 ΔL_root·열린 최소 L 비교가 비어 있음 — --baseline-dir 확인")
    return buf.getvalue()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", default=str(DEFAULT_SUMMARY.relative_to(ROOT)))  # 상대 경로 → --data-root 기준
    ap.add_argument("--baseline", default=str(DEFAULT_BASELINE.relative_to(ROOT)))
    ap.add_argument("--baseline-dir", default=str(DEFAULT_BASELINE_DIR.relative_to(ROOT)))
    ap.add_argument("--baseline-wall", type=float, default=BASELINE_WALL_S, help="기준 wall 초(#9e 실측 1,939.8; 음수 = 표시 안 함)")
    ap.add_argument("--truth", default=str(DEFAULT_TRUTH.relative_to(ROOT)))
    ap.add_argument("--out", default=None, help="기본 <summary 폴더>/acasxu_2023_9a2_table.md · none이면 쓰지 않음(파생 표라 덮어씀)")
    ap.add_argument(
        "--data-root",
        default=None,
        help="상대 경로(인자·요약 CSV의 csv·results_dir·compare_csv)의 기준 — 기본 이 저장소; 작업 트리 사본에서 본 checkout의 results/를 읽을 때",
    )
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    global DATA_ROOT
    if a.data_root:
        DATA_ROOT = Path(a.data_root).resolve()
    summary = resolve(a.summary)
    text = build_table(summary, resolve(a.baseline), resolve(a.baseline_dir), resolve(a.truth), None if a.baseline_wall < 0 else a.baseline_wall)
    print(text)
    if a.out is None or a.out.lower() != "none":
        out = resolve(a.out) if a.out else summary.parent / "acasxu_2023_9a2_table.md"
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
