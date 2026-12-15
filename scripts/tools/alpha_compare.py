"""순서 8h 실험 코드 — ACAS 뿌리 α 최적화(alpha_iters 20) 실행을 8b′ 기준(alpha_iters 0, child_mode=candidates k=0)과 비교한다
(HANDOFF-06 §2 측정 1·2·3). 제품 코드 아님. 결과 CSV·result.json만 읽는다(검증기를 실행하지 않음, torch·onnx를 import하지 않음).

- nine : split_compare CSV 두 개(9개 순차)를 instance로 맞춰 판정·시간·조각·깊이·L_root(Δ·상대)·열린 최소 L·unstable_after·α 시간.
         α 최적화 시간은 split_compare CSV에 열이 없고, result.json(`<CSV stem>/<split 열>/<onnx>__<vnnlib>__crown.json`)의
         payload(bound·stats·attack·spec_tree·certificate)에도 기록되지 않는다(2026-09-30 확인) → `n/a`. 대신 scope.alpha_iters /
         scope.alpha_child_iters를 표시한다(없으면 "=": 하위 조각도 alpha_iters만큼 α 최적화 — commit 909888c 코드).
- full : run_benchmark CSV 두 개(186 병렬)를 (ONNX, VNNLIB)로 맞춰 성질별 unsat/sat/timeout·정답 일치·잘못된 인증(원시 대조, 반례 조사는
         vnncomp_compare.py)·잃은/얻은 판정·시간 합. 잘못된 인증 또는 잃은 판정이 있으면 종료 코드 2.
- prop1: 인스턴스별 result.json 폴더 두 개에서 prop_1의 L_root·L_min_open·조각·깊이·판정과 분포(최소/중앙/최대, 전체·timeout 부분집합).
사용:  python scripts/tools/alpha_compare.py nine --base results/split_compare_8b2_cand0.csv --new results/split_compare_8h_alpha20.csv
                                             [--out results/alpha_compare_8h_nine.csv]
       python scripts/tools/alpha_compare.py full --base results/acasxu_2023_8b2.csv --new results/acasxu_2023_8h.csv
                                             --truth results/acasxu_2023_truth_2026.csv [--out results/alpha_compare_8h_full.csv]
       python scripts/tools/alpha_compare.py prop1 --base-dir results/acasxu_2023_8b2 --new-dir results/acasxu_2023_8h
                                             [--out results/alpha_compare_8h_prop1.csv]
       --out 파일이 이미 있으면 멈춘다(결과 덮어쓰기 금지, H4-8). --out none이면 CSV를 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import instance_stem  # noqa: E402  (numpy만 — torch·onnx를 불러오지 않는다)

DECIDED = ("unsat", "sat")  # run_benchmark RESULT_STR 중 판정
STATUS_TO_VNN = {"verified": "unsat", "falsified": "sat"}


# ------------------------------------------------------------------ 공통


def natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def fnum(x) -> float | None:
    if x is None or x == "" or x == "None":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gL(x) -> str:
    """L 값: 유효숫자 3자리."""
    v = fnum(x)
    return "—" if v is None else f"{v:.3g}"


def gs(x) -> str:
    """초: 소수 1자리."""
    v = fnum(x)
    return "—" if v is None else f"{v:.1f}"


def gi(x) -> str:
    v = fnum(x)
    return "—" if v is None else f"{int(v):,}"


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def dist(xs) -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n=0"
    return f"n={len(xs)} min {min(xs):.3g} · median {statistics.median(xs):.3g} · max {max(xs):.3g}"


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def out_path(arg: str | None, default: str) -> Path | None:
    if arg is not None and arg.lower() == "none":
        return None
    p = Path(arg) if arg else ROOT / default
    if p.exists():
        raise SystemExit(f"{p} exists — 결과 덮어쓰기 금지(H4-8): 다른 --out을 주세요")
    return p


def write_csv(p: Path | None, cols: list[str], rows: list[dict]):
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {p}")


def md_table(header: list[str], rows: list[list[str]]):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print("| " + " | ".join(str(c) for c in r) + " |")


def load_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def alpha_cfg(js: dict | None) -> tuple:
    """(alpha_iters, alpha_child_iters) from scope. alpha_child_iters가 없으면 "absent"(commit 909888c 이전 코드: 하위 조각도 alpha_iters만큼 α 최적화)."""
    sc = (js or {}).get("scope") or {}
    return sc.get("alpha_iters"), sc.get("alpha_child_iters", "absent")


def alpha_label(cfg: tuple) -> str:
    a, c = cfg
    if a is None:
        return "—"
    return f"{a}/{'=' if c in ('absent', None) else c}"


def alpha_warn(label: str, cfgs: list[tuple]):
    """α가 하위 조각에서도 최적화된 실행이면 알린다(HANDOFF-06 §2는 뿌리에서만)."""
    bad = [c for c in cfgs if c[0] and (c[1] in ("absent", None) or c[1])]
    if bad:
        print(f"주의({label}): alpha_iters>0이고 alpha_child_iters가 없거나 0이 아님 {Counter(map(str, bad))} — 하위 조각도 α 최적화(뿌리 전용 아님)")


def case_payload(js: dict | None) -> dict:
    if not js or not js.get("cases"):
        return {}
    return js["cases"][0].get("payload") or {}


# ------------------------------------------------------------------ nine (측정 1)


def short_name(onnx_stem: str, vnnlib_stem: str) -> str:
    """inter_compare.one의 instance 열 규칙."""
    return f"{onnx_stem.replace('ACASXU_run2a_', '').replace('_batch_2000', '')} {vnnlib_stem}"


def run_jsons(csv_p: Path, rows: list[dict]) -> dict[str, dict]:
    """instance(short) → result.json. 폴더 = <CSV stem>/<split 열>/."""
    out = {}
    for sp in sorted({r.get("split", "") for r in rows}):
        d = csv_p.parent / csv_p.stem / sp
        for jp in d.glob("*__crown.json"):
            parts = jp.name[: -len("__crown.json")].split("__")
            if len(parts) == 2:
                out[short_name(*parts)] = load_json(jp)
    return out


def alpha_time(js: dict | None):
    """α 최적화 시간: payload에 기록되는 자리가 있으면 읽는다(현재 코드는 기록하지 않음 → None)."""
    pl = case_payload(js)
    st = pl.get("stats") or {}
    for k in ("alpha_time_s", "alpha_s", "root_bound_time_s"):
        if k in st:
            return fnum(st[k])
    if isinstance(st.get("alpha"), dict):
        return fnum(st["alpha"].get("time_s"))
    return None


def cmd_nine(args) -> int:
    base_p, new_p = Path(args.base), Path(args.new)
    base, new = read_csv(base_p), read_csv(new_p)
    out = out_path(args.out, "results/alpha_compare_8h_nine.csv")
    bj, nj = run_jsons(base_p, base), run_jsons(new_p, new)
    bmap = {r["instance"]: r for r in base}
    nmap = {r["instance"]: r for r in new}
    names = list(bmap) + [k for k in nmap if k not in bmap]
    print(f"base {base_p} ({len(base)} rows, json {len(bj)}) · new {new_p} ({len(new)} rows, json {len(nj)})")
    cols = [
        "instance",
        "status_base",
        "status_new",
        "total_s_base",
        "total_s_new",
        "domains_base",
        "domains_new",
        "max_depth_base",
        "max_depth_new",
        "L_root_base",
        "L_root_new",
        "dL_root",
        "dL_root_rel",
        "L_min_open_base",
        "L_min_open_new",
        "unstable_after_base",
        "unstable_after_new",
        "alpha_iters_base",
        "alpha_iters_new",
        "alpha_time_s_new",
    ]
    rows, table = [], []
    dLr, dLo = [], []
    for k in names:
        b, n = bmap.get(k, {}), nmap.get(k, {})
        Lb, Ln = fnum(b.get("L_root")), fnum(n.get("L_root"))
        dL = (Ln - Lb) if (Lb is not None and Ln is not None) else None
        rel = (dL / abs(Lb)) if (dL is not None and Lb) else None
        ob, on = fnum(b.get("L_min_open")), fnum(n.get("L_min_open"))
        if dL is not None:
            dLr.append(dL)
        if ob is not None and on is not None:
            dLo.append(on - ob)
        ab, an = alpha_label(alpha_cfg(bj.get(k))), alpha_label(alpha_cfg(nj.get(k)))
        at = alpha_time(nj.get(k))
        row = {
            "instance": k,
            "status_base": b.get("status"),
            "status_new": n.get("status"),
            "total_s_base": b.get("total_s"),
            "total_s_new": n.get("total_s"),
            "domains_base": b.get("domains"),
            "domains_new": n.get("domains"),
            "max_depth_base": b.get("max_depth"),
            "max_depth_new": n.get("max_depth"),
            "L_root_base": Lb,
            "L_root_new": Ln,
            "dL_root": dL,
            "dL_root_rel": rel,
            "L_min_open_base": ob,
            "L_min_open_new": on,
            "unstable_after_base": b.get("unstable_after"),
            "unstable_after_new": n.get("unstable_after"),
            "alpha_iters_base": ab,
            "alpha_iters_new": an,
            "alpha_time_s_new": at,
        }
        rows.append(row)
        table.append(
            [
                k,
                f"{b.get('status', '—')} → {n.get('status', '—')}",
                f"{gs(b.get('total_s'))} / {gs(n.get('total_s'))}",
                f"{gi(b.get('domains'))} / {gi(n.get('domains'))}",
                f"{gi(b.get('max_depth'))} / {gi(n.get('max_depth'))}",
                f"{gL(Lb)} → {gL(Ln)}",
                "—" if dL is None else f"{dL:+.3g} ({rel:+.1%})" if rel is not None else f"{dL:+.3g}",
                f"{gL(ob)} → {gL(on)}",
                f"{gi(b.get('unstable_after'))} / {gi(n.get('unstable_after'))}",
                f"{ab} / {an}",
                "n/a" if at is None else gs(at),
            ]
        )
    print()
    md_table(
        [
            "instance",
            "판정 base → new",
            "시간 s",
            "조각",
            "깊이",
            "L_root",
            "ΔL_root (상대)",
            "열린 최소 L",
            "unstable_after",
            "α 뿌리/자식",
            "α 시간 s",
        ],
        table,
    )
    print("(α 뿌리/자식: scope.alpha_iters / scope.alpha_child_iters, '=' = 키 없음 또는 None → 하위 조각도 alpha_iters)")
    alpha_warn("new", [alpha_cfg(js) for js in nj.values()])

    def decided(r):
        return r.get("status") in ("verified", "falsified")

    nb = sum(1 for r in base if decided(r))
    nn = sum(1 for r in new if decided(r))
    print(f"\n판정 수(verified+falsified): base {nb}/{len(base)} · new {nn}/{len(new)}")
    gained = [k for k in names if not decided(bmap.get(k, {})) and decided(nmap.get(k, {}))]
    lost = [k for k in names if k in nmap and decided(bmap.get(k, {})) and nmap[k].get("status") != bmap[k].get("status")]
    missing = [k for k in bmap if k not in nmap]
    print(f"얻은 판정 {len(gained)}: {gained}")
    print(f"잃은/바뀐 판정 {len(lost)}: {lost}")
    if missing:
        print(f"new에 없는 인스턴스 {len(missing)}: {missing}")
    print(f"L_root 변화(new − base) 중앙값: {'—' if not dLr else f'{med(dLr):+.3g}'} (n={len(dLr)})")
    print(f"열린 최소 L 변화(new − base) 중앙값: {'—' if not dLo else f'{med(dLo):+.3g}'} (n={len(dLo)})")
    print(
        "α 최적화 시간: split_compare CSV에 열 없음, result.json payload에도 기록 없음(stats 키: "
        f"{sorted((case_payload(next(iter(nj.values()), None)).get('stats') or {}).keys()) if nj else '—'}) → n/a"
    )
    write_csv(out, cols, rows)
    return 0


# ------------------------------------------------------------------ full (측정 2)


def bench_rows(p: Path) -> dict[str, dict]:
    out = {}
    for r in read_csv(p):
        out[instance_stem(r["ONNX"], r["VNNLIB"])] = r  # -137: result.json 이름·정답표 키와 같은 규칙
    return out


def cmd_full(args) -> int:
    base_p, new_p, truth_p = Path(args.base), Path(args.new), Path(args.truth)
    base, new = bench_rows(base_p), bench_rows(new_p)
    truth = {r["instance"]: r["truth"] for r in read_csv(truth_p)}
    out = out_path(args.out, "results/alpha_compare_8h_full.csv")
    keys = sorted(set(base) | set(new), key=natural_key)
    print(f"base {base_p} ({len(base)}) · new {new_p} ({len(new)}) · truth {truth_p} ({len(truth)})")
    no_truth = [k for k in keys if k not in truth]
    if no_truth:
        print(f"정답표에 없는 인스턴스 {len(no_truth)}: {no_truth[:5]}{' …' if len(no_truth) > 5 else ''}")

    def wrong(res, tr):
        return (res == "unsat" and tr == "sat") or (res == "sat" and tr == "unsat")

    per = defaultdict(lambda: {"b": Counter(), "n": Counter(), "bm": 0, "nm": 0, "bw": 0, "nw": 0, "tr": Counter()})
    rows, lost, gained, wrongs = [], [], [], []
    tb = tn = 0.0
    for k in keys:
        prop = k.split("__")[1]
        b, n = base.get(k), new.get(k)
        rb = b["RESULT_STR"] if b else "missing"
        rn = n["RESULT_STR"] if n else "missing"
        tr = truth.get(k, "no_truth")
        P = per[prop]
        P["b"][rb] += 1
        P["n"][rn] += 1
        P["tr"][tr] += 1
        P["bm"] += rb == tr and rb in DECIDED
        P["nm"] += rn == tr and rn in DECIDED
        P["bw"] += wrong(rb, tr)
        P["nw"] += wrong(rn, tr)
        if wrong(rn, tr):
            wrongs.append((k, rn, tr))
        tb += fnum(b["RUNTIME"]) or 0.0 if b else 0.0
        tn += fnum(n["RUNTIME"]) or 0.0 if n else 0.0
        change = ""
        if n is not None and rb in DECIDED and rn != rb:
            change = "lost"
            lost.append((k, rb, rn, b, n))
        elif n is not None and rb not in DECIDED and rn in DECIDED:
            change = "gained"
            gained.append((k, rb, rn, b, n))
        rows.append(
            {
                "instance": k,
                "prop": prop,
                "truth": tr,
                "base": rb,
                "new": rn,
                "runtime_base": b["RUNTIME"] if b else "",
                "runtime_new": n["RUNTIME"] if n else "",
                "reason_base": b["STATUS_REASON"] if b else "",
                "reason_new": n["STATUS_REASON"] if n else "",
                "change": change,
                "wrong_new": wrong(rn, tr),
            }
        )

    print("\n(a) 성질별 — unsat/sat/timeout(기타), 정답 일치, 잘못된 인증(원시 대조: 우리 unsat·정답 sat 또는 우리 sat·정답 unsat)")
    table = []
    tot = {"b": Counter(), "n": Counter(), "bm": 0, "nm": 0, "bw": 0, "nw": 0, "tr": Counter()}

    def cnt(c: Counter) -> str:
        other = sum(v for kk, v in c.items() if kk not in ("unsat", "sat", "timeout"))
        return f"{c['unsat']}/{c['sat']}/{c['timeout']}" + (f" (+{other})" if other else "")

    for prop in sorted(per, key=natural_key):
        P = per[prop]
        for kk in ("b", "n", "tr"):
            tot[kk].update(P[kk])
        for kk in ("bm", "nm", "bw", "nw"):
            tot[kk] += P[kk]
        table.append(
            [
                prop,
                sum(P["b"].values()),
                cnt(P["b"]),
                cnt(P["n"]),
                f"{P['bm']} → {P['nm']}",
                f"{P['bw']} → {P['nw']}",
                f"{P['tr']['unsat']}/{P['tr']['sat']}",
            ]
        )
    table.append(
        [
            "**total**",
            sum(tot["b"].values()),
            cnt(tot["b"]),
            cnt(tot["n"]),
            f"{tot['bm']} → {tot['nm']}",
            f"{tot['bw']} → {tot['nw']}",
            f"{tot['tr']['unsat']}/{tot['tr']['sat']}",
        ]
    )
    md_table(["prop", "n", "base u/s/t", "new u/s/t", "정답 일치 base → new", "잘못된 인증 base → new", "정답 u/s"], table)
    other_n = {kk: v for kk, v in tot["n"].items() if kk not in ("unsat", "sat", "timeout")}
    if other_n:
        print(f"new 기타 결과: {other_n}")

    print(f"\n(b) 잃은 판정 {len(lost)}")
    if lost:
        md_table(
            ["instance", "base", "new", "시간 base / new s", "reason new"],
            [[k, rb, rn, f"{gs(b['RUNTIME'])} / {gs(n['RUNTIME'])}", n["STATUS_REASON"]] for k, rb, rn, b, n in lost],
        )
    print(f"\n(c) 얻은 판정 {len(gained)}")
    if gained:
        md_table(
            ["instance", "base", "new", "시간 base / new s", "reason new", "정답"],
            [
                [k, rb, rn, f"{gs(b['RUNTIME']) if b else '—'} / {gs(n['RUNTIME'])}", n["STATUS_REASON"], truth.get(k, "—")]
                for k, rb, rn, b, n in gained
            ],
        )
    tbs = [fnum(r["RUNTIME"]) for r in base.values()]
    tns = [fnum(r["RUNTIME"]) for r in new.values()]
    print(f"\n(d) 시간 합 base {tb:,.1f} s (중앙 {gs(med(tbs))}) · new {tn:,.1f} s (중앙 {gs(med(tns))}) — RUNTIME 열 합(병렬 wall 아님)")
    missing = [k for k in base if k not in new]
    if missing:
        print(f"new에 없는 인스턴스 {len(missing)}(부분 실행?) — 잃은 판정으로 세지 않음")
    write_csv(out, list(rows[0].keys()) if rows else ["instance"], rows)
    stop = bool(wrongs or lost)
    if wrongs:
        print("\n!!! 잘못된 인증(원시 대조) — STOP:", wrongs)
    if lost:
        print(f"\n!!! 잃은 판정 {len(lost)} — STOP")
    print(f"\n(e) exit {2 if stop else 0}")
    return 2 if stop else 0


# ------------------------------------------------------------------ prop1 (측정 3)


def prop1_rows(d: Path) -> dict[str, dict]:
    out = {}
    for jp in sorted(d.glob("*__prop_1.json"), key=lambda p: natural_key(p.name)):
        js = load_json(jp)
        pl = case_payload(js)
        bd, st = pl.get("bound") or {}, pl.get("stats") or {}
        out[jp.stem] = {
            "status": js.get("status"),
            "reason": js.get("reason"),
            "time_s": fnum(js.get("time_s")),
            "L_root": fnum(bd.get("L_root")),
            "L_min_open": fnum(bd.get("L_min_open")),
            "domains": st.get("domains"),
            "max_depth": st.get("max_depth"),
            "alpha": alpha_label(alpha_cfg(js)),
            "_cfg": alpha_cfg(js),
        }
    return out


def cmd_prop1(args) -> int:
    bd, nd = Path(args.base_dir), Path(args.new_dir)
    base, new = prop1_rows(bd), prop1_rows(nd)
    out = out_path(args.out, "results/alpha_compare_8h_prop1.csv")
    keys = sorted(set(base) | set(new), key=natural_key)
    print(f"base {bd} ({len(base)} prop_1 json) · new {nd} ({len(new)} prop_1 json)")
    rows, table = [], []
    for k in keys:
        b, n = base.get(k, {}), new.get(k, {})
        rows.append(
            {
                "instance": k,
                **{f"{c}_base": b.get(c) for c in ("status", "time_s", "L_root", "L_min_open", "domains", "max_depth", "alpha")},
                **{f"{c}_new": n.get(c) for c in ("status", "time_s", "L_root", "L_min_open", "domains", "max_depth", "alpha")},
            }
        )
        table.append(
            [
                k.replace("ACASXU_run2a_", "").replace("_batch_2000__prop_1", ""),
                f"{b.get('status', '—')} → {n.get('status', '—')}",
                f"{gs(b.get('time_s'))} / {gs(n.get('time_s'))}",
                f"{gL(b.get('L_root'))} → {gL(n.get('L_root'))}",
                f"{gL(b.get('L_min_open'))} → {gL(n.get('L_min_open'))}",
                f"{gi(b.get('domains'))} / {gi(n.get('domains'))}",
                f"{gi(b.get('max_depth'))} / {gi(n.get('max_depth'))}",
                f"{b.get('alpha', '—')} / {n.get('alpha', '—')}",
            ]
        )
    print()
    md_table(["net", "판정 base → new", "시간 s", "L_root", "열린 최소 L", "조각", "깊이", "α 뿌리/자식"], table)
    alpha_warn("new", [r["_cfg"] for r in new.values()])

    def summary(label, rs):
        print(f"  {label}: {Counter(r['status'] for r in rs.values())}")
        print(f"    L_root     {dist([r['L_root'] for r in rs.values()])}")
        print(f"    L_min_open {dist([r['L_min_open'] for r in rs.values()])}")

    print("\n분포(전체):")
    summary("base", base)
    summary("new ", new)
    print("분포(각 실행의 timeout 부분집합):")
    summary("base timeout", {k: r for k, r in base.items() if r["status"] == "timeout"})
    summary("new  timeout", {k: r for k, r in new.items() if r["status"] == "timeout"})
    both = [k for k in keys if base.get(k, {}).get("status") == "timeout" and new.get(k, {}).get("status") == "timeout"]
    dLr = [new[k]["L_root"] - base[k]["L_root"] for k in both if new[k]["L_root"] is not None and base[k]["L_root"] is not None]
    dLo = [new[k]["L_min_open"] - base[k]["L_min_open"] for k in both if new[k]["L_min_open"] is not None and base[k]["L_min_open"] is not None]
    print(f"둘 다 timeout {len(both)}: ΔL_root(new − base) {dist(dLr)} · ΔL_min_open {dist(dLo)}")
    write_csv(out, list(rows[0].keys()) if rows else ["instance"], rows)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("nine", help="split_compare 9개 순차 비교(측정 1)")
    a.add_argument("--base", default=str(ROOT / "results" / "split_compare_8b2_cand0.csv"))
    a.add_argument("--new", default=str(ROOT / "results" / "split_compare_8h_alpha20.csv"))
    a.add_argument("--out", default=None, help="기본 results/alpha_compare_8h_nine.csv · none이면 쓰지 않음")
    b = sub.add_parser("full", help="ACAS 186 비교(측정 2)")
    b.add_argument("--base", default=str(ROOT / "results" / "acasxu_2023_8b2.csv"))
    b.add_argument("--new", default=str(ROOT / "results" / "acasxu_2023_8h.csv"))
    b.add_argument("--truth", default=str(ROOT / "results" / "acasxu_2023_truth_2026.csv"))
    b.add_argument("--out", default=None, help="기본 results/alpha_compare_8h_full.csv · none이면 쓰지 않음")
    c = sub.add_parser("prop1", help="prop_1 L_root·열린 최소 L 분포(측정 3)")
    c.add_argument("--base-dir", default=str(ROOT / "results" / "acasxu_2023_8b2"))
    c.add_argument("--new-dir", default=str(ROOT / "results" / "acasxu_2023_8h"))
    c.add_argument("--out", default=None, help="기본 results/alpha_compare_8h_prop1.csv · none이면 쓰지 않음")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    return {"nine": cmd_nine, "full": cmd_full, "prop1": cmd_prop1}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
