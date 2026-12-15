"""순서 9d·9e 실험 코드(HANDOFF-07 §6.3·§7.3) — 결과 폴더(results/<run>/*.json, run.result_json 형식)의 case payload에서
잎 판정(--kind leaf: stats.leaf)·후보 확장(--kind cand: attack.candidates(+extra))·뿌리 국소 탐색(--kind local: stats.local_search) 통계를
인스턴스(case)별 행 + 합계로 모은다. 제품 코드 아님(검증기를 실행하지 않음, result.json만 읽음).

공통 열: instance(파일 stem) · case · status(case)·reason · domains · time_s(payload.stats.time_s = verify 시간) · dom_per_s(조각 처리량).
leaf : calls·applicable·proved·falsified·rejected·timeouts·undecided·leaf_time_s·leaf_frac(= leaf.time_s / stats.time_s)·per_call_s·
       proved_frac(= proved / applicable)·unstable_hist(“구간:수” ;-연결). 합계 = 열 합 + 시간 비중(합/합)·호출당 시간·증명 비율·unstable_hist 합.
cand : checked·hits·rejected·steps·U_best·cand_time_s·cand_frac + extra 종류별(rows_/upper_ evals·le0·hits·skipped·time_s, upper_calls·sure).
local: ls_hit·ls_rejected·ls_stop·ls_start·ls_U_start·ls_U_best·ls_evals·ls_iters·ls_time_s·ls_budget_s·attack_time_s(뿌리 공격 시간).
해당 통계 키가 없는 case는 "기록 없음"으로 세고(옵션을 끈 실행 = scope에 설정 없음 / 켰지만 뿌리 공격·뿌리 하한에서 끝나 키 없음을 구분)
행은 쓰지 않는다. --recursive면 하위 폴더까지(split_compare 결과 = <CSV stem>/<split 열>/*.json).
사용:  python scripts/tools/leaf_stats_table.py --results-dir results/acasxu_prop1_9d [--kind leaf|cand|local] [--out CSV]
                                                 [--status timeout,verified] [--recursive] [--quiet]
       --out 생략 = <results-dir>_<kind>_stats.csv (같은 폴더 옆; 다시 만들 수 있는 집계라 덮어쓴다)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

COMMON = ["instance", "case", "status", "reason", "domains", "time_s", "dom_per_s"]
LEAF_KEYS = ["calls", "applicable", "proved", "falsified", "rejected", "timeouts", "undecided"]
CAND_KEYS = ["checked", "hits", "rejected", "steps", "U_best"]
EXTRA_KEYS = ["evals", "le0", "hits", "skipped", "time_s"]
LOCAL_KEYS = ["hit", "rejected", "stop", "start", "U_start", "U_best", "evals", "iters", "time_s", "budget_s"]
FIELDS = {
    "leaf": COMMON + LEAF_KEYS + ["leaf_time_s", "leaf_frac", "per_call_s", "proved_frac", "unstable_hist"],
    "cand": COMMON
    + CAND_KEYS
    + ["cand_time_s", "cand_frac"]
    + [f"{k}_{c}" for k in ("rows", "upper") for c in EXTRA_KEYS]
    + ["upper_calls", "upper_sure"],
    "local": COMMON + [f"ls_{k}" for k in LOCAL_KEYS] + ["attack_time_s"],
}
SCOPE_KEY = {"leaf": "leaf", "cand": "cand_extra", "local": "local_search"}


def _f(v):
    """'inf' 같은 문자열(run._to_jsonable)도 float로."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _div(a, b):
    a, b = _f(a), _f(b)
    return None if a is None or not b else a / b


def hist_order(k: str) -> float:
    """unstable_hist 키('0', '1-5', '>40') 정렬용."""
    m = re.match(r"^>?(\d+)", str(k))
    return (float(m.group(1)) + (0.5 if str(k).startswith(">") else 0)) if m else float("inf")


def hist_str(h: dict) -> str:
    return ";".join(f"{k}:{h[k]}" for k in sorted(h, key=hist_order))


def scope_on(d: dict, kind: str) -> bool:
    """result.json 최상위 scope에 그 옵션이 켜져 있었나(leaf: 설정 dict, cand_extra: 비지 않은 목록, local_search: dict)."""
    v = (d.get("scope") or {}).get(SCOPE_KEY[kind])
    return bool(v)


def case_row(kind: str, name: str, c: dict) -> dict | None:
    """case 하나 → 행(통계 키가 없으면 None)."""
    pl = c.get("payload") or {}
    st = pl.get("stats") or {}
    att = pl.get("attack") or st.get("attack") or {}
    t = _f(st.get("time_s"))
    base = {
        "instance": name,
        "case": c.get("box_index"),
        "status": c.get("status"),
        "reason": c.get("reason"),
        "domains": st.get("domains"),
        "time_s": t,
        "dom_per_s": _div(st.get("domains"), t),
    }
    if kind == "leaf":
        lf = st.get("leaf")
        if lf is None:
            return None
        lt = _f(lf.get("time_s")) or 0.0
        return {
            **base,
            **{k: int(lf.get(k, 0)) for k in LEAF_KEYS},
            "leaf_time_s": lt,
            "leaf_frac": _div(lt, t),
            "per_call_s": _div(lt, lf.get("calls")),
            "proved_frac": _div(lf.get("proved"), lf.get("applicable")),
            "unstable_hist": hist_str(lf.get("unstable_hist") or {}),
            "_hist": lf.get("unstable_hist") or {},
        }
    if kind == "cand":
        cs = att.get("candidates")
        if cs is None:
            return None
        ct = _f(cs.get("time_s")) or 0.0
        row = {**base, **{k: cs.get(k) for k in CAND_KEYS}, "cand_time_s": ct, "cand_frac": _div(ct, t)}
        for k, v in (cs.get("extra") or {}).items():
            for c2 in EXTRA_KEYS:
                row[f"{k}_{c2}"] = v.get(c2)
            if k == "upper":
                row["upper_calls"], row["upper_sure"] = v.get("calls"), v.get("sure")
        row["_extra"] = bool(cs.get("extra"))
        return row
    ls = st.get("local_search")
    if ls is None:
        return None
    return {**base, **{f"ls_{k}": ls.get(k) for k in LOCAL_KEYS}, "attack_time_s": _f(att.get("time_s"))}


def read_rows(results_dir: Path, kind: str, statuses: set[str] | None = None, recursive: bool = False) -> tuple[list[dict], dict]:
    """→ (행 목록, 집계 정보 {files, cases, no_record_off, no_record_on, statuses})."""
    info = {"files": 0, "cases": 0, "no_record_off": 0, "no_record_on": 0, "statuses": Counter(), "no_record_on_reasons": Counter()}
    rows = []
    files = sorted(results_dir.rglob("*.json") if recursive else results_dir.glob("*.json"))
    for f in files:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(d, dict) or "cases" not in d:
            continue
        info["files"] += 1
        on = scope_on(d, kind)
        name = str(f.relative_to(results_dir).with_suffix("")).replace("\\", "/")
        for c in d["cases"]:
            if statuses and c.get("status") not in statuses:
                continue
            info["cases"] += 1
            info["statuses"][c.get("status")] += 1
            r = case_row(kind, name, c)
            if r is None:
                if on:
                    info["no_record_on"] += 1
                    info["no_record_on_reasons"][c.get("reason")] += 1
                else:
                    info["no_record_off"] += 1
                continue
            rows.append(r)
    return rows, info


def _sum(rows, k):
    vals = [_f(r.get(k)) for r in rows]
    vals = [v for v in vals if v is not None]
    return sum(vals) if vals else None


def totals(kind: str, rows: list[dict]) -> dict:
    """합계 행: 수 열은 합, 비율 열은 합/합(가중), U는 최소."""
    if not rows:
        return {}
    t = {
        "instance": "TOTAL",
        "case": len(rows),
        "status": ";".join(f"{k}={v}" for k, v in sorted(Counter(r["status"] for r in rows).items())),
        "domains": _sum(rows, "domains"),
        "time_s": _sum(rows, "time_s"),
    }
    t["dom_per_s"] = _div(t["domains"], t["time_s"])
    if kind == "leaf":
        for k in LEAF_KEYS:
            t[k] = int(_sum(rows, k) or 0)
        t["leaf_time_s"] = _sum(rows, "leaf_time_s")
        t["leaf_frac"] = _div(t["leaf_time_s"], t["time_s"])
        t["per_call_s"] = _div(t["leaf_time_s"], t["calls"])
        t["proved_frac"] = _div(t["proved"], t["applicable"])
        h = Counter()
        for r in rows:
            h.update({k: int(v) for k, v in r["_hist"].items()})
        t["unstable_hist"] = hist_str(dict(h))
    elif kind == "cand":
        for k in ("checked", "hits", "rejected", "steps"):
            t[k] = int(_sum(rows, k) or 0)
        ub = [_f(r.get("U_best")) for r in rows if _f(r.get("U_best")) is not None]
        t["U_best"] = min(ub) if ub else None
        t["cand_time_s"] = _sum(rows, "cand_time_s")
        t["cand_frac"] = _div(t["cand_time_s"], t["time_s"])
        for k in FIELDS["cand"][len(COMMON) + len(CAND_KEYS) + 2 :]:
            t[k] = _sum(rows, k)
    else:
        t["ls_hit"] = sum(1 for r in rows if r.get("ls_hit") is True)
        t["ls_rejected"] = int(_sum(rows, "ls_rejected") or 0)
        t["ls_stop"] = ";".join(f"{k}={v}" for k, v in sorted(Counter(str(r.get("ls_stop")) for r in rows).items()))
        ub = [_f(r.get("ls_U_best")) for r in rows if _f(r.get("ls_U_best")) is not None]
        t["ls_U_best"] = min(ub) if ub else None
        for k in ("ls_evals", "ls_iters", "ls_time_s", "ls_budget_s", "attack_time_s"):
            t[k] = _sum(rows, k)
    return t


def fmt(v) -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


SHOW = {
    "leaf": [
        "instance",
        "status",
        "reason",
        "domains",
        "time_s",
        "calls",
        "applicable",
        "proved",
        "falsified",
        "rejected",
        "timeouts",
        "undecided",
        "leaf_time_s",
        "leaf_frac",
        "per_call_s",
        "proved_frac",
        "unstable_hist",
    ],
    "cand": [
        "instance",
        "status",
        "reason",
        "domains",
        "time_s",
        "dom_per_s",
        "checked",
        "hits",
        "U_best",
        "cand_time_s",
        "cand_frac",
        "rows_evals",
        "rows_le0",
        "rows_hits",
        "upper_evals",
        "upper_le0",
        "upper_hits",
        "upper_sure",
    ],
    "local": [
        "instance",
        "status",
        "reason",
        "time_s",
        "ls_hit",
        "ls_stop",
        "ls_start",
        "ls_U_start",
        "ls_U_best",
        "ls_evals",
        "ls_iters",
        "ls_time_s",
        "ls_budget_s",
        "attack_time_s",
    ],
}


def print_table(kind: str, rows: list[dict], tot: dict, quiet: bool) -> None:
    cols = SHOW[kind]
    body = ([] if quiet else rows) + ([tot] if tot else [])
    cells = [[fmt(r.get(c)) for c in cols] for r in body]
    w = [max([len(c)] + [len(x[i]) for x in cells]) for i, c in enumerate(cols)]
    print(" | ".join(c.ljust(w[i]) for i, c in enumerate(cols)))
    print("-+-".join("-" * x for x in w))
    for i, x in enumerate(cells):
        if tot and i == len(cells) - 1 and len(cells) > 1:
            print("-+-".join("-" * y for y in w))
        print(" | ".join(v.ljust(w[j]) for j, v in enumerate(x)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", required=True, type=Path)
    ap.add_argument("--kind", choices=sorted(FIELDS), default="leaf")
    ap.add_argument("--out", type=Path, default=None, help="CSV(기본: <results-dir>_<kind>_stats.csv); none이면 쓰지 않음")
    ap.add_argument("--status", default=None, help="이 case 판정만(쉼표, 예: timeout,verified)")
    ap.add_argument("--recursive", action="store_true", help="하위 폴더의 json까지(split_compare 결과)")
    ap.add_argument("--quiet", action="store_true", help="콘솔에는 합계만")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    statuses = {s.strip() for s in a.status.split(",") if s.strip()} if a.status else None
    rows, info = read_rows(a.results_dir, a.kind, statuses, a.recursive)
    tot = totals(a.kind, rows)
    out = (
        None
        if (a.out is not None and str(a.out).lower() == "none")
        else (a.out or a.results_dir.with_name(f"{a.results_dir.name}_{a.kind}_stats.csv"))
    )
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, FIELDS[a.kind], extrasaction="ignore")
            w.writeheader()
            for r in rows + ([tot] if tot else []):
                w.writerow({k: r.get(k, "") for k in FIELDS[a.kind]})
    print(
        f"{a.results_dir} [{a.kind}]: files {info['files']}, cases {info['cases']} "
        f"({', '.join(f'{k} {v}' for k, v in sorted(info['statuses'].items()))}), rows {len(rows)}, "
        f"기록 없음 {info['no_record_off'] + info['no_record_on']} (옵션 끔 {info['no_record_off']} · "
        f"켰지만 키 없음 {info['no_record_on']}"
        + (f": {dict(info['no_record_on_reasons'])}" if info["no_record_on"] else "")
        + ")"
        + (f" → {out}" if out is not None else "")
    )
    if rows:
        print()
        print_table(a.kind, rows, tot, a.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
