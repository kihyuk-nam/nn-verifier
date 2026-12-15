"""VNN-LIB 정식 파서: S-식 → DNF ⋁ₖ(입력 상자ₖ ∧ 출력 위반 행ₖ) → 상자별 Problem 목록(load_cases) · Problem 하나(load) · dump.

보장하는 것: 최상위 assert는 논리곱, `(or (and …))`는 논리합으로 펼쳐(DNF) 각 항을 "입력 상자 + 위반 행(a·y − b ≤ 0) 목록"으로
  정규화한다. 같은 상자를 가진 항은 한 Problem의 Objective 목록으로 묶인다. 지원 밖 형태(X·Y 섞인 원자, 상·하한이 빠진 X,
  차원 불일치, 항 1,024개 초과, 비선형)는 UnsupportedSpec으로 알린다. `<`·`>`는 `<=`·`>=`와 같게 본다(실수 경계, DECISIONS).
  dump → parse 왕복은 C·d·상자를 비트 단위로 보존한다(repr 17자리).
보장하지 않는 것: `Y_k` 색인이 출력 텐서 평탄화 순서라는 규약 자체(05 §11.4)는 벤치마크 제공자의 약속이며 여기서 검증하지 않는다.
"""

from __future__ import annotations

import gzip
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from nn_verifier.spec.types import Box, Objective, Problem

if TYPE_CHECKING:
    from nn_verifier.model.graph import Graph

MAX_TERMS = 1024


class UnsupportedSpec(Exception):
    """파서가 다루지 못하는 명세. prepare/run이 Result(ERROR, reason='unsupported_spec')로 바꾼다."""


class MultipleInputSets(UnsupportedSpec):
    """load()는 입력 상자가 정확히 하나일 때만 쓴다 — 여러 개면 load_cases()."""


# ---------------------------------------------------------------- 텍스트 · S-식


def read_text(path: str | Path) -> str:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return f.read()
    return path.read_text(encoding="utf-8")


_TOKEN = re.compile(r"\(|\)|[^\s()]+")


def parse(text: str) -> list:
    """S-식 토크나이저 + 재귀 파서. `;` 주석 제거. 결과는 최상위 식들의 list(중첩 list/str)."""
    text = re.sub(r";[^\n]*", "", text)
    tokens = _TOKEN.findall(text)
    pos = 0

    def read():
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        if tok == "(":
            out = []
            while pos < len(tokens) and tokens[pos] != ")":
                out.append(read())
            if pos >= len(tokens):
                raise UnsupportedSpec("unbalanced parentheses")
            pos += 1
            return out
        if tok == ")":
            raise UnsupportedSpec("unexpected ')'")
        return tok

    forms = []
    while pos < len(tokens):
        forms.append(read())
    return forms


# ---------------------------------------------------------------- 선형식 · 원자


@dataclass
class Atom:
    """a·v + c ≤ 0 (v = X 또는 Y 변수 색인 → 계수). kind ∈ {'X', 'Y'}."""

    kind: str
    coef: dict[int, float]
    const: float


_VAR = re.compile(r"^([XY])_(\d+)$")


def _linear(e) -> tuple[dict[str, float], float]:
    """식 → (변수명 → 계수, 상수). 비선형이면 UnsupportedSpec."""
    if isinstance(e, str):
        if _VAR.match(e):
            return {e: 1.0}, 0.0
        try:
            return {}, float(e)
        except ValueError as ex:
            raise UnsupportedSpec(f"unknown symbol {e!r}") from ex
    if not e:
        raise UnsupportedSpec("empty expression")
    op, args = e[0], e[1:]
    if op == "+":
        coef, const = {}, 0.0
        for a in args:
            c, k = _linear(a)
            for v, x in c.items():
                coef[v] = coef.get(v, 0.0) + x
            const += k
        return coef, const
    if op == "-":
        c0, k0 = _linear(args[0])
        if len(args) == 1:
            return {v: -x for v, x in c0.items()}, -k0
        for a in args[1:]:
            c, k = _linear(a)
            for v, x in c.items():
                c0[v] = c0.get(v, 0.0) - x
            k0 -= k
        return c0, k0
    if op == "*":
        var_coef: dict[str, float] | None = None  # 변수 인수(최대 1개)의 계수
        scale = 1.0  # 숫자 인수의 곱
        for a in args:
            c, k = _linear(a)
            if c:
                if var_coef is not None:
                    raise UnsupportedSpec("product of two variables")
                if k != 0.0:
                    raise UnsupportedSpec("product with an affine (non-homogeneous) factor")
                var_coef = c
            else:
                scale *= k
        if var_coef is None:
            return {}, scale
        return {v: x * scale for v, x in var_coef.items()}, 0.0  # 변수가 있으면 상수항은 0
    raise UnsupportedSpec(f"unsupported operator {op!r}")


def _atom(e) -> Atom:
    if not isinstance(e, list) or len(e) != 3 or e[0] not in ("<=", ">=", "<", ">"):
        raise UnsupportedSpec(f"not a comparison atom: {e!r}")
    op = e[0]
    ca, ka = _linear(e[1])
    cb, kb = _linear(e[2])
    if op in ("<=", "<"):  # A ≤ B  →  A − B ≤ 0
        coef = {v: ca.get(v, 0.0) - cb.get(v, 0.0) for v in set(ca) | set(cb)}
        const = ka - kb
    else:  # A ≥ B  →  B − A ≤ 0
        coef = {v: cb.get(v, 0.0) - ca.get(v, 0.0) for v in set(ca) | set(cb)}
        const = kb - ka
    coef = {v: x for v, x in coef.items() if x != 0.0}
    kinds = {v[0] for v in coef}
    if not coef:
        raise UnsupportedSpec(f"atom without variables: {e!r}")
    if len(kinds) > 1:
        raise UnsupportedSpec(f"atom mixes X and Y: {e!r}")
    kind = kinds.pop()
    return Atom(kind, {int(v[2:]): x for v, x in coef.items()}, const)


# ---------------------------------------------------------------- DNF


def _dnf(e) -> list[list[Atom]]:
    """식 → 항(원자 list)의 list."""
    if isinstance(e, list) and e and e[0] == "and":
        terms = [[]]
        for sub in e[1:]:
            terms = [a + b for a in terms for b in _dnf(sub)]
            if len(terms) > MAX_TERMS:
                raise UnsupportedSpec(f"more than {MAX_TERMS} DNF terms")
        return terms
    if isinstance(e, list) and e and e[0] == "or":
        return [t for sub in e[1:] for t in _dnf(sub)]
    return [[_atom(e)]]


# ---------------------------------------------------------------- 항 → 상자 · 행


def _term_box(atoms: list[Atom], n_in: int) -> Box:
    lo, hi = np.full(n_in, -np.inf), np.full(n_in, np.inf)
    for a in atoms:
        if len(a.coef) != 1:
            raise UnsupportedSpec(f"input atom with {len(a.coef)} variables (only box bounds supported)")
        ((i, c),) = a.coef.items()
        if i >= n_in:
            raise UnsupportedSpec(f"X_{i} out of range (input dim {n_in})")
        v = -a.const / c
        if c > 0:
            hi[i] = min(hi[i], v)
        else:
            lo[i] = max(lo[i], v)
    missing = np.flatnonzero(~np.isfinite(lo) | ~np.isfinite(hi))
    if missing.size:
        raise UnsupportedSpec(f"input bounds missing for {missing.size} variables (first X_{missing[0]})")
    if np.any(lo > hi):
        raise UnsupportedSpec("empty input box (lo > hi)")
    return Box(lo, hi)


def _term_objective(atoms: list[Atom], n_out: int | None) -> Objective:
    rows, d = [], []
    for a in atoms:
        if n_out is not None and max(a.coef) >= n_out:
            raise UnsupportedSpec(f"Y_{max(a.coef)} out of range (output dim {n_out})")
        width = n_out if n_out is not None else max(a.coef) + 1
        row = np.zeros(width)
        for j, c in a.coef.items():
            row[j] = c
        rows.append(row)
        d.append(-a.const)  # a·y + const ≤ 0  ⇔  a·y − (−const) ≤ 0
    width = max(r.size for r in rows)
    C = np.zeros((len(rows), width))
    for i, r in enumerate(rows):
        C[i, : r.size] = r
    return Objective(C, np.array(d))


def _cases(text: str, n_in: int, n_out: int | None) -> list[tuple[Box, list[Objective]]]:
    asserts = [f[1] for f in parse(text) if isinstance(f, list) and f and f[0] == "assert"]
    if not asserts:
        raise UnsupportedSpec("no assert")
    terms: list[list[Atom]] = [[]]
    for a in asserts:  # 최상위 assert = 논리곱 → 항 곱
        d = _dnf(a)
        if len(d) == 1:  # 순서 9f(-86): 항 하나(상자 경계 등 대부분)는 제자리 이어 붙임 — O(n); 종전
            u = d[0]  # `t + u` 복사는 assert 245만 개(collins_aerospace)에서 O(n²) → 수 시간
            for t in terms:
                t.extend(u)
        else:
            terms = [t + u for t, u in itertools.product(terms, d)]
        if len(terms) > MAX_TERMS:
            raise UnsupportedSpec(f"more than {MAX_TERMS} DNF terms")
    cases: list[tuple[Box, list[Objective]]] = []
    for t in terms:
        xin = [a for a in t if a.kind == "X"]
        yout = [a for a in t if a.kind == "Y"]
        if not yout:
            raise UnsupportedSpec("term without output constraint")
        box = _term_box(xin, n_in)
        obj = _term_objective(yout, n_out)
        for b, objs in cases:  # 같은 상자끼리 묶는다
            if np.array_equal(b.lo, box.lo) and np.array_equal(b.hi, box.hi):
                objs.append(obj)
                break
        else:
            cases.append((box, [obj]))
    return cases


# ---------------------------------------------------------------- 공개 API


def load_cases(path: str | Path, graph: "Graph") -> list[Problem]:
    """입력 상자별 Problem 목록(HANDOFF-02 §3.1). 상자가 k개면 Problem k개."""
    n_out = int(np.prod(graph.output_shape))
    cases = _cases(read_text(path), graph.input_dim, n_out)
    name = Path(path).name
    return [Problem(graph, box, objs, id=f"{name}#case{k}" if len(cases) > 1 else name) for k, (box, objs) in enumerate(cases)]


def load(path: str | Path, graph: "Graph") -> Problem:
    """상자가 정확히 1개일 때. 여러 개면 MultipleInputSets."""
    cases = load_cases(path, graph)
    if len(cases) != 1:
        raise MultipleInputSets(f"{path}: {len(cases)} input sets — use load_cases()")
    return cases[0]


def load_box(path: str | Path, n_inputs: int) -> Box:
    """순서 1 호환용: 입력 상자만(상자가 하나일 때). 내부는 정식 파서를 쓴다."""
    cases = _cases(read_text(path), n_inputs, None)
    if len(cases) != 1:
        raise MultipleInputSets(f"{path}: {len(cases)} input sets")
    return cases[0][0]


def _num(x: float) -> str:
    return repr(float(x))


def _row_sexpr(row: np.ndarray, d: float) -> str:
    terms = [f"(* {_num(c)} Y_{j})" for j, c in enumerate(row) if c != 0.0]
    lhs = terms[0] if len(terms) == 1 else "(+ " + " ".join(terms) + ")"
    return f"(<= {lhs} {_num(d)})"


def dump(problem: Problem, path: str | Path) -> None:
    """Problem 하나 → VNN-LIB. 상자는 최상위 assert, 위반 조건은 항 1개면 최상위 assert 논리곱, 여럿이면 (or (and …) …)."""
    box, objs = problem.input_set, problem.objectives
    n_out = max(o.C.shape[1] for o in objs)
    lines = [f"; dumped by nn_verifier.spec.vnnlib — {problem.id}", ""]
    lines += [f"(declare-const X_{i} Real)" for i in range(box.lo.size)]
    lines += [f"(declare-const Y_{j} Real)" for j in range(n_out)] + [""]
    for i in range(box.lo.size):
        lines += [f"(assert (>= X_{i} {_num(box.lo[i])}))", f"(assert (<= X_{i} {_num(box.hi[i])}))"]
    lines.append("")
    if len(objs) == 1:
        lines += [f"(assert {_row_sexpr(objs[0].C[i], objs[0].d[i])})" for i in range(objs[0].rows)]
    else:
        lines.append("(assert (or")
        for o in objs:
            lines.append("    (and " + " ".join(_row_sexpr(o.C[i], o.d[i]) for i in range(o.rows)) + ")")
        lines.append("))")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
