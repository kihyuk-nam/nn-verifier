"""VNN-LIB 2.0 읽기 + 정규형 환원(lowering, HANDOFF-16-ext 16e-1·EXPERIMENTS #16e-0): 2.0 명세 + 망 목록 → (합성 ONNX, 1.0 꼴 명세 텍스트).

보장하는 것: `(vnnlib-version <2.0>)` 명세의 declare-network·assert(and·or·<=·>=·<·>·==·!=, + − *, 상수 나눗셈, 텐서 색인)를 읽어
  (1) 최상위 논리곱의 단일 입력 변수 원자 → 상자(box) (2) 최상위 `X_a == X_b` → 변수 치환(대표 좌표만 합성 입력), `X == 상수` → lo = hi
  (3) 출력만의 선형 원자 → 망 출력을 이어 붙인 Y 위의 1.0 선형 행 (4) 그 밖의 원자(X 포함·비선형) → 식 e = 좌변 − 우변을 합성 그래프의
  출력 좌표 Y′_k로 만들고 `(<= Y′_k 0)`/`(>= Y′_k 0)` 행으로 바꾼다. 이렇게 만든 1.0 텍스트의 반례 집합은 (아래 엄격 부등식·`!=` 규약을
  빼면) 원 2.0 명세의 반례 집합과 같다(치환·행 이동은 등가 변형, 함의 상계(implied bound)는 원 원자에서 따라 나오는 값만 넣는다). `<`·`>`는 1.0 파서와 같게 `<=`·`>=`.
  상·하한이 끝내 없는 입력 좌표, 지원 밖 형태는 UnsupportedSpec. 결과는 명세 텍스트 + 망 바이트의 sha256 키로 캐시(`benchmarks/_lowered/`).
  단일 망 직접 경로(HANDOFF-20 20-2, 방안 A — DECISIONS -214): 망 1개 · 입력 선언 1개 · 출력 선언 1개 · 원소형 float32/real · 변수 치환 0 ·
  식 노드 0(모든 잔여 원자가 망 출력만의 선형 행)이면 합성 ONNX를 만들지 않는다 — Lowered.composite_onnx_path가 **원 ONNX 경로**이고
  scope["direct"] = True, 1.0 꼴 텍스트의 X_i·Y_j는 원 망의 평탄(행 우선) 입력·출력 좌표 그대로다(input_map idx = 0..n−1, output_map
  offset = 0). 엔진에 들어가는 문제(원 ONNX 바이트 + 상자 + 선형 행)가 1.0 명세 경로와 같아지므로 옛 opset 망(yolo opset 9 등)도 1.0과
  같게 돈다. 규칙 3(DIRECT_RULE 3): 같은 조건에서 `or`·`and` 안의 입력 한 좌표 선형 원자는 1.0 입력 원자로 그대로 쓴다 — 상자가 여러 개인 명세
  (acasxu prop_6)가 1.0 파서처럼 case 여러 개가 되고, 최상위 범위가 빠진 좌표는 1.0 파서(_cases)가 항마다 범위를 확인한다. 조건에 어긋나면 종전 합성 경로, 선언·망 모양이 맞지 않으면 UnsupportedSpec(확신이 없으면 오답 대신 error).
  엄격 재검사(HANDOFF-20 20-4, 옵션 `--v2-strict-recheck`, 기본 꺼짐): StrictEvaluator가 원 2.0 assert 식(파싱한 S-식 그대로, Poly 정리 전)을
  입력 x(float32) · 원 망을 망마다 onnxruntime으로 실행한 출력으로 숫자 평가한다(`<`·`>`·`!=` 글자 그대로, 허용오차 0). result.recheck가
  통과시킨 점에 추가 조건으로만 쓰인다 — 반례를 줄이기만 하고 verified 판정에는 닿지 않는다.
보장하지 않는 것: 환원(lower) 자체의 엄격 부등식·`!=`의 정확한 의미(경계 위 점을 반례로 칠 수 있음 — 1.0과 같은 실수 경계 규약; `!=`는 사실상
  항상 참이 됨; 엄격 재검사를 켜면 그런 점은 반례에서 빠진다), 비선형 식 노드의 완화(abstraction) 지원(Mul(var,var)은 16e-3), 2.0 명세의
  hidden 변수·관계 절(isomorphic-to·equal-to)의 의미 검사(기록만). 엄격 재검사의 산술은 실행 환경 numpy의 스칼라 승격 규칙을 따른다(아래 Basis).

Basis
  Literature: VNN-LIB standard 2.0 (vnnlib.org; VNN-COMP 2026 rules document). SMT-LIB 2 syntax (smtlib.cs.uiowa.edu).
  Our variant: the 2.0 spec is lowered to 1.0 text plus one composite ONNX (16e-1).
    Nonlinear atoms become output coordinates of the composite graph; Mul(var, var) becomes a Mul2 node (16e-0 rules).
    Single-network direct path (HANDOFF-20 20-2): no composite graph when the spec reduces to a box plus linear output rows;
    the original ONNX bytes go to the engine unchanged. Project design, no literature. Semantics reference: the official
    checker vnncomp2026_results/SCORING/counterexamples_v2.py (known through the H-20 planning notes; no code copied).
  Strict recheck (HANDOFF-20 20-4, StrictEvaluator): semantics = the official checker counterexamples_v2._eval_boolean
    (VNN-COMP 2026 results repository vnncomp2026_results, read at commit eea564f5; no code copied). Facts read there and kept:
    every top-level assert must hold; and/or = all/any; tolerance 0 for both input and output atoms on the CORRECT grade
    (_assertions_hold(query, ·, 0.0, 0.0)); == / != as |lhs − rhs| <= 0 / > 0; variable values are numpy scalars of the
    tensor dtype (inputs cast to the ONNX input dtype, outputs = onnxruntime CPU outputs of the ORIGINAL networks, one
    session per network; witness outputs ignored); constants are Python numbers; + = Python sum (start 0), − = head − sum(rest),
    unary − = negation, * = math.prod (start 1). So float32 values with Python constants follow numpy's scalar promotion
    (numpy ≥ 2 / NEP 50: the Python constant is cast to float32). The checker does not record its numpy version (only python,
    onnx 1.21.0, onnxruntime 1.26.0 in *.check.json); we evaluate with the installed numpy. Division is not in the checker
    (UNSUPPORTED there) → UnsupportedSpec here. Our variant: used only as an extra condition after result.recheck passes
    (Problem.post_check); a direct-path (scope["direct"]) evaluation reuses recheck's onnxruntime output of the same bytes.
  Reference code: none.
  History: HANDOFF-16-ext 16e-1, 16e-2; EXPERIMENTS #16e-0; HANDOFF-20 20-2 (EXPERIMENTS #20-2); HANDOFF-20 20-4.
"""

from __future__ import annotations

import ast
import gzip
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from nn_verifier.spec.vnnlib import UnsupportedSpec, parse, read_text

LOWER_VERSION = "16e-1.v1"  # 캐시 키에 넣는다 — 환원 규칙을 바꾸면 올린다
DIRECT_RULE = 3  # 3 = `or`·`and` 안의 입력 한 좌표 원자를 1.0 입력 원자로(20-2 보완, 상자 여러 개 — acasxu prop_6); 20-2 직접 경로의 텍스트 규칙 번호(sidecar에 적음; 다르면 다시 환원) — 합성 경로의 키·텍스트는 LOWER_VERSION 그대로
_V2 = re.compile(r"\(\s*vnnlib-version\s+<\s*2\.0\s*>\s*\)")
_INDEXED = re.compile(r"^([A-Za-z_][\w.]*)\[([\d,]*)\]$")


def is_v2(text: str) -> bool:
    """`(vnnlib-version <2.0>)`가 있으면 True(주석 줄은 무시)."""
    return bool(_V2.search(re.sub(r";[^\n]*", "", text)))


def sniff_v2(path: str | Path, head: int = 65536) -> bool:
    """파일 앞부분(head 바이트)만 읽어 is_v2 — 1.0 큰 명세(collins 245만 assert)를 두 번 읽지 않도록."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return is_v2(f.read(head).decode("utf-8", errors="replace"))


def parse_network_field(cell) -> list[tuple[str | None, str]]:
    """instances.csv onnx 칸 → [(망 이름, 경로)]. `[('f', '…'), ('g', '…')]` 꼴이면 그 쌍들, 아니면 [(None, 칸)]
    (주최 측 SCORING/benchmark_instances.parse_network_field와 같은 규칙)."""
    s = str(cell).strip()
    if not s.startswith("["):
        return [(None, s)]
    try:
        v = ast.literal_eval(s)
    except (SyntaxError, ValueError) as e:
        raise UnsupportedSpec(f"bad network list {s[:80]!r}") from e
    if not isinstance(v, list) or not v or not all(isinstance(t, (tuple, list)) and len(t) == 2 for t in v):
        raise UnsupportedSpec(f"bad network list {s[:80]!r}")
    return [(str(a), str(b)) for a, b in v]


def format_network_field(pairs: list[tuple[str, str]]) -> str:
    return "[" + ", ".join(f"({a!r}, {b!r})" for a, b in pairs) + "]"


# ---------------------------------------------------------------- 선언 · 식


@dataclass
class TensorDecl:
    name: str
    kind: str  # "X" | "Y"
    net: str
    shape: list[int]

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1


@dataclass
class NetDecl:
    name: str
    inputs: list[TensorDecl]
    outputs: list[TensorDecl]
    relations: list[list[str]] = field(default_factory=list)


Key = tuple[str, int]  # (텐서 이름, 평탄 색인)
Poly = dict[tuple, float]  # 단항식(정렬된 Key 튜플) → 계수; () = 상수


def _flat_index(idx: list[int], shape: list[int]) -> int:
    if len(idx) != len(shape) or any(not 0 <= i < s for i, s in zip(idx, shape)):
        raise UnsupportedSpec(f"index {idx} out of shape {shape}")
    return int(np.ravel_multi_index(idx, shape))


def _padd(a: Poly, b: Poly, s: float = 1.0) -> Poly:
    out = dict(a)
    for m, c in b.items():
        out[m] = out.get(m, 0.0) + s * c
    return {m: c for m, c in out.items() if c != 0.0}


def _pmul(a: Poly, b: Poly) -> Poly:
    out: Poly = {}
    for m1, c1 in a.items():
        for m2, c2 in b.items():
            m = tuple(sorted(m1 + m2))
            out[m] = out.get(m, 0.0) + c1 * c2
    return {m: c for m, c in out.items() if c != 0.0}


class _Spec:
    def __init__(self, text: str):
        text = re.sub(r";[^\n]*", "", text)
        text = re.sub(r"\[[^\]]*\]", lambda m: re.sub(r"\s+", "", m.group(0)), text)  # `[1, 1, 1, 5]` → 토큰 하나
        forms = parse(text)
        self.nets: list[NetDecl] = []
        self.tensors: dict[str, TensorDecl] = {}
        self.asserts: list = []
        for f in forms:
            if not isinstance(f, list) or not f:
                raise UnsupportedSpec(f"unexpected top-level token {f!r}")
            head = f[0]
            if head == "vnnlib-version":
                if f[1:] != ["<2.0>"]:
                    raise UnsupportedSpec(f"unsupported version {f[1:]}")
            elif head == "declare-network":
                self._net(f)
            elif head == "assert":
                if len(f) != 2:
                    raise UnsupportedSpec("assert with != 1 argument")
                self.asserts.append(f[1])
            else:
                raise UnsupportedSpec(f"unsupported top-level form {head!r}")
        if not self.nets:
            raise UnsupportedSpec("no declare-network")

    def _net(self, f: list) -> None:
        name = f[1]
        net = NetDecl(name, [], [])
        for item in f[2:]:
            if not isinstance(item, list) or not item:
                raise UnsupportedSpec(f"bad declare-network item {item!r}")
            if item[0] in ("declare-input", "declare-output"):
                if len(item) != 4 or item[2] not in ("real", "float32"):
                    raise UnsupportedSpec(f"unsupported declaration {item!r}")
                dims = item[3].strip("[]")
                shape = [int(d) for d in dims.split(",") if d]
                td = TensorDecl(item[1], "X" if item[0] == "declare-input" else "Y", name, shape)
                if td.name in self.tensors:
                    raise UnsupportedSpec(f"duplicate variable {td.name}")
                self.tensors[td.name] = td
                (net.inputs if td.kind == "X" else net.outputs).append(td)
            elif item[0] in ("isomorphic-to", "equal-to"):
                net.relations.append(list(item))
            else:
                raise UnsupportedSpec(f"unsupported network item {item[0]!r}")
        if len(net.inputs) != 1 or len(net.outputs) != 1:
            raise UnsupportedSpec(f"network {name}: exactly one input and one output declaration supported")
        self.nets.append(net)

    # 식 → Poly
    def poly(self, e) -> Poly:
        if isinstance(e, str):
            m = _INDEXED.match(e)
            if m:
                td = self.tensors.get(m.group(1))
                if td is None:
                    raise UnsupportedSpec(f"undeclared variable {m.group(1)!r}")
                idx = [int(i) for i in m.group(2).split(",") if i]
                return {((td.name, _flat_index(idx, td.shape)),): 1.0}
            if e in self.tensors and self.tensors[e].size == 1:
                return {((e, 0),): 1.0}
            try:
                v = float(e)
            except ValueError as ex:
                raise UnsupportedSpec(f"unknown symbol {e!r}") from ex
            return {(): v} if v != 0.0 else {}
        if not e:
            raise UnsupportedSpec("empty expression")
        op, args = e[0], e[1:]
        if op == "+":
            out: Poly = {}
            for a in args:
                out = _padd(out, self.poly(a))
            return out
        if op == "-":
            p0 = self.poly(args[0])
            if len(args) == 1:
                return {m: -c for m, c in p0.items()}
            for a in args[1:]:
                p0 = _padd(p0, self.poly(a), -1.0)
            return p0
        if op == "*":
            out = {(): 1.0}
            for a in args:
                out = _pmul(out, self.poly(a))
            return out
        if op == "/":
            if len(args) != 2:
                raise UnsupportedSpec("'/' needs 2 arguments")
            den = self.poly(args[1])
            if set(den) - {()} or den.get((), 0.0) == 0.0:
                raise UnsupportedSpec("division by a non-constant or zero")
            return {m: c / den[()] for m, c in self.poly(args[0]).items()}
        raise UnsupportedSpec(f"unsupported operator {op!r}")


# 정규화한 논리식: ("and", [..]) | ("or", [..]) | ("atom", op ∈ {"<=", ">=", "=="}, poly = 좌변 − 우변)


def _norm(spec: _Spec, e):
    if not isinstance(e, list) or not e:
        raise UnsupportedSpec(f"not a formula: {e!r}")
    op = e[0]
    if op in ("and", "or"):
        if len(e) == 2:  # 20-2: 항이 하나뿐인 and·or는 그 항과 같은 뜻 — 벗긴다(test 벤치마크 2.0: `(or (and 입력 범위… 출력 원자))`)
            return _norm(spec, e[1])
        return (op, [_norm(spec, a) for a in e[1:]])
    if op in ("<=", ">=", "<", ">", "==", "!="):
        if len(e) != 3:
            raise UnsupportedSpec(f"comparison with {len(e) - 1} arguments: {e!r}")
        p = _padd(spec.poly(e[1]), spec.poly(e[2]), -1.0)
        if op == "!=":  # (or < >) → 1.0 규약상 (or <= >=)
            return ("or", [("atom", "<=", p), ("atom", ">=", p)])
        return ("atom", {"<": "<=", ">": ">="}.get(op, op), p)
    raise UnsupportedSpec(f"unsupported connective {op!r}")


def _conjuncts(f) -> list:
    if f[0] == "and":
        return [c for sub in f[1] for c in _conjuncts(sub)]
    return [f]


# ---------------------------------------------------------------- 환원 결과


@dataclass
class Lowered:
    composite_onnx_path: Path  # 엔진·recheck가 읽을 ONNX. 직접 경로(scope["direct"], 20-2)면 합성본이 아니라 원 ONNX 경로
    vnnlib1_path: Path
    vnnlib1_text: str
    input_map: list[dict]  # 선언 순서 입력 텐서마다 {"name","net","shape","idx"(합성 입력 좌표, 평탄 순서)}
    output_map: list[dict]  # 망 출력 텐서마다 {"name","net","shape","offset"(합성 출력 시작 좌표)}
    scope: dict
    # 20-4: 선언 망 이름 → 원 ONNX 경로(lower가 instances.csv 칸에서 푼 값; sidecar에는 쓰지 않음 — 매 호출 다시 풀므로 옛 캐시와 무관).
    # StrictEvaluator가 원 망을 망마다 실행할 때 쓴다(공식 검사기처럼 합성 ONNX가 아니라 원 망의 출력으로 평가).
    net_paths: dict = field(default_factory=dict)

    def tensors_from(self, x: np.ndarray, y: np.ndarray) -> list[tuple[str, list[int], np.ndarray]]:
        """합성 반례 (x′, y′) → 2.0 선언 순서(망마다 입력 → 출력)의 (이름, 모양, 평탄 값)."""
        x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
        out = []
        for net in self.scope["nets"]:
            for im in self.input_map:
                if im["net"] == net:
                    out.append((im["name"], im["shape"], x[np.asarray(im["idx"], int)]))
            for om in self.output_map:
                if om["net"] == net:
                    n = int(np.prod(om["shape"]))
                    out.append((om["name"], om["shape"], y[om["offset"] : om["offset"] + n]))
        return out


def assignment_text(lowered: Lowered, x, y) -> str:
    """2.0 텍스트 할당(VNN-LIB 2.0 §5.3, 주최 측 counterexamples_v2.parse_text_assignment) — `sat` 줄은 빼고."""
    lines = []
    for name, shape, vals in lowered.tensors_from(x, y):
        lines.append(f"{name} real [{','.join(str(s) for s in shape)}]")
        lines += [repr(float(v)) for v in vals]
    return "\n".join(lines)


def _num(v: float) -> str:
    return repr(float(v))


def _row_text(coef: dict[int, float], const: float, op: str) -> str:
    """Σ a_j·Y_j + const (op) 0 → 1.0 원자."""
    terms = [f"(* {_num(a)} Y_{j})" for j, a in sorted(coef.items())]
    lhs = terms[0] if len(terms) == 1 else "(+ " + " ".join(terms) + ")"
    return f"({op} {lhs} {_num(-const)})"


def _default_cache_root() -> Path:
    from nn_verifier.io.vnncomp import BENCH

    return BENCH / "_lowered"


def _bench_and_stem(vnnlib_path: Path, pairs: list[tuple[str | None, str]]) -> tuple[str, str]:
    parts = [p for p in vnnlib_path.parts]
    bench = "misc"
    if "vnnlib" in parts[:-1]:
        i = len(parts) - 2 - parts[:-1][::-1].index("vnnlib")
        from nn_verifier.io.vnncomp import benchmark_name

        bench = benchmark_name(Path(*parts[:i])) if i > 0 else "misc"
    prop = Path(vnnlib_path.name.removesuffix(".gz")).stem
    net = "_".join(n for n, _ in pairs) if pairs[0][0] is not None else Path(Path(pairs[0][1]).name.removesuffix(".gz")).stem
    return bench, f"{net}_{prop}"


def _resolve(p: str, base: Path | None) -> Path:
    from nn_verifier.io.vnncomp import resolve_path

    q = Path(p)
    if not q.is_absolute() and base is not None:
        try:
            return resolve_path(base / q)  # instances.csv 칸(폴더 기준 상대 경로)
        except FileNotFoundError:
            pass  # 16e-2: CLI 단일 경로는 cwd 기준 상대 → 그대로(종전엔 base를 두 번 붙임)
    return resolve_path(q)


def lower(vnnlib_path: str | Path, onnx_field, *, cache_dir: str | Path | None = None, base_dir: str | Path | None = None) -> Lowered:
    """2.0 명세 + onnx 칸(경로 하나 또는 `[('f', …), …]` 문자열) → Lowered(캐시 재사용).
    망 경로가 상대면 base_dir(없으면 vnnlib 경로의 `vnnlib/` 부모 = instances.csv 폴더) 기준; `.gz`는 resolve_path로 찾는다."""
    from nn_verifier.model.graph import _read_model

    vnnlib_path = Path(vnnlib_path)
    text = read_text(vnnlib_path)
    if not is_v2(text):
        raise UnsupportedSpec(f"{vnnlib_path}: not a VNN-LIB 2.0 file")
    spec = _Spec(text)
    pairs = parse_network_field(onnx_field)
    if base_dir is None:
        parts = vnnlib_path.parts
        base_dir = Path(*parts[: len(parts) - 2 - parts[:-1][::-1].index("vnnlib")]) if "vnnlib" in parts[:-1] else vnnlib_path.parent
    declared = [n.name for n in spec.nets]
    if pairs[0][0] is None:
        if len(pairs) != 1 or len(declared) != 1:
            raise UnsupportedSpec(f"single onnx path but spec declares networks {declared}")
        paths = {declared[0]: _resolve(pairs[0][1], Path(base_dir))}
    else:
        names = [n for n, _ in pairs]
        if sorted(names) != sorted(declared) or len(set(names)) != len(names):
            raise UnsupportedSpec(f"instances.csv networks {names} != declared {declared}")
        paths = {n: _resolve(p, Path(base_dir)) for n, p in pairs}
    raws = {}
    models = {}
    for n in declared:
        models[n], raws[n] = _read_model(paths[n])
    h = hashlib.sha256(LOWER_VERSION.encode())
    h.update(text.encode("utf-8"))
    for n in declared:
        h.update(n.encode())
        h.update(raws[n])
    key = h.hexdigest()
    bench, stem = _bench_and_stem(vnnlib_path, pairs)
    root = Path(cache_dir) if cache_dir is not None else _default_cache_root() / bench
    onnx_p, v1_p, side_p = root / f"{stem}.onnx", root / f"{stem}.vnnlib", root / f"{stem}.json"
    net_paths = {n: str(paths[n]) for n in declared}  # 20-4: Lowered.net_paths(원 망 경로)
    # 캐시(20-2): sidecar의 mode = "direct"(합성본 없음, 원 ONNX) | "composite". mode가 없는 옛 sidecar는 망이 1개면 쓰지 않는다 — 20-2 전에는
    # 단일 망도 합성했으므로 다시 환원해 직접 경로 여부를 정한다(키는 그대로라 합성으로 남는 명세의 cache_key·합성본은 종전과 같다).
    if side_p.exists() and v1_p.exists():
        try:
            meta = json.loads(side_p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        mode = meta.get("mode") or ("composite" if len(declared) > 1 else None)
        if meta.get("key") == key and mode == "direct" and meta.get("direct_rule") == DIRECT_RULE:
            return Lowered(
                paths[declared[0]], v1_p, v1_p.read_text(encoding="utf-8"), meta["input_map"], meta["output_map"], meta["scope"], net_paths
            )
        # 20-2 규칙 3: 단일 망 합성 sidecar는 지금 규칙으로 직접 경로 여부를 본 것(direct_checked)만 쓴다 — `or` 안 입력 원자 때문에 합성이던
        # 명세가 규칙 3에서 직접 경로가 될 수 있다(망 2개 이상은 직접 경로가 없으므로 종전대로).
        if meta.get("key") == key and mode == "composite" and onnx_p.exists() and (len(declared) > 1 or meta.get("direct_checked") == DIRECT_RULE):
            return Lowered(onnx_p, v1_p, v1_p.read_text(encoding="utf-8"), meta["input_map"], meta["output_map"], meta["scope"], net_paths)
    model, v1_text, input_map, output_map, scope = _lower(spec, models)
    scope["cache_key"] = key
    root.mkdir(parents=True, exist_ok=True)
    direct = model is None
    if not direct:
        import onnx

        onnx.save(model, str(onnx_p))
    v1_p.write_text(v1_text, encoding="utf-8")
    side_p.write_text(
        json.dumps(
            {
                "key": key,
                "mode": "direct" if direct else "composite",
                "direct_rule": DIRECT_RULE if direct else None,
                "direct_checked": DIRECT_RULE,
                "input_map": input_map,
                "output_map": output_map,
                "scope": scope,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return Lowered(paths[declared[0]] if direct else onnx_p, v1_p, v1_text, input_map, output_map, scope, net_paths)


def _static_size(value_info) -> int | None:
    """ONNX 입력·출력의 원소 수. 맨 앞 차원만 미정(배치)이면 1로 보고, 그 밖에 미정 차원이 있으면 None(여기서는 판단하지 않음)."""
    tt = value_info.type.tensor_type
    if not tt.HasField("shape"):
        return None
    n = 1
    for i, d in enumerate(tt.shape.dim):
        if d.HasField("dim_value") and d.dim_value > 0:
            n *= int(d.dim_value)
        elif i != 0:
            return None
    return n


def _check_direct(net: NetDecl, model) -> None:
    """직접 경로(20-2)에서 2.0 선언과 원 ONNX가 맞는지: 변수 입력 1개·출력 1개·float32, 원소 수 = 선언 크기(정적 모양일 때).
    어긋나면 UnsupportedSpec — 좌표 대응을 확신할 수 없는 명세는 error로 끝낸다(개발 규칙 §2). 동적 모양은 run이 적재한 그래프로 다시 본다."""
    from onnx import TensorProto

    g = model.graph
    init_names = {t.name for t in g.initializer}
    real = [i for i in g.input if i.name not in init_names]
    if len(real) != 1 or len(g.output) != 1:
        raise UnsupportedSpec(f"net {net.name}: direct path needs one variable input and one output, got {len(real)} and {len(g.output)}")
    for vi, td, what in ((real[0], net.inputs[0], "input"), (g.output[0], net.outputs[0], "output")):
        et = vi.type.tensor_type.elem_type
        if et not in (TensorProto.FLOAT, TensorProto.UNDEFINED):
            raise UnsupportedSpec(f"net {net.name}: ONNX {what} {vi.name!r} is not float32 (elem_type {et})")
        n = _static_size(vi)
        if n is not None and n != td.size:
            raise UnsupportedSpec(f"net {net.name}: declared {what} {td.name}{td.shape} has {td.size} elements, ONNX {vi.name!r} has {n}")


def _lower(spec: _Spec, models: dict) -> tuple:
    """(합성 ModelProto 또는 None(직접 경로, 20-2), 1.0 꼴 텍스트, input_map, output_map, scope)."""
    from nn_verifier.model.compose import ExprNode, NetPart, compose

    in_tensors = [td for n in spec.nets for td in n.inputs]
    out_tensors = [td for n in spec.nets for td in n.outputs]
    keys: list[Key] = [(td.name, i) for td in in_tensors for i in range(td.size)]
    is_in = {td.name for td in in_tensors}
    y_off: dict[str, int] = {}
    off = 0
    for td in out_tensors:
        y_off[td.name] = off
        off += td.size
    n_y = off

    formulas = [_norm(spec, a) for a in spec.asserts]
    top = [c for f in formulas for c in _conjuncts(f)]
    parent: dict[Key, Key] = {k: k for k in keys}
    order = {k: i for i, k in enumerate(keys)}

    def find(k: Key) -> Key:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def kinds(p: Poly) -> set[str]:
        return {"X" if v[0] in is_in else "Y" for m in p for v in m}

    def degree(p: Poly) -> int:
        return max((len(m) for m in p), default=0)

    bounds: list[tuple[Key, str, float]] = []  # (좌표, "lo"|"hi", 값) — 치환 전 좌표
    residual = []
    n_subst = 0
    for c in top:
        if c[0] == "atom":
            op, p = c[1], c[2]
            lin_vars = [m[0] for m in p if len(m) == 1]
            if kinds(p) == {"X"} and degree(p) == 1:
                k = p.get((), 0.0)
                if len(lin_vars) == 1:  # a·x + k (op) 0
                    v = lin_vars[0]
                    a = p[(v,)]
                    val = -k / a
                    if op == "==":
                        bounds += [(v, "lo", val), (v, "hi", val)]
                    else:
                        upper = (op == "<=") == (a > 0)
                        bounds.append((v, "hi" if upper else "lo", val))
                    continue
                if op == "==" and len(lin_vars) == 2 and k == 0.0 and p[(lin_vars[0],)] == -p[(lin_vars[1],)]:
                    a, b = find(lin_vars[0]), find(lin_vars[1])
                    if a != b:
                        if order[b] < order[a]:
                            a, b = b, a
                        parent[b] = a
                        n_subst += 1
                    continue
        residual.append(c)

    reps = [k for k in keys if find(k) == k]
    rep_idx = {k: i for i, k in enumerate(reps)}
    n_in = len(reps)
    lo, hi = np.full(n_in, -np.inf), np.full(n_in, np.inf)
    for k, side, val in bounds:
        i = rep_idx[find(k)]
        if side == "lo":
            lo[i] = max(lo[i], val)
        else:
            hi[i] = min(hi[i], val)

    def coord(v: Key) -> tuple[str, int]:
        if v[0] in is_in:
            return "X", rep_idx[find(v)]
        return "Y", y_off[v[0]] + v[1]

    def mapped(p: Poly) -> dict[tuple, float]:
        out: dict[tuple, float] = {}
        for m, c in p.items():
            mm = tuple(sorted(coord(v) for v in m))
            out[mm] = out.get(mm, 0.0) + c
        return {m: c for m, c in out.items() if c != 0.0}

    # 함의 상계(한 번): 최상위 원자 a·u + b·w + k ≤ 0(입력 두 좌표, 선형)에서 u의 빠진 쪽 경계
    implied = 0
    for c in residual:
        if c[0] != "atom" or c[1] == "==":
            continue
        p = mapped(c[2])
        if degree(p) != 1 or any(v[0] != "X" for m in p for v in m):
            continue
        lv = [m[0] for m in p if len(m) == 1]
        if len(lv) != 2:
            continue
        s = 1.0 if c[1] == "<=" else -1.0  # s·p ≤ 0
        k0 = s * p.get((), 0.0)
        for u, w in (lv, lv[::-1]):
            a, b = s * p[(u,)], s * p[(w,)]
            iu, iw = u[1], w[1]
            if not (np.isfinite(lo[iw]) and np.isfinite(hi[iw])):
                continue
            ext = [(-b * t - k0) / a for t in (lo[iw], hi[iw])]  # a·u ≤ −b·w − k0
            if a > 0 and not np.isfinite(hi[iu]):
                hi[iu] = max(ext)
                implied += 1
            elif a < 0 and not np.isfinite(lo[iu]):
                lo[iu] = min(ext)
                implied += 1

    def x_single(p: dict[tuple, float]) -> bool:  # mapped 원자가 입력 한 좌표의 선형 꼴 a·x_i + k
        vs = [m for m in p if m]
        return len(vs) == 1 and len(vs[0]) == 1 and vs[0][0][0] == "X"

    def leaf_atoms(f):
        if f[0] in ("and", "or"):
            for s in f[1]:
                yield from leaf_atoms(s)
        else:
            yield f

    # 20-2 규칙 3(DIRECT_RULE 3): 망 1개 · 치환 0이고 남은 원자가 전부 "출력만의 선형" 또는 "입력 한 좌표의 선형"이면, `or`·`and` 안의 입력
    # 원자를 식 노드로 보내지 않고 1.0 입력 원자 `(<= X_i c)`/`(>= X_i c)`로 그대로 쓴다(직접 경로에서 X_i = 원 망 입력의 평탄 좌표). 상자가
    # 여러 개인 명세(acasxu prop_6: 최상위 or의 항마다 입력 범위)가 1.0 파서처럼 case 여러 개가 된다. 입력 원자가 `or` 안에 없으면 종전과 같다.
    n_or_x = 0
    if len(spec.nets) == 1 and n_subst == 0:
        ok = True
        for c in residual:
            for a in leaf_atoms(c):
                p = mapped(a[2])
                if not p or set(p) == {()}:
                    continue  # 상수 원자 — emit이 종전대로 UnsupportedSpec
                if x_single(p):
                    n_or_x += 1
                elif not (degree(p) == 1 and all(m[0][0] == "Y" for m in p if m)):
                    ok = False
        if not ok:
            n_or_x = 0
    direct_x = n_or_x > 0
    missing = np.flatnonzero(~np.isfinite(lo) | ~np.isfinite(hi))
    if missing.size and not direct_x:  # 규칙 3: 최상위 범위가 빠진 좌표는 아래에서 1.0 파서(_cases)로 항마다 범위가 있는지 확인
        raise UnsupportedSpec(f"input bounds missing for {missing.size} composite coordinates (first {reps[missing[0]]})")
    if np.any(lo > hi):
        raise UnsupportedSpec("empty input box (lo > hi)")

    exprs: list = []
    expr_key: dict = {}
    has_mul = False
    n_lin_x = 0

    def factor(cd: tuple[str, int]) -> ExprNode:
        return ExprNode("lin", w_x={cd[1]: 1.0}) if cd[0] == "X" else ExprNode("lin", w_y={cd[1]: 1.0})

    def expr_out(p: dict[tuple, float]) -> int:
        nonlocal has_mul, n_lin_x
        kk = tuple(sorted(p.items()))
        if kk in expr_key:
            return expr_key[kk]
        lin = ExprNode("lin", c=p.get((), 0.0))
        terms = []
        for m, cf in p.items():
            if len(m) == 1:
                (lin.w_x if m[0][0] == "X" else lin.w_y)[m[0][1]] = cf
            elif len(m) >= 2:
                prod = ExprNode("mul", args=[factor(v) for v in m])
                terms.append(prod if cf == 1.0 else ExprNode("scale", k=cf, args=[prod]))
                has_mul = True
        if degree(p) == 1:
            n_lin_x += 1
        node = ExprNode("add", args=[lin] + terms) if terms else lin
        exprs.append(node)
        expr_key[kk] = n_y + len(exprs) - 1
        return expr_key[kk]

    def emit(f) -> str:
        if f[0] in ("and", "or"):
            subs = [emit(s) for s in f[1]]
            return subs[0] if len(subs) == 1 else f"({f[0]} " + " ".join(subs) + ")"
        op, p = f[1], mapped(f[2])
        if not p or set(p) == {()}:
            raise UnsupportedSpec(f"atom without variables (constant {p.get((), 0.0)})")
        if op == "==":
            return "(and " + emit(("atom", "<=", f[2])) + " " + emit(("atom", ">=", f[2])) + ")"
        if degree(p) == 1 and all(m[0][0] == "Y" for m in p if m):
            coef = {m[0][1]: c for m, c in p.items() if m}
            if op == ">=":  # p ≥ 0 ⇔ −p ≤ 0
                return _row_text({j: -a for j, a in coef.items()}, -p.get((), 0.0), "<=")
            return _row_text(coef, p.get((), 0.0), "<=")
        if direct_x and x_single(p):  # 규칙 3: a·x_i + k (op) 0 → x_i (op′) −k/a(최상위 상자와 같은 식, 직접 경로라 + 0.0)
            ((m, a),) = [(m, c) for m, c in p.items() if m]
            upper = (op == "<=") == (a > 0)
            return f"({'<=' if upper else '>='} X_{m[0][1]} {_num(-p.get((), 0.0) / a + 0.0)})"
        j = expr_out(p)
        return f"({op} Y_{j} 0.0)"

    body = [emit(c) for c in residual]
    if not body:
        raise UnsupportedSpec("no output constraint")
    n_out = n_y + len(exprs)
    # 20-2 방안 A: 망 1개 · 치환 0 · 식 노드 0이면 합성하지 않는다(위 선언 검사로 입력 1·출력 1·float32/real은 이미 보장).
    # 이때 reps = keys(선언 순서 = 원 망 입력의 행 우선 평탄 순서), Y_j = 원 망 출력의 평탄 좌표 j라서 v1_text가 원 ONNX에 그대로 맞는다.
    direct = len(spec.nets) == 1 and n_subst == 0 and not exprs
    if direct:
        # 경계 −0.0 → 0.0: 1.0 명세를 읽은 상자와 부호 비트까지 같게(확인 A — traffic_signs 반례 좌표). 합성 경로의 텍스트는 종전 그대로 둔다.
        lo, hi = lo + 0.0, hi + 0.0
    lines = ["; lowered from VNN-LIB 2.0 by nn_verifier.spec.vnnlib2 (" + LOWER_VERSION + ")"]
    lines += [f"(declare-const X_{i} Real)" for i in range(n_in)]
    lines += [f"(declare-const Y_{j} Real)" for j in range(n_out)]
    for i in range(n_in):
        if direct_x:  # 규칙 3: 최상위에 없는 쪽 경계 줄은 쓰지 않는다(범위는 `or` 항 안에서)
            lines += [f"(assert (>= X_{i} {_num(lo[i])}))"] if np.isfinite(lo[i]) else []
            lines += [f"(assert (<= X_{i} {_num(hi[i])}))"] if np.isfinite(hi[i]) else []
        else:
            lines += [f"(assert (>= X_{i} {_num(lo[i])}))", f"(assert (<= X_{i} {_num(hi[i])}))"]
    lines += [f"(assert {b})" for b in body]
    v1_text = "\n".join(lines) + "\n"
    if direct_x and missing.size:  # 규칙 3: 1.0 파서가 받아들이는지로 판정 — 항에 범위가 빠지면 UnsupportedSpec이 그대로 올라간다
        from nn_verifier.spec.vnnlib import _cases

        _cases(v1_text, n_in, n_out)

    input_map = [
        {"name": td.name, "net": td.net, "shape": td.shape, "idx": [rep_idx[find((td.name, i))] for i in range(td.size)]} for td in in_tensors
    ]
    output_map = [{"name": td.name, "net": td.net, "shape": td.shape, "offset": y_off[td.name]} for td in out_tensors]
    if direct:
        if not (n_in == in_tensors[0].size and n_out == n_y == out_tensors[0].size and implied == 0):
            raise UnsupportedSpec("direct path invariant broken (coordinate count)")  # 도달하지 않아야 함 — 도달하면 error
        _check_direct(spec.nets[0], models[spec.nets[0].name])
        model = None
    else:
        parts = []
        for n in spec.nets:
            td_in, td_out = n.inputs[0], n.outputs[0]
            parts.append(NetPart(n.name, models[n.name], [rep_idx[find((td_in.name, i))] for i in range(td_in.size)], td_in.shape, td_out.size))
        model = compose(parts, n_in, exprs)
    fixed = int(np.sum(lo == hi))
    scope = {
        "nets": [n.name for n in spec.nets],
        "relations": {n.name: n.relations for n in spec.nets},
        "n_in": n_in,
        "n_out": n_out,
        "n_net_outputs": n_y,
        "substituted": n_subst,
        "fixed": fixed,
        "implied_bounds": implied,
        "passthrough": 0,
        "extra_outputs": len(exprs),
        "linear_expr_outputs": n_lin_x,
        "has_mul": has_mul,
        "lower_version": LOWER_VERSION,
    }
    if direct:  # 직접 경로일 때만 키(합성 경로의 scope는 종전과 같은 키·값)
        scope["direct"] = True
        if direct_x:  # 규칙 3을 쓴 명세만(그 밖의 scope는 종전과 같은 키)
            scope["or_input_atoms"] = n_or_x
    return model, v1_text, input_map, output_map, scope


# ---------------------------------------------------------------- 엄격 재검사(20-4)

_INT_LEX = re.compile(r"^[+-]?\d+$")
_CMP = ("<=", ">=", "<", ">", "==", "!=")
_ORT_DTYPES = {"tensor(float)": np.float32, "tensor(double)": np.float64}


class StrictEvaluator:
    """원 2.0 assert 식을 반례 점에서 글자 그대로 평가(HANDOFF-20 20-4; 의미론 = 공식 counterexamples_v2._eval_boolean, 허용오차 0).

    호출 ev(x32, y) → bool: x32는 엔진 입력 좌표(Lowered.input_map의 idx 순서)의 float32 반례, y는 recheck의 onnxruntime 출력.
    reuse_y(직접 경로 scope["direct"], 망 1개)이고 y가 원 망 출력 크기면 그 y를 그대로 쓰고(recheck가 같은 바이트·같은 입력으로 실행), 아니면
    원 망을 망마다 onnxruntime으로 실행한다(세션은 result.ort_session 캐시). 모든 최상위 assert가 참일 때만 True.
    건전성: result.recheck 통과 뒤 추가 조건으로만 쓰므로 반례를 줄이기만 한다(verified에는 닿지 않음). 입력 원자도 글자 그대로라
    `--cex-input legacy`(상자 밖 1e-6 상대 허용)와 함께 쓰면 상자 밖 점이 기각될 수 있다 — strict와 함께 쓰는 옵션. 치환된 `X_f == X_g`는
    input_map이 같은 좌표를 가리키므로 정확히 성립한다. 하지 않는 것: `!=`의 `(<) ∨ (>)` 환원 · 엄격 행의 여유 δ(H-21).
    지원 밖 식(나눗셈 · 모르는 연산자 · 선언 안 된 변수 · 범위 밖 색인)은 만들 때 UnsupportedSpec(조용히 참·거짓을 내지 않음).
    evals·rejected: 호출 수·False 수(holds 직접 호출은 세지 않음)."""

    def __init__(self, vnnlib_path: str | Path, lowered: Lowered, nets: dict[str, tuple[bytes, str]] | None = None, reuse_y: bool = False):
        from nn_verifier.result import ort_session

        spec = _Spec(read_text(vnnlib_path))
        self._shapes = {n: list(td.shape) for n, td in spec.tensors.items()}
        self._tree = [self._compile(spec, a) for a in spec.asserts]
        self._inputs = [(im["name"], np.asarray(im["idx"], dtype=np.int64), list(im["shape"])) for im in lowered.input_map]
        if {im["name"] for im in lowered.input_map} | {om["name"] for om in lowered.output_map} != set(spec.tensors):
            raise UnsupportedSpec("strict recheck: lowered maps do not match the 2.0 declarations")
        if nets is None:
            from nn_verifier.model.graph import _read_model

            nets = {}
            for n in lowered.scope["nets"]:
                p = lowered.net_paths.get(n)
                if p is None:
                    raise UnsupportedSpec(f"strict recheck: no ONNX path for network {n}")
                raw = _read_model(p)[1]
                nets[n] = (raw, "v2net-" + hashlib.sha256(raw).hexdigest())
        self._nets = []  # (망, 입력 텐서 이름, 출력 텐서 이름, 출력 크기, (바이트, 세션 키))
        for spec_net in spec.nets:
            if spec_net.name not in nets:
                raise UnsupportedSpec(f"strict recheck: no ONNX bytes for network {spec_net.name}")
            sess = ort_session(*nets[spec_net.name])
            n_i, n_o = len(sess.get_inputs()), len(sess.get_outputs())
            if n_i != 1 or n_o != 1:  # 공식 검사기도 선언 수 ≠ ONNX 수면 UNSUPPORTED
                raise UnsupportedSpec(f"strict recheck: network {spec_net.name} has {n_i} inputs / {n_o} outputs")
            if sess.get_inputs()[0].type not in _ORT_DTYPES:
                raise UnsupportedSpec(f"strict recheck: ONNX input type {sess.get_inputs()[0].type} of {spec_net.name}")
            td_in, td_out = spec_net.inputs[0], spec_net.outputs[0]
            self._nets.append((spec_net.name, td_in.name, td_out.name, td_out.size, nets[spec_net.name]))
        self.reuse_y = bool(reuse_y) and len(self._nets) == 1
        self.evals = 0
        self.rejected = 0

    # ---- 식 → 내부 트리(만들 때 한 번 검사)
    def _compile(self, spec: _Spec, e):
        if not isinstance(e, list) or not e:
            raise UnsupportedSpec(f"strict recheck: not a formula: {e!r}")
        op = e[0]
        if op in ("and", "or"):
            return (op, [self._compile(spec, a) for a in e[1:]])
        if op in _CMP:
            if len(e) != 3:
                raise UnsupportedSpec(f"strict recheck: comparison with {len(e) - 1} arguments")
            return ("cmp", op, self._arith(spec, e[1]), self._arith(spec, e[2]))
        raise UnsupportedSpec(f"strict recheck: unsupported connective {op!r}")

    def _arith(self, spec: _Spec, e):
        if isinstance(e, str):
            m = _INDEXED.match(e)
            if m:
                td = spec.tensors.get(m.group(1))
                if td is None:
                    raise UnsupportedSpec(f"strict recheck: undeclared variable {m.group(1)!r}")
                idx = [int(i) for i in m.group(2).split(",") if i]
                _flat_index(idx, td.shape)  # 범위 검사(UnsupportedSpec)
                return ("var", td.name, tuple(idx))
            if e in spec.tensors and spec.tensors[e].size == 1:
                return ("var", e, (0,) * len(spec.tensors[e].shape))
            try:
                v = int(e) if _INT_LEX.match(e) else float(e)  # 상수는 Python 수(공식 검사기의 Int·Float 값)
            except ValueError as ex:
                raise UnsupportedSpec(f"strict recheck: unknown symbol {e!r}") from ex
            return ("const", v)
        if not e:
            raise UnsupportedSpec("strict recheck: empty expression")
        op, args = e[0], e[1:]
        if op == "+" and args:
            return ("add", [self._arith(spec, a) for a in args])
        if op == "-" and len(args) == 1:
            return ("neg", self._arith(spec, args[0]))
        if op == "-" and len(args) >= 2:
            return ("sub", self._arith(spec, args[0]), [self._arith(spec, a) for a in args[1:]])
        if op == "*" and args:
            return ("mul", [self._arith(spec, a) for a in args])
        raise UnsupportedSpec(f"strict recheck: unsupported operator {op!r} (division is not in the official checker either)")

    # ---- 평가
    def _val(self, t, env: dict):
        k = t[0]
        if k == "var":
            return env[t[1]][t[2]]
        if k == "const":
            return t[1]
        if k == "neg":
            return -self._val(t[1], env)
        if k == "add":
            return sum(self._val(a, env) for a in t[1])
        if k == "sub":
            return self._val(t[1], env) - sum(self._val(a, env) for a in t[2])
        return math.prod(self._val(a, env) for a in t[1])  # "mul"

    def _holds(self, t, env: dict) -> bool:
        if t[0] == "and":
            return all(self._holds(a, env) for a in t[1])
        if t[0] == "or":
            return any(self._holds(a, env) for a in t[1])
        op, lhs, rhs = t[1], self._val(t[2], env), self._val(t[3], env)
        if op == "<":
            return bool(lhs < rhs)
        if op == ">":
            return bool(lhs > rhs)
        if op == "<=":
            return bool(lhs <= rhs)
        if op == ">=":
            return bool(lhs >= rhs)
        if op == "==":
            return bool(abs(lhs - rhs) <= 0.0)  # 차의 꼴 그대로(NaN·inf에서 lhs == rhs와 다르다)
        return bool(abs(lhs - rhs) > 0.0)  # "!="

    def tensors(self, x32, y=None) -> dict[str, np.ndarray]:
        """평가에 쓰는 값: 입력 텐서(선언 모양, ONNX 입력 자료형) + 망 출력 텐서(선언 모양, onnxruntime 출력 자료형)."""
        from nn_verifier.result import ort_session

        x32 = np.asarray(x32, dtype=np.float32).ravel()
        env: dict[str, np.ndarray] = {name: x32[idx].reshape(shape) for name, idx, shape in self._inputs}
        for net, in_name, out_name, n_out, (raw, key) in self._nets:
            sess = ort_session(raw, key)
            si = sess.get_inputs()[0]
            env[in_name] = env[in_name].astype(_ORT_DTYPES[si.type], copy=False)
            if self.reuse_y and y is not None and np.asarray(y).size == n_out:
                out = np.asarray(y, dtype=np.float32)
            else:
                v = env[in_name]
                dims = list(si.shape)
                if not (len(dims) == v.ndim and all(not isinstance(d, int) or d <= 0 or d == s for d, s in zip(dims, v.shape))):
                    if not all(isinstance(d, int) and d > 0 for d in dims) or int(np.prod(dims)) != v.size:
                        raise UnsupportedSpec(f"strict recheck: cannot reshape {in_name}{list(v.shape)} to ONNX input {dims}")
                    v = v.reshape(dims)
                out = np.asarray(sess.run(None, {si.name: v})[0])
            if out.size != n_out:
                raise UnsupportedSpec(f"strict recheck: network {net} output has {out.size} elements, {out_name} declares {n_out}")
            env[out_name] = out.reshape(self._shapes[out_name])
        return env

    def holds(self, x32, y=None) -> bool:
        """모든 최상위 assert가 참인가(세지 않음)."""
        env = self.tensors(x32, y)
        return all(self._holds(t, env) for t in self._tree)

    def __call__(self, x32, y=None) -> bool:
        ok = self.holds(x32, y)
        self.evals += 1
        self.rejected += not ok
        return ok
