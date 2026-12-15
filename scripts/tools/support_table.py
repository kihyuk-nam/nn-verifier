"""VNN-COMP 2026 벤치마크 지원 판별 표(순서 9f (1), 검증 실행 없음): 적재·지원 검사·VNN-LIB 파싱만 — prepare_instance.sh(run.py --prepare-only)와
같은 단계(load_graph → 지원 행렬(ibp·crown) → VNN-LIB 사례 분해 _cases)를 벤치마크마다 고유 onnx·고유 (onnx, vnnlib) 쌍에 한 번씩.

보장하는 것: 추상화·검증은 실행하지 않는다(load_graph의 영입력 모양 추론 순전파 1회만). 벤치마크 하나 = 워커 서브프로세스 하나
  (`--worker`, 결과는 임시 JSON 파일로 부모에 전달)이고 `--per-bench-timeout`(기본 600 s)을 넘으면 부모가 워커 프로세스 트리를
  죽이고(Windows taskkill /T — venv python.exe는 실제 인터프리터를 자식으로 띄우는 런처)
  그 행을 status=`timeout(적재 >T s)`(마지막 단계가 vnnlib이면 `timeout(vnnlib 파싱 >T s)`)·participable=`미판정(시간 상한)`·
  timeout_stage=마지막 단계로 적는다. 워커 안에서는 onnx 하나(`--per-onnx-timeout`, 기본 300 s)·vnnlib 하나(`--per-vnnlib-timeout`,
  기본 300 s)를 감시 스레드가 재고, 넘으면 그때까지의 부분 결과를 JSON으로 쓰고 워커가 스스로 끝난다(status=`timeout(onnx 적재 >T s: 파일)`).
  onnx마다 적재 시작·끝 시각을, 1 MB 넘는 vnnlib마다 파싱 시작·끝 시각을 `--log`(기본 results/logs/support_table_9f.log)에 남긴다
  — 어느 파일에서 멈췄는지 로그 끝줄로 안다. CSV(`--out`)는 벤치마크 하나가 끝날 때마다 통째로 다시 쓴다(중간에 죽어도 끝난 행은 남음).
  load_graph가 실패해도 onnx.load 원시 op_type 중 RAW_OK 밖을 `이름(raw)`로 unsupported_ops에 세고 입출력 차원은 onnx 선언에서 읽는다;
  load_graph는 됐지만 모양 추론이 미지원 op에서 멈춰 출력 모양이 없으면 출력 차원은 onnx 선언에서 읽는다.
  instances.csv는 `1.0/`을 쓰고, `2.0/`만 있으면 2.0을 쓴다(16e-5): 2.0 vnnlib(sniff_v2)은 vnnlib2.lower(vnnlib, onnx 칸)로 1.0 텍스트 +
  합성 ONNX로 환원한 뒤 합성 그래프(load_graph)의 차원으로 1.0 파서(_cases)를 시험한다(성공 = vnnlib_ok). 다중 망 칸 `[('f', …), …]`의
  각 onnx는 onnx 열에서 따로 적재·검사하고, 2.0 인스턴스의 지원 여부는 합성 그래프의 op 검사(Mul2 등)가 정한다
  (합성에 미지원 op가 있으면 그 쌍의 망을 onnx_supported에서 뺀다). 환원 실패 사유는 vnnlib_fail_reasons에 남는다.
  --big-mb(기본 100 MB, 압축 푼 크기 — .gz는 ISIZE 꼬리)를 넘는 onnx는 load_graph 없이 원시 op_type만 센다(열 onnx_ops_only).
보장하지 않는 것: "참가 가능"은 적재·파싱 통과일 뿐 판정 능력·시간 안 완료를 뜻하지 않는다; `미판정(시간 상한)` 행의 지원 여부·사유는
  그때까지 본 파일만의 부분 정보다(`onnx_checked`·`vnnlib_checked` 열); 원시 op_type 기준 행(`(raw)`)은 정규화 세부 조건(Conv group·Pad 모드·
  동적 Reshape 등)을 보지 않은 추정; 감시 스레드는 GIL을 오래 쥔 C 호출(큰 정규식 등) 중에는 늦게 깨어날 수 있다(그때는 벤치마크 상한이 받침);
  git 밖(setup.sh의 sciebo large_models) 파일은 "파일 없음".

사용법(PYTHONPATH=src, OMP_NUM_THREADS=2 권장; 저장소 루트에서):
  python scripts/tools/support_table.py --out results/support_table_9f_v2.csv            # 29개(test 제외) 처음부터, 상한 600/300/300 s
  python scripts/tools/support_table.py --out results/support_table_9f_v2.csv --resume   # 이어 하기: CSV에 이미 있는 벤치마크는 건너뜀
  python scripts/tools/support_table.py --out results/support_table_9f_v2.csv --resume --retry-timeouts   # timeout 행만 다시
  python scripts/tools/support_table.py --only cersyve sat_relu --out results/support_table_9f_v2.csv     # 일부만 다시 돌려 기존 표에 병합
  python scripts/tools/support_table.py --only test --per-bench-timeout 60 --out <스크래치>/st_test.csv   # 동작 확인(test는 --only로만)
  --only 또는 --resume이면 --out의 기존 행에 병합하고, 둘 다 없으면 --out을 새로 쓴다. 로그는 --log에 덧붙인다.
"""

from __future__ import annotations

import argparse
import csv
import gc
import gzip
import json
import os
import posixpath
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

BENCH = ROOT / "benchmarks" / "_vnncomp2026" / "benchmarks"
SIZE_CSV = ROOT / "results" / "benchmarks_2026_size.csv"
OUT = ROOT / "results" / "support_table_9f.csv"
LOG = ROOT / "results" / "logs" / "support_table_9f.log"
UNDECIDED = "미판정(시간 상한)"
DIM_UNKNOWN_REASON = "망 차원 모름(적재 실패) — S-식만 시험"  # 망 파일이 없어 차원을 모르는 vnnlib(H-14 14-3: 참가를 막지 않음)
VNN_LOG_MB = 1.0  # 이보다 큰 vnnlib만 파싱 시작·끝을 로그에 남긴다(작은 파일 수백 개는 요약만)
# 원시 op_type 중 graph.py가 지원 op로 정규화하거나 상수 접기·별칭으로 없애는 것(ops_only·적재 실패 추정용)
RAW_OK = {
    "Gemm",
    "MatMul",
    "Conv",
    "Relu",
    "Flatten",
    "Reshape",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "AveragePool",
    "GlobalAveragePool",
    "Pad",
    "Constant",
    "Identity",
    "Dropout",
    # HANDOFF-19 19-0 (#18-6 잔일): 100 MB를 넘는 망(challenging·vggnet16)이 ops_only 경로에서 BatchNormalization(앞 층에 접힘)·
    # MaxPool(H-18 ReLU 재작성)을 "미지원(raw)"으로 찍던 것 — 둘 다 적재 시 정규화되는 op라 허용 목록에 둔다(LeakyRelu도 같은 이유).
    "BatchNormalization",
    "MaxPool",
    "LeakyRelu",
}
FIELDS = [
    "benchmark",
    "track",
    "git_MB",
    "over_1GB",
    "status",
    "timeout_stage",
    "downloaded",
    "versions",
    "vnnlib_used",
    "instances",
    "unique_onnx",
    "unique_vnnlib",
    "unique_pairs",
    "multi_network",
    "timeout_sum_s",
    "timeout_sum_h",
    "onnx_present",
    "onnx_checked",
    "onnx_loaded",
    "onnx_ops_only",
    "onnx_fail",
    "onnx_supported",
    "onnx_max_MB",
    "load_time_s",
    "unsupported_ops",
    "onnx_errors",
    "vnnlib_checked",
    "vnnlib_ok",
    "vnnlib_fail",
    "vnnlib_multi_box",
    "vnnlib_max_MB",
    "parse_time_s",
    "vnnlib_fail_reasons",
    "participable",
    "skip_reasons",
    "worker_rc",
    "probe_wall_s",
    "started",
]


def _now() -> str:
    return time.strftime("%H:%M:%S")


def _log(path: Path, msg: str) -> None:
    line = f"[{_now()}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _unc_size(p: Path) -> int:
    if p.suffix != ".gz":
        return p.stat().st_size
    with open(p, "rb") as f:
        f.seek(-4, os.SEEK_END)
        isize = struct.unpack("<I", f.read(4))[0]
    return max(isize, p.stat().st_size)  # ISIZE는 2^32 나머지 — 4 GB 넘는 망은 없음(조사표)


def _find(base: Path, rel: str) -> Path | None:
    p = base / posixpath.normpath(rel.strip())
    for c in (p, p.with_name(p.name + ".gz")):
        if c.is_file():
            return c
    return None


def _net_paths(field: str) -> list[str]:
    from nn_verifier.io.vnncomp import parse_network_field  # 16e-5: 다중 망 칸 규칙을 vnncomp와 하나로

    try:
        return [p for _, p in parse_network_field(field)]
    except Exception:  # noqa: BLE001 — 형식 오류 칸은 통째로 경로 취급(종전 동작)
        return [field]


def _io_dims(model) -> tuple[int, int]:
    inits = {t.name for t in model.graph.initializer}
    inp = [i for i in model.graph.input if i.name not in inits][0]
    dims = lambda vi: int(np.prod([d.dim_value if d.dim_value > 0 else 1 for d in vi.type.tensor_type.shape.dim]))
    return dims(inp), dims(model.graph.output[0])


def _load_onnx(p: Path):
    import onnx

    return onnx.load_from_string(gzip.open(p, "rb").read() if p.suffix == ".gz" else p.read_bytes())


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- 워커(벤치마크 하나)


class _Probe:
    """벤치마크 하나의 탐침. 누산기는 단계(파일 하나)가 끝난 뒤에만 고치므로 감시 스레드가 멈춘 단계 도중에 읽어도 일관적이다."""

    def __init__(self, name: str, big_mb: float, log: Path, result_json: Path, onnx_limit: float, vnn_limit: float):
        self.name, self.big_mb, self.log, self.result_json = name, big_mb, log, result_json
        self.limit = {"onnx": onnx_limit, "vnnlib": vnn_limit}
        self.row: dict = {"benchmark": name}
        self.ver = ""
        self.pairs: list = []
        self.unsup_nodes: Counter = Counter()  # 표시용(forward-only는 `op(forward-only)` 이름으로 함께)
        self.unsup_nets: Counter = Counter()
        self.hard_nets: Counter = Counter()  # H-14 14-3: 참가를 막는 op(forward-only 제외)만
        self.sup_onnx: set = set()  # 16e-5: 단독 검사에서 지원인 onnx
        self.comp_bad_onnx: set = set()  # 16e-5: 미지원 op가 있는 합성 그래프(2.0)에 속한 onnx
        self.raw_fields: dict = {}  # 16e-5: (망 튜플) → instances.csv 원래 칸(vnnlib2.lower 입력)
        self.errors: Counter = Counter()
        self.reasons: Counter = Counter()
        self.c: Counter = Counter()  # missing·loaded·ops_only·fail·supported·onnx_checked·ok·vfail·multi·vnn_checked
        self.t_load = self.t_parse = 0.0
        self.max_mb = self.vnn_max_mb = 0.0
        self.stage: tuple[str, str, float] | None = None  # (종류, 파일, 시작 perf_counter)
        self.lock = threading.Lock()
        self.stage_file = result_json.with_name(result_json.name + ".stage")

    # -- 단계 표시(감시 스레드·부모가 읽음)
    def _enter(self, kind: str, fname: str, extra: str = "", log: bool = True) -> None:
        with self.lock:
            self.stage = (kind, fname, time.perf_counter())
        msg = f"{self.name}: {kind} 시작 {fname}{extra}"
        try:
            self.stage_file.write_text(f"{kind}\t{fname}\t{_now()}", encoding="utf-8")
        except OSError:
            pass
        if log:
            _log(self.log, msg)

    def _leave(self, note: str = "", log: bool = True) -> float:
        with self.lock:
            kind, fname, t0 = self.stage
            self.stage = None
        dt = time.perf_counter() - t0
        if log:
            _log(self.log, f"{self.name}: {kind} 끝   {fname} ({dt:.1f} s{', ' + note if note else ''})")
        return dt

    def _watch(self) -> None:
        while True:
            time.sleep(0.5)
            with self.lock:
                st = self.stage
            if st is None:
                continue
            kind, fname, t0 = st
            lim = self.limit[kind]
            if lim > 0 and time.perf_counter() - t0 > lim:
                what = "onnx 적재" if kind == "onnx" else "vnnlib 파싱"
                status = f"timeout({what} >{lim:g} s: {fname})"
                _log(self.log, f"{self.name}: {status} — 부분 결과를 쓰고 워커 종료")
                try:
                    row = self.finish(status=status, stage=f"{kind} {fname}", elapsed=(kind, time.perf_counter() - t0))
                except Exception as e:  # noqa: BLE001 — 주 스레드와의 경합 등: 최소 행만
                    row = {
                        "benchmark": self.name,
                        "status": status,
                        "participable": UNDECIDED,
                        "skip_reasons": f"시간 상한(부분 결과 요약 실패 {type(e).__name__})",
                    }
                _write_json(self.result_json, row)
                os._exit(3)

    # -- 본 탐침
    def run(self) -> dict:
        import torch

        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
        threading.Thread(target=self._watch, daemon=True).start()
        root = BENCH / self.name
        vers = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name[:1].isdigit())
        self.ver = "1.0" if "1.0" in vers else ("2.0" if "2.0" in vers else "")
        base = root / self.ver if self.ver else root
        self.row.update(downloaded=True, versions=";".join(vers), vnnlib_used=self.ver or "-")
        inst = [r for r in csv.reader(open(base / "instances.csv", newline="", encoding="utf-8")) if len(r) >= 3]
        self.pairs = [(tuple(_net_paths(r[0].strip())), r[1].strip()) for r in inst]
        self.raw_fields = {tuple(_net_paths(r[0].strip())): r[0].strip() for r in inst}
        self.base = base
        onnxs = sorted({o for nets, _ in self.pairs for o in nets})
        vnns = sorted({v for _, v in self.pairs})
        tsum = sum(float(r[2]) for r in inst)
        self.row.update(
            instances=len(inst),
            unique_onnx=len(onnxs),
            unique_vnnlib=len(vnns),
            unique_pairs=len(set(self.pairs)),
            multi_network=any(len(n) > 1 for n, _ in self.pairs),
            timeout_sum_s=round(tsum, 1),
            timeout_sum_h=round(tsum / 3600, 2),
        )
        dims: dict[str, tuple[int, int]] = {}
        for k, o in enumerate(onnxs, 1):
            p = _find(base, o)
            if p is None:
                self.c["missing"] += 1
                self.errors["파일 없음(setup.sh large_models)"] += 1
                self.c["onnx_checked"] += 1
                continue
            mb = _unc_size(p) / 1e6
            self._enter("onnx", p.name, f" ({k}/{len(onnxs)}, {mb:.1f} MB)")
            note = self._probe_onnx(o, p, mb, dims)
            self.t_load += self._leave(note)
            self.max_mb = max(self.max_mb, mb)
            self.c["onnx_checked"] += 1
        self._probe_vnnlib(base, dims)
        return self.finish(status="ok")

    def _raw_ops(self, m) -> dict:
        ops = Counter(n.op_type for n in m.graph.node)
        bad = {k: v for k, v in ops.items() if k not in RAW_OK}
        for k, v in bad.items():
            self.unsup_nodes[f"{k}(raw)"] += v
            self.unsup_nets[f"{k}(raw)"] += 1
            self.hard_nets[f"{k}(raw)"] += 1  # 적재 실패 망의 원시 op도 참가를 막는 사유(14-3 규칙 전과 같음)
        return bad

    def _probe_onnx(self, o: str, p: Path, mb: float, dims: dict) -> str:
        """onnx 하나. 누산기는 끝에서만 고친다(감시 스레드 일관성). 돌려주는 값은 로그 메모."""
        import onnx
        from nn_verifier.model.graph import load_graph
        from nn_verifier.model.support import FORWARD_ONLY_OPS, SUPPORT

        if mb > self.big_mb:  # 연산자 목록만
            try:
                m = _load_onnx(p)
                d = _io_dims(m)
                bad = self._raw_ops(m)
                dims[o] = d
                self.c["ops_only"] += 1
                self.c["supported"] += not bad
                if not bad:
                    self.sup_onnx.add(o)
                return "ops_only"
            except Exception as e:  # noqa: BLE001
                self.c["fail"] += 1
                self.errors[f"onnx.load {type(e).__name__}: {str(e)[:80]}"] += 1
                return f"onnx.load 실패 {type(e).__name__}"
        try:
            g = load_graph(p)
        except Exception as e:  # noqa: BLE001 — 원시 op_type으로 후퇴
            self.c["fail"] += 1
            self.errors[f"load_graph {type(e).__name__}: {str(e)[:100]}"] += 1
            try:
                m = _load_onnx(p)
                dims[o] = _io_dims(m)
                bad = self._raw_ops(m)
                return f"load_graph 실패 {type(e).__name__} → 원시 op {len(bad)}종 밖"
            except Exception as e2:  # noqa: BLE001
                self.errors[f"onnx.load {type(e2).__name__}: {str(e2)[:80]}"] += 1
                return f"load_graph·onnx.load 실패 {type(e).__name__}/{type(e2).__name__}"
        try:
            d = (g.input_dim, int(np.prod(g.output_shape)))
        except KeyError:  # 모양 추론이 미지원 op에서 멈춤 → onnx 선언 모양으로
            d = _io_dims(onnx.load_from_string(g.onnx_bytes))
        bad_ops = Counter(
            g.nodes[n].op for n in g.order if not (SUPPORT.get(("ibp", g.nodes[n].op), False) and SUPPORT.get(("crown", g.nodes[n].op), False))
        )
        dims[o] = d
        self.c["loaded"] += 1
        hard = {k: v for k, v in bad_ops.items() if k not in FORWARD_ONLY_OPS}
        fwd = {k: v for k, v in bad_ops.items() if k in FORWARD_ONLY_OPS}  # H-14 14-3: attack-only 모드로 실행 가능(verified 없음)
        for k, v in hard.items():
            self.unsup_nodes[k] += v
            self.unsup_nets[k] += 1
            self.hard_nets[k] += 1
        for k, v in fwd.items():
            self.unsup_nodes[f"{k}(forward-only)"] += v
            self.unsup_nets[f"{k}(forward-only)"] += 1
        self.c["supported"] += not hard
        if not hard:
            self.sup_onnx.add(o)
        self.c["attack_only"] += bool(fwd) and not hard
        del g
        gc.collect()
        return "지원" if not bad_ops else ("지원(attack-only)" if not hard else f"미지원 {len(hard)}종")

    def _probe_vnnlib(self, base: Path, dims: dict) -> None:
        """고유 (망, vnnlib) 쌍 — 망이 여럿이면 마지막 망의 출력 차원은 모름 → 출력 차원 검사 생략."""
        from nn_verifier.spec.vnnlib import UnsupportedSpec, _cases, parse, read_text
        from nn_verifier.spec.vnnlib2 import sniff_v2

        seen = set()
        for nets, v in self.pairs:
            if (nets, v) in seen:
                continue
            seen.add((nets, v))
            p = _find(base, v)
            if p is None:
                self.c["vfail"] += 1
                self.reasons["vnnlib 파일 없음"] += 1
                self.c["vnn_checked"] += 1
                continue
            mb = _unc_size(p) / 1e6
            big = mb >= VNN_LOG_MB
            self._enter("vnnlib", p.name, f" ({mb:.1f} MB)", log=big)
            d = dims.get(nets[0])
            ok = multi = 0
            reason = None
            text = None
            try:
                if sniff_v2(p):  # 16e-5: 2.0 → 환원 → 합성 그래프 기준 1.0 파서
                    d, text = self._probe_v2(p, nets)
                    cases = _cases(text, *d)
                    ok, multi = 1, int(len(cases) > 1)
                    self.c["v2_ok"] += 1
                elif d is None:
                    text = read_text(p)
                    parse(text)
                    reason = DIM_UNKNOWN_REASON
                else:
                    text = read_text(p)
                    n_in, n_out = d
                    cases = _cases(text, n_in, n_out if len(nets) == 1 else None)
                    ok, multi = 1, int(len(cases) > 1)
            except UnsupportedSpec as e:
                reason = f"{type(e).__name__}: {str(e)[:70]}"
            except Exception as e:  # noqa: BLE001
                reason = f"{type(e).__name__}: {str(e)[:70]}"
            text = None  # 큰 문자열(collins 128 MB)을 다음 파일 전에 놓는다
            slow = time.perf_counter() - self.stage[2] > 2.0
            self.t_parse += self._leave("ok" if ok else "실패", log=big or slow)
            self.vnn_max_mb = max(self.vnn_max_mb, mb)
            self.c["ok"] += ok
            self.c["multi"] += multi
            if reason:
                self.c["vfail"] += 1
                self.reasons[reason] += 1
            self.c["vnn_checked"] += 1

    def _probe_v2(self, p: Path, nets: tuple) -> tuple[tuple[int, int], str]:
        """2.0 쌍 하나: lower → 합성 ONNX load_graph → op 검사(미지원이면 hard_nets·comp_bad_onnx) → (입력, 출력) 차원.
        누산기는 끝에서만 고친다(감시 스레드 일관성)."""
        from nn_verifier.model.graph import load_graph
        from nn_verifier.model.support import FORWARD_ONLY_OPS, SUPPORT
        from nn_verifier.spec.vnnlib2 import lower

        low = lower(p, self.raw_fields[nets], base_dir=self.base)
        g = load_graph(low.composite_onnx_path)
        d = (g.input_dim, int(np.prod(g.output_shape)))
        bad = Counter(
            g.nodes[n].op for n in g.order if not (SUPPORT.get(("ibp", g.nodes[n].op), False) and SUPPORT.get(("crown", g.nodes[n].op), False))
        )
        hard = {k: v for k, v in bad.items() if k not in FORWARD_ONLY_OPS}
        del g
        for k, v in hard.items():
            self.unsup_nodes[f"{k}(합성)"] += v
            self.unsup_nets[f"{k}(합성)"] += 1
            self.hard_nets[f"{k}(합성)"] += 1
        if hard:
            self.comp_bad_onnx.update(nets)
        if len(nets) > 1:
            self.c["v2_multi"] += 1
        return d, low.vnnlib1_text

    def finish(self, status: str, stage: str = "", elapsed: tuple[str, float] | None = None) -> dict:
        """누산기 → 행. status가 ok가 아니면(감시 스레드의 부분 결과) participable = 미판정."""
        c = self.c
        t_load, t_parse = self.t_load, self.t_parse
        if elapsed:
            t_load += elapsed[1] if elapsed[0] == "onnx" else 0.0
            t_parse += elapsed[1] if elapsed[0] == "vnnlib" else 0.0
        row = dict(self.row)
        uo = row.get("unique_onnx", 0)
        row.update(
            status=status,
            timeout_stage=stage,
            onnx_present=uo - c["missing"] if c["onnx_checked"] == uo else "",
            onnx_checked=c["onnx_checked"],
            onnx_loaded=c["loaded"],
            onnx_ops_only=c["ops_only"],
            onnx_fail=c["fail"],
            onnx_supported=c["supported"] - len(self.sup_onnx & self.comp_bad_onnx),
            onnx_max_MB=round(self.max_mb, 1),
            load_time_s=round(t_load, 2),
            unsupported_ops=";".join(
                f"{k}×{self.unsup_nodes[k]}({self.unsup_nets[k]}망)" for k in sorted(self.unsup_nodes, key=lambda k: -self.unsup_nets[k])
            ),
            onnx_errors=";".join(f"{k}×{v}" for k, v in self.errors.items()),
            vnnlib_checked=c["vnn_checked"],
            vnnlib_ok=c["ok"],
            vnnlib_fail=c["vfail"],
            vnnlib_multi_box=c["multi"],
            vnnlib_max_MB=round(self.vnn_max_mb, 1),
            parse_time_s=round(t_parse, 2),
            vnnlib_fail_reasons=";".join(f"{k}×{v}" for k, v in self.reasons.most_common(4)),
        )
        why = []
        notes = []  # H-14 14-3: 참가를 막지 않는 메모(skip_reasons에 함께 적음)
        if self.ver != "1.0":  # 16e-5: 2.0은 환원(16e-1)으로 처리 — 실패는 아래 파싱 실패로 셈
            (notes.append(f"VNN-LIB 2.0 환원 {c['v2_ok']}") if self.ver == "2.0" else why.append("2.0 전용(9-B)"))
        if any(len(n) > 1 for n, _ in self.pairs):
            notes.append(f"다중 망 합성 {c['v2_multi']}")
        if c["missing"]:  # 일부 망만 없으면(cgan small_transformer) 그 인스턴스만 error — 참가는 가능
            (why if c["missing"] >= uo else notes).append(f"onnx 파일 없음 {c['missing']}(large_models)")
        if c["fail"]:
            why.append(f"적재 실패 {c['fail']}")
        if self.hard_nets:
            why.append("미지원 연산(" + ",".join(sorted(self.hard_nets, key=lambda k: -self.hard_nets[k])[:4]) + ")")
        if c["attack_only"]:
            notes.append(f"attack-only 망 {c['attack_only']}(forward 전용 op — verified 없음)")
        n_dim_unknown = self.reasons.get(DIM_UNKNOWN_REASON, 0)  # 없는 망의 vnnlib(차원 모름)은 파싱 실패로 치지 않는다
        if c["vfail"] - n_dim_unknown > 0:
            why.append(f"파싱 실패 {c['vfail'] - n_dim_unknown}")
        elif n_dim_unknown:
            notes.append(f"vnnlib 차원 미확인 {n_dim_unknown}(망 없음)")
        if status == "ok":
            row.update(participable=not why, skip_reasons="; ".join(why + notes))
        else:
            row.update(participable=UNDECIDED, skip_reasons="; ".join([status + " — 부분 정보", *why, *notes]))
        return row


def worker(a: argparse.Namespace) -> None:
    res = Path(a.result_json)
    p = _Probe(a.worker, a.big_mb, Path(a.log), res, a.per_onnx_timeout, a.per_vnnlib_timeout)
    try:
        row = p.run()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        row = {
            "benchmark": a.worker,
            "status": f"error({type(e).__name__})",
            "participable": False,
            "skip_reasons": f"탐침 예외 {type(e).__name__}: {str(e)[:200]}",
        }
    _write_json(res, row)
    sys.stdout.flush()
    os._exit(0)  # 감시 스레드·torch 스레드 정리 기다리지 않음


# ---------------------------------------------------------------- 부모


def _kill_tree(proc: subprocess.Popen) -> None:
    """워커와 그 자식까지 죽인다. Windows venv의 python.exe는 기반 인터프리터를 자식으로 띄우는 런처라(PID 25864의 부모가 런처)
    런처만 TerminateProcess하면 실제 워커가 남을 수 있다 → taskkill /T(프로세스 트리)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _run_one(name: str, size: dict, a: argparse.Namespace, log: Path) -> dict:
    s = size[name]
    r = {
        "benchmark": name,
        "track": s["track"],
        "git_MB": round(int(s["bytes_unique_blobs"]) / 1e6, 1),
        "over_1GB": s["over_1GB"] == "True",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not (BENCH / name).is_dir():
        r.update(status="ok", downloaded=False, participable=False, skip_reasons="크기 미수신(1 GB 초과, 사람과 상의)", probe_wall_s=0.0)
        return r
    tmpd = Path(tempfile.mkdtemp(prefix="st9f_"))
    res = tmpd / f"{name}.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        name,
        "--result-json",
        str(res),
        "--big-mb",
        str(a.big_mb),
        "--per-onnx-timeout",
        str(a.per_onnx_timeout),
        "--per-vnnlib-timeout",
        str(a.per_vnnlib_timeout),
        "--log",
        str(log),
    ]
    _log(log, f"{name}: 워커 시작(상한 {a.per_bench_timeout:g} s, onnx {a.per_onnx_timeout:g} s, vnnlib {a.per_vnnlib_timeout:g} s)")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd)
    try:
        rc: int | None = proc.wait(timeout=a.per_bench_timeout if a.per_bench_timeout > 0 else None)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        rc = None
    r["probe_wall_s"] = round(time.perf_counter() - t0, 1)
    r["worker_rc"] = "killed" if rc is None else rc
    if rc is None:
        stage_f = res.with_name(res.name + ".stage")
        stage = stage_f.read_text(encoding="utf-8").replace("\t", " ") if stage_f.exists() else "워커 기동·instances.csv(단계 기록 없음)"
        what = "vnnlib 파싱" if stage.startswith("vnnlib") else "적재"
        r.update(
            status=f"timeout({what} >{a.per_bench_timeout:g} s)",
            timeout_stage=stage,
            participable=UNDECIDED,
            skip_reasons=f"벤치마크 시간 상한 {a.per_bench_timeout:g} s 초과 — 마지막 단계 {stage}",
        )
        _log(log, f"{name}: 워커 강제 종료(벤치마크 상한 {a.per_bench_timeout:g} s) — 마지막 단계 {stage}")
    elif res.exists():
        r.update({k: v for k, v in json.loads(res.read_text(encoding="utf-8")).items() if k != "benchmark"})
    else:
        r.update(status=f"error(워커 종료 코드 {rc}, 결과 없음)", participable=False, skip_reasons=f"워커 비정상 종료 rc={rc}")
    shutil.rmtree(tmpd, ignore_errors=True)
    return r


def _write_csv(out: Path, rows: dict[str, dict]) -> None:
    keys = list(FIELDS)
    for r in rows.values():
        keys += [k for k in r if k not in keys]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(tmp, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", nargs="*", default=None, help="이 벤치마크만(test 포함 가능); 기존 --out에 병합")
    ap.add_argument("--resume", action="store_true", help="--out에 이미 있는 벤치마크는 건너뛰고 병합")
    ap.add_argument("--retry-timeouts", action="store_true", help="--resume에서 status가 timeout/error인 행은 다시 돌림")
    ap.add_argument("--big-mb", type=float, default=100.0)
    ap.add_argument("--per-bench-timeout", type=float, default=600.0, help="벤치마크(워커) 하나 상한 s; 0이면 없음")
    ap.add_argument("--per-onnx-timeout", type=float, default=300.0, help="워커 안 onnx 하나 적재 상한 s; 0이면 없음")
    ap.add_argument("--per-vnnlib-timeout", type=float, default=300.0, help="워커 안 vnnlib 하나 파싱 상한 s; 0이면 없음")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--log", default=str(LOG))
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--result-json", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        worker(a)
        return
    out, log = Path(a.out), Path(a.log)
    size = {r["benchmark"]: r for r in csv.DictReader(open(SIZE_CSV, encoding="utf-8"))}
    if a.only:
        unknown = sorted(set(a.only) - set(size))
        if unknown:
            print(f"알 수 없는 벤치마크(무시): {unknown}", flush=True)
        names = [n for n in sorted(size) if n in a.only]
    else:
        names = [n for n in sorted(size) if n != "test"]
    rows: dict[str, dict] = {}
    if out.exists() and (a.only or a.resume):
        rows = {r["benchmark"]: r for r in csv.DictReader(open(out, encoding="utf-8"))}
    if a.resume:
        redo = lambda r: a.retry_timeouts and str(r.get("status", "")).startswith(("timeout", "error"))
        skip = [n for n in names if n in rows and not redo(rows[n])]
        names = [n for n in names if n not in skip]
        if skip:
            _log(log, f"--resume: {out.name}에 있는 {len(skip)}개 건너뜀: {skip}")
    _log(log, f"지원 표 시작: {len(names)}개 → {out} (python {sys.executable})")
    t_all = time.perf_counter()
    for n in names:
        r = _run_one(n, size, a, log)
        rows[n] = r
        _write_csv(out, rows)
        _log(
            log,
            f"{n:40s} {r.get('instances', '-')!s:>5} inst  onnx {r.get('unique_onnx', '-')!s:>3} "
            f"(적재 {r.get('onnx_loaded', '-')}, op만 {r.get('onnx_ops_only', '-')}, 실패 {r.get('onnx_fail', '-')}, "
            f"지원 {r.get('onnx_supported', '-')}) vnnlib ok {r.get('vnnlib_ok', '-')}/fail {r.get('vnnlib_fail', '-')}  "
            f"{r['probe_wall_s']} s  [{r.get('status', '-')}] → "
            f"{'참가 가능' if r.get('participable') is True else r.get('participable') if r.get('participable') == UNDECIDED else r.get('skip_reasons')}",
        )
    good = lambda r: str(r.get("participable")) == "True"  # 병합된 행은 문자열
    ok = [k for k in sorted(rows) if good(rows[k])]
    und = [k for k in sorted(rows) if str(rows[k].get("participable")) == UNDECIDED]
    _log(log, f"참가 가능 {len(ok)}/{len(rows)}: {ok}; {UNDECIDED} {len(und)}: {und}")
    _log(
        log,
        f"timeout 합(참가 가능): {sum(float(rows[k].get('timeout_sum_h') or 0) for k in ok):.2f} h; "
        f"이번 실행 {time.perf_counter() - t_all:.0f} s → {out}",
    )


if __name__ == "__main__":
    main()
