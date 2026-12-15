"""정수 격자 flip 탐색(lattice flip search, HANDOFF-15 15-3 T2, `--attack-lattice <frac>[,<k>[,<pix>]]`) — vibecheck `_lattice_flip_search` 꼴.

보장하는 것: 돌려주는 점은 정수 격자 위이고 상자 [lo, hi] 안이다(반올림 뒤 clamp — 상자 lo·hi가 정수일 때만 쓰므로 값이 정확히 정수).
  U는 그 점에서 objective(float32, 배치 순전파)로 계산한 값이다. 마감(deadline)은 배치 평가 사이마다 확인한다(개발 규칙 §4 (2)) —
  넘는 양은 배치 하나(eval_batch점 순전파)의 시간까지. 후보일 뿐이다 — recheck(onnxruntime) 통과 전에는 falsified가 아니다(호출자 몫).
  15-3 보강: 시작점마다 하강이 정체하면 결정적 전체 sweep으로 1화소 국소 최소를 확인하고(sweep에서 개선되면 하강을 잇는다), 한 스텝에서
  서로 다른 화소의 개선 후보 상위 multi개를 함께 적용한 점 1개를 더 평가해 단일 최선보다 좋으면 채택하며, 시작점을 다 쓴 뒤에는 마감까지
  ILS(iterated local search: 전체 최선점에서 perturb화소를 무작위 정수로 바꾼 뒤 재하강)를 돈다 — stop은 "found" 또는 "time"뿐.
보장하지 않는 것: 반례를 찾는다는 것(greedy 하강 + 무작위 섭동) · 기울기 사용(쓰지 않음 — 화소 순서는 결정적 순환 뒤 무작위).
  배치 순전파와 1점 순전파의 float32 반올림 차이(같은 점의 U가 마지막 자리에서 다를 수 있음). ILS 1회는 국소 최소에서 전체 sweep(⌈n/pix⌉ 묶음)
  비용이 들어 큰 입력에서는 회차가 적다.

Basis
  Literature: none beyond the reference code below (greedy local search on an integer lattice).
  Our variant: greedy one-pixel flips (±1, lo, hi) from the top-k start points. A full sweep confirms a local minimum.
    Multi-pixel moves and iterated local search (ILS) run until the deadline.
  Reference code: vibecheck (_lattice_flip_search) — idea only, no code copied.
  History: 순서 15-3 (HANDOFF-15 T2).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

LATTICE_DEFAULT = (0.5, 4, 192)  # (frac, k, pix) — vibecheck: 예산 0.5 ×, 상위 4 시작점, 192화소씩


@dataclass(frozen=True)
class LatticeConfig:
    frac: float = 0.5  # 시간 예산 중 격자 탐색 몫(경사 재시작 마감 = t0 + (1 − frac) × time_s)
    k: int = 4  # 시작점 수(경사 재시작·표본 최선점 중 U가 작은 순서로 k개)
    pix: int = 192  # 한 스텝에 시험하는 화소 수(차원 ≤ pix이면 전부)
    stall: int = 6  # 연속 무개선 스텝이 이만큼이면 결정적 전체 sweep(국소 최소 확인)
    rand_after: int = 2  # 연속 무개선이 이만큼 이상이면 화소를 무작위로 고른다(그 전에는 결정적 순환)
    multi: int = 8  # 다화소 채택: 서로 다른 화소의 개선 후보 상위 multi개를 함께 적용한 점 1개 추가 평가(< 2면 끔)
    perturb: int = 8  # ILS 섭동 화소 수(전체 최선점에서 무작위 화소를 [lo, hi] 무작위 정수로)


def parse_lattice(spec: str | None) -> LatticeConfig | None:
    """'<frac>[,<k>[,<pix>]]' → LatticeConfig; None·''·'off'·'none' → None. frac ∈ (0, 1), k ≥ 1, pix ≥ 1. 틀리면 ValueError."""
    if spec is None:
        return None
    s = str(spec).strip()
    if s.lower() in ("", "off", "none"):
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) > 3:
        raise ValueError(f"--attack-lattice: expected '<frac>[,<k>[,<pix>]]', got {spec!r}")
    try:
        frac = float(parts[0])
        k = int(parts[1]) if len(parts) > 1 else LATTICE_DEFAULT[1]
        pix = int(parts[2]) if len(parts) > 2 else LATTICE_DEFAULT[2]
    except ValueError:
        raise ValueError(f"--attack-lattice: expected '<frac>[,<k>[,<pix>]]', got {spec!r}") from None
    if not 0 < frac < 1 or k < 1 or pix < 1:
        raise ValueError(f"--attack-lattice: need 0 < frac < 1, k >= 1, pix >= 1, got {spec!r}")
    return LatticeConfig(frac=frac, k=k, pix=pix)


def lattice_spec(cfg: LatticeConfig) -> str:
    """정규 문자열(scope 기록·cfg 열): 'frac,k,pix'(예 '0.5,4,192') — 생략 없이 전부."""
    return f"{cfg.frac:g},{cfg.k},{cfg.pix}"


def lattice_ok(lo: torch.Tensor, hi: torch.Tensor) -> bool:
    """격자 탐색 조건(vibecheck attack.py:242~244): lo·hi 전부 정수값 그리고 최대 폭 ≥ 2."""
    if lo.numel() == 0:
        return False
    return bool(torch.equal(lo, lo.round()) and torch.equal(hi, hi.round()) and float((hi - lo).max()) >= 2)


def _neighbors(x: torch.Tensor, idx: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """화소 idx마다 후보 값 {x−1, x+1, lo, hi}(clamp, 현재 값과 같은 것·중복 제거) → (화소 번호 (M,), 새 값 (M,))."""
    v = x[idx]
    l, h = lo[idx], hi[idx]
    vals = torch.stack([torch.maximum(v - 1, l), torch.minimum(v + 1, h), l, h], dim=1)  # (P, 4)
    keep = vals != v[:, None]
    for j in range(1, 4):  # 앞 열과 같은 값은 버린다(중복 제거, 순서 유지)
        for i in range(j):
            keep[:, j] &= vals[:, j] != vals[:, i]
    pix = idx[:, None].expand_as(vals)
    return pix[keep], vals[keep]


def lattice_search(
    problem, starts, lo: torch.Tensor, hi: torch.Tensor, gen: torch.Generator, deadline: float, cfg: LatticeConfig, eval_batch: int = 512
):
    """starts = [(x, U), …](U 오름차순, x: (n,) numpy·텐서) → (x_best (n,) float64 numpy | None, U_best, term_best, stats).
    (1) 시작점마다: 반올림 + clamp로 격자에 올려 평가 → 하강(descend). (2) 시작점을 다 쓰고 U_best > 0이면 마감까지 ILS.
    하강 한 스텝: 화소 부분집합의 1화소 후보 {x−1, x+1, lo, hi}를 eval_batch씩 평가 → 최소 U가 현재보다 작으면 채택; 개선 후보가 서로 다른
    화소로 2개 이상이면 상위 multi개(화소마다 최선 하나)를 함께 적용한 점 1개를 더 평가해 더 작으면 그것을 채택(multi_accepted).
    화소 순서: 차원 n ≤ pix면 전부(무개선 = 1화소 국소 최소 → 하강 종료). n > pix면 무개선 < rand_after일 때 0..n−1을 pix개씩 순환(개선한
    스텝은 같은 묶음을 다시 봄; ILS 재하강은 처음부터 무작위), 이상이면 gen으로 무작위 pix개. 연속 무개선 ≥ stall이면 결정적 전체 sweep
    (⌈n/pix⌉ 묶음, 묶음마다 마감 확인) — 어느 묶음이든 개선되면 채택하고 무개선 0으로 하강을 잇고, 전부 무개선이면 하강 종료(국소 최소).
    ILS 1회: 전체 최선점에서 perturb개 무작위 화소를 [lo, hi] 무작위 정수로 바꾸고 재하강(더 좋으면 최선 갱신).
    stats = {starts, steps(후보 평가 스텝), accepted(채택 수), multi_accepted, sweeps, ils_rounds, evals(순전파한 점 수), U_best, time_s,
    stop("found" | "time")}. x_best None = 마감이 첫 평가 전에 지남."""
    from nn_verifier.attack.base import objective

    t0 = time.perf_counter()
    n, dev = lo.numel(), lo.device
    nchunks = -(-n // cfg.pix)
    stats = {
        "starts": 0,
        "steps": 0,
        "accepted": 0,
        "multi_accepted": 0,
        "sweeps": 0,
        "ils_rounds": 0,
        "evals": 0,
        "U_best": float("inf"),
        "time_s": 0.0,
        "stop": "time",
    }
    best = {"x": None, "U": float("inf"), "t": 0}

    def note(x, U, t):
        if U < best["U"]:
            best["x"], best["U"], best["t"] = x.clone(), U, t

    def evaluate(X: torch.Tensor):
        """X (M, n)를 eval_batch씩 평가 → (U (m,), term (m,), 끝까지 평가했는가), m ≤ M — 첫 묶음 뒤 묶음 사이마다 마감 확인."""
        Us, ts, done = [], [], True
        with torch.no_grad():
            for s in range(0, X.shape[0], eval_batch):
                if s > 0 and time.perf_counter() >= deadline:
                    done = False
                    break
                U, t = objective(problem, X[s : s + eval_batch])
                stats["evals"] += int(U.shape[0])
                Us.append(U)
                ts.append(t)
        return torch.cat(Us), torch.cat(ts), done

    def step(x, U, t, idx):
        """한 스텝 → (x, U, t, 개선했는가, 끝까지 평가했는가)."""
        pix, vals = _neighbors(x, idx, lo, hi)
        stats["steps"] += 1
        if pix.numel() == 0:
            return x, U, t, False, True
        X = x[None].repeat(pix.numel(), 1)
        X[torch.arange(pix.numel(), device=dev), pix] = vals
        Uc, tc, done = evaluate(X)
        m = int(Uc.shape[0])
        pix, vals = pix[:m], vals[:m]
        i = int(torch.argmin(Uc))
        if not float(Uc[i]) < U:
            return x, U, t, False, done
        xn, Un, tn = X[i].clone(), float(Uc[i]), int(tc[i])
        if cfg.multi >= 2:  # 다화소 채택: 서로 다른 화소의 개선 후보 상위 multi개
            order = torch.argsort(Uc, stable=True)
            sel, seen = [], set()
            for j in order[Uc[order] < U].tolist():
                q = int(pix[j])
                if q in seen:
                    continue
                seen.add(q)
                sel.append(j)
                if len(sel) >= cfg.multi:
                    break
            if len(sel) >= 2:
                sel_t = torch.tensor(sel, device=dev)
                xm = x.clone()
                xm[pix[sel_t]] = vals[sel_t]
                Um, tm, _ = evaluate(xm[None])
                if float(Um[0]) < Un:
                    xn, Un, tn = xm, float(Um[0]), int(tm[0])
                    stats["multi_accepted"] += 1
        stats["accepted"] += 1
        return xn, Un, tn, True, done

    def descend(x, U, t, random_only: bool):
        """하강 → (x, U, t, 사유 "found" | "time" | "stall"(1화소 국소 최소 확인))."""
        stall, cursor = 0, 0
        while U > 0:
            if time.perf_counter() >= deadline:
                return x, U, t, "time"
            if n <= cfg.pix:
                idx = torch.arange(n, device=dev)
            elif not random_only and stall < cfg.rand_after:
                idx = ((torch.arange(cfg.pix) + cursor) % n).to(dev)
            else:
                idx = torch.randperm(n, generator=gen)[: cfg.pix].to(dev)
            x, U, t, imp, done = step(x, U, t, idx)
            if imp:
                stall = 0
                note(x, U, t)
            else:
                stall += 1
                if n > cfg.pix and not random_only and stall <= cfg.rand_after:  # 결정적 순환: 무개선이면 다음 묶음
                    cursor = (cursor + cfg.pix) % n
            if not done:
                return x, U, t, "time"
            if n <= cfg.pix:
                if not imp:  # 전부 보고도 무개선 = 1화소 국소 최소
                    return x, U, t, "stall"
                continue
            if stall >= cfg.stall:  # 결정적 전체 sweep으로 국소 최소 확인
                stats["sweeps"] += 1
                imp = False
                for c in range(nchunks):
                    if time.perf_counter() >= deadline:
                        return x, U, t, "time"
                    x, U, t, imp, done = step(x, U, t, torch.arange(c * cfg.pix, min(n, (c + 1) * cfg.pix), device=dev))
                    if imp:
                        note(x, U, t)
                    if not done:
                        return x, U, t, "time"
                    if imp:
                        break
                if not imp:
                    return x, U, t, "stall"
                stall = 0
        return x, U, t, "found"

    stop = "time"
    for x0, _ in starts:
        if time.perf_counter() >= deadline:
            break
        stats["starts"] += 1
        x = torch.as_tensor(np.asarray(x0, dtype=np.float32), device=dev).reshape(-1)
        x = torch.maximum(torch.minimum(x.round(), hi), lo)
        Uc, tc, _ = evaluate(x[None])
        U, t = float(Uc[0]), int(tc[0])
        note(x, U, t)
        x, U, t, stop = descend(x, U, t, random_only=False)
        if stop in ("found", "time"):
            break
    while stop != "found" and best["x"] is not None and best["U"] > 0 and time.perf_counter() < deadline:  # ILS
        stats["ils_rounds"] += 1
        x = best["x"].clone()
        ridx = torch.randperm(n, generator=gen)[: cfg.perturb].to(dev)
        span = hi[ridx] - lo[ridx]
        r = torch.floor(torch.rand(ridx.numel(), generator=gen).to(dev) * (span + 1))
        x[ridx] = torch.minimum(lo[ridx] + r, hi[ridx])
        Uc, tc, _ = evaluate(x[None])
        U, t = float(Uc[0]), int(tc[0])
        note(x, U, t)
        x, U, t, stop = descend(x, U, t, random_only=True)
    stats["stop"] = "found" if best["U"] <= 0 else "time"
    stats["U_best"], stats["time_s"] = best["U"], time.perf_counter() - t0
    if best["x"] is None:
        return None, float("inf"), 0, stats
    return best["x"].cpu().numpy().astype(np.float64), best["U"], best["t"], stats
