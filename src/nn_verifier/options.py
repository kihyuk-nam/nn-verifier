"""VerifyOptions (HANDOFF-17 17-3, R3) — the option object between run.py (CLI / presets.json) and bab.verify().

보장하는 것: 필드 이름·기본값은 run.run_instance의 키워드 인자(= CLI 인자 이름의 밑줄 꼴)와 같다. from_kwargs(kw)는 그 dict를
  그대로 받고(모르는 키는 TypeError), flat()은 같은 dict를 돌려주며, to_verify_kwargs()는 verify()가 받던 키워드 인자를 종전과 같은
  값으로 돌려준다 — 그래서 CLI·presets.json·bench_run·체인 스크립트·Result.scope 키는 그대로다(G3). 공격 옵션은 attack.config의
  AttackConfig 그대로(spec 문자열 불변)이고 run.py가 종전처럼 from_flags로 만든다.
보장하지 않는 것: loop.py 안의 인자 목록 정리(R2, H-19) · 옵션 조합의 실행 가능성 검사(종전처럼 verify·make_attack·make_leaf가 거부).

Basis
  Literature: Fowler, M. (2018). Refactoring, 2nd ed. Addison-Wesley — Introduce Parameter Object. PEP 557 (dataclasses).
  Our variant: six frozen groups (bound / bab / attack / local search / ort search (21-2) / budget) plus seed·samples·device. The groups mirror the
    CLI help groups; from_kwargs / flat keep the flat kwargs API so every caller stays unchanged.
  Reference code: none.
  History: HANDOFF-17 17-3 (DECISIONS -184 H17-5: run.py ↔ presets.json ↔ verify() boundary only).
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

from nn_verifier.attack.config import AttackConfig


@dataclass(frozen=True)
class BoundOptions:
    """Abstraction (bound) side: engine, intermediate tightening, α·β, zonotope, retighten, intermediate α."""

    abstraction: str = "crown"
    inter: str = "crown"
    inter_dtype: str = "float32"
    cone: bool = True
    batch: int = 512
    inter_layers: set[int] | None = None
    alpha_iters: int = 0
    beta_iters: int = 20
    alpha_child_iters: int | None = None
    opt_dtype: str = "float64"
    zono_fold: bool = True
    zono_chunk: int = 1024
    zono_crown_layers: set[int] | None = None
    retighten: dict | None = None
    inter_alpha_iters: int = 0
    inter_alpha_lr: float = 0.1
    inter_alpha_granularity: str = "target"
    inter_alpha_layers: set[int] | None = None
    inter_alpha_child_iters: int = 0
    inter_alpha_child_min_L: float = -1.0
    inter_alpha_child_max_depth: int = 8


@dataclass(frozen=True)
class BabOptions:
    """Branch-and-bound side: split rule, child handling, leaf, attack-first order, counterexample margin."""

    split: str = "activation"
    input_axis: str = "width"  # 19-2a: InputBisect 축 점수(width = 종전 | coefg | sum(19-2d))
    batch_k: int | None = None
    split_layers: set[int] | None = None
    dump_open: int = 0
    child_mode: str = "candidates"
    child_steps: int = 0
    child_attack_s: float = 0.05
    child_attack_frac: float = 0.02
    child_patience: int = 1
    cand_extra: Any = None
    leaf: str = "none"
    leaf_max: int = 40
    leaf_time: float | None = None
    backend: str = "highs"
    attack_first: bool = True
    sat_margin: float = 0.0
    sat_margin_scaled: bool = False
    cex_input: str = "legacy"  # 제안 -212: 반례 입력 규칙(legacy = 종전 | strict = 입력 허용오차 0, result.cex_point)


@dataclass(frozen=True)
class LocalSearchOptions:
    """Root local search after the root attack (순서 9e, 16-6). `enabled` == --local-search."""

    enabled: bool = False
    frac: float = 0.05
    dtype: str = "float32"
    stop: str = "time"
    starts: int = 1


@dataclass(frozen=True)
class OrtSearchOptions:
    """onnxruntime float32 candidate search right before verified (HANDOFF-21 21-2, DECISIONS -242 · -243; attack.ort_search).
    `mode` == --ort-search: "off" (default = unchanged) | "rejected" (only when a candidate failed the onnxruntime recheck) | "always"."""

    mode: str = "off"
    n: int = 1000
    frac: float = 0.05


@dataclass(frozen=True)
class BudgetOptions:
    """Time and domain budget and how the loop enforces it."""

    timeout: float = 60.0
    max_domains: int = 100000
    deadline_cut: bool = True


# run_instance kwarg name → (group, field) for the names that differ from the field name.
_RENAME = {
    "local_search": ("local_search", "enabled"),
    "local_search_frac": ("local_search", "frac"),
    "local_search_dtype": ("local_search", "dtype"),
    "local_search_stop": ("local_search", "stop"),
    "local_search_starts": ("local_search", "starts"),
    "ort_search": ("ort_search", "mode"),  # 21-2
    "ort_search_n": ("ort_search", "n"),
    "ort_search_frac": ("ort_search", "frac"),
}
# run_instance kwargs that AttackConfig.from_flags consumes (attack = method).
_ATTACK_FLAGS = ("attack", "attack_init", "attack_step", "ste", "attack_lattice", "attack_stage1_frac", "attack_cfg", "attack_stage1_min_steps")
_TOP = ("seed", "samples", "device", "v2_strict_recheck")


def _group_fields() -> dict[str, tuple[str, str]]:
    """flat kwarg name → (group attribute, field name) for bound / bab / budget (field name == kwarg name)."""
    out: dict[str, tuple[str, str]] = {}
    for grp, cls in (("bound", BoundOptions), ("bab", BabOptions), ("budget", BudgetOptions)):
        for f in fields(cls):
            out[f.name] = (grp, f.name)
    out.update(_RENAME)
    return out


_FLAT = _group_fields()


@dataclass(frozen=True)
class VerifyOptions:
    bound: BoundOptions = field(default_factory=BoundOptions)
    bab: BabOptions = field(default_factory=BabOptions)
    attack: AttackConfig = field(default_factory=AttackConfig)
    local_search: LocalSearchOptions = field(default_factory=LocalSearchOptions)
    ort_search: OrtSearchOptions = field(default_factory=OrtSearchOptions)  # 21-2
    budget: BudgetOptions = field(default_factory=BudgetOptions)
    seed: int = 0
    samples: int = 20000
    device: str = "cpu"
    # 20-4 --v2-strict-recheck: run_instance가 2.0 명세 Problem에 post_check(StrictEvaluator)를 단다. bab.verify에는 가지 않는다(to_verify_kwargs 밖 —
    # 반례 검사는 Problem.post_check로 result.recheck 한 곳에서). 기본 False = 종전.
    v2_strict_recheck: bool = False
    attack_cfg_arg: str | None = None  # the raw --attack-cfg string (kept so flat() round-trips; AttackConfig is the effective value)

    @classmethod
    def from_kwargs(cls, **kw: Any) -> "VerifyOptions":
        """Build from run_instance-style flat kwargs (missing keys take the run_instance defaults). Unknown keys raise TypeError.
        Attack flags go through AttackConfig.from_flags exactly as run_instance did (cfg wins over the individual flags)."""
        kw = dict(kw)
        groups: dict[str, dict[str, Any]] = {"bound": {}, "bab": {}, "budget": {}, "local_search": {}, "ort_search": {}}
        top: dict[str, Any] = {}
        aflags: dict[str, Any] = {}
        for k, v in kw.items():
            if k in _FLAT:
                grp, name = _FLAT[k]
                groups[grp][name] = v
            elif k in _ATTACK_FLAGS:
                aflags[k] = v
            elif k in _TOP:
                top[k] = v
            else:
                raise TypeError(f"VerifyOptions.from_kwargs: unknown option {k!r}")
        acfg = AttackConfig.from_flags(
            aflags.get("attack", "apgd"),
            aflags.get("attack_init", "sample"),
            aflags.get("attack_step", "apgd"),
            aflags.get("ste", "identity"),
            aflags.get("attack_lattice", None),
            aflags.get("attack_stage1_frac", 0.0),
            aflags.get("attack_cfg", None),
            stage1_min_steps=aflags.get("attack_stage1_min_steps", 0),  # 18-4
        )
        return cls(
            bound=BoundOptions(**groups["bound"]),
            bab=BabOptions(**groups["bab"]),
            attack=acfg,
            local_search=LocalSearchOptions(**groups["local_search"]),
            ort_search=OrtSearchOptions(**groups["ort_search"]),
            budget=BudgetOptions(**groups["budget"]),
            attack_cfg_arg=aflags.get("attack_cfg", None),
            **top,
        )

    def flat(self) -> dict[str, Any]:
        """The run_instance-style flat kwargs (every key, defaults included). The attack flags are the effective AttackConfig values."""
        out: dict[str, Any] = {}
        for k, (grp, name) in _FLAT.items():
            out[k] = getattr(getattr(self, grp), name)
        a = self.attack
        out.update(
            attack=a.method,
            attack_init=a.init,
            attack_step=a.step,
            ste=a.ste,
            attack_lattice=a.lattice,
            attack_stage1_frac=a.stage1_frac,
            attack_cfg=self.attack_cfg_arg,
            attack_stage1_min_steps=a.stage1_min_steps,
        )
        for k in _TOP:
            out[k] = getattr(self, k)
        return out

    def to_verify_kwargs(self) -> dict[str, Any]:
        """The keyword arguments bab.verify() takes (same names and values as run_instance passed before R3).
        Positional objects (search, split, abstraction, leaf, attack, budget) are built by run_instance and are not here."""
        b, s, ls, bud = self.bound, self.bab, self.local_search, self.budget
        return dict(
            inter=b.inter,
            cone=b.cone,
            batch=b.batch,
            inter_dtype=b.inter_dtype,
            child_attack_s=s.child_attack_s,
            child_attack_frac=s.child_attack_frac,
            child_patience=s.child_patience,
            inter_layers=b.inter_layers,
            child_mode=s.child_mode,
            child_steps=s.child_steps,
            zono_fold=b.zono_fold,
            zono_chunk=b.zono_chunk,
            zono_crown_layers=b.zono_crown_layers,
            retighten=b.retighten,
            device=self.device,
            cand_extra=s.cand_extra,
            local_search=ls.enabled,
            local_search_frac=ls.frac,
            local_search_opts={"dtype": ls.dtype, "stop": ls.stop, "starts": int(ls.starts)},
            dump_open=s.dump_open,
            split_layers=s.split_layers,
            attack_first=s.attack_first,
            sat_margin=s.sat_margin,
            sat_margin_scaled=s.sat_margin_scaled,
            inter_alpha_iters=b.inter_alpha_iters,
            inter_alpha_lr=b.inter_alpha_lr,
            inter_alpha_granularity=b.inter_alpha_granularity,
            inter_alpha_layers=b.inter_alpha_layers,
            inter_alpha_child_iters=b.inter_alpha_child_iters,
            inter_alpha_child_min_L=b.inter_alpha_child_min_L,
            inter_alpha_child_max_depth=b.inter_alpha_child_max_depth,
            batch_k=s.batch_k,
            attack_stage1_frac=self.attack.stage1_frac,
            deadline_cut=bud.deadline_cut,
            attack_cfg_spec=self.attack.spec,
            attack_stage1_min_steps=self.attack.stage1_min_steps,  # 18-4(0 = 종전 호출과 같은 결과)
            input_axis=s.input_axis,  # 19-2a("width" = 종전과 같은 호출·결과)
            cex_input=s.cex_input,  # 제안 -212("legacy" = 종전과 같은 호출·결과)
            # 21-2(-243): "off"면 None(= 종전과 같은 호출·결과); 켜면 seed는 VerifyOptions.seed(공격과 같은 seed에서 파생한 독립 흐름)
            ort_search=None
            if self.ort_search.mode == "off"
            else {"mode": self.ort_search.mode, "n": int(self.ort_search.n), "frac": float(self.ort_search.frac), "seed": int(self.seed)},
        )


__all__ = ["BabOptions", "BoundOptions", "BudgetOptions", "LocalSearchOptions", "OrtSearchOptions", "VerifyOptions"]

# every run_instance option name (not the I/O arguments prepare_only·json_path·vnncomp_out) — run.main builds VerifyOptions from these
FLAT_KEYS: tuple[str, ...] = tuple(_FLAT) + _ATTACK_FLAGS + _TOP
__all__.append("FLAT_KEYS")
