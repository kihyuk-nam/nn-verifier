"""AttackConfig(HANDOFF-15 15-4, H15-1) — H-13·H-15 공격 옵션(--attack·--attack-init·--attack-step·--ste·--attack-lattice·--attack-stage1-frac)을
한 dataclass와 한 CLI 문자열 `--attack-cfg key=val,…`로 묶는다. 종전 개별 옵션은 그대로 쓰이고, 둘 다 주면 cfg가 이긴다.

보장하는 것: 값 검사·정규화는 종전 parser(parse_attack_step·parse_ste/ste_spec·parse_lattice/lattice_spec)를 그대로 쓴다 — cfg 없이 만든
  AttackConfig의 필드는 종전 개별 옵션 값과 같은 의미(정규화는 멱등)이므로 기본 경로는 비트 동일; spec은 전 키 고정 순서의 정규 문자열.
  stage1_min_steps(순서 18-4, DECISIONS -191 (1)): 0(기본)이면 spec에 키가 없다(종전 spec 문자열 그대로) — > 0일 때만 끝에
  ",stage1_min_steps=N"; > 0이면 stage1_frac > 0이어야 한다(아니면 ValueError).
보장하지 않는 것: 조합의 실행 가능성(예 step adam + method pgd는 make_attack이 ValueError) — 예약 키 loss·fallback_on_zero_grad는 현재 값
  ("auto"·False)만 받는다(H-16).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields

from nn_verifier.attack import ATTACK_INITS, ATTACKS, lattice_spec, parse_attack_step, parse_lattice

ATTACK_METHODS = ("none", *ATTACKS)  # nn_verifier.attack.ATTACKS + "none"(공격 끔, run.py --attack none)
LOSSES = ("auto",)  # 예약: auto = softmax-logit surrogate 자동(loop.softmax_logit_surrogate)
_PAIR_SPLIT = re.compile(r",(?=[a-z_][a-z0-9_]*=)")  # step 'adam:0.25,0.99'·lattice '0.5,4,192' 안의 쉼표는 자르지 않는다


def norm_step(s) -> str:
    """'apgd' | 'adam[:<lr_frac>,<decay>]' | 'mix[:<lr_frac>,<decay>]'(16-6) → 정규 문자열('apgd' | 'adam:0.25,0.99' | 'mix:0.25,0.99'). 틀리면 ValueError."""
    kind, par = parse_attack_step(None if s is None else str(s))
    return "apgd" if kind == "apgd" else f"{kind}:{par[0]:g},{par[1]:g}"


def norm_ste(s) -> str:
    """'identity' | 'clip:<eps>' | 'clip-median:<frac>' | 'clip-ibp[:<frac>]' → 정규 문자열(model.ste.ste_spec). 틀리면 ValueError."""
    from nn_verifier.model.ste import parse_ste, ste_spec

    return ste_spec(*parse_ste(None if s is None else str(s)))


def norm_lattice(s) -> str | None:
    """'<frac>[,<k>[,<pix>]]' → 'frac,k,pix'; None·''·'off'·'none' → None. 틀리면 ValueError."""
    cfg = parse_lattice(s)
    return None if cfg is None else lattice_spec(cfg)


def norm_method(s) -> str:
    m = "none" if s is None or str(s).strip() == "" else str(s).strip()
    if m not in ATTACK_METHODS:
        raise ValueError(f"attack method: expected one of {ATTACK_METHODS}, got {s!r}")
    return m


def norm_init(s) -> str:
    v = str(s).strip()
    if v not in ATTACK_INITS:
        raise ValueError(f"attack init: expected one of {ATTACK_INITS}, got {s!r}")
    return v


def norm_loss(s) -> str:
    v = str(s).strip()
    if v not in LOSSES:
        raise ValueError(f"attack loss: only {LOSSES} supported (reserved key), got {s!r}")
    return v


def norm_fallback(s) -> bool:
    if isinstance(s, bool):
        v = s
    else:
        t = str(s).strip().lower()
        if t in ("false", "0", "no", "off"):
            v = False
        elif t in ("true", "1", "yes", "on"):
            v = True
        else:
            raise ValueError(f"fallback_on_zero_grad: expected true/false, got {s!r}")
    if v:
        raise ValueError("fallback_on_zero_grad: only false supported (reserved key, H-16)")
    return False


def norm_stage1(s) -> float:
    v = float(s)
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"stage1_frac must be in [0, 1], got {s!r}")
    return v


def norm_stage1_min_steps(s) -> int:
    """18-4: 정수 ≥ 0(문자열 '5'·정수 5). bool·실수 문자열('2.5')·음수는 ValueError."""
    if isinstance(s, bool):
        raise ValueError(f"stage1_min_steps must be an int >= 0, got {s!r}")
    try:
        v = int(str(s).strip()) if not isinstance(s, int) else int(s)
    except ValueError:
        raise ValueError(f"stage1_min_steps must be an int >= 0, got {s!r}") from None
    if v < 0:
        raise ValueError(f"stage1_min_steps must be an int >= 0, got {s!r}")
    return v


_NORM = {
    "method": norm_method,
    "init": norm_init,
    "step": norm_step,
    "ste": norm_ste,
    "lattice": norm_lattice,
    "loss": norm_loss,
    "fallback_on_zero_grad": norm_fallback,
    "stage1_frac": norm_stage1,
    "stage1_min_steps": norm_stage1_min_steps,
}


def parse_attack_cfg(spec: str | None) -> dict:
    """'key=val,key=val,…' → 준 키만의 dict(값은 정규화). 키 = AttackConfig 필드 이름. 빈 문자열·None → {}.
    쉼표는 다음 토큰이 'key='로 시작할 때만 쌍 구분자(step·lattice 값의 쉼표 보존). 끝 쉼표·모르는 키·중복 키·틀린 값은 ValueError."""
    if spec is None or not str(spec).strip():
        return {}
    s = str(spec).strip()
    if s.endswith(","):
        raise ValueError(f"--attack-cfg: trailing comma in {spec!r}")
    out: dict = {}
    for tok in _PAIR_SPLIT.split(s):
        key, eq, val = tok.partition("=")
        key = key.strip()
        if not eq:
            raise ValueError(f"--attack-cfg: expected 'key=val', got {tok!r} in {spec!r}")
        if key not in _NORM:
            raise ValueError(f"--attack-cfg: unknown key {key!r} (keys: {', '.join(_NORM)})")
        if key in out:
            raise ValueError(f"--attack-cfg: duplicate key {key!r}")
        out[key] = _NORM[key](val)
    return out


def _fmt(key: str, v) -> str:
    if key == "lattice":
        return "none" if v is None else v
    if key == "fallback_on_zero_grad":
        return "true" if v else "false"
    if key == "stage1_frac":
        return f"{v:g}"
    return str(v)


_SPEC_OMIT_DEFAULT = ("stage1_min_steps",)  # 18-4: 기본(0)이면 spec에도 키 없음 — 종전 spec 문자열 그대로


@dataclass(frozen=True)
class AttackConfig:
    method: str = "apgd"  # == --attack (nn_verifier.attack.ATTACKS 또는 "none")
    init: str = "sample"  # == --attack-init (ATTACK_INITS)
    step: str = "apgd"  # == --attack-step (정규 'apgd' | 'adam:<lr_frac>,<decay>')
    ste: str = "identity"  # == --ste (model.ste.ste_spec 정규 문자열)
    lattice: str | None = None  # == --attack-lattice (정규 'frac,k,pix'; None = 끔)
    loss: str = "auto"  # 예약: "auto"만(softmax-logit surrogate 자동 선택, loop.softmax_logit_surrogate)
    fallback_on_zero_grad: bool = False  # 예약: False만(H-16)
    stage1_frac: float = 0.0  # == --attack-stage1-frac (0 ≤ x ≤ 1)
    stage1_min_steps: int = 0  # == --attack-stage1-min-steps (18-4; 0 = 끔, spec에 키 없음)

    def __post_init__(self):
        if self.stage1_min_steps and not self.stage1_frac:  # 18-4: 늘릴 1단계가 없음
            raise ValueError(f"stage1_min_steps={self.stage1_min_steps} needs stage1_frac > 0 (the floor extends attack stage 1)")

    @classmethod
    def from_flags(
        cls,
        method: str | None = "apgd",
        init: str = "sample",
        step: str = "apgd",
        ste: str = "identity",
        lattice: str | None = None,
        stage1_frac: float = 0.0,
        cfg_spec: str | None = None,
        stage1_min_steps: int = 0,
    ) -> "AttackConfig":
        """개별 옵션 값(run.py가 주는 값)에서 시작해 parse_attack_cfg(cfg_spec)로 덮어쓴다(cfg 우선, H15-1). 값은 모두 정규화·검사.
        stage1_min_steps(18-4)는 cfg_spec 뒤 키워드(종전 위치 인자 호출 불변); stage1_frac과의 교차 검사는 합친 뒤(__post_init__)."""
        over = parse_attack_cfg(cfg_spec)
        kw = dict(
            method=norm_method(method),
            init=norm_init(init),
            step=norm_step(step),
            ste=norm_ste(ste),
            lattice=norm_lattice(lattice),
            stage1_frac=norm_stage1(stage1_frac),
            stage1_min_steps=norm_stage1_min_steps(stage1_min_steps),
        )
        return cls(**{**kw, **over})

    def _items(self, only_diff: bool) -> list[str]:
        d = AttackConfig()
        return [
            f"{f.name}={_fmt(f.name, getattr(self, f.name))}"
            for f in fields(self)
            if (not only_diff and f.name not in _SPEC_OMIT_DEFAULT) or getattr(self, f.name) != getattr(d, f.name)
        ]

    @property
    def spec(self) -> str:
        """전 키 고정 순서 정규 문자열(scope.attack_cfg), 예 'method=apgd,init=sample,step=apgd,ste=identity,lattice=none,loss=auto,
        fallback_on_zero_grad=false,stage1_frac=0'(stage1_min_steps는 > 0일 때만 끝에). parse_attack_cfg(spec)로 같은 AttackConfig가 다시 만들어진다."""
        return ",".join(self._items(False))

    @property
    def diff_spec(self) -> str:
        """기본값과 다른 키만(같은 꼴; 전부 기본이면 "")."""
        return ",".join(self._items(True))

    @property
    def is_default(self) -> bool:
        return self == AttackConfig()


__all__ = ["AttackConfig", "ATTACK_METHODS", "parse_attack_cfg", "norm_step", "norm_ste", "norm_lattice"]
