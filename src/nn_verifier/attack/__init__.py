from nn_verifier.attack.adam import AdamStep, parse_attack_step, MixStep
from nn_verifier.attack.apgd import Apgd
from nn_verifier.attack.base import Attack, AttackState, Candidate, objective, project
from nn_verifier.attack.fgsm import Fgsm
from nn_verifier.attack.lattice import LatticeConfig, lattice_ok, lattice_search, lattice_spec, parse_lattice
from nn_verifier.attack.pgd import Pgd

ATTACKS = {"fgsm": Fgsm, "pgd": Pgd, "apgd": Apgd}
ATTACK_INITS = ("sample", "vertex")


def make_attack(
    name: str, *, seed: int = 0, samples: int = 20000, step: str = "apgd", init: str = "sample", lattice: LatticeConfig | None = None
) -> Attack:
    """`--attack`·`--attack-step`·`--attack-init`(HANDOFF-15 15-1) → 공격 객체. 기본(step "apgd", init "sample")이면 종전과 같은
    `ATTACKS[name](seed=seed, samples=samples)`. step "adam:<lr_frac>,<decay>"는 `--attack apgd` 자리를 AdamStep으로, "mix:<lr_frac>,<decay>"
    (16-6 보정)는 MixStep(재시작마다 APGD·Adam 교대)으로 바꾼다(다른 공격과는 ValueError). init "vertex"는 무작위 시작점을 무작위 꼭짓점으로(Attack.init). lattice(HANDOFF-15 15-3 `--attack-lattice`, 기본 None =
    종전)는 시간 예산 모드의 정수 격자 phase 2(Attack.lattice, attack.lattice 참고)."""
    if init not in ATTACK_INITS:
        raise ValueError(f"--attack-init: expected one of {ATTACK_INITS}, got {init!r}")
    kind, par = parse_attack_step(step)
    if kind in ("adam", "mix"):
        if name != "apgd":
            raise ValueError(f"--attack-step {step} replaces --attack apgd only (got --attack {name})")
        cls = AdamStep if kind == "adam" else MixStep
        a = cls(seed=seed, samples=samples, lr_frac=par[0], decay=par[1])
    else:
        a = ATTACKS[name](seed=seed, samples=samples)
    if init != "sample":
        a.init = init
    if lattice is not None:
        a.lattice = lattice
    return a


__all__ = [
    "Attack",
    "AttackState",
    "Candidate",
    "objective",
    "project",
    "Fgsm",
    "Pgd",
    "Apgd",
    "AdamStep",
    "MixStep",
    "ATTACKS",
    "ATTACK_INITS",
    "make_attack",
    "parse_attack_step",
    "LatticeConfig",
    "lattice_ok",
    "lattice_search",
    "lattice_spec",
    "parse_lattice",
]
