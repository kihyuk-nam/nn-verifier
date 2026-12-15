"""순서 10-4(HANDOFF-10 H10-9) — device별 프리셋: presets_to_opts(category, device=…)는 "<category>@<device>" 항목이 있으면 그것을,
없으면 category(그다음 default)를 고른다. cpu(또는 device 없음) 호출은 종전과 같은 dict(CONFIG 열 불변), cuda 항목은 값 추가만.
H13-4(DECISIONS -146, 사람 승인 2026-10-23): `@cuda` 4항목은 opt_dtype float32·attack_stage1_frac 0.2도 가진다(H13 = 그 두 키).
HANDOFF-16 -182(사람 승인 2026-11-05): default(+ metaroom_2023·cgan2026_s1·default_vnncomp) += cand2 4개 인자(CAND2); `@cuda` 항목은 미적용 →
`<name>@cuda` 접두 비교는 cand2를 뺀 default로. soundnessbench_2026 = -182 이전 default + N2.
HANDOFF-16 -181 (2)(3)(사람 승인 2026-11-05): cifar100_2024@cuda += 중간 α 20·층 6~9, yolo_2023@cuda 중간 α 5 → 20; (1) tinyimagenet은 R4 뒤."""

from __future__ import annotations

import json

from conftest import ROOT
from nn_verifier.io.vnncomp import preset_key, presets_to_opts

H13 = {"opt_dtype": "float32", "attack_stage1_frac": 0.2}  # -146: @cuda 4항목 공통(13-6 커밋)
CAND2 = ["--attack-step", "mix:0.25,0.99", "--local-search-frac", "0.5", "--local-search-dtype", "hybrid", "--local-search-stop", "stall:8"]
N2 = [
    "--attack-step",
    "adam:0.25,0.99",
    "--local-search-frac",
    "1.0",
    "--local-search-dtype",
    "hybrid",
    "--local-search-starts",
    "3",
    "--local-search-stop",
    "stall:8",
]
K182 = ("attack_step", "local_search_frac", "local_search_dtype", "local_search_stop")


def _no_182(d):
    return {k: v for k, v in d.items() if k not in K182}


def _no_h13(d):
    return {k: v for k, v in d.items() if k not in H13}


def test_presets_device():
    cpu = presets_to_opts("yolo_2023")
    # (a) device="cpu"(항목 없음)는 device 없는 호출과 같다 — 종전 dict 그대로(중간 α·batch_k 키 없음)
    assert presets_to_opts("yolo_2023", device="cpu") == cpu
    assert not ({"inter_alpha_iters", "inter_alpha_layers", "batch_k", "device"} | set(H13)) & set(cpu)
    # (b) cuda 항목 = cpu dict + 중간 α(iters 20(-181 (3); 종전 5), 층 3~6) + batch_k 32, 나머지는 같다
    cu = presets_to_opts("yolo_2023", device="cuda")
    assert cu["inter_alpha_iters"] == 20 and cu["inter_alpha_layers"] == {3, 4, 5, 6} and cu["batch_k"] == 32  # -181 (3): 5 → 20
    assert {k: cu[k] for k in H13} == H13
    rest = {k: v for k, v in _no_h13(cu).items() if k not in ("inter_alpha_iters", "inter_alpha_layers", "batch_k")}
    assert rest == cpu
    # (c) metaroom_2023은 명시 항목(default와 같은 값)
    assert presets_to_opts("metaroom_2023") == presets_to_opts("default")
    m_cu = presets_to_opts("metaroom_2023", device="cuda")
    assert m_cu["batch_k"] == 32 and {k: m_cu[k] for k in H13} == H13
    m_rest = {k: v for k, v in _no_h13(m_cu).items() if k not in ("batch_k", "inter_alpha_iters", "inter_alpha_layers")}  # 중간 α 두 키는 -202로 추가(아래 단언)
    assert _no_182(m_rest) == _no_182(presets_to_opts("default"))  # @cuda는 cand2 미적용
    # cifar100_2024@cuda: -181 (2)(사람 승인 2026-11-05) 중간 α 20·층 6~9 추가 + batch_k 32
    c_cu = presets_to_opts("cifar100_2024", device="cuda")
    assert c_cu["batch_k"] == 32 and c_cu["inter_alpha_iters"] == 20 and c_cu["inter_alpha_layers"] == {6, 7, 8, 9}
    assert {k: c_cu[k] for k in H13} == H13
    assert {k: v for k, v in _no_h13(c_cu).items() if k not in ("inter_alpha_iters", "inter_alpha_layers", "batch_k")} == presets_to_opts(
        "cifar100_2024"
    )
    # tinyimagenet_2024@cuda: 중간 α(iters 20(-181 (1), 사람 승인 2026-11-06; 종전 5 = HANDOFF-12 G1, DECISIONS -125), 뒤 ReLU 4층 6~9) + batch_k 32
    t_cu = presets_to_opts("tinyimagenet_2024", device="cuda")
    assert t_cu["inter_alpha_iters"] == 20 and t_cu["inter_alpha_layers"] == {6, 7, 8, 9} and t_cu["batch_k"] == 32
    assert {k: t_cu[k] for k in H13} == H13
    assert {k: v for k, v in _no_h13(t_cu).items() if k not in ("inter_alpha_iters", "inter_alpha_layers", "batch_k")} == presets_to_opts(
        "tinyimagenet_2024"
    )
    # (d) 없는 이름은 device와 무관하게 default로 후퇴
    assert presets_to_opts("no_such_bench") == presets_to_opts("default")
    assert presets_to_opts("no_such_bench", device="cuda") == presets_to_opts("default")
    # 선택 규칙 자체
    presets = json.loads((ROOT / "scripts" / "presets.json").read_text(encoding="utf-8"))
    # DECISIONS -244 (사람 승인 2026-12-07): 모든 항목 끝에 --ort-search rejected — 확인한 뒤 떼고 종전 구조 단언을 그대로 본다
    ORT = ["--ort-search", "rejected"]
    assert all(v[-2:] == ORT for k, v in presets.items() if not k.startswith("_"))
    presets = {k: (v[:-2] if not k.startswith("_") else v) for k, v in presets.items()}
    assert preset_key("yolo_2023", presets, "cuda") == "yolo_2023@cuda"
    assert preset_key("yolo_2023", presets, None) == "yolo_2023"
    assert preset_key("acasxu_2023", presets, "cuda") == "acasxu_2023"  # cuda 항목 없음 → 이름 그대로
    assert preset_key("nope", presets, "cuda") == "default"
    # 기존 항목의 값은 바뀌지 않았다: <name>@cuda = <name> + 꼬리 인자
    for name in ("yolo_2023", "cifar100_2024", "tinyimagenet_2024"):
        assert presets[f"{name}@cuda"][: len(presets[name])] == presets[name]
    assert presets["metaroom_2023"] == presets["default"]
    # -182: default = 종전 + CAND2; cgan2026_s1·default_vnncomp는 default + 꼬리, soundnessbench_2026 = 종전 default + N2, @cuda·traffic_signs는 종전 default 접두
    assert presets["default"][-len(CAND2) :] == CAND2
    base = presets["default"][: -len(CAND2)]
    assert presets["cgan2026_s1"] == presets["default"] + ["--attack-stage1-frac", "0.2"]
    assert presets["default_vnncomp"] == presets["default"] + ["--cex-input", "strict", "--v2-strict-recheck"]  # -231 · -251(여유 뺌)
    # -255: adaptive_cruise 전용 항목(-251)은 삭제 — 어떤 항목에도 출력 여유 인자가 없음
    assert "adaptive_cruise_control_non_linear_2026_vnncomp" not in presets
    assert not any("--sat-margin" in v for k, v in presets.items() if not k.startswith("_"))
    assert presets["soundnessbench_2026"] == base + N2
    assert presets["metaroom_2023@cuda"][: len(base)] == base and "--attack-step" not in presets["metaroom_2023@cuda"]
    # metaroom_2023@cuda(DECISIONS -202, 사람 승인 2026-11-16): 종전 꼬리 뒤에 중간 α 5회 · ReLU 층 0~2만 추가(다른 값 그대로)
    m_cu = presets_to_opts("metaroom_2023", device="cuda")
    assert m_cu["inter_alpha_iters"] == 5 and m_cu["inter_alpha_layers"] == {0, 1, 2} and m_cu["batch_k"] == 32
    assert presets["metaroom_2023@cuda"][-4:] == ["--inter-alpha-iters", "5", "--inter-alpha-layers", "0,1,2"]
    assert presets["traffic_signs_recognition_2023"][: len(base)] == base
    sb = presets_to_opts("soundnessbench_2026")
    assert (sb["attack_step"], sb["local_search_frac"], sb["local_search_starts"], sb["local_search_stop"], sb["local_search_dtype"]) == (
        "adam:0.25,0.99",
        1.0,
        3,
        "stall:8",
        "hybrid",
    )
    assert _no_182({k: v for k, v in sb.items() if k != "local_search_starts"}) == _no_182(presets_to_opts("default"))
    # challenging_certified_training_2026@cuda(DECISIONS -193, 사람 승인 2026-11-11): default(cand2 포함) + α 20·samples 5000·split activation·
    # K 32·opt float32·attack 1단계 0.2 + 하한 20 — Colab 실행 L(#18-4L)의 실행 인자와 같은 opts. cpu 항목은 없음(default로 떨어짐).
    ch_extra = "--alpha-iters 20 --beta-iters 20 --samples 5000 --split activation --batch-k 32 --opt-dtype float32".split()
    ch_extra += "--attack-stage1-frac 0.2 --attack-stage1-min-steps 20".split()
    assert preset_key("challenging_certified_training_2026", presets, "cuda") == "challenging_certified_training_2026@cuda"
    assert presets_to_opts("challenging_certified_training_2026", device="cuda") == presets_to_opts("default", extra_args=ch_extra)
    assert presets_to_opts("challenging_certified_training_2026") == presets_to_opts("default")
