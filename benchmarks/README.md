# benchmarks

> **공개판 안내**: 본문의 `HANDOFF-nn`·`DECISIONS -nnn`·"순서 N"과 `results/…` 경로는 내부 개발 기록의 번호·파일이며, 이 저장소에는 없다.

벤치마크 파일(`.onnx`·`.vnnlib`, `.gz` 포함)은 저장소에 커밋하지 않는다. 아래 명령으로 받는다. 코드는 `.onnx.gz`·`.vnnlib.gz`를 그대로(투명하게) 연다.

## VNN-COMP 2024 벤치마크 (yolo_2023 · acasxu_2023 · test)

```bash
cd benchmarks
git clone --depth 1 --filter=blob:none --sparse https://github.com/VNN-COMP/vnncomp2024_benchmarks.git _vnncomp2024
cd _vnncomp2024 && git sparse-checkout set benchmarks/yolo_2023 benchmarks/acasxu_2023 benchmarks/test && cd ..
ln -s _vnncomp2024/benchmarks/yolo_2023 yolo_2023
ln -s _vnncomp2024/benchmarks/acasxu_2023 acasxu_2023
ln -s _vnncomp2024/benchmarks/test test
```

**Windows**: `ln -s` 세 줄은 생략해도 된다 — 코드(`tests/conftest.py`의 `benchmark_dir`)가 `benchmarks/<이름>`이 없으면 `benchmarks/_vnncomp2024/benchmarks/<이름>`을 직접 찾는다. 링크 이름을 쓰고 싶으면 cmd에서 `mklink /J yolo_2023 _vnncomp2024\benchmarks\yolo_2023`(관리자 권한 불필요한 정션)처럼 만든다.

2026-09-28 받은 원 저장소 커밋: `056a376df4d5e1cf290fc760600a99c1b2c8540e`.

주요 파일: `yolo_2023/onnx/TinyYOLO.onnx.gz`, `yolo_2023/vnnlib/TinyYOLO_prop_000034_eps_1_255.vnnlib.gz`, `yolo_2023/instances.csv`(72행, timeout 300 s), `acasxu_2023/onnx/ACASXU_run2a_*_batch_2000.onnx.gz`.

## VNN-COMP 2026 벤치마크·결과 저장소 (2025·2026)

순서 8a(정답 기준을 최신 연도로, HANDOFF-05 §1)에서 쓴다. 정답표는 `scripts/tools/vnncomp_truth.py --year {2024,2025,2026}`.
Git Bash에서 `/`로 시작하는 sparse 패턴은 Windows 경로로 바뀌므로 `MSYS_NO_PATHCONV=1`을 붙인다.

```bash
cd benchmarks
# 벤치마크 (2026은 benchmarks/<이름>/1.0 = VNN-LIB 1.0 문법, /2.0 = VNN-LIB 2.0 문법; 2025는 버전 폴더 없음)
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/VNN-COMP/vnncomp2026_benchmarks.git _vnncomp2026
(cd _vnncomp2026 && git sparse-checkout set benchmarks/acasxu_2023 benchmarks/yolo_2023 benchmarks/test)
git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/VNN-COMP/vnncomp2025_benchmarks.git _vnncomp2025
(cd _vnncomp2025 && git sparse-checkout set benchmarks/acasxu_2023 benchmarks/yolo_2023 benchmarks/test)
# 결과 (도구별 results.csv, <도구>/<연도>_<벤치마크>/ 반례, SCORING*의 스크립트·settings.py)
for y in 2025 2026; do
  git clone --depth 1 --filter=blob:none --sparse --branch main https://github.com/VNN-COMP/vnncomp${y}_results.git _vnncomp${y}_results
  (cd _vnncomp${y}_results && MSYS_NO_PATHCONV=1 git sparse-checkout set --no-cone '/README.md' '/*/results.csv' \
     "/*/${y}_acasxu_2023/" "/*/${y}_yolo_2023/" '/SCORING*/*.py' '/SCORING*/README' '/SCORING*/results.txt')
done
```

2026-09-30 받은 커밋: `_vnncomp2026` `303f2327a8e8411efc4457da03d2016ce42733cf`, `_vnncomp2025` `8b7b811b78ce6a329dc96f04ae6652da3c245948`,
`_vnncomp2026_results` `eea564f5d0a8751d8321a409214db14d03f452b8`, `_vnncomp2025_results` `ea89fbc2518b6729f17c96eeec22c56c88e496a9`
(2024 결과 `_vnncomp2024_results`는 `9a8fb29efa1e7c3400c766b1624cf22e1b9dc384`).
`benchmark_dir(name, year)`(src/nn_verifier/io/vnncomp.py)는 `_vnncomp<연도>/benchmarks/<이름>`을 찾고, 버전 폴더가 여럿이면 가장 낮은 버전(`1.0`)을 고른다.
acasxu_2023의 onnx·vnnlib·instances.csv는 2024·2025·2026에서 같다(압축 푼 바이트 sha256). yolo_2023은 연도마다 인스턴스 72개를 무작위로 다시
뽑아 2024와 겹치는 것은 13개뿐이다(`scripts/tools/benchmark_diff.py`, results/benchmark_diff_*.csv).

**기본 연도 = 2026 (순서 8g, DECISIONS -72).** `benchmark_dir(name)`(연도 생략)은 `_vnncomp2026/benchmarks/<이름>/1.0`을 가리킨다 — 2026 폴더가
없을 때만 위 2024 규칙(`benchmarks/<이름>` → `_vnncomp2024`)으로 후퇴하고 경고한다. 2024 인스턴스 집합(순서 7c까지의 TinyYOLO 72개 등)은
`benchmark_dir(name, 2024)` / 탐침 스크립트의 `--year 2024`로 명시한다. 일괄 실행 CSV의 CONFIG 열(`bench_year=…;bench_commit=…`)과 result.json의
`env.benchmark_year`·`env.benchmark_commit`에 인스턴스를 읽은 연도·저장소 커밋이 남는다. 테스트(`tests/conftest.py`)는 고정 인스턴스
(prop_000034)·평면 배치를 쓰는 yolo_2023·test만 2024로 고정한다. 2026 TinyYOLO 72개와 2024와 겹치는 13개 목록: `results/yolo_2023_instances_2026.txt`.

### 2026 벤치마크 30개 (순서 9f, 2026-10-01)

2026 저장소 `benchmarks/`에는 30개(정규 24 + 확장 6, 결과 저장소 `SCORING/settings.py`의 `REGULAR_BENCHMARKS`·`EXTENDED_BENCHMARKS`와 같음)
+ `test`가 있다. 폴더별 크기(git blob 기준, 다운로드 전 GitHub API로 조사)는 `results/benchmarks_2026_size.csv`
(`python scripts/tools/bench_sizes_2026.py`). **1 GB 이하 29개**를 위 클론에 sparse로 더 받았다(2026-10-01, 커밋 `303f2327a8e8411efc4457da03d2016ce42733cf`,
`.git` 26 MB → 1,369 MB, 177 s):

```bash
cd benchmarks/_vnncomp2026
MSYS_NO_PATHCONV=1 git sparse-checkout add \
  benchmarks/adaptive_cruise_control_non_linear_2026 benchmarks/cctsdb_yolo_2023 benchmarks/cersyve benchmarks/cgan2026 \
  benchmarks/challenging_certified_training_2026 benchmarks/cifar100_2024 benchmarks/collins_aerospace_benchmark \
  benchmarks/collins_rul_cnn_2022 benchmarks/cora_2024 benchmarks/dist_shift_2023 benchmarks/isomorphic_acasxu_2026 \
  benchmarks/linearizenn_2024 benchmarks/lsnc_relu benchmarks/malbeware benchmarks/ml4acopf_2024 benchmarks/monotonic_acasxu_2026 \
  benchmarks/nn4sys benchmarks/relusplitter_2026 benchmarks/safenlp_2024 benchmarks/sat_relu benchmarks/smart_turn_multimodal_2026 \
  benchmarks/soundnessbench_2026 benchmarks/tinyimagenet_2024 benchmarks/tllverifybench_2023 \
  benchmarks/traffic_signs_recognition_2023 benchmarks/vggnet16_2022 benchmarks/vit_2023
```

**결과 저장소 반례 폴더(순서 9f (2)(3), 2026-10-02 세션 08-win):** 정답표의 `sat`은 다른 도구 반례를 onnxruntime으로 검증해야 성립하므로, 9f 벤치마크 10개의
반례 폴더를 sparse에 더 받았다(11,360 파일·167 MB; 없으면 sat이 전부 `sat(unverified)`가 되어 정답이 `none`/`unsat`로 왜곡된다 — DECISIONS -95 (3)):

```bash
cd benchmarks/_vnncomp2026_results
MSYS_NO_PATHCONV=1 git sparse-checkout add '/*/2026_cersyve/' '/*/2026_sat_relu/' '/*/2026_tllverifybench_2023/'   '/*/2026_collins_rul_cnn_2022/' '/*/2026_metaroom_2023/' '/*/2026_soundnessbench_2026/' '/*/2026_cora_2024/'   '/*/2026_malbeware/' '/*/2026_relusplitter_2026/' '/*/2026_safenlp_2024/'
```

**보류(사람과 상의):** `metaroom_2023` — git blob 6.2 GB(1.0·2.0의 onnx가 서로 다른 blob, 버전당 3.1 GB). 받으려면
`git sparse-checkout add benchmarks/metaroom_2023/1.0`(1.0만, ≈ 3.1 GB).
**git 밖 파일:** 저장소 `setup.sh`가 sciebo의 `large_models.zip`에서 받아 옮기는 망이 있다 — instances.csv가 가리키지만 git에 없는 onnx:
vggnet16_2022 1개(전부), cgan2026 1개, challenging_certified_training_2026 3개(`results/benchmarks_2026_size.csv`의 `onnx_not_in_git`).
이것은 받지 않았다(zip 크기 미확인). 지원 판별 표: `python scripts/tools/support_table.py --out results/support_table_9f_v2.csv --per-bench-timeout 1800` → `results/support_table_9f_v2.csv`(v1 `support_table_9f.csv`는 1차 탐침의 부분 결과).

## toy (저장소에 포함되는 것은 생성 스크립트뿐)

```bash
python benchmarks/toy/make_toy.py
```

`benchmarks/toy/toy2x2.onnx`와 `toy2x2_eps025.vnnlib`를 만들고 onnxruntime으로 x=(0.25, 0)에서 m=0.10을 출력한다(05 §5 예 1). 테스트는 같은 함수로 임시 폴더에 직접 생성한다.
