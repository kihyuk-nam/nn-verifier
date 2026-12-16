**English** | [한국어](README.ko.md)

# nn-verifier

A prototype neural network verifier. It takes an ONNX model and a VNN-LIB property and decides whether the property holds for every point of the input region.

- **Abstraction (bound propagation)**: IBP, CROWN (+ α, β), zonotope
- **Branch-and-bound (BaB)**: activation split, input split
- **Falsification**: FGSM · PGD · APGD attacks, candidate-point checks, local search
- **Counterexample recheck**: a counterexample is reported as `falsified` only after it is confirmed on the original model with a pinned onnxruntime version
- **Input / output**: [VNN-COMP](https://github.com/VNN-COMP) conventions (`scripts/run_instance.sh`, `out.txt`), VNN-LIB 1.0 and 2.0 (single network)
- Bound propagation is implemented directly on PyTorch tensor operations. The optional dependency `auto_LiRPA` is used only as a cross-check engine (`THIRD_PARTY_NOTICES.md`).

There are five verdicts: `verified` · `falsified` · `unknown` · `timeout` · `error`. A failed search or an exhausted budget is never `verified`.

## Quick start

```bash
git clone https://github.com/kihyuk-nam/nn-verifier && cd nn-verifier
python3 -m venv .venv
.venv/bin/python -m pip install -r envs/requirements.txt      # Python 3.11+

# Build a small example (2 inputs, 2 ReLUs) and verify it
.venv/bin/python benchmarks/toy/make_toy.py
PYTHONPATH=src .venv/bin/python -m nn_verifier.run \
    benchmarks/toy/toy2x2.onnx benchmarks/toy/toy2x2_eps025.vnnlib \
    --timeout 60 --json result.json --vnncomp-out out.txt
# → verified (all_cases) … / out.txt: unsat
```

- Installation details and the VNN-COMP scripts: [`docs/INSTALL.md`](docs/INSTALL.md)
- Getting the benchmarks: [`benchmarks/README.md`](benchmarks/README.md)
- Running on Colab: [`colab/nn_verifier_quickstart.ipynb`](colab/nn_verifier_quickstart.ipynb)
- Open items: [`TODO.md`](TODO.md)
- Tests: `PYTHONPATH=src .venv/bin/python -m pytest` (tests that need benchmark files are skipped when the files are absent)

## Running the benchmarks

Benchmarks are run one at a time and resume where they stopped. The 24 measured benchmarks fall into two sets by the device of the original measurement: 19 on CPU and 5 on a Colab T4 GPU. Pick a combination in this order of preference:

| Priority | CPU set (19) | GPU set (5) |
|---|---|---|
| 1 (default) | your PC: `python scripts/run_benchmarks.py --group cpu` | [`colab/benchmarks_gpu5.ipynb`](colab/benchmarks_gpu5.ipynb) |
| 2 | [`colab/benchmarks_cpu19.ipynb`](colab/benchmarks_cpu19.ipynb) | [`colab/benchmarks_gpu5.ipynb`](colab/benchmarks_gpu5.ipynb) |
| experimental | either of the above | [`colab/benchmarks_cpu_extra5.ipynb`](colab/benchmarks_cpu_extra5.ipynb) (the GPU set on CPU; never measured) |

- Combination 1 is how the numbers in `docs/RESULTS.md` were measured. Combination 2 needs no PC, but Colab CPUs are slower and more instances can time out.
- `python scripts/run_benchmarks.py --list` shows every benchmark with its instance count and time budget; `--bench a,b` runs selected ones.
- Scoring is not included. Details, time budgets and caveats: [`docs/REPRODUCE.md`](docs/REPRODUCE.md) (Korean).

## Documentation

The documents below are written in Korean.

| Document | Content |
|---|---|
| [`docs/overview.md`](docs/overview.md) | Design overview — requirements, design, implementation, experimental results, future work |
| [`docs/code-spec.md`](docs/code-spec.md) | Code specification — modules, signatures, test names |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Supported operators and self-measured benchmark results |
| [`docs/REPRODUCE.md`](docs/REPRODUCE.md) | How to run the benchmarks — combinations, time budgets, platform notes |
| [`docs/GLOSSARY.md`](docs/GLOSSARY.md) | Glossary |

## Correctness principles

These principles take priority over the code. "개발 규칙 §2-N" in code comments refers to item N below.

1. A failed search or an exhausted budget is never `verified`. `unknown` and `timeout` carry a reason code.
2. A counterexample is not `falsified` until it passes the recheck (onnxruntime, original model, original input box, original violated term). A point produced by an attack is only a candidate.
3. The lower bound L must guarantee m(x) ≥ L for every x in the input region B. Tests compare it against grid minima and LP values.
4. `Objective(C, d)` means m(y) = maxᵢ(Cᵢ·y − dᵢ), and `verified` ⇔ m > 0 for every x.
5. The gap between the real-valued model and float32 execution cannot be removed. The arithmetic that was applied is recorded in `scope.arithmetic`.
6. Agreement with other tools is a check, not a proof.

## Limitations

- **This is a prototype.** Do not use it as the basis for certification or a safety assurance.
- Scope of soundness: the model runs in float32 and no directed rounding is used. The arithmetic that was applied is recorded in `scope.arithmetic` of each result.
- The scores in `docs/RESULTS.md` are **self-measured and unofficial**. They are not official competition results.
- Relaxations for Transformer-family operators (Softmax, LayerNorm, GELU, …) are not supported. See `docs/RESULTS.md` for the supported operators.
- The reference platform is Windows + Python 3.12 + the pinned versions in `envs/requirements.txt`. On other platforms, numbers can differ within tolerance.

## Internal identifiers

Identifiers such as `HANDOFF-nn`, `H-nn`, `DECISIONS -nnn`, `EXPERIMENTS #…`, "순서 N" and "개발 규칙 §N" in code comments and documents refer to internal development records that are not part of this repository. Literature references are given in the Basis block of each module docstring.

## License

[Apache License 2.0](LICENSE). Third-party notices: [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
