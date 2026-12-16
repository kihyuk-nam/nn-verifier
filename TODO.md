# TODO

Open items for this repository. Technical future work on the verifier itself is listed in [`docs/overview.md`](docs/overview.md), section 7.

## Documentation

- [ ] Provide English versions (or English summaries) of the documents in `docs/`. The README is in English, but `overview.md`, `code-spec.md`, `RESULTS.md`, `GLOSSARY.md` and `INSTALL.md` are in Korean.
- [ ] Remove the internal record identifiers (`HANDOFF-nn`, `H-nn`, `DECISIONS -nnn`, `EXPERIMENTS #…`, "순서 N") from `docs/code-spec.md`, `docs/GLOSSARY.md`, `docs/INSTALL.md` and `benchmarks/README.md`. They are currently only explained by a note at the top of each file.
- [ ] `docs/overview.md`: the source column of requirements R-16 and R-17 still names internal documents.

## Code

- [ ] Remove or replace the internal record identifiers in code comments and docstrings (`src/`, `tests/`, `scripts/`). No behaviour change.
- [ ] `scripts/tools/`: rename or drop scripts that carry internal work names (`chain_9f.py`, `chain_9alpha.py`, `h15_T1_table.py`, `h20_equiv_v1.py`, `scoring_9f.py`) and update the tests that import them.

## Benchmark runs

- [ ] Run the three benchmark notebooks on Colab (`colab/benchmarks_cpu19.ipynb`, `benchmarks_gpu5.ipynb`, `benchmarks_cpu_extra5.ipynb`). Only a local dry run of the flow was done (small benchmarks, `RECORD = "local"`); the Google Drive and GitHub record paths were never executed.
- [ ] Measure the all-CPU configuration (the five GPU benchmarks on CPU). No current numbers exist; this is the configuration closest to the competition's CPU platform.
- [ ] Add scoring to the run flow (`scripts/tools/scoring_9f.py` needs the organisers' results repository).
- [ ] Fetch the model files that are outside git (cgan2026: 1, challenging_certified_training_2026: 3) in `scripts/run_benchmarks.py`.

## Verification of this release

- [x] Run `colab/nn_verifier_quickstart.ipynb` on Colab, CPU cells 0–3 (2026-12-15: toy verified in 6.2 s, ACAS Xu 1_1 prop_4 verified in 16.8 s).
- [ ] Run the GPU cell (cell 4) of the Colab notebook on a T4 runtime.
- [ ] Run the full test suite on the reference platform (Windows, Python 3.12, pinned versions). The release was tested on Linux / Python 3.13: 656 passed, 42 skipped (mostly benchmarks that were not downloaded).
