# TODO

Open items for this repository. Technical future work on the verifier itself is listed in [`docs/overview.md`](docs/overview.md), section 7.

## Documentation

- [ ] Provide English versions (or English summaries) of the documents in `docs/`. The README is in English, but `overview.md`, `code-spec.md`, `RESULTS.md`, `GLOSSARY.md` and `INSTALL.md` are in Korean.
- [ ] Remove the internal record identifiers (`HANDOFF-nn`, `H-nn`, `DECISIONS -nnn`, `EXPERIMENTS #…`, "순서 N") from `docs/code-spec.md`, `docs/GLOSSARY.md`, `docs/INSTALL.md` and `benchmarks/README.md`. They are currently only explained by a note at the top of each file.
- [ ] `docs/overview.md`: the source column of requirements R-16 and R-17 still names internal documents.

## Code

- [ ] Remove or replace the internal record identifiers in code comments and docstrings (`src/`, `tests/`, `scripts/`). No behaviour change.
- [ ] `scripts/tools/`: rename or drop scripts that carry internal work names (`chain_9f.py`, `chain_9alpha.py`, `h15_T1_table.py`, `h20_equiv_v1.py`, `scoring_9f.py`) and update the tests that import them.

## Verification of this release

- [x] Run `colab/nn_verifier_quickstart.ipynb` on Colab, CPU cells 0–3 (2026-12-15: toy verified in 6.2 s, ACAS Xu 1_1 prop_4 verified in 16.8 s).
- [ ] Run the GPU cell (cell 4) of the Colab notebook on a T4 runtime.
- [ ] Run the full test suite on the reference platform (Windows, Python 3.12, pinned versions). The release was tested on Linux / Python 3.13: 656 passed, 42 skipped (mostly benchmarks that were not downloaded).
