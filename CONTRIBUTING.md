# Contributing to ConceptFlow

Thank you for your interest in ConceptFlow. Questions, bug reports, ideas and
code are all welcome. Everyone taking part is expected to follow the
[code of conduct](CODE_OF_CONDUCT.md).

## Getting help and reporting problems

Use the [GitHub issues](https://github.com/anuragxorma/conceptflow/issues)
for questions, bug reports and feature requests. For a bug, please include:

- what you did, ideally as a few lines of code that reproduce it (a small
  context is enough; `conceptflow.datasets` has ready-made ones);
- what happened and what you expected;
- your ConceptFlow, Python and scikit-learn versions
  (`python -c "import conceptflow, sklearn, sys; print(conceptflow.__version__, sklearn.__version__, sys.version)"`).

Please report security problems privately, as described in
[SECURITY.md](SECURITY.md), not in a public issue.

## Setting up

```bash
git clone https://github.com/anuragxorma/conceptflow.git
cd conceptflow
uv sync --group docs
```

[uv](https://docs.astral.sh/uv/) creates `.venv` from the committed `uv.lock`,
with the `dev` and `docs` dependency groups from `pyproject.toml`. Run
anything inside that environment with `uv run`.

ConceptFlow needs Python 3.12 or newer.

## Checks

Before proposing a change, run:

```bash
uv run pytest                    # the test suite, including scikit-learn's estimator checks
uv run ruff check src tests examples benchmarks .github/scripts
uv run mkdocs build --strict     # the documentation
```

Changes to the interactive (D3) pages should also pass the browser tests,
which open the pages in headless Firefox. They are skipped unless
Playwright is installed, and need internet access for the D3 and jsPDF
scripts:

```bash
uv run --with playwright playwright install firefox
uv run --with playwright pytest tests/test_browser.py
```

The property-based tests (`tests/test_properties_*.py`, with
[Hypothesis](https://hypothesis.readthedocs.io)) try 100 random contexts per
property. Before a release, or after changing an algorithm, let them try
more:

```bash
HYPOTHESIS_PROFILE=thorough uv run pytest tests/test_properties_*.py
```

`tests/test_cross_library.py` compares the results with the other Python
FCA libraries: fcapy and caspailleur (installed with DimFlux) and concepts
(in the `dev` extra).

The same checks, browser tests included, run automatically on every push and
pull request.

## Guidelines

- **Tests:** every fix comes with a test that fails without it, and every
  feature with tests of its behaviour. Algorithms are best tested against a
  simple reference implementation (the `*_bruteforce` functions, or a direct
  transcription of the definition) on many small random contexts; laws and
  definitions go into the property-based tests, and new features into the
  input matrix of `tests/test_feature_matrix.py`.
- **scikit-learn compatibility:** estimators follow the scikit-learn API and
  are added to `tests/test_check_estimator.py`.
- **Documentation:** public functions and classes have numpy-style
  docstrings. User-facing changes are described in the guide (`docs/`) and
  in `CHANGELOG.md`. Code examples in `docs/` are run by the tests; a line
  `print(x)  # value` checks that `x` prints as `value`.
- **API stability:** changes to the public API follow the
  [deprecation policy](https://conceptflow.readthedocs.io/en/latest/api-stability/).
- **Style:** follow the surrounding code; `ruff` enforces the basics.

## Pull requests

Fork the repository, make your change on a branch, and open a pull request
describing what it changes and why. Small, focused pull requests are easier
to review. By contributing you agree that your contribution is released
under the project's BSD 3-Clause license.
