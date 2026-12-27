# Contributing to PAMI

Thank you for helping to improve PAMI. Everyone who takes part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Contributions of every kind are welcome: bug reports, fixes, new algorithms,
documentation, notebooks and test cases. This page explains how to set up a development copy, what a pull request
must contain, and which checks it must pass.

## Reporting a bug or proposing a feature

Open an issue at <https://github.com/UdayLab/PAMI/issues>. A bug report is most useful when it contains

- the PAMI version (`pip show pami`), the Python version and the operating system;
- a minimal example: a database of a few transactions (in the issue, or as a DataFrame in the code), the thresholds
  and the call that fails;
- the output you expected, the output you got, and the full error message if there is one.

For a wrong result, state which pattern is missing or extra, with its support (or other measure) computed by hand.

## Setting up a development copy

PAMI needs Python 3.10 or later.

```console
git clone https://github.com/UdayLab/PAMI.git
cd PAMI
pip install -e ".[test,docs]"
```

The `test` extra installs pytest and the optional packages the tests use (pyspark, openpyxl, bitarray); the Spark
tests also need Java. The GPU algorithms need an NVIDIA GPU and `pip install -e ".[gpu]"`; their tests are skipped
without one. The other extras are listed in the installation section of the [README](README.md#maintenance).

With conda, `environment.yml` creates the same environment that continuous integration uses (every CPU dependency,
Spark with its own Java, and the test and documentation tools):

```console
conda env create -f environment.yml
conda activate pami
pip install -e . --no-deps
```

Create a branch from `main` for your change:

```console
git checkout -b fix/short-description main
```

## Adding or changing an algorithm

- **Location.** An algorithm lives in the folder of its family and variant,
  `PAMI/<family>/<variant>/<Algorithm>.py` (for example `PAMI/frequentPattern/basic/FPGrowth.py`), and derives from the
  abstract base class of its family, or from `PatternMiner` or `TabularPatternMiner` of `PAMI/_minerBase.py`, which
  implement every method below except `mine()`; override one only where the output differs. The
  [coder's manual](docs/codersManual/index.md) explains the organisation and the methods every algorithm provides (`mine()`, `getPatterns()`, `save()`, `getPatternsAsDataFrame()`,
  `getRuntime()`, `getMemoryRSS()`, `getMemoryUSS()`, `printResults()`).
- **Candidates and energy.** Every algorithm reports the number of candidates whose measures it tested
  (`getNumberOfCandidates()`), and the energy of a run (`getEnergyConsumed()`); both come from the shared mixins in
  `PAMI/_candidatePatterns.py` and `PAMI/_miningTimeout.py`. Record each tested candidate once with
  `self._recordCandidate(pattern)` (or `self._countCandidates(n)` in a hot loop when candidates are not kept), and
  make sure a candidate that is tested twice is counted once.
- **Correctness.** An algorithm must return the complete and correct set of patterns of its model. Compare it with a
  brute-force enumeration from the definitions on many small random databases (including duplicate transactions,
  equal supports, and thresholds as counts and as proportions), and with the other algorithms of its family. State
  in the pull request how you checked it.
- **Pruning.** A pruning condition must be proved to lose no desired pattern. If you add one, show that the output is
  unchanged and that the number of candidates does not increase.
- **Public interface.** Keep the names, parameters, output formats and messages of existing algorithms. If a change is
  unavoidable, keep the old form working with a `DeprecationWarning` and describe the change in the "Recent Updates"
  section of the README.

## Documentation

Every public algorithm is documented with the PAMI docstring template (NumPy style), whose sections are: summary,
extended summary, Parameters, Attributes, See Also, Notes (the definitions), How it works (the steps, the pruning
conditions and why they are safe, the invariants, and a trace on the running example), References and Examples (a
doctest). The template and its rules are in
[`finalSphinxDocs/contributing/docstrings.rst`](finalSphinxDocs/contributing/docstrings.rst), and the build in
[`finalSphinxDocs/contributing/documentation.rst`](finalSphinxDocs/contributing/documentation.rst).

Cite only published work, with a DOI or a stable URL. Where the code departs from the published algorithm, say so in
How it works.

## Checks before opening a pull request

Run these from the repository root:

```console
python -m pytest tests                             # the test suite
python tools/docstrings/lint.py                    # docstring sections, per family
python tools/docstrings/run_doctests.py            # the examples of every docstring
python -m PAMI.benchmark.check --changed origin/main   # the correctness benchmark, for the algorithms you changed
```

For a pull request that only changes documentation, `python tools/docstrings/check_code_unchanged.py` confirms that
no code changed. To build the documentation, run `python tools/docs/generate_api.py` and then
`sphinx-build -b html finalSphinxDocs finalSphinxDocs/_build/html`.

A single algorithm is checked with `python -m PAMI.benchmark.check PAMI/frequentPattern/basic/FPGrowth.py` (its file)
or `python -m PAMI.benchmark.check PAMI.frequentPattern.basic.FPGrowth.FPGrowth` (its class).

The workflow `.github/workflows/ci.yml` runs the tests in one job per *data group*, the kind of database a test
exercises (`tools/ci/testgroups.py`). To run one group locally, use `python -m pytest --pami-group temporal tests`;
`--pami-groups` lists the groups. A test is assigned by the algorithm it names, by its folder or by its file name;
`@pytest.mark.pami_group("geo")` assigns it explicitly, and `@pytest.mark.gpu` marks a test that needs a real GPU.

Add a regression test for every bug you fix: a small database whose expected result is computed by hand or by brute
force, in the test folder of the family (or in `tests/regression/`).

## Correctness benchmark

The workflow [`correctness-benchmark.yml`](.github/workflows/correctness-benchmark.yml) runs every registered algorithm
against the expected results in `PAMI/benchmark/` on each pull request; an algorithm that does not reproduce them
cannot be merged. New pattern types are registered with `PAMI/benchmark/register.py`; see
[`PAMI/benchmark/README.md`](PAMI/benchmark/README.md). The expected results, the registry and the reference miner
are owned by the maintainers (see `.github/CODEOWNERS`), so a change to them needs a maintainer's review.

## Pull requests

- Keep one topic per pull request, and describe what changed, why, and how it was verified (tests run, databases
  compared, numbers before and after for a performance change).
- Base it on `main`, unless it builds on another open pull request.
- The checks above and the correctness benchmark must pass.

## Licence and citation

PAMI is distributed under the GNU Affero General Public License, version 3 or (at your option) any later version; see
[LICENSE](LICENSE). By contributing, you agree that your contribution is distributed under the same licence. Versions released
before the change of the licence remain available under the GNU General Public License, version 3 or later. If you
use PAMI in research, please cite it as given in [CITATION.cff](CITATION.cff).
