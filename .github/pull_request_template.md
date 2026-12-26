## Summary

<!-- What does this pull request change, and why? Link the issue it addresses, e.g. "Fixes #123". -->

## Type of change

- [ ] Bug fix
- [ ] New algorithm
- [ ] Improvement to an existing algorithm (speed, memory, pruning)
- [ ] Documentation only
- [ ] Other:

## How it was verified

<!-- Tests run, databases compared, and for an algorithm change how its output was checked (e.g. against a
brute-force enumeration on random databases, or against another algorithm of its family). For a performance change,
give the runtime, memory and number of candidates before and after. -->

## Checklist

- [ ] `python -m pytest tests` passes, and a regression test is added for a bug fix.
- [ ] `python -m PAMI.benchmark.check --changed origin/main` passes for the algorithms changed.
- [ ] `python tools/docstrings/lint.py` and `python tools/docstrings/run_doctests.py` pass for the files changed.
- [ ] Docstrings (Parameters, Notes, How it works, References, Examples) describe the changed behaviour.
- [ ] The public interface is unchanged, or the change is deprecated with a warning and listed in "Recent Updates" of the README.
- [ ] Only published work is cited.

See [CONTRIBUTING.md](https://github.com/UdayLab/PAMI/blob/main/CONTRIBUTING.md) for details.
