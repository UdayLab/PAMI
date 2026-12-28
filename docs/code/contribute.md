# Contribute

You do not need to be an expert. Corrected sentences, examples and error reports are as welcome as algorithms.

## Your first pull request

A **pull request** asks the maintainers to take over your change. You need a free [GitHub](https://github.com/) account and [git](https://git-scm.com/downloads).

**1. Get your own copy.** Open [UdayLab/PAMI](https://github.com/UdayLab/PAMI), click **Fork**, and then type, with your account name:

```bash
git clone https://github.com/YOUR-NAME/PAMI.git
cd PAMI
python -m pip install -e ".[test]"
git checkout -b my-change
```

**2. Change something.** An algorithm belongs in `PAMI/<family>/<variant>/<Algorithm>.py`, in one class with the name of the file. Take a neighbouring file as your example.

**3. Test it.** Write a test into the same folder below `tests/`, and run it:

```bash
python -m pytest tests/frequentPattern
python -m PAMI.benchmark.check --changed origin/main
```

![Animation: the correctness benchmark checks FPGrowth, and all 12 cases pass](../img/tutorial/expert.gif)

**4. Send it.**

```bash
git add -A
git commit -m "Say in one line what you changed"
git push origin my-change
```

GitHub then offers the button **Compare & pull request**. Write what you changed, why, and how you checked it. The tests run by themselves, and a maintainer answers.

## Before you send an algorithm

- [ ] It returns **all** patterns of the definition and no others, compared with brute force on random databases.
- [ ] Each pruning rule is proved to lose no pattern.
- [ ] It derives from the abstract class of its family, so that all methods are there.
- [ ] Its documentation follows the [template](https://pami-1.readthedocs.io/en/latest/contributing/docstrings.html), with an example that runs.
- [ ] `CHANGELOG.md` says what is new.

The complete rules are in [CONTRIBUTING.md](https://github.com/UdayLab/PAMI/blob/main/CONTRIBUTING.md).

## Change this website

Each page has a pencil at its top that leads to its text. To see your change on your computer:

```bash
python -m pip install -r docs/requirements.txt
python tools/docs/build_site.py --serve
```
