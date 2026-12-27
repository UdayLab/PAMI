# Benchmark of PAMI.agent

42 requests with known correct answers. A task is solved only if the whole outcome is right: for a mining request,
exactly the patterns that plain enumeration finds (`_truth.py`), with their values. There is no partial credit.

```bash
python -m PAMI.agent.benchmark             # the agent receives the correct specification; no language model is needed
python -m PAMI.agent.benchmark --local     # the local model reads the requests; slow without a GPU
python -m PAMI.agent.benchmark --tasks goal memory-repeat     # some abilities or tasks
```

| Ability | Tasks | A task is solved if |
|---|---|---|
| `request` | 11 | the request gives exactly the right patterns |
| `clarify` | 4 | the agent asks for what is missing or does not fit, and names it |
| `goal` | 5 | a goal such as "10 to 20 patterns" is reached after one approval, or said to be out of reach |
| `validate` | 11 | a right result is confirmed independently of the algorithm, and a wrong one is detected |
| `significance` | 2 | planted patterns are kept and combinations due to chance are left out |
| `explain` | 4 | wrong numbers in an explanation are detected, and right ones accepted |
| `prepare` | 3 | a raw table is prepared, with approval of each step, and mined correctly |
| `memory` | 2 | an earlier experiment can be repeated, shown and deleted |

The tasks were written together with the agent, and most abilities were planned but missing at the baseline. The score
therefore shows progress and protects against regressions; it does not predict the performance on other requests.

## Scores

The tasks of `validate` and `explain` give the agent a specification, so that no language model takes part in them;
the column of the local model counts the other 27 tasks.

| Version of the agent | Without a model | With the local model |
|---|---|---|
| Baseline, 2026-12-27 | 15 of 42 (36%) | 15 of 27 (56%) |
| Goals | 21 of 42 (50%) | |
| Validation of every family | 31 of 42 (74%) | |
| Significance tests | 33 of 42 (79%) | |
| Checked explanations | 37 of 42 (88%) | |
| Preparation of raw tables | 40 of 42 (95%) | |
| Memory across sessions | 42 of 42 (100%) | |
