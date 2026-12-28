# 🔬 Expert: build with it

**You will** test programs that a language model has written, connect a model of your own, and use the agent inside other software.
**You need** Python and [PAMI](setup.md).

![The steps of the agent, from the request to the report](../img/readme/pamiSteps.jpg)

## Check a program that a language model has written

Language models write programs that look right. Here is one for *all products bought together on at least 15 receipts*. It runs without an error, and it is wrong in two places. `certifyResult` finds what is missing, without knowing the program:

```python title="check_program.py"
"""Is the result of another program right, for example of one that a language model has written?"""
from itertools import combinations
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import certifyResult

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

receipts = [set(line.split(",")) for line in Path("baskets.csv").read_text().splitlines()]

# A program as a language model might write it. It looks right,
# but it stops at pairs, and it uses > instead of >=.
found = {}
for size in (1, 2):
    for items in combinations(sorted(set().union(*receipts)), size):
        support = sum(set(items) <= receipt for receipt in receipts)
        if support > 15:
            found[items] = support

check = certifyResult(found, "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", "baskets.csv",
                      {"minSup": 15}, sep=",")
print(check["status"])
for items in sorted(map(sorted, check["missing"])):
    print("missing:", ", ".join(items))
```

```text
refuted
missing: apples
missing: bread, butter, milk
missing: bread, coffee
missing: butter, milk
```

`certifyResult` needs only the patterns, the data and the thresholds, so that it also checks other libraries, your own algorithm, or a result from a paper. The name of the algorithm states which definition applies; that algorithm is not run. It covers the 34 kinds of patterns that are sets of items.

## Connect your own model

A model for the agent is a class with one method. Return the text of your model, and PAMI does the rest: it asks for JSON, checks it, and asks again if it is invalid.

```python
from PAMI.agent import ModelProvider, PAMIAgent


class MyModel(ModelProvider):
    name = "my-model"
    remote = True                          # True: the user is asked before anything is sent

    def chat(self, messages, system=None, maxTokens=4096):
        return myService(system, messages)  # your call; it returns a text


agent = PAMIAgent(MyModel())
```

Every server that speaks the *OpenAI chat API* works without a class:

```python
from PAMI.agent import OpenAICompatibleProvider

model = OpenAICompatibleProvider("http://127.0.0.1:8000", model="name-on-the-server")
```

To offer your model in the browser and in the chat to other users as well, publish a small [plugin](https://pami-1.readthedocs.io/en/latest/user_guide/chat.html#adding-a-language-model-with-a-plugin).

## Use the agent as a tool of another agent

If you build an agent of your own, give it `PAMIAgent.run` as a tool, and keep these rules:

1. **Pass on the approval.** `PAMIAgent(approve=function)` calls your function with the plan. Show it to a person.
2. **Do not let a model accept the terms or allow a service** (`acceptTerms`, `allowRemote`). These answers belong to the user.
3. **Return `result.summary()`**, not only the patterns, so that a failed check is seen.
4. **Check the final text** with `checkExplanation`.

## Look inside

| You want | Use |
|---|---|
| all algorithms with their thresholds | `PAMI.agent.registry()` |
| the algorithms for a kind of pattern | `PAMI.agent.compatible("frequentPattern", "closed")` |
| the valid values of a threshold | `python -m PAMI.agent --constraints PFPGrowth` |
| a description of a database | `PAMI.agent.profile("baskets.csv")` |
| earlier experiments | `PAMI.agent.Memory().entries()` |

Every experiment is a folder on your computer:

```text
20261228T154840-a00240/
├── report.md          for people: plan, patterns, checks
├── patterns.jsonl     for programs: one pattern per line
├── manifest.json      versions, computer, checksum of the data
└── ledger.jsonl       every step; each entry holds the hash of the one before it
```

With `manifest.json` and `ledger.jsonl`, a colleague can see how a result came about, and repeat it.

## How the agent works

The [guide to the agent](https://pami-1.readthedocs.io/en/latest/user_guide/agent.html) describes every step, the checks and their limits, and the [API reference](https://pami-1.readthedocs.io/en/latest/api/agent.html) every class.

**Next:** [write your own algorithm](../code/algorithm.md), or [contribute](../code/contribute.md).
