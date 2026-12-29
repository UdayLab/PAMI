# 🎯 Master: the agent in Python

**You will** let the agent choose an algorithm, find a threshold and prepare a table, and check what a language model says about the result.
**You need** [PAMI](setup.md) and a little Python. The programs load the practice data by themselves.

Each program is complete: copy it into a file, or [run all of them in Google Colab](https://colab.research.google.com/github/UdayLab/PAMI/blob/main/docs/agent/agent.ipynb). Only one needs a language model.

## Your first run

You name the kind of pattern, and the agent does the rest: it tests the algorithms, runs the best one and checks the result.

```python title="first_run.py"
"""The agent without a language model: you name the kind of pattern, the agent does the rest."""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent, Policy

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

# "full": the agent starts runs within its limits without asking
agent = PAMIAgent(policy=Policy(autonomy="full"))
result = agent.run(database="baskets.csv",
                   spec={"family": "frequentPattern", "parameters": {"minSup": 20}})

print("State:      ", result.state)
print("Certificate:", result.validation["certificate"])
patterns = [(measures[0], sorted(items)) for items, measures in result.getPatterns().items()]
for support, items in sorted(patterns, key=lambda pattern: (-pattern[0], pattern[1])):
    print(support, "receipts:", ", ".join(items))
```

```text
State:       COMPLETED
Certificate: certified
36 receipts: bread
32 receipts: bread, butter
32 receipts: butter
29 receipts: milk
24 receipts: coffee
23 receipts: coffee, sugar
23 receipts: sugar
```

`spec` is the specification, the form that a language model would fill in for you. `Policy(autonomy="full")` lets the agent start without asking. Without it, the agent shows its plan in the terminal and waits for your `y`.

## A request in words

How does a language model take part? This program shows it without a download: `ToyModel` stands in for a real model, and understands just one kind of sentence.

```python title="ask_in_words.py"
"""A request in words, without downloading a language model.

ToyModel stands in for a language model. It understands only one kind of sentence, but the
agent treats it like a real one: it sends the request and the statistics of the data, and
gets back a specification, never patterns."""
import re
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import ModelProvider, PAMIAgent, Policy

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")


class ToyModel(ModelProvider):
    name = "toy"
    remote = False                             # nothing leaves this computer

    def structured(self, messages, schema, system=None, maxTokens=4096):
        words = messages[-1]["content"]
        number = re.search(r"at least (\d+) receipts", words)
        return {"family": "frequentPattern", "output": "all", "primary": "runtime",
                "parameters": [{"name": "minSup", "value": int(number.group(1))}] if number else [],
                "missing": [] if number else ["minSup"], "goal": None,
                "significant": False, "alpha": None, "previous": False}


agent = PAMIAgent(ToyModel(), Policy(autonomy="full"))
question = "Which products are bought together on at least 20 receipts?"
result = agent.run(question, database="baskets.csv")

print("The model understood:", result.spec["family"], result.parameters)
print("PAMI computed:      ", len(result.getPatterns()), "patterns")
print("The checker says:   ", result.validation["certificate"])
```

```text
The model understood: frequentPattern {'minSup': 20}
PAMI computed:       7 patterns
The checker says:    certified
```

The model returned only a form. The seven patterns were found and checked by PAMI.

## Ask a real language model

```python title="ask_a_model.py"
"""A request in words to a real language model. Choose the model on the command line:

    python ask_a_model.py local                          the free model that PAMI has downloaded
    python ask_a_model.py http://localhost:11434 NAME    Ollama; "ollama list" shows the names
    python ask_a_model.py claude                         Claude; paid, needs "pip install anthropic"
"""
import sys
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import AnthropicProvider, LocalProvider, OpenAICompatibleProvider, PAMIAgent

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

choice = sys.argv[1] if len(sys.argv) > 1 else "local"
if choice == "local":
    model = LocalProvider()
elif choice == "claude":
    model = AnthropicProvider()
else:
    model = OpenAICompatibleProvider(choice, model=sys.argv[2] if len(sys.argv) > 2 else "default")

agent = PAMIAgent(model)                       # it shows its plan and waits for your "y"
question = "Which products are bought together on at least 20 receipts?"
result = agent.run(question, database="baskets.csv")

print("The model understood:", result.spec)     # always read this line
print(result.summary())
```

- `local` uses a model of PAMI that is already on your computer. If there is none, it downloads the largest one that fits in the free memory, without a question: up to 60 GB. `LocalProvider(model="Qwen3.5-4B")` chooses a small one, of at most 4.5 GB.
- Before the first request to a service such as Claude, PAMI asks for your permission.
- Print `result.spec` and read it. It is the only place where a misunderstanding can hide.

## A raw table, a goal, and no chance results

A table from a spreadsheet, no idea of a good threshold, and the wish for patterns that mean something: tell the agent all three.

```python title="raw_table.py"
"""A table from a spreadsheet, one product per line: the agent proposes every change, and you decide."""
import textwrap
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent

# the practice data: 213 rows, one for each product on a receipt
if not Path("sales.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "sales.csv", "sales.csv")


def approve(request):
    """Called before every step that needs your permission. Return False to refuse the step."""
    print("-", textwrap.shorten(request["summary"], 150, placeholder=" ..."))
    return True


result = PAMIAgent(approve=approve).run(database="sales.csv", spec={
    "family": "frequentPattern",
    "goal": {"minPatterns": 10, "maxPatterns": 25},     # "I want 10 to 25 patterns"
    "significant": True})                               # leave out what chance explains

print(result.state, "with", result.parameters)
for items in sorted(map(sorted, result.getPatterns())):
    print(", ".join(items))
```

```text varies
- Preparation of sales.csv, step 1 (first line): The first line names the 5 columns receipt, day, product, quantity, price, and is not a row of the ...
- Preparation of sales.csv, step 2 (transactions): The 213 rows are grouped by receipt into 60 transactions of the items in the column product. The ...
- Plan: run PAMI.frequentPattern.basic.Apriori.Apriori on .../database.txt (60 transactions) ...
COMPLETED with {'minSup': 7}
bread, butter
coffee, sugar
fish, rice
```

The agent asked before each step, tried several thresholds, and kept the three habits of the customers that chance does not explain.

![Animation: the agent prepares a table in two steps, asks for approval, and finds 62 patterns, 3 of them significant](../img/tutorial/master.gif)

## Only the patterns that you want to see

Thresholds decide what a pattern is. Conditions select from the finished answer: patterns with certain items, of a certain length, or only the strongest.

```python title="conditions.py"
"""Only the patterns with bread that have two or three items; the complete result is checked first."""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent

if not Path("sales.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "sales.csv", "sales.csv")

result = PAMIAgent(approve=lambda request: True).run(database="sales.csv", spec={
    "family": "frequentPattern",
    "parameters": {"minSup": 12},
    "conditions": {"items": "bread", "minLength": 2, "maxLength": 3}})

print(result.state)
for items, values in sorted(result.getPatterns().items(), key=lambda pattern: (-pattern[1][0], sorted(pattern[0]))):
    print(", ".join(sorted(items)), values[0])
```

```text varies
COMPLETED
bread, butter 32
bread, milk 16
bread, butter, milk 15
bread, coffee 15
bread, coffee, sugar 14
bread, sugar 14
bread, butter, coffee 13
bread, butter, sugar 12
```

| Condition | Meaning |
|---|---|
| `"items": "bread, milk"` | with bread and with milk |
| `"items": "bread \| butter"` | with bread or with butter |
| `"items": "bread, -milk"` | with bread, without milk |
| `"items": "only: bread, milk"` | of no other items than these |
| `"minLength": 2`, `"maxLength": 3` | of two or three items |
| `"top": 10` | the ten strongest, and those equal to the tenth |

In your own words, it is simply: *Which products are bought together with bread in at least 12 receipts? Only groups of two or three products.*

The agent checks the complete answer first and selects afterwards. If no item has the name that you give, it says so instead of showing an empty answer. It cannot leave out rows of your file, such as all orders except those of May: prepare a file with the rows that you want.

## Check what a model writes

Did you ask a chatbot to explain your result? Compare its numbers with the result:

```python title="check_text.py"
"""Does the explanation of a language model agree with the result?"""
from pathlib import Path
from urllib.request import urlretrieve

from PAMI.agent import PAMIAgent, Policy, checkExplanation

# the practice data: 60 receipts of a small shop
if not Path("baskets.csv").exists():
    address = "https://raw.githubusercontent.com/UdayLab/PAMI/main/tutorial/data/"
    urlretrieve(address + "baskets.csv", "baskets.csv")

result = PAMIAgent(policy=Policy(autonomy="full")).run(
    database="baskets.csv", spec={"family": "frequentPattern", "parameters": {"minSup": 20}})

explanation = ("Bread and butter are bought together on 32 receipts. "
               "Coffee and sugar are on 29 receipts.")
outcome = checkExplanation(explanation, result)

print(outcome["status"])
for number in outcome["numbers"]:
    print(number["status"], "|", number["sentence"])
```

```text
unsupported
supported | Bread and butter are bought together on 32 receipts.
unsupported | Coffee and sugar are on 29 receipts.
```

The second sentence is wrong: coffee and sugar are on 23 receipts.

## How much may the agent do alone?

```python
from PAMI.agent import PAMIAgent, Policy

careful = PAMIAgent(policy=Policy(autonomy="manual"))       # asks before every run
normal = PAMIAgent()                                        # shows the plan and asks once
alone = PAMIAgent(policy=Policy(autonomy="full",            # does not ask, but keeps to limits:
                                maxSeconds=60,              # one minute
                                maxMemoryMB=2048))          # 2 GB
```

Changes to your table are asked for in every mode, and so are graphics cards and clusters.

## What you get back

| | |
|---|---|
| `result.state` | `COMPLETED`, or why not; the reason is in `result.reason` |
| `result.getPatterns()` | the patterns with their measures |
| `result.spec`, `result.parameters` | what was understood, and the thresholds that were used |
| `result.validation` | the checks, with the `certificate` |
| `result.summary()` | all of it in a few lines, with the place of the report |

## Check yourself

- [ ] I can say what the language model does in `ask_in_words.py`, and what it does not do.
- [ ] I know which decisions I leave to the agent with `autonomy="full"`.
- [ ] I read `result.spec` before I use a result.

**Next:** [build with it](build.md), or [find another kind of pattern](../patterns/index.md).
