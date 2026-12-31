# 🚀 Intermediate: the agent in the terminal

<!-- video: agent -->
??? example "Watch the video: The agent and the terminal chat (0:47)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/010_agent.jpg" aria-label="Video: The agent and the terminal chat"><source src="../videos/010_agent.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/010_agent.vtt" default></video>

<!-- /video -->

**You will** use two commands: `PAMI.chat` for a conversation, and `PAMI.agent` for one task from beginning to end.
**You need** [PAMI](setup.md) and [baskets.csv](../files/baskets.csv) in your folder.

| | `python -m PAMI.chat` | `python -m PAMI.agent` |
|---|---|---|
| Is like | talking to an adviser | giving an order |
| Good for | exploring, asking back | a clear task, repeating it, scripts |
| Language model | needed for the conversation | only for requests in words |

## One task: the agent

Without a language model, you name the kind of pattern:

```bash
python -m PAMI.agent --database baskets.csv --family frequentPattern --minSup 12
```

![Animation: the agent shows its plan, the user approves it, and the result follows](../img/readme/pamiAgent.gif)

*A recorded run on a larger database, with 88,125 receipts. Without a `--minSup`, the agent proposes one.*

### Read the plan

```text
Plan: run PAMI.frequentPattern.basic.FPGrowth.FPGrowth on baskets.csv
(60 transactions)
with {'minSup': 12}, at most 300 s and at most 4096 MB. ...
Approve? [y/N]
```

It says which algorithm won the test on your data, with which thresholds it will run, and its limits. Type `y` to start, or press Enter to refuse.

### Read the result

```text
Experiment 20261228T154840-a00240: COMPLETED
Understood as: all patterns of the family frequentPattern, with minSup = 12
Algorithm: PAMI.frequentPattern.basic.FPGrowth.FPGrowth
Patterns: 22 in 0.021 s, peak memory 110.6 MB
Validation: validated, certificate: certified
Report: .../report.md
```

| You read | It means |
|---|---|
| `COMPLETED` | the run has ended and no check has failed |
| `Understood as` | what the agent looked for; if this is not what you meant, the result answers another question, even if it is certified |
| `certified` | the checker found the same patterns by itself: none is missing, none is wrong |
| `validated` without `certified` | the exact check does not cover this pattern or took too long, but all other checks passed |
| `VALIDATION_FAILED` | do not use this result; the report says what is wrong |
| `REQUIRES_USER_INPUT` | something is missing, and the message says what |

Open `report.md`: it holds the plan, the comparison of the algorithms, the patterns and the checks.

### In your own words

With a language model, write a sentence instead of the options:

=== "Ollama"

    ```bash
    python -m PAMI.agent --database baskets.csv "products bought together on at least 12 receipts" --url http://localhost:11434 --model NAME
    ```

    `ollama list` shows the names of your models.

=== "Claude (paid)"

    ```bash
    python -m PAMI.agent --database baskets.csv "products bought together on at least 12 receipts" --anthropic
    ```

=== "Free model of PAMI"

    ```bash
    python -m PAMI.agent --database baskets.csv "products bought together on at least 12 receipts" --local
    ```

    The agent takes a model of PAMI that you have already downloaded. If there is none, it shows the largest one that fits your computer, with its size, and asks before the download. `--model Qwen3.5-4B` chooses a small one.

### Useful options

| Option | Effect |
|---|---|
| `--max-patterns 50` | "find a threshold that gives at most 50 patterns" |
| `--output maximal` | only the largest patterns; also `closed` and `topk` |
| `--significant` | leave out what chance can explain |
| `--memory` | prefer the algorithm that needs the least memory |
| `--again --minSup 20` | the last task once more, with another threshold |
| `--history` | list your earlier experiments |
| `--database postgresql://...` | mine the tables of a [company database](database.md) |
| `--store TABLE` | write the patterns to a new table of that database |
| `--yes` | approve every step, for scripts |

`python -m PAMI.agent --help` shows all of them.

## A conversation: the chat

```bash
python -m PAMI.chat baskets.csv
```

At the first start, PAMI helps you to choose a language model. Then write what you want to know. When the model proposes a run, PAMI shows it and asks you.

Lines that begin with `/` are commands for PAMI itself:

| Command | Effect |
|---|---|
| `/run D1 FPGrowth minSup=12` | run an algorithm without the language model |
| `/patterns R1 coffee` | show the patterns with coffee |
| `/significant R1` | show the patterns that are not due to chance |
| `/stable R1` | show whether the patterns hold in both halves of the data |
| `/recommend D1 frequentPattern` | recommend an algorithm and its values, and say where each value comes from |
| `/neighbours D1` | make the file of neighbours that spatial patterns need |
| `/record R1 R1.zip` | save everything that is needed to repeat the run |
| `/section Bakery` | move this chat into the section *Bakery*; a new name makes a new section |
| `/chats bread` | list the chats that hold this word |
| `/save R1 patterns.csv` | save the result |
| `/prepare D1 transactional` | turn a table into a database, step by step |
| `/models` | choose another language model |
| `/help`, `/quit` | all commands; leave |

A chat that you begin here can be continued in the browser with `python -m PAMI.gui`.

## Check yourself

- [ ] I can say what I approve with `y`.
- [ ] I know the difference between `certified` and `VALIDATION_FAILED`.
- [ ] I can repeat an experiment with another threshold.

**Next:** [how to ask](ask.md), or [the agent in Python](python.md).
