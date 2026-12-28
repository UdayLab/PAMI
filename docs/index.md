---
hide: [navigation, toc]
title: PAMI Agent-AI
---

<div class="pami-hero" markdown>

# Find the patterns in your data. Just ask.

PAMI is a free Python library with 159 algorithms that find what occurs together in data: on receipts, in sensors, on maps, in networks. **PAMI Agent-AI** adds an agent and a conversation, so that you can begin with a question instead of an algorithm.

[Start in ten minutes](start/index.md){ .md-button .md-button--primary } [Discover Agent-AI](agent/index.md){ .md-button } [Write code with PAMI](code/index.md){ .md-button }

</div>

<div class="pami-wide" markdown>

![Animation: in the browser, a user asks what customers buy together, approves the proposed run, sees 22 patterns, and asks what can be learned about sugar](agent/images/conversation.gif)

*PAMI in the browser. The run and all numbers are real; the words of the language model were written for this recording.*

</div>

## Where do you want to begin?

<div class="grid cards" markdown>

-   :material-hand-wave:{ .lg } **I am new to all of this**

    What a pattern is, how to install PAMI, and your first result, without any code.

    [Start here](start/index.md)

-   :material-robot-happy:{ .lg } **I want to use an agent or an LLM**

    No previous knowledge needed: the ideas, the set-up, and a path for your level.

    [PAMI Agent-AI](agent/index.md)

-   :material-image-search:{ .lg } **I have a question to my data**

    A picture for each of the 47 types of patterns, and small examples to check by hand.

    [Find your pattern](patterns/index.md)

-   :material-code-braces:{ .lg } **I write code**

    Use PAMI in programs, write your own algorithm, connect your own language model.

    [For coders](code/index.md)

</div>

## Three ways to the same patterns

=== "Ask"

    ```bash
    python -m PAMI.gui
    ```

    Your browser opens. Add a file, choose a language model, and write what you want to know.

=== "Delegate"

    ```bash
    python -m PAMI.agent --database baskets.csv --family frequentPattern --minSup 20
    ```

    The agent tests the algorithms on your data, shows you a plan, runs it after your *yes*, and checks the result. No language model is needed.

=== "Program"

    ```python
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

    miner = FPGrowth("baskets.csv", minSup=20, sep=",")
    miner.mine()
    print(miner.getPatternsAsDataFrame())
    ```

    Three lines, the same for all algorithms.

## What makes it different from asking a chatbot?

![Who does what: you ask, the model reads, the agent plans, PAMI counts, the agent checks](agent/images/roles.jpg)

A chatbot that is asked for patterns may guess. In PAMI, the language model only *reads your request*. Tested algorithms do the counting, on your computer, and you approve each run before it starts.
