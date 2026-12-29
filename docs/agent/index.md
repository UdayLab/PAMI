# PAMI Agent-AI

**Say what you want to know. An agent plans the work, PAMI finds the patterns, and a checker examines them.**

You need no experience with language models, agents or pattern mining. This is new ground for almost everybody, so every word is explained.

![Animation: a conversation in the browser: a question, a proposed run, the approval, the patterns, and an explanation](images/conversation.gif)

*The run and all numbers are real; the words of the language model were written for this recording.*

## How it works

![Who does what: you ask, the model reads, the agent plans, PAMI counts, the agent checks](images/roles.jpg)

1. **You ask** in your own words, in your own language.
2. A **language model** reads your sentence and fills in a form: which kind of pattern, and from which number on.
3. The **agent** checks the form, tries the suitable algorithms on a part of your data, and shows you a plan.
4. After your *yes*, an algorithm of **PAMI** counts the patterns, on your computer.
5. A separate **checker** examines the result, and you can have it explained.

The framework behind these steps is called **CertiPAMI**, *Certified PAttern MIning*. It reads your question twice, and lets a result pass as *certified* only after an exact check. [How it works inside](framework.md)

The language model does what it is good at, reading and writing. It never counts, because counting is what language models are bad at.

## Choose your path

![Four levels: beginner, intermediate, master, expert](../img/tutorial/levels.jpg)

<div class="grid cards" markdown>

-   **🌱 Beginner**

    "I have never programmed."

    You click and write in the browser.

    [Begin in the browser](browser.md)

-   **🚀 Intermediate**

    "I can type a command."

    You work in the terminal, with a conversation or a single command.

    [Work in the terminal](terminal.md)

-   **🎯 Master**

    "I analyse data with Python."

    You give the agent goals, limits and raw tables.

    [Use the agent in Python](python.md)

-   **🔬 Expert**

    "I do research or develop software."

    You check results of other programs, and connect your own model.

    [Build with it](build.md)

</div>

**Everyone** should read two short pages first: [language models and agents explained](concepts.md), and [install PAMI and get a model](setup.md).

??? question "Do I need a language model at all?"

    No. The agent and all algorithms work without one: you then choose the kind of pattern yourself, in a form or with an option. A language model adds the conversation.

??? question "Does it cost anything?"

    PAMI is free, and so are the models that run on your computer. Services such as Claude, OpenAI or Gemini bill you for their use; PAMI never chooses one of them by itself. See [Privacy, cost and trust](trust.md).
