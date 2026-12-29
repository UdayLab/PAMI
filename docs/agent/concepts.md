# Language models and agents explained

Ten minutes that make everything else easy.

![Four words: language model, agent, PAMI and you](images/words.jpg)

## What is a language model?

A **language model** (LLM, *large language model*) is a program that has learned from very many texts how language continues. Give it a text, and it writes what fits next: an answer, a translation, a summary. ChatGPT, Claude and Gemini are built on language models.

It is good at **reading what you mean**. It is bad at **exact work with data**: asked to count products on 10,000 receipts, it may write a number that merely sounds right. This is called a *hallucination*.

## What is an agent?

An **agent** is a program that reaches a goal in several steps. It decides what to do next, uses tools, looks at what comes out, and asks you when a decision is yours.

| | A chatbot | The agent of PAMI |
|---|---|---|
| You ask for patterns | it writes an answer | it plans a run, and shows you the plan |
| The numbers come from | the language model | an algorithm that has counted your data |
| Your approval | is not asked | is needed before the run |
| Is the result right? | you cannot tell | a separate checker examines it |
| Afterwards | the chat remains | a report with every step remains, which you can repeat |

## From your words to a result

This is what happens to one sentence. You write:

> Which products are bought together on at least 20 receipts?

The language model turns it into a **specification**, a form that a program can check:

```json
{"family": "frequentPattern", "parameters": {"minSup": 20}}
```

- `family` is the kind of pattern. *Bought together often* means a **frequent pattern**.
- `minSup` is the **minimum support**, the smallest number of receipts that counts.

From here on, no language model is involved. The agent tests the algorithms, asks for your approval and runs the best one:

![Animation: the agent shows its plan, the user approves it, and the result follows](../img/readme/pamiAgent.gif)

If a number is missing in your sentence, the model is told not to invent it. The agent then asks you, or proposes a value in its plan that you can refuse.

## Words that you will meet

| Word | Meaning |
|---|---|
| **Prompt** | the text that you give to a language model: your question |
| **Token** | a piece of a word. Services count tokens to compute the price; memory limits are given in tokens too |
| **Local model** | a model that runs on your own computer. It is free, and nothing leaves your computer |
| **Remote model** | a model on the computers of a company, reached over the Internet |
| **Open-weight model** | a model that its makers let you download, such as Qwen or Gemma |
| **API key** | a password that lets a program use a paid service in your name. Keep it secret |
| **Ollama, LM Studio** | free programs that run open-weight models on your computer |
| **Threshold** | a number that decides what counts as a pattern, such as `minSup` |
| **Certificate** | the statement of the checker that no pattern is missing and none is wrong |
| **CertiPAMI** | *Certified PAttern MIning*, the framework of the agent: [how it works inside](framework.md) |

??? question "Has the language model been trained on PAMI or on my data?"

    No. PAMI uses models as they are, and does not train them. In each conversation, PAMI tells the model which tools it may use, and gives it parts of the documentation when it asks for them.

**Next:** [install PAMI and get a model](setup.md).
