# CertiPAMI: how the agent works inside

**CertiPAMI** (*Certified PAttern MIning*) is the framework inside PAMI Agent-AI, the order in which the language model, the algorithms, the checker and you work together. You need not know it to use the agent. This page is for readers who want to know why a result can be trusted, and where it cannot.

![CertiPAMI in five steps: the request is read twice, the run is prepared and planned, you approve it, PAMI mines, an exact checker examines the result, and the result is explained](images/framework.jpg)

There is nothing to install or to switch on: every run of `PAMI.agent` with a request in words follows this order.

## Three parts work together

![Agent-AI in the architecture of PAMI](../img/readme/pamiArchitecture.jpg)

| Part | Its question | What it does |
|---|---|---|
| **Intent handling** | What do you want? | It reads the kind of your message and what the answer must contain, and looks the facts up. A request to mine data is read twice |
| **ReAct** (*reason and act*) | What is missing for the answer? | The language model reasons, calls a tool, reads what the tool returns, and goes on until it can answer |
| **Agentic mining** | Is the result right? | It prepares the data, plans the run, waits for your approval, mines, certifies and explains |

### Which program does what

| | The chats (`PAMI.chat`, `PAMI.gui`) | The agent (`PAMI.agent`) |
|---|---|---|
| You bring | any question or request | a request to mine one dataset |
| Intent | the needs of the message are read before the answer. The draft is compared with them and corrected once | the request is read twice, and patterns of your data decide between the readings |
| Before a run | your conditions, such as *at least 10 %* or *without fish*, are listed. Missing thresholds come from trial runs, and the card of the run says where each value comes from | thresholds and algorithm are planned from trial runs |
| ReAct | up to 12 rounds with tools, such as the search in the documentation, exact calculation and the proposal of a run | up to 8 steps, for the second reading only |
| After a run | the result is checked and compared with your conditions, and you see the outcome. You can test whether the patterns hold in both halves of the data, and save a record that repeats the run | the result is checked. If it is refuted, the agent tries up to two other algorithms |

[From your request to a result that can be repeated](trust.md#from-your-request-to-a-result-that-can-be-repeated) describes the steps of the chats. The sections below follow a request through the agent.

## Your request is read twice

Everyday words are vague. *"Every hour"* may mean *never a longer pause than an hour*, or *often again within an hour*. PAMI has a kind of pattern for each. The agent therefore lets the language model read your request in two ways:

| | How the model reads |
|---|---|
| **At once** | It fills in the form: the kind of pattern and the thresholds |
| **In steps** | It looks up definitions, tries its form on your data, sees how many patterns come out, and corrects itself. It has up to eight steps |

If both readings give the same patterns, all is well. If they differ, the data help to decide.

### An example

A machine reports its alarms every hour:

| Hour | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Alarms | heat, smoke | heat, smoke | heat, smoke | heat | heat, smoke | heat, smoke |

You ask: *"Which alarms return within an hour, at least three times?"*

| Reading | Meaning | Patterns |
|---|---|---|
| partial periodic pattern, `minPS` 3, `maxPer` 1 | returns within an hour three times or more; pauses are allowed | {heat}, {smoke}, {heat, smoke} |
| periodic-frequent pattern, `minSup` 3, `maxPer` 1 | occurs three times or more and **never** pauses longer | {heat} |

The pattern {heat, smoke} is a **witness**: only one of the two readings returns it. Instead of comparing two definitions, the model now judges a case: *a group returned within an hour three times, but once it paused for two hours. Does it belong to the answer?* It is asked twice, with the readings in both orders, because a model may prefer what it reads first.

### The review

The reading that remains is examined once more:

- Is there a **similar kind of pattern** that fits better? It is compared in the same way, with witnesses.
- Does **every condition** of your request have a place in the form?
- Did you mean **closed** or **maximal** patterns? These two are often confused.

### When the agent asks you

The agent asks instead of guessing if the two answers contradict each other and nothing else decides, if a number of your request has no place in the form, if a threshold is missing that it may not choose, or if you ask for something that it cannot do.

## Preparation and plan

From here on, no language model is involved until the explanation. A raw table is turned into a database in steps that you approve. The agent then tries the suitable algorithms on small parts of your data and shows you a plan. **Read it before you approve:** this is the moment to notice a misunderstanding.

## Mining

An algorithm of PAMI counts the patterns on your computer, with limits of time and memory.

## The certificate

A small checker that shares no mining code with the algorithms examines the result on the full data. *Certified* means that no pattern is missing, none is wrong and every number is right, for the kind of pattern and the thresholds in the plan. If the check fails, the agent tries up to two other algorithms.

This exact check exists for 34 of the 47 kinds of patterns. [Privacy, cost and trust](trust.md) says how the others are examined.

## The explanation

If you ask for an explanation, every number in it is compared with the result.

## What it cannot do

!!! warning "A certificate is not a promise that you were understood"

    It says that the result is right *for the plan*. If the plan answers another question than yours, the result is certified and still not what you wanted. Two readings make this rarer, but they do not exclude it.

- A **raw table with an unusual layout** may be prepared wrongly. Look at the steps of the preparation, and state the layout with `--prepare` if it was not recognised.
- For a **raw table**, the two readings are compared by their words only, since there is no database yet on which they could be tried.
- Reading twice takes **about three times as many calls** of the language model as reading once. With a model on your computer, this can take minutes. `--read-once` in the terminal and `Policy(explore=False)` in Python read the request only once.

## See it yourself

Every experiment has a folder with the file `ledger.jsonl`. It holds each step: both readings, the trials, how many witnesses were judged and what the model answered, the plan, your approval and the certificate.

**Next:** [how to ask](ask.md), or [privacy, cost and trust](trust.md).
