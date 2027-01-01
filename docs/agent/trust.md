# Privacy, cost and trust

## What does a model get to see?

![Never the rows of your file; after your yes, your words, a description of the data, and some patterns](images/privacy.jpg)

| Your model runs | What leaves your computer |
|---|---|
| nowhere, you work without a model | nothing |
| on your computer | nothing |
| at a service (Claude, OpenAI, Gemini, ...) | your messages and saved notes, the description of the section of the chat, names and statistics of your datasets, outcomes of runs, and the patterns that the model reads |

PAMI asks once for each service before it sends anything, and you can withdraw the permission under **Language models**. With `PAMI.agent`, only your request and summary numbers are sent, such as how many patterns a trial returns and how often some of them occur, but not which items they have. For a [company database](database.md), the names and types of the columns, the keys and the numbers of rows are sent as well, after a question of their own, but no row. If you ask it to explain patterns, it asks a second time, since the model then reads these patterns and what your documents say about their items.

Passages of your documents go to a service only after a permission of their own. If you let PAMI [look items up](meaning.md), the search terms that you approve go to Wikipedia, also with a model on your computer.

!!! warning "Patterns can be confidential, too"

    A pattern such as *diagnosis A, medicine B: 3 patients* says something about people. For health, personal or business secrets, use a model on your own computer, and follow the rules of your organisation.

The [privacy statement](https://github.com/UdayLab/PAMI/blob/main/PRIVACY.md) has the details.

## What does it cost?

| | Price |
|---|---|
| PAMI, the agent, all algorithms | free |
| a model on your computer | free; it needs memory, time and electricity |
| a service | the service bills your account by the amount of text |

A conversation sends the earlier messages again with every question. To keep the cost low, begin a new chat for a new topic, and set a spending limit at the service.

## What can go wrong, and who notices?

| Possible mistake | Who notices |
|---|---|
| The model invents a kind of pattern or a parameter | **PAMI**: it accepts only what exists |
| An algorithm forgets a pattern or counts wrongly | **PAMI**: a checker that shares no code with the algorithms examines the result |
| The model writes a wrong number in its explanation | **PAMI**: every number of an answer about a run is compared with the result |
| The model misunderstands your question | **You**: read the card or the plan before you approve |
| The wrong column of a table was used | **You**: read each step of the preparation |
| A pattern is only chance | **You**, with the help of the test of significance |
| A pattern is taken for a cause | **You**: patterns show *that*, not *why* |

To misunderstand you less often, the agent reads a question twice: at once, and in steps in which it tries its reading on your data. If the two differ, it looks for patterns that only one of them returns and judges these cases. If it is still not clear what you mean, or if a number of your question has no place in the plan, it asks you. [CertiPAMI: how the agent works inside](framework.md) shows it with an example.

The exact checker covers 34 of the 47 kinds of patterns: those that are sets of items. The others are examined by recomputing the measures, by comparing with a plain enumeration on a part of the data, and by a second algorithm where there is one.

!!! example "A right answer to the wrong question"

    You ask for *"products that are bought regularly"* and mean **at regular intervals**. The model reads **often**, and proposes frequent patterns. The result is correct and certified, but it does not answer your question. Only you can see this, on the card: it says *Frequent patterns*, not *Periodic-frequent patterns*.

## Three habits

1. **Before the run**, read the kind of pattern and the thresholds.
2. **After the run**, look for *certified*, or for the line that the result agrees with the definition.
3. **Before you act**, test important patterns for significance, and try your idea on a small scale.

## From your request to a result that can be repeated

In the chat, PAMI keeps the steps between your words and the result visible:

1. **Your conditions.** PAMI lists the limits that you have stated, such as "at least 5%" or "without beer". It keeps a
   condition only if the words and the number are really in your message. The card of a run shows for each one whether the run
   keeps it.
2. **The values that you have not given.** Each comes from trial runs on a sample, from your data, or is only a usual value to
   begin with, and PAMI says which. If only you can know a value, PAMI asks for it.
3. **The algorithm.** The algorithms for the same patterns are compared by runtime and memory on a sample.
4. **Your approval.** Nothing is mined before you agree. The trial runs for a recommendation use short samples of your data on
   your own computer.
5. **The result.** PAMI checks it against the definition of the patterns, and counts the patterns that satisfy your conditions.
6. **Chance and stability.** One test asks whether the items occur together more often than by chance. Another one asks whether
   a pattern falls below your threshold in one half of the data, by more than chance explains.
7. **The record.** *Save the record* gives a zip file with the values, versions, times, checksums, patterns, the limits of the
   result and a program that repeats the run and compares it. The database is not in it, but the names of your files are.

A language model reads your conditions, and it can overlook one. Therefore read the card before you agree.

## Your feedback

After a completed run, PAMI sometimes asks how well it works for you. You can skip the question, or simply go on.

- **Nothing is sent by itself.** An answer opens a page on GitHub that is already filled in. You check it there and submit it with your own GitHub account. The page is public.
- **It holds no data of yours:** only your answer, the program, such as `PAMI.gui`, the versions of PAMI and Python, and the operating system.
- **It is rare:** after the third completed run at the earliest, then at most once in 30 days. Scripts and notebooks are never interrupted.
- **You decide:** choose *Do not ask again*, answer `never` in a terminal, or set `PAMI_FEEDBACK=off`.

To say something at any time, press *Feedback* in the browser chat, write `/feedback` in the terminal chat, or run `python -m PAMI.feedback`.
