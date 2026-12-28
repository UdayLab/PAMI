# How to ask

A language model reads what you *write*, not what you *think*. A good request leaves little to guess.

![A good request has four parts: what a line is, what you look for, from when on it counts, and what you leave out](images/request.jpg)

## Better, step by step

| Request | What happens |
|---|---|
| "Analyse my data." | The model has to ask you what you want |
| "Find patterns." | It has to guess the kind of pattern, and to propose a threshold |
| "Which products are often bought together?" | The kind is clear. *Often* is not a number: PAMI proposes one, or asks |
| "Each line is a receipt. Which products are bought together on at least 20 receipts?" | Everything is clear |

You may leave out a number on purpose. Say so: *"I do not know a good limit. Propose one that gives 20 to 50 patterns."*

## Sentences to copy

Replace the words in your field. The third column names what the model should understand: **compare it with the card or the plan before you approve.**

| You want to know | Write | It should become |
|---|---|---|
| what occurs together | "Which products are on at least 30 receipts together?" | frequent pattern, `minSup` 30 |
| only the essentials | "... Show only the largest groups." | the same, maximal |
| no repetition | "... Leave out groups that a larger group with the same number of receipts already covers." | the same, closed |
| what belongs together | "Which products are on at least 20 receipts together, and all-confidence at least 0.5?" | correlated pattern, `minSup` 20, `minAllConf` 0.5 |
| what returns regularly | "Which alarms occur at least 10 times, and never pause for more than 24 hours?" | periodic-frequent pattern, `minSup` 10, `maxPer` 24 |
| what earns the most | "Which groups of products earn at least 1,000 in total?" | high-utility pattern, `minUtil` 1000 |
| what is likely, with uncertain data | "Which species are expected together at 25 or more places?" | uncertain frequent pattern, `minSup` 25 |
| what follows what | "Which pages do at least 100 visitors open one after the other?" | sequential pattern, `minSup` 100 |

Pictures of all kinds are in [Which patterns can PAMI find?](../patterns/index.md) If you know the name, use it: *"periodic-frequent patterns with minSup 10 and maxPer 24"* is the clearest request of all.

## Numbers: count or share?

- "on at least **30 receipts**" is a count.
- "on at least **5% of the receipts**" is a share.

PAMI writes a count as `30` and a share as `0.05`. A `1` means *one receipt*, and `1.0` means *all receipts*.

## Afterwards

| You think | Write |
|---|---|
| too many patterns | "Raise the limit to 40 receipts." |
| too obvious | "Which of them are not due to chance?" |
| I do not understand it | "Explain the third pattern with an example." |
| is that true? | "Which numbers support this?" |

## What not to ask

- **"Why do customers do that?"** Patterns show what occurs together, not why. A model will happily invent a reason.
- **"What will happen next month?"** PAMI describes the data that you have, and does not predict.
- **"Look at receipt 17."** The model cannot see the rows of your data. Open the file yourself.

!!! tip "If the model misunderstands you"

    Refuse the run and say what is wrong: *"No, I meant pauses between the alarms, not the number of alarms."* If it happens often, choose a larger model.
