---
hide: [navigation, toc]
title: Pattern Mining and Knowledge Discovery
---

![PAMI Agent-AI: Pattern Mining and Knowledge Discovery. A robot genie in a magician's dress with the letters KDD asks: What's your wish? A scientist at a laptop answers: Find valuable patterns. The wand of the genie points at a database named Big Data, in which the pattern beer, diapers lights up. 158 algorithms, 47 pattern families, 34+ synthetic data generators, free and open source. Agentic, ReAct, intent handling, works with LLMs. Five steps: intent understanding, data preparation, algorithm orchestration, pattern mining and validation, explanation and knowledge discovery.](img/readme/newBanner_v4.png)

<div class="pami-hero" markdown>

# PAMI Agent-AI: Pattern Mining and Knowledge Discovery

**Find the patterns in your data. Just ask.**

PAMI is a free Python library with 158 algorithms that find what occurs together in data: on receipts, in sensors, on maps, in networks. **PAMI Agent-AI** adds an agent and a conversation, so that you can begin with a question instead of an algorithm.

[Start in ten minutes](start/index.md){ .md-button .md-button--primary } [Discover Agent-AI](agent/index.md){ .md-button } [Write code with PAMI](code/index.md){ .md-button }

[:fontawesome-brands-youtube: Watch on YouTube](https://www.youtube.com/playlist?list=PLMUdv3JEymlw){ .md-button } [:fontawesome-brands-instagram: Follow on Instagram](https://www.instagram.com/patternmining/){ .md-button }

</div>

<div class="pami-tabs" markdown>

=== "Start"

    **New here? Three steps are enough.**

    1.  **Install.** You need [Python 3.10 or later](start/install.md).

        ```bash
        python -m pip install --upgrade pami
        ```

    2.  **Open.** A page opens in your browser. It comes from your own computer.

        ```bash
        python -m PAMI.gui
        ```

    3.  **Find.** Add the practice data [baskets.csv](files/baskets.csv), choose **FPGrowth**, type `12` into **minSup**, and click **Run**.

    The line *bread, butter: 32* in the result means that 32 of the 60 receipts hold both.

    ![Animation: a file is added, FPGrowth is chosen with minSup 12, and 22 patterns appear, which are searched and saved](img/tutorial/beginner.gif)

    [All steps, slowly](start/index.md){ .md-button .md-button--primary } [The idea in pictures](patterns/learn.md){ .md-button }

=== "Use it"

    Four ways lead to the same patterns. Choose the one that you like.

    === "In the browser"

        ```bash
        python -m PAMI.gui
        ```

        Add a file, choose a language model, and write what you want to know. Or fill in a form, without a language model.

        ![Animation: an example dataset is added, an algorithm is run from a form, and the patterns are searched and saved](img/readme/pamiChat.gif)

        [Beginner: in the browser](agent/browser.md){ .md-button }

    === "In the terminal"

        ```bash
        python -m PAMI.chat baskets.csv
        ```

        The same conversation, without a browser. You see each proposed run and answer *yes* or *no*.

        [Intermediate: in the terminal](agent/terminal.md){ .md-button }

    === "With the agent"

        ```bash
        python -m PAMI.agent --database baskets.csv --family frequentPattern --minSup 20
        ```

        The agent tests the algorithms on your data, shows you a plan, runs it after your *yes*, and checks the result. No language model is needed.

        ![A recorded run: the agent plans, waits for approval, finds 203 patterns and validates them](img/readme/pamiAgent.gif)

        [Master: in Python](agent/python.md){ .md-button }

    === "In Python"

        ```python
        from PAMI.frequentPattern.basic.FPGrowth import FPGrowth

        miner = FPGrowth("baskets.csv", minSup=20, sep=",")
        miner.mine()
        print(miner.getPatternsAsDataFrame())
        ```

        All algorithms are used in this way.

        [First patterns in Python](start/python.md){ .md-button }

=== "Agent-AI"

    **You ask in your own words. PAMI does the counting.**

    ![Who does what: you ask, the model reads, the agent plans, PAMI counts, the agent checks](agent/images/roles.jpg)

    A chatbot that is asked for patterns may guess. In PAMI, the language model only *reads your request*. Tested algorithms do the counting, on your computer, and you approve each run before it starts.

    | Your question | Short answer |
    |---|---|
    | Do I need to know what an agent is? | No. [The ideas are explained from the beginning](agent/concepts.md) |
    | Does it cost money? | Not with a free model on your computer. [How to get one](agent/setup.md) |
    | Who sees my data? | The model never sees the rows. [Privacy, cost and trust](agent/trust.md) |
    | What do I write? | [How to ask](agent/ask.md), with examples |
    | Why can I trust a result? | An exact checker examines it. [CertiPAMI, the framework inside](agent/framework.md) |

    [Discover Agent-AI](agent/index.md){ .md-button .md-button--primary }

=== "Find my pattern"

    **What do you want to know?** Click on the question that is closest to yours.

    === "What occurs together?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | What occurs together often? | [frequent](examples/frequentPatternMining.md) | `FPGrowth` | `minSup` |
        | Only the largest frequent sets? | maximal | `MaxFPGrowth` | `minSup` |
        | What occurs together often *and* belongs together? | [correlated](examples/correlatePatternMining.md) | `CoMine` | `minSup`, `minAllConf` |

    === "What returns regularly?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | What returns at regular intervals? | [periodic-frequent](examples/periodicFrequentPatternMining.md) | `PFPGrowth` | `minSup`, `maxPer` |
        | What returns, with pauses? | [partial periodic](examples/partialPeriodicPatternMining.md) | `PPPGrowth` | `minPS`, `maxPer` |

    === "What earns the most?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | Which sets have the highest value? | [high-utility](examples/highUtilityPatternMining.md) | `EFIM` | `minUtil` |

    === "Where?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | What occurs together in nearby places? | [georeferenced](examples/frequentSpatialPatternMining.md) | `SpatialECLAT` | `minSup`, a file of neighbours |

    === "In which order?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | What follows what? | sequential | `PrefixSpan` | `minSup` |

    === "Unsure data?"

        | You want to know | Pattern | Start with | You choose |
        |---|---|---|---|
        | What occurs together if values are *low* or *high*? | [fuzzy](examples/fuzzyFrequentPatternMining.md) | `FFIMiner` | `minSup` |
        | What occurs together if each item has a probability? | [uncertain](examples/uncertainFrequentPatternMining.md) | `PUFGrowth` | `minSup` |

    [See all 47 types in pictures](patterns/index.md){ .md-button .md-button--primary } [Prepare your data](data/index.md){ .md-button }

=== "Help"

    ??? question "I get no patterns"

        The threshold is too high, or the separator is wrong. Lower `minSup`, and check `sep`: if a whole line is read as one item, the separator does not match the file.

    ??? question "I get far too many patterns, or the run does not end"

        Raise `minSup`, or choose maximal, closed or top-k patterns.

    ??? question "What is the difference between minSup=3 and minSup=0.3?"

        A whole number is a count, and a decimal number is a share: three transactions, or 30% of them.

    ??? question "Does a pattern prove a cause?"

        No. It shows that items occur together, not that one causes the other, and in small data a pattern may be due to chance.

    ??? question "May I use PAMI at work?"

        Yes, under the conditions of its licence, the [AGPL-3.0-or-later](https://github.com/UdayLab/PAMI/blob/main/LICENSE).

    [Help with the agent and the models](agent/help.md){ .md-button } [Ask a person](https://github.com/UdayLab/PAMI/discussions){ .md-button } [Report an error](https://github.com/UdayLab/PAMI/issues){ .md-button }

=== "Cite"

    If PAMI helps your research, please cite the paper:

    > R. U. Kiran, P. Veena, M. Toyoda, M. Kitsuregawa. *PAMI: An Open-Source Python Library for Pattern Mining.* Journal of Machine Learning Research 25(209):1-6, 2024. [Paper](https://jmlr.org/papers/v25/22-1026.html)

    ```bibtex
    @article{pami2024,
      author  = {Rage, Uday Kiran and Pamalla, Veena and Toyoda, Masashi and Kitsuregawa, Masaru},
      title   = {{PAMI}: An Open-Source {Python} Library for Pattern Mining},
      journal = {Journal of Machine Learning Research},
      year    = {2024}, volume = {25}, number = {209}, pages = {1--6},
      url     = {https://jmlr.org/papers/v25/22-1026.html}
    }
    ```

    [Write code with PAMI](code/index.md){ .md-button } [About PAMI](about.md){ .md-button }

</div>

## How PAMI is built

![Architecture of PAMI in four layers. 1: ways to use it, the browser, the chat, the agent, other AI programs and Python code. 2: Agent-AI in three parts. Intent handling reads what you want and asks if something is missing. ReAct reasons, calls a tool and observes the result until it can answer. Agentic mining prepares, plans, waits for your approval, mines, certifies and explains. A language model only reads and advises. 3: the PAMI library with 158 algorithms in 47 pattern families. 4: the data, from files to company databases](img/readme/pamiArchitecture.jpg)

The [framework of the agent](agent/framework.md) explains the second layer step by step.

## See a conversation

<div class="pami-wide" markdown>

![Animation: in the browser, a user asks what customers buy together, approves the proposed run, sees 22 patterns, and asks what can be learned about sugar](agent/images/conversation.gif)

*PAMI in the browser. The run and all numbers are real; the words of the language model were written for this recording.*

</div>
