# 🔍 Studies, comparisons and reasons

**You will** answer a question that needs several runs, with one approval.
**You need** [PAMI and a language model](setup.md). The buttons for comparing and explaining also work without a model.

## You need not know the kind of pattern

Say what you want to know. The agent works out the kind of pattern from the conversation and from your data, and tells you which one it chose:

| You write | The agent looks for |
|---|---|
| *What do my customers buy together?* | frequent patterns |
| *What happens again and again, every few hours?* | periodic patterns |
| *Which products bring the most money together?* | high-utility patterns |
| *What do people do next?* | sequential patterns |

If you name a kind yourself, it uses yours.

## One question, several runs

> Which products are bought together more often in April than in March?

This needs two datasets and more than one run. The agent proposes a **study**: a plan with every run, its thresholds and its reason. Nothing starts before you click **Execute all runs**. You can stop it at any time.

![A study of three runs in the browser, with the number of patterns of each run](images/study.png)

Then click **Explain the results**. The agent compares the runs and answers your question.

**Save as** writes a report as a Word file, a web page, a notebook or Markdown. It holds your question, the data, every run, the patterns, the comparisons, the limits, and the Python code that repeats the runs. PAMI computes all tables. The text of the language model has a section of its own.

## Compare two results

Choose **Compare with ...** below a result. You see which patterns are in both, which only in one, and which became stronger or weaker. For two datasets PAMI compares *shares* of the transactions, so that a longer month is not an advantage.

If two algorithms answered the same question, PAMI tells you whether they agree.

!!! warning "A difference can be chance"

    The comparison shows what is different in your two datasets. It does not test whether the difference is due to chance.

## Why was this pattern found?

Tick one pattern and click **Why was it found?** PAMI goes back to your data and shows how many transactions hold the pattern, the threshold that it had to reach, and how much more often its items occur together than unrelated items would. For data with times you also see the gaps.

## Let another agent use PAMI

Programs such as Claude Code can use PAMI through the Model Context Protocol (MCP). Accept the terms once, then register PAMI with the folder that holds your data:

```bash
python -m PAMI.agent --accept-terms
claude mcp add pami -- python -m PAMI.agent --mcp --data ~/shop
```

The other agent can add files from this folder only. Of a dataset it sees statistics and patterns, not the rows. A document or a table that it adds as domain knowledge is different: it can read that text, row by row, and it can add any such file of the folder. Keep files that it must not read in another folder. Its own language model receives what it reads, so register PAMI only if you may share the patterns with that service. The runs appear in PAMI.gui as a chat.

## In the terminal

`/study S1` starts a proposed study, `/report S1 report.docx` saves its report, `/compare R1 R2` compares two results, and `/why R1 3` explains pattern No. 3.

**Next:** [how to ask](ask.md), or [privacy, cost and trust](trust.md).
