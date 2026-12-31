# 🧭 Search patterns and explain what they mean

**You will** find the patterns of the items that interest you, and let PAMI explain them from your own files.
**You need** [PAMI](setup.md) and a result. A language model writes the explanations; everything else works without one.

## Find the patterns of an item

Write the items into **Patterns with the items** above a result. PAMI suggests names while you type, and a click on an item in the table adds it to the search.

| You write | You get the patterns |
|---|---|
| `bread, milk` | with bread **and** milk |
| `bread \| milk` | with bread **or** milk |
| `bread, -beer` | with bread and **without** beer |
| `only: bread, milk` | of no other items |
| `=bread, milk` | of **exactly** these items |
| `choc*` | with an item that begins with *choc* |
| `*milk*` | with an item that has *milk* anywhere in its name |
| `P0?` | `?` stands for exactly one sign: P01, P02 and so on |
| `bread => milk` | rules from bread to milk, or sequences with bread before milk |

The item `12` finds only the item 12, not 112. If no item has the name that you wrote, PAMI looks for a part of a name and tells you how it understood you.

If nothing is found, click **Why was it not found?** PAMI counts the combination in your data and shows which threshold it misses.

## Tell PAMI what your items mean

Your data come from your own application. PAMI cannot know that `P01` is a sourdough bread, and it never guesses. Click **Domain knowledge** and give it a source:

| Source | Examples |
|---|---|
| A table with one row for each item | a price list, a code book, a list of sensors (csv, tsv, xlsx, json, parquet) |
| Documents about your work | PDF, Word, PowerPoint, web pages, text files, notebooks |
| Subtitles or pictures | srt and vtt files of a video; pictures with text, if the free program `tesseract` is installed |
| Many files at once | a folder or a zip file |
| A link | the address of a web page or of a file on the web |

PAMI finds out by itself which column of a table holds your items.

The files belong to this chat. If several chats need them, make a [section](browser.md#keep-your-chats-in-order) and add the files there: every chat of the section then uses them.

The language model is not trained with your files. PAMI looks up the passages about the items of a pattern, and the model reads and cites them. If your model runs on another computer, PAMI asks you before any passage is sent.

![The patterns with a bakery product and a dairy product, with the names from a price list](images/meaning.jpg)

Now you can search by meaning, too: `bakery, dairy` finds the patterns with an item of each group.

## No files? Look the items up

Choose **Look up the items**. PAMI shows the search terms, and you can change them or leave some out. Only after you click **Send these terms** are they sent to Wikipedia. The articles that it finds are kept with your chat.

This helps for ordinary words such as *green tea*. It cannot explain codes such as `D1024`: nobody but you knows them. An article may also be about another meaning of the word.

## Read an explanation

Ask *Explain the most interesting patterns*. A good answer keeps three things apart:

1. **What PAMI computed**, such as *92 of 200 receipts*. PAMI compares every number with its result.
2. **What your sources say**, with the document and the place, such as *(products.csv, row 1)*. PAMI checks that the place exists and that a quotation stands in the document.
3. **What the model concludes.** This is a possible reason and no fact. Nobody but you can judge it.

!!! warning "Together does not mean because"

    A pattern shows that items occur together. It does not show that one causes the other.

## In the terminal and in Python

In the chat of the terminal, `/patterns R1 bread, -beer` searches, `/why R1 bread, caviar` says why a combination is missing, `/knowledge SOURCE` adds a file, a folder, a zip file or a link, `/section NAME` moves the chat into a section, and `/lookup R1` looks the items up after your yes.

One command does everything:

```bash
python -m PAMI.agent --database shop.txt --family frequentPattern --minSup 0.1 \
    --knowledge products.csv --search "bakery, dairy" --explain --local
```

In Python:

```python
from PAMI.agent import LocalProvider, PAMIAgent

agent = PAMIAgent(LocalProvider())           # without a model, you get the numbers and the sources
result = agent.run(database="shop.txt", spec={"family": "frequentPattern", "parameters": {"minSup": 0.1}})
agent.knowledge(result, ["products.csv", "about_our_shop.zip", "https://example.org/shop"])
found = result.search("bakery, dairy")       # {("P01", "P02"): [92], ...}
print(agent.explain(result, found))
```

An explanation whose numbers or citations are wrong goes back to the model once. If it is wrong again, PAMI leaves it out and tells you so.

**Next:** [studies and comparisons](studies.md), or [privacy, cost and trust](trust.md).
