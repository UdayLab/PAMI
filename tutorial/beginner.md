# 🌱 Beginner: find patterns by clicking

[Tutorial](README.md) · [Setup](setup.md) · **Beginner** · [Intermediate](intermediate.md) · [Master](master.md) · [Expert](expert.md) · [Help](help.md)

**You will** find out which products are bought together in a small shop, without writing any code.
**You need** PAMI ([Setup](setup.md)) and the file [`baskets.csv`](data/baskets.csv) (open it and click *Download raw file*).

## The idea in one minute

![Animation: five receipts are searched for products that occur together](../images/pamiMining.gif)

A shop keeps its receipts. If bread and butter are on many receipts *together*, the shop has found a **pattern**. The number of receipts that contain the pattern is its **support**. You tell PAMI the smallest support that interests you, the **minimum support** or `minSup`, and PAMI finds every pattern that reaches it.

## Step 1: start PAMI

Open a terminal, activate PAMI (see [Next time](setup.md#next-time)) and type

```bash
python -m PAMI.gui
```

Your browser opens a page. It comes from your own computer, not from the Internet. The first time, read the notice and click **I accept**.

## Step 2: add the data and run

![Animation: baskets.csv is added, FPGrowth is chosen with minSup 12, and 22 patterns appear, which are then searched and saved](images/beginner.gif)

1. Click **Add dataset** and choose `baskets.csv`.
2. Click **Run an algorithm**.
3. Leave *Patterns* at **Frequent patterns** and choose the algorithm **FPGrowth**.
4. Type `12` into **minSup**. It means "on at least 12 of the 60 receipts".
5. Click **Run**.

PAMI finds 22 patterns.

## Step 3: read the table

![The table of results with five explanations: the check, the search, the pattern, its length and its support](images/readTable.jpg)

The line *bread, butter: 32* says that 32 of the 60 receipts contain both. That is more than half of all customers.

**Try it:** type `coffee` into the search box. Which product is almost always bought with it?

<details>
<summary>Answer</summary>

Sugar. Coffee is on 24 receipts, and 23 of them also have sugar.
</details>

## Step 4: save the patterns

Choose `csv` or `xlsx` beside the button **Save**, and click it. You can open a csv file with Excel, Numbers or LibreOffice. For `xlsx`, PAMI needs the extra `formats` ([Setup](setup.md#optional-extras)).

## Step 5: change the minimum support

Run the algorithm again with another `minSup`:

![Bar chart: the number of patterns grows from 3 at minSup 30 to 1,199 at minSup 1](images/thresholds.jpg)

A high value gives a few strong patterns. A low value gives very many, and most of them are chance. **Begin high and go down slowly.**

## Step 6: use a table from a spreadsheet

Many files have one product per line, such as [`sales.csv`](data/sales.csv) with its columns *receipt, day, product, quantity, price*. PAMI turns such a table into receipts for you:

![Animation: sales.csv is added and prepared in two steps that the user approves](images/prepare.gif)

1. Click **Add dataset** and choose `sales.csv`.
2. Click the name of the dataset above the text field, and then **Prepare**, twice.
3. Read each step and click **Approve**.

The result is a new dataset. Your file is not changed.

## Step 7 (optional): talk to PAMI

With a language model you can write "What do my customers buy together?" instead of choosing everything yourself. Click **Language models** to add one. A local model is free but needs much disk space and memory; services such as Claude, OpenAI or Gemini need an account and may cost money. PAMI asks you before it sends anything to a service, and never sends the lines of your file. The [main page](../README.md#chat-with-your-data) lists the choices.

## Check yourself

- [ ] I can add a file and run an algorithm.
- [ ] I can say what a support of 32 means.
- [ ] I know what happens when I lower `minSup`.
- [ ] I have saved a table of patterns.

**Next:** practise with exercises 1 to 3 of the [exercises](exercises.md), or continue with [Intermediate](intermediate.md).
