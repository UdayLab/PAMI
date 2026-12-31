# Your first ten minutes

<!-- video: whatIsPAMI -->
??? example "Watch the video: What is PAMI? (0:49)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/001_whatIsPAMI.jpg" aria-label="Video: What is PAMI?"><source src="../videos/001_whatIsPAMI.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/001_whatIsPAMI.vtt" default></video>

<!-- /video -->

You need a computer and no previous knowledge. At the end of this page you will have found out what the customers of a small shop buy together.

## 1. The idea

![Animation: five receipts are searched for products that occur together](../img/readme/pamiMining.gif)

A shop keeps its receipts. If bread and butter are on many receipts *together*, the shop has found a **pattern**.

| Word | Meaning | In the shop |
|---|---|---|
| **Item** | one thing that can occur | bread |
| **Transaction** | the items that occur together once | one receipt |
| **Pattern** | a set of items | bread and butter |
| **Support** | in how many transactions the pattern occurs | on 32 receipts |
| **Minimum support**, `minSup` | the smallest support that interests you | "at least 12 receipts" |

You choose the minimum support, and PAMI finds **every** pattern that reaches it. The same idea works for symptoms of patients, words in texts, or sensors that raise an alarm at the same time.

## 2. Install PAMI

Follow [Install PAMI](install.md). It takes a few minutes, and you do it once.

## 3. Find your first patterns

Download the practice data, 60 receipts of an invented shop: [baskets.csv](../files/baskets.csv). Then start PAMI:

```bash
python -m PAMI.gui
```

Your browser opens a page. It comes from your own computer, not from the Internet.

![Animation: baskets.csv is added, FPGrowth is chosen with minSup 12, and 22 patterns appear, which are searched and saved](../img/tutorial/beginner.gif)

1. Click **Add file** and choose `baskets.csv`.
2. Click **Run an algorithm**, and choose **FPGrowth**.
3. Type `12` into **minSup**, and click **Run**.

PAMI finds 22 patterns.

## 4. Read the result

![The table of results with five explanations: the check, the search, the pattern, its length and its support](../img/tutorial/readTable.jpg)

The line *bread, butter: 32* says that 32 of the 60 receipts contain both.

??? question "Try it: which product is almost always bought with coffee?"

    Type `coffee` into the search box. It is sugar: coffee is on 24 receipts, and 23 of them also have sugar.

!!! tip "Too many patterns, or none?"

    A high minimum support gives a few strong patterns, and a low one gives very many, most of which are chance. **Begin high and go down slowly.**

    ![Bar chart: the number of patterns grows from 3 at minSup 30 to 1,199 at minSup 1](../img/tutorial/thresholds.jpg)

## 5. Where next?

<div class="grid cards" markdown>

-   **Ask in your own words**

    Add a language model, and write "What do my customers buy together?"

    [PAMI Agent-AI](../agent/index.md)

-   **Use Python**

    The same with a few lines of code.

    [First patterns in Python](python.md)

-   **Use your own data**

    Files, spreadsheets, and data with times or prices.

    [Your data](../data/index.md)

</div>
