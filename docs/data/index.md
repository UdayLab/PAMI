# Your data

<!-- video: prepareData -->
??? example "Watch the video: Prepare your data (0:44)"

    <video controls preload="none" crossorigin="anonymous" width="100%" poster="../videos/006_prepareData.jpg" aria-label="Video: Prepare your data"><source src="../videos/006_prepareData.mp4" type="video/mp4"><track kind="captions" srclang="en" label="English" src="../videos/006_prepareData.vtt" default></video>

<!-- /video -->

![Eight kinds of data with one line of each](../img/docs/databases.jpg)

## Which form does PAMI read?

In a text file, each line is one transaction. The items are separated by a tab, or by the character that you give with `sep`.

| Kind of data | One line of the file, with commas | Good for |
|---|---|---|
| Transactions | `bread,milk,butter` | what occurs together |
| With a time, a whole number, first | `1,bread,milk` | what returns regularly |
| With values: items, total, value of each item | `bread,milk:5:2,3` | what earns the most |
| With probabilities or degrees | `bread,milk:0.9,0.4` | uncertain or fuzzy data |

!!! important "Creating a file yourself?"

    Read the [rules for creating a database](rules.md) of each type. The two that matter most: an item stands only once in a line, and an empty line is allowed but not counted.

xlsx, parquet, feather, json and jsonl files and pandas data frames are read too. All details are in the [guide to databases](https://pami-1.readthedocs.io/en/latest/user_guide/databases.html).

## I have a spreadsheet

Most tables have one product per line and a header:

```text
receipt,day,product,quantity,price
1,1,bread,2,3
```

You need not convert it yourself. PAMI proposes the steps, and you approve or refuse each of them. Your file is not changed.

=== "In the browser"

    ![Animation: sales.csv is added and prepared in two steps that the user approves](../img/tutorial/prepare.gif)

    Click **Add file**, then the name of the dataset, then **Prepare**, and read each step before you click **Approve**.

=== "In the terminal"

    ```bash
    python -m PAMI.agent --database sales.csv --family frequentPattern --minSup 12
    ```

    The agent recognises the table and asks before each step.

=== "In Python"

    ```python
    import pandas as pd

    sales = pd.read_csv("sales.csv")
    baskets = pd.DataFrame({"Transactions": sales.groupby("receipt")["product"].apply(list)})
    ```

!!! warning "Read the step that groups the rows"

    It shows the first transactions. If they do not look like your receipts, patients or days, the wrong column was chosen, and no later check can find that out for you.

## I have no data yet

- [baskets.csv](../files/baskets.csv) and [sales.csv](../files/sales.csv): the small shop of these pages
- [Datasets](datasets.md): well-known research databases, downloaded by name
- [Make synthetic data](synthetic.md): a database of any size, also with times, places and degrees
