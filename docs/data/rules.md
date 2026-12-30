# Rules for creating a database

![Eight kinds of data with one line of each](../img/docs/databases.jpg)

Every algorithm of PAMI reads one type of database. This page gives, for each type, the form of a line, an example, and the rules that your file must follow. The examples use commas so that you can see the separator. A tab is the default of PAMI; for commas, give `sep=","`.

## Which type do I need?

| Your data | Type |
|---|---|
| what was bought, seen or used together | [transactional](#transactional-database) |
| the same, and *when* | [temporal](#temporal-database) |
| the same, and *how much each item earned* | [utility](#utility-database) |
| measurements described in words, such as *high* or *low* | [fuzzy](#fuzzy-database) |
| items that are present only with some probability | [uncertain](#uncertain-database) |
| items that are places | [geo-referenced](#geo-referenced-database) |
| events in an order | [sequence](#sequence-database) |
| networks or molecules | [graph](#graph-database) |

## Rules for every type

1. **One line is one transaction** (one customer, one day, one sequence). There is no header line and no line number; the exceptions are named below.
2. **Use one separator in the whole file**, and only between values. An item must not contain the separator. With a tab, names such as `Point(0 1)` or `rice, brown` are safe.
3. **Do not use `:` in an item** of a utility, fuzzy or uncertain database, because `:` separates the sections of a line.
4. **Write an item always in the same way.** `Milk` and `milk` are two items.
5. **An item occurs only once in a transaction.** Otherwise PAMI stops with an error that shows the number of the line and the line. Sequences are the exception.
6. **An empty line is allowed, but it is not a transaction.** PAMI skips it, does not count it in the size of the database, and gives a warning. You may keep empty lines so that the lines stay in step with times or other data.
7. **Save the file as UTF-8 text** (`.txt`, `.csv` or `.tsv`). Excel, parquet, feather, json and jsonl files and pandas data frames are read too; see the [names of their columns](https://pami-1.readthedocs.io/en/latest/user_guide/databases.html#databases-columns).

!!! tip "If an empty transaction should count"

    Write an imaginary item that does not occur in your database, such as `nothing`, in each empty line. After mining, remove the pattern `nothing` from the result.

## Transactional database

`item1,item2,...,itemN`

<!-- example: transactional -->
```text
bread,milk
bread,butter,milk
bread,butter
```

- The order of the items in a line, and the order of the lines, do not matter.
- Quantities have no place here. Write `bread` once, or create a utility database.

!!! failure "Wrong"

    `bread,milk,bread`: *bread* occurs twice. Write `bread,milk`.

## Temporal database

`timestamp,item1,item2,...,itemN`

<!-- example: temporal -->
```text
1,bread,milk
2,bread,butter,milk
4,bread,butter
```

- The first value of every line is the timestamp, a **whole number**. Dates and decimal numbers are refused, so number the days, hours or minutes.
- **Start at 1.** The first period of a pattern is counted from time 0. If you start at 1001, the first gap is 1001, and hardly any pattern is periodic.
- Choose the unit with care. `maxPer=7` means 7 days only if your timestamps are days.
- Leave out the times at which nothing happened, as time 3 above. PAMI sees the gap in the timestamps.
- Sort the lines by time. Several lines may have the same timestamp, but some algorithms need different ones; their page says so.
- A line with only a timestamp counts as an empty line, and its timestamp is ignored.

!!! failure "Wrong"

    `2026-12-30,bread,milk`: a date is not a whole number. Write the number of the day, such as `1,bread,milk`.

## Utility database

`item1,...,itemN:total:utility1,...,utilityN`

<!-- example: utility -->
```text
bread,jam,butter:45:10,20,15
bread,butter:30:20,10
```

- A line has three sections: the items, the total utility of the transaction, and the utility of each item, in the same order as the items.
- **As many utilities as items.**
- **The total is the sum of the utilities**: 10 + 20 + 15 = 45.
- The utility of an item is what it earned in this transaction, that is, its quantity multiplied by its unit profit. Two loaves with a profit of 5 each give 10.
- If a receipt lists an item twice, add its two utilities and write the item once.
- **Use whole numbers that are not negative.** Several algorithms refuse fractions. Express money in the smallest unit, such as cents.

!!! failure "Wrong"

    `bread,jam:30:10`: two items but one utility.

## Fuzzy database

`item1.region,...,itemN.region:degree1,...,degreeN`

<!-- example: fuzzy -->
```text
bread.High,jam.Low:0.6,0.8
bread.High,butter.High:0.5,0.9
```

- An item is a name and a region, such as `jam.Low`.
- The degree says how well the region fits. It lies **between 0 and 1**. PAMI does not check this, and a larger number makes the support too large.
- **As many degrees as items**, in the same order.
- `bread.High` and `bread.Low` are two items and may stand in one line. `bread.High` itself may stand there only once.
- With times, put the timestamp first, as in a temporal database: `1,bread.High,jam.Low:0.6,0.8`.
- You need not calculate the degrees yourself. PAMI has [converters](https://pami-1.readthedocs.io/en/latest/api/extras.html) that turn quantities into degrees.

## Uncertain database

`item1,...,itemN:probability1,...,probabilityN`

<!-- example: uncertain -->
```text
bread,jam,butter:0.9,0.7,0.1
bread,butter:1.0,0.5
```

- A probability lies **between 0 and 1**. PAMI does not check the upper limit, and a larger number makes the support too large. An item with probability 0 is ignored.
- **As many probabilities as items**, in the same order; otherwise the algorithm stops with an error.
- With times, put the timestamp first: `1,bread,jam:0.9,0.7`.

## Geo-referenced database

You need **two files**: the database and the list of neighbours. The database has the form of a transactional, temporal, utility, fuzzy or uncertain database whose items are places.

<!-- example: geo -->
```text
Point(0 0),Point(0 1)
Point(0 0),Point(0 1),Point(5 5)
```

`item,neighbour1,neighbour2,...`

<!-- example: neighbours -->
```text
Point(0 0),Point(0 1)
Point(0 1),Point(0 0)
```

- **Both places must list each other.** If only `Point(0 0)` lists `Point(0 1)`, PAMI does not take them as neighbours.
- Write a place in exactly the same way in both files. `Point(0 1)` and `Point(0.0 1.0)` are different items.
- A place does not list itself.
- The converters of PAMI [calculate the neighbours](https://pami-1.readthedocs.io/en/latest/api/extras.html) from the coordinates and a maximum distance.

## Sequence database

`item,item,-1,item,...`

<!-- example: sequence -->
```text
bread,milk,-1,butter,-1
bread,-1,milk,-1,butter,-1
```

- One line is one sequence, such as all visits of one customer.
- `-1` ends a group of items that belong together, such as one visit. Do not use `-1` as an item.
- The order of the groups matters; the order of the items in a group does not.
- An item may occur again in a later group.

## Graph database

<!-- example: graph -->
```text
t # 0
v 0 1
v 1 2
e 0 1 5
t # 1
v 0 1
v 1 2
e 0 1 5
```

- `t # 0` starts graph number 0, `v 0 1` is vertex 0 with label 1, and `e 0 1 5` is an edge between the vertices 0 and 1 with label 5.
- Separate the values by one space. A label is a number or a word without spaces, such as `C` for carbon.
- Number the vertices of each graph 0, 1, 2 and so on, and write them before the edges.
- Write each edge once, with at most one edge between two vertices.

## Files that some algorithms need in addition

| File | One line | Used for |
|---|---|---|
| Neighbours | `Point(0 0),Point(0 1)` | geo-referenced patterns |
| Weights | `bread,0.6` | weighted patterns |
| Minimum supports | `bread,8` | multiple minimum supports |

Give **every item** a line in the file of weights or of minimum supports. An item without one is left out of the result without a message.

## Special forms

- **Table of 0 and 1.** The algorithms of `frequentPattern.binary` read one column per item. Here the first line *is* a header with the names of the items, and every other line holds `1` if the item is present and `0` if not.
- **Strings**, such as DNA. The first line is the header `Id,Sequence`, and every other line is an identifier and a string, such as `1,GACTTTC`.

## Check your file

```python
from PAMI.agent import profile

print(profile("myDatabase.csv", sep=","))
```

It shows the type that PAMI recognises, the number of transactions and items, and the problems, such as empty lines, repeated items or timestamps out of order. No language model is needed.

If you have a table with one product per line, you need not create the database yourself: see [I have a spreadsheet](index.md#i-have-a-spreadsheet).
