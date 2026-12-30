# Mine a company database

**You will** let the agent find the transactions in a PostgreSQL, MySQL, MariaDB, SQLite or MongoDB database, mine them, and write the patterns back.

Data of a shop is rarely one file. The orders, their lines and the products are in different tables, and somebody has to know how they belong together. The agent reads the *structure* of the database, proposes what to read, and asks you.

```bash
pip install "pami[database]"
```

## From the terminal

```bash
python -m PAMI.agent --database postgresql://anna@db.example.com/shop --family frequentPattern --minSup 0.01
```

The agent asks for the password, and then shows its plan:

```text
Read from the PostgreSQL database shop on db.example.com, without changing it: the table order_items,
with products by order_items.product_id = products.id
  transaction: order_items.order_id
  item: products.name
  rows: 178
  note: 1 value(s) of products.name belong to more than one row of products; these rows become one item
```

Check three things before you say yes:

1. **What is a transaction?** An order, or everything that a customer has ever bought? Both make sense, but they give different patterns.
2. **What is an item?** The name of a product, its number, or its category?
3. **Which rows?** Without a condition, cancelled orders and test orders are read as well.

After your yes, the rows are prepared, mined and checked like [any other table](python.md#a-raw-table-a-goal-and-no-chance-results).

| Database | Address |
|---|---|
| PostgreSQL | `postgresql://user@host/shop` |
| MySQL, MariaDB | `mysql://user@host/shop`, `mariadb://user@host/shop` |
| SQLite | `sqlite:///shop.db` |
| MongoDB | `mongodb://user@host/shop` |

## With a request in your own words

With a language model, the request can also say which rows you mean:

```bash
python -m PAMI.agent --database mysql://anna@db.example.com/shop --local \
    "Which products are often bought together in completed orders since January?"
```

The model sees the names of the tables and columns, but no row. Its answer is checked against the database, and appears in the plan as a line such as `only rows with orders.status = completed`. A model can choose a wrong column or a wrong value, so read these lines.

## In Python

```python
from PAMI.agent import DatabaseSource, PAMIAgent

source = DatabaseSource("postgresql://anna@db.example.com/shop")
result = PAMIAgent().run(spec={"family": "frequentPattern", "parameters": {"minSup": 0.01}}, database=source)
source.store(result, "frequent_products")          # asks, and then creates this new table
```

In the terminal, `--store frequent_products` does the same. The new table has the columns `pattern_id`, `pattern` (a JSON list of items), `items` (their number) and one column per measure, such as `support`. An existing table is never changed.

## If the agent proposes the wrong tables

Give your own plan, with `plan=` in Python or `--plan plan.json` in the terminal:

```json
{
  "table": "order_items",
  "joins": [{"table": "orders", "from": "order_items.order_id", "to": "orders.id"},
            {"table": "products", "from": "order_items.product_id", "to": "products.id"}],
  "columns": {"transaction": "orders.customer_id", "item": "products.category"},
  "where": [{"column": "orders.status", "op": "=", "value": "completed"}]
}
```

- `table` has one row per item. In MongoDB it is a collection, and a list inside a document, such as `orders.items.name`, gives one row per element.
- A join must go to a **unique** column. Otherwise it would repeat rows and make the supports too large, so the agent refuses it.
- `columns` can also have `time` (periodic patterns and sequences), `quantity` and `price` (utility patterns). For sequences, `transaction` is the customer.
- `op` is one of `=`, `!=`, `<`, `<=`, `>`, `>=` and `in`. A date without a time, such as `"2026-01-14"`, means the whole day.
- `{"table": "visits"}` alone reads all columns of one table.

## What is safe, and what is up to you

- The agent opens the database **for reading only**, except to create the table that you name with `store`. A user account that may only read is still the best protection.
- The **password** is asked for, or taken from the variable `PAMI_DATABASE_PASSWORD`. It is not written to any file.
- No code of a language model is run. The model fills in the plan, and a fixed program reads the rows.
- The rows, as transactions, are **kept on your computer** in the folder of the experiment, next to `program.py`, which repeats the run. Delete the folder if the data must not stay there: `python -m PAMI.agent --forget ID`.
- More than 10 million rows are refused, unless you raise `maxRows`. Better, add a condition.

Oracle and HBase are not supported yet. Uncertain, fuzzy, geo-referenced and graph databases cannot be read directly either; export them after the [rules for creating a database](../data/rules.md).
