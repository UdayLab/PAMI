"""Transactions of a data frame, shared by the statistics of databases without time stamps."""


def transactionsOfFrame(frame, sep):
    """Map every ``tid`` of a data frame to the list of its items.

    A cell is a list of items or, as for the miners, a string of items that are separated by ``sep``."""
    columns = frame.columns.values.tolist()
    if 'tid' not in columns or ('Transactions' not in columns and 'Patterns' not in columns):
        raise ValueError("the data frame needs the columns 'tid' and 'Transactions' (or 'Patterns'); "
                         "found " + str(columns))
    if frame['tid'].duplicated().any():
        raise ValueError("the column 'tid' must hold a different identifier for every transaction")
    cells = frame['Transactions' if 'Transactions' in columns else 'Patterns']
    rows = {tid: [item.strip() for item in items.split(sep) if item.strip()] if isinstance(items, str) else list(items)
            for tid, items in zip(frame['tid'], cells)}
    return {tid: items for tid, items in rows.items() if items}          # a transaction without items is none
