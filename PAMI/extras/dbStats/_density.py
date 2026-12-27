"""Shared measure of the filled cells of a transaction-by-item (or sequence-by-item) matrix."""


def matrixCells(database: dict) -> tuple:
    """Count the filled cells and all cells of the binary matrix of a database, without building the matrix.

    An item that is repeated in a transaction (or sequence) fills one cell only.

    Parameters
    ----------
    database : dict
        The items of every transaction or sequence, keyed by its identifier.

    Returns
    -------
    tuple of (int, int)
        The number of filled cells, and the number of rows multiplied by the number of distinct items.
    """
    items, filled = set(), 0
    for transaction in database.values():
        distinct = set(transaction)
        filled += len(distinct)
        items |= distinct
    return filled, len(database) * len(items)
