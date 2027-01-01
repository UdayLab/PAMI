"""Cells of a data frame that become items, shared by the converters of dense data frames."""
import operator

import numpy as np
import pandas as pd

condition_operator = {
    '<': operator.lt,
    '>': operator.gt,
    '<=': operator.le,
    '>=': operator.ge,
    '==': operator.eq,
    '!=': operator.ne
}


def requireCondition(condition):
    """Raise a ValueError if ``condition`` is no comparison, before a file is opened for writing."""
    if condition not in condition_operator:
        raise ValueError('condition must be one of ' + ', '.join(condition_operator))


def plainNumber(value):
    """The value, as an int if it is a float without a fraction: a missing cell turns a column of int into float."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


def satisfying(frame, condition, thresholdValue):
    """Yield the position of every row with at least one item, and the positions of the columns that satisfy the condition.

    A missing cell satisfies no condition, also not ``'!='``."""
    requireCondition(condition)
    mask = np.zeros(frame.shape, dtype=bool)
    for k in range(frame.shape[1]):
        column = frame.iloc[:, k]
        mask[:, k] = np.asarray(condition_operator[condition](column, thresholdValue).fillna(False), dtype=bool) \
            & column.notna().to_numpy()
    for row in range(len(frame)):
        columns = np.flatnonzero(mask[row])
        if len(columns):
            yield row, columns


def utilityLines(frame):
    """Yield the lines ``items:transaction utility:utilities`` of a utility database; missing cells are no items."""
    names = [str(item) for item in frame.columns]
    for row in zip(*(frame.iloc[:, k].tolist() for k in range(len(names)))):
        cells = [(name, plainNumber(value)) for name, value in zip(names, row) if not pd.isna(value)]
        if cells:
            yield ('\t'.join(name for name, _ in cells) + f':{plainNumber(sum(value for _, value in cells))}:'
                   + '\t'.join(str(value) for _, value in cells) + '\n')
