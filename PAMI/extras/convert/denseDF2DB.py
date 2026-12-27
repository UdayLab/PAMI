"""denseDF2DB: conversion of a dense data frame into a PAMI database.

The conversion is implemented by the class :class:`denseDF2DB`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import operator
from typing import Union

condition_operator = {
    '<': operator.lt,
    '>': operator.gt,
    '<=': operator.le,
    '>=': operator.ge,
    '==': operator.eq,
    '!=': operator.ne
}


class denseDF2DB:
    r"""Conversion of a dense data frame into a PAMI database.

    In a dense data frame every row is a transaction (or an observation) and every column an item, and every cell holds
    the value of the item in that row. The class writes the items whose value satisfies a user-specified condition as a
    transactional, temporal, multiple time series or uncertain transactional database, and the non-missing cells as a
    utility database. :class:`~PAMI.extras.convert.DF2DB.DF2DB` wraps it.

    Parameters
    ----------
    inputDF : pandas.DataFrame
        Dense data frame: the index holds the row identifiers and every column is an item.

    See Also
    --------
    PAMI.extras.convert.DF2DB.DF2DB : Front end for dense and sparse data frames.
    PAMI.extras.convert.sparseDF2DB.sparseDF2DB : Conversion of a sparse (tid, item, value) data frame.

    Notes
    -----
    The transaction of a row :math:`r` is :math:`t_r = \{ i \mid D[r, i] \; \theta \; v \}` for the condition
    :math:`\theta` and the threshold value :math:`v`; empty transactions are not written. The output formats are those
    described in :class:`~PAMI.extras.convert.DF2DB.DF2DB`.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.denseDF2DB import denseDF2DB
    >>> df = pd.DataFrame({"a": [3, 0, 5], "b": [0, 4, 1], "c": [2, 2, 0]})
    >>> converter = denseDF2DB(df)
    >>> converter.convert2TransactionalDatabase("transactional.txt", ">=", 2)
    >>> print(open("transactional.txt").read(), end="")
    a	c
    b	c
    a
    >>> converter.getFileName()
    'transactional.txt'
    """

    def __init__(self, inputDF) -> None:
        self.inputDF = inputDF
        self.tids = []
        self.items = []
        self.outputFile = ' '
        self.items = list(self.inputDF.columns.values)
        self.tids = list(self.inputDF.index)
        # the rows are read by their position, since a label may occur more than once
        self._cells = self.inputDF.reset_index(drop=True)

    def convert2TransactionalDatabase(self, outputFile: str, condition: str, thresholdValue: Union[int, float]) -> None:
        """Write a transactional database.

        Every row with at least one item satisfying the condition becomes one line of tab-separated items.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """


        self.outputFile = outputFile
        with open(outputFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for row, tid in enumerate(self.tids):
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self._cells.at[row, item], thresholdValue)]
                    if len(transaction) > 1:
                        f.write(f'{transaction[0]}')
                        for item in transaction[1:]:
                            f.write(f'\t{item}')
                    elif len(transaction) == 1:
                        f.write(f'{transaction[0]}')
                    else:
                        continue
                    f.write('\n')

    def convert2TemporalDatabase(self, outputFile: str, condition: str, thresholdValue: Union[int, float]) -> None:
        """Write a temporal database.

        Every row with at least one item satisfying the condition becomes one line ``ts<TAB>items``, whose timestamp is the row label plus one.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """

        self.outputFile = outputFile
        with open(outputFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for row, tid in enumerate(self.tids):
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self._cells.at[row, item], thresholdValue)]
                    if len(transaction) > 1:
                        f.write(f'{tid + 1}')
                        for item in transaction:
                            f.write(f'\t{item}')
                    elif len(transaction) == 1:
                        f.write(f'{tid + 1}')
                        f.write(f'\t{transaction[0]}')
                    else:
                        continue
                    f.write('\n')

    def convert2MultipleTimeSeries(self, outputFile: str, condition: str,
                                   thresholdValue: Union[int, float], interval: int) -> None:
        """Write a multiple time series database.

        The rows are taken in windows of ``interval`` consecutive rows; the last window may be shorter. For every
        window that contains at least one item satisfying the condition, one line ``positions:items:values`` is
        written, where every such item contributes its position in the window (1 to ``interval``), its name and its
        value, each part being tab-separated.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``,
            ``'>='``, ``'=='`` or ``'!='``.
        thresholdValue : int or float
            Value with which every cell is compared.
        interval : int
            Number of consecutive rows that form one line (window).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``condition`` is not one of the comparisons above.
        """
        if condition not in condition_operator:
            raise ValueError('condition must be one of ' + ', '.join(condition_operator))
        self.outputFile = outputFile
        with open(self.outputFile, 'w') as writer:
            for start in range(0, len(self.tids), interval):
                positions, items, values = [], [], []
                for position, row in enumerate(range(start, min(start + interval, len(self.tids))), start=1):
                    for item in self.items:
                        value = self._cells.at[row, item]
                        if condition_operator[condition](value, thresholdValue):
                            positions.append(str(position))
                            items.append(str(item))
                            values.append(str(value))
                if values:
                    writer.write('\t'.join(positions) + ':' + '\t'.join(items) + ':' + '\t'.join(values) + '\n')

    def convert2UncertainTransactional(self, outputFile: str, condition: str,
                                       thresholdValue: Union[int, float]) -> None:
        r"""Write an uncertain transactional database.

        Every item satisfying the condition receives the existential probability
        :math:`\min(1, round(0.1 + 0.036 \, |25 - x|, 2))` of its value :math:`x`, a fixed heuristic of this converter.
        Every line is written as ``i1<TAB>i2...:p1<TAB>p2...``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``,
            ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file
            empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self.outputFile = outputFile
        with open(outputFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for row, tid in enumerate(self.tids):
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self._cells.at[row, item], thresholdValue)]
                    if not transaction:
                        continue
                    probabilities = [min(1.0, round(0.1 + 0.036 * abs(25 - self._cells.at[row, item]), 2))
                                     for item in transaction]
                    f.write('\t'.join(str(item) for item in transaction) + ':'
                            + '\t'.join(str(p) for p in probabilities) + '\n')

    def convert2UtilityDatabase(self, outputFile: str) -> None:
        """Write a utility database.

        Every row becomes one line ``items:transaction utility:utilities``; the items are the columns with a
        non-missing value (zeros included), and the transaction utility is the row sum. A row without values is
        skipped.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """

        self.outputFile = outputFile
        with open(self.outputFile, 'w') as f:
            for row, tid in enumerate(self.tids):
                df = self._cells.loc[row].dropna()
                if df.empty:
                    continue
                f.write(f'{df.index[0]}')
                for item in df.index[1:]:
                    f.write(f'\t{item}')
                f.write(f':{df.sum()}:')
                f.write(f'{df.at[df.index[0]]}')

                for item in df.index[1:]:
                    f.write(f'\t{df.at[item]}')
                f.write('\n')

    def getFileName(self) -> str:
        """Return the name of the last output file.

        Returns
        -------
        str
            Name of the file written by the last conversion, or ``' '`` before the first one.
        """

        return self.outputFile

# Dataframes do not run from a terminal

# if __name__ == '__main__':
#     obj = denseDF2DB(sys.argv[1])
#     obj.convert2TransactionalDatabase( sys.argv[2], sys.argv[3]sys.argv[4])
#     transactionalDB = obj.getFileName()
#     print(transactionalDB)