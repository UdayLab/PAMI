"""sparseDF2DB: conversion of a sparse (tid, item, value) data frame into a PAMI database.

The conversion is implemented by the class :class:`sparseDF2DB`.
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
import pandas as pd
import sys
from typing import Union

from PAMI.extras.convert._cells import plainNumber

condition_operator = {
    '<': operator.lt,
    '>': operator.gt,
    '<=': operator.le,
    '>=': operator.ge,
    '==': operator.eq,
    '!=': operator.ne
}

class sparseDF2DB:
    """Conversion of a sparse data frame into a PAMI database.

    In a sparse data frame every row holds one (transaction, item, value) triple, so that only the non-empty cells of a
    transaction-by-item table are stored. The class groups the triples whose value satisfies a user-specified condition
    by transaction and writes them as a transactional or temporal database, and writes all triples as a utility
    database.

    Parameters
    ----------
    inputDF : pandas.DataFrame
        Sparse data frame with the columns ``tid``, ``item`` and ``value``; the transaction identifier may also be the
        index (``df.set_index('tid')``).

    See Also
    --------
    PAMI.extras.convert.denseDF2DB.denseDF2DB : Conversion of a dense data frame.
    PAMI.extras.convert.DF2DB.DF2DB : Front end for dense and sparse data frames.

    Notes
    -----
    The transactional and temporal databases separate the items, and the timestamp from the items, with a tab, as the
    PAMI miners expect; the utility database uses tabs and colons (``items:transaction utility:utilities``). The transactions are written in
    increasing order of ``tid``, and the timestamp of a temporal transaction is its ``tid``.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.sparseDF2DB import sparseDF2DB
    >>> df = pd.DataFrame({"tid": [1, 1, 2, 2, 3], "item": ["a", "c", "b", "c", "a"],
    ...                    "value": [3, 2, 4, 2, 5]})
    >>> converter = sparseDF2DB(df)
    >>> converter.convert2TemporalDatabase("temporal.txt", ">=", 2)
    >>> print(open("temporal.txt").read(), end="")
    1	a	c
    2	b	c
    3	a
    >>> converter.convert2UtilityDatabase("utility.txt")
    >>> print(open("utility.txt").read(), end="")
    a	c:5:3	2
    b	c:6:4	2
    a:5:5

    From a terminal, the program reads a CSV file with the columns ``tid``, ``item`` and ``value`` and writes a
    temporal database:

    .. code-block:: console

       $ python -m PAMI.extras.convert.sparseDF2DB inputCSV outputFile condition thresholdValue
    """


    def __init__(self, inputDF) -> None:
        self.inputDF = inputDF
        self.condition = ""
        self.thresholdValue = 0
        self.outputFile = ''
        self.df = None
        
    def setParametors(self,outputFile: str, condition: str, thresholdValue:  Union[int, float]):
        """Store the parameters of a conversion and group the selected items by transaction.

        The rows of ``inputDF`` whose ``value`` satisfies the condition are grouped by ``tid`` into lists of items.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='``,
            ``'>='``, ``'=='`` or ``'!='``.
        thresholdValue : int or float
            Value with which every cell is compared.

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
        self.condition = condition
        self.thresholdValue = thresholdValue
        self.outputFile = outputFile
        frame = self._withTidColumn().dropna(subset=['value'])              # a missing value satisfies no condition
        self.df = frame[condition_operator[condition](frame['value'], thresholdValue)]
        self.df = self.df.groupby('tid')['item'].apply(list)

    def _withTidColumn(self) -> pd.DataFrame:
        """Return ``inputDF`` with ``tid`` as a column, moving it from the index if needed."""
        if 'tid' in self.inputDF.columns:
            return self.inputDF
        return self.inputDF.rename_axis('tid').reset_index()

    def convert2TransactionalDatabase(self, outputFile: str, condition: str, thresholdValue:  Union[int, float]) -> None:
        """Write a transactional database with tab-separated items.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='``,
            ``'>='``, ``'=='`` or ``'!='``; any other string raises ``ValueError``.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self.setParametors(outputFile, condition, thresholdValue)
        with open(self.outputFile, 'w', encoding='utf-8') as f:
            for line in self.df:
                f.write('\t'.join(str(item) for item in line) + '\n')

    def convert2TemporalDatabase(self, outputFile: str, condition: str, thresholdValue: float) -> None:
        """Write a temporal database ``tid<TAB>item<TAB>item...``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='``,
            ``'>='``, ``'=='`` or ``'!='``; any other string raises ``ValueError``.
        thresholdValue : int or float
            Value with which the ``value`` column is compared.

        Returns
        -------
        None
        """
        self.setParametors(outputFile, condition, thresholdValue)

        with open(self.outputFile, 'w', encoding='utf-8') as f:
            for tid in self.df.index:
                f.write(f'{tid}\t' + '\t'.join(str(item) for item in self.df[tid]) + '\n')

    def convert2UtilityDatabase(self, outputFile: str) -> None:
        """Write a utility database from all rows of the data frame.

        The rows are grouped by the ``tid`` column (or by the index if there is no such column); every group becomes one
        line ``items:transaction utility:utilities``, where the transaction utility is the sum of the values.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        
        self.outputFile = outputFile
        frame = self._withTidColumn().dropna(subset=['value'])
        items = frame.groupby('tid')['item'].apply(list)
        values = frame.groupby('tid')['value'].apply(list)
        sums = frame.groupby('tid')['value'].sum()
        index = list(items.index)
        with open(self.outputFile, 'w', encoding='utf-8') as f:
            for tid in index:
                f.write(f'{items[tid][0]}')
                for item in items[tid][1:]:
                    f.write(f'\t{item}')
                f.write(f':{plainNumber(sums[tid])}:')
                f.write(f'{plainNumber(values[tid][0])}')
                for value in values[tid][1:]:
                    f.write(f'\t{plainNumber(value)}')
                f.write('\n')

    def getFileName(self) -> str:

        """Return the name of the last output file.

        Returns
        -------
        str
            Name of the file written by the last conversion, or ``''`` before the first one.
        """
        return self.outputFile

if __name__ == '__main__':
    if len(sys.argv) != 5:
        print("Usage: python -m PAMI.extras.convert.sparseDF2DB inputCSV outputFile condition thresholdValue")
        sys.exit(1)
    obj = sparseDF2DB(pd.read_csv(sys.argv[1]))
    obj.convert2TemporalDatabase(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    print("Temporal database written to", obj.getFileName())

