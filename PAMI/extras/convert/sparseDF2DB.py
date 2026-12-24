"""sparseDF2DB: conversion of a sparse (tid, item, value) data frame into a PAMI database.

The conversion is implemented by the class :class:`sparseDF2DB`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import pandas as pd
import sys
from typing import Union
class sparseDF2DB:
    """Conversion of a sparse data frame into a PAMI database.

    In a sparse data frame every row holds one (transaction, item, value) triple, so that only the non-empty cells of a
    transaction-by-item table are stored. The class groups the triples whose value satisfies a user-specified condition
    by transaction and writes them as a transactional or temporal database, and writes all triples as a utility
    database.

    Parameters
    ----------
    inputDF : pandas.DataFrame
        Sparse data frame with the columns ``tid``, ``item`` and ``value``. :meth:`convert2UtilityDatabase` groups by the
        index instead of the ``tid`` column, so for it the transaction identifier must be the index
        (``df.set_index('tid')``).

    See Also
    --------
    PAMI.extras.convert.denseDF2DB.denseDF2DB : Conversion of a dense data frame.
    PAMI.extras.convert.DF2DB.DF2DB : Front end for dense and sparse data frames.

    Notes
    -----
    The transactional and temporal databases separate the items, and the timestamp from the items, with a comma; the
    utility database uses tabs and colons (``items:transaction utility:utilities``). The transactions are written in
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
    1,a,c
    2,b,c
    3,a
    >>> sparseDF2DB(df.set_index("tid")).convert2UtilityDatabase("utility.txt")
    >>> print(open("utility.txt").read(), end="")
    a	c:5:3	2
    b	c:6:4	2
    a:5:5

    From a terminal (the ``__main__`` block calls a method that does not exist, see the bug list):

    .. code-block:: console

       $ python -m PAMI.extras.convert.sparseDF2DB inputFile outputFile condition thresholdValue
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
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='`` or ``'>='``. Any other string prints ``Condition error`` and raises AttributeError.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self.condition = condition
        self.thresholdValue = thresholdValue
        self.outputFile = outputFile
        if self.condition == '>':
            self.df = self.inputDF.query(f'value > {self.thresholdValue}')
        elif self.condition == '>=':
            self.df = self.inputDF.query(f'value >= {self.thresholdValue}')
        elif self.condition == '<=':
            self.df = self.inputDF.query(f'value <= {self.thresholdValue}')
        elif self.condition == '<':
            self.df = self.inputDF.query(f'value < {self.thresholdValue}')
        else:
            print('Condition error')
        self.df = self.df.drop(columns='value')
        self.df = self.df.groupby('tid')['item'].apply(list)

    def convert2TransactionalDatabase(self, outputFile: str, condition: str, thresholdValue:  Union[int, float]) -> None:
        """Write a transactional database with comma-separated items.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='`` or ``'>='``. Any other string prints ``Condition error`` and raises AttributeError.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self.setParametors(outputFile, condition, thresholdValue)
        with open(self.outputFile, 'w') as f:
            for line in self.df:
                f.write(f'{line[0]}')
                for item in line[1:]:
                    f.write(f',{item}')
                f.write('\n')

    def convert2TemporalDatabase(self, outputFile: str, condition: str, thresholdValue: float) -> None:
        """Write a temporal database ``tid,item,item,...``.

        Parameters
        ----------
        outputFile : str
            Name of the output file.
        condition : str
            Comparison of the ``value`` column with ``thresholdValue`` that keeps a row: ``'<'``, ``'>'``, ``'<='`` or ``'>='``. Any other string prints ``Condition error`` and raises AttributeError.
        thresholdValue : int or float
            Value with which the ``value`` column is compared.

        Returns
        -------
        None
        """
        self.setParametors(outputFile, condition, thresholdValue)

        with open(self.outputFile, 'w') as f:
            for tid in self.df.index:
                f.write(f'{tid}')
                for item in self.df[tid]:
                    f.write(f',{item}')
                f.write('\n')

    def convert2UtilityDatabase(self, outputFile: str) -> None:
        """Write a utility database from all rows of the data frame.

        The rows are grouped by the index; every group becomes one line ``items:transaction utility:utilities``, where the transaction utility is the sum of the values.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        
        self.outputFile = outputFile
        items = self.inputDF.groupby(level=0)['item'].apply(list)
        values = self.inputDF.groupby(level=0)['value'].apply(list)
        sums = self.inputDF.groupby(level=0)['value'].sum()
        index = list(items.index)
        with open(self.outputFile, 'w') as f:
            for tid in index:
                f.write(f'{items[tid][0]}')
                for item in items[tid][1:]:
                    f.write(f'\t{item}')
                f.write(f':{sums[tid]}:')
                f.write(f'{values[tid][0]}')
                for value in values[tid][1:]:
                    f.write(f'\t{value}')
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

    obj = sparseDF2DB(sys.argv[1])
    obj.createTemporal(sys.argv[2],sys.argv[3],sys.argv[4])
    obj.getFileName()

