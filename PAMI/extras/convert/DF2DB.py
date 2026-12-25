"""DF2DB: conversion of a data frame into transactional, temporal, utility and other databases.

The conversion is implemented by the class :class:`DF2DB`.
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
import PAMI.extras.convert.denseDF2DB as dense
import PAMI.extras.convert.sparseDF2DB as sparse
import sys,psutil,os,time
from typing import Union
import operator
import pandas as pd

condition_operator = {
    '<': operator.lt,
    '>': operator.gt,
    '<=': operator.le,
    '>=': operator.ge,
    '==': operator.eq,
    '!=': operator.ne
}

class DF2DB:
    r"""Conversion of a data frame into a PAMI database.

    Quantitative data, such as sensor readings or sales, are usually stored as a table in which every row is an
    observation and every column is an item. The class converts such a dense data frame into the text databases that the
    PAMI miners read: transactional, temporal, utility, uncertain transactional, geo-referenced, multiple time series and
    sequential databases. An item belongs to the transaction of a row if its value satisfies a user-specified condition,
    such as ``value >= 16``.

    Parameters
    ----------
    inputDF : pandas.DataFrame
        Dense data frame: the index holds the row (transaction) identifiers and every column is an item whose name is
        written to the output. For :meth:`convert2SequentialDatabase` the frame has instead a ``customerID`` column and
        item-valued columns.
    DFtype : str, default='dense'
        ``'dense'`` or ``'sparse'``; the comparison is case-sensitive. The conversion methods of this class always read
        ``inputDF`` as a dense frame; for a sparse frame (columns ``tid``, ``item``, ``value``) use
        :class:`~PAMI.extras.convert.sparseDF2DB.sparseDF2DB` directly.

    Raises
    ------
    Exception
        If ``DFtype`` is neither ``'dense'`` nor ``'sparse'``.

    See Also
    --------
    PAMI.extras.convert.denseDF2DB.denseDF2DB : Conversion of a dense data frame.
    PAMI.extras.convert.sparseDF2DB.sparseDF2DB : Conversion of a sparse (tid, item, value) data frame.

    Notes
    -----
    Let :math:`D` be a data frame with rows :math:`r` and item columns :math:`i`, let :math:`\theta` be ``condition`` and
    :math:`v` be ``thresholdValue``. The transaction of row :math:`r` is

    .. math:: t_r = \{ i \mid D[r, i] \; \theta \; v \},

    in the order of the columns, and a row whose transaction is empty is not written. The output formats are:

    * transactional: ``i1<TAB>i2<TAB>...``, one line per row;
    * temporal: ``ts<TAB>i1<TAB>i2...``, where the timestamp is the row label plus one, so the index must be integer;
    * utility: ``i1<TAB>i2...:u:u1<TAB>u2...``, with every non-missing cell of the row as an item, its value as the
      utility and the row sum as the transaction utility (the condition is not applied);
    * uncertain transactional: ``i1<TAB>i2...:<TAB>p1<TAB>p2...``, where the probability of a value :math:`x` is
      :math:`round(0.1 + 0.036 \, |25 - x|, 2)`.

    The geo-referenced conversions write the same lines as the transactional and temporal conversions.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.DF2DB import DF2DB
    >>> df = pd.DataFrame({"a": [3, 0, 5, 2], "b": [0, 4, 1, 6], "c": [2, 2, 0, 7]})
    >>> converter = DF2DB(df, "dense")
    >>> converter.convert2TransactionalDatabase("transactional.txt", ">", 1)
    >>> print(open("transactional.txt").read(), end="")
    a	c
    b	c
    a
    a	b	c
    >>> converter.convert2TemporalDatabase("temporal.txt", ">", 1)
    >>> print(open("temporal.txt").read(), end="")
    1	a	c
    2	b	c
    3	a
    4	a	b	c
    >>> converter.convert2UtilityDatabase("utility.txt")
    >>> print(open("utility.txt").read(), end="")
    a	b	c:5:3	0	2
    a	b	c:6:0	4	2
    a	b	c:6:5	1	0
    a	b	c:15:2	6	7
    """


    def __init__(self, inputDF, DFtype='dense') -> None:
        self.inputDF = inputDF
        self.DFtype = DFtype.lower()
        if DFtype == 'sparse':
            self.DF2DB = sparse.sparseDF2DB(self.inputDF)
        elif DFtype == 'dense':
            self.DF2DB = dense.denseDF2DB(self.inputDF)
        else:
            raise Exception('DF type should be sparse or dense')
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self.tids = []
        self.items = []
        self.items = list(self.inputDF.columns.values)
        self.tids = list(self.inputDF.index)

    def convert2SequentialDatabase(self,
                                   sep: str = '\t',
                                   txn_sep: str = '\t',
                                   seq_sep: str = '-1',
                                   oFile: str = 'sequential_database.csv') -> None:
        r"""Write a sequential database, one sequence per customer.

        The rows of ``inputDF`` are grouped by the column ``customerID`` in increasing order of the customer; within a group, every row is an itemset made of its non-missing values in column order. One line per customer is written.

        Parameters
        ----------
        sep : str, default='\t'
            Not used.
        txn_sep : str, default='\t'
            Separator of the items of one row (itemset).
        seq_sep : str, default='-1'
            String placed between consecutive itemsets of a sequence; it is joined without surrounding separators.
        oFile : str, default='sequential_database.csv'
            Name of the output file.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``inputDF`` has no ``customerID`` column.
        """

        self.df = self.inputDF

        if 'customerID' not in self.df.columns:
            raise ValueError("DataFrame must contain 'customerID' column.")

        # Identify item columns (all except 'customerID')
        item_cols = [c for c in self.df.columns if c != 'customerID']

        # Build sequence strings per customer
        sequences = []
        for cust_id, group in self.df.groupby('customerID'):
            # For each row (transaction), join non-null item values
            txns = []
            for _, row in group.iterrows():
                items = [str(row[col]) for col in item_cols if pd.notna(row[col])]
                txn_str = txn_sep.join(items)
                txns.append(txn_str)
            # Join transactions into one sequence string
            seq_str = seq_sep.join(txns)
            sequences.append({'customerID': cust_id, 'sequence': seq_str})

        # Create output DataFrame
        out_df = pd.DataFrame(sequences)

        # Save to CSV
        # out_df.to_csv(oFile, sep=sep, index=False, header=False)
        with open(oFile, 'w') as f:
            for _, row in out_df.iterrows():
                f.write(f"{row['sequence']}\n")

    def convert2TransactionalDatabase(self, oFile: str, condition: str, thresholdValue: Union[int, float]) -> None:
        """Write a transactional database.

        Every row with at least one item satisfying the condition becomes one line of tab-separated items.

        Parameters
        ----------
        oFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        with open(oFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for tid in self.tids:
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
                    if len(transaction) > 1:
                        f.write(f'{transaction[0]}')
                        for item in transaction[1:]:
                            f.write(f'\t{item}')
                    elif len(transaction) == 1:
                        f.write(f'{transaction[0]}')
                    else:
                        continue
                    f.write('\n')
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime  = time.time()

    def convert2TemporalDatabase(self, oFile: str, condition: str, thresholdValue: Union[int, float]) -> None:
        """Write a temporal database.

        Every row with at least one item satisfying the condition becomes one line ``ts<TAB>items``, whose timestamp is the row label plus one.

        Parameters
        ----------
        oFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        with open(oFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for tid in self.tids:
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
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
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime  = time.time()

    def convert2UtilityDatabase(self, oFile: str) ->None:
        """Write a utility database.

        Every row becomes one line ``items:transaction utility:utilities``; the items are the columns with a non-missing value (zeros included), and the transaction utility is the row sum.

        Parameters
        ----------
        oFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        with open(oFile, 'w') as f:
            for tid in self.tids:
                df = self.inputDF.loc[tid].dropna()
                f.write(f'{df.index[0]}')
                for item in df.index[1:]:
                    f.write(f'\t{item}')
                f.write(f':{df.sum()}:')
                f.write(f'{df.at[df.index[0]]}')

                for item in df.index[1:]:
                    f.write(f'\t{df.at[item]}')
                f.write('\n')
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime = time.time()

    def convert2geoReferencedTransactionalDatabase(self, oFile: str, condition: str, thresholdValue: Union[int, float]) -> str:
        """Write a geo-referenced transactional database.

        The lines are written as in :meth:`convert2TransactionalDatabase`.

        Parameters
        ----------
        oFile : str
            Name of the output file; the column names should be points such as ``Point(x y)``.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        str
            The output file name of the internal converter, which is ``' '`` because that converter is not used; the database is written to ``oFile``.
        """
        self._startTime = time.time()
        with open(oFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for tid in self.tids:
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
                    if len(transaction) > 1:
                        f.write(f'{transaction[0]}')
                        for item in transaction[1:]:
                            f.write(f'\t{item}')
                    elif len(transaction) == 1:
                        f.write(f'{transaction[0]}')
                    else:
                        continue
                    f.write('\n')
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime  = time.time()
        return self.DF2DB.getFileName()

    def convert2geoReferencedTemporalDatabase(self, oFile: str, condition: str, thresholdValue: Union[int, float]) -> str:
        """Write a geo-referenced temporal database.

        The lines are written as in :meth:`convert2TemporalDatabase`.

        Parameters
        ----------
        oFile : str
            Name of the output file; the column names should be points such as ``Point(x y)``.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        str
            The output file name of the internal converter, which is ``' '`` because that converter is not used; the database is written to ``oFile``.
        """
        self._startTime = time.time()
        with open(oFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for tid in self.tids:
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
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
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime  = time.time()
        return self.DF2DB.getFileName()


    def convert2MultipleTimeSeries(self, oFile: str, condition: str,
                                   thresholdValue: Union[int, float], interval: int) -> None:
        """Write a multiple time series database.

        The rows are taken in windows of ``interval`` rows. For every window, one line ``positions:items:values`` is written, where every item satisfying the condition contributes its position in the window (1 to ``interval``), its name and its value; every field is followed by a tab. Column names must be strings. The rows of an incomplete last window are not written, the condition is not validated, and the file is not closed explicitly.

        Parameters
        ----------
        oFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.
        interval : int
            Number of consecutive rows that form one line (window).

        Returns
        -------
        None
        """
        self._startTime = time.time()
        writer = open(oFile, 'w+')
        # with open(self.outputFile, 'w+') as f:
        count = 0
        tids = []
        items = []
        values = []
        for tid in self.tids:
            count += 1
            transaction = [item for item in self.items if
                           condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
            for i in transaction:
                tids.append(count)
                items.append(i)
                values.append(self.inputDF.at[tid, i])
            if count == interval:
                s1, s, ss = str(), str(), str()
                if len(values) > 0:

                    for j in range(len(tids)):
                        s1 = s1 + str(tids[j]) + '\t'
                    for j in range(len(items)):
                        s = s + items[j] + '\t'
                    for j in range(len(values)):
                        ss = ss + str(values[j]) + '\t'

                s2 = s1 + ':' + s + ':' + ss
                writer.write("%s\n" % s2)
                tids, items, values = [], [], []
                count = 0
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime = time.time()



    def convert2UncertainTransactionalDatabase(self, oFile: str, condition: str,
                                       thresholdValue: Union[int, float]) -> None:
        r"""Write an uncertain transactional database.

        Every item satisfying the condition receives the existential probability :math:`round(0.1 + 0.036 \, |25 - x|, 2)` of its value :math:`x`. A line with several items is written as ``i1<TAB>i2:<TAB>p1<TAB>p2`` (with a tab after the colon), and a line with one item as ``i1:p1``. Runtime and memory are not measured.

        Parameters
        ----------
        oFile : str
            Name of the output file.
        condition : str
            Comparison of a cell value with ``thresholdValue`` that keeps an item: ``'<'``, ``'>'``, ``'<='``, ``'>='``, ``'=='`` or ``'!='``. Any other string prints ``Condition error`` and leaves the output file empty.
        thresholdValue : int or float
            Value with which every cell is compared.

        Returns
        -------
        None
        """
        with open(oFile, 'w') as f:
            if condition not in condition_operator:
                print('Condition error')
            else:
                for tid in self.tids:
                    transaction = [item for item in self.items if
                                   condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
                    uncertain = [self.inputDF.at[tid, item] for item in self.items if
                                 condition_operator[condition](self.inputDF.at[tid, item], thresholdValue)]
                    if len(transaction) > 1:
                        f.write(f'{transaction[0]}')
                        for item in transaction[1:]:
                            f.write(f'\t{item}')
                        f.write(f':')
                        for value in uncertain:
                            tt = 0.1 + 0.036 * abs(25 - value)
                            tt = round(tt, 2)
                            f.write(f'\t{tt}')
                    elif len(transaction) == 1:
                        f.write(f'{transaction[0]}')
                        tt = 0.1 + 0.036 * abs(25 - uncertain[0])
                        tt = round(tt, 2)
                        f.write(f':{tt}')
                    else:
                        continue
                    f.write('\n')


    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) of the process after the last conversion.

        Returns
        -------
        float
            Memory in bytes used only by the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) of the process after the last conversion.

        Returns
        -------
        float
            Memory in bytes of the process that is held in RAM.
        """

        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the runtime of the last conversion.

        Returns
        -------
        float
            Wall-clock time in seconds.
        """

        return self._endTime - self._startTime



if __name__ == '__main__':
    obj = DF2DB(sys.argv[1])
    obj.getTransactionalDatabase(sys.argv[2],sys.argv[3],sys.argv[4])
    print("Conversion is complete.")
    print("Total Memory in USS:", obj.getMemoryUSS())
    print("Total Memory in RSS", obj.getMemoryRSS())
    print("Total ExecutionTime in seconds:", obj.getRuntime())
