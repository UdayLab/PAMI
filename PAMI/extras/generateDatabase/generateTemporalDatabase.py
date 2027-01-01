"""generateTemporalDatabase: generator of synthetic temporal databases.

The generator is implemented by the class :class:`generateTemporalDatabase`.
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

from typing import Tuple, List, Union
import numbers
import pandas as pd
import numpy as np
import random
import sys
from PAMI.extras.syntheticDataGenerator._generatorUtils import boundedLengths
import os

class generateTemporalDatabase:
    r"""Generator of a synthetic temporal database with empty timestamps.

    The generator is meant to create a temporal database of ``numOfTransactions`` consecutive timestamps in which only a
    proportion ``percentage`` of the timestamps holds a transaction, so that the periodicity of the items can be
    controlled. The result is stored as a data frame.

    Parameters
    ----------
    numOfTransactions : int
        Number of timestamps 1, ..., ``numOfTransactions``.
    avgLenOfTransactions : int
        Average length of a non-empty transaction: the lengths of the :math:`m` non-empty transactions sum to
        ``avgLenOfTransactions * m``, rounded to an integer.
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.
    outputFile : str
        Name of the file written by :meth:`createTemporalFile` if ``typeOfFile`` is ``'database'``; it is also
        returned by :meth:`getFileName`.
    percentage : int or float, default=50
        Probability that a timestamp holds a transaction: an int is a percentage (so that 1 means 1%), a float of
        at most 1 is a proportion, and a float above 1 is a percentage.
    sep : str, default='\t'
        Separator of the items of a transaction in the data frame.
    typeOfFile : str, default='Database'
        ``'database'`` (in any case) writes the non-empty transactions to ``outputFile``; any other value only
        stores the data frame.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TemporalDatabase.TemporalDatabase : Consecutive or repeated timestamps.
    PAMI.extras.generateDatabase.generateSpatioTemporalDatabase.generateTemporalDatabase : Items are spatial points.

    Notes
    -----
    Every timestamp is selected with probability ``percentage`` by a coin flip. The lengths of the :math:`m` selected
    transactions are drawn by :meth:`generateArray` in [1, ``numItems``] with the sum ``avgLenOfTransactions * m``, so
    that ``avgLenOfTransactions`` is the average length of a non-empty transaction; if it exceeds ``numItems``,
    :meth:`createTemporalFile` raises ``ValueError``. The items of a transaction are chosen uniformly without
    replacement and sorted. A line of the output file is ``timestamp<sep>item<sep>...<sep>item``; a timestamp without a
    transaction has no line. The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the output
    reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateTemporalDatabase import generateTemporalDatabase
    >>> np.random.seed(0)
    >>> generator = generateTemporalDatabase(5, 3, 8, "temporal.txt")
    >>> generator.percentage, generator.getFileName()
    (0.5, 'temporal.txt')
    >>> generator.createTemporalFile()
    >>> print(open("temporal.txt").read())
    1	3	4	6
    2	3	4	5	6	7	8
    3	5
    4	3	5
    <BLANKLINE>
    >>> generator.getDatabaseAsDataFrame().shape
    (5, 2)

    From a terminal, the program generates a database from the arguments and writes it to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateTemporalDatabase numOfTransactions avgLenOfTransactions numItems outputFile [percentage] [sep]
    """
    def __init__(self, numOfTransactions: int, avgLenOfTransactions: int, 
                 numItems: int, outputFile: str, percentage: int=50,
                 sep: str='\t', typeOfFile: str="Database") -> None:
        

        self.numOfTransactions = numOfTransactions
        self.avgLenOfTransactions = avgLenOfTransactions
        self.numItems = numItems
        self._itemIds = np.arange(1, numItems + 1)
        self.outputFile = outputFile
        self.df = None
        # an integer (also a NumPy one) is a percentage, a float a proportion unless it exceeds 1
        if isinstance(percentage, numbers.Integral) or percentage > 1:
            self.percentage = percentage / 100
        else:
            self.percentage = percentage
        self.sep = sep
        self.typeOfFile = typeOfFile.lower()

    def getFileName(self) -> str:
        """Return the name of the output file.

        Returns
        -------
        str
            The ``outputFile`` given to the constructor.
        """
        return self.outputFile

    def getDatabaseAsDataFrame(self) -> pd.DataFrame:
        """Return the generated database.

        Returns
        -------
        pandas.DataFrame or None
            Data frame with the columns ``Timestamp`` and ``Transactions``, or None before :meth:`createTemporalFile`.
        """
        return self.df
    
    def performCoinFlip(self, probability: float) -> bool:
        """Flip a biased coin.

        Parameters
        ----------
        probability : float
            Probability, in [0, 1], that the coin lands heads.

        Returns
        -------
        bool
            True with probability ``probability``, else False.
        """
        result = np.random.choice([0, 1], p=[1 - probability, probability])
        return result == 1


    def tuning(self, array, sumRes) -> list:
        """Change random entries of ``array`` by one until its sum equals ``sumRes``.

        A random entry is decreased while the sum is too large and increased while it is too small; no bound is enforced, so that entries may become 0 or negative.

        Parameters
        ----------
        array : numpy.ndarray of int
            Values to adjust in place.
        sumRes : int
            Required sum.

        Returns
        -------
        numpy.ndarray of int
            ``array``, whose sum is now ``sumRes``.
        """

        while np.sum(array) != sumRes:
            # get index of largest value
            randIndex = np.random.randint(0, len(array))
            # if sum is too large, decrease the largest value
            if np.sum(array) > sumRes:
                array[randIndex] -= 1
            # if sum is too small, increase the smallest value
            else:
                #minIndex = np.argmin(array)
                array[randIndex] += 1
        return array
        

    def generateArray(self, nums,maxItems, sumRes) -> list:
        """Return ``nums`` random integers in [1, ``maxItems``] whose sum is ``sumRes``.

        The values are drawn from [1, ``maxItems``] and adjusted by single units, within these bounds, until their sum is ``sumRes`` (rounded to an integer); if all values are equal although they need not be, one is increased and another decreased.

        Parameters
        ----------
        nums : int
            Number of values.
        maxItems : int
            Upper bound of the values.
        sumRes : int
            Required sum of the values.

        Returns
        -------
        numpy.ndarray of int
            The ``nums`` values.

        Raises
        ------
        ValueError
            If no such array exists, i.e. if ``sumRes > nums * maxItems`` or ``sumRes < nums``.
        """
        return boundedLengths(nums, sumRes, 1, maxItems)

    def createTemporalFile(self) -> None:
        """Generate the temporal database, store it in :attr:`df` and, if ``typeOfFile`` is ``'database'``, write it.

        The data frame has the columns ``Timestamp`` (1, ..., numOfTransactions) and ``Transactions`` (the sorted items joined by ``sep``, or an empty list for an empty timestamp); the file holds one line per non-empty timestamp.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``avgLenOfTransactions`` exceeds ``numItems``.
        """

        lines = [i for i in range(self.numOfTransactions) if self.performCoinFlip(self.percentage)]
        values = self.generateArray(len(lines), self.numItems, self.avgLenOfTransactions * len(lines))
        # print(values, sum(values), self.avgLenOfTransactions * self.numOfTransactions, sum(values)/self.numOfTransactions)
        # print(lines)

        form = list(zip(lines, values))

        database = [[] for _ in range(self.numOfTransactions)]

        for i in range(len(form)):
            database[form[i][0]] = sorted(np.random.choice(self._itemIds, form[i][1],
                                                           replace=False).tolist())
            database[form[i][0]] = self.sep.join([str(i) for i in database[form[i][0]]])
        self.df = pd.DataFrame({'Timestamp': [i+1 for i in range(self.numOfTransactions)], 'Transactions': database})
        if self.typeOfFile == "database":
            with open(self.outputFile, "w", encoding='utf-8') as f:
                for timestamp, transaction in zip(self.df['Timestamp'], self.df['Transactions']):
                    if len(transaction) > 0:
                        f.write(str(timestamp) + self.sep + transaction + "\n")

def _number(text):
    # a value without a decimal point is an int (a percentage), else a float
    return float(text) if '.' in text else int(text)


if __name__ == '__main__':
    if len(sys.argv) not in (5, 6, 7):
        print("Usage: python generateTemporalDatabase.py numOfTransactions avgLenOfTransactions numItems outputFile "
              "[percentage] [sep]")
        sys.exit(1)
    temporalDB = generateTemporalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4],
                                          _number(sys.argv[5]) if len(sys.argv) > 5 else 50,
                                          sys.argv[6] if len(sys.argv) > 6 else '\t')
    temporalDB.createTemporalFile()
