"""generateSpatioTemporalDatabase: generator of synthetic spatiotemporal databases.

The generator is implemented by the class :class:`generateTemporalDatabase`, which has the same name as the class of :mod:`PAMI.extras.generateDatabase.generateTemporalDatabase`.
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

from typing import Tuple, List, Union
import pandas as pd
import numpy as np
import random
import sys
import os

class generateTemporalDatabase:
    r"""Generator of a synthetic spatiotemporal database whose items are grid points.

    The generator assigns to every item a random integer point of the rectangle [``x1``, ``x2``) :math:`\times`
    [``y1``, ``y2``), and creates a temporal database of ``numOfTransactions`` timestamps in which a proportion
    ``percentage`` of the timestamps holds a transaction of points. Such databases are inputs of the geo-referenced
    (spatial) periodic and frequent pattern miners.

    Parameters
    ----------
    numOfTransactions : int
        Number of timestamps 1, ..., ``numOfTransactions``.
    avgLenOfTransactions : int
        Average length; the lengths of the non-empty transactions sum to ``avgLenOfTransactions * numOfTransactions``.
    numItems : int
        Number of items (points).
    outputFile : str
        Name of an output file; it is stored and returned by :meth:`getFileName`, but nothing is written to it.
    x1 : int
        Smallest x coordinate (inclusive).
    y1 : int
        Smallest y coordinate (inclusive).
    x2 : int
        Largest x coordinate (exclusive).
    y2 : int
        Largest y coordinate (exclusive).
    percentage : int or float, default=50
        Probability that a timestamp holds a transaction: a value above 1 is a percentage (divided by 100), a value
        of at most 1 is a proportion (so that 1 means 100%).
    sep : str, default='\t'
        Separator of the points of a transaction in the data frame.
    typeOfFile : str, default='Database'
        Stored in lower case but not used.

    Raises
    ------
    ValueError
        If ``numItems`` exceeds the number of grid points ``(x2 - x1) * (y2 - y1)``.

    See Also
    --------
    PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase.generateSpatioTransactionalDatabase : Without timestamps.
    PAMI.extras.generateDatabase.generateTemporalDatabase.generateTemporalDatabase : Items are integers.

    Notes
    -----
    The points of the items are drawn uniformly from the grid; the set of used points is never updated, so that two
    items can share a point. Every timestamp is selected with probability ``percentage``; the lengths of the selected
    transactions are drawn by :meth:`generateArray` with the sum ``avgLenOfTransactions * numOfTransactions``, so that
    the average length of a non-empty transaction is about ``avgLenOfTransactions / percentage``, and
    :meth:`generateArray` does not terminate if this exceeds ``numItems``. A point is written as the string of a Python
    tuple, e.g. ``(3, 1)``. The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the output
    reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateSpatioTemporalDatabase import generateTemporalDatabase
    >>> np.random.seed(0)
    >>> generator = generateTemporalDatabase(6, 2, 4, "spatioTemporal.txt", 0, 0, 5, 5, percentage=100)
    >>> generator.itemPoint
    {1: (4, 0), 2: (3, 3), 3: (3, 1), 4: (3, 2)}
    >>> generator.createTemporalFile()
       Timestamp            Transactions
    0          1                  (3, 1)
    1          2  (4, 0)\t(3, 2)\t(3, 1)
    2          3          (3, 3)\t(3, 1)
    3          4          (3, 1)\t(3, 3)
    4          5  (4, 0)\t(3, 1)\t(3, 3)
    5          6                  (4, 0)
    >>> generator.getDatabaseAsDataFrame().shape
    (6, 2)

    From a terminal, the program runs a demonstration with 100 timestamps and 20 items on the grid [1, 10) x [1, 10):

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateSpatioTemporalDatabase
    """

    def getPoint(self, x1, y1, x2, y2):
        """Draw a random integer point of the rectangle.

        Parameters
        ----------
        x1 : int
            Smallest x coordinate (inclusive).
        y1 : int
            Smallest y coordinate (inclusive).
        x2 : int
            Largest x coordinate (exclusive).
        y2 : int
            Largest y coordinate (exclusive).

        Returns
        -------
        tuple of int
            The point ``(x, y)``.
        """
        return (np.random.randint(x1, x2), np.random.randint(y1, y2))

    def __init__(self, numOfTransactions: int, avgLenOfTransactions: int, 
                 numItems: int, outputFile: str, x1, y1, x2, y2, percentage: int=50,
                 sep: str='\t', typeOfFile: str="Database") -> None:
        

        self.numOfTransactions = numOfTransactions
        self.avgLenOfTransactions = avgLenOfTransactions
        self.numItems = numItems
        self.outputFile = outputFile
        if percentage > 1:
            self.percentage = percentage / 100
        else:
            self.percentage = percentage
        self.sep = sep
        self.typeOfFile = typeOfFile.lower()
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.df = None

        numPoints = (x2 - x1) * (y2 - y1)
        if numItems > numPoints:
            raise ValueError("Number of points is less than the number of lines * average items per line")
        
        self.itemPoint = {}
        usedPoints = set()

        for i in range(1, numItems + 1):
            # self.itemPoint[i] = (np.random.randint(x1, x2), np.random.randint(y1, y2))
            point = self.getPoint(x1, y1, x2, y2)
            while point in usedPoints:
                point = self.getPoint(x1, y1, x2, y2)
            self.itemPoint[i] = point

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
            Data frame with the columns ``Timestamp`` (1, ..., numOfTransactions) and ``Transactions`` (the points joined by ``sep``, or an empty list for an empty timestamp), or None before :meth:`createTemporalFile`.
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
        

    def generateArray(self, nums, maxItems, sumRes) -> list:
        """Return ``nums`` random integers in [1, ``maxItems``] whose sum is ``sumRes``.

        The values are drawn from [1, ``maxItems``), tuned with :meth:`tuning`, and corrected until every value lies in [1, ``maxItems``] and not all values are equal. The loop does not end if no such array exists, i.e. if ``sumRes > nums * maxItems`` or ``sumRes < nums``.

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
        """

        # generate n random values
        values = np.random.randint(1, maxItems, nums)

        # sumRes = nums * avg

        self.tuning(values, sumRes)

        # if any value is less than 1, increase it and tune the array again
        while np.any(values < 1):
            for i in range(nums):
                if values[i] < 1:
                    values[i] += 1
            self.tuning(values, sumRes)

        while np.any(values > maxItems):
            for i in range(nums):
                if values[i] > maxItems:
                    values[i] -= 1
            self.tuning(values, sumRes)


        # if all values are same then randomly increase one value and decrease another
        while np.all(values == values[0]):
            values[np.random.randint(0, nums)] += 1
            self.tuning(values, sumRes)

        return values

    def createTemporalFile(self) -> None:
        """Generate the spatiotemporal database, store it in :attr:`df` and print it.

        Returns
        -------
        None
        """

        lines = [i for i in range(self.numOfTransactions) if self.performCoinFlip(self.percentage)]
        values = self.generateArray(len(lines), self.numItems, self.avgLenOfTransactions * self.numOfTransactions)
        # print(values, sum(values), self.avgLenOfTransactions * self.numOfTransactions, sum(values)/self.numOfTransactions)
        # print(lines)

        form = list(zip(lines, values))

        database = [[] for _ in range(self.numOfTransactions)]

        for i in range(len(form)):
            database[form[i][0]] = np.random.choice(range(1, self.numItems + 1), form[i][1], replace=False).tolist()

            database[form[i][0]] = [str(self.itemPoint[i]) for i in database[form[i][0]]]
            database[form[i][0]] = self.sep.join(database[form[i][0]])

        self.df = pd.DataFrame({'Timestamp': [i+1 for i in range(self.numOfTransactions)], 'Transactions': database})
        print(self.df)

if __name__ == '__main__':
    numOfTransactions_ = 100
    numItems_ = 20
    avgTransactionLength_ = 6
    outFileName = 'temporal_out.txt'
    sep_ = '\t'
    frameOrBase = "database"

    temporalDB = generateTemporalDatabase(numOfTransactions_, avgTransactionLength_, numItems_, outFileName,1,1,10,10)

    temporalDB.createTemporalFile()

    # numOfTransactions = 100
    # numItems = 15
    # avgTransactionLength = 6
    # outFileName = 'temporal_ot.txt'
    # sep = '\t'
    # percent = 75
    # frameOrBase = "dataframe"

    # temporalDB = generateTemporalDatabase(numOfTransactions, avgTransactionLength, numItems, outFileName, percent, sep, frameOrBase )
    # temporalDB.createTemporalFile()
    # print(temporalDB.getDatabaseAsDataFrame())

    # obj = generateTemporalDatabase(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
    # obj.createTemporalFile(sys.argv[5])
