"""generateSpatioTransactionalDatabase: generator of synthetic transactional databases of points.

The generator is implemented by the class :class:`generateSpatioTransactionalDatabase`.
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


import numpy as np
import pandas as pd
import sys


class generateSpatioTransactionalDatabase:
    r"""Generator of a synthetic transactional database whose items are grid points.

    The generator assigns to every item a random integer point of the rectangle [``x1``, ``x2``) :math:`\times`
    [``y1``, ``y2``) and creates ``numLines`` transactions of points whose average length is exactly
    ``avgItemsPerLine``. Such databases are inputs of the geo-referenced (spatial) frequent pattern miners.

    Parameters
    ----------
    numLines : int
        Number of transactions.
    avgItemsPerLine : int
        Average number of items per transaction; the sum of the lengths is ``numLines * avgItemsPerLine``.
    numItems : int
        Number of items (points).
    x1 : int
        Smallest x coordinate (inclusive).
    y1 : int
        Smallest y coordinate (inclusive).
    x2 : int
        Largest x coordinate (exclusive).
    y2 : int
        Largest y coordinate (exclusive).

    Raises
    ------
    ValueError
        If ``numItems`` exceeds the number of grid points ``(x2 - x1) * (y2 - y1)``.

    See Also
    --------
    PAMI.extras.generateDatabase.generateSpatioTemporalDatabase.generateTemporalDatabase : With timestamps.
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : Items are integers.

    Notes
    -----
    The points of the items are drawn uniformly from the grid; the set of used points is never updated, so that two
    items can share a point. The lengths are drawn by :meth:`generateArray` (values in [1, ``numItems``], not all
    equal, with the required sum), and the items of a transaction are chosen uniformly without replacement. The file
    written by :meth:`save` separates the points of a transaction by commas and writes a point as the string of a
    Python tuple, e.g. ``(3, 2),(3, 3)``; since the tuple itself contains a comma, the file cannot be split on commas.
    The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase import generateSpatioTransactionalDatabase
    >>> np.random.seed(0)
    >>> generator = generateSpatioTransactionalDatabase(3, 2, 4, 0, 0, 5, 5)
    >>> generator.itemPoint
    {1: (4, 0), 2: (3, 3), 3: (3, 1), 4: (3, 2)}
    >>> generator.create()
    >>> generator.save("spatialTransactions.txt")
    >>> print(open("spatialTransactions.txt").read())
    (3, 2),(3, 3)
    (3, 3),(4, 0),(3, 2)
    (4, 0)
    <BLANKLINE>

    From a terminal, the program first writes a demonstration database to ``db.txt`` and then generates a database
    from the arguments:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase numLines avgItemsPerLine numItems x1 y1 x2 y2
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

    def __init__(self, numLines, avgItemsPerLine, numItems, x1, y1, x2, y2) -> None:

        self.numLines = numLines
        self.avgItemsPerLine = avgItemsPerLine
        self.numItems = numItems
        self.db = []
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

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
        

    def generateArray(self, nums, avg, maxItems) -> list:
        """Return ``nums`` random integers whose average is ``avg``.

        The values are drawn from [1, ``maxItems``), tuned to the sum ``nums * avg`` with :meth:`tuning`, and corrected until every value lies in [1, ``maxItems``] and not all values are equal. The loop does not end if no such array exists (e.g. ``avg > maxItems``).

        Parameters
        ----------
        nums : int
            Number of values.
        avg : int or float
            Required average; the sum is ``nums * avg``.
        maxItems : int
            Upper bound of the values.

        Returns
        -------
        numpy.ndarray of int
            The ``nums`` values.
        """

        # generate n random values
        values = np.random.randint(1, maxItems, nums)

        sumRes = nums * avg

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

    def create(self) -> None:
        """Generate the transactions of points and append them to :attr:`db`.

        Returns
        -------
        None
        """
        #db = set()

        values = self.generateArray(self.numLines, self.avgItemsPerLine, self.numItems)

        for value in values:
            line = np.random.choice(range(1, self.numItems + 1), value, replace=False)
            nline = [self.itemPoint[i] for i in line]
            # print(line, nline)
            # for i in range(len(line)):
            #     print(line[i], self.itemPoint[line[i]])
            #     line[i] = self.itemPoint[line[i]]
            self.db.append(nline)
            # self.db.append(line)

    def save(self, filename) -> None:
        """Write the transactions to a text file, one transaction per line with comma-separated points.

        Parameters
        ----------
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """

        with open(filename, 'w') as f:
            for line in self.db:
                # f.write(','.join(map(str, line)) + '\n')
                line = list(map(str, line))
                f.write(','.join(line) + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the transactions as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with one unnamed column (``0``) whose cells are the points of a transaction joined by tabs.
        """
        df = pd.DataFrame(['\t'.join(map(str, line)) for line in self.db])
        return df
        

if __name__ == "__main__":
    # test the class
    db = generateSpatioTransactionalDatabase(10, 5, 10, 1,5,5,10)
    db.create()
    db.save('db.txt')
    print(db.getTransactions())

    obj = generateSpatioTransactionalDatabase(sys.argv[1], sys.argv[2], sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7]))
    obj.create()
    obj.save(sys.argv[4])
    # print(obj.getTransactions())
    