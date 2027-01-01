"""generateSpatioTransactionalDatabase: generator of synthetic transactional databases of points.

The generator is implemented by the class :class:`generateSpatioTransactionalDatabase`.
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


import numpy as np
import pandas as pd
import sys
from PAMI.extras.syntheticDataGenerator._generatorUtils import boundedLengths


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
    The points of the items are drawn uniformly from the grid without repetition, so that every item has its own
    point. The lengths are drawn by :meth:`generateArray` (values in [1, ``numItems``], not all equal, with the required
    sum), and the items of a transaction are chosen uniformly without replacement. The file written by :meth:`save`
    separates the points of a transaction by ``sep`` (a tab by default), as :meth:`getTransactions` does, and writes a
    point as the string of a Python tuple, e.g. ``(3, 2)``.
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
    (3, 2)
    (3, 3)	(4, 0)	(3, 1)	(3, 2)
    (4, 0)
    <BLANKLINE>

    From a terminal, the program generates a database from the arguments and writes it to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateSpatioTransactionalDatabase numLines avgItemsPerLine numItems x1 y1 x2 y2 outputFile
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
        self._itemIds = np.arange(1, numItems + 1)
        self.db = []
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2

        numPoints = (x2 - x1) * (y2 - y1)
        if numItems > numPoints:
            raise ValueError("numItems exceeds the number of grid points (x2 - x1) * (y2 - y1)")
        
        self.itemPoint = {}
        usedPoints = set()

        for i in range(1, numItems + 1):
            # self.itemPoint[i] = (np.random.randint(x1, x2), np.random.randint(y1, y2))
            point = self.getPoint(x1, y1, x2, y2)
            while point in usedPoints:
                point = self.getPoint(x1, y1, x2, y2)
            usedPoints.add(point)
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

        The values are drawn from [1, ``maxItems``] and adjusted by single units, within these bounds, until their sum is ``nums * avg`` (rounded to an integer); if all values are equal although they need not be, one is increased and another decreased.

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

        Raises
        ------
        ValueError
            If ``avg`` lies outside [1, ``maxItems``], so that no such values exist.
        """
        return boundedLengths(nums, nums * avg, 1, maxItems)

    def create(self) -> None:
        """Generate the transactions of points and store them in :attr:`db`, replacing those of an earlier call.

        Returns
        -------
        None
        """
        self.db = []

        values = self.generateArray(self.numLines, self.avgItemsPerLine, self.numItems)

        for value in values:
            line = np.random.choice(self._itemIds, value, replace=False)
            nline = [self.itemPoint[i] for i in line]
            # print(line, nline)
            # for i in range(len(line)):
            #     print(line[i], self.itemPoint[line[i]])
            #     line[i] = self.itemPoint[line[i]]
            self.db.append(nline)
            # self.db.append(line)

    def save(self, filename, sep='\t') -> None:
        """Write the transactions to a text file, one transaction per line.

        Parameters
        ----------
        filename : str
            Name of the output file.
        sep : str, default='\\t'
            Separator of the points of a line.

        Returns
        -------
        None
        """

        with open(filename, 'w', encoding='utf-8') as f:
            for line in self.db:
                # f.write(','.join(map(str, line)) + '\n')
                line = list(map(str, line))
                f.write(sep.join(line) + '\n')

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
    if len(sys.argv) != 9:
        print("Usage: python generateSpatioTransactionalDatabase.py numLines avgItemsPerLine numItems x1 y1 x2 y2 "
              "outputFile")
        sys.exit(1)
    obj = generateSpatioTransactionalDatabase(*[int(value) for value in sys.argv[1:8]])
    obj.create()
    obj.save(sys.argv[8])
