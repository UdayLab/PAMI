"""generateTransactionalDatabase: generator of synthetic transactional databases.

The generator is implemented by the class :class:`generateTransactionalDatabase`.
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


class generateTransactionalDatabase:
    """Generator of a synthetic transactional database with an exact average length.

    The generator is meant to create ``numLines`` transactions over the items 1, ..., ``numItems`` whose average length
    is exactly ``avgItemsPerLine``: the lengths are drawn by :meth:`generateArray` so that their sum is
    ``numLines * avgItemsPerLine``.

    Parameters
    ----------
    numLines : int
        Number of transactions.
    avgItemsPerLine : int
        Average number of items per transaction; the sum of the lengths is ``numLines * avgItemsPerLine``.
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.

    Warnings
    --------
    :meth:`create` calls the non-existent method ``generate_array`` (the method is named :meth:`generateArray`), so that
    it raises ``AttributeError`` and no database can be generated with this class; use
    :class:`~PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase` instead.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : Working transactional generator.

    Notes
    -----
    The lengths are drawn from [1, ``numItems``), tuned by single units until their sum is
    ``numLines * avgItemsPerLine``, and corrected until all lie in [1, ``numItems``] and are not all equal. The items of
    a transaction would be chosen uniformly without replacement.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.generateDatabase.generateTransactionalDatabase import generateTransactionalDatabase
    >>> generator = generateTransactionalDatabase(5, 3, 8)
    >>> generator.create()
    Traceback (most recent call last):
        ...
    AttributeError: 'generateTransactionalDatabase' object has no attribute 'generate_array'
    >>> np.random.seed(0)
    >>> lengths = generator.generateArray(5, 3, 8)
    >>> lengths.tolist(), int(lengths.sum())
    ([4, 5, 1, 2, 3], 15)

    From a terminal, the program first writes a demonstration database and then generates ``outputFile``; both steps
    fail with the error above:

    .. code-block:: console

       $ python -m PAMI.extras.generateDatabase.generateTransactionalDatabase numLines avgItemsPerLine numItems outputFile sep
    """

    def __init__(self, numLines, avgItemsPerLine, numItems) -> None:

        self.numLines = numLines
        self.avgItemsPerLine = avgItemsPerLine
        self.numItems = numItems
        self.db = []
    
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
        """Generate the transactions; currently raises ``AttributeError``.

        Returns
        -------
        None

        Raises
        ------
        AttributeError
            Always, because the method calls the non-existent ``generate_array``.
        """
        #db = set()

        values = self.generate_array(self.numLines, self.avgItemsPerLine, self.numItems)

        for value in values:
            line = np.random.choice(range(1, self.numItems + 1), value, replace=False)
            self.db.append(line)

    def save(self,sep,filename) -> None:
        """Write the transactions to a text file, one transaction per line.

        Parameters
        ----------
        sep : str
            Separator of the items of a line.
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """

        with open(filename, 'w') as f:
            for line in self.db:
                f.write(sep.join(map(str, line)) + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the transactions as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with one row per transaction and one column per item position; shorter transactions are padded with NaN.
        """
        df = pd.DataFrame(self.db)
        return df
        

if __name__ == "__main__":
    # test the class
    db = generateTransactionalDatabase(10, 5, 10)
    db.create()
    db.save('\t', 'db1.txt')
    #print(db.getTransactions())

    obj = generateTransactionalDatabase(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
    obj.create()
    obj.save(sys.argv[5], sys.argv[4])
    # print(obj.getTransactions())
    