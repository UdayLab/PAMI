"""TemporalDatabase: generator of synthetic temporal databases.

The generator is implemented by the class :class:`TemporalDatabase`.
"""

import pandas as pd
import numpy as np
import sys
import time
import os
import psutil

class TemporalDatabase:

    r"""Generator of a synthetic temporal database.

    A temporal database is a transactional database in which every transaction carries a timestamp; it is the input
    of the periodic-frequent, partial-periodic and other temporal pattern miners. The generator creates
    ``databaseSize`` transactions over the items 1, ..., ``numItems`` whose total number of items is exactly
    ``databaseSize * avgItemsPerTransaction``, and whose timestamps are non-decreasing integers with occasional
    repetitions and gaps controlled by two probabilities.

    Parameters
    ----------
    databaseSize : int
        Number of transactions.
    avgItemsPerTransaction : int
        Average number of items per transaction; the sum of the transaction lengths is exactly
        ``databaseSize * avgItemsPerTransaction``.
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.
    sep : str, default='\t'
        Separator of the timestamp and the items in a line of the file written by :meth:`save`.
    occurrenceProbabilityOfSameTimestamp : float, default=0.1
        Probability, in [0, 1], that a transaction keeps the timestamp of the previous one.
    occurrenceProbabilityToSkipSubsequentTimestamp : float, default=0.1
        Probability, in [0, 1], that a new timestamp skips one value (increases by 2 instead of 1).

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : Transactions without timestamps.
    PAMI.extras.dbStats.TemporalDatabase.TemporalDatabase : Statistics of the generated database.

    Notes
    -----
    The timestamps start from 0. For every transaction a coin with probability
    ``occurrenceProbabilityOfSameTimestamp`` decides whether it reuses the current timestamp; otherwise the timestamp
    increases by 2 with probability ``occurrenceProbabilityToSkipSubsequentTimestamp`` and by 1 otherwise. The
    transaction lengths are then drawn as integers in [1, ``numItems``], scaled and rounded so that their sum is
    ``databaseSize * avgItemsPerTransaction``, and adjusted by single units until the sum is exact. Rounding can give a
    transaction 0 items, which is written as a line with only its timestamp. The items of a transaction are chosen
    uniformly without replacement; a length above ``numItems`` raises ``ValueError``. The generator uses
    ``numpy.random``, so that ``numpy.random.seed`` makes the output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.TemporalDatabase import TemporalDatabase
    >>> np.random.seed(0)
    >>> generator = TemporalDatabase(5, 3, 8)
    >>> generator.create()
    >>> generator.save("temporalDatabase.txt")
    >>> print(open("temporalDatabase.txt").read())
    1	3	4
    2	6
    3	5	6	2	7
    4	5	3	8	2
    4	7	2	6	4
    <BLANKLINE>
    >>> generator.getTransactions()
      Timestamp         Items
    0         1        [3, 4]
    1         2           [6]
    2         3  [5, 6, 2, 7]
    3         4  [5, 3, 8, 2]
    4         4  [7, 2, 6, 4]

    From a terminal, the program reads seven arguments (the ``outputFile`` argument is currently ignored and the
    database is written to ``temporalDatabase.txt``; see the bug list of the documentation); with other arguments it
    generates a demonstration database of 100000 transactions:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.TemporalDatabase databaseSize avgItemsPerTransaction numItems outputFile occurrenceProbabilityOfSameTimestamp occurrenceProbabilityToSkipSubsequentTimestamp sep
    """
    def __init__(self, databaseSize: int,
                 avgItemsPerTransaction: int,
                 numItems: int,
                 sep: str = '\t',
                 occurrenceProbabilityOfSameTimestamp: float = 0.1,
                 occurrenceProbabilityToSkipSubsequentTimestamp: float = 0.1) -> None:

        self.df = None
        self.outputFile = None
        self._memoryRSS = None
        self._memoryUSS = None
        self._runTime = None
        self.current_timestamp = None
        self.db = None
        self.databaseSize = databaseSize
        self.avgItemsPerTransaction = avgItemsPerTransaction
        self.numItems = numItems
        self.sep = sep
        self.occurrenceProbabilityOfSameTimestamp = occurrenceProbabilityOfSameTimestamp
        self.occurrenceProbabilityToSkipSubsequentTimestamp = occurrenceProbabilityToSkipSubsequentTimestamp

    @staticmethod
    def performCoinFlip(probability: float) -> bool:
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
        """Draw transaction lengths whose sum is ``sumRes`` and store them in ``array``.

        Parameters
        ----------
        array : list of list
            One ``[transactionIndex, length]`` pair per transaction; the lengths are overwritten.
        sumRes : int
            Required sum of the lengths.

        Returns
        -------
        list of list
            ``array`` with the new lengths.

        Raises
        ------
        ValueError
            If no length can be decreased (all are 1) or increased (all are ``numItems``) to reach ``sumRes``.
        """
        num_transactions = len(array)
        # Initialize values randomly between 1 and numItems
        values = np.random.randint(1, self.numItems + 1, num_transactions)

        # normalize values to ensure sum equals sumRes
        values = values / np.sum(values) * sumRes
        values = np.round(values).astype(int)


        # Adjust values to ensure sum equals sumRes
        while np.sum(values) != sumRes:
            current_sum = np.sum(values)
            if current_sum > sumRes:
                # Decrease the value of a random index
                indices = np.where(values > 1)[0]
                if len(indices) == 0:
                    raise ValueError("Cannot adjust values to meet sumRes")
                idx = np.random.choice(indices)
                values[idx] -= 1
            else:
                # Increase the value of a random index
                indices = np.where(values < self.numItems)[0]
                if len(indices) == 0:
                    raise ValueError("Cannot adjust values to meet sumRes")
                idx = np.random.choice(indices)
                values[idx] += 1

        # Assign adjusted values back to array
        for i in range(len(array)):
            array[i][1] = values[i]

        return array

    def create(self) -> None:
        """Generate the timestamps and the transactions.

        The runtime and the memory of the process are recorded at the end.

        Returns
        -------
        None
        """
        start = time.time()

        self.db = []
        lineSize = []


        self.current_timestamp = 0  # Initialize current timestamp
        sumRes = self.databaseSize * self.avgItemsPerTransaction  # Total number of items

        for i in range(self.databaseSize):
            # Determine the timestamp
            if self.performCoinFlip(self.occurrenceProbabilityOfSameTimestamp):
                timestamp = self.current_timestamp
            else:
                if self.performCoinFlip(self.occurrenceProbabilityToSkipSubsequentTimestamp):
                    self.current_timestamp += 2
                else:
                    self.current_timestamp += 1
                timestamp = self.current_timestamp

            self.db.append([timestamp])  # Start the transaction with the timestamp

            lineSize.append([i, 0])  # Initialize lineSize with 0 for each transaction

        # Adjust lineSize to ensure sum of sizes equals sumRes
        lineSize = self.tuning(lineSize, sumRes)

        # For each transaction, generate items
        for i in range(len(lineSize)):
            transaction_index = lineSize[i][0]
            num_items = lineSize[i][1]

            if num_items > self.numItems:
                raise ValueError(
                    "Error: Either increase numItems or decrease avgItemsPerTransaction or modify percentage")
            items = np.random.choice(range(1, self.numItems + 1), num_items, replace=False)
            self.db[transaction_index].extend(items)

        self._runTime = time.time() - start
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def save(self, outputFile: str = None) -> None:
        """Write the database to a text file, one transaction per line.

        Parameters
        ----------
        outputFile : str or None, default=None
            Name of the output file; None writes ``temporalDatabase.txt``. A line is the timestamp followed by the items, separated by ``sep``.

        Returns
        -------
        None
        """
        if outputFile is not None:
            self.outputFile = outputFile
        else:
            self.outputFile = "temporalDatabase.txt"

        with open(self.outputFile, 'w') as writer:
            for line in self.db:
                writer.write(self.sep.join(map(str, line)) + '\n')

    def getRuntime(self) -> float:
        """Return the time taken by :meth:`create`.

        Returns
        -------
        float
            Wall-clock time of the last call of :meth:`create`, in seconds.
        """
        return self._runTime
    
    def getMemoryRSS(self) -> int:
        """Return the resident set size (RSS) recorded by the generation.

        Returns
        -------
        int
            RSS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._memoryRSS
    
    def getMemoryUSS(self) -> int:
        """Return the unique set size (USS) recorded by the generation.

        Returns
        -------
        int
            USS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._memoryUSS

    def getTransactions(self) -> None:
        """Return the database as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Timestamp`` (int) and ``Items`` (list of item numbers); it is also stored in :attr:`df`.
        """
        # merge all the transactions into a single DataFrame
        timestamps = []
        transactions = []

        for line in self.db:
            timestamps.append(line[0])
            transactions.append(line[1:])

        self.df = pd.DataFrame([timestamps, transactions], index=['Timestamp', 'Items']).T

        return self.df

if __name__ == '__main__':
    if len(sys.argv) == 7:
        obj = TemporalDatabase(
            databaseSize=int(sys.argv[1]),
            avgItemsPerTransaction=int(sys.argv[2]),
            numItems=int(sys.argv[3]),
            occurrenceProbabilityOfSameTimestamp=float(sys.argv[5]),
            occurrenceProbabilityToSkipSubsequentTimestamp=float(sys.argv[6]),
            sep=sys.argv[7]
        )
        obj.create()
        obj.save()
    else:
        print("Usage: python TemporalDatabase.py <databaseSize> <avgItemsPerTransaction> <numItems> <outputFile> <occurrenceProbabilityOfSameTimestamp> <occurrenceProbabilityToSkipSubsequentTimestamp> <sep> ")

        obj = TemporalDatabase(
            databaseSize=100000,
            avgItemsPerTransaction=10,
            numItems=50,
            sep="\t",
            occurrenceProbabilityOfSameTimestamp=0.1,
            occurrenceProbabilityToSkipSubsequentTimestamp=0.1
        )
        obj.create()
        obj.save("temporalDatabase.txt")

        print(obj.getTransactions())

        sys.exit(1)