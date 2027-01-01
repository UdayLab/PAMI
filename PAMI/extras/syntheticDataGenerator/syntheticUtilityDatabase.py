"""syntheticUtilityDatabase: generator of synthetic utility databases.

The generator is implemented by the class :class:`syntheticUtilityDatabase`.
"""

import random as _rd
import psutil,os,time,sys

class syntheticUtilityDatabase:
    r"""Generator of a synthetic utility database in the colon-separated format.

    A utility database stores, for every transaction, its items, its transaction utility and the utility of every item.
    The generator writes ``totalTransactions`` lines in the format ``items:transactionUtility:utilities`` read by the
    PAMI high-utility pattern miners, with random items, lengths and utilities.

    Parameters
    ----------
    totalTransactions : int
        Number of transactions.
    numOfItems : int
        Number of items; the items are the integers 1, ..., ``numOfItems``.
    maxUtilRange : int
        Largest utility of an item (inclusive); utilities are drawn from [1, ``maxUtilRange``].
    avgTransactionLength : int
        Average number of items per transaction; it must not exceed ``numOfItems``.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.UtilityDatabase.UtilityDatabase : Utilities as quantities times unit profits.

    Notes
    -----
    For every transaction, a length :math:`L` is drawn uniformly from [1, ``2 * avgTransactionLength - 1``], so that
    the mean length is ``avgTransactionLength``, and clipped to ``numOfItems``. :math:`L` distinct items are drawn
    uniformly without replacement, and :math:`L` utilities are drawn uniformly from [1, ``maxUtilRange``]; their sum is
    written as the transaction utility. A line is therefore

    .. code-block:: text

       i1<TAB>...<TAB>iL:u1 + ... + uL:u1<TAB>...<TAB>uL

    The generator uses the module :mod:`random`, so that ``random.seed`` makes the output reproducible.

    The program was written by A. Hemanth Sree Sai under the supervision of Professor Rage Uday Kiran.

    Examples
    --------
    >>> import random
    >>> from PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase import syntheticUtilityDatabase
    >>> random.seed(0)
    >>> generator = syntheticUtilityDatabase(2, 10, 5, 3)
    >>> generator.createSyntheticUtilityDatabase("utilityDatabase.txt")
    >>> print(open("utilityDatabase.txt").read())
    7	1	5	8:15:4	4	3	4
    10	4	3:6:3	2	1
    <BLANKLINE>

    From a terminal, the program generates a database from the arguments and writes it to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase totalTransactions numOfItems maxUtilRange avgTransactionLength outputFile
    """

    def __init__(self, totalTransactions: int, numOfItems: int, maxUtilRange: int, avgTransactionLength: int) -> None:
        self.totalTransactions = totalTransactions
        self.numOfItems = numOfItems
        self.maxUtilRange = maxUtilRange
        self.avgTransactionLength = avgTransactionLength
        self.transactions = []
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()

    def createSyntheticUtilityDatabase(self, outputFile: str) -> None:
        """Generate the utility database and write it to a file.

        The transactions are stored in :attr:`transactions` and written by :meth:`save`. The runtime and the memory of the process are recorded at the end.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If ``avgTransactionLength`` exceeds ``numOfItems``.
        """
        self._startTime = time.time()
        if self.avgTransactionLength > self.numOfItems:
            raise ValueError("avgTransactionLength cannot exceed numOfItems")
        self.transactions = []
        for _ in range(self.totalTransactions):
            # uniform in [1, 2 * avg - 1], so that the mean length is avgTransactionLength
            length = min(_rd.randint(1, max(1, 2 * self.avgTransactionLength - 1)), self.numOfItems)
            items = _rd.sample(range(1, self.numOfItems + 1), length)
            utilities = [_rd.randint(1, self.maxUtilRange) for _ in range(length)]
            self.transactions.append((items, utilities))
        self.save(outputFile)
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        self._endTime = time.time()

    @staticmethod
    def createRandomNumbers(n: int, targetSum: int) -> list[float]:
        """Return ``n`` random integers whose sum is approximately ``targetSum``.

        ``n`` values are drawn uniformly from [0, 1], normalised to sum to 1, multiplied by ``targetSum`` and rounded, so that the sum can differ from ``targetSum`` by the rounding.

        Parameters
        ----------
        n : int
            Number of values.
        targetSum : int
            Desired sum of the values.

        Returns
        -------
        list of int
            The ``n`` rounded values.
        """
        randNumbers = [_rd.uniform(0, 1) for _ in range(n)]
        randSum = sum(randNumbers)
        normalizedNumbers = [num / randSum for num in randNumbers]
        result = [round(num * targetSum) for num in normalizedNumbers]
        return result

    def save(self, outputFile: str) -> None:
        """Write :attr:`transactions` to a file in the format ``items:transactionUtility:utilities``.

        :meth:`createSyntheticUtilityDatabase` fills :attr:`transactions` and calls this method.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(outputFile, 'w', encoding='utf-8') as f:
            for items, utilities in self.transactions:
                f.write('\t'.join(map(str, items)) + ':' + str(sum(utilities)) + ':' + '\t'.join(map(str, utilities))
                        + '\n')

    def getMemoryUSS(self) -> float:
        """Return the unique set size (USS) recorded by the generation.

        Returns
        -------
        int
            USS memory of the process, in bytes, measured at the end of :meth:`createSyntheticUtilityDatabase`.
        """

        return self._memoryUSS

    def getMemoryRSS(self) -> float:
        """Return the resident set size (RSS) recorded by the generation.

        Returns
        -------
        int
            RSS memory of the process, in bytes, measured at the end of :meth:`createSyntheticUtilityDatabase`.
        """

        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the time taken by :meth:`createSyntheticUtilityDatabase`.

        Returns
        -------
        float
            Wall-clock time of the last call of :meth:`createSyntheticUtilityDatabase`, in seconds.
        """

        return self._endTime - self._startTime

if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Usage: python syntheticUtilityDatabase.py totalTransactions numOfItems maxUtilRange "
              "avgTransactionLength outputFile")
        sys.exit(1)
    obj = syntheticUtilityDatabase(*[int(value) for value in sys.argv[1:5]])
    obj.createSyntheticUtilityDatabase(sys.argv[5])
    print("Total Memory in USS:", obj.getMemoryUSS())
    print("Total Memory in RSS", obj.getMemoryRSS())
    print("Total ExecutionTime in seconds:", obj.getRuntime())
