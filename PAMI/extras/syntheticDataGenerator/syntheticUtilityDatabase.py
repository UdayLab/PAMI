"""syntheticUtilityDatabase: generator of synthetic utility databases.

The generator is implemented by the class :class:`syntheticUtilityDatabase`.
"""

import random as _rd
import psutil,os,time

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
        Controls the transaction lengths, which are drawn uniformly from [1, ``avgTransactionLength + 20``]; it must
        not exceed ``numOfItems``.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.UtilityDatabase.UtilityDatabase : Dense table of internal utilities.

    Notes
    -----
    For every transaction, a length :math:`L` is drawn uniformly from [1, ``avgTransactionLength + 20``], so that the
    mean length is ``avgTransactionLength / 2 + 10.5`` rather than ``avgTransactionLength``. :math:`L` items are drawn
    uniformly *with* replacement, so that an item can repeat in a transaction, and :math:`L` utilities are drawn
    uniformly from [1, ``maxUtilRange``]; their sum is written as the transaction utility. The third section of the line
    is not these utilities but 13 random integers whose sum is approximately 2000, independent of :math:`L` (see the bug
    list of the documentation). A line is therefore

    .. code-block:: text

       i1<TAB>...<TAB>iL<TAB>:sum of the L utilities:u1<TAB>...<TAB>u13<TAB>

    The generator uses the module :mod:`random`, so that ``random.seed`` makes the output reproducible. Importing the
    module prints an error message because of a stray ``else`` branch of its ``__main__`` test.

    The program was written by A. Hemanth Sree Sai under the supervision of Professor Rage Uday Kiran.

    Examples
    --------
    >>> import random
    >>> from PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase import syntheticUtilityDatabase
    >>> random.seed(0)
    >>> generator = syntheticUtilityDatabase(2, 10, 5, 3)
    >>> generator.createSyntheticUtilityDatabase("utilityDatabase.txt")
    >>> for line in open("utilityDatabase.txt"):
    ...     items, utility, utilities = line.rstrip("\n").split(":")
    ...     print(len(items.split()), utility, len(utilities.split()))
    13 38 13
    23 76 13

    From a terminal, the program writes a demonstration database of 100000 transactions to ``T10_util-12.csv``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase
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

        If ``avgTransactionLength`` exceeds ``numOfItems``, an error message is printed and nothing is written. The runtime and the memory of the process are recorded at the end.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        if self.avgTransactionLength > self.numOfItems:
            print("Error: avgTransactionLength cannot exceed numOfItems.")
            return

        with open(outputFile, 'w') as writer:
            for _ in range(self.totalTransactions):
                length = _rd.randint(1, self.avgTransactionLength + 20)
                items = [_rd.randint(1, self.numOfItems) for _ in range(length)]
                utilities = [_rd.randint(1, self.maxUtilRange) for _ in range(length)]

                # Generating 13 random numbers with a target sum of 2000
                randomNumbers = self.createRandomNumbers(13, 2000)

                # Checking if avgTransactionLength exceeds numOfItems
                if self.avgTransactionLength > self.numOfItems:
                    print("Error: avgTransactionLength cannot exceed numOfItems.")
                    return

                st = '\t'.join(map(str, items)) + '\t:' + str(sum(utilities)) + ':'
                st1 = '\t'.join(map(str, randomNumbers)) + '\t'

                writer.write(f"{st}{st1}\n")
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
        """Write :attr:`transactions` to a tab-separated file.

        The generated database is written by :meth:`createSyntheticUtilityDatabase`; :attr:`transactions` is never filled, so that this method writes an empty file.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(outputFile, 'w') as f:
            for transaction in self.transactions:
                f.write('\t'.join(map(str, transaction)) + '\n')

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
    obj = syntheticUtilityDatabase(100000, 870, 100, 10)
    obj.createSyntheticUtilityDatabase("T10_util-12.csv")
    print("create SyntheticUtilityDatabase is complete.")
    print("Total Memory in USS:", obj.getMemoryUSS())
    print("Total Memory in RSS", obj.getMemoryRSS())
    print("Total ExecutionTime in seconds:", obj.getRuntime())
else:
    print("Error! The number of input parameters does not match the total number of parameters provided")
