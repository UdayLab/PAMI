"""UtilityDatabase: generator of synthetic utility databases with item external utilities.

The generator is implemented by the class :class:`UtilityDatabase`.
"""

import numpy as np
import pandas as pd
import random
import psutil, os, time, sys


class UtilityDatabase:
    r"""Generator of a synthetic utility database and of the item external utilities.

    In utility mining, the internal utility of an item in a transaction is its quantity, and its external utility is its
    unit profit; the utility of the item in the transaction is their product. This generator draws one external
    utility per item and, for every entry (transaction), a set of about ``avgItemsPerTransaction`` items with their
    internal utilities. It writes the entries in the format ``items:transactionUtility:utilities`` of the PAMI
    high-utility pattern miners, and the item utilities as two tab-separated files.

    Parameters
    ----------
    databaseSize : int
        Number of entries (transactions).
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.
    avgItemsPerTransaction : int
        Average number of items per entry (see Notes).
    minInternalUtilityValue : int
        Smallest internal utility (inclusive).
    maxInternalUtilityValue : int
        Largest internal utility (inclusive).
    minExternalUtilityValue : int
        Smallest external utility (inclusive).
    maxExternalUtilityValue : int
        Largest external utility (inclusive).

    Attributes
    ----------
    entries : list of tuple
        One ``(numpy.ndarray of internal utilities, sum of the internal utilities)`` pair per entry; the array has one
        value per item, 0 for an item that is not in the entry.
    ExternalUtilityData : dict of str to int
        Maps ``'item1'``, ..., ``'itemN'`` to its external utility; drawn by the constructor.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase.syntheticUtilityDatabase : Utility database with random utilities.

    Notes
    -----
    The external utilities are drawn uniformly from the integers in [``minExternalUtilityValue``,
    ``maxExternalUtilityValue``] with the module :mod:`random`. The number of items of an entry is drawn uniformly from
    :math:`1, \ldots, \max(2, \lfloor 2 \cdot avg \rfloor) - 1`, whose mean is ``avgItemsPerTransaction`` for an
    integer average, and clipped to [1, ``numItems``]; the items are chosen uniformly without replacement, and their
    internal utilities are drawn uniformly from the integers in [``minInternalUtilityValue``,
    ``maxInternalUtilityValue``] with ``numpy.random``. Both generators must be seeded for a reproducible output. In the
    file written by :meth:`save`, the utility of an item is its internal utility times its external utility, and the
    transaction utility is the sum of these utilities; an item whose internal utility is 0 is left out.

    Examples
    --------
    >>> import random
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.UtilityDatabase import UtilityDatabase
    >>> np.random.seed(0); random.seed(0)
    >>> generator = UtilityDatabase(3, 4, 2, 1, 5, 1, 10)
    >>> generator.create()
    >>> generator.save("utilityDatabase.txt")
    >>> print(open("utilityDatabase.txt").read())
    3:4:4
    1	3:12:7	5
    4:5:5
    <BLANKLINE>
    >>> generator.ExternalUtilityData
    {'item1': 7, 'item2': 7, 'item3': 1, 'item4': 5}

    From a terminal, the program generates a database from the arguments and writes it to ``outputFile``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.UtilityDatabase databaseSize numItems avgItemsPerTransaction minInternalUtilityValue maxInternalUtilityValue minExternalUtilityValue maxExternalUtilityValue outputFile
    """
    def __init__(self, databaseSize, numItems, avgItemsPerTransaction,
                 minInternalUtilityValue, maxInternalUtilityValue,
                 minExternalUtilityValue, maxExternalUtilityValue):
        self.databaseSize = databaseSize
        self.numItems = numItems
        self.avgItemsPerTransaction = avgItemsPerTransaction
        self.minInternalUtilityValue = minInternalUtilityValue
        self.maxInternalUtilityValue = maxInternalUtilityValue
        self.minExternalUtilityValue = minExternalUtilityValue
        self.maxExternalUtilityValue = maxExternalUtilityValue
        self.entries = []
        self.ExternalUtilityData = self.GenerateExternalUtilityData()
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()

    def GenerateExternalUtilityData(self):
        """Draw an external utility for every item.

        Returns
        -------
        dict of str to int
            Maps ``'item1'``, ..., ``'itemN'`` to an integer drawn uniformly from [``minExternalUtilityValue``, ``maxExternalUtilityValue``].
        """
        items = range(1, self.numItems + 1)
        ExternalUtilityData = {f'item{item}': random.randint(self.minExternalUtilityValue, self.maxExternalUtilityValue)
                               for item in items}
        return ExternalUtilityData

    def create(self):
        """Generate the entries and store them in :attr:`entries`, replacing those of an earlier call.

        The runtime and the memory of the process are recorded at the end.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        self.entries = []
        for entry_id in range(1, self.databaseSize + 1):
            entry_length = np.random.randint(1, max(2, int(2 * self.avgItemsPerTransaction)))
            entry_length = min(entry_length, self.numItems)
            items = np.random.choice(self.numItems, entry_length, replace=False)
            entry = np.zeros(self.numItems, dtype=int)
            entry[items] = np.random.randint(self.minInternalUtilityValue, self.maxInternalUtilityValue + 1,
                                             size=entry_length)
            entry_sum = entry.sum()
            self.entries.append((entry, entry_sum))
        self._endTime = time.time()
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss

    def save(self, fileName):
        """Write the entries to a text file in the format of the PAMI utility miners.

        A line is ``item<TAB>...<TAB>item:transactionUtility:utility<TAB>...<TAB>utility``, where the utility of an item is its internal utility times its external utility.

        Parameters
        ----------
        fileName : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(fileName, 'w') as file:
            for entry, _ in self.entries:
                items = [item for item in range(1, self.numItems + 1) if entry[item - 1] > 0]
                utilities = [int(entry[item - 1]) * self.ExternalUtilityData[f'item{item}'] for item in items]
                file.write('\t'.join(map(str, items)) + ':' + str(sum(utilities)) + ':' +
                           '\t'.join(map(str, utilities)) + '\n')

    def getMemoryUSS(self) -> float:

        """Return the unique set size (USS) recorded by the generation.

        Returns
        -------
        float
            USS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._memoryUSS

    def getMemoryRSS(self) -> float:

        """Return the resident set size (RSS) recorded by the generation.

        Returns
        -------
        float
            RSS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._memoryRSS

    def getRuntime(self) -> float:
        """Return the time taken by :meth:`create`.

        Returns
        -------
        float
            Wall-clock time of the last call of :meth:`create`, in seconds.
        """
        return self._endTime - self._startTime

    def SaveItemsInternalUtilityValues(self, fileName):
        """Write the total internal utility of every item over :attr:`entries` to a tab-separated file.

        The items are listed in random order (drawn with the module :mod:`random`).

        Parameters
        ----------
        fileName : str
            Name of the output file, with the header ``Item<TAB>Internal Utility Value``.

        Returns
        -------
        None
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        totals = [int(value) for value in sum((entry for entry, _ in self.entries), np.zeros(self.numItems, dtype=int))]
        internal_utility_data = [totals[item - 1] for item in items]
        data = {'Item': items, 'Internal Utility Value': internal_utility_data}
        df = pd.DataFrame(data)
        df.to_csv(fileName, sep='\t', index=False)

    def Saveitemsexternalutilityvalues(self, fileName):
        """Write the external utilities to a tab-separated file.

        The items are listed in random order (drawn with the module :mod:`random`), each with its own external utility.

        Parameters
        ----------
        fileName : str
            Name of the output file, with the header ``Item<TAB>External Utility Value``.

        Returns
        -------
        None
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        data = {'Item': [f'item{item}' for item in items],
                'External Utility Value': [self.ExternalUtilityData[f'item{item}'] for item in items]}
        df = pd.DataFrame(data)
        df.to_csv(fileName, sep='\t', index=False)

    def GetUtilityData(self):
        """Return the entries as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Entry ID`` (int), ``Entries`` (numpy.ndarray of internal utilities) and ``Sum`` (int).
        """
        data = {'Entry ID': range(1, len(self.entries) + 1),
                'Entries': [entry for entry, _ in self.entries],
                'Sum': [entry_sum for _, entry_sum in self.entries]}
        df = pd.DataFrame(data)
        return df

    def GetInternalUtilityData(self):
        """Return the total internal utility of every item over :attr:`entries`.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Item`` (int, in random order) and ``Internal Utility Value`` (int, the sum of the internal utilities of the item over all entries).
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        totals = [int(value) for value in sum((entry for entry, _ in self.entries), np.zeros(self.numItems, dtype=int))]
        InternalUtilityData = [totals[item - 1] for item in items]
        data = {'Item': items, 'Internal Utility Value': InternalUtilityData}
        df = pd.DataFrame(data)
        return df

    def GetExternalUtilityData(self):
        """Return the external utilities as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Item`` (str, in random order) and ``External Utility Value`` (int, the external utility of that item).
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        data = {'Item': [f'item{item}' for item in items],
                'External Utility Value': [self.ExternalUtilityData[f'item{item}'] for item in items]}
        df = pd.DataFrame(data)
        return df

    def GenerateAndPrintItemPairs(self):
        """Print the external utilities of two random items and their sum.

        Two lines are printed: ``itemA value: a<TAB>itemB value: b<TAB>Sum of values: a+b`` and ``a:b:a+b``.

        Returns
        -------
        None
        """
        items = random.sample(range(1, self.numItems + 1), 2)
        item1_id = f'item{items[0]}'
        item2_id = f'item{items[1]}'
        item1_value = self.ExternalUtilityData[item1_id]
        item2_value = self.ExternalUtilityData[item2_id]
        sum_values = item1_value + item2_value
        print(f"{item1_id} value: {item1_value}\t{item2_id} value: {item2_value}\tSum of values: {sum_values}")

        # Separate the sum with ' : '
        print(f"{item1_value}:{item2_value}:{sum_values}")


if __name__ == "__main__":
    if len(sys.argv) != 9:
        print("Usage: python UtilityDatabase.py databaseSize numItems avgItemsPerTransaction minInternalUtilityValue "
              "maxInternalUtilityValue minExternalUtilityValue maxExternalUtilityValue outputFile")
        sys.exit(1)
    data_generator = UtilityDatabase(*[int(value) for value in sys.argv[1:8]])
    data_generator.create()
    data_generator.save(sys.argv[8])
    print('Runtime: ' + str(data_generator.getRuntime()))
    print('Memory (RSS): ' + str(data_generator.getMemoryRSS()))
    print('Memory (USS): ' + str(data_generator.getMemoryUSS()))
