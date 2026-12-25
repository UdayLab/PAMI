"""UtilityDatabase: generator of synthetic quantity tables with item utilities.

The generator is implemented by the class :class:`UtilityDatabase`.
"""

import numpy as np
import pandas as pd
import random
import psutil, os, time


class UtilityDatabase:
    """Generator of a synthetic table of internal utilities and of item external utilities.

    In utility mining, the internal utility of an item in a transaction is its quantity, and its external utility is its
    unit profit. This generator draws, for every entry (transaction), an internal utility for *every* item, and draws
    one external utility per item. It writes the entries as a dense table and the item utilities as two
    tab-separated files.

    Parameters
    ----------
    databaseSize : int
        Number of entries (transactions).
    numItems : int
        Number of items; every entry holds one value per item.
    avgItemsPerTransaction : int
        Stored but not used: every entry contains all ``numItems`` items.
    minInternalUtilityValue : int
        Smallest internal utility (inclusive).
    maxInternalUtilityValue : int
        Largest internal utility (inclusive).
    minExternalUtilityValue : int
        Stored but not used: the external utilities are drawn from [100, 900].
    maxExternalUtilityValue : int
        Stored but not used: the external utilities are drawn from [100, 900].

    Attributes
    ----------
    entries : list of tuple
        One ``(numpy.ndarray of internal utilities, sum of the internal utilities)`` pair per entry.
    ExternalUtilityData : dict of str to int
        Maps ``'item1'``, ..., ``'itemN'`` to its external utility; drawn by the constructor.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.syntheticUtilityDatabase.syntheticUtilityDatabase : Sparse utility database.

    Notes
    -----
    The internal utilities are drawn uniformly from the integers in [``minInternalUtilityValue``,
    ``maxInternalUtilityValue``] with ``numpy.random``, and the external utilities uniformly from the integers in
    [100, 900] with the module :mod:`random`; both generators must be seeded for a reproducible output. The file
    written by :meth:`save` is not in the transaction format of the PAMI utility miners
    (``items:transactionUtility:utilities``): every line is the entry number, the ``numItems`` internal utilities and
    their sum, separated by tabs.

    Examples
    --------
    >>> import random
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.UtilityDatabase import UtilityDatabase
    >>> np.random.seed(0); random.seed(0)
    >>> generator = UtilityDatabase(3, 4, 2, 1, 5, 1, 10)
    >>> generator.create()
    >>> generator.save("utilityTable.txt")
    >>> print(open("utilityTable.txt").read())
    1	5	1	4	4	14
    2	4	2	4	3	13
    3	5	1	1	5	12
    <BLANKLINE>
    >>> generator.ExternalUtilityData
    {'item1': 494, 'item2': 876, 'item3': 530, 'item4': 141}

    From a terminal, the program generates a demonstration table of 100000 entries over 2000 items and writes the
    files ``utility_data-6.csv``, ``items_internal_utility.csv`` and ``items_external_utility.csv``:

    .. code-block:: console

       $ python -m PAMI.extras.syntheticDataGenerator.UtilityDatabase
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
            Maps ``'item1'``, ..., ``'itemN'`` to an integer drawn uniformly from [100, 900].
        """
        items = range(1, self.numItems + 1)
        ExternalUtilityData = {f'item{item}': random.randint(100, 900) for item in items}
        return ExternalUtilityData

    def create(self):
        """Generate the entries and append them to :attr:`entries`.

        Every entry holds an internal utility for each of the ``numItems`` items and their sum.

        Returns
        -------
        None
        """
        self._startTime = time.time()
        for entry_id in range(1, self.databaseSize + 1):
            #entry_length = np.random.randint(1, self.avgItemsPerTransaction * 2)
            entry = np.random.randint(self.minInternalUtilityValue, self.maxInternalUtilityValue + 1,
                                      size=self.numItems)
            entry_sum = entry.sum()
            self.entries.append((entry, entry_sum))
        self._endTime = time.time()

    def save(self, fileName):
        """Write the entries to a tab-separated text file without a header.

        Parameters
        ----------
        fileName : str
            Name of the output file; a line is the entry number, the internal utilities and their sum.

        Returns
        -------
        None
        """
        with open(fileName, 'w') as file:
            for idx, (entry, entry_sum) in enumerate(self.entries, start=1):
                entry_str = '\t'.join(map(str, entry))
                file.write(f'{idx}\t{entry_str}\t{entry_sum}\n')

    def getMemoryUSS(self) -> float:

        """Return the unique set size (USS) of the process.

        Returns
        -------
        float
            USS memory of the current process, in bytes, measured when this method is called.
        """
        process = psutil.Process(os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        return self._memoryUSS

    def getMemoryRSS(self) -> float:

        """Return the resident set size (RSS) of the process.

        Returns
        -------
        float
            RSS memory of the current process, in bytes, measured when this method is called.
        """
        process = psutil.Process(os.getpid())
        self._memoryRSS = process.memory_info().rss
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
        """Draw a new internal utility for every item and write them to a tab-separated file.

        The values are drawn anew and are unrelated to :attr:`entries`.

        Parameters
        ----------
        fileName : str
            Name of the output file, with the header ``Item<TAB>Internal Utility Value``.

        Returns
        -------
        None
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        internal_utility_data = [np.random.randint(self.minInternalUtilityValue, self.maxInternalUtilityValue + 1) for _
                                 in items]
        data = {'Item': items, 'Internal Utility Value': internal_utility_data}
        df = pd.DataFrame(data)
        df.to_csv(fileName, sep='\t', index=False)

    def Saveitemsexternalutilityvalues(self, fileName):
        """Write the external utilities to a tab-separated file.

        The item names are shuffled, whereas the values keep the order item1, ..., itemN, so that a row does not pair an item with its own external utility (see the bug list of the documentation).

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
                'External Utility Value': list(self.ExternalUtilityData.values())}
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
        """Draw a new internal utility for every item and return them.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Item`` (int, in random order) and ``Internal Utility Value`` (int).
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        InternalUtilityData = [np.random.randint(self.minInternalUtilityValue, self.maxInternalUtilityValue + 1) for _
                                 in items]
        data = {'Item': items, 'Internal Utility Value': InternalUtilityData}
        df = pd.DataFrame(data)
        return df

    def GetExternalUtilityData(self):
        """Return the external utilities as a data frame.

        Returns
        -------
        pandas.DataFrame
            Data frame with the columns ``Item`` (str, shuffled) and ``External Utility Value`` (int, in the order item1, ..., itemN); as in :meth:`Saveitemsexternalutilityvalues`, the rows do not match.
        """
        items = random.sample(range(1, self.numItems + 1), self.numItems)
        data = {'Item': [f'item{item}' for item in items],
                'External Utility Value': list(self.ExternalUtilityData.values())}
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
    data_generator = UtilityDatabase(100000, 2000, 10, 1, 100, 1, 10)
    data_generator.create()
    data_generator.save("utility_data-6.csv")
    data_generator.SaveItemsInternalUtilityValues("items_internal_utility.csv")
    data_generator.Saveitemsexternalutilityvalues("items_external_utility.csv")
    utilityDataFrame = data_generator.GetUtilityData()
    print('Runtime: ' + str(data_generator.getRuntime()))
    print('Memory (RSS): ' + str(data_generator.getMemoryRSS()))
    print('Memory (USS): ' + str(data_generator.getMemoryUSS()))
    InternalUtilityData_ = data_generator.GetInternalUtilityData()
    ExternalUtilityData_ = data_generator.GetExternalUtilityData()

    for _ in range(10):  # Print pairs for demonstration, adjust the range as needed
        data_generator.GenerateAndPrintItemPairs()



















































