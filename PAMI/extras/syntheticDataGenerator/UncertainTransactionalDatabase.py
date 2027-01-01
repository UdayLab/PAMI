"""UncertainTransactionalDatabase: generator of synthetic uncertain transactional databases.

The generator is implemented by the class :class:`UncertainTransactionalDatabase`.
"""

import numpy as np
import pandas as pd
import time
import os
import psutil


class UncertainTransactionalDatabase:
    r"""Generator of a synthetic uncertain transactional database.

    In an uncertain transactional database every item of a transaction carries an existential probability, the
    probability that the item really occurs in it. The generator creates such a database over the items
    1, ..., ``numItems``, with Poisson-distributed or uniformly distributed transaction lengths and uniformly
    distributed probabilities, for testing the uncertain frequent-pattern miners.

    Parameters
    ----------
    databaseSize : int
        Number of transactions.
    avgItemsPerTransaction : float
        Mean number of items per transaction: the rate of the Poisson distribution, or half the upper bound of the
        uniform distribution (see Notes).
    numItems : int
        Number of items; the items are the integers 1, ..., ``numItems``.
    sep : str, default='\t'
        Separator of the items and of the probabilities in a line.
    itemDist : str, default='poisson'
        Distribution of the transaction lengths: ``'poisson'``, or any other value for the uniform distribution.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.TransactionalDatabase.TransactionalDatabase : Transactions without probabilities.

    Notes
    -----
    With ``itemDist='poisson'`` the length of a transaction is drawn from a Poisson distribution with rate
    ``avgItemsPerTransaction``; otherwise it is drawn uniformly from the integers
    :math:`1, \ldots, \max(2, \lfloor 2 \cdot avg \rfloor) - 1`. The length is then clipped to [1, ``numItems``], so
    that the realised mean differs slightly from ``avgItemsPerTransaction``. The items are chosen uniformly without
    replacement, and each probability is drawn uniformly from {0.001, 0.002, ..., 1.000} and written with three decimals,
    so that no item has probability 0. A line has the
    form

    .. code-block:: text

       item1<sep>item2<sep>...<sep>itemK:prob1<sep>prob2<sep>...<sep>probK

    The generator uses ``numpy.random``, so that ``numpy.random.seed`` makes the output reproducible.

    Examples
    --------
    >>> import numpy as np
    >>> from PAMI.extras.syntheticDataGenerator.UncertainTransactionalDatabase import UncertainTransactionalDatabase
    >>> np.random.seed(0)
    >>> generator = UncertainTransactionalDatabase(3, 2, 5)
    >>> generator.create()
    >>> generator.save("uncertainDatabase.txt")
    >>> print(open("uncertainDatabase.txt").read())
    3	1	5:0.805	0.600	0.071
    4:0.552
    3	5	4:0.710	0.848	0.432
    <BLANKLINE>
    >>> generator.getTransactions().columns.tolist()
    ['transaction']
    """
    def __init__(self,
                 databaseSize: int,
                 avgItemsPerTransaction: float,
                 numItems: int,
                 sep: str = '\t',
                 itemDist: str = 'poisson'  # 'poisson' or 'uniform' distribution for item counts
                 ):
        self.databaseSize = databaseSize
        self.avgItems = avgItemsPerTransaction
        self.numItems = numItems
        self.sep = sep
        self.itemDist = itemDist
        self._proc = psutil.Process(os.getpid())

    def create(self):
        """Generate the uncertain transactions.

        The runtime and the memory of the process are recorded at the end.

        Returns
        -------
        None
        """
        start = time.time()
        transactions = []

        for _ in range(self.databaseSize):
            # determine number of items in this transaction
            if self.itemDist == 'poisson':
                k = np.random.poisson(lam=self.avgItems)
            else:
                k = np.random.randint(1, max(2, int(2 * self.avgItems)))
            k = max(1, min(k, self.numItems))

            # sample unique item IDs
            items = np.random.choice(
                np.arange(1, self.numItems + 1), size=k, replace=False
            )
            items = list(map(str, items))

            # generate a random probability for each item
            # probabilities in {0.001, ..., 1.000}, so that no item has probability 0
            probs = np.random.randint(1, 1001, size=k) / 1000
            probs = [f"{p:.3f}" for p in probs]

            # format: "item1 item2 ... itemk:prob1 prob2 ... probk"
            txn_str = f"{self.sep.join(items)}:{self.sep.join(probs)}"
            transactions.append(txn_str)

        # build DataFrame
        self._df = pd.DataFrame({'transaction': transactions})

        end = time.time()
        self._runtime = end - start
        self._rss = self._proc.memory_info().rss
        self._uss = self._proc.memory_full_info().uss

    def save(self, filename: str):
        """Write the transactions to a text file, one transaction per line and without a header.

        Parameters
        ----------
        filename : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(filename, 'w', encoding='utf-8') as f:
            for txn in self._df['transaction']:
                f.write(txn + '\n')

    def getTransactions(self) -> pd.DataFrame:
        """Return the generated transactions.

        Returns
        -------
        pandas.DataFrame
            Data frame with one column, ``transaction``, whose cells are the lines written by :meth:`save`.
        """
        return self._df

    def getRuntime(self) -> float:
        """Return the time taken by :meth:`create`.

        Returns
        -------
        float
            Wall-clock time of the last call of :meth:`create`, in seconds.
        """
        return self._runtime

    def getMemoryRSS(self) -> int:
        """Return the resident set size (RSS) recorded by the generation.

        Returns
        -------
        int
            RSS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._rss

    def getMemoryUSS(self) -> int:
        """Return the unique set size (USS) recorded by the generation.

        Returns
        -------
        int
            USS memory of the process, in bytes, measured at the end of :meth:`create`.
        """
        return self._uss


# Example usage:
# obj = UncertainTransactionalDatabase(
#     databaseSize=100000,
#     avgItemsPerTransaction=10,
#     numItems=1000,
#     sep='\t',
#     itemDist='poisson'
# )
# obj.create()
# obj.save('uncertainTDB.csv')
# df = obj.getTransactions()
# print('Runtime:', obj.getRuntime())
# print('Memory (RSS):', obj.getMemoryRSS())
# print('Memory (USS):', obj.getMemoryUSS())
