"""Generate synthetic fuzzy transactions for PAMI miners."""

from random import Random

import pandas as pd


class FuzzyDatabase:
    """Generate baskets of distinct item IDs with independent fuzzy memberships.

    Basket lengths are uniform from 1 through maxItemsPerTransaction. Present
    items receive a uniform membership in steps of 0.001 from 0.001 to 1.
    Use a seed to reproduce the dataset.
    """

    def __init__(self, databaseSize, numItems, maxItemsPerTransaction, seed=None):
        if databaseSize < 0:
            raise ValueError("databaseSize must be nonnegative")
        if not 1 <= maxItemsPerTransaction <= numItems:
            raise ValueError("maxItemsPerTransaction must be between 1 and numItems")
        self.databaseSize = databaseSize
        self.numItems = numItems
        self.maxItemsPerTransaction = maxItemsPerTransaction
        self.seed = seed
        self._transactions = None

    def create(self):
        """Generate and return a DataFrame accepted directly by FuzzyCMine."""
        rng = Random(self.seed)
        item_ids = range(1, self.numItems + 1)
        rows = []
        for _ in range(self.databaseSize):
            size = rng.randint(1, self.maxItemsPerTransaction)
            items = [str(item) for item in rng.sample(item_ids, size)]
            memberships = [rng.randint(1, 1000) / 1000 for _ in items]
            rows.append((items, memberships))
        self._transactions = pd.DataFrame(rows, columns=['Transactions', 'fuzzyValues'])
        return self._transactions

    def save(self, filename):
        """Write the generated transactions in PAMI's tab-separated fuzzy format."""
        if self._transactions is None:
            raise ValueError("Call create() before save()")
        with open(filename, 'w', encoding='utf-8') as output:
            for items, memberships in self._transactions.itertuples(index=False, name=None):
                labels = '\t'.join(items)
                values = '\t'.join(map(str, memberships))
                output.write(f'{labels}:{values}\n')
