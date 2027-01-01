"""Subgraphs2FlatTransactions: conversion of subgraph-mining output into flat transactions.

The conversion is implemented by the class :class:`Subgraphs2FlatTransactions`.
"""

class Subgraphs2FlatTransactions:

    """Conversion of the output of subgraph mining into flat transactions.

    A frequent-subgraph miner such as gSpan reports, for every frequent subgraph (fragment), the identifiers of the graphs
    that contain it. The class inverts this mapping, so that every graph becomes a transaction whose items are the
    fragments it contains. These flat transactions can be mined with the itemset miners of PAMI, e.g. to find fragments
    that co-occur.

    See Also
    --------
    PAMI.subgraphMining.basic.gspan.GSpan : Frequent subgraph mining; ``getSubgraphGraphMapping`` returns the input.

    Examples
    --------
    >>> from PAMI.extras.convert.Subgraphs2FlatTransactions import Subgraphs2FlatTransactions
    >>> converter = Subgraphs2FlatTransactions()
    >>> converter.getFlatTransactions([{"FID": 0, "GIDs": [0, 1]}, {"FID": 1, "GIDs": [1]}])
    {0: [0], 1: [0, 1]}
    >>> converter.saveFlatTransactions("flatTransactions.txt")
    >>> print(open("flatTransactions.txt").read(), end="")
    0
    0 1
    """
    def __init__(self):
        self.flatTransactions = {}

    def getFlatTransactions(self, fidGidDictMap):
        """Return, for every graph, the sorted list of the fragments that it contains.

        Parameters
        ----------
        fidGidDictMap : list of dict
            One dictionary per fragment, with the keys ``'FID'`` (the fragment identifier) and ``'GIDs'`` (the identifiers of the graphs that contain it).

        Returns
        -------
        dict
            Maps every graph identifier to the sorted list of distinct fragment identifiers; it is also stored for :meth:`saveFlatTransactions`.
        """
        graphToSubgraphs = {}

        for mapping in fidGidDictMap:
            fid = mapping['FID']
            gids = mapping['GIDs']

            for gid in gids:
                if gid not in graphToSubgraphs:
                    graphToSubgraphs[gid] = []
                graphToSubgraphs[gid].append(fid)

        for gid in graphToSubgraphs:
            graphToSubgraphs[gid] = sorted(set(graphToSubgraphs[gid]))

        self.flatTransactions = graphToSubgraphs
        return self.flatTransactions

    def saveFlatTransactions(self, oFile):
        """Write the flat transactions, one line of space-separated fragment identifiers per graph.

        The graph identifiers are not written; the lines follow the order in which the graphs first appear in the input of :meth:`getFlatTransactions`.

        Parameters
        ----------
        oFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        with open(oFile, 'w', encoding='utf-8') as f:
            for _, fids in self.flatTransactions.items():
                f.write(f"{' '.join(map(str, fids))}\n")
