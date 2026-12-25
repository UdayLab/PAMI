"""DFSThread: worker thread of the dynamic search of TKG.

The thread is implemented by the class :class:`DfsThread`.
"""

import threading

class DfsThread(threading.Thread):
    """Worker thread of the dynamic search of the TKG top-k subgraph miner.

    A DfsThread takes candidate subgraphs from the priority queue of :class:`~PAMI.subgraphMining.topK.tkg.TKG`
    in descending order of support and grows each of them with the depth-first search of TKG [1]_. It stops
    when the queue is empty or when the next candidate has a support below the minimum support it was given.
    TKG creates and starts these threads itself; users do not need to create them.

    Parameters
    ----------
    graphDb : list of Graph
        The graphs read by :meth:`TKG.readGraphs`.
    candidates : queue.PriorityQueue
        Queue of ``(priority, FrequentSubgraph)`` pairs.
    minSup : int
        Minimum support; a candidate below it ends the thread.
    tkgInstance : TKG
        The miner whose ``gspanDynamicDFS`` grows each candidate.

    The class is a :class:`threading.Thread` and has no ``timeout`` or ``memoryLimitMB`` parameter; the
    limits of :meth:`TKG.mine` apply to it.

    See Also
    --------
    TKG : The miner that uses this thread.

    Notes
    -----
    The thread runs :meth:`run` once: while the queue is not empty it removes the candidate with the highest
    priority and, if the number of graphs that contain it reaches ``minSup``, calls
    ``tkgInstance.gspanDynamicDFS`` with its DFS code, the graphs and its graph ids.

    References
    ----------
    .. [1] P. Fournier-Viger, C. Cheng, J. C.-W. Lin, U. Yun and R. U. Kiran, "TKG: efficient mining of top-K frequent subgraphs," in
       *Proc. BDA*, LNCS 11932, 2019, pp. 209-226. https://doi.org/10.1007/978-3-030-37188-3_13

    Examples
    --------
    A thread with an empty queue ends at once:

    >>> import queue
    >>> from PAMI.subgraphMining.topK.DFSThread import DfsThread
    >>> thread = DfsThread([], queue.PriorityQueue(), minSup=1, tkgInstance=None)
    >>> thread.start()
    >>> thread.join()
    >>> thread.is_alive()
    False
    """

    def __init__(self, graphDb, candidates, minSup, tkgInstance):
        threading.Thread.__init__(self)
        self.graphDb = graphDb
        self.candidates = candidates
        self.minSup = minSup
        self.tkgInstance = tkgInstance

    def run(self):
        """Runs the DFS-based subgraph mining process on the candidate subgraphs.

        This method is invoked when the thread is started using the ``start()`` method.

        Within the mining loop:

        * Retrieves a candidate subgraph from the candidates queue.
        * Checks if the candidate's support meets the minimum support threshold.
        * If the support is sufficient, invokes the gspanDynamicDFS method of the TKGInstance to perform dynamic DFS-based subgraph mining with the candidate's DFS code, the graph database, and the set of graph IDs associated with the candidate.

        This method continues to run until the candidates queue is empty or until a candidate with insufficient support is encountered.
        """
        while not self.candidates.empty():
            _, candidate = self.candidates.get()
            if len(candidate.setOfGraphsIds) < self.minSup:
                break
            self.tkgInstance.gspanDynamicDFS(candidate.dfsCode, self.graphDb, candidate.setOfGraphsIds)
