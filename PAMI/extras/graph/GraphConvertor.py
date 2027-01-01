"""GraphConvertor: conversion of graph databases between the traditional and the compressed format.

The conversion is done by the class :class:`GraphConvertor`.
"""

import os
import psutil


class GraphConvertor:
    r"""Conversion of a graph database between the traditional and the compressed text format.

    The subgraph miners of PAMI read graph databases in the traditional (gSpan) format, in which every vertex and
    every edge is a line. The compressed format stores a graph in one line, which makes large databases smaller and
    easier to inspect. The class converts in both directions and keeps the result in memory until :meth:`save`.

    Parameters
    ----------
    iFile : str
        Name of the input file: a database in the traditional format for :meth:`convertTraditional2Compressed`, or in
        the compressed format for :meth:`convertCompressed2Traditional`.

    Attributes
    ----------
    convertedData : list of str
        The converted graphs, one string per graph; filled by the conversion methods.

    See Also
    --------
    PAMI.extras.graph.graphTransactionExtras.GraphTransactionExtras : Reads and plots the graphs of a database.
    PAMI.extras.visualize.graphs.graphDatabase : Plots all graphs of a database.

    Notes
    -----
    A graph database in the traditional (gSpan) text format: a graph starts with the line ``t # <graph id>``,
    followed by one line ``v <vertex id> <vertex label>`` per vertex and one line
    ``e <vertex id> <vertex id> <edge label>`` per edge; the fields are separated by single spaces.

    In the compressed format a graph is the line ``<vertex id> <vertex label> ... : <u> <v> <edge label> ...``: the
    pairs of vertex identifiers and labels, sorted by vertex identifier, a colon, and the triples of the edges. The
    conversion to the traditional format numbers the graphs 0, 1, 2, ... in the order of the lines; lines without a
    colon are reported and skipped.

    Examples
    --------
    >>> _ = open("graphs.txt", "w").write(
    ...     "t # 0\nv 0 1\nv 1 2\nv 2 1\ne 0 1 5\ne 1 2 6\n"
    ...     "t # 1\nv 0 1\nv 1 3\ne 0 1 5\n")
    >>> from PAMI.extras.graph.GraphConvertor import GraphConvertor
    >>> convertor = GraphConvertor("graphs.txt")
    >>> convertor.convertTraditional2Compressed()
    >>> convertor.convertedData
    ['0 1 1 2 2 1 : 0 1 5 1 2 6\n', '0 1 1 3 : 0 1 5\n']
    >>> convertor.save("compressed.txt")
    >>> back = GraphConvertor("compressed.txt")
    >>> back.convertCompressed2Traditional()
    >>> print("".join(back.convertedData), end="")
    t # 0
    v 0 1
    v 1 2
    v 2 1
    e 0 1 5
    e 1 2 6
    t # 1
    v 0 1
    v 1 3
    e 0 1 5
    """
    def __init__(self, iFile):
        self.iFile = iFile
        self.convertedData = []

    def _writeGraphToFileCompressed(self, graph):
        node_str = ' '.join(f"{node} {label}" for node, label in sorted(graph['nodes'], key=lambda x: x[0]))
        edge_str = ' '.join(f"{u} {v} {label}" for u, v, label in graph['edges'])
        return f"{node_str} : {edge_str}\n"

    def _writeGraphToFileTraditional(self, graph, gId):
        traditional_lines = [f"t # {gId}\n"]
        for node, label in sorted(graph['nodes'], key=lambda x: x[0]):
            traditional_lines.append(f"v {node} {label}\n")
        for u, v, label in graph['edges']:
            traditional_lines.append(f"e {u} {v} {label}\n")
        return ''.join(traditional_lines)

    def convertTraditional2Compressed(self):
        """Convert the input database from the traditional to the compressed format into :attr:`convertedData`.

        Returns
        -------
        None
        """
        graph = {}
        self.convertedData = []
        with open(self.iFile, 'r', encoding='utf-8-sig') as iFile:
            for line in iFile:
                parts = line.strip().split()
                if not parts:
                    continue
                if parts[0] == 't':
                    if graph:
                        compressedGraph = self._writeGraphToFileCompressed(graph)
                        self.convertedData.append(compressedGraph)
                    graph = {'nodes': [], 'edges': []}
                elif parts[0] == 'v':
                    graph['nodes'].append((int(parts[1]), parts[2]))
                elif parts[0] == 'e':
                    graph['edges'].append((int(parts[1]), int(parts[2]), parts[3]))
            if graph:
                compressedGraph = self._writeGraphToFileCompressed(graph)
                self.convertedData.append(compressedGraph)

    def convertCompressed2Traditional(self):
        """Convert the input database from the compressed to the traditional format into :attr:`convertedData`.

        Returns
        -------
        None
        """
        self.convertedData = []
        gId = 0
        with open(self.iFile, 'r', encoding='utf-8-sig') as iFile:
            for line in iFile:
                if not line.strip():
                    continue  # Skip empty lines
                if ':' not in line:
                    print(f"Invalid format in line: {line.strip()}")
                    continue
                nodes_part, edges_part = line.strip().split(':')
                nodes_tokens = nodes_part.strip().split()
                edges_tokens = edges_part.strip().split()

                # Parse nodes
                nodes = []
                for i in range(0, len(nodes_tokens), 2):
                    node_id = int(nodes_tokens[i])
                    node_label = nodes_tokens[i + 1]
                    nodes.append((node_id, node_label))

                # Parse edges
                edges = []
                for i in range(0, len(edges_tokens), 3):
                    if i + 2 >= len(edges_tokens):
                        print(f"Incomplete edge information in line: {line.strip()}")
                        break
                    u = int(edges_tokens[i])
                    v = int(edges_tokens[i + 1])
                    label = edges_tokens[i + 2]
                    edges.append((u, v, label))

                graph = {'nodes': nodes, 'edges': edges}
                traditionalGraph = self._writeGraphToFileTraditional(graph, gId)
                self.convertedData.append(traditionalGraph)
                gId += 1

    def save(self, oFile):
        """Write the converted graphs to a file.

        If nothing has been converted, a message is printed and no file is written.

        Parameters
        ----------
        oFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        if not self.convertedData:
            print("No converted data to save. Please perform a conversion first.")
            return

        with open(oFile, 'w', encoding='utf-8') as file:
            for graphData in self.convertedData:
                file.write(graphData)

    def getMemoryRSS(self):
        """Return the resident set size of the process.

        Returns
        -------
        int
            Resident set size, in bytes.
        """
        process = psutil.Process(os.getpid())
        rss = process.memory_info().rss
        return rss

    def getMemoryUSS(self):
        """Return the unique set size of the process.

        Returns
        -------
        int
            Unique set size, in bytes.
        """
        process = psutil.Process(os.getpid())
        uss = process.memory_full_info().uss
        return uss

