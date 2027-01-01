from abc import abstractmethod
from .graph import Graph
from .dfsCode import DFSCode
from .frequentSubgraph import FrequentSubgraph
from .vertex import Vertex
from .edge import Edge
from .extendedEdge import ExtendedEdge
from .sparseTriangularMatrix import SparseTriangularMatrix
import time
import math
import matplotlib.pyplot as plt
import psutil as _psutil
import os as _os
from PAMI._minerBase import PatternMiner as _PatternMiner


class _gSpan(_PatternMiner):

    @abstractmethod
    def readGraphs(self, path):
        """
        Read graphs from a file.
        :param path: Path to the file containing the graphs.
        """
        pass

    @abstractmethod
    def save(self, outputPath, fileFormat="csv"):
        """
        Write the result of the gSpan algorithm to a file.
        :param outputPath: Path to the output file.
        """
        pass

    @abstractmethod
    def gSpan(self, graphDb, outputFrequentVertices):
        """
        The main gSpan function to find frequent subgraphs.
        :param graphDb: The database of graphs to mine.
        :param outputFrequentVertices: Boolean indicating whether to output single vertices as subgraphs.
        """
        pass




def _labelCodes(labels):
    """
    Integer codes of the vertex or edge labels of a graph file.

    A label that is a whole number keeps its int value, and the other labels get the codes after the largest such value,
    in the order of their first occurrence, so that two different labels never share a code.

    :param labels: the labels (str) in the order of the file
    :return: dict that maps every label to its code
    """
    def isNumber(label):
        # "01" and "1" are two labels, and int() does not read every character for which isdigit() is true
        return label.isascii() and label.isdigit() and str(int(label)) == label

    numeric = [int(label) for label in labels if isNumber(label)]
    nextCode = max(numeric) + 1 if numeric else 0
    codes = {}
    for label in labels:
        if label in codes:
            continue
        if isNumber(label):
            codes[label] = int(label)
        else:
            codes[label] = nextCode
            nextCode += 1
    return codes


def _readGraphLines(path):
    """
    Read a graph file (``t # id``, ``v id label`` and ``e id id label`` lines) and code its labels.

    :param path: name of the file
    :return: the graphs as (graph id, list of (vertex id, label code), list of (vertex id, vertex id, label code)),
        the dict from vertex label to code and the dict from edge label to code
    """
    graphs = []
    with open(path, 'r', encoding='utf-8-sig') as br:
        for line in br:
            items = line.split()
            if not items:
                continue
            if items[0] == "t":
                graphs.append((int(items[2]), [], []))
            elif items[0] == "v":
                graphs[-1][1].append((int(items[1]), items[2]))
            elif items[0] == "e":
                graphs[-1][2].append((int(items[1]), int(items[2]), items[3]))
    for gId, _, edges in graphs:
        seen = {}
        for v1, v2, label in edges:
            if v1 == v2:
                raise ValueError(f"graph {gId}: the edge from vertex {v1} to itself; the miners read simple graphs")
            if seen.setdefault(frozenset((v1, v2)), label) != label:
                raise ValueError(f"graph {gId}: two edges with different labels join the vertices {v1} and {v2}; the miners "
                                 "read simple graphs")
    vertexCodes = _labelCodes([label for graph in graphs for _, label in graph[1]])
    edgeCodes = _labelCodes([label for graph in graphs for _, _, label in graph[2]])
    coded = [(gId, [(vId, vertexCodes[label]) for vId, label in vertices],
              [(v1, v2, edgeCodes[label]) for v1, v2, label in edges]) for gId, vertices, edges in graphs]
    return coded, vertexCodes, edgeCodes
