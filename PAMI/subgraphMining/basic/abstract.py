from abc import ABC, abstractmethod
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


class _gSpan(ABC):

    @abstractmethod
    def mine(self):
        """
        Run the gSpan algorithm.
        """
        pass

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

    A label made of digits keeps its int value, and the other labels get the codes after the largest such value,
    in the order of their first occurrence, so that two different labels never share a code.

    :param labels: the labels (str) in the order of the file
    :return: dict that maps every label to its code
    """
    numeric = [int(label) for label in labels if label.isdigit()]
    nextCode = max(numeric) + 1 if numeric else 0
    codes = {}
    for label in labels:
        if label in codes:
            continue
        if label.isdigit():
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
    with open(path, 'r') as br:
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
    vertexCodes = _labelCodes([label for graph in graphs for _, label in graph[1]])
    edgeCodes = _labelCodes([label for graph in graphs for _, _, label in graph[2]])
    coded = [(gId, [(vId, vertexCodes[label]) for vId, label in vertices],
              [(v1, v2, edgeCodes[label]) for v1, v2, label in edges]) for gId, vertices, edges in graphs]
    return coded, vertexCodes, edgeCodes
