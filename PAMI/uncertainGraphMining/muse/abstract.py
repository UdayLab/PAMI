from abc import ABC, abstractmethod
from .graph import UncertainGraph
from .vertex import Vertex
from .edge import Edge
from .dfsCode import DFSCode

import math
import random
from copy import deepcopy

import itertools
from PAMI._parameterNames import renamedParameters as _renamedParameters


class _MUSE(ABC):

        @_renamedParameters('minsup')
        @abstractmethod
        def mine(self, minSup, epsilon, delta):
            """
            Run the muse algorithm.
            """
            pass

        @abstractmethod
        def readGraph(self, path):
            """
            Read graphs from a file.
            :param path: Path to the file containing the graphs.
            """
            pass

        @_renamedParameters('oFile')
        @abstractmethod
        def save(self, outFile, fileFormat="csv"):
            """
            Write the result of the muse algorithm to a file.
            :param outFile: Path to the output file.
            """
            pass

