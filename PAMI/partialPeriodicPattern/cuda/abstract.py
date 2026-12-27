import time as _time
import math as _math
import csv as _csv
import pandas as _pd
from collections import defaultdict as _defaultdict
from itertools import combinations as _c
import os as _os
import os.path as _ospath
import psutil as _psutil
import sys as _sys
import validators as _validators
import cupy as _cp
import numpy as _np
from urllib.request import urlopen as _urlopen
from PAMI._minerBase import TabularPatternMiner as _TabularPatternMiner
from PAMI._parameterNames import renamedParameters as _renamedParameters


class _partialPeriodicPatterns(_TabularPatternMiner):
    """
    :Description:   This abstract base class defines the variables and methods that every frequent pattern mining algorithm must
                    employ in PAMI

    :Attributes:

        iFile : str
            Input file name or path of the input file
        minPS: float
            UserSpecified minimum period-support value. It has to be given in terms of count of total number of transactions
            in the input database/file
        startTime:float
            To record the start time of the algorithm
        endTime:float
            To record the completion time of the algorithm
        finalPatterns: dict
            Storing the complete set of patterns in a dictionary variable
        outFile : str
            Name of the output file to store complete set of frequent patterns
        memoryUSS : float
            To store the total amount of USS memory consumed by the program
        memoryRSS : float
            To store the total amount of RSS memory consumed by the program

    :Methods:

        mine()
            Mining process will start from here
        getFrequentPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile)
            Complete set of frequent patterns will be loaded in to a output file
        getPatternsAsDataFrame()
            Complete set of frequent patterns will be loaded in to data frame
        getMemoryUSS()
            Total amount of USS memory consumed by the program will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the program will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the program will be retrieved from this function
    """
    _resultsTitle = 'Total number of Partial Periodic Patterns'
    _runtimeTitle = 'Total ExecutionTime in s'
    _frameColumns = ('Patterns', 'periodicSupport')
    _textStyle = 'tabbed'

    @_renamedParameters('periodicSupport', 'period')
    def __init__(self, iFile, minPS, maxPer, sep='\t'):
        """
        :param iFile: Input file name or path of the input file
        :type iFile: str
        :param minPS: UserSpecified minimum period-support value. It has to be given in terms of count of total number of
        transactions in the input database/file
        :type minPS: float
        """

        self._iFile = iFile
        self._periodicSupport = minPS
        self._period = maxPer
        self._sep = sep
        self._finalPatterns = {}
        self._oFile = str()
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()
