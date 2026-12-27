#  Copyright (C)  2021 Rage Uday Kiran
#
#      This program is free software: you can redistribute it and/or modify
#      it under the terms of the GNU General Public License as published by
#      the Free Software Foundation, either version 3 of the License, or
#      (at your option) any later version.
#
#      This program is distributed in the hope that it will be useful,
#      but WITHOUT ANY WARRANTY; without even the implied warranty of
#      MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#      GNU General Public License for more details.
#
#      You should have received a copy of the GNU General Public License
#      along with this program.  If not, see <https://www.gnu.org/licenses/>.

from abc import ABC as _ABC, abstractmethod as _abstractmethod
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
from urllib.request import urlopen as _urlopen
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


def _convert(value, size):
    """
    Convert a user-specified threshold: an int is used as it is, a float is a proportion of size, and a str is read
    as an int if it has no decimal point and as a float otherwise.

    :param value: user-specified threshold
    :param size: the number of transactions (for minSup) or the largest timestamp (for maxPer)
    :return: the threshold
    """
    if isinstance(value, str):
        value = float(value) if '.' in value else int(value)
    if isinstance(value, float):
        return size * value
    return value


def _splitValues(values, sep):
    """Return the values of a data-frame cell: a list as it is, a str split on sep."""
    if isinstance(values, str):
        return [value.strip() for value in values.split(sep) if value.strip()]
    return list(values)


def _parseLine(line, sep):
    """
    Parse a line ``timestamp<sep>item<sep>...:probability<sep>...`` into the timestamp and the (item, probability)
    pairs; return None for a blank line.
    """
    line = line.strip()
    if not line:
        return None
    sections = line.split(':')
    first = [value.strip() for value in sections[0].split(sep) if value.strip()]
    probabilities = [float(value) for value in sections[1].split(sep) if value.strip()]
    # an item of probability 0 does not occur; the timestamp is kept, since it can end the database
    return int(first[0]), [(item, p) for item, p in zip(first[1:], probabilities) if p > 0]


def _readUncertainTemporalDatabase(iFile, sep, algorithm='PAMI'):
    """
    Read an uncertain temporal database from a data frame (columns ``TS``, ``Transactions`` and ``uncertain``, the
    timestamp also under the names ``Timestamp`` and ``Timestamps`` in any case), a URL or a file.

    :param algorithm: the name of the miner, which begins the message of a missing column
    :return: list of transactions, each a pair (timestamp, list of (item, probability) pairs)
    :raises ValueError: if a data frame lacks the column ``Transactions`` or ``uncertain``
    """
    database = []
    if isinstance(iFile, _pd.DataFrame):
        _dbIO.checkColumns(iFile, algorithm, 'uncertain temporal',
                           note=", and may have a column 'TS' (or 'Timestamp' or 'Timestamps', in any case; without "
                                "it the timestamps are 1, 2, ...)")
        # the timestamp may be named as the other temporal miners read it: TS, Timestamp, ...
        column = _dbIO.findColumn(iFile, _dbIO.TIMESTAMP)
        ts = iFile[column].tolist() if column is not None else list(range(1, len(iFile) + 1))
        for stamp, items, probabilities in zip(ts, iFile['Transactions'].tolist(), iFile['uncertain'].tolist()):
            items = [str(item) for item in _splitValues(items, sep)]
            probabilities = [float(value) for value in _splitValues(probabilities, sep)]
            database.append((int(stamp), [(item, p) for item, p in zip(items, probabilities) if p > 0]))
        return database
    if isinstance(iFile, str) and _validators.url(iFile):
        lines = [line.decode("utf-8") for line in _dbIO.openUrl(iFile, sep)]
    else:
        try:
            with _dbIO.openDatabase(iFile, sep) as f:
                lines = list(f)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
    for line in lines:
        transaction = _parseLine(line, sep)
        if transaction is not None:
            database.append(transaction)
    return database


class _periodicFrequentPatterns(_ABC):
    """
    :Description: This abstract base class defines the variables and methods that every periodic-frequent pattern mining algorithm must employ in PAMI

    :Attributes:

        iFile : str
            Input file name or path of the input file
        minSup : int or float or str
            The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        maxPer : int or float or str
            The user can specify maxPer either in count or proportion of database size.
            If the program detects the data type of maxPer is integer, then it treats maxPer is expressed in count.
            Otherwise, it will be treated as float.
            Example: maxPer=10 will be treated as integer, while maxPer=10.0 will be treated as float
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default separator is tab space or \t.
            However, the users can override their default separator.
        startTime : float
            To record the start time of the algorithm
        endTime : float
            To record the completion time of the algorithm
        finalPatterns : dict
            Storing the complete set of patterns in a dictionary variable
        outFile : str
            Name of the output file to store complete set of periodic-frequent patterns
        memoryUSS : float
            To store the total amount of USS memory consumed by the program
        memoryRSS : float
            To store the total amount of RSS memory consumed by the program
    :Methods:

        mine()
            Mining process will start from here
        getPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile)
            Complete set of periodic-frequent patterns will be loaded in to a output file
        getPatternsAsDataFrame()
            Complete set of periodic-frequent patterns will be loaded in to data frame
        getMemoryUSS()
            Total amount of USS memory consumed by the program will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the program will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the program will be retrieved from this function
    """

    def __init__(self, iFile, minSup, maxPer, sep = '\t'):
        """
        :param iFile: Input file name or path of the input file
        :type iFile: str
        :param minSup: The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        :type minSup: int or float or str
        :param maxPer: The user can specify maxPer either in count or proportion of database size.
            If the program detects the data type of maxPer is integer, then it treats maxPer is expressed in count.
            Otherwise, it will be treated as float.
            Example: maxPer=10 will be treated as integer, while maxPer=10.0 will be treated as float
        :type maxPer: int or float or str
        :param sep: The user specified seperator used in the input file
        :type maxPer: str
        """
        self._iFile = iFile
        self._minSup = minSup
        self._maxPer = maxPer
        # the thresholds as given by the user, so that every call of mine() converts the same values
        self._userMinSup = minSup
        self._userMaxPer = maxPer
        self._sep = sep
        self._oFile = str()
        self._finalPatterns = {}
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._startTime = float()
        self._endTime = float()

    @_abstractmethod
    def startMine(self):
        """Code for the mining process will start from this function"""

        pass

    @_abstractmethod
    def getPatterns(self):
        """Complete set of periodic-frequent patterns generated will be retrieved from this function"""

        pass

    @_renamedParameters('oFile')
    @_abstractmethod
    def save(self, outFile, fileFormat="csv"):
        """Complete set of periodic-frequent patterns will be saved in to an output file from this function
        :param outFile: Name of the output file
        :type outFile: csv file
        """

        pass

    @_abstractmethod
    def getPatternsAsDataFrame(self):
        """Complete set of periodic-frequent patterns will be loaded in to data frame from this function"""

        pass

    @_abstractmethod
    def getMemoryUSS(self):
        """Total amount of USS memory consumed by the program will be retrieved from this function"""

        pass

    @_abstractmethod
    def getMemoryRSS(self):
        """Total amount of RSS memory consumed by the program will be retrieved from this function"""
        pass

    @_abstractmethod
    def getRuntime(self):
        """Total amount of runtime taken by the program will be retrieved from this function"""

        pass

    @_abstractmethod
    def printResults(self):
        """ To print all the results of execution"""

        pass