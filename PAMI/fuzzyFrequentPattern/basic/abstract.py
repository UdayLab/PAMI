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
import functools as _functools
from PAMI import _fuzzySupport as _fs
from PAMI._parameterNames import renamedParameters as _renamedParameters


class _ExactMinSup:
    """
    The comparison of fuzzy supports with minSup, exact at the boundary, for the CPU miners of fuzzy patterns.

    A fuzzy support is a sum of doubles and minSup may be a rounded product, so that a support that equals minSup by
    definition can be computed on either side of it. A support outside the interval [lower, upper] around minSup
    is farther from it than the bound of all rounding errors and is compared as it is; a support inside is recomputed
    from the decimal values of the degrees with exact arithmetic (see PAMI._fuzzySupport).

    :Attributes:

        lower : float
            an upper-bound measure (such as the sum of the resting values) below this value is certainly below minSup;
            pruning compares with it, so that rounding never prunes an extension that qualifies
        upper : float
            a support above this value certainly reaches minSup
        exact : fractions.Fraction
            the exact minSup
    """

    __slots__ = ('lower', 'upper', 'exact')

    def __init__(self, userValue, minSup, numberOfTransactions, width=0):
        """
        :param userValue: minSup as the user gave it
        :param minSup: minSup as the miner converted it
        :param numberOfTransactions: number of transactions of the database
        :param width: largest number of fuzzy items of a transaction, if the resting values are sums of degrees
        """
        # the bound increases with the support, and a support above 2 minSup is farther from minSup than its own bound
        margin = float(_fs.errorBound(2.0 * minSup, numberOfTransactions + width, minSup))
        self.lower = minSup - margin
        self.upper = minSup + margin
        if not isinstance(userValue, str) and userValue == minSup:
            self.exact = _fs.decimal(userValue)
        else:
            self.exact = _fs.exactThreshold(userValue, minSup, numberOfTransactions)

    def reaches(self, support, degrees):
        """
        Compare the support of a pattern with minSup.

        :param support: the fuzzy support in double precision
        :param degrees: function without arguments that returns the degrees of the pattern (a sequence of floats)
        :return: ``(support, reached)``; a support that was recomputed is the double nearest to its exact value
        """
        if support < self.lower:
            return support, False
        if support > self.upper:
            return support, True
        exact = _fs.exactSupport(degrees())
        return float(exact), exact >= self.exact

    def frequentLabels(self, sums, exactSums):
        """
        The fuzzy items whose support reaches minSup, in the order of sums.

        :param sums: dict that maps a fuzzy item to its support in double precision
        :param exactSums: function that maps a set of fuzzy items to the dict of their exact supports
        :rtype: list
        """
        near = {label for label, support in sums.items() if self.lower <= support <= self.upper}
        exact = exactSums(near) if near else {}
        return [label for label, support in sums.items()
                if (exact[label] >= self.exact if label in near else support > self.upper)]


def _exactLabelSums(transactions, fuzzyValues):
    """Return the function that maps a set of labels to their exact supports, computed in one scan of the database."""
    def exactSums(labels):
        degrees = {label: [] for label in labels}
        for items, values in zip(transactions, fuzzyValues):
            for label, value in zip(items, values):
                if label in degrees:
                    degrees[label].append(value)
        return {label: _fs.exactSupport(values) for label, values in degrees.items()}
    return exactSums


def _labelItem(label):
    """Return the item of a fuzzy item label, the part before its last ``.``."""
    return label.rsplit('.', 1)[0] if '.' in label else label


def _rankedRegions(sums, numRegions, numberOfTransactions, exactSums, itemOf=_labelItem):
    """
    Select the regions of every item with the largest fuzzy supports; equal supports keep the order of sums.

    Supports that are closer to each other than their rounding errors are compared exactly.

    :param sums: dict that maps a fuzzy item to its support in double precision
    :param numRegions: number of regions kept per item; a number smaller than 1 keeps every region
    :param numberOfTransactions: number of transactions of the database
    :param exactSums: function that maps a set of fuzzy items to the dict of their exact supports
    :param itemOf: function that maps a fuzzy item to its item
    :return: dict that maps every item to the list of its kept fuzzy items, in descending order of support
    """
    labelsOfItem = {}
    for label in sums:
        labelsOfItem.setdefault(itemOf(label), []).append(label)
    relativeError = (numberOfTransactions + 8) * 2.0 ** -51
    close = {}
    for item, labels in labelsOfItem.items():
        if len(labels) < 2:
            continue
        ranked = sorted(labels, key=sums.__getitem__, reverse=True)
        kept = numRegions if numRegions >= 1 else len(ranked)
        if any(0 < sums[a] and sums[a] - sums[b] <= relativeError * sums[a]
               for a, b in zip(ranked[:kept], ranked[1:kept + 1])):
            close[item] = labels
        labelsOfItem[item] = ranked[:kept]
    if close:
        exact = exactSums({label for labels in close.values() for label in labels})
        for item, labels in close.items():
            ranked = sorted(labels, key=exact.__getitem__, reverse=True)
            labelsOfItem[item] = ranked[:numRegions] if numRegions >= 1 else ranked
    return labelsOfItem


class _fuzzyFrequentPatterns(_ABC):
    """ This abstract base class defines the variables and methods that every frequent pattern mining algorithm must
        employ in PAMI


    :Attributes:

        iFile : str
            Input file name or path of the input file

        minSup: integer or float or str
            The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float

        sep : str
            This variable is used to distinguish items from one another in a transaction. The default separator is tab space or \t.
            However, the users can override their default separator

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

    :Method:

        mine()
            Calling this function will start the actual mining process

        getPatterns()
            This function will output all interesting patterns discovered by an algorithm

        save(oFile)
            This function will store the discovered patterns in an output file specified by the user

        getPatternsAsDataFrame()
            The function outputs the patterns generated by an algorithm as a data frame

        getMemoryUSS()
            This function outputs the total amount of USS memory consumed by a mining algorithm

        getMemoryRSS()
            This function outputs the total amount of RSS memory consumed by a mining algorithm

        getRuntime()
            This function outputs the total runtime of a mining algorithm

    """

    def __init__(self, iFile, minSup, sep="\t"):
        """
        :param iFile: Input file name or path of the input file
        :type iFile: str
        :param minSup: The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        :type minSup: int or float or str
        :param sep: separator used to distinguish items from each other. The default separator is tab space. However, users can override the default separator
        :type sep: str
        """

        self._iFile = iFile
        self._sep = sep
        self._minSup = minSup
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._oFile = str()
        self._finalPatterns = {}

    @_abstractmethod
    def startMine(self):
        """Code for the mining process will start from this function"""

        pass

    @_abstractmethod
    def getPatterns(self):
        """Complete set of frequent patterns generated will be retrieved from this function"""

        pass

    @_renamedParameters('oFile')
    @_abstractmethod
    def save(self, outFile, fileFormat="csv"):
        """Complete set of frequent patterns will be saved in to an output file from this function

        :param outFile: Name of the output file
        :type outFile: csv file
        """

        pass

    @_abstractmethod
    def getPatternsAsDataFrame(self):
        """Complete set of frequent patterns will be loaded in to data frame from this function"""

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



    @_abstractmethod
    def printResults(self):
        """ To print all the results of execution"""

        pass
