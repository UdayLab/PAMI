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

# from abc import ABC as _ABC, abstractmethod as _abstractmethod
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
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import renamedParameters as _renamedParameters


def _itemsetItems(text, sep):
    """Split an itemset written as text into its items: on white space if sep is white space, else on sep."""
    if not sep or sep.isspace():
        return text.split()
    return [item.strip() for item in text.split(sep) if item.strip()]


def _parseSequence(line, sep, sepSeq):
    """
    Parse one sequence written ``item<sep>item<sep>sepSeq<sep>item...`` into its itemsets.

    The items of an itemset are separated by sep (by any white space if sep is white space), and two itemsets by
    the token sepSeq; if sepSeq is not a token of the line, it is taken as a separator written without sep around it.
    The SPMF end-of-sequence marker ``-2`` at the end of a line is ignored.

    :return: list of itemsets, each a sorted list of distinct items
    """
    tokens = _itemsetItems(line, sep)
    if tokens and tokens[-1] == '-2' and sepSeq != '-2':
        tokens = tokens[:-1]
    if sepSeq in tokens or not any(sepSeq in token for token in tokens):
        itemsets, current = [], []
        for token in tokens:
            if token == sepSeq:
                itemsets.append(current)
                current = []
            else:
                current.append(token)
        itemsets.append(current)
    else:
        itemsets = [_itemsetItems(part, sep) for part in ' '.join(tokens).split(sepSeq)]
    return [sorted(set(itemset)) for itemset in itemsets if itemset]


def _frameSequence(value, sep, sepSeq):
    """Convert a data-frame cell (a str, a flat list of tokens, or a list of itemsets) into a list of itemsets."""
    if isinstance(value, str):
        return _parseSequence(value, sep, sepSeq)
    value = list(value)
    if any(not isinstance(element, str) for element in value):
        itemsets = [[element] if isinstance(element, str) else [str(item) for item in element] for element in value]
        return [sorted(set(itemset)) for itemset in itemsets if itemset]
    return _parseSequence(' '.join(value) if not sep or sep.isspace() else sep.join(value), sep, sepSeq)


def _readSequences(iFile, sep, sepSeq, fallbackSepSeq=None, algorithm='PAMI'):
    """
    Read a sequence database from a data frame, a URL or a file.

    A data frame has a column ``Transactions`` (or ``Sequences``). Without a column ``tid``, every row is one
    sequence: a str in the text format, a list of itemsets (each a list of items), or a flat list of items and sepSeq
    tokens. With a column ``tid``, every row is one itemset (a list of items or a str), and the consecutive rows with
    the same tid form one sequence.

    :param fallbackSepSeq: itemset separator used instead of sepSeq for a text file or URL in which sepSeq does
        not occur but fallbackSepSeq does (None for no fallback)
    :param algorithm: the name of the miner, which begins the message of a missing column
    :return: list of sequences, each a list of itemsets, each a sorted list of distinct items
    :raises ValueError: if a data frame has neither the column ``Transactions`` nor ``Sequences``
    """
    database = []
    if isinstance(iFile, _pd.DataFrame):
        columns = iFile.columns.values.tolist()
        _dbIO.checkColumns(iFile, algorithm, 'sequence', columns=(('Transactions', 'Sequences'),))
        column = 'Transactions' if 'Transactions' in columns else 'Sequences'
        values = iFile[column].tolist()
        if 'tid' in columns:
            previous = object()
            for tid, value in zip(iFile['tid'].tolist(), values):
                itemset = _itemsetItems(value, sep) if isinstance(value, str) else [str(item) for item in value]
                if tid != previous:
                    database.append([])
                    previous = tid
                if itemset:
                    database[-1].append(sorted(set(itemset)))
        else:
            database = [_frameSequence(value, sep, sepSeq) for value in values]
        return [sequence for sequence in database if sequence]
    if isinstance(iFile, str) and _validators.url(iFile):
        lines = [line.decode("utf-8") for line in _dbIO.openUrl(iFile, sep)]
    else:
        try:
            with _dbIO.openDatabase(iFile, sep) as f:
                lines = list(f)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
    if fallbackSepSeq is not None and not any(sepSeq in line for line in lines) \
            and any(fallbackSepSeq in line for line in lines):
        sepSeq = fallbackSepSeq
    for line in lines:
        sequence = _parseSequence(line, sep, sepSeq)
        if sequence:
            database.append(sequence)
    return database
from urllib.request import urlopen as _urlopen
import functools as _functools


class _sequentialPatterns(_ABC):
    """
    :Description:   This abstract base class defines the variables and methods that every frequent pattern mining algorithm in sequential databases must
                    employ in PAMI

    :Attributes:

        iFile : str
            Input file name or path of the input file
        minSup : integer or float or str
            The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default separator is tab space or \t.
            However, the users can override their default separator
        startTime : float
            To record the start time of the algorithm
        endTime : float
            To record the completion time of the algorithm
        finalPatterns: dict
            Storing the complete set of patterns in a dictionary variable
        outFile : str
            Name of the output file to store complete set of frequent patterns
        memoryUSS : float
            To store the total amount of USS memory consumed by the program
        memoryRSS : float
            To store the total amount of RSS memory consumed by the program
        seqSep   :str
                separator to separate each itemset

    :Methods:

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

    def __init__(self, iFile, minSup, sep="\t",sepSeq="-1"):
        """
        :param iFile: Input file name or path of the input file
        :type iFile: str or DataFrame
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
        # the threshold as given by the user, so that every call of mine() converts the same value
        self._userMinSup = minSup
        self._finalPatterns = {}
        self._oFile = str()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._startTime = float()
        self._endTime = float()
        self._sepSeq=sepSeq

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

        pass

    @_abstractmethod
    def printResults(self):
        """ To print result of the execution"""

        pass


def _prefixSpan(database, minSup, maxlen=float("inf"), maxGap=float("inf"), store=None, marker=None):
    """
    Mine the complete set of sequential patterns by prefix projection (PrefixSpan).

    The projected database of a prefix keeps, for every sequence that contains the prefix, the positions of the
    itemsets at which an occurrence of the prefix ends. An I-extension by an item i keeps the positions whose itemset
    contains i, and an S-extension by i takes the later itemsets that contain i and lie at most maxGap itemsets after
    one of those positions. Since every occurrence of an extended prefix extends an occurrence of the prefix, the
    support never increases along an extension, so that the search stops at an infrequent prefix. A pattern has at
    most maxlen itemsets.

    :param database: list of sequences, each a list of itemsets, each a sorted list of distinct items
    :param minSup: minimum number of sequences
    :param maxlen: maximum number of itemsets of a pattern
    :param maxGap: maximum difference of the positions of two consecutive itemsets of a pattern in a sequence
    :param store: candidate store of the calling miner (``miner._candidatePatterns``); every item of the first scan
        and every extension whose support is computed in a projected database is counted in it as one candidate
    :param marker: token that follows every itemset of a kept candidate, which is then the tuple of the tokens of
        the miner's pattern keys
    :return: dict that maps each pattern (tuple of itemsets, each a tuple of sorted items) to its support
    """
    sequences = [[set(itemset) for itemset in sequence] for sequence in database]
    patterns = {}
    if maxlen < 1:
        return patterns
    support = {}
    for sequence in sequences:
        for item in set().union(*sequence):
            support[item] = support.get(item, 0) + 1
    items = sorted(item for item, count in support.items() if count >= minSup)
    # a kept candidate is the tuple of tokens of the pattern key, in which every itemset is followed by the marker
    keep = None if store is None or store.patterns is None else store.patterns

    def record(pattern):
        keep.setdefault(tuple(token for itemset in pattern for token in itemset + (marker,)), None)

    if store is not None:
        # the support of every item of the database is computed and tested in the first scan
        store.count += len(support)
        if keep is not None:
            for item in support:
                record(((item,),))

    def occurrences(item, projection, sameItemset):
        result = {}
        for sid, positions in projection.items():
            sequence = sequences[sid]
            if sameItemset:
                ends = [j for j in positions if item in sequence[j]]
            else:
                first = positions[0]
                ends = [k for k in range(first + 1, len(sequence)) if item in sequence[k]
                        and any(j < k <= j + maxGap for j in positions)]
            if ends:
                result[sid] = ends
        return result

    def grow(pattern, projection):
        lastItem = pattern[-1][-1]
        for item in items:
            if item > lastItem:
                extended = occurrences(item, projection, True)
                if store is not None:
                    store.count += 1
                    if keep is not None:
                        record(pattern[:-1] + (pattern[-1] + (item,),))
                if len(extended) >= minSup:
                    newPattern = pattern[:-1] + (pattern[-1] + (item,),)
                    patterns[newPattern] = len(extended)
                    grow(newPattern, extended)
        if len(pattern) < maxlen:
            for item in items:
                extended = occurrences(item, projection, False)
                if store is not None:
                    store.count += 1
                    if keep is not None:
                        record(pattern + ((item,),))
                if len(extended) >= minSup:
                    newPattern = pattern + ((item,),)
                    patterns[newPattern] = len(extended)
                    grow(newPattern, extended)

    for item in items:
        projection = {}
        for sid, sequence in enumerate(sequences):
            ends = [j for j, itemset in enumerate(sequence) if item in itemset]
            if ends:
                projection[sid] = ends
        patterns[((item,),)] = len(projection)
        grow(((item,),), projection)
    return patterns
