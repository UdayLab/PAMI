import time as _time
import csv as _csv
import pandas as _pd
from collections import defaultdict as _defaultdict
from fractions import Fraction as _Fraction
from itertools import combinations as _c
from math import lcm as _lcm, prod as _prod
import os as _os
import os.path as _ospath
import psutil as _psutil
import sys as _sys
import validators as _validators
from urllib.request import urlopen as _urlopen
from PAMI._minerBase import TabularPatternMiner as _TabularPatternMiner
from PAMI import _databaseIO as _dbIO
from PAMI import _fuzzySupport as _fs
from PAMI._thresholds import proportion as _proportion


def _convertMinSup(value, size):
    """
    Convert a user-specified minimum expected support into an absolute expected support.

    An int is an expected support, a float is a proportion of the number of transactions, and a str is read as
    an int if it has no decimal point and as a float otherwise.

    :param value: user-specified minSup
    :type value: int or float or str
    :param size: number of transactions of the database
    :type size: int
    :return: the minimum expected support
    :rtype: int or float
    """
    if isinstance(value, str):
        value = float(value) if '.' in value else int(value)
    if isinstance(value, float):
        return _proportion(value, size)
    return value


def _expectedSupports(database, patterns):
    """
    The expected supports of the patterns that occur, as a dict. Every item is indexed once by its transactions, and a
    pattern is evaluated only in the transactions of its rarest item, not in the whole database.
    """
    index = {}
    for tid, transaction in enumerate(database):
        for pair in transaction:
            index.setdefault(pair.item, {})[tid] = pair.probability
    supports = {}
    for pattern in patterns:
        first, *others = sorted((index[item] for item in pattern), key=len)
        products = first
        for column in others:
            products = {tid: value * column[tid] for tid, value in products.items() if tid in column}
        if products:
            supports[pattern] = sum(products.values())
    return supports


class _ExactMinSup:
    """
    The comparison of expected supports with a threshold, exact at the boundary, for the miners of uncertain data.

    An expected support is a sum of products of doubles and the threshold may be a rounded product, so that an expected
    support that equals the threshold by definition can be computed on either side of it. A support outside the
    interval [lower, upper] around the threshold is farther from it than the bound of all rounding errors and is
    compared as it is; a support inside is recomputed from the decimal values of the probabilities with exact
    arithmetic.

    :Attributes:

        lower : float
            an expected support, or an upper bound of one, below this value is certainly below the threshold; pruning
            compares with it, so that rounding never prunes a pattern that qualifies
        upper : float
            an expected support above this value certainly reaches the threshold
        exact : fractions.Fraction
            the exact threshold
    """

    def __init__(self, userValue, minSup, database):
        """
        :param userValue: the threshold as the user gave it
        :param minSup: the threshold as the miner converted it
        :param database: the transactions, each a sequence of objects with the attributes item and probability
        """
        self._database = database
        self._index = None               # built when the first support has to be recomputed
        self._denominator = 1
        size, width = len(database), max(map(len, database), default=0)
        # a term of a support passes through at most size additions and a few products on each level of the search
        margin = float(_fs.errorBound(2.0 * minSup, (size + 4) * (width + 1), minSup))
        self.lower = minSup - margin
        self.upper = minSup + margin
        if not isinstance(userValue, str) and userValue == minSup:
            self.exact = _fs.decimal(userValue)
        else:
            self.exact = _fs.exactThreshold(userValue, minSup, size)

    def _indexDatabase(self):
        """Store, for every item, its transactions and its probability in each as an integer, namely the probability
        multiplied by the common denominator of all probabilities; products and sums of integers are exact."""
        values = {pair.probability for transaction in self._database for pair in transaction}
        fractions = {value: _fs.decimal(value) for value in values}
        self._denominator = _lcm(*(fraction.denominator for fraction in fractions.values()))
        integers = {value: int(fraction * self._denominator) for value, fraction in fractions.items()}
        self._index = {}
        for tid, transaction in enumerate(self._database):
            for pair in transaction:
                self._index.setdefault(pair.item, {})[tid] = integers[pair.probability]

    def expectedSupport(self, items):
        """Return the exact expected support of a pattern (a Fraction), from the transactions of its items."""
        if self._index is None:
            self._indexDatabase()
        columns = sorted((self._index.get(item, {}) for item in items), key=len)
        tids = columns[0].keys()
        for column in columns[1:]:
            tids = tids & column.keys()
        total = sum(_prod(column[tid] for column in columns) for tid in tids)
        return _Fraction(total, self._denominator ** len(columns))

    def reaches(self, support, items, weight=1):
        """
        Compare the expected support of a pattern with the threshold.

        :param support: the expected support times weight, in double precision
        :param items: the items of the pattern
        :param weight: exact factor of the expected support
        :return: ``(support, reached)``; a support that was recomputed is the double nearest to its exact value
        """
        if support < self.lower:
            return support, False
        if support > self.upper:
            return support, True
        exact = weight * self.expectedSupport(items)
        return float(exact), exact >= self.exact


def _splitValues(values, sep):
    """Return the values of a data-frame cell: a list as it is, a str split on sep."""
    if isinstance(values, str):
        return [value.strip() for value in values.split(sep) if value.strip()]
    return list(values)


def _bracketItem(token):
    """
    Split a token ``item(probability)`` into the item and its probability.

    The probability is the text between the last pair of parentheses, so that an item may itself contain
    parentheses, as in ``Point(139.75 35.79)(0.95)``.
    """
    i1 = token.rindex('(')
    i2 = token.rindex(')')
    return token[0:i1], float(token[i1 + 1:i2])


def _occurring(pairs):
    """
    Keep the (item, probability) pairs whose probability is above 0: an item of probability 0 does not occur.

    An item that is repeated in a transaction is kept once, with the sum of its probabilities, so that all steps of a
    miner use the same value.
    """
    pairs = [(item, probability) for item, probability in pairs if probability > 0]
    if len({item for item, _ in pairs}) == len(pairs):
        return pairs
    merged = {}
    for item, probability in pairs:
        merged[item] = merged.get(item, 0) + _fs.decimal(probability)
    return [(item, float(probability)) for item, probability in merged.items()]


def _parseUncertainLine(line, sep, bracketFormat):
    """
    Parse one line of an uncertain transactional database.

    :param line: the line, written ``item<sep>item...:probability<sep>probability...``
    :param bracketFormat: True if a line may also be written ``item(probability)<sep>item(probability)...``, which
        is recognised by the parenthesis that ends it
    :return: list of (item, probability) pairs, without the items of probability 0; None for a blank line
    """
    line = line.strip()
    if not line:
        return None
    if bracketFormat and line.endswith(')'):
        return _occurring(_bracketItem(token.strip()) for token in line.split(sep) if token.strip())
    sections = line.split(':')
    items = [item.strip() for item in sections[0].split(sep) if item.strip()]
    probabilities = [float(value) for value in sections[1].split(sep) if value.strip()]
    if len(items) != len(probabilities):
        raise ValueError(f"the line {line!r} has {len(items)} items but {len(probabilities)} probabilities")
    return _occurring(zip(items, probabilities))


def _readUncertainDatabase(iFile, sep, bracketFormat=False, algorithm='PAMI'):
    """
    Read an uncertain transactional database from a data frame, a URL or a file.

    A data frame has a column ``Transactions`` with the items of each transaction and a column ``uncertain`` with
    their probabilities (each cell a list, or a str of values separated by sep); without the column
    ``uncertain``, every item of ``Transactions`` is written ``item(probability)``.

    :param iFile: the data frame, URL or name of the file
    :param sep: separator of the items and of the probabilities
    :param bracketFormat: True if the lines of a file may also be written ``item(probability)<sep>...``
    :param algorithm: the name of the miner, which begins the message of a missing column
    :return: list of transactions, each a list of (item, probability) pairs
    :rtype: list
    :raises ValueError: if a data frame lacks the column ``Transactions``, or lacks ``uncertain`` while an item of
        ``Transactions`` is not written ``item(probability)``
    """
    database = []
    if isinstance(iFile, _pd.DataFrame):
        columns = iFile.columns.values.tolist()
        note = ", or a column 'Transactions' whose items are written item(probability)"
        if 'Transactions' not in columns:
            raise ValueError(_dbIO.missingColumnsMessage(algorithm, 'uncertain', columns, ['Transactions'],
                                                         _dbIO.dataFrameColumns['uncertain'], note=note))
        transactions = iFile['Transactions'].tolist()
        if 'uncertain' in columns:
            uncertain = iFile['uncertain'].tolist()
            for items, probabilities in zip(transactions, uncertain):
                items = [str(item) for item in _splitValues(items, sep)]
                probabilities = [float(value) for value in _splitValues(probabilities, sep)]
                if items:                      # a row without items is no transaction
                    database.append(_occurring(zip(items, probabilities)))
        else:
            for items in transactions:
                tokens = _splitValues(items, sep)
                if any('(' not in str(token) or ')' not in str(token) for token in tokens):
                    raise ValueError(_dbIO.missingColumnsMessage(algorithm, 'uncertain', columns, ['uncertain'],
                                                                 _dbIO.dataFrameColumns['uncertain'], note=note))
                if tokens:
                    database.append(_occurring(_bracketItem(str(token)) for token in tokens))
        return database
    if isinstance(iFile, str) and _validators.url(iFile):
        lines = (line.decode("utf-8") for line in _dbIO.openUrl(iFile, sep))
        for line in lines:
            transaction = _parseUncertainLine(line, sep, bracketFormat)
            if transaction is not None:
                database.append(transaction)
        return database
    try:
        with _dbIO.openDatabase(iFile, sep) as f:
            for line in f:
                transaction = _parseUncertainLine(line, sep, bracketFormat)
                if transaction is not None:
                    database.append(transaction)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error
    return database


class _frequentPatterns(_TabularPatternMiner):
    """
    :Description: This abstract base class defines the variables and methods that every frequent pattern mining algorithm must employ in PAMI
    :Attributes:
        iFile : str
            Input file name or path of the input file
        minSup : float or int or str
            The user can specify minSup either in count or proportion of database size.
            If the program detects the data type of minSup is integer, then it treats minSup is expressed in count.
            Otherwise, it will be treated as float.
            Example: minSup=10 will be treated as integer, while minSup=10.0 will be treated as float
        sep : str
            This variable is used to distinguish items from one another in a transaction. The default separator is tab space or \t.
            However, the users can override their default separator.
        startTime :float
            To record the start time of the algorithm
        endTime : float
            To record the completion time of the algorithm
        finalPatterns : dict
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
        getPatterns()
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
    _resultsTitle = 'Total number of  Uncertain Frequent Patterns'
    _textStyle = 'stripped'

    def __init__(self, iFile, minSup, sep = '\t'):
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
        self._minSup = minSup
        # the threshold as given by the user, so that every call of mine() converts the same value
        self._userMinSup = minSup
        self._sep = sep
        self._oFile = " "
        self._finalPatterns = {}
        self._startTime = float()
        self._endTime = float()
        self._memoryUSS = float()
        self._memoryRSS = float()

