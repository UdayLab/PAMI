"""usingSD: minimum item supports (MIS) computed from the standard deviation of the item supports.

The MIS values are computed by the class :class:`usingSD`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU Affero General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU Affero General Public License for more details.

     You should have received a copy of the GNU Affero General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
from PAMI import _databaseIO as _dbIO
from PAMI._databaseIO import cellItems as _cellItems
import os
import sys as _sys
import math as _math
import pandas as _pd
import validators as _validators
import statistics as _statistics
from urllib.request import urlopen as _urlopen

class usingSD:
    r"""Minimum item supports (MIS) computed from the standard deviation of the item supports.

    Mining with multiple minimum supports gives every item its own minimum item support (MIS). This class lowers the
    support of every item by the standard deviation of the supports of all items, and gives the items whose lowered
    support falls below a user-specified threshold the smallest item support, so that rare items keep a low MIS.

    Parameters
    ----------
    iFile : str or pandas.DataFrame
        Input transactional database: a data frame with a column ``Transactions`` whose cells are lists of items, or
        the name or URL of a text file in which every line is a transaction whose items are separated by ``sep``.
    threshold : int or float
        Threshold, in number of transactions, below which an item receives the smallest item support.
    sep : str
        Separator of the items in a line of the file.

    See Also
    --------
    PAMI.extras.calculateMISValues.usingBeta.usingBeta : MIS values proportional to the item supports.

    Notes
    -----
    Let :math:`sup(i)` be the number of transactions that contain item :math:`i`, let :math:`\sigma` be the sample
    standard deviation of :math:`\{sup(i)\}` over all items, and let :math:`sup_{min} = \min_i sup(i)`. The MIS of
    :math:`i` is

    .. math:: MIS(i) = \begin{cases} sup(i) - \sigma & \text{if } sup(i) - \sigma \geq threshold, \\
              sup_{min} & \text{otherwise.} \end{cases}

    Every instance keeps its own results, which :meth:`calculateMIS` recomputes on every call.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.calculateMISValues.usingSD import usingSD
    >>> db = pd.DataFrame({"Transactions": [
    ...     ["bread", "milk"], ["bread", "butter", "milk"], ["bread", "butter"],
    ...     ["bread", "milk", "jam"], ["bread", "butter", "milk"]]})
    >>> mis = usingSD(db, threshold=2, sep="\t")
    >>> mis.calculateMIS()
    >>> mis.getDataFrame()
        Items       MIS
    0   bread  3.292175
    1    milk  2.292175
    2  butter  1.000000
    3     jam  1.000000
    >>> mis.save("MIS.txt")
    >>> print(open("MIS.txt").read(), end="")
    bread	4
    milk	3
    butter	1
    jam	1

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.calculateMISValues.usingSD inputFile threshold sep outputFile
    """

    _iFile: str = ' '
    _sd: int = int()
    _sep: str = str()
    _threshold: int = int()


    def __init__(self, iFile: str, threshold: int, sep: str):
        self._iFile = os.fspath(iFile) if isinstance(iFile, os.PathLike) else iFile
        self._threshold = threshold
        self._sep = sep
        self._oFile = str
        self._lno = 0
        self._finalPatterns = {}

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable; a data frame without the
        column ``Transactions`` raises ``ValueError``
        """
        self._Database = []
        self._mapSupport = {}
        if isinstance(self._iFile, _pd.DataFrame):
            if self._iFile.empty:
                print("its empty..")
            i = self._iFile.columns.values.tolist()
            if 'Transactions' not in i:
                raise ValueError("the data frame needs the column 'Transactions'; found " + str(i))
            self._Database = [[_dbIO._toItem(item) for item in _cellItems(cell, self._sep)] for cell in self._iFile['Transactions']]

        if isinstance(self._iFile, str):
            if _validators.url(self._iFile):
                data = _urlopen(self._iFile)
                for line in data:
                    line.strip()
                    line = line.decode('utf-8-sig')
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with open(self._iFile, 'r', encoding='utf-8-sig') as f:
                        for line in f:
                            self._lno += 1
                            splitter = [i.rstrip() for i in line.split(self._sep)]
                            splitter = [x for x in splitter if x]
                            self._Database.append(splitter)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _creatingFrequentItems(self) -> tuple:
        """
        This function creates frequent items from _database.
        :return: frequentTidData that stores frequent items and their tid list.
        :rtype: tuple
        """
        tidData = {}
        self._lno = 0
        for transaction in self._Database:
            self._lno = self._lno + 1
            for item in dict.fromkeys(transaction):
                if item not in tidData:
                    tidData[item] = [self._lno]
                else:
                    tidData[item].append(self._lno)
        supports = [len(k) for k in tidData.values()]
        mini = min(supports, default=0)
        sd = _statistics.stdev(supports) if len(supports) > 1 else 0       # one value does not deviate
        frequentTidData = {k: len(v) - sd for k, v in tidData.items()}
        return mini, frequentTidData

    def calculateMIS(self) -> None:
        """Read the database and compute the MIS value of every item.

        Returns
        -------
        None
        """
        self._finalPatterns = {}
        self._creatingItemSets()
        mini, frequentItems = self._creatingFrequentItems()
        for x, y in frequentItems.items():
            if y < self._threshold:
                self._finalPatterns[x] = mini
            else:
                self._finalPatterns[x] = y

    def getDataFrame(self) -> _pd.DataFrame:
        """Return the MIS values as a data frame.

        Returns
        -------
        pandas.DataFrame
            Columns ``Items`` (str) and ``MIS`` (int, rounded up as in :meth:`save`), one row per item in the order of
            first occurrence. The miners of ``PAMI.multipleMinimumSupportBasedFrequentPattern`` accept it as ``MIS``.
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, _math.ceil(b)])
        dataFrame = _pd.DataFrame(data, columns=['Items', 'MIS'])
        return dataFrame

    def save(self, outFile: str) -> None:
        r"""Write the MIS values, one ``item<TAB>MIS`` line per item.

        The MIS values are rounded up to whole numbers of transactions, since a support (a count) reaches
        :math:`MIS(i)` exactly when it reaches :math:`\lceil MIS(i) \rceil`, and the miners of
        ``PAMI.multipleMinimumSupportBasedFrequentPattern`` read a value with a decimal point as a proportion of
        the database size.

        Parameters
        ----------
        outFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        self._oFile = outFile
        with open(self._oFile, 'w', encoding='utf-8') as writer:
            for x, y in self._finalPatterns.items():
                writer.write("%s\t%d\n" % (x, _math.ceil(y)))

if __name__ == '__main__':
    if len(_sys.argv) != 5:
        print("Usage: python -m PAMI.extras.calculateMISValues.usingSD inputFile threshold sep outputFile")
        _sys.exit(1)
    cd = usingSD(_sys.argv[1], float(_sys.argv[2]), _sys.argv[3])
    cd.calculateMIS()
    cd.save(_sys.argv[4])
