"""usingBeta: minimum item supports (MIS) computed with the beta method.

The MIS values are computed by the class :class:`usingBeta`.
"""

__copyright__ = """
Copyright (C)  2021 Rage Uday Kiran

     This program is free software: you can redistribute it and/or modify
     it under the terms of the GNU General Public License as published by
     the Free Software Foundation, either version 3 of the License, or
     (at your option) any later version.

     This program is distributed in the hope that it will be useful,
     but WITHOUT ANY WARRANTY; without even the implied warranty of
     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
     GNU General Public License for more details.

     You should have received a copy of the GNU General Public License
     along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""

import sys
#import sys as _sys
from typing import Union
import pandas as _pd
import validators as _validators
from urllib.request import urlopen as _urlopen

class usingBeta:
    r"""Minimum item supports (MIS) computed with the beta method.

    A single minimum support (minSup) either misses the patterns of rare items or produces too many patterns of frequent
    items. Mining with multiple minimum supports gives every item its own minimum item support (MIS), and a pattern is
    frequent if its support reaches the lowest MIS of its items. This class computes the MIS values with the method of
    Liu, Hsu and Ma [1]_, which makes the MIS of an item proportional to its frequency and bounds it from below by a
    least support (LS). The output is the input of the miners in ``PAMI.multipleMinimumSupportBasedFrequentPattern``.

    Parameters
    ----------
    iFile : str
        Input transactional database: the name or URL of a text file in which every line is a transaction whose items
        are separated by ``sep``; empty fields are ignored. A data frame is not supported: its check
        ``if not iFile`` raises ValueError.
    beta : int or float
        Proportionality factor :math:`\beta`, usually in [0, 1].
    LS : int or float
        Least support (LS), in number of transactions.
    sep : str, default='\t'
        Separator of the items in a line of the file.

    See Also
    --------
    PAMI.extras.calculateMISValues.usingSD.usingSD : MIS values from the standard deviation of the item supports.

    Notes
    -----
    Let :math:`sup(i)` be the number of transactions that contain item :math:`i`. The MIS of :math:`i` is

    .. math:: MIS(i) = \max(\beta \cdot sup(i), LS).

    The results are stored in a dictionary that is a class attribute, so it is shared by all instances of the class in a process: a second instance starts with, and adds to, the items of the first.

    References
    ----------
    .. [1] B. Liu, W. Hsu and Y. Ma, "Mining association rules with multiple minimum supports," in *Proceedings of the
       Fifth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*, pp. 337-341, 1999.
       https://doi.org/10.1145/312129.312274

    Examples
    --------
    >>> from PAMI.extras.calculateMISValues.usingBeta import usingBeta
    >>> _ = open("transactions.txt", "w").write(
    ...     "bread\tmilk\nbread\tbutter\tmilk\nbread\tbutter\nbread\tmilk\tjam\nbread\tbutter\tmilk\n")
    >>> mis = usingBeta("transactions.txt", beta=0.5, LS=2)
    >>> mis.calculateMIS()
    >>> mis.getMISDataFrame()
        Items  MIS
    0   bread  2.5
    1    milk  2.0
    2  butter  2.0
    3     jam  2.0
    >>> mis.save("MIS.txt")

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.calculateMISValues.usingBeta inputFile outputFile beta LS sep
    """

    _iFile: str = ' '
    _beta: int = int()
    _sep: str = str()
    _LS: int = int()
    _finalPatterns: dict = {}

    def __init__(self, iFile: Union[str, _pd.DataFrame], beta: int, LS: int, sep: str="\t"):
        self._iFile = iFile
        self._beta = beta
        self._LS = LS
        self._sep = sep
        self._lno = 0
        self._oFile = str

    def _creatingItemSets(self) -> None:
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self._Database = []
        self._mapSupport = {}
        if isinstance(self._iFile, _pd.DataFrame):
            if not self._iFile:
                print("its empty..")
            i = self._iFile.columns.tolist()
            if 'Transactions' in i:
                self._Database = self._iFile['Transactions'].tolist()

        if isinstance(self._iFile, str):
            if _validators.url(self._iFile):
                data = _urlopen(self._iFile)
                for line in data:
                    line.strip()
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._sep)]
                    temp = [x for x in temp if x]
                    self._Database.append(temp)
            else:
                try:
                    with open(self._iFile, 'r') as f:
                        for line in f:
                            self._lno += 1
                            splitter = [i.rstrip() for i in line.split(self._sep)]
                            splitter = [x for x in splitter if x]
                            self._Database.append(splitter)
                except IOError:
                    print("File Not Found")

    def _creatingFrequentItems(self):
        """
        This function creates frequent items from _database.
        :return: frequentTidData that stores frequent items and their tid list.
        """
        tidData = {}
        self._lno = 0
        for transaction in self._Database:
            self._lno = self._lno + 1
            for item in transaction:
                    if item not in tidData:
                        tidData[item] = [self._lno]
                    else:
                        tidData[item].append(self._lno)
        #mini = min([len(k) for k in tidData.values()])
        frequentTidData = {k: len(v) * self._beta for k, v in tidData.items()}
        return frequentTidData

    def calculateMIS(self) -> None:
            """Read the database and compute the MIS value of every item.

            Returns
            -------
            None
            """
            self._creatingItemSets()
            frequentItems = self._creatingFrequentItems()
            for x, y in frequentItems.items():
              #self._finalPatterns[x] = min([y, self._LS])
                if y < self._LS:
                    self._finalPatterns[x] = self._LS
                else:
                    self._finalPatterns[x] = y

    def getMISDataFrame(self) -> _pd.DataFrame:
        """Return the MIS values as a data frame.

        Returns
        -------
        pandas.DataFrame
            Columns ``Items`` (str) and ``MIS`` (int or float), one row per item in the order of first occurrence.
        """

        dataFrame = {}
        data = []
        for a, b in self._finalPatterns.items():
            data.append([a, b])
        dataFrame = _pd.DataFrame(data, columns=['Items', 'MIS'])
        return dataFrame

    def save(self, outFile: str) -> None:
        """Write the MIS values, one ``item<TAB>MIS`` line per item.

        The MIS values are truncated to int and every line ends with a space. The file is not closed explicitly, so it is complete only when the object is deleted or the program ends.

        Parameters
        ----------
        outFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        self._oFile = outFile
        writer = open(self._oFile, 'w+')
        for x, y in self._finalPatterns.items():
            patternsAndSupport = x + "\t" + str(int(y))
            writer.write("%s \n" % patternsAndSupport)



if __name__ == '__main__':
  cd = usingBeta(sys.argv[1], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
  cd.calculateMIS()
  cd.save(sys.argv[2])
