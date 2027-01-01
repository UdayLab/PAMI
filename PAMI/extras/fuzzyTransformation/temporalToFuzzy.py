"""temporalToFuzzy: conversion of a temporal database into a fuzzy database.

The conversion is implemented by the class :class:`temporalToFuzzy`.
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

from PAMI._databaseIO import cellItems as _cellItems
import os
from PAMI.extras.fuzzyTransformation import abstract as _ab


class temporalToFuzzy(_ab._convert):
    r"""Conversion of a temporal database with quantities into a fuzzy temporal database.

    Fuzzy pattern miners do not use raw quantities; they use the membership of every quantity in linguistic regions such
    as low (L), middle (M) and high (H). The class reads a temporal database whose items carry quantities, maps every
    quantity to its memberships in the regions defined by a fuzzy file, and writes a fuzzy temporal database in which every
    item is replaced by ``item.label`` fuzzy items with their membership values.

    Parameters
    ----------
    iFile : str
        Input temporal database: the name or URL of a text file. Every line is ``ts<sep>item<sep>item...:q<sep>q...``: an int timestamp, the items, a colon and one quantity per item. A data frame must have the columns ``ts`` (or ``TS``), ``Transactions`` and ``fuzzyValues``.
    fuzFile : str
        Name of the file of fuzzy regions. Every line is ``lowerBound<sep>upperBound<sep>lowerLabel<sep>upperLabel`` with int bounds; the lines are ordered by bound, and the labels are numbered in the order of their first occurrence (e.g. the first line ``0<TAB>2<TAB>L<TAB>L``).
    oFile : str
        Name of the output fuzzy database.
    sep : str, default='\t'
        Separator of the items and of the quantities in the input file and of the bounds in the fuzzy file.

    See Also
    --------
    PAMI.extras.fuzzyTransformation.transactionalToFuzzy.transactionalToFuzzy : Transactional databases.
    PAMI.extras.fuzzyTransformation.temporalToFuzzy.temporalToFuzzy : Temporal databases.
    PAMI.extras.fuzzyTransformation.utilityToFuzzy.utilityToFuzzy : Utility databases.

    Notes
    -----
    Let the fuzzy file define the regions :math:`[l_1, u_1], \ldots, [l_m, u_m]` with the labels
    :math:`(a_j, b_j)`. The membership of a quantity :math:`q` is computed as follows:

    * if :math:`l_1 < q \leq u_1`, the lower label of the first region has membership 1;
    * otherwise, if :math:`q \geq l_m`, the upper label of the last region has membership 1;
    * otherwise, for every middle region :math:`j` (:math:`1 < j < m`) with :math:`l_j \leq q \leq u_j`,

      .. math:: \mu_{a_j}(q) = \frac{u_j - q}{u_j - l_j}, \qquad \mu_{b_j}(q) = \frac{q - l_j}{u_j - l_j},

      a triangular (linear) membership between the two labels; a later region overwrites an earlier one at a shared
      bound.

    Every item :math:`i` with quantity :math:`q` is replaced by the fuzzy items ``i.label`` whose membership is non-zero,
    and the memberships, rounded to two decimals, are written after the colon, both tab-separated and in the order of
    the labels; equal memberships (e.g. 0.5 and 0.5) are written with their own labels.

    Examples
    --------
    >>> _ = open("regions.txt", "w").write("0\t2\tL\tL\n2\t6\tL\tM\n6\t10\tM\tH\n10\t100\tH\tH\n")
    >>> _ = open("temporal.txt", "w").write("1\ta\tb:3\t7\n2\tb\tc:12\t1\n")
    >>> from PAMI.extras.fuzzyTransformation.temporalToFuzzy import temporalToFuzzy
    >>> converter = temporalToFuzzy("temporal.txt", "regions.txt", "fuzzyTemporal.txt")
    >>> converter.startConvert()
    >>> print(open("fuzzyTemporal.txt").read(), end="")
    1	a.L	a.M	b.M	b.H:0.75	0.25	0.75	0.25
    2	b.H	c.L:1	1

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.fuzzyTransformation.temporalToFuzzy iFile fuzFile oFile [sep]
    """

    _iFile: str = ' '
    _fuzFile: str = ' '
    _oFile: str = ' '


    def __init__(self, iFile: str, fuzFile: str, oFile: str, sep: str = '\t'):
        super().__init__(iFile, fuzFile, sep)
        self._iFile = os.fspath(iFile) if isinstance(iFile, os.PathLike) else iFile
        self._fuzFile = fuzFile
        self._oFile = oFile
        self._sep = sep
        self._RegionsCal = []
        self._RegionsLabel = []
        self._LabelKey = {}
        self._LabelKeyOne = {}
        self._dbLen = 0
        self._list = []
        self._transactionsDB = []
        self._fuzzyValuesDB = []
        self._tsDB = []

    def _parseLine(self, line: str) -> None:
        """Store the timestamps, items and their quantities of one line of the input."""
        parts = [part.strip() for part in line.strip().split(":")]
        if not parts[0]:
            return
        items = [x for x in parts[0].split(self._sep) if x.strip()]
        quantities = [x for x in parts[1].split(self._sep) if x.strip()]
        self._tsDB.append(int(items[0]))
        self._transactionsDB.append(items[1:])
        self._fuzzyValuesDB.append(quantities)

    def _creatingItemSets(self) -> None:
        """
        To process the input file and store the timestamps, items and their quantities as lists respectively.
        """
        self._transactionsDB, self._fuzzyValuesDB, self._tsDB = [], [], []
        if isinstance(self._iFile, _ab._pd.DataFrame):
            i = self._iFile.columns.values.tolist()
            if 'Transactions' not in i or 'fuzzyValues' not in i or ('ts' not in i and 'TS' not in i):
                raise ValueError("the data frame needs the columns 'ts', 'Transactions' and 'fuzzyValues'; found " + str(i))
            self._transactionsDB = [_cellItems(x, self._sep) for x in self._iFile['Transactions']]
            self._fuzzyValuesDB = [[float(v) if isinstance(v, str) else v for v in _cellItems(x, self._sep)]
                                   for x in self._iFile['fuzzyValues']]
            self._tsDB = [int(x) for x in self._iFile['ts' if 'ts' in i else 'TS']]

        if isinstance(self._iFile, str):
            if _ab._validators.url(self._iFile):
                data = _ab._urlopen(self._iFile)
                for line in data:
                    self._parseLine(line.decode('utf-8-sig'))
            else:
                try:
                    with open(self._iFile, 'r', encoding='utf-8-sig') as f:
                        for line in f:
                            self._parseLine(line)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _fuzzyMembershipFunc(self) -> None:
        """
        The Fuzzy file is processed and labels created according the boundaries specified in input file.
        """
        self._RegionsCal, self._RegionsLabel, self._LabelKey = [], [], {}
        try:
            with open(self._fuzFile, 'r', encoding='utf-8-sig') as f:
                count = 0
                for line in f:
                    line = line.split("\n")[0]
                    if not line.strip():
                        continue
                    parts = line.split(self._sep)
                    lowerBound = parts[0].strip()
                    upperBound = parts[1].strip()
                    lb_Label = parts[2].strip()
                    ub_Label = parts[3].strip()
                    self._RegionsCal.append([int(lowerBound), int(upperBound)])
                    self._RegionsLabel.append([lb_Label, ub_Label])
                    for label in (lb_Label, ub_Label):
                        if label not in self._LabelKey:
                            self._LabelKey[label] = count
                            count += 1
            self._LabelKeyOne = {v: k for k, v in self._LabelKey.items()}
        except FileNotFoundError as error:
            raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _Regions(self, quantity: float) -> None:
        """
        calculate the labelled region of input "quantity"
        :param quantity: represents the quantity of item
        :type quantity: int or float
        :return: None
        """
        self._list = [0] * len(self._LabelKey)
        if self._RegionsCal[0][0] < quantity <= self._RegionsCal[0][1]:
            self._list[0] = 1
            return
        elif quantity >= self._RegionsCal[-1][0]:
            self._list[self._LabelKey[self._RegionsLabel[-1][1]]] = 1
            return
        else:
            for i in range(1, len(self._RegionsCal) - 1):
                if self._RegionsCal[i][0] <= quantity <= self._RegionsCal[i][1]:
                    base = self._RegionsCal[i][1] - self._RegionsCal[i][0]
                    self._list[self._LabelKey[self._RegionsLabel[i][0]]] = float((self._RegionsCal[i][1] - quantity) / base)
                    self._list[self._LabelKey[self._RegionsLabel[i][1]]] = float((quantity - self._RegionsCal[i][0]) / base)
            return

    def startConvert(self) -> None:
        """Read the input and the fuzzy file and write the fuzzy database to ``oFile``.

        Returns
        -------
        None
        """
        self._dbLen = 0
        self._creatingItemSets()
        self._fuzzyMembershipFunc()
        with open(self._oFile, 'w', encoding='utf-8') as _writer:
            for line in range(len(self._transactionsDB)):
                item_list = self._transactionsDB[line]
                fuzzyValues_list = self._fuzzyValuesDB[line]
                self._dbLen += 1
                fuzzyItems, memberships = [], []
                for i in range(0, len(item_list)):
                    item = item_list[i]
                    self._Regions(float(fuzzyValues_list[i]))
                    for k, value in enumerate(self._list):
                        if value != 0:
                            fuzzyItems.append(str(item) + '.' + self._LabelKeyOne[k])
                            memberships.append(str(round(value, 2)))
                s = '\t'.join(fuzzyItems) + ':' + '\t'.join(memberships)
                s = str(self._tsDB[line]) + '\t' + s
                _writer.write("%s\n" % s)


if __name__ == "__main__":
    _ap = str()
    if len(_ab._sys.argv) == 4 or len(_ab._sys.argv) == 5:
        if len(_ab._sys.argv) == 5:
            _ap = temporalToFuzzy(_ab._sys.argv[1], _ab._sys.argv[2], _ab._sys.argv[3], _ab._sys.argv[4])
        if len(_ab._sys.argv) == 4:
            _ap = temporalToFuzzy(_ab._sys.argv[1], _ab._sys.argv[2], _ab._sys.argv[3])
        _ap.startConvert()
    else:
        print("Usage: python -m PAMI.extras.fuzzyTransformation.temporalToFuzzy iFile fuzFile oFile [sep]")
        _ab._sys.exit(1)
