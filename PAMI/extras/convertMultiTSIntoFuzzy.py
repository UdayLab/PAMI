"""convertMultiTSIntoFuzzy: conversion of a multiple time series database into a fuzzy database.

The conversion is implemented by the class :class:`convertMultipleTSIntoFuzzy`.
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
import time
from statistics import stdev
import sys
import pandas as pd
import plotly.express as px
from deprecated import deprecated

class convertMultipleTSIntoFuzzy:
    r"""Conversion of a multiple time series database into a fuzzy multiple time series database.

    A multiple time series database records, in every line, the values of several items (e.g. sensors) at several time
    points. Fuzzy periodic-pattern miners need, instead of the raw values, the membership of every value in linguistic
    regions such as low, middle and high. The class maps every value to its memberships in the regions of a fuzzy file
    and writes every item as the fuzzy items ``item.Label`` whose membership is non-zero.

    Parameters
    ----------
    iFile : str
        Name of the input file. Every line is ``t<TAB>t...:item<TAB>item...:value<TAB>value...``: the time points,
        the items and the values (float), one of each per observation; empty fields are ignored.
    FuzFile : str
        Name of the fuzzy file. Every line has four space-separated fields,
        ``lowerBound upperBound lowerLabel upperLabel``, with int bounds. Labels are capitalised; a label written in
        lower case receives the decreasing membership of its region, any other label the increasing one.

    See Also
    --------
    PAMI.extras.fuzzyTransformation.temporalToFuzzy.temporalToFuzzy : Fuzzy conversion of a temporal database.

    Notes
    -----
    For the regions :math:`[l_1, u_1], \ldots, [l_m, u_m]` of the fuzzy file, a value :math:`q` with
    :math:`l_1 < q \leq u_1` belongs to the lower label of the first region and a value :math:`q \geq l_m` to the
    upper label of the last region, with membership 1. For a middle region with :math:`l_j < q \leq u_j`, the
    lower-case label has membership :math:`(u_j - q)/(u_j - l_j)` and the other label
    :math:`(q - l_j)/(u_j - l_j)`. Every output line is ``t<TAB>...:item.Label<TAB>...:membership<TAB>...``, with one
    time point and one rounded membership per fuzzy item.

    Examples
    --------
    >>> from PAMI.extras.convertMultiTSIntoFuzzy import convertMultipleTSIntoFuzzy
    >>> _ = open("tsRegions.txt", "w").write("0 2 low low\n2 6 low Middle\n6 100 middle middle\n")
    >>> _ = open("multipleTimeSeries.txt", "w").write("1\t2\t3:a\tb\ta:1\t3\t7\n")
    >>> converter = convertMultipleTSIntoFuzzy("multipleTimeSeries.txt", "tsRegions.txt")
    >>> converter.save("fuzzyMultipleTimeSeries.txt")
    >>> print(open("fuzzyMultipleTimeSeries.txt").read(), end="")
    1	2	2	3:a.Low	b.Low	b.Middle	a.Middle:1	0.75	0.25	1

    From a terminal, the program writes the fuzzy database ``oFile``:

    .. code-block:: console

       $ python -m PAMI.extras.convertMultiTSIntoFuzzy iFile FuzFile oFile
    """


    def __init__(self, iFile: str,  FuzFile: str) -> None:
        #super().__init__(iFile, nFile, FuzFile, minSup, maxPer, sep)
        self._iFile = iFile
        self._FuzFile = FuzFile
        self._RegionsCal = []
        self._RegionsLabel = []
        self._LabelKey = {}
        self._LabelKeyOne = {}
        self._fuzzyRegionReferenceMap = {}
        self._finalPatterns = {}

    def _fuzzyMembershipFunc(self) -> None:
        self._RegionsCal, self._RegionsLabel, self._LabelKey = [], [], {}
        try:
            with open(self._FuzFile, 'r', encoding='utf-8') as f:
                count = 0
                for line in f:
                    line = line.strip()
                    line = line.split("\n")[0]
                    if not line:
                        continue
                    parts = line.split()
                    lowerBound = parts[0].strip()
                    upperBound = parts[1].strip()
                    lb_Label = parts[2].strip()
                    ub_Label = parts[3].strip()
                    self._RegionsCal.append([int(lowerBound), int(upperBound)])
                    self._RegionsLabel.append([lb_Label, ub_Label])
                    for i in range(0, 2):
                        if lb_Label.capitalize() not in self._LabelKey:
                            self._LabelKey[lb_Label.capitalize()] = count
                            count += 1
                        if ub_Label.capitalize() not in self._LabelKey:
                            self._LabelKey[ub_Label.capitalize()] = count
                            count += 1
            self._LabelKeyOne = {v:k for k,v in self._LabelKey.items()}
        except FileNotFoundError as error:
            raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _creatingItemSets(self) -> None:
        self._transactionsDB, self._fuzzyValuesDB, self._timeEvents = [], [], []
        try:
            with open(self._iFile, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    line = line.split("\n")[0]
                    if not line:
                        continue
                    parts = line.split(":")
                    parts[0] = parts[0].strip()
                    parts[1] = parts[1].strip()
                    parts[2] = parts[2].strip()
                    times = parts[0].split('\t')
                    items = parts[1].split('\t')
                    quantities = parts[2].split('\t')
                    self._timeEvents.append([x for x in times if x])
                    self._transactionsDB.append([x for x in items if x])
                    self._fuzzyValuesDB.append([x for x in quantities if x])
        except FileNotFoundError as error:
            raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

    def _Regions(self, quantity: float) -> None:

        self.list = [0] * len(self._LabelKey)
        if self._RegionsCal[0][0] < quantity <= self._RegionsCal[0][1]:
            self.list[0] = 1
            return
        elif quantity >= self._RegionsCal[-1][0]:
            self.list[self._LabelKey[self._RegionsLabel[-1][1].capitalize()]] = 1
            return
        else:
            for i in range(1, len(self._RegionsCal) - 1):
                if self._RegionsCal[i][0] < quantity <= self._RegionsCal[i][1]:
                    base = self._RegionsCal[i][1] - self._RegionsCal[i][0]
                    for pos in range(0, 2):
                        if self._RegionsLabel[i][pos].islower():
                            self.list[self._LabelKey[self._RegionsLabel[i][pos].capitalize()]] = float(
                                (self._RegionsCal[i][1] - quantity) / base)
                        else:
                            self.list[self._LabelKey[self._RegionsLabel[i][pos].capitalize()]] = float(
                                (quantity - self._RegionsCal[i][0]) / base)
            return
       
    def save(self, outputFile: str) -> None:
        """Read the input files and write the fuzzy multiple time series database.

        The method calls :meth:`mine` first.

        Parameters
        ----------
        outputFile : str
            Name of the output file.

        Returns
        -------
        None
        """
        self.mine()
        with open(outputFile, 'w') as writer:
            self._write(writer)

    def _write(self, writer) -> None:
        for line in range(len(self._transactionsDB)):
            item_list = self._transactionsDB[line]
            fuzzyValues_list = self._fuzzyValuesDB[line]
            times = self._timeEvents[line]
            #s = str()
            #s2 = str()
            s1, s, ss = str(), str(), str()
            for i in range(0, len(item_list)):
                item = item_list[i]
                fuzzy_ref = fuzzyValues_list[i]
                #if type(fuzzy_ref) == int:
                self._Regions(float(fuzzy_ref))
                # else:
                #     self._Regions(float(fuzzy_ref))
                self._fuzzyRegionReferenceMap[fuzzy_ref] = self.list
                values = [k for k, value in enumerate(self.list) if value != 0]
                for k in values:
                    s1 = s1 + times[i] + '\t'
                    s = s +  item + '.' + self._LabelKeyOne[k]  + '\t'
                    ss = ss + str(round(self.list[k], 2))+ '\t'
            s2 = s1.rstrip('\t') + ':' + s.rstrip('\t') + ':' + ss.rstrip('\t')
            # print(s2)
            # break
            writer.write("%s\n" %s2)

    @deprecated("'startMine()' is deprecated and will be removed in a future version; use 'mine()' instead.")
    def startMine(self) -> None:
        """Read the input database and the fuzzy file.

        .. deprecated:: 2024
           Use :meth:`mine` instead.

        Returns
        -------
        None
        """
        
        self._creatingItemSets()
        self._fuzzyMembershipFunc()


    def mine(self) -> None:
        """Read the input database and the fuzzy file.

        Returns
        -------
        None
        """

        self._creatingItemSets()
        self._fuzzyMembershipFunc()
        self._finalPatterns = {}
        
if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python -m PAMI.extras.convertMultiTSIntoFuzzy iFile FuzFile oFile")
        sys.exit(1)
    convertMultipleTSIntoFuzzy(sys.argv[1], sys.argv[2]).save(sys.argv[3])









