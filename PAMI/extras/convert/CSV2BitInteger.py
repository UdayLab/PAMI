"""CSV2BitInteger: conversion of a temporal database into a binary item-by-timestamp Parquet file.

The conversion is implemented by the class :class:`csvToBitInteger`.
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

import numpy as np
import pandas as pd

class csvToBitInteger:
    r"""Conversion of a temporal database into a binary item-by-timestamp matrix stored as Parquet.

    Bit-vector (vertical) representations let a miner compute the support of a pattern by intersecting the occurrence
    vectors of its items. The method :meth:`csvToBitInteger` reads a temporal database and writes, for every item, a row
    of 0/1 values (``uint32``), one per timestamp from 0 to the largest timestamp, so that the cell of timestamp
    :math:`ts` is 1 if the item occurs at :math:`ts`.

    Parameters
    ----------
    iFile : str
        Name of the input file. Stored but not used: :meth:`csvToBitInteger` takes the file as an argument.
    sep : str, default='\t'
        Separator of the input file. Stored but not used.

    See Also
    --------
    PAMI.extras.convert.CSV2Integer.csvToBitInteger : Packs 32 timestamps into one integer.

    Notes
    -----
    The items are renamed to the integers 0, 1, 2, ... in the order of their first occurrence; the rows of the Parquet
    file are labelled by these integers (index ``index``), in increasing order of the number of occurrences of the item,
    and its columns are the strings ``'0'``, ``'1'``, ... (the timestamps). The mapping from items to integers is
    returned.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.CSV2BitInteger import csvToBitInteger
    >>> _ = open("temporal.txt", "w").write("1\ta\tb\n2\tb\n4\ta\tc\n")
    >>> csvToBitInteger("temporal.txt").csvToBitInteger("temporal.txt", "bits.parquet", "\t")
    {'a': 0, 'b': 1, 'c': 2}
    >>> pd.read_parquet("bits.parquet").rename_axis(None)
           0  1  2  3  4
    2      0  0  0  0  1
    0      0  1  0  0  1
    1      0  1  1  0  0
    """

    def __init__(self, iFile: str, sep: str = '\t'):
        self._iFile = iFile
        self._sep = sep


    def csvToBitInteger(self, file, output, sep = "\t"):

        r"""Read a temporal database and write its binary item-by-timestamp matrix as a Parquet file.

        Parameters
        ----------
        file : str
            A temporal database in which every line is ``ts<sep>item<sep>item...`` and the timestamp ``ts`` is a non-negative int.
        output : str
            Name of the output Parquet file.
        sep : str, default='\t'
            Separator of the input file.

        Returns
        -------
        None
        """
        fileData = {}
        rename = {}
        counter = 0
        maxTS = 0


        with open(file,'r', encoding='utf-8-sig') as f:

            for line in f:
                if not line.strip():
                    continue
                line = line.strip().split(sep)
                timestamp = int(line[0])
                if timestamp > maxTS:
                    maxTS = timestamp

                line = line[1:]

                for item in line:
                    if item not in rename:
                        rename[item] = counter
                        counter += 1
                    if rename[item] not in fileData:
                        fileData[rename[item]] = [timestamp]
                    else:
                        fileData[rename[item]].append(timestamp)

        fileData = dict(sorted(fileData.items(), key = lambda x: len(x[1])))


        newRep = {}
        # arraySize = maxTS // 32 + 1

        # print("Filedata:",len(fileData))
        for k,v in fileData.items():
            bitRep = np.zeros(maxTS + 1, dtype=np.uint32)
            for i in range(len(v)):
                bitRep[v[i]] = 1
            newRep[k] = bitRep
            # print(k,":",len(v))

        # print("Creating dataframe...")
        df = pd.DataFrame(newRep)
        # print("Transposing dataframe...")
        df = df.T

        cols = []

        for i in range(len(df.columns)):
            cols.append(str(i))

        df.columns = cols

        # print("Writing to parquet...")
        df.to_parquet(output)
        return rename

