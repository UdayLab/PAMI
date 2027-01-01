"""CSV2Integer: conversion of a temporal database into packed 32-bit occurrence integers stored as Parquet.

The conversion is implemented by the function :func:`csvToBitInteger`; the class :class:`csvToInteger` only stores
its arguments.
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

class csvToInteger:
    r"""Holder of the arguments of a temporal-database conversion.

    The class stores an input file name and a separator but defines no conversion method; the conversion is done by the
    module function :func:`csvToBitInteger`.

    Parameters
    ----------
    iFile : str
        Name of the input file.
    sep : str, default='\t'
        Separator of the items of the input file.

    See Also
    --------
    csvToBitInteger : Packs the occurrences of every item into 32-bit integers.
    """

    def __init__(self, iFile: str, sep: str = '\t'):
        self._iFile = iFile
        self._sep = sep


def csvToBitInteger(file, output, sep = "\t"):

    r"""Write the packed occurrence integers of every item of a temporal database as a Parquet file.

    Every item is represented by its occurrence bit vector over the timestamps 0 to the largest timestamp; the vector is
    packed into ``uint32`` words of 32 timestamps each, which is the representation used by bit-vector (GPU) miners.

    Parameters
    ----------
    file : str
        A temporal database in which every line is ``ts<sep>item<sep>item...`` and the timestamp ``ts`` is a
        non-negative int.
    output : str
        Name of the output Parquet file.
    sep : str, default='\t'
        Separator of the input file.

    Returns
    -------
    None

    See Also
    --------
    PAMI.extras.convert.CSV2BitInteger.csvToBitInteger : One 0/1 value per timestamp.

    Notes
    -----
    Timestamp :math:`ts` sets bit :math:`31 - (ts \bmod 32)` of word :math:`\lfloor ts / 32 \rfloor`, so the most
    significant bit of the first word is timestamp 0. The items are renamed to the integers 0, 1, 2, ... in the order of
    their first occurrence; the rows (index ``index``) are these integers, in increasing order of the number of
    occurrences, and the columns are the word numbers ``'0'``, ``'1'``, ... The mapping from items to integers is
    returned.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.CSV2Integer import csvToBitInteger
    >>> _ = open("temporal.txt", "w").write("1\ta\tb\n2\tb\n4\ta\tc\n")
    >>> csvToBitInteger("temporal.txt", "words.parquet")
    {'a': 0, 'b': 1, 'c': 2}
    >>> pd.read_parquet("words.parquet").rename_axis(None)
                    0
    2       134217728
    0      1207959552
    1      1610612736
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
    arraySize = maxTS // 32 + 1

    for k,v in fileData.items():
        bitRep = np.zeros(arraySize, dtype=np.uint32)
        for i in range(len(v)):
            bitRep[v[i] // 32] |= 1 << 31 - (v[i] % 32)
        newRep[k] = bitRep

    df = pd.DataFrame(newRep)
    df = df.T

    cols = []

    for i in range(len(df.columns)):
        cols.append(str(i))

    df.columns = cols

    df.to_parquet(output)
    return rename



