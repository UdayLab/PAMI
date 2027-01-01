"""Parquet2CSV: conversion of a Parquet file into a text database.

The conversion is implemented by the class :class:`Parquet2CSV`.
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

import sys
import pandas as pd
from PAMI._databaseIO import cellItems as _cellItems
import os
import psutil
import time

class Parquet2CSV:
    r"""Conversion of a Parquet file into a text database.

    The class reads a Parquet file whose cells are strings and writes every row as one line, with the cells joined by
    ``sep``. It is the inverse of :class:`~PAMI.extras.convert.CSV2Parquet.CSV2Parquet`: the empty strings with which
    that class pads short lines are left out, so that a short line has no trailing separator.

    Parameters
    ----------
    inputFile : str
        Name of the input Parquet file; all its cells must be str, and empty cells are not written.
    outputFile : str
        Name of the output text file.
    sep : str
        Separator written between the cells of a row.

    See Also
    --------
    PAMI.extras.convert.CSV2Parquet.CSV2Parquet : The inverse conversion.

    Notes
    -----
    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor Rage Uday
    Kiran.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.Parquet2CSV import Parquet2CSV
    >>> pd.DataFrame({"0": ["a", "b"], "1": ["b", "c"]}).to_parquet("transactions.parquet")
    >>> Parquet2CSV("transactions.parquet", "transactions.txt", "\t").convert()
    >>> print(open("transactions.txt").read(), end="")
    a	b
    b	c
    >>> from PAMI.extras.convert.CSV2Parquet import CSV2Parquet
    >>> _ = open("short.txt", "w").write("a\tb\tc\nb\tc\n")
    >>> CSV2Parquet("short.txt", "short.parquet", "\t").convert()
    >>> Parquet2CSV("short.parquet", "roundTrip.txt", "\t").convert()
    >>> open("roundTrip.txt").read()
    'a\tb\tc\nb\tc\n'

    From a terminal, the program converts ``inputFile`` and prints the runtime and memory:

    .. code-block:: console

       $ python -m PAMI.extras.convert.Parquet2CSV inputFile outputFile sep
    """
    def __init__(self, inputFile, outputFile, sep):
        self.inputFile = inputFile
        self.outputFile = outputFile
        self.sep = sep
        self.start = None
        self.end = None
        self.pid = None
        self.memoryUSS = float()
        self.memoryRSS = float()

    def convert(self):
        """Read the Parquet file and write it as a text file; measure the runtime and memory.

        Returns
        -------
        None
        """
        self.start = time.time()
        df = pd.read_parquet(self.inputFile)

        with open(self.outputFile, "w", encoding='utf-8') as f:
            for row in zip(*(df.iloc[:, k].tolist() for k in range(df.shape[1]))):
                # a list, as in the parquet files that PAMI writes, holds the items of a transaction
                cells = [cell for cells in row for cell in _cellItems(cells, '\0')]
                f.write(self.sep.join(str(cell) for cell in cells if cell != "" and not pd.isna(cell)) + "\n")

        self.end = time.time()

        self.pid = os.getpid()
        process = psutil.Process(self.pid)
        self.memoryUSS = process.memory_full_info().uss
        self.memoryRSS = process.memory_info().rss

    def getMemoryUSS(self):
        """Return the unique set size (USS) of the process after the last conversion.

        Returns
        -------
        float
            Memory in bytes used only by the process.
        """
        return self.memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) of the process after the last conversion.

        Returns
        -------
        float
            Memory in bytes of the process that is held in RAM.
        """
        return self.memoryRSS

    def getRuntime(self):
        """Return the runtime of the last conversion.

        Returns
        -------
        float
            Wall-clock time in seconds.
        """
        return self.end - self.start

    def printStats(self):
        """Print the memory (USS and RSS) and the runtime of the last conversion.

        Returns
        -------
        None
        """
        print("Memory usage (USS):", self.memoryUSS)
        print("Memory usage (RSS):", self.memoryRSS)
        print("Runtime:", self.end - self.start)

if __name__ == '__main__':
    if len(sys.argv) != 4:
        print("Usage: python -m PAMI.extras.convert.Parquet2CSV inputFile outputFile sep")
        sys.exit(1)
    obj = Parquet2CSV(sys.argv[1], sys.argv[2], sys.argv[3])
    obj.convert()
    obj.printStats()
