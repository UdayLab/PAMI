"""CSV2Parquet: conversion of a text database into a Parquet file.

The conversion is implemented by the class :class:`CSV2Parquet`.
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
import pandas as pd
import os
import psutil
import time


class CSV2Parquet:
    r"""Conversion of a text database into a Parquet file.

    Parquet is a compressed, columnar file format that pandas reads much faster than text. The class reads a text
    database line by line, splits every line at ``sep``, pads the shorter lines with empty strings to the length of the
    longest line and writes the resulting table of strings as a Parquet file.

    Parameters
    ----------
    inputFile : str
        Name of the input text file; every line is split at ``sep`` after leading and trailing white space is removed.
    outputFile : str
        Name of the output Parquet file. Its columns are named ``'0'``, ``'1'``, ...
    sep : str
        Separator of the fields of a line.

    See Also
    --------
    PAMI.extras.convert.Parquet2CSV.Parquet2CSV : The inverse conversion.

    Notes
    -----
    The program was written by P. Likhitha and revised by Tarun Sreepada under the supervision of Professor Rage Uday
    Kiran.

    Examples
    --------
    >>> import pandas as pd
    >>> from PAMI.extras.convert.CSV2Parquet import CSV2Parquet
    >>> _ = open("transactions.txt", "w").write("a\tb\tc\nb\tc\n")
    >>> CSV2Parquet("transactions.txt", "transactions.parquet", "\t").convert()
    >>> pd.read_parquet("transactions.parquet")
       0  1  2
    0  a  b  c
    1  b  c

    From a terminal (the ``__main__`` block only creates the object; it does not call :meth:`convert`):

    .. code-block:: console

       $ python -m PAMI.extras.convert.CSV2Parquet inputFile outputFile sep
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
        """Read the input file and write it as a Parquet file; measure the runtime and memory.

        Returns
        -------
        None
        """
        self.start = time.time()
        file = []
        maxLen = 0
        with open(self.inputFile, "r") as f:
            for line in f:
                file.append(line.strip().split(self.sep))
                maxLen = max(maxLen, len(file[-1]))

        for i in range(len(file)):
            file[i] += [""] * (maxLen - len(file[i]))

        df = pd.DataFrame(file)

        df.columns = [f"{i}" for i in range(maxLen)]  # Assigning generic column names

        df.to_parquet(self.outputFile)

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
    #file = "Transactional_T10I4D100K.csv"
    #sep = "\t"
    #outputFile = "output.parquet"
    if len(sys.argv) == 4:
        obj = CSV2Parquet(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        raise ValueError("Invalid number of arguments. Args: <inputFile> <outputFile> <separator>")
    #obj.convert()
    #obj.printStats()