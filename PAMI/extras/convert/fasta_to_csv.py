"""fasta_to_csv: conversion of a FASTA file into a one-sequence CSV file.

The conversion is implemented by the class :class:`Fasta2CSV`.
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

#

# import pandas as pd
# def fasta_to_csv(filename):
#   f=open(filename,"r+")
#   st=""
#   ind=0
#   for i in f.readlines():
#       if ind != 0:
#           i=i.replace("\n","")
#           st+=i
#       ind+=1
#   df=pd.DataFrame([st])
#   df.columns=["seq"]
#   f.close()
#   return df



import pandas as pd
import time
import psutil
import argparse
import os

class Fasta2CSV:
    r"""Conversion of a FASTA file into a one-sequence CSV file.

    A FASTA file stores a biological sequence as a header line, which starts with ``>``, followed by lines of nucleotide
    or amino-acid symbols. The class joins the symbol lines into one string and writes it as a CSV file with the single
    column ``seq``, which the sequence miners of PAMI can read.

    Parameters
    ----------
    inputFile : str
        Name of the input FASTA file. Only its first line is skipped as a header, so the file should hold one record;
        the header lines of further records are joined into the sequence.
    outputFile : str
        Name of the output CSV file.

    See Also
    --------
    PAMI.extras.convert.CSV2Parquet.CSV2Parquet : Conversion of a text database into Parquet.

    Examples
    --------
    >>> from PAMI.extras.convert.fasta_to_csv import Fasta2CSV
    >>> _ = open("sequence.fasta", "w").write(">seq1 example\nACGT\nGGA\n")
    >>> converter = Fasta2CSV("sequence.fasta", "sequence.csv")
    >>> converter.convert()
    >>> print(open("sequence.csv").read(), end="")
    seq
    ACGTGGA

    From a terminal:

    .. code-block:: console

       $ python -m PAMI.extras.convert.fasta_to_csv input.fasta output.csv
    """

    def __init__(self, inputFile, outputFile):
        self.inputFile = inputFile
        self.outputFile = outputFile
        self.process = psutil.Process(os.getpid())

    def convert(self):
        """Read the FASTA file and write the sequence to the output CSV file.

        Returns
        -------
        None
        """
        df = self.fasta_to_csv(self.inputFile)
        df.to_csv(self.outputFile, index=False)

    def fasta_to_csv(self,filename):
        """Read a FASTA file into a data frame.

        Parameters
        ----------
        filename : str
            Name of the FASTA file; its first line is skipped.

        Returns
        -------
        pandas.DataFrame
            One row and the column ``seq``, holding the concatenation of the remaining lines without white space at their ends.
        """
        self.start_time = time.time()
        with open(filename, "r") as f:
            st = ""
            ind = 0
            for line in f:
                if ind != 0:
                    line = line.strip()
                    st += line
                ind += 1
        df = pd.DataFrame([st], columns=["seq"])

        self.end_time = time.time()
        return df

    def getMemoryUSS(self):
        """Return the current unique set size (USS) of the process.

        Returns
        -------
        int
            Memory in bytes used only by the process.
        """
        return self.process.memory_full_info().uss

    def getMemoryRSS(self):
        """Return the current resident set size (RSS) of the process.

        Returns
        -------
        int
            Memory in bytes of the process that is held in RAM.
        """
        return self.process.memory_info().rss

    def getRuntime(self):
        """Return the time taken to read the FASTA file.

        Returns
        -------
        float
            Wall-clock time in seconds.
        """
        return self.end_time - self.start_time

    def printStats(self):
        """Print the memory (USS and RSS, in MB) and the runtime of the conversion.

        Returns
        -------
        None
        """
        print(f"Memory used (USS): {self.getMemoryUSS() / (1024 * 1024):.2f} MB")
        print(f"Memory used (RSS): {self.getMemoryRSS() / (1024 * 1024):.2f} MB")
        print(f"Runtime: {self.getRuntime():.2f} seconds")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert FASTA file to CSV format.")
    parser.add_argument("inputFile", type=str, help="Path to the input FASTA file.")
    parser.add_argument("outputFile", type=str, help="Path to the output CSV file.")

    args = parser.parse_args()

    converter = Fasta2CSV(args.inputFile, args.outputFile)
    converter.convert()
    converter.printStats()
