"""SymbolicSequentialDatabase: statistics of a symbolic sequence.

The statistics are computed by the class :class:`SymbolicSequentialDatabase`.
"""

import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt



class SymbolicSequentialDatabase:
    r"""Statistics of a symbolic sequence, such as a DNA or protein sequence.

    The class reads a text file, joins its lines into a single string and treats every character as a symbol. It reports
    the length of the sequence, the number of distinct symbols and the frequency of every symbol, and plots the symbol
    frequencies as a bar chart.

    Parameters
    ----------
    filename : str
        Name of the input text file. The line breaks are removed and every remaining character, including a space, is a
        symbol.

    Attributes
    ----------
    sequence : str
        The concatenated sequence; set by :meth:`run`.
    length : int
        The number of symbols of the sequence.
    symbolCounts : collections.Counter
        The frequency of every symbol.
    numUniqueSymbols : int
        The number of distinct symbols.

    See Also
    --------
    PAMI.extras.syntheticDataGenerator.symbolicSequenceDatabase : Generation of a symbolic sequence.

    Examples
    --------
    >>> from PAMI.extras.stats.SymbolicSequentialDatabase import SymbolicSequentialDatabase
    >>> _ = open("dna.txt", "w").write("ACGT\nAAC\n")
    >>> stats = SymbolicSequentialDatabase("dna.txt")
    >>> stats.run()
    >>> stats.printStats()
    Number of distinct symbols: 4
    Total Size of Sequence:  7
    Symbol Frequencies:
      'A': 3
      'C': 2
      'G': 1
      'T': 1

    The first line is the number of distinct symbols. The bar chart is drawn by

    >>> stats.plotGraphs()  # doctest: +SKIP
    """
    def __init__(self, filename):
        self.filename = filename
        self.sequence = ""

    def run(self):
        # Load file and concatenate all sequences into one string
        """Read the file and count the symbols; call it before the other methods.

        Returns
        -------
        None
        """
        with open(self.filename, 'r') as f:
            self.sequence = ''.join(f.read().splitlines())


        self.length = len(self.sequence)
        self.symbolCounts = Counter(self.sequence)
        self.numUniqueSymbols = len(self.symbolCounts)

    def printStats(self):
        """Print the number of distinct symbols, the sequence length and every symbol frequency.

        Returns
        -------
        None
        """
        print(f"Number of distinct symbols: {self.numUniqueSymbols}")
        print(f"Total Size of Sequence:  {self.length}")
        print("Symbol Frequencies:")
        for symbol, count in self.symbolCounts.items():
            print(f"  '{symbol}': {count}")

    def plotGraphs(self):
        """Plot the symbol frequencies as a bar chart, most frequent first.

        Raises
        ------
        RuntimeError
            If :meth:`run` has not been called.

        Returns
        -------
        None
        """
        if not hasattr(self, 'symbolCounts'):
            raise RuntimeError("You must call run() before plotGraphs().")

        if not self.symbolCounts:
            print("No symbols found.")
            return
        symbols, counts = zip(*sorted(self.symbolCounts.items(), key=lambda x: x[1], reverse=True))

        plt.figure(figsize=(12, 6))
        plt.bar(symbols, counts, width=0.6)
        plt.title("Symbol Frequency Distribution")
        plt.xlabel("Symbol")
        plt.ylabel("Frequency")
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()
