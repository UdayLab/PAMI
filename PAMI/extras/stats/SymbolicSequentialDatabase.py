"""SymbolicSequentialDatabase: statistics of a symbolic sequence.

The statistics are computed by the class :class:`SymbolicSequentialDatabase`.
"""

from collections import Counter
from PAMI.extras.graph._style import PALETTE, figureStyle, finishFigure, integerTicks, plainText, styleAxes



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
        with open(self.filename, 'r', encoding='utf-8-sig') as f:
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

    def plotGraphs(self, *, oFile=None, show=True):
        """Plot the symbol frequencies as a bar chart, most frequent first.

        Raises
        ------
        RuntimeError
            If :meth:`run` has not been called.

        Parameters
        ----------
        oFile : str or None, default=None
            If given, the graph is also saved to this file; the extension selects the format, e.g. png, svg or pdf.
        show : bool, default=True
            If False, the graph is not shown but returned.

        Returns
        -------
        None, or matplotlib.figure.Figure if ``show`` is False
        """
        if not hasattr(self, 'symbolCounts'):
            raise RuntimeError("You must call run() before plotGraphs().")

        if not self.symbolCounts:
            print("No symbols found.")
            return
        symbols, counts = zip(*self.symbolCounts.most_common())

        with figureStyle() as plt:
            figure, axes = plt.subplots(figsize=(min(max(6, 0.35 * len(symbols)), 24), 4.5), layout="constrained")
            bars = axes.bar(range(len(symbols)), counts, width=0.7, color=PALETTE[0])
            if len(symbols) <= 12:
                axes.bar_label(bars, padding=2, fontsize=10)
            # a space would be an invisible label
            axes.set_xticks(range(len(symbols)), [plainText(repr(s) if s.isspace() else s) for s in symbols])
            axes.set_title("Symbol frequency distribution")
            axes.set_xlabel("Symbol")
            axes.set_ylabel("Frequency (number of occurrences)")
            integerTicks(axes.yaxis)
            styleAxes(axes)
            return finishFigure(figure, oFile, show)
