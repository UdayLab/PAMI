"""PositionMining: contiguous frequent pattern mining in DNA sequences.

The algorithm is implemented by the class :class:`PositionMining`.
"""

import pandas as pd
#import numpy as np
#import math
from PAMI.contiguousFrequentPattern.basic import abstract as _ab
from deprecated import deprecated
from PAMI import _databaseIO as _dbIO


class Node:
    """Node of a trie over 26 symbols; it is not used by :class:`PositionMining`."""
    def __init__(self,symbol,leaf=False):
        self._val=symbol
        self.children=[None for _ in range(26)]
        self.leaf=leaf
        self.freq={}
        self.count=1
        self.seq=""




from PAMI._candidatePatterns import CandidatePatternsMixin


class PositionMining(CandidatePatternsMixin):
    r"""Contiguous frequent pattern mining in DNA sequences with position lists.

    PositionMining discovers the contiguous frequent patterns of a set of DNA sequences, the substrings (over the
    alphabet A, C, G, T, or any other symbols) whose number of occurrences reaches a minimum support. Every pattern is stored with the
    set of its start positions in the concatenated sequences, and a pattern of length *k* + 1 is obtained by
    joining two patterns of length *k* that overlap in *k* - 1 symbols and intersecting their shifted position
    sets, so that the sequences are scanned only once. Unlike the sequential miners, a pattern must occur
    without gaps.

    Parameters
    ----------
    minsup : int
        Minimum support (minsup): the minimum number of start positions of a pattern, counted over all sequences. No
        proportion is accepted.
    datapath : str or os.PathLike
        Input file read by :func:`pandas.read_csv` (or by the reader of its extension): a table with a header row
        whose second column holds one DNA sequence per row, e.g. the columns ``id,seq``. Every character of a
        sequence is a symbol.
    maxlength : int, default=20
        Maximum length of a pattern.
    timeout : float or None, default=2700
        Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
        environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
    memoryLimitMB : float or None, default=None
        Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

    See Also
    --------
    PAMI.sequentialPattern.basic.PrefixSpan.PrefixSpan : Sequential patterns with gaps.

    Notes
    -----
    Let :math:`S = \{s_1, \ldots, s_n\}` be a set of strings over an alphabet :math:`\Sigma`, such as
    :math:`\{A, C, G, T\}`. A pattern
    :math:`p \in \Sigma^+` occurs at position :math:`j` of :math:`s_i` if :math:`s_i[j..j+|p|-1] = p`. The positions of
    all sequences are numbered consecutively, with one unused position between two sequences so that no occurrence
    crosses a sequence boundary. The support of :math:`p` is its number of occurrences (start positions), and :math:`p`
    is a contiguous frequent pattern if its support is at least minsup and :math:`|p| \leq maxlength`.

    The position set of every symbol is computed in one scan. Two frequent patterns :math:`u` and :math:`v` of length
    :math:`k` with :math:`u[2..k] = v[1..k-1]` are joined into :math:`u \cdot v[k]`, whose position set is
    :math:`P(u) \cap \{j - 1 : j \in P(v)\}`; the join is kept if this set has at least minsup positions. A pattern may
    be joined with itself, so that ``AA`` is the join of ``A`` with ``A``. The patterns that the search generated before their exact count, including those that failed, are returned by :meth:`getCandidatePatterns`.

    Two occurrences of a pattern in one sequence count twice. The keys of :meth:`getPatterns` are the patterns (str),
    and the values their supports (int).

    The program was written by Shiridi Kumar under the supervision of Professor Rage Uday Kiran.

    References
    ----------
    No publication is cited for this implementation.

    Examples
    --------
    >>> _ = open("dna.csv", "w").write("id,seq\n1,ACGTA\n2,CGTAA\n3,ACGAC\n")
    >>> from PAMI.contiguousFrequentPattern.basic.PositionMining import PositionMining
    >>> miner = PositionMining(minsup=2, datapath="dna.csv")
    >>> miner.mine()
    Contiguous frequent patterns were generated successfully using PositionMining algorithm
    >>> for pattern, support in sorted(miner.getPatterns().items()):
    ...     print(pattern, support)
    A 6
    AC 3
    ACG 2
    C 4
    CG 3
    CGT 2
    CGTA 2
    G 3
    GT 2
    GTA 2
    T 2
    TA 2
    >>> sorted(miner.getPattern_positions("CGT"))
    [1, 6]
    >>> miner.getPatternsAsDataFrame().shape
    (12, 2)

    A pattern can repeat a symbol: ``AA`` occurs at the start of both sequences below.

    >>> _ = open("dna2.csv", "w").write("id,seq\n1,AAC\n2,AAG\n")
    >>> miner = PositionMining(minsup=2, datapath="dna2.csv")
    >>> miner.mine()
    Contiguous frequent patterns were generated successfully using PositionMining algorithm
    >>> sorted(miner.getPatterns().items())
    [('A', 4), ('AA', 2)]
    """

    def __init__(self,minsup,datapath,maxlength=20):
        self.min_sup=minsup
        self.datapath=datapath
        self.maxlength=maxlength
        self.seq_prefixes = None
        self.data = None
        self.symbol_freq = None
        self.total_length = None
        self._startTime = None
        self._endTime = None
        self._memoryUSS = float()
        self._memoryRSS = float()
        self.table = None
        self.current_candidate = None
        self.frequentPatterns = None
    

    def readData(self):
        """Read the input table into :attr:`data`, one row per sequence."""
        df=_dbIO.readDataFrame(self.datapath)
        vals=df.values
        self.seq_prefixes = {}
        # prev=0
        # self.seq_prefixes[vals[0][0]]=len(vals[0])
        # for i in range(1,len(vals)):
        #     self.seq_prefixes[vals[i]]
        self.data=vals
        # print(self.data)

    def getfreqs(self):
        """
        Initial scan of database where frequent length one candidate will be mined
        """
        self.symbol_freq={}
        self.total_length=0
        curr_pos=0
        for i in range(len(self.data)):
            seq=str(self.data[i][1])
            for j in range(len(seq)):
                self.symbol_freq.setdefault(seq[j], set()).add(curr_pos)
                curr_pos+=1
            curr_pos+=1
            self.total_length+=len(seq)

        self._recordCandidates(self.symbol_freq)
        temp={}
        for i in self.symbol_freq:
            if len(self.symbol_freq[i])>=self.min_sup:
                temp.update({i:self.symbol_freq[i]})
        self.symbol_freq=temp

    
    

    def getPatterns(self):
        """Return the contiguous frequent patterns found by the last call of :meth:`mine`.

        Returns
        -------
        dict
            Maps each pattern (str, the pattern) to the support of the pattern (int).
        """

        return self.frequentPatterns


    def getPatternsAsDataFrame(self):
        """Return the contiguous frequent patterns as a data frame, one row per pattern.

        Returns
        -------
        pandas.DataFrame
            Columns ``Patterns`` (the pattern) and ``Support``:

            * ``Support`` (int) -- number of start positions of the pattern
        """

        #dataFrame = {}
        #data = []
        seqs=[]
        sup=[]
        for i in self.frequentPatterns:
            seqs.append(i)
            sup.append(self.frequentPatterns[i])


        dataFrame =pd.DataFrame()
        dataFrame["Patterns"]=seqs
        dataFrame["Support"]=sup
        return dataFrame


    def save(self, outFile, fileFormat="csv"):
        """Write the contiguous frequent patterns to a file.

        Parameters
        ----------
        outFile : str or os.PathLike
            Name of the output file.
        fileFormat : str, default='csv'
            Format of the output file: ``'csv'``, ``'tsv'``, ``'txt'``, ``'parquet'``, ``'feather'``, ``'json'``, ``'jsonl'`` or ``'xlsx'``.
        """
        if not _dbIO.isTextFormat(fileFormat):
            _dbIO.saveDataFrame(self.getPatternsAsDataFrame(), outFile, fileFormat)
            return
        df=self.getPatternsAsDataFrame()
        df.to_csv(outFile)


        
    def get_Klength_patterns(self,k):
        """
        Get frequent patterns of klength

        :param k : length of the pattern
        :type k: dictionary of frequent patterns
        """

        dic={i:len(self.table[k][i]) for i in self.table[k]}
        return dic
    


    def getPattern_positions(self,pattern):
        """Return the start positions of a frequent pattern found by :meth:`mine`.

        Parameters
        ----------
        pattern : str
            A frequent pattern of length at most ``maxlength``.

        Returns
        -------
        set of int
            The start positions of the pattern in the concatenated sequences.
        """
        length=len(pattern)
        positions=self.table[length][pattern]
        return positions

    def getMemoryUSS(self):
        """Return the unique set size (USS) memory of the process after the last mining run.

        Returns
        -------
        float
            Memory in bytes that is private to the process.
        """

        return self._memoryUSS

    def getMemoryRSS(self):
        """Return the resident set size (RSS) memory of the process after the last mining run.

        Returns
        -------
        float
            Resident memory in bytes, including shared libraries.
        """
        return self._memoryRSS

    def getRuntime(self):
        """Return the wall-clock time of the last mining run.

        Returns
        -------
        float
            Runtime in seconds.
        """
        return self._endTime-self._startTime
    
    def printResults(self):
        """Print the number of contiguous frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
        print("Total number of High Utility Frequent Patterns:", len(self.getPatterns()))
        print("Total Memory in USS:", self.getMemoryUSS())
        print("Total Memory in RSS", self.getMemoryRSS())
        print("Total ExecutionTime in seconds:", self.getRuntime())


    def join(self,db,length):
        """
        Generating l+1 frequent patterns using two l length frequent patterns

        :param db:current l length frequent patterns table consisting of their positions
        :type db: HashTable
        :param length:current length of the frequent candidates generated
        :type length: positive integer
        """
        # a pattern may be joined with itself, e.g. A with A into AA, or AA with AA into AAA
        for seq1 in db:
            for seq2 in db:
                if length == 1 or seq1[1:] == seq2[:-1]:
                    word = seq1 + seq2[-1]
                    self._recordCandidate(word)
                    minus_1 = {i - 1 for i in db[seq2]}
                    positions = db[seq1].intersection(minus_1)
                    if len(positions) >= self.min_sup:
                        self.table[length + 1].update({word: positions})

    def mineNext_candidates(self):
        """
        Mining frequent patterns along with their positions from length 1 frequent candidates
        """
        while self.current_candidate<self.maxlength:
            curr=self.table[self.current_candidate]
            self.join(curr,self.current_candidate)
            self.current_candidate+=1

    @deprecated("It is recommended to use 'mine()' instead of 'startMine()' for mining process. Starting from January 2025, 'startMine()' will be completely terminated.")
    def startMine(self):
        """Mine the complete set of contiguous frequent patterns.

        .. deprecated:: 2024.1
            Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
        """
        # pass
        self._resetCandidatePatterns()
        self.mine()

    def mine(self):
        """Mine the complete set of contiguous frequent patterns from the input database.

        The results replace those of any earlier call and are read with :meth:`getPatterns`,
        :meth:`getPatternsAsDataFrame` or :meth:`save`.


        Raises
        ------
        TimeoutError
            If mining runs longer than ``timeout`` seconds.
        MemoryError
            If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
        """
        # pass
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self.table = {i: {} for i in range(1, self.maxlength + 1)}
        self.readData()

        self.getfreqs()
        temp = self.symbol_freq
        self.table.update({1: temp})
        self.current_candidate = 1
        self.mineNext_candidates()
        self.frequentPatterns = {}
        for length in self.table:
            temp = self.table[length]
            for pattern in temp:
                self.frequentPatterns.update({pattern: len(temp[pattern])})

        print("Contiguous frequent patterns were generated successfully using PositionMining algorithm")
        process = _ab._psutil.Process(_ab._os.getpid())
        self._endTime = _ab._time.time()
        self._memoryUSS = float()
        self._memoryRSS = float()
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss