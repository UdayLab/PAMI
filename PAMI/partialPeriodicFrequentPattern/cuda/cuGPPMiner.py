"""cuGPPMiner: partial periodic-frequent pattern mining in temporal databases on a GPU.

The algorithm is implemented by the class :class:`cuGPPMiner`.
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
    Copyright (C)  2021 Rage Uday Kiran

"""

from abc import ABC

# import abstract as _ab

from PAMI.partialPeriodicFrequentPattern.basic.abstract import *
import cupy as cp
import numpy as np
import pandas as pd
from deprecated import deprecated

from PAMI._candidatePatterns import CandidatePatternsMixin
from PAMI import _databaseIO as _dbIO
from PAMI import _transactionBits as _tb
from PAMI._aprioriJoin import aprioriJoin as _aprioriJoin
from PAMI._parameterNames import deprecatedMethod as _deprecatedMethod


class cuGPPMiner(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
  r"""Partial periodic-frequent pattern mining on a GPU with the gPPMiner algorithm.

  cuGPPMiner discovers partial periodic-frequent patterns of the model of [1]_ in a temporal database on an NVIDIA
  GPU. The transactions of every item are stored as a bit vector, one bit per transaction in the order of
  timestamps, and a CUDA kernel computes, for a whole level of candidates at once, the bitwise AND of the vectors
  of their items, their support and their number of interesting periods, reading the timestamps of the
  transactions from an array. Candidates are generated level by level, as in
  Apriori, by joining two patterns that share all but their last item.

  Parameters
  ----------
  iFile : str or pandas.DataFrame
      Input temporal database: the name or URL of a file, or a data frame with the columns ``TS`` (the old name
      ``timeStamps`` is accepted) and ``Transactions``. In a text file every line is one transaction, ``timestamp<sep>item<sep>item...``, with a
      non-negative integer timestamp; the lines need not be sorted, and several lines may share a timestamp. The
      format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is
      detected from its extension; any other extension is read as text.
  minSup : int, float or str
      Minimum support (minSup), a number of transactions. An int is used as it is, and a float is multiplied by the
      number of transactions (lines) of the database. A str is read as a float if it contains a decimal point and
      as an int otherwise.
  maxPer : int, float or str
      Maximum period (maxPer), in units of the timestamps; the same conversion as minSup applies (a float is
      multiplied by the number of transactions, not by the largest timestamp).
  minPR : float or str
      Minimum periodic-ratio (minPR), in [0, 1]; it is converted with ``float``.
  sep : str, default='\t'
      Separator of the timestamp and the items in a line of a text file.
  timeout : float or None, default=2700
      Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
      environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
  memoryLimitMB : float or None, default=None
      Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.
  keepCandidates : bool or None, default=None
      True keeps the candidates tested by :meth:`mine`, so that :meth:`getCandidatePatterns` can return them,
      and False does not keep them; None, the default, takes the class attribute ``keepCandidates``, which is
      False. Their number, :meth:`getNumberOfCandidates`, is counted in either case.

  Attributes
  ----------
  timeout : float or None
      Time limit of one call of :meth:`mine`, in seconds; None means no limit.
  memoryLimitMB : float or None
      Limit of the resident memory of the process during :meth:`mine`, in mebibytes; None means no limit.
  keepCandidates : bool
      Whether :meth:`getCandidatePatterns` keeps the candidates tested by :meth:`mine` (see
      :meth:`getNumberOfCandidates`).
  arraySize : int
      Number of 32-bit words of the bit vector of every item, :math:`\lceil |TDB| / 32 \rceil` (one bit per
      transaction, at least one word); set by :meth:`mine`.
  supportAndPeriod : cupy.RawKernel
      The CUDA kernel that computes the support and the number of interesting periods of a level of candidates.

  Validity constraints
  --------------------
  .. important::

     Check these constraints before calling ``mine()``, with
     ``PAMI.constraints.check("PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner.cuGPPMiner", ...)``, which
     raises :class:`PAMI.constraints.InvalidParameterError`. The constructor rejects only a parameter named
     ``min...`` or ``max...`` that is 0, negative, not a number or a ratio above 1
     (:class:`PAMI.InvalidThresholdError`); every other threshold, such as ``k`` or ``numRegions``, and any other
     value outside these constraints can make the result empty or wrong without an error. PAMI.agent and
     PAMI.assistant check them before every run.

     - ``iFile``: the name of an existing file, a URL, or a pandas DataFrame, in the format described under
       Parameters; every line starts with an int timestamp, and the timestamps should not decrease from one line to
       the next.
     - ``minSup``: an int of at least 1 (a count) or a float in (0, 1] (a proportion); a str is read as a number.
     - ``maxPer``: an int of at least 1, in the unit of the timestamps, or a float in (0, 1] (a proportion of the
       number of transactions); a str is read as a number.
     - ``minPR``: a number in (0, 1].
     - ``sep``: a non-empty str that does not occur inside an item.
     - ``timeout``: None (no limit) or a number greater than 0 (seconds).
     - ``memoryLimitMB``: None (no limit) or a number greater than 0 (MB).
     - ``keepCandidates``: True, False or None (None, the default, takes the default of the class).

  See Also
  --------
  GPFgrowth : Pattern growth on the CPU.
  GPPF_DFS : Depth-first search on the CPU.

  Notes
  -----
  Let :math:`I` be a set of items. A temporal database :math:`TDB` is a list of transactions
  :math:`t_k = (ts_k, Y_k)`, where :math:`ts_k` is an integer timestamp and :math:`Y_k \subseteq I`; several
  transactions may share a timestamp. The ts-list :math:`TS^X = (ts^X_1, \ldots, ts^X_m)` of a pattern
  :math:`X \subseteq I` is the list of the timestamps of the transactions that contain :math:`X`, in increasing
  order and with repetition, and the support of :math:`X` is :math:`sup(X) = m`.

  The periods of :math:`X` are :math:`per_1 = ts^X_1 - ts_{initial}`, :math:`per_k = ts^X_k - ts^X_{k-1}` for
  :math:`1 < k \leq m`, and :math:`per_{m+1} = ts_{final} - ts^X_m`, where :math:`ts_{initial} = 0` and
  :math:`ts_{final}` is the largest timestamp of the database; two transactions with the same timestamp give a
  period of 0. A period is interesting if it is at most the user-specified maximum period :math:`maxPer`, and
  :math:`IP^X` is the set of the interesting periods of :math:`X`. Since :math:`X` has :math:`sup(X) + 1` periods,
  its periodic-ratio :math:`PR(X) = |IP^X| / (sup(X) + 1)` lies in [0, 1]. :math:`X` is a partial
  periodic-frequent pattern if :math:`sup(X) \geq minSup` and :math:`PR(X) \geq minPR`. Support is anti-monotone,
  whereas the periodic-ratio is not, so that a pattern whose periodic-ratio fails minPR may still have supersets
  that satisfy it.

  The running example of the temporal families is the five transactions of the frequent-pattern miners with the
  timestamps 1, 2, 3, 5 and 6, so that timestamp 4 is empty. For example, butter occurs at the timestamps 2, 3 and
  6, whose periods are 2, 1, 3 and 0; with maxPer = 2 three of the four periods are interesting, so that
  :math:`PR(butter) = 3/4 = 0.75`.

  The program needs an NVIDIA GPU with CUDA and the package ``cupy``. The transactions are ordered by timestamp,
  stably, and bit :math:`31 - r \bmod 32` of word :math:`\lfloor r / 32 \rfloor` of the vector of an item is set if
  the item occurs in the :math:`r`-th transaction of that order. The bitwise AND of the vectors of the items of a
  pattern therefore marks exactly the transactions that contain the pattern, so that the support counts
  transactions, with repetition, and two transactions with one timestamp give a period of 0, as the definition
  above and :class:`GPFgrowth` require. ``Mine`` is a deprecated alias of :meth:`mine`.

  How it works
  ------------
  cuGPPMiner is a level-wise (Apriori-like) search in which the support and the number of interesting periods of
  all the candidates of one level are computed in parallel on the GPU, one CUDA thread per candidate, from the bit
  vectors of their items. The algorithm has the following steps.

  1. *Bit vectors of the items.* One scan orders the transactions by timestamp (stably) and collects, for every
     item, the positions of its transactions in that order; every item is a candidate. The items are sorted in
     descending order of support (stably, so that ties keep their order of first occurrence); an item with
     :math:`sup \geq minSup`, counted over its transactions, receives the next integer code and a bit vector of
     ``arraySize`` 32-bit words in which bit :math:`r` (the most significant bit of a word first) is set if the item
     occurs in the :math:`r`-th transaction. Its periods, from :math:`ts_{initial} = 0` to :math:`ts_{final}`, are
     counted on the CPU, and it is output if :math:`PR \geq minPR`. The ordered timestamps are copied to the GPU
     once.
  2. *Candidate generation.* The patterns of a level, as lists of codes, are joined in pairs that share all but
     their last code (the join step of Apriori), and a union is discarded before it is counted unless every subset
     with one code less is a pattern of the level, that is, reaches minSup (the prune step); the remaining unions
     are the candidates of the next level.
  3. *Evaluation on the GPU.* For every candidate, a thread forms the bitwise AND of the bit vectors of its items
     word by word, adds its popcount to the support, and visits the set bits in ascending order; the period of a
     set bit is the difference between the timestamp of its transaction and that of the previous set bit
     (timestamp 0 for the first one), the final period runs to :math:`ts_{final}`, and the periods of at most
     maxPer are counted (the interesting periods).
  4. *Pruning.* A candidate with :math:`sup \geq minSup` is kept for the next level, and it is output if, in
     addition, :math:`PR = |IP| / (sup + 1) \geq minPR`. Since support is anti-monotone, a candidate with
     :math:`sup < minSup` has no frequent superset and is discarded. The periodic-ratio is not anti-monotone and
     does not prune, so that the prune step of step 2 tests the support only; it loses no pattern, since a union
     with a subset below minSup is below minSup.
  5. *Termination.* The search stops when a level yields no candidate. The patterns are returned by
     :meth:`getPatterns` with their items joined by a tab, in the order of the codes.

  *Invariant.* Every pattern of a level is a sorted list of codes whose support is at least minSup, so that every
  candidate of the next level is generated exactly once, from its two subsets that omit one of its last two codes.

  *Running example* (the database of the Examples, minSup = 3, maxPer = 2, minPR = 0.75; the numbers were obtained
  by compiling the CUDA C source of the kernel with g++ and running it on the CPU, and they agree with
  :class:`GPFgrowth` and :class:`GPPF_DFS`). The five transactions, with the timestamps 1, 2, 3, 5 and 6, take the
  bit positions 0 to 4 of one word. bread, milk and butter receive the codes 0, 1 and 2, with
  the supports 5, 4 and 3 and the periodic-ratios 1.0, 0.8 and 0.75, whereas jam (support 1) is removed. The second
  level has the candidates (bread, milk), support 4 and :math:`PR = 0.8`; (bread, butter), support 3 and
  :math:`PR = 0.75`; and (milk, butter), support 2, which is discarded. The join of (bread, milk) and (bread, butter)
  gives (bread, milk, butter), which fails the prune step, since its subset (milk, butter) is below minSup, and is
  discarded without being counted, so that the search stops; the four items and the three candidates of the second
  level give :meth:`getNumberOfCandidates` = 7, and five patterns are found.

  References
  ----------
  .. [1] R. U. Kiran, J. N. Venkatesh, M. Toyoda, M. Kitsuregawa and P. K. Reddy, "Discovering partial
     periodic-frequent patterns in a transactional database," *Journal of Systems and Software*, vol. 125, pp.
     170-182, 2017. https://doi.org/10.1016/j.jss.2016.11.035

  Examples
  --------
  >>> _ = open("temporalDB.txt", "w").write(
  ...     "1\tbread\tmilk\n2\tbread\tbutter\tmilk\n3\tbread\tbutter\n"
  ...     "5\tbread\tmilk\tjam\n6\tbread\tbutter\tmilk\n")
  >>> from PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner import cuGPPMiner  # doctest: +SKIP
  >>> miner = cuGPPMiner("temporalDB.txt", minSup=3, maxPer=2, minPR=0.75)  # doctest: +SKIP
  >>> miner.mine()  # doctest: +SKIP
  Partial periodic-frequent patterns were generated successfully using the gPPMiner algorithm
  >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):  # doctest: +SKIP
  ...     print(pattern.split("\t"), support, ratio)
  ['bread'] 5 1.0
  ['bread', 'butter'] 3 0.75
  ['bread', 'milk'] 4 0.8
  ['butter'] 3 0.75
  ['milk'] 4 0.8

  From a terminal, the program reads ``inputFile``, mines it with ``minSup``, ``maxPer`` and ``minPR`` and writes
  the patterns to ``outputFile``; the optional ``sep`` is the separator of a line:

  .. code-block:: console

     $ python -m PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner inputFile outputFile minSup maxPer minPR [sep]
  """
  __path = ' '
  _partialPeriodicPatterns__iFile = ' '
  _partialPeriodicPatterns__oFile = ' '
  _partialPeriodicPatterns__sep = str()
  _partialPeriodicPatterns__minSup = str()
  _partialPeriodicPatterns__maxPer = str()
  _partialPeriodicPatterns__minPR = str()
  __last = 0
  __lno = 0
  __runTime = float()
  _partialPeriodicPatterns__memoryUSS = float()
  _partialPeriodicPatterns__memoryRSS = float()
  _partialPeriodicPatterns__startTime = float()
  _partialPeriodicPatterns__endTime = float()
  _memoryRSS = float()
  _memoryUSS = float()

  supportAndPeriod = cp.RawKernel('''

    #define uint32_t unsigned int

    extern "C" __global__
    void supportAndPeriod(
        uint32_t *bitValues, uint32_t arraySize,
        uint32_t *candidates, uint32_t numberOfKeys, uint32_t keySize,
        uint32_t *period, uint32_t *support,
        uint32_t maxPeriod, uint32_t maxTimeStamp,
        uint32_t *timeStamps
        )
    {
        // bit 31 - r % 32 of word r / 32 stands for the r-th transaction in the order of timestamps, and
        // timeStamps[r] is its timestamp; the AND of the vectors of the items of a candidate marks exactly the
        // transactions that contain the candidate
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t supportCount = 0;
        uint32_t periodicCount = 0;     // number of periods of at most maxPeriod
        uint32_t previous = 0;          // the first period starts at timestamp 0

        for (uint32_t i = 0; i < arraySize; i++)
        {
            uint32_t intersection = 0xFFFFFFFF;
            for (uint32_t j = tid * keySize; j < (tid + 1) * keySize; j++)
            {
                intersection = intersection & bitValues[candidates[j] * arraySize + i];
            }
            if (intersection == 0) continue;
            supportCount += __popc(intersection);
            for (uint32_t b = 0; b < 32; b++)
            {
                if ((intersection >> (31 - b)) & 1u)
                {
                    // two transactions with one timestamp give a period of 0
                    uint32_t ts = timeStamps[i * 32 + b];
                    if (ts - previous <= maxPeriod) periodicCount++;
                    previous = ts;
                }
            }
        }
        // the last period runs to the largest timestamp of the database
        if (maxTimeStamp - previous <= maxPeriod) periodicCount++;
        support[tid] = supportCount;
        period[tid] = periodicCount;
    }

    ''', 'supportAndPeriod')

  def __init__(self, iFile, minSup, maxPer, minPR, sep='\t'):
      self.__tidlist = {}
      self.__mapSupport = {}
      self.__Database = []
      super().__init__(iFile, minSup, maxPer, minPR, sep)

  def __convert(self, value):
        """
        To convert the given user specified value

        :param value: user specified value
        :return: converted value
        """
        if type(value) is int:
            value = int(value)
        if type(value) is float:
            value = (self._dbSize * value)
        if type(value) is str:
            if '.' in value:
                value = float(value)
                value = (self._dbSize * value)
            else:
                value = int(value)
        return value

  def getMemoryUSS(self):
      """Return the unique set size (USS) memory of the process after the last mining run.

      Returns
      -------
      float
          Memory in bytes that is private to the process.
      """

      return self._partialPeriodicPatterns__memoryUSS

  def getMemoryRSS(self):
      """Return the resident set size (RSS) memory of the process after the last mining run.

      Returns
      -------
      float
          Resident memory in bytes, including shared libraries.
      """

      return self._partialPeriodicPatterns__memoryRSS

  def getRuntime(self):
      """Return the wall-clock time of the last mining run.

      Returns
      -------
      float
          Runtime in seconds.
      """

      return self.__runTime

  def getPatternsAsDataFrame(self):
      """Return the partial periodic-frequent patterns as a data frame, one row per pattern.

      Returns
      -------
      pandas.DataFrame
          Columns ``Patterns`` (the items of the pattern joined by a tab) and ``Support``, ``Periodic Ratio``:

          * ``Support`` (int) -- number of timestamps that contain the pattern
          * ``Periodic Ratio`` (float) -- periodic-ratio of the pattern
      """

      dataframe = {}
      data = []
      for a, b in self._partialPeriodicPatterns__finalPatterns.items():
          data.append([a, b[0], b[1]])
      dataframe = pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodic Ratio'])
      return dataframe

  def save(self, outFile, fileFormat="csv"):
      """Write the partial periodic-frequent patterns to a file.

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
      self._partialPeriodicPatterns__oFile = outFile
      with open(self._partialPeriodicPatterns__oFile, 'w') as writer:
          for x, y in self._partialPeriodicPatterns__finalPatterns.items():
              writer.write(f'{x}:{y[0]}:{y[1]}\n')

  def getPatterns(self):
      """Return the partial periodic-frequent patterns found by the last call of :meth:`mine`.

      Returns
      -------
      dict
          Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodic-ratio]`` of the pattern (list of int and float).
      """
      return self._partialPeriodicPatterns__finalPatterns

  def printResults(self):
      """Print the number of partial periodic-frequent patterns, the memory (USS and RSS) and the runtime of the last mining run."""
      print("Total number of Partial Periodic Frequent Patterns:", len(self.getPatterns()))
      print("Total Memory in USS:", self.getMemoryUSS())
      print("Total Memory in RSS", self.getMemoryRSS())
      print("Total ExecutionTime in seconds:", self.getRuntime())

  def __creatingItemSets(self):
        """
        Storing the complete transactions of the database/input file in a database variable
        """
        self.__Database = []
        self.__lno = 0
        if isinstance(self._partialPeriodicPatterns__iFile, pd.DataFrame):
            # a frame is read like a file; the old column name timeStamps is accepted for TS
            frame = self._partialPeriodicPatterns__iFile
            if 'timeStamps' in frame.columns and 'TS' not in frame.columns:
                frame = frame.rename(columns={'timeStamps': 'TS'})
            if 'Patterns' in frame.columns and 'Transactions' not in frame.columns:
                frame = frame.rename(columns={'Patterns': 'Transactions'})
            _dbIO.checkColumns(frame, 'cuGPPMiner', 'temporal', cells=True)
            with _dbIO.openDatabase(frame, self._partialPeriodicPatterns__sep) as f:
                for line in f:
                    if not line.strip():
                        continue
                    self.__lno += 1
                    temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)

        if isinstance(self._partialPeriodicPatterns__iFile, str):
            if validators.url(self._partialPeriodicPatterns__iFile):
                data = _dbIO.openUrl(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep)
                for line in data:
                    if not line.strip():
                        continue
                    self.__lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep) as f:
                        for line in f:
                            if not line.strip():
                                continue
                            self.__lno += 1
                            temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                            temp = [x for x in temp if x]
                            self.__Database.append(temp)
                except FileNotFoundError as error:
                    raise FileNotFoundError(f"File Not Found: {error.filename or error}") from error

        # a float threshold is a proportion of the number of transactions (lines), as in GPFgrowth
        self._dbSize = len(self.__Database)
        self._partialPeriodicPatterns__minSup = self.__convert(self._minSupInput)
        self._partialPeriodicPatterns__maxPer = self.__convert(self._maxPerInput)
        self._partialPeriodicPatterns__minPR = float(self._minPRInput)

        # one bit per transaction, in the order of timestamps: transactions with one timestamp stay distinct, and
        # the support counts transactions, as in GPFgrowth
        timeStamps, ArraysAndItems, maxTID = _tb.orderTransactions(self.__Database)

        # the items in decreasing order of support (stable, so that ties keep their first occurrence)
        ArraysAndItems = dict(sorted(ArraysAndItems.items(), key = lambda item: len(item[1]), reverse = True))

        self._maxTS = maxTID

        newArraysAndItems = {}

        arraySize = _tb.numberOfWords(len(self.__Database), 32)
        self.arraySize = arraySize
        self._timeStamps = cp.array(_tb.timestampArray(timeStamps, 32), dtype=np.uint32)

        self._rename = {}
        number = 0

        self._recordCandidates((item,) for item in ArraysAndItems)
        for k, rows in ArraysAndItems.items():
          # the timestamps of the transactions of the item, in ascending order and with repetitions
          v = [timeStamps[r] for r in rows]
          if len(v) >= self._partialPeriodicPatterns__minSup:
            # the periods run from 0 to the first timestamp and from the last one to the largest timestamp
            nv = cp.array([0] + v + [maxTID], dtype=np.int64)
            differences = cp.diff(nv)
            perSup = int(cp.count_nonzero(differences <= self._partialPeriodicPatterns__maxPer).get())
            newArraysAndItems[tuple([number])] = _tb.packRows(rows, arraySize, 32)
            self._rename[number] = str(k)
            number += 1
            ratio = perSup / (len(v) + 1)
            if ratio >= self._partialPeriodicPatterns__minPR:
                self._partialPeriodicPatterns__finalPatterns[k] = [len(v), ratio]

        return newArraysAndItems

  @deprecated("It is recommended to use mine() instead of startMine() for mining process")
  def startMine(self):
    """Mine the complete set of partial periodic-frequent patterns.

    .. deprecated:: 2024.1
        Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
    """
    self._resetCandidatePatterns()
    self.mine()

  def mine(self):
    """Mine the partial periodic-frequent patterns from the input database on the GPU.

    Each level of candidates is evaluated by one call of the CUDA kernel. The results replace those of any earlier
    call. ``Mine`` is kept as an alias of this method.

    Raises
    ------
    TimeoutError
        If mining runs longer than ``timeout`` seconds.
    MemoryError
        If the resident memory of the process exceeds ``memoryLimitMB`` mebibytes.
    """
    self._resetCandidatePatterns()
    self.__path = self._partialPeriodicPatterns__iFile
    self._partialPeriodicPatterns__startTime = time.time()
    self._partialPeriodicPatterns__finalPatterns = {}
    # convert from the user's inputs, so that a second mine() gives the same result
    if not hasattr(self, '_minSupInput'):
        self._minSupInput = self._partialPeriodicPatterns__minSup
        self._maxPerInput = self._partialPeriodicPatterns__maxPer
        self._minPRInput = self._partialPeriodicPatterns__minPR

    ArraysAndItems = self.__creatingItemSets()

    # for k,v in a.items():
    #   print(k,':',v)

    candidates = list(ArraysAndItems.keys())
    candidates = [list(i) for i in candidates]
    values = list(ArraysAndItems.values())
    values = cp.array(values)

    while len(candidates) > 0:
      # the join and prune steps of Apriori: two patterns of the level that share all items but the last are joined,
      # and a union with a subset that is not a pattern of the level is discarded before it is counted
      # (a pattern of the level is one that reaches minSup, and the support is anti-monotone)
      newKeys = [list(union) for _, _, union in _aprioriJoin([tuple(int(x) for x in c) for c in candidates])]

      if len(newKeys) == 0:
          break

      # print(newKeys)

      self._recordCandidates(tuple(self._rename[x] for x in candidate) for candidate in newKeys)
      numberOfKeys = len(newKeys)
      keySize = len(newKeys[0])

      newKeys = cp.array(newKeys, dtype=cp.uint32)

      # newKeys = cp.flatten(newKeys)
      newKeys = cp.reshape(newKeys, (numberOfKeys * keySize,))

      period = cp.zeros(numberOfKeys, dtype=cp.uint32)
      support = cp.zeros(numberOfKeys, dtype=cp.uint32)

      # the scalar parameters of the kernel are uint32_t, whereas cupy passes a Python int as a 64-bit integer
      self.supportAndPeriod((numberOfKeys//32 + 1,), (32,),
                              (
                                  values, np.uint32(self.arraySize),
                                  newKeys, np.uint32(numberOfKeys), np.uint32(keySize),
                                  period, support,
                                  np.uint32(int(self._partialPeriodicPatterns__maxPer)), np.uint32(self._maxTS),
                                  self._timeStamps
                              )
      )

      newKeys = cp.reshape(newKeys, (numberOfKeys, keySize))
      newKeys = cp.asnumpy(newKeys)
      period = period.get()
      support = support.get()

      #satisfy = self._partialPeriodicPatterns__minPR * (self._partialPeriodicPatterns__minSup + 1)

      newCandidates = []
      for i in range(len(newKeys)):
        ratio = int(period[i]) / (int(support[i]) + 1)
        # a pattern must reach minSup as well as minPR
        if support[i] >= self._partialPeriodicPatterns__minSup:
          newCandidates.append(list(newKeys[i]))
          if ratio >= self._partialPeriodicPatterns__minPR:
            rename = "\t".join([self._rename[j] for j in newKeys[i]])
            self._partialPeriodicPatterns__finalPatterns[rename] = [int(support[i]), ratio]


      # for i in range(len(newKeys)):
      #     # print(newKeys[i], support[i], period[i])
      #     if period[i]/(self._partialPeriodicPatterns__minSup + 1) >= self._partialPeriodicPatterns__minPR and support[i] >= self._partialPeriodicPatterns__minSup:
      #         newCandidates.append(list(newKeys[i]))
      #         rename = [self._rename[j] for j in newKeys[i]]
      #         rename = "\t".join(rename)
      #         if period[i] / support[i] >= self._partialPeriodicPatterns__minPR:
      #           # print(rename, period[i]/support[i], support[i], period[i])
      #           self._partialPeriodicPatterns__finalPatterns[rename] = period[i]

      # print()

      # print(newCandidates)

      candidates = newCandidates

    self.__runTime = time.time() - self._partialPeriodicPatterns__startTime
    process = psutil.Process(os.getpid())

    self._partialPeriodicPatterns__memoryUSS = process.memory_full_info().uss
    self._partialPeriodicPatterns__memoryRSS = process.memory_info().rss
    print("Partial periodic-frequent patterns were generated successfully using the gPPMiner algorithm")

  Mine = _deprecatedMethod('mine', 'Mine')
if __name__ == "__main__":
    if len(sys.argv) in (6, 7):
        _ap = cuGPPMiner(sys.argv[1], *sys.argv[3:])
        _ap.mine()
        print("Total number of Partial Periodic Frequent Patterns:", len(_ap.getPatterns()))
        _ap.save(sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: python -m PAMI.partialPeriodicFrequentPattern.cuda.cuGPPMiner inputFile outputFile minSup maxPer minPR [sep]")
        sys.exit(1)
