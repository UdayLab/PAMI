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


class cuGPPMiner(CandidatePatternsMixin, partialPeriodicPatterns, ABC):
  r"""Partial periodic-frequent pattern mining on a GPU with the gPPMiner algorithm.

  cuGPPMiner discovers partial periodic-frequent patterns of the model of [1]_ in a temporal database on an NVIDIA
  GPU. The ts-list of every item is stored as a bit vector (bit *t* is set if the item occurs at timestamp *t*),
  and a CUDA kernel computes, for a whole level of candidates at once, the bitwise AND of the vectors of their
  items, their support and their number of interesting periods. Candidates are generated level by level, as in
  Apriori, by joining two patterns that share all but their last item.

  Parameters
  ----------
  iFile : str or pandas.DataFrame
      Input temporal database: the name or URL of a file, or a data frame with the columns ``timeStamps`` and
      ``Transactions``. In a text file every line is one transaction, ``timestamp<sep>item<sep>item...``, with a
      non-negative integer timestamp. Since the items are stored by timestamp in bit vectors, transactions that
      share a timestamp are merged. The format of a file (csv, tsv, txt, parquet, feather, json, jsonl or xlsx) is
      detected from its extension; any other extension is read as text.
  minSup : int or str
      Minimum support (minSup), a number of transactions. A str without a decimal point is read as an int. A float
      is meant to be a proportion of the largest timestamp, but its conversion fails (see Notes).
  maxPer : int or str
      Maximum period (maxPer), in units of the timestamps; the same conversion as minSup applies.
  minPR : float or str
      Minimum periodic-ratio (minPR), in [0, 1]; it is converted with ``float``.
  sep : str, default='\t'
      Separator of the timestamp and the items in a line of a text file.
  timeout : float or None, default=2700
      Maximum wall-clock time of one call of :meth:`mine`, in seconds; None disables the limit. When the
      environment variable ``PAMI_MINING_TIMEOUT`` is set, its value is the default.
  memoryLimitMB : float or None, default=None
      Maximum resident memory of the process during :meth:`mine`, in mebibytes; None disables the limit.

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

  The program needs an NVIDIA GPU with CUDA and the package ``cupy``. The entry point is :meth:`Mine`: the class
  has no method ``mine``, so that :meth:`startMine` and the command line, which call ``mine()``, raise an
  AttributeError. The thresholds are converted before the database is read, so that a float threshold raises an
  AttributeError; give them as int (or str without a decimal point). For items, the number of interesting periods
  is computed from the gaps between consecutive timestamps only, without the first and the last period, whereas
  the kernel counts both for longer patterns. The keys of :meth:`getPatterns` are tab-joined str, which
  :meth:`getPatternsAsDataFrame` and :meth:`save` treat as sequences of items, so that they split a pattern into
  its characters; :meth:`getMemoryUSS` and :meth:`getMemoryRSS` return 0.0 since the memory is stored in other
  attributes.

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
  >>> miner.Mine()  # doctest: +SKIP
  >>> for pattern, (support, ratio) in sorted(miner.getPatterns().items()):  # doctest: +SKIP
  ...     print(pattern.split("\t"), int(support), ratio)

  From a terminal the module calls ``mine()``, which does not exist (see Notes):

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
  __tidlist = {}
  __last = 0
  __lno = 0
  __mapSupport = {}
  _partialPeriodicPatterns__finalPatterns = {}
  __runTime = float()
  _partialPeriodicPatterns__memoryUSS = float()
  _partialPeriodicPatterns__memoryRSS = float()
  _partialPeriodicPatterns__startTime = float()
  _partialPeriodicPatterns__endTime = float()
  __Database = []
  _memoryRSS = float()
  _memoryUSS = float()

  supportAndPeriod = cp.RawKernel('''

    #define uint32_t unsigned int

    extern "C" __global__
    void supportAndPeriod(
        uint32_t *bitValues, uint32_t arraySize,
        uint32_t *candidates, uint32_t numberOfKeys, uint32_t keySize,
        uint32_t *period, uint32_t *support,
        uint32_t maxPeriod, uint32_t maxTimeStamp
        )
    {
        uint32_t tid = threadIdx.x + blockIdx.x * blockDim.x;
        if (tid >= numberOfKeys) return;

        uint32_t intersection = 0;

        uint32_t periodCount = 0;
        uint32_t traversed = 0;

        uint32_t bitRepr[32];
        uint32_t bitRepIndex = 31;



        for (uint32_t i = 0; i < arraySize; i++)
        {
            intersection = 0xFFFFFFFF;
            for (uint32_t j = tid * keySize; j < (tid + 1) * keySize; j++)
            {
                intersection = intersection & bitValues[candidates[j] * arraySize + i];
            }

            // reset bitRepr
            for (uint32_t j = 0; j < 32; j++)
            {
                bitRepr[j] = 0;
            }

            // convert intersection to bitRepr
            bitRepIndex = 31;
            while (intersection > 0)
            {
                bitRepr[bitRepIndex] = intersection % 2;
                intersection = intersection / 2;
                bitRepIndex--;
            }

            for (uint32_t j = 0; j < 32; j++)
            {
                periodCount++;
                traversed++;
                if (bitRepr[j] == 1)
                {
                  support[tid]++;

                  if (periodCount <= maxPeriod)
                  {
                    period[tid]++;
                  }

                  periodCount = 0;

                }
                if (traversed == maxTimeStamp + 1)
                {
                    if (periodCount <= maxPeriod)
                    {
                      period[tid]++;
                    }
                    return;
                }
            }
        }

    }

    ''', 'supportAndPeriod')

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
          Columns ``Patterns`` (the characters of the pattern key separated by spaces, see the class Notes) and ``Support``, ``Periodicity``:

          * ``Support`` (int) -- number of transactions that contain the pattern
          * ``Periodicity`` (float) -- periodic-ratio of the pattern (despite the column name)
      """

      dataframe = {}
      data = []
      for a, b in self._partialPeriodicPatterns__finalPatterns.items():
          if len(a) == 1:
              pattern = f'{a[0]}'
          else:
              pattern = f'{a[0]}'
              for item in a[1:]:
                  pattern = pattern + f' {item}'
          data.append([pattern, b[0], b[1]])
      dataframe = pd.DataFrame(data, columns=['Patterns', 'Support', 'Periodicity'])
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
      writer = open(self._partialPeriodicPatterns__oFile, 'w+')
      for x, y in self._partialPeriodicPatterns__finalPatterns.items():
          if len(x) == 1:
              writer.write(f'{x[0]}:{y[0]}:{y[1]}\n')
          else:
              writer.write(f'{x[0]}')
              for item in x[1:]:
                  writer.write(f'\t{item}')
              writer.write(f':{y[0]}:{y[1]}\n')
          # s1 = str(x) + ":" + str(y)
          # writer.write("%s \n" % s1)

  def getPatterns(self):
      """Return the partial periodic-frequent patterns found by the last call of :meth:`mine`.

      Returns
      -------
      dict
          Maps each pattern (str, the items of the pattern joined by a tab) to the list ``[support, periodic-ratio]`` of the pattern (the support of a longer pattern is a numpy.uint32) (list).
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
        if isinstance(self._partialPeriodicPatterns__iFile, pd.DataFrame):
            timeStamp, data = [], []
            if self._partialPeriodicPatterns__iFile.empty:
                print("its empty..")
            i = self._partialPeriodicPatterns__iFile.columns.values.tolist()
            if 'ts' or 'TS' in i:
                timeStamp = self._partialPeriodicPatterns__iFile['timeStamps'].tolist()
            if 'Transactions' in i:
                data = self._partialPeriodicPatterns__iFile['Transactions'].tolist()
            if 'Patterns' in i:
                data = self._partialPeriodicPatterns__iFile['Patterns'].tolist()
            for i in range(len(data)):
                tr = [timeStamp[i]]
                tr.append(data[i])
                self.__Database.append(tr)
            self.__lno = len(self.__Database)

        if isinstance(self._partialPeriodicPatterns__iFile, str):
            if validators.url(self._partialPeriodicPatterns__iFile):
                data = _dbIO.openUrl(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep)
                for line in data:
                    self.__lno += 1
                    line = line.decode("utf-8")
                    temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                    temp = [x for x in temp if x]
                    self.__Database.append(temp)
            else:
                try:
                    with _dbIO.openDatabase(self._partialPeriodicPatterns__iFile, self._partialPeriodicPatterns__sep) as f:
                        for line in f:
                            self.__lno += 1
                            temp = [i.rstrip() for i in line.split(self._partialPeriodicPatterns__sep)]
                            temp = [x for x in temp if x]
                            self.__Database.append(temp)
                except IOError:
                    print("File Not Found")
                    quit()

        ArraysAndItems = {}

        maxTID = 0
        for i in range(len(self.__Database)):
            tid = int(self.__Database[i][0])
            for j in self.__Database[i][1:]:
                j = tuple([j])
                if j not in ArraysAndItems:
                    ArraysAndItems[j] = [tid]
                else:
                    ArraysAndItems[j].append(tid)
                maxTID = max(maxTID, tid)

        # sorted_dict = sorted(my_dict.items(), key=lambda item: len(item[1]))
        ArraysAndItems = dict(sorted(ArraysAndItems.items(), key = lambda item: len(item[1]), reverse = True))

        self._maxTS = maxTID
        self._dbSize = maxTID

        newArraysAndItems = {}

        arraySize = maxTID // 32 + 1 if maxTID % 32 != 0 else maxTID // 32
        self.arraySize = arraySize

        self._rename = {}
        number = 0

        self._recordCandidates(ArraysAndItems)
        for k,v in ArraysAndItems.items():
          if len(v) >= self._partialPeriodicPatterns__minSup:
            nv = v.copy()
            nv = cp.array(nv, dtype=np.uint32)
            nv = cp.sort(nv)
            differences = cp.diff(nv)
            # maxDiff = cp.max(differences)
            perSup = cp.count_nonzero(differences <= self._partialPeriodicPatterns__maxPer).get()
            bitRep = np.zeros(arraySize, dtype=np.uint32)
            for i in range(len(v)):
                bitRep[v[i] // 32] |= 1 << 31 - (v[i] % 32)
            # print(k,v, end = " ")
            # for i in range(len(bitRep)):
            #     print(np.binary_repr(bitRep[i], width=32), end = " ")
            # print()
            newArraysAndItems[tuple([number])] = bitRep
            self._rename[number] = str(k[0])
            number += 1
            #satisfy = self._partialPeriodicPatterns__minPR * (self._partialPeriodicPatterns__minSup + 1)
            ratio = perSup / (len(v) + 1)
            if ratio >= self._partialPeriodicPatterns__minPR:
                # print(len(v),perSup)
                # print(k, len(v), v, nv, differences, maxDiff)
                self._partialPeriodicPatterns__finalPatterns["\t".join(k)] = [len(v),ratio]
                # newArraysAndItems[k] = np.array(v, dtype=np.uint32)

        return newArraysAndItems

  @deprecated("It is recommended to use mine() instead of mine() for mining process")
  def startMine(self):
    """Mine the complete set of partial periodic-frequent patterns.

    .. deprecated:: 2024.1
        Use :meth:`mine` instead; ``startMine`` is kept only for compatibility.
    """
    self._resetCandidatePatterns()
    self.mine()

  def Mine(self):
    """Mine the partial periodic-frequent patterns from the input database on the GPU.

    This is the entry point of the class (there is no ``mine``). Each level of candidates is evaluated by one
    call of the CUDA kernel, and the number of candidates of each level is printed.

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
    self._partialPeriodicPatterns__maxPer = self.__convert(self._partialPeriodicPatterns__maxPer)
    self._partialPeriodicPatterns__minSup = self.__convert(self._partialPeriodicPatterns__minSup)
    self._partialPeriodicPatterns__minPR = float(self._partialPeriodicPatterns__minPR)

    ArraysAndItems = self.__creatingItemSets()

    # for k,v in a.items():
    #   print(k,':',v)

    candidates = list(ArraysAndItems.keys())
    candidates = [list(i) for i in candidates]
    values = list(ArraysAndItems.values())
    values = cp.array(values)

    while len(candidates) > 0:
      print("Number of Candidates:", len(candidates))
      newKeys = []
      for i in range(len(candidates)):
          for j in range(i+1, len(candidates)):
                  if candidates[i][:-1] == candidates[j][:-1] and candidates[i][-1] != candidates[j][-1]:
                      newKeys.append(candidates[i] + candidates[j][-1:])
                  else:
                      break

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

      self.supportAndPeriod((numberOfKeys//32 + 1,), (32,),
                              (
                                  values, self.arraySize,
                                  newKeys, numberOfKeys, keySize,
                                  period, support,
                                  self._partialPeriodicPatterns__maxPer, self._maxTS
                              )
      )

      newKeys = cp.reshape(newKeys, (numberOfKeys, keySize))
      newKeys = cp.asnumpy(newKeys)
      period = period.get()
      support = support.get()

      #satisfy = self._partialPeriodicPatterns__minPR * (self._partialPeriodicPatterns__minSup + 1)

      newCandidates = []
      for i in range(len(newKeys)):
        ratio = (period[i])/(support[i] + 1)
        if support[i] >= self._partialPeriodicPatterns__minSup:
          newCandidates.append(list(newKeys[i]))
        if ratio >= self._partialPeriodicPatterns__minPR:
          rename = "\t".join([self._rename[j] for j in newKeys[i]])
          # print(rename, ":", period[i]/support[i], support[i], period[i])
          self._partialPeriodicPatterns__finalPatterns[rename] = [support[i],ratio]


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

    self._memoryUSS = process.memory_full_info().uss
    self._memoryRSS = process.memory_info().rss
    print("Periodic-Frequent patterns were generated successfully using gPPMiner algorithm ")

if __name__ == '__main__':
    ap = str()
    if len(sys.argv) == 6 or len(sys.argv) == 7:
        if len(sys.argv) == 7:
            ap = cuGPPMiner(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
        if len(sys.argv) == 6:
            ap = cuGPPMiner(sys.argv[1], sys.argv[3], sys.argv[4], sys.argv[5])
        ap.mine()
        print("Total number of Frequent Patterns:", len(ap.getPatterns()))
        ap.save(sys.argv[2])
        print("Total Memory in USS:", ap.getMemoryUSS())
        print("Total Memory in RSS", ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", ap.getRuntime())
    else:
        # for i in [1000, 2000, 3000, 4000, 5000]:
        _ap = cuGPPMiner('Temporal_T10I4D100K.csv', 50, 2000, 0.7, '\t')
        _ap.mine()
        print("Total number of Maximal Partial Periodic Patterns:", len(_ap.getPatterns()))
        # _ap.save('output.txt')
        df2 = _ap.getPatterns()
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
        print("Error! The number of input parameters do not match the total number of parameters provided")