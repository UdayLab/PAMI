# Parallel FPGrowth discovers the frequent patterns of a transactional database with Apache Spark. Every work unit
# stores its part of the database in a compressed FP-tree and extracts the patterns from the tree. The database is
# divided with the load-balanced and memory-aware techniques of DPF-growth: a cost model, LPT item distribution,
# heavy-item splitting, memory-aware planning, streaming output and re-planning of the units that ran out of memory.
#
#  **Importing this algorithm into a python program**
# ----------------------------------------------------
#
#             import PAMI.frequentPattern.pyspark.parallelFPGrowth as alg
#
#             obj = alg.parallelFPGrowth(iFile, minSup, numWorkers)
#
#             obj.mine()
#
#             frequentPatterns = obj.getPatterns()
#
#             print("Total number of Frequent Patterns:", len(frequentPatterns))
#
#             obj.save(oFile)
#
#             Df = obj.getPatternsAsDataFrame()
#
#             memUSS = obj.getMemoryUSS()
#
#             print("Total Memory in USS:", memUSS)
#
#             memRSS = obj.getMemoryRSS()
#
#             print("Total Memory in RSS", memRSS)
#
#             run = obj.getRuntime()
#
#             print("Total ExecutionTime in seconds:", run)
#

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

import sys as _sys

from PAMI.frequentPattern.pyspark import abstract as _ab
from PAMI.frequentPattern.pyspark import _distributed as _engine


class parallelFPGrowth(_engine._DistributedFrequentPatternMiner, _ab._frequentPatterns):
    """
    :Description: Parallel FPGrowth is one of the fundamental algorithm to discover frequent patterns in a
                  transactional database with Apache Spark. A work unit stores its part of the database in a
                  compressed fp-tree, decreasing the memory usage, and extracts the patterns from the tree. It employs
                  downward closure property to reduce the search space effectively.

                  The database is divided among the work units with the load-balanced and memory-aware techniques of
                  DPF-growth (see the second reference). Support is the only measure of a frequent pattern, so the
                  timestamp lists of DPF-growth are counts here, and the item scan needs no order-aware summaries.

                  ===========================  ==============================================================
                  Technique                    How it is used
                  ===========================  ==============================================================
                  cost model                   the work of an item is estimated by the size of its
                                               conditional pattern base (``costSampleFraction`` < 1: from a
                                               sample of the transactions)
                  LPT item distribution        ``distribution='lpt'`` packs the items into ``numGroups``
                                               groups of equal estimated cost; ``'contiguous'`` (rank ranges,
                                               fewer records), ``'graph'`` (co-occurrence aware, fewer
                                               records) and ``'modulo'`` (the rule of PFP) are also available
                  heavy-item splitting         the search space of an item that costs more than
                                               ``heavyFactor`` average groups is split into at most
                                               ``maxSubSplits`` sub-units by its second least frequent item
                  LPT scheduling               the work units are placed on the ``numPartitions`` Spark
                                               partitions by a custom partitioner (``scheduling='hash'``:
                                               Spark's default placement)
                  over-decomposition           ``numGroups`` > ``numPartitions`` gives smaller units
                  memory-aware planning        ``unitVolumeBudget`` refines, before mining, every unit whose
                                               input is larger than the budget
                  streaming output             ``outputDir``: the executors write the patterns of every
                                               top-level item as soon as they are complete; the driver holds
                                               no patterns
                  re-planning after a failure  a unit that needs more than ``maxUnitNodes`` nodes (or that
                                               raises MemoryError) keeps the patterns it completed; its
                                               remaining work is mined in the next round by finer units
                                               (at most ``maxRetries`` rounds)
                  feedback re-planning         ``costFeedback``: the item times measured by an earlier run
                                               (``getItemTimes``, ``saveItemTimes``) correct the cost model
                  pilot mining                 ``pilotFraction``: a sample is mined first, every unit for at
                                               most ``pilotBudget`` seconds, to measure the items
                  map-side prefix aggregation  ``aggregatePrefixes``: equal prefixes of a partition are
                                               merged into one record before the shuffle
                  ===========================  ==============================================================

                  **Storage systems.** iFile, outputDir and the file of save() may be local files or files of HDFS
                  (hdfs://), Amazon S3 and S3-compatible stores (s3a://, s3://), Azure Data Lake Storage and Blob
                  Storage (abfss://, abfs://, wasbs://), Google Cloud Storage (gs://), Alibaba Cloud OSS (oss://),
                  Tencent Cloud COS (cosn://), Huawei Cloud OBS (obs://) and Volcano Engine TOS (tos://). When
                  mine() starts Spark itself and the Hadoop connector of a path is not installed, it is requested
                  from Maven Central (see PAMI/_sparkStorage.py).

    :Reference: Li, Haoyuan et al. “Pfp: parallel fp-growth for query recommendation.” ACM Conference on Recommender
                Systems (2008).

                R. Veena and R. Uday Kiran. "DPF-growth: Load-Balanced and Memory-Aware Distributed Mining of
                Periodic-Frequent Patterns."

    :param  iFile: str or pandas.DataFrame or pyspark.sql.DataFrame or pyspark.RDD :
                   Name of the Input file to mine complete set of frequent patterns. The format is detected from the
                   extension of the name: text (.csv .tsv .txt .dat, also compressed, or a directory),
                   .parquet, .orc, .json, .jsonl, .avro, .arrow / .feather, .xlsx, .rdd / .pickle. A DataFrame or an
                   RDD of transactions is accepted as it is.
    :param  minSup: int or float or str :
                   The user can specify minSup either in count or proportion of database size. If the program detects
                   the data type of minSup is integer, then it treats minSup is expressed in count. Otherwise, it
                   will be treated as float.
    :param  numWorkers: int :
                   The number of workers (cores). It is the default of numGroups and numPartitions, and the number of
                   local cores when no Spark master is configured.
    :param  sep: str :
                   This variable is used to distinguish items from one another in a transaction. The default
                   seperator is tab space. However, the users can override their default separator.
    :param  distribution: str :
                   Rule that assigns the items to groups: 'lpt' (default), 'contiguous', 'graph' or 'modulo'.
    :param  numGroups: int :
                   The number of item groups (default: numWorkers). A larger value gives smaller work units.
    :param  heavyFactor: float :
                   An item is split when its cost exceeds heavyFactor times the average cost of a group (default 1.0;
                   None or 0 turns splitting off).
    :param  maxSubSplits: int :
                   The largest number of sub-units of a split item (default: 4 * numWorkers).
    :param  costSampleFraction: float :
                   Share of the transactions from which the costs are estimated (default 1.0: all of them).
    :param  scheduling: str :
                   Placement of the work units on the partitions: 'lpt' (default) or 'hash'.
    :param  numPartitions: int :
                   The number of Spark partitions of the mining stage (default: numWorkers).
    :param  seed: int :
                   Seed of the samples (cost model, pilot mining, graph distribution).
    :param  aggregatePrefixes: bool :
                   Merge the equal prefixes of a partition before the shuffle (default False).
    :param  costFeedback: dict or str :
                   Measured seconds of the items of an earlier run: the dict returned by getItemTimes(), or the name
                   of the JSON file written by saveItemTimes().
    :param  pilotFraction: float :
                   Share of the transactions that is mined first to measure the items (default 0: no pilot run).
    :param  pilotBudget: float :
                   Seconds that a work unit of the pilot run may use (default 1.0).
    :param  graphSample: int :
                   Number of transactions sampled for distribution='graph' (default 20000).
    :param  graphBalance: float :
                   A group of distribution='graph' may exceed the average cost by this share (default 0.05).
    :param  outputDir: str :
                   Directory in which the executors write the patterns while they mine. The patterns are then not
                   collected on the driver, unless getPatterns() is called.
    :param  unitVolumeBudget: int :
                   Largest input (prefix items + counts) of a work unit; larger units are refined before mining.
    :param  maxUnitNodes: int :
                   Largest number of tree nodes that a work unit may hold while it mines; a unit that needs more is
                   stopped and its remaining work is planned again.
    :param  maxRetries: int :
                   The largest number of re-planning rounds (default 3).
    :param  maxRefinements: int :
                   The largest number of passes of memory-aware planning (default 8).
    :param  sparkConf: dict :
                   Spark settings for the SparkContext that mine() starts, e.g. the endpoint of an S3-compatible
                   store: {'fs.s3a.endpoint': 'https://minio.example.org:9000', 'fs.s3a.path.style.access': True}.
                   A key that starts with "fs." is a Hadoop setting; Hadoop settings are also applied to a
                   SparkContext that is already running. Prefer the credentials of the platform (roles, managed
                   identities, environment variables) to keys written in a program.
    :param  stopContext: bool :
                   Whether mine() stops the SparkContext at its end. Default (None): a context that mine() started
                   itself is stopped, a context of the user is kept.

    :Attributes:

        startTime : float
          To record the start time of the mining process

        endTime : float
          To record the completion time of the mining process

        finalPatterns : dict
          Storing the complete set of patterns in a dictionary variable. A pattern is a tuple of items.

        memoryUSS : float
          To store the total amount of USS memory consumed by the program

        memoryRSS : float
          To store the total amount of RSS memory consumed by the program

        lno : int
                the number of transactions

    :Methods:

        mine()
            Mining process will start from here
        getPatterns()
            Complete set of patterns will be retrieved with this function
        save(oFile, fileFormat='csv')
            Complete set of frequent patterns will be saved in the chosen format (csv, tsv, txt, json, jsonl, parquet,
            feather, orc, arrow, avro, xlsx, pickle, rdd)
        getPatternsAsDataFrame()
            Complete set of frequent patterns will be loaded in to a dataframe
        getPatternsAsSparkDataFrame()
            Complete set of frequent patterns as a Spark DataFrame (the patterns of outputDir stay on the executors)
        getLoadStatistics()
            Replication factor, partition imbalance, split items, stage times, and one row per work unit
        getItemTimes(), saveItemTimes(path)
            Measured mining time of every item: the costFeedback of a later run
        getMemoryUSS()
            Total amount of USS memory consumed by the mining process will be retrieved from this function
        getMemoryRSS()
            Total amount of RSS memory consumed by the mining process will be retrieved from this function
        getRuntime()
            Total amount of runtime taken by the mining process will be retrieved from this function

    **Methods to execute code on terminal**
    ----------------------------------------------------

    .. code-block:: console

      Format:

      (.venv) $ python3 parallelFPGrowth.py <inputFile> <outputFile> <minSup> <numWorkers> [sep] [outputFormat]

      Example Usage:

      (.venv) $ python3 parallelFPGrowth.py sampleDB.txt patterns.txt 10.0 3

      (.venv) $ spark-submit --master yarn parallelFPGrowth.py hdfs:///data/sampleDB.parquet patterns.parquet 0.01 64 '\\t' parquet

    .. note:: minSup will be considered in percentage of database transactions


    **Importing this algorithm into a python program**
    ----------------------------------------------------
    .. code-block:: python

                    import PAMI.frequentPattern.pyspark.parallelFPGrowth as alg

                    obj = alg.parallelFPGrowth(iFile, minSup, numWorkers)

                    obj.mine()

                    frequentPatterns = obj.getPatterns()

                    print("Total number of Frequent Patterns:", len(frequentPatterns))

                    obj.save(oFile)

                    Df = obj.getPatternsAsDataFrame()

                    memUSS = obj.getMemoryUSS()

                    print("Total Memory in USS:", memUSS)

                    memRSS = obj.getMemoryRSS()

                    print("Total Memory in RSS", memRSS)

                    run = obj.getRuntime()

                    print("Total ExecutionTime in seconds:", run)

                    summary, units = obj.getLoadStatistics()


    **Credits:**
    ----------------------------------------------------

             The complete program was written by Yudai Masu  under the supervision of Professor Rage Uday Kiran.

    """

    _algorithm = "parallelFPGrowth"
    _miner = 'fpgrowth'

    def __init__(self, iFile, minSup, numWorkers=1, sep='\t', distribution='lpt', numGroups=None, heavyFactor=1.0,
                 maxSubSplits=None, costSampleFraction=1.0, scheduling='lpt', numPartitions=None, seed=42,
                 aggregatePrefixes=False, costFeedback=None, pilotFraction=0.0, pilotBudget=1.0, graphSample=20000,
                 graphBalance=0.05, outputDir=None, unitVolumeBudget=None, maxUnitNodes=None, maxRetries=3,
                 maxRefinements=8, stopContext=None, sparkConf=None):
        _engine._DistributedFrequentPatternMiner.__init__(
            self, iFile, minSup, numWorkers, sep, distribution=distribution, numGroups=numGroups,
            heavyFactor=heavyFactor, maxSubSplits=maxSubSplits, costSampleFraction=costSampleFraction,
            scheduling=scheduling, numPartitions=numPartitions, seed=seed, aggregatePrefixes=aggregatePrefixes,
            costFeedback=costFeedback, pilotFraction=pilotFraction, pilotBudget=pilotBudget, graphSample=graphSample,
            graphBalance=graphBalance, outputDir=outputDir, unitVolumeBudget=unitVolumeBudget,
            maxUnitNodes=maxUnitNodes, maxRetries=maxRetries, maxRefinements=maxRefinements,
            keepCandidates=False, stopContext=stopContext, sparkConf=sparkConf)


if __name__ == "__main__":
    _engine._main(parallelFPGrowth, _sys.argv)
