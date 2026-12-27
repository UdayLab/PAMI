"""
The algorithms of PAMI, with the kind of database that each one reads and arguments that find patterns in the
example databases of PAMI.extras.inputOutputExamples.databases.

An entry is an Algorithm(name, module, className, kind, arguments, ...). In the arguments, a string that starts
with '@' names the kind of a second input file, such as '@neighbours'; it is replaced by the name of the file of
that kind in the same format as the database. Every algorithm is constructed as::

    className(<database>, *arguments, **keywords)

The algorithms that cannot be run on a computer without a GPU, Spark or other optional packages are listed in
SKIPPED, each with the reason.
"""

import importlib as _importlib
from collections import namedtuple as _namedtuple

Algorithm = _namedtuple('Algorithm', ['name', 'module', 'className', 'kind', 'arguments', 'keywords', 'family',
                                      'note'])


def _algorithm(module, className, kind, arguments=(), keywords=None, name=None, note=''):
    family = module.split('.')[0]
    return Algorithm(name or className, 'PAMI.' + module, className, kind, tuple(arguments), dict(keywords or {}),
                     family, note)


A = _algorithm

ALGORITHMS = [
    # frequent patterns in transactional databases
    A('frequentPattern.basic.Apriori', 'Apriori', 'transactional', [8]),
    A('frequentPattern.basic.Aprioribitset', 'Aprioribitset', 'transactional', [8]),
    A('frequentPattern.basic.ECLAT', 'ECLAT', 'transactional', [8]),
    A('frequentPattern.basic.ECLATDiffset', 'ECLATDiffset', 'transactional', [8]),
    A('frequentPattern.basic.ECLATbitset', 'ECLATbitset', 'transactional', [8]),
    A('frequentPattern.basic.FPGrowth', 'FPGrowth', 'transactional', [8]),
    A('frequentPattern.binary.BinaryApriori', 'BinaryApriori', 'binaryMatrix', [8]),
    A('frequentPattern.binary.BinaryECLAT', 'BinaryECLAT', 'binaryMatrix', [8]),
    A('frequentPattern.binary.BinaryFPGrowth', 'BinaryFPGrowth', 'binaryMatrix', [8]),
    A('frequentPattern.closed.CHARM', 'CHARM', 'transactional', [8]),
    A('frequentPattern.maximal.GenMax', 'GenMax', 'transactional', [8]),
    A('frequentPattern.maximal.MaxFPGrowth', 'MaxFPGrowth', 'transactional', [8]),
    A('frequentPattern.maximal.MaxMiner', 'MaxMiner', 'transactional', [8]),
    A('frequentPattern.topk.FAE', 'FAE', 'transactional', [10]),
    A('relativeFrequentPattern.basic.RSFPGrowth', 'RSFPGrowth', 'transactional', [6, 0.4]),
    A('multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowth', 'CFPGrowth', 'transactional', ['@minimumSupports']),
    A('multipleMinimumSupportBasedFrequentPattern.basic.CFPGrowthPlus', 'CFPGrowthPlus', 'transactional',
      ['@minimumSupports']),
    A('multipleMinimumSupportBasedFrequentPattern.basic.MSECLAT', 'MSECLAT', 'transactional', ['@minimumSupports']),
    A('faultTolerantFrequentPattern.basic.FTApriori', 'FTApriori', 'transactional', [8, 6, 2, 1]),
    A('faultTolerantFrequentPattern.basic.FTECLAT', 'FTECLAT', 'transactional', [8, 6, 2, 1]),
    A('faultTolerantFrequentPattern.basic.FTFPGrowth', 'FTFPGrowth', 'transactional', [8, 6, 2, 1]),
    A('correlatedPattern.basic.CoMine', 'CoMine', 'transactional', [6, 0.3]),
    A('correlatedPattern.basic.CoMinePlus', 'CoMinePlus', 'transactional', [6, 0.3]),
    A('correlatedPattern.basic.CorrelatedECLAT', 'CorrelatedECLAT', 'transactional', [6, 0.3]),
    A('coveragePattern.basic.CMine', 'CMine', 'transactional', [0.15, 0.4, 0.7]),
    A('coveragePattern.basic.CPPG', 'CPPG', 'transactional', [0.15, 0.4, 0.7]),
    A('coveragePattern.basic.FuzzyCMine', 'FuzzyCMine', 'fuzzyMemberships', [0.15, 0.4, 0.7]),
    A('weightedFrequentPattern.basic.WFIM', 'WFIM', 'transactional', ['@weights', 6, 0.3]),
    # patterns in georeferenced (spatial) databases
    A('georeferencedFrequentPattern.basic.FSPGrowth', 'FSPGrowth', 'transactional', ['@neighbours', 6]),
    A('georeferencedFrequentPattern.basic.SpatialECLAT', 'SpatialECLAT', 'transactional', ['@neighbours', 6]),
    A('weightedFrequentNeighbourhoodPattern.basic.SWFPGrowth', 'SWFPGrowth', 'fuzzy', ['@neighbours', 60]),
    A('highUtilitySpatialPattern.basic.HDSHUIM', 'HDSHUIM', 'utility', ['@neighbours', 40]),
    A('highUtilitySpatialPattern.basic.SHUIM', 'SHUIM', 'utilityBounded', ['@neighbours', 40]),
    A('highUtilitySpatialPattern.topk.TKSHUIM', 'TKSHUIM', 'utilityBounded', ['@neighbours', 10]),
    A('highUtilityGeoreferencedFrequentPattern.basic.SHUFIM', 'SHUFIM', 'utilityBounded', ['@neighbours', 40, 5]),
    A('uncertainGeoreferencedFrequentPattern.basic.GFPGrowth', 'GFPGrowth', 'uncertain', ['@neighbours', 4]),
    A('fuzzyGeoreferencedFrequentPattern.basic.FFSPMiner', 'FFSPMiner', 'fuzzy', ['@neighbours', 4]),
    # periodic, partial periodic and other patterns in temporal databases
    A('periodicFrequentPattern.basic.PFECLAT', 'PFECLAT', 'temporal', [6, 30]),
    A('periodicFrequentPattern.basic.PFPGrowth', 'PFPGrowth', 'temporal', [6, 30]),
    A('periodicFrequentPattern.basic.PFPGrowthPlus', 'PFPGrowthPlus', 'temporal', [6, 30]),
    A('periodicFrequentPattern.basic.PFPMC', 'PFPMC', 'temporal', [6, 30]),
    A('periodicFrequentPattern.basic.PSGrowth', 'PSGrowth', 'temporal', [6, 30]),
    A('periodicFrequentPattern.closed.CPFPMiner', 'CPFPMiner', 'temporal', [6, 30]),
    A('periodicFrequentPattern.maximal.MaxPFGrowth', 'MaxPFGrowth', 'temporal', [6, 30]),
    A('periodicFrequentPattern.topk.TopkPFP.TopkPFP', 'TopkPFPGrowth', 'temporal', [10, 30], name='TopkPFP'),
    A('periodicFrequentPattern.topk.kPFPMiner.kPFPMiner', 'kPFPMiner', 'temporal', [10]),
    A('partialPeriodicPattern.basic.PPPGrowth', 'PPPGrowth', 'temporal', [5, 6]),
    A('partialPeriodicPattern.basic.PPP_ECLAT', 'PPP_ECLAT', 'temporal', [5, 6]),
    A('partialPeriodicPattern.basic.GThreePGrowth', 'GThreePGrowth', 'temporal', [5, 6, False]),
    A('partialPeriodicPattern.closed.PPPClose', 'PPPClose', 'temporal', [5, 6]),
    A('partialPeriodicPattern.maximal.Max3PGrowth', 'Max3PGrowth', 'temporal', [5, 6]),
    A('partialPeriodicPattern.topk.k3PMiner', 'k3PMiner', 'temporal', [10, 6]),
    A('partialPeriodicPatternInMultipleTimeSeries.PPGrowth', 'PPGrowth', 'temporal', [5, 6]),
    A('partialPeriodicFrequentPattern.basic.GPFgrowth', 'GPFgrowth', 'temporal', [6, 6, 0.5]),
    A('partialPeriodicFrequentPattern.basic.GPPF_DFS', 'GPPF_DFS', 'temporal', [6, 6, 0.5]),
    A('partialPeriodicFrequentPattern.basic.PPF_DFS', 'PPF_DFS', 'temporal', [6, 6, 0.5]),
    A('periodicCorrelatedPattern.basic.EPCPGrowth', 'EPCPGrowth', 'temporal', [6, 0.2, 30, 2.0]),
    A('recurringPattern.basic.RPGrowth', 'RPGrowth', 'temporal', [4, 3, 1]),
    A('localPeriodicPattern.basic.LPPGrowth', 'LPPGrowth', 'temporal', [4, 3, 8]),
    A('localPeriodicPattern.basic.LPPMBreadth', 'LPPMBreadth', 'temporal', [4, 3, 8]),
    A('localPeriodicPattern.basic.LPPMDepth', 'LPPMDepth', 'temporal', [4, 3, 8]),
    A('stablePeriodicFrequentPattern.basic.SPPEclat', 'SPPEclat', 'temporal', [6, 6, 10]),
    A('stablePeriodicFrequentPattern.basic.SPPGrowth', 'SPPGrowth', 'temporal', [6, 6, 10]),
    A('stablePeriodicFrequentPattern.topK.TSPIN', 'TSPIN', 'temporal', [6, 10, 10]),
    A('weightedFrequentRegularPattern.basic.WFRIMiner', 'WFRIMiner', 'temporal', ['@weights', 2, 30]),
    A('geoReferencedPeriodicFrequentPattern.basic.GPFPMiner', 'GPFPMiner', 'temporal', ['@neighbours', 6, 30]),
    A('georeferencedPartialPeriodicPattern.basic.STEclat', 'STEclat', 'temporal', ['@neighbours', 5, 6]),
    # high utility patterns
    A('highUtilityPattern.basic.EFIM', 'EFIM', 'utility', [40]),
    A('highUtilityPattern.basic.HMiner', 'HMiner', 'utility', [40]),
    A('highUtilityPattern.basic.UPGrowth', 'UPGrowth', 'utilityNumbered', [40]),
    A('highUtilityFrequentPattern.basic.HUFIM', 'HUFIM', 'utility', [40, 5]),
    A('relativeHighUtilityPattern.basic.RHUIM', 'RHUIM', 'utility', [40, 0.3]),
    A('highUtilityPatternsInStreams.HUPMS', 'HUPMS', 'utility', ['@output', 30, 3, 5]),
    A('highUtilityPatternsInStreams.SHUGrowth', 'SHUGrowth', 'utility', ['@output', 30, 3, 5]),
    # patterns in uncertain databases
    A('uncertainFrequentPattern.basic.CUFPTree', 'CUFPTree', 'uncertainBracketed', [4]),
    A('uncertainFrequentPattern.basic.PUFGrowth', 'PUFGrowth', 'uncertain', [4]),
    A('uncertainFrequentPattern.basic.TUFP', 'TUFP', 'uncertainBracketed', [10]),
    A('uncertainFrequentPattern.basic.TubeP', 'TubeP', 'uncertain', [4]),
    A('uncertainFrequentPattern.basic.TubeS', 'TubeS', 'uncertain', [4]),
    A('uncertainFrequentPattern.basic.UFGrowth', 'UFGrowth', 'uncertain', [4]),
    A('uncertainFrequentPattern.basic.UVECLAT', 'UVEclat', 'uncertain', [4], name='UVECLAT'),
    A('uncertainFaultTolerantFrequentPattern.VBFTMine', 'VBFTMine', 'uncertain', [8, 6, 2, 1]),
    A('uncertainPeriodicFrequentPattern.basic.UPFPGrowth', 'UPFPGrowth', 'uncertainTemporal', [4, 30]),
    A('uncertainPeriodicFrequentPattern.basic.UPFPGrowthPlus', 'UPFPGrowthPlus', 'uncertainTemporal', [4, 30]),
    A('weightedUncertainFrequentPattern.basic.WUFIM', 'WUFIM', 'uncertain', ['@weights', 3, 2]),
    # patterns in fuzzy databases
    A('fuzzyFrequentPattern.basic.FFIMiner', 'FFIMiner', 'fuzzy', [4]),
    A('fuzzyFrequentPattern.basic.MFFIMiner', 'MFFIMiner', 'fuzzyMemberships', [2]),
    A('fuzzyCorrelatedPattern.basic.FCPGrowth', 'FCPGrowth', 'fuzzy', [4, 0.3]),
    A('fuzzyPartialPeriodicPatterns.basic.F3PMiner', 'F3PMiner', 'fuzzyTimeSections', [4]),
    A('fuzzyPeriodicFrequentPattern.basic.FPFPMiner', 'FPFPMiner', 'fuzzyTemporal', [4, 30]),
    A('fuzzyGeoreferencedPeriodicFrequentPattern.basic.FGPFPMiner', 'FGPFPMiner', 'fuzzyTemporal',
      ['@neighbours', 4, 30, '@sep']),
    # sequential patterns
    A('sequentialPattern.basic.GSP', 'GSP', 'sequence', [8]),
    A('sequentialPattern.basic.PrefixSpan', 'PrefixSpan', 'sequenceColons', [8]),
    A('sequentialPattern.basic.PrefixSpanPlus', 'PrefixSpanPlus', 'sequence', [8]),
    A('sequentialPattern.basic.SPADE', 'SPADE', 'sequence', [8]),
    A('sequentialPattern.basic.SPADEPlus', 'SPADEPlus', 'sequence', [8]),
    A('sequentialPattern.basic.SPAM', 'SPAM', 'sequence', [8]),
    A('sequentialPattern.basic.bitSPADE', 'bitSPADE', 'sequence', [8]),
    A('multipleMinimumSupportBasedSequentialPattern.basic.MMSBPrefixSpan', 'MMSBprefixSpan', 'sequence',
      [8, 0.5], name='MMSBPrefixSpan'),
    A('sequentialSpatialPattern.basic.spatialPrefixSpan', 'spatialPrefixSpan', 'sequence', ['@neighbours', 8]),
    A('georeferencedFrequentSequencePattern.basic.GFSPminer', 'GFSPminer', 'sequence', ['@neighbours', 8]),
    # graphs and strings
    A('subgraphMining.basic.gspan', 'GSpan', 'graph', [3]),
    A('subgraphMining.topK.tkg', 'TKG', 'graph', [5]),
    A('contiguousFrequentPattern.basic.PositionMining', 'PositionMining', 'dnaSequences', [], name='PositionMining'),
]

# name: reason why the algorithm is not run on the example databases
SKIPPED = {
    'periodicFrequentPattern.basic.parallelPFPGrowth': 'it needs Apache Spark, although it is in the basic folder',
    'cuda algorithms (frequentPattern.cuda, coveragePattern.cuda, fuzzy*.cuda, partialPeriodicPattern.cuda, ...)':
        'they need an NVIDIA GPU with the cupy or pycuda package',
    'pyspark algorithms (frequentPattern.pyspark, periodicFrequentPattern.pyspark, ...)':
        'they need Apache Spark; they are tested in tests/frequentPattern/pyspark and tests/test_sparkStorage.py',
    'highUtilityPattern.basic.efimParallel, highUtilityPattern.parallel.efimparallel, '
    'relativeHighUtilityPattern.parallel.parallelRHUIM': 'they need the joblib package',
    'graphTransactionalCoveragePattern.basic.GTCP': 'it reads a database of graphs and returns a list of (graphs, '
                                                     'coverage) pairs instead of a dictionary of patterns',
    'uncertainGraphMining.muse.Muse': 'it reads uncertain graphs and takes its thresholds in mine(), not in its constructor',
    'files ending in _old, and SPPGrowthDump': 'they are superseded by the algorithm of the same name',
}


def byName():
    return {algorithm.name: algorithm for algorithm in ALGORITHMS}


def load(algorithm):
    """The class of an algorithm"""
    return getattr(_importlib.import_module(algorithm.module), algorithm.className)


def companionKinds(algorithm):
    """The kinds of the files, besides the database, that the algorithm reads"""
    return [argument[1:] for argument in algorithm.arguments
            if isinstance(argument, str) and argument.startswith('@') and argument[1:] not in ('output', 'sep')]
