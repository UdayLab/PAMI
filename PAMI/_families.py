"""Registry of the pattern families of PAMI, used by the API reference, the taxonomy figure, the CI test groups
and PAMI.assistant.

Each family is a subpackage of ``PAMI``. ``database`` names the kind of input database (one of ``DATABASES``), which
groups the families in the documentation, and ``definition`` is the paragraph shown at the top of its API page.
"""

DATABASES = {
    "transactional": ("Transactional databases", "Each transaction is a set of items."),
    "temporal": ("Temporal databases", "Each transaction is a set of items with a timestamp."),
    "geo": ("Georeferenced databases", "Items are locations, linked by a neighbourhood file."),
    "utility": ("Utility databases", "Each item of a transaction carries a utility, such as a profit."),
    "fuzzy": ("Fuzzy databases", "Each item of a transaction carries a membership degree in [0, 1]."),
    "uncertain": ("Uncertain databases", "Each item of a transaction carries an existential probability."),
    "sequence": ("Sequence databases", "Each record is an ordered list of itemsets."),
    "graph": ("Graph databases", "Each record is a labelled graph."),
    "rules": ("Association rules", "Rules derived from frequent patterns."),
}

# name: (title, database, definition)
FAMILIES = {
    "frequentPattern": (
        "Frequent patterns", "transactional",
        "A frequent pattern is a set of items whose support, the number of transactions that contain it, is at least "
        "a user-specified minimum support (minSup). The variants mine all frequent patterns (basic), the closed or "
        "maximal ones, the *k* most frequent ones (top-k), or run on GPUs (CUDA) and Spark clusters (PySpark)."),
    "correlatedPattern": (
        "Correlated patterns", "transactional",
        "A correlated pattern is a frequent pattern whose support is also a large enough fraction of the support of "
        "each of its items, as measured by all-confidence (minAllConf)."),
    "faultTolerantFrequentPattern": (
        "Fault-tolerant frequent patterns", "transactional",
        "A fault-tolerant frequent pattern is supported by transactions that contain all but a bounded number of its "
        "items, which tolerates noise in the transactions."),
    "multipleMinimumSupportBasedFrequentPattern": (
        "Frequent patterns with multiple minimum supports", "transactional",
        "Each item has its own minimum item support (MIS), and a pattern is frequent if its support reaches the lowest "
        "MIS value of its items, so that rare but important items are not lost to a single threshold."),
    "relativeFrequentPattern": (
        "Relative frequent patterns", "transactional",
        "A relative frequent pattern is frequent and its support is a large enough fraction (minRS) of the support of "
        "its least frequent item."),
    "coveragePattern": (
        "Coverage patterns", "transactional",
        "A coverage pattern is a set of items that together cover many transactions with little overlap between the "
        "transactions of its items, measured by relative frequency, coverage support and overlap ratio."),
    "weightedFrequentPattern": (
        "Weighted frequent patterns", "transactional",
        "Each item has a weight, and a pattern is weighted frequent if its support multiplied by its weight reaches a "
        "minimum weighted support."),
    "periodicFrequentPattern": (
        "Periodic-frequent patterns", "temporal",
        "A periodic-frequent pattern occurs frequently (support at least minSup) and regularly: its periodicity, the "
        "largest gap between consecutive occurrences, is at most a maximum periodicity (maxPer)."),
    "partialPeriodicPattern": (
        "Partial periodic patterns", "temporal",
        "A partial periodic pattern has many periodic occurrences, i.e., gaps of at most a maximum period, even if it is "
        "not periodic over the whole database."),
    "partialPeriodicFrequentPattern": (
        "Partial periodic-frequent patterns", "temporal",
        "A partial periodic-frequent pattern is frequent and most of its gaps, a fraction measured by periodic-ratio, "
        "are at most a maximum periodicity."),
    "localPeriodicPattern": (
        "Local periodic patterns", "temporal",
        "A local periodic pattern is periodic within time intervals that are not fixed in advance, with tolerated "
        "spill-overs (maxSoPer) and a minimum duration (minDur)."),
    "recurringPattern": (
        "Recurring patterns", "temporal",
        "A recurring pattern has at least minRec periodic intervals, i.e., runs of occurrences whose gaps are at most "
        "maxPer, each with a periodic support of at least minPS."),
    "stablePeriodicFrequentPattern": (
        "Stable periodic-frequent patterns", "temporal",
        "A stable periodic-frequent pattern is frequent and its periodic behaviour, measured by the lability of its "
        "gaps, stays within a bound over the whole database."),
    "periodicCorrelatedPattern": (
        "Periodic-correlated patterns", "temporal",
        "A periodic-correlated pattern is frequent, periodic and correlated: its items have similar supports and "
        "similar periodicities."),
    "weightedFrequentRegularPattern": (
        "Weighted frequent regular patterns", "temporal",
        "A weighted frequent regular pattern has a large enough weighted support and a regularity, the largest gap "
        "between consecutive occurrences, of at most a bound."),
    "partialPeriodicPatternInMultipleTimeSeries": (
        "Partial periodic patterns in multiple time series", "temporal",
        "Partial periodic patterns discovered across several time series that are discretised into a temporal "
        "database of events."),
    "georeferencedFrequentPattern": (
        "Georeferenced frequent patterns", "geo",
        "A georeferenced (spatial) frequent pattern is a frequent pattern whose items, locations such as sensors, are "
        "pairwise neighbours according to a neighbourhood file."),
    "geoReferencedPeriodicFrequentPattern": (
        "Georeferenced periodic-frequent patterns", "geo",
        "A georeferenced periodic-frequent pattern is a periodic-frequent pattern whose items are pairwise neighbours."),
    "georeferencedPartialPeriodicPattern": (
        "Georeferenced partial periodic patterns", "geo",
        "A georeferenced partial periodic pattern is a partial periodic pattern whose items are pairwise neighbours."),
    "georeferencedFrequentSequencePattern": (
        "Georeferenced frequent sequential patterns", "geo",
        "Frequent sequential patterns whose items are pairwise neighbours."),
    "weightedFrequentNeighbourhoodPattern": (
        "Weighted frequent neighbourhood patterns", "geo",
        "Weighted frequent patterns whose items are pairwise neighbours."),
    "sequentialSpatialPattern": (
        "Spatial sequential patterns", "geo",
        "Frequent sequential patterns whose items are pairwise neighbours according to a neighbourhood file."),
    "highUtilityPattern": (
        "High-utility patterns", "utility",
        "The utility of a pattern in a transaction is the sum of the utilities of its items there, and a pattern is "
        "a high-utility pattern if its total utility reaches a minimum utility (minUtil). Utility is not "
        "anti-monotone, so these miners prune with upper bounds such as the transaction-weighted utility."),
    "highUtilityFrequentPattern": (
        "High-utility frequent patterns", "utility",
        "A high-utility frequent pattern reaches both a minimum utility and a minimum support."),
    "highUtilitySpatialPattern": (
        "High-utility spatial patterns", "utility",
        "High-utility patterns whose items are pairwise neighbours according to a neighbourhood file."),
    "highUtilityGeoreferencedFrequentPattern": (
        "High-utility georeferenced frequent patterns", "utility",
        "Patterns of neighbouring items that reach both a minimum utility and a minimum support."),
    "relativeHighUtilityPattern": (
        "Relative high-utility patterns", "utility",
        "High-utility patterns whose utility is also a large enough ratio of the utility of their transactions."),
    "highUtilityPatternsInStreams": (
        "High-utility patterns in data streams", "utility",
        "High-utility patterns over a sliding window of a data stream, updated as panes of transactions arrive and "
        "leave the window."),
    "fuzzyFrequentPattern": (
        "Fuzzy frequent patterns", "fuzzy",
        "Each item of a transaction has a membership degree in a fuzzy region, such as *low* or *high*. The fuzzy "
        "support of a pattern is the sum over the transactions of the minimum membership of its items, and a pattern "
        "is fuzzy frequent if its fuzzy support reaches minSup."),
    "fuzzyCorrelatedPattern": (
        "Fuzzy correlated patterns", "fuzzy",
        "Fuzzy frequent patterns whose items are correlated."),
    "fuzzyPeriodicFrequentPattern": (
        "Fuzzy periodic-frequent patterns", "fuzzy",
        "Fuzzy frequent patterns of a fuzzy temporal database whose periodicity is at most maxPer."),
    "fuzzyPartialPeriodicPatterns": (
        "Fuzzy partial periodic patterns", "fuzzy",
        "Fuzzy patterns of a fuzzy temporal database with enough periodic occurrences."),
    "fuzzyPartialPeriodicFrequentPattern": (
        "Fuzzy partial periodic-frequent patterns", "fuzzy",
        "Fuzzy patterns of a fuzzy temporal database that are frequent and partially periodic."),
    "fuzzyGeoreferencedFrequentPattern": (
        "Fuzzy georeferenced frequent patterns", "fuzzy",
        "Fuzzy frequent patterns whose items are pairwise neighbours."),
    "fuzzyGeoreferencedPeriodicFrequentPattern": (
        "Fuzzy georeferenced periodic-frequent patterns", "fuzzy",
        "Fuzzy periodic-frequent patterns whose items are pairwise neighbours."),
    "uncertainFrequentPattern": (
        "Uncertain frequent patterns", "uncertain",
        "Each item of a transaction has an existential probability. The expected support of a pattern is the sum over "
        "the transactions of the product of the probabilities of its items, and a pattern is frequent if its expected "
        "support reaches minSup."),
    "uncertainPeriodicFrequentPattern": (
        "Uncertain periodic-frequent patterns", "uncertain",
        "Periodic-frequent patterns of an uncertain temporal database, with expected support."),
    "uncertainGeoreferencedFrequentPattern": (
        "Uncertain georeferenced frequent patterns", "uncertain",
        "Uncertain frequent patterns whose items are pairwise neighbours."),
    "uncertainFaultTolerantFrequentPattern": (
        "Uncertain fault-tolerant frequent patterns", "uncertain",
        "Fault-tolerant frequent patterns of an uncertain transactional database."),
    "weightedUncertainFrequentPattern": (
        "Weighted uncertain frequent patterns", "uncertain",
        "Uncertain frequent patterns whose expected support, weighted by the weights of their items, reaches a bound."),
    "sequentialPattern": (
        "Sequential patterns", "sequence",
        "A sequential pattern is an ordered list of itemsets that occurs, in that order, in at least minSup "
        "sequences of a sequence database."),
    "multipleMinimumSupportBasedSequentialPattern": (
        "Sequential patterns with multiple minimum supports", "sequence",
        "Sequential patterns in which each item has its own minimum support."),
    "contiguousFrequentPattern": (
        "Contiguous frequent patterns", "sequence",
        "Frequent subsequences whose symbols are contiguous, such as motifs in biological sequences."),
    "subgraphMining": (
        "Frequent subgraphs", "graph",
        "A frequent subgraph occurs in at least minSup graphs of a graph database."),
    "uncertainGraphMining": (
        "Frequent subgraphs in uncertain graphs", "graph",
        "Frequent subgraphs of graphs whose edges exist with a probability."),
    "graphTransactionalCoveragePattern": (
        "Graph transactional coverage patterns", "graph",
        "Coverage patterns of graph transactions."),
    "AssociationRules": (
        "Association rules", "rules",
        "An association rule :math:`X \\Rightarrow Y` relates two disjoint frequent patterns. These programs derive "
        "the rules from a set of frequent patterns and keep those whose confidence, lift or leverage reaches a bound."),
}

VARIANTS = {
    "basic": "Complete set", "closed": "Closed patterns", "maximal": "Maximal patterns", "topk": "Top-k patterns",
    "topK": "Top-k patterns", "cuda": "GPU (CUDA)", "pyspark": "Distributed (PySpark)", "parallel": "Parallel",
    "binary": "Binary databases", "muse": "MUSE",
}

# Modules that cannot be imported, and are therefore left out of the API reference until they are fixed.
UNIMPORTABLE = {
}


# -- discovery of the algorithm classes ------------------------------------------------------------------------------
# The documentation tools, the docstring lint, the validity constraints and PAMI.agent's registry find the algorithms
# in the same way: by parsing the source files, without importing them. A public class is an algorithm if it defines a
# mining entry point (mine, startMine, Mine or run) or if a base class of the same module or package does, so that a
# class whose name differs from its file (SPPGrowthDump.py defines SPPGrowth) or that lies deeper than
# PAMI/<family>/<variant>/ (periodicFrequentPattern/topk/kPFPMiner/kPFPMiner.py) is found too.
import ast as _ast
from pathlib import Path as _Path

_REPOSITORY = _Path(__file__).resolve().parents[1]
ENTRY = {"mine", "startMine", "Mine", "run"}


def _definesEntry(module, name):
    """True if the class ``name`` of the PAMI module ``module`` defines a mining entry point."""
    path = _REPOSITORY.joinpath(*module.split(".")).with_suffix(".py")
    try:
        tree = _ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return False
    return any(isinstance(n, _ast.ClassDef) and n.name == name and
               any(isinstance(m, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and m.name in ENTRY for m in n.body)
               for n in tree.body)


def algorithms(path):
    """Return the public algorithm classes defined in ``path``."""
    try:
        tree = _ast.parse(path.read_text(encoding="utf-8"))
    except SyntaxError:
        return []
    classes = {n.name: n for n in tree.body if isinstance(n, _ast.ClassDef)}
    # public classes imported from another PAMI module: a subclass of one of them is an algorithm under a former name
    imported = {a.asname or a.name: n.module for n in tree.body if isinstance(n, _ast.ImportFrom) and n.module
                and n.module.startswith("PAMI.") for a in n.names}

    def isAlgorithm(node, seen=()):
        if any(_ast.unparse(b).split(".")[-1] == "Thread" for b in node.bases):   # worker threads of a miner
            return False
        if any(isinstance(m, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and m.name in ENTRY for m in node.body):
            return True
        for b in node.bases:
            name = _ast.unparse(b).split(".")[-1]
            if name.startswith("_") and name not in classes:   # abstract or shared bases such as _frequentPatterns
                return True
            if name in imported and name not in classes and imported[name].rsplit(".", 1)[-1] == name:
                return True                                     # e.g. class GFSP_Miner(GFSPminer)
            if name in imported and name not in classes and _definesEntry(imported[name], name):
                return True                                     # e.g. class FPGrowth(FrequentPatternMiner)
            if name in classes and name not in seen and isAlgorithm(classes[name], seen + (name,)):
                return True
        return False

    return [n for n in classes if not n.startswith("_") and isAlgorithm(classes[n])]


def modules(folder, recursive=False):
    files = folder.rglob("*.py") if recursive else folder.glob("*.py")
    for f in sorted(files, key=lambda p: str(p).lower()):
        if "__pycache__" in f.parts:
            continue
        if f.stem.startswith("_") or f.stem in ("abstract",) or "_old" in f.stem or " " in f.stem:
            continue
        if ".".join(f.relative_to(_REPOSITORY).with_suffix("").parts) in UNIMPORTABLE:
            continue
        yield f
