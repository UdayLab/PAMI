# GFP-BitDFS+ (improved GFP-BitDFS): given a transactional database and a neighbourhood file, discovers the complete set of geo-referenced
# frequent patterns (GFPs), that is, the sets of pairwise neighbouring items whose support is at least minSup.
#
# It is an algorithm of the Geo-referenced Vertical mining framework (GeoVert): the frequent items are ordered by
# increasing support, every item keeps only its neighbours that follow it, and two members of an equivalence class
# are joined only if they are neighbours, so that every GFP is enumerated exactly once and the number of joins is at
# most the largest number of such neighbours times the number of GFPs. In GFPBitDFSPlus, GFP-BitDFS with class-local re-indexing (the class of x is mined in the transactions of x renumbered 0..sup(x)-1),
#   galloping projection, Numba-compiled kernels on 64-bit words with hardware population count, zero-word trimming,
#   early abandonment, an explicit-stack search and independent classes on several threads.
#
#   Requires numba (pip install numba). The compiled kernels are cached after the first call.
#
# **Importing this algorithm into a python program**
# -------------------------------------------------------
#
#             from PAMI.georeferencedFrequentPattern.basic import GFPBitDFSPlus as alg
#
#             obj = alg.GFPBitDFSPlus("sampleTDB.txt", "sampleN.txt", 5, threads=4)
#
#             obj.mine()
#
#             patterns = obj.getPatterns()
#
#             print("Total number of GFPs:", len(patterns))
#
#             obj.save("outFile.txt")
#
#             print("Total Memory in USS:", obj.getMemoryUSS())
#
#             print("Total Memory in RSS", obj.getMemoryRSS())
#
#             print("Total ExecutionTime in seconds:", obj.getRuntime())
#
# minSup is a count (int) or a proportion of the transactions (float), as in FSPGrowth, and the output (patterns and
# supports) equals that of FSPGrowth.
#
# Reference: P. Veena and R. Uday Kiran, "GeoVert: Neighborhood-Restricted Vertical Mining of Geo-referenced Frequent
# Patterns in Very Large Spatiotemporal Databases" (manuscript).

from PAMI.georeferencedFrequentPattern.basic._gfpVerticalBase import _GFPVerticalMiner, _ab
from PAMI.georeferencedFrequentPattern.basic._gfpVerticalParCore import GFPBitDFSPlus as _Engine


class GFPBitDFSPlus(_GFPVerticalMiner):
    """
    :Description: GFP-BitDFS+ (improved GFP-BitDFS), a vertical miner of geo-referenced frequent patterns of the GeoVert framework.

    :param iFile: str or DataFrame: input transactional database (file, URL or DataFrame, as in FSPGrowth)
    :param nFile: str or DataFrame: neighbourhood file: every line holds an item followed by its neighbours
    :param minSup: int or float: minimum support as a count (int) or as a proportion of the transactions (float)
    :param sep: str: separator of the items in a line (default: tab)
    """
    _engine = _Engine
    _label = "GFPBitDFSPlus"

    def __init__(self, iFile, nFile, minSup, sep="\t", threads=None):
        """threads: number of threads (default: environment variable GFP_THREADS or 1)."""
        super().__init__(iFile, nFile, minSup, sep, threads=threads)


if __name__ == "__main__":
    if len(_ab._sys.argv) in (5, 6):
        _ap = GFPBitDFSPlus(*_ab._sys.argv[1:2], *_ab._sys.argv[3:5], *(_ab._sys.argv[5:6] or ["\t"]))
        _ap.mine()
        print("Total number of GFPs:", len(_ap.getPatterns()))
        _ap.save(_ab._sys.argv[2])
        print("Total Memory in USS:", _ap.getMemoryUSS())
        print("Total Memory in RSS", _ap.getMemoryRSS())
        print("Total ExecutionTime in seconds:", _ap.getRuntime())
    else:
        print("Usage: GFPBitDFSPlus.py <inputFile> <outputFile> <neighbourFile> <minSup> [<separator>]")
