"""PAMI interface shared by the vertical miners of geo-referenced frequent patterns (GFPs) of the GeoVert framework:
GFPBitDFS, GFPCBitDFS, GFPTidDFS and their improved versions GFPBitDFSPlus, GFPCBitDFSPlus, GFPTidDFSPlus.

The constructor, the input formats (file, URL or DataFrame) and the output methods are those of FSPGrowth, and all
miners output exactly the GFPs and supports of FSPGrowth. Local text files are read directly by the miners; any other
input (another file format, a URL or a DataFrame) is first read by FSPGrowth's reader and written to temporary files in the same format."""
import os
import tempfile
from PAMI import _databaseIO as _dbIO
from PAMI._parameterNames import deprecatedAttributes as _deprecatedAttributes
from PAMI.georeferencedFrequentPattern.basic.FSPGrowth import FSPGrowth, _ab


@_deprecatedAttributes(phases='_phases')
class _GFPVerticalMiner(FSPGrowth):
    _engine = None          # class of the miner in _gfpVerticalCore or _gfpVerticalParCore
    _label = ""

    def __init__(self, iFile, nFile, minSup, sep="\t", **options):
        super().__init__(iFile, nFile, minSup, sep)
        self._options = options
        self._phases = {}

    @staticmethod
    def _isLocalFile(f):
        return isinstance(f, str) and not _ab._validators.url(f) and os.path.isfile(f) and _dbIO.isTextFile(f)

    def _minSupArgument(self):
        """An int is a count and a float a proportion of the transactions, as in FSPGrowth."""
        v = self._minSupInput
        if isinstance(v, str):
            v = float(v) if "." in v else int(v)
        return v

    def _materialize(self, tmp):
        """Read a URL or DataFrame input with FSPGrowth's reader and write it to tab-separated files in tmp."""
        tdb, nb = self._iFile, self._nFile
        if not self._isLocalFile(tdb):
            self._creatingItemSets()
            tdb = os.path.join(tmp, "transactions.txt")
            with open(tdb, "w", encoding="utf-8") as f:
                for t in self._Database:
                    f.write("\t".join(t) + "\n")
        if not self._isLocalFile(nb):
            self._mapNeighbours()
            nb = os.path.join(tmp, "neighbours.txt")
            with open(nb, "w", encoding="utf-8") as f:
                for item, ns in self._neighbourList.items():
                    f.write("\t".join([item] + [y for y in ns if y != item]) + "\n")
        return tdb, nb

    def mine(self):
        """Mine the complete set of GFPs and their supports."""
        self._resetCandidatePatterns()
        self._startTime = _ab._time.time()
        self._finalPatterns = {}
        if self._iFile is None:
            raise Exception("Please enter the file path or file name:")
        local = self._isLocalFile(self._iFile) and self._isLocalFile(self._nFile)
        with tempfile.TemporaryDirectory() as tmp:
            if local:
                tdb, nb, sep = self._iFile, self._nFile, self._sep
            else:
                (tdb, nb), sep = self._materialize(tmp), "\t"
            m = self._engine(tdb, nb, self._minSupArgument(), sep, **self._options)
            store = self._candidatePatterns
            m.keep = store.patterns is not None
            m.mine()
        # the candidates of the engine: the items of the database, then the joins whose support is computed
        if m.keep:
            self._recordCandidates(m.candidatePatterns)
        else:
            store.count += m.itemCandidates + m.candidates
        self._lno = m.n
        self._minSup = m.minSup
        self._finalPatterns = m.getPatterns()
        self._phases = getattr(m, "phases", {})
        self._endTime = _ab._time.time()
        process = _ab._psutil.Process(_ab._os.getpid())
        self._memoryUSS = process.memory_full_info().uss
        self._memoryRSS = process.memory_info().rss
        print("Geo-referenced frequent patterns successfully generated using " + self._label)

    def startMine(self):
        """Mine the complete set of GFPs and their supports (same as mine())."""
        self.mine()
