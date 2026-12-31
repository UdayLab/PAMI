"""Tests of the programs that draw graphs: they check the data and the labels in the figures, not only that they run."""

import importlib
import os
import re
import subprocess
import sys

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402
import plotly.graph_objects as go                    # noqa: E402
import plotly.io as pio                              # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:.*non-interactive.*")

GRAPHS = "t # 0\nv 0 7\nv 1 8\nv 2 7\ne 0 1 5\ne 1 2 6\nt # 4\nv 0 1\nv 1 3\ne 0 1 5\n"
PATTERNS = {("bread",): 5, ("milk",): 4, ("butter",): 3, ("bread", "milk"): 4, ("bread", "butter"): 3}


@pytest.fixture(autouse=True)
def shown(tmp_path, monkeypatch):
    """Work in an empty folder, collect the plotly figures instead of opening a browser, and check that the global
    settings of matplotlib and plotly are the same after the test."""
    monkeypatch.chdir(tmp_path)
    figures = []
    monkeypatch.setattr(go.Figure, "show", lambda self, *a, **k: figures.append(self))
    plt.close("all")
    settings, template, templates = dict(matplotlib.rcParams), pio.templates.default, set(pio.templates)
    yield figures
    plt.close("all")
    assert dict(matplotlib.rcParams) == settings
    assert (pio.templates.default, set(pio.templates)) == (template, templates)


def _get(module, name=None):
    return getattr(importlib.import_module("PAMI.extras." + module), name or module.split(".")[-1])


def _write(name, text):
    with open(name, "w") as f:
        f.write(text)
    return name


def _isImage(name):
    with open(name, "rb") as f:
        start = f.read(300)
    kind = os.path.splitext(name)[1]
    return {".png": start.startswith(b"\x89PNG"), ".pdf": start.startswith(b"%PDF"), ".svg": b"<svg" in start
            or b"<?xml" in start}[kind]


def _line(axes, number=0):
    return [list(values) for values in axes.lines[number].get_data()]


# ---------------------------------------------------------------- the common style

def test_style_leaves_changed_settings_of_the_user():
    style = _get("graph._style", "figureStyle")
    with matplotlib.rc_context({"font.size": 23, "axes.grid": True}):
        with style():
            assert matplotlib.rcParams["font.size"] == 11
        assert matplotlib.rcParams["font.size"] == 23
        assert matplotlib.rcParams["axes.grid"] is True


def test_figure_is_readable_with_a_dark_style_of_the_user():
    with plt.style.context("dark_background"):
        graph = _get("graph.plotLineGraphFromDictionary")({1: 2, 2: 1}, title="t")
        graph.save("dark.png")
    assert graph.figure.get_facecolor() == (1, 1, 1, 1)
    assert graph.axes.title.get_color() == "#1A1A1A"
    assert {label.get_color() for label in graph.axes.get_xticklabels()} == {"#1A1A1A"}


def test_series_differ_in_more_than_colour():
    seriesStyle = _get("graph._style", "seriesStyle")
    assert len({tuple(seriesStyle(k)[key] for key in ("color", "marker", "linestyle")) for k in range(28)}) == 28
    assert len({seriesStyle(k)["marker"] for k in range(7)}) == 7


@pytest.mark.parametrize("counts,expected", [([3], (2.5, 3.5, 1)), ([2, 6], (1.5, 6.5, 1)), ([0, 99], (-0.5, 101.5, 3))])
def test_count_bins_cover_all_counts(counts, expected):
    assert _get("graph._style", "countBins")(counts) == expected


# ---------------------------------------------------------------- database statistics

TRANSACTIONS = "a\tb\nb\tc\td\na\tb\tc\nb\n"
RANGES = ("Item frequency (upper bound of the range)", "Number of items")
RANKS = ("Item rank", "Frequency (number of transactions)")
LENGTHS = ("Transaction length (number of items)", "Number of transactions")
SEQUENCES = ("Sequence length (number of items)", "Number of sequences")
# frequencies: b 4, a 2, c 2, d 1
RANGE_DATA = [[1, 2, 3, 4], [1, 2, 0, 1]]
RANK_DATA = [[1, 2, 3, 4], [4, 2, 2, 1]]
LENGTH_DATA = [[1, 2, 3], [1, 1, 2]]


def _temporal(text):
    return "".join(f"{k}\t{line}\n" for k, line in enumerate(text.splitlines(), start=1))


def _valued(text, separator=":"):
    return "".join(line + separator + "\t".join("1" for _ in line.split("\t")) + "\n" for line in text.splitlines())


STATISTICS = [
    ("dbStats.GeoreferencedTransactionalDatabase", None, TRANSACTIONS, RANK_DATA, RANKS, LENGTHS),
    ("stats.TransactionalDatabase", None, TRANSACTIONS, RANK_DATA, RANKS, LENGTHS),
    ("dbStats.TemporalDatabase", None, _temporal(TRANSACTIONS), RANGE_DATA, RANGES, LENGTHS),
    ("dbStats.GeoreferencedTemporalDatabase", None, _temporal(TRANSACTIONS), RANGE_DATA, RANGES, LENGTHS),
    ("stats.temporalDatabase", None, _temporal(TRANSACTIONS), RANGE_DATA, RANGES, LENGTHS),
    ("dbStats.UncertainTransactionalDatabase", None, _valued(TRANSACTIONS), RANGE_DATA, RANGES, LENGTHS),
    ("dbStats.UncertainTemporalDatabase", None, _valued(_temporal(TRANSACTIONS)).replace(":1\t", ":"), RANGE_DATA, RANGES,
     LENGTHS),
    ("dbStats.UtilityDatabase", None, _valued(TRANSACTIONS, ":9:"), RANGE_DATA, RANGES, LENGTHS),
    ("stats.utilityDatabase", None, _valued(TRANSACTIONS, ":9:"), RANGE_DATA, RANGES, LENGTHS),
    ("dbStats.FuzzyDatabase", None, _valued(TRANSACTIONS), RANGE_DATA, RANGES, LENGTHS),
    ("dbStats.SequentialDatabase", None, TRANSACTIONS, RANGE_DATA, RANGES, SEQUENCES),
    ("dbStats.seqentialDatabase", "sequentialDatabase", TRANSACTIONS.replace("\n", "\t-1\t-2\n"), RANGE_DATA, RANGES,
     SEQUENCES),
]


@pytest.mark.parametrize("module,name,text,items,itemLabels,lengthLabels", STATISTICS, ids=[row[0] for row in STATISTICS])
def test_statistics_graphs(module, name, text, items, itemLabels, lengthLabels):
    stats = _get(module, name)(_write("db.txt", text))
    stats.run()
    assert stats.plotGraphs(oFile="statistics.png") is None
    assert _isImage("statistics_frequency.png") and _isImage("statistics_length.png")
    first, second = [plt.figure(number).axes[0] for number in plt.get_fignums()]
    assert _line(first) == items
    assert (first.get_xlabel(), first.get_ylabel()) == itemLabels
    assert _line(second) == LENGTH_DATA
    assert (second.get_xlabel(), second.get_ylabel()) == lengthLabels
    assert first.get_ylim()[0] == second.get_ylim()[0] == 0
    second.figure.canvas.draw()
    assert all(float(tick).is_integer() for tick in [*second.get_xticks(), *second.get_yticks()])


def test_statistics_graphs_of_multiple_time_series():
    stats = _get("dbStats.MultipleTimeSeriesFuzzyDatabaseStats")(_write("m.txt", "1\t2:a\tb:0.25\t0.5\n1:a:0.5\n"))
    stats.run()
    stats.plotGraphs()
    first, second = [plt.figure(number).axes[0] for number in plt.get_fignums()]
    assert _line(first) == [[1, 2], [0.75, 0.5]]
    assert first.get_ylabel() == "Fuzzy frequency (sum of the memberships)"
    assert _line(second) == [[1, 2], [1, 1]]


def test_statistics_graphs_of_sequences_rank_the_items_by_frequency():
    stats = _get("stats.sequentialDatabase")(_write("s.txt", "a b -1 b -2\nc b -1 c -2\n"))
    stats.run()
    stats.plotGraphs(oFile="s.svg")
    assert _isImage("s_frequency.svg") and _isImage("s_sequenceLength.svg") and _isImage("s_subsequenceLength.svg")
    items, sequences, subsequences = [plt.figure(number).axes[0] for number in plt.get_fignums()]
    assert _line(items) == [[1, 2, 3], [3, 2, 1]]                    # b 3, c 2, a 1; a comes first in the file
    assert _line(sequences) == [[2], [2]]
    assert _line(subsequences) == [[1, 2], [2, 2]]


def test_statistics_graphs_of_transactions_with_plotly(shown):
    stats = _get("dbStats.TransactionalDatabase")(_write("t.txt", TRANSACTIONS))
    stats.run()
    assert stats.plotGraphs(allTicks=True, oFile="t.html") is None
    items, lengths = shown
    assert [list(items.data[0].x), list(items.data[0].y)] == RANK_DATA
    assert list(items.data[0].hovertext) == ["b", "a", "c", "d"]
    assert items.layout.yaxis.title.text == RANKS[1]
    assert [list(lengths.data[0].x), list(lengths.data[0].y)] == LENGTH_DATA
    assert list(lengths.layout.xaxis.tickvals) == [1, 2, 3]
    assert os.path.exists("t_frequency.html") and os.path.exists("t_length.html")
    stats.plotGraphs(interactive=True, minSup=2, patternCount=6, oFile="i.html")
    assert os.path.exists("i_frequency.html") and os.path.exists("i_length.html")


@pytest.mark.parametrize("module", ["dbStats.UtilityDatabase", "dbStats.GeoreferencedTransactionalDatabase",
                                    "stats.sequentialDatabase", "dbStats.FuzzyDatabase"])
def test_statistics_programs_need_no_separator(module):
    text = {"dbStats.UtilityDatabase": "a\tb:3:1\t2\n", "dbStats.FuzzyDatabase": "a\tb:1\t1\n",
            "stats.sequentialDatabase": "a b -1 a -2\n"}.get(module, "a\tb\n")
    _write("db.txt", text)
    environment = {**os.environ, "MPLBACKEND": "Agg"}
    run = [sys.executable, "-m", "PAMI.extras." + module]
    result = subprocess.run([*run, "db.txt"], env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0 and ":" in result.stdout, result.stderr
    result = subprocess.run(run, env=environment, capture_output=True, text=True, timeout=120)
    assert result.returncode == 1 and "Usage" in result.stdout


def test_symbol_frequencies():
    stats = _get("stats.SymbolicSequentialDatabase")(_write("dna.txt", "ACGT\nAA $$\n"))
    stats.run()
    figure = stats.plotGraphs(oFile="symbols.pdf", show=False)
    assert _isImage("symbols.pdf") and plt.get_fignums() == []
    axes = figure.axes[0]
    assert [bar.get_height() for bar in axes.patches] == [3, 2, 1, 1, 1, 1]
    assert [label.get_text() for label in axes.get_xticklabels()] == ["A", r"\$", "C", "G", "T", "' '"]


# ---------------------------------------------------------------- graph databases

def test_vertex_and_edge_distributions(shown):
    stats = _get("stats.graphDatabase")(_write("g.txt", GRAPHS))
    for method, counts in ((stats.plotNodeDistribution, {2: 1, 3: 1}), (stats.plotEdgeDistribution, {1: 1, 2: 1})):
        assert method() is None
        axes = plt.gcf().axes[0]
        assert {bar.get_x() + bar.get_width() / 2: bar.get_height() for bar in axes.patches} == counts
        assert axes.get_ylabel() == "Number of graphs"
        method(interactive=True, oFile="d.html")
        histogram = shown[-1].data[0]
        assert sorted(histogram.x) == sorted(counts)
        assert (histogram.xbins.start, histogram.xbins.size) == (min(counts) - 0.5, 1)
    assert isinstance(stats.plotNodeDistribution(show=False, oFile="d.svg"), plt.Figure) and _isImage("d.svg")


def test_all_graphs_of_a_database(shown):
    database = _get("visualize.graphs", "graphDatabase")(_write("g.txt", GRAPHS))
    database.savefig("graphs.png")
    assert _isImage("graphs.png") and plt.get_fignums() == []
    assert database.plot() is None
    axes = plt.gcf().axes
    assert [a.get_title() for a in axes] == ["Frequent Subgraph 1", "Frequent Subgraph 2"]
    assert sorted(text.get_text() for text in axes[0].texts) == ["5", "6", "7", "7", "8"]
    assert sorted(text.get_text() for text in axes[1].texts) == ["1", "3", "5"]
    figures = database.plot(interactive=True, oFile="g.html", show=False)
    assert shown == [] and os.path.exists("g_1.html") and os.path.exists("g_2.html")
    edges, edgeLabels, vertices = figures[0].data
    assert list(edges.x).count(None) == 2 and edgeLabels.text == ("5", "6") and vertices.text == ("7", "8", "7")


def test_one_graph_of_a_database(capsys):
    database = _get("graph.graphTransactionExtras", "GraphTransactionExtras")(_write("g.txt", GRAPHS))
    plt.figure().add_subplot().plot([1, 2])
    figure = database.plotGraphById(4, show=False, oFile="graph.png")
    assert _isImage("graph.png") and len(plt.get_fignums()) == 1             # the open figure is not drawn over
    assert sorted(text.get_text() for text in figure.axes[0].texts) == ["1", "3", "5"]
    assert database.plotGraphById(9) is None and "not found" in capsys.readouterr().out


def test_generator_program_with_the_format_that_cannot_be_plotted():
    result = subprocess.run([sys.executable, "-m", "PAMI.extras.syntheticDataGenerator.certainGraphTransactions", "2", "4",
                             "3", "2", "2", "g.txt", "new"], env={**os.environ, "MPLBACKEND": "Agg"},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------- patterns

def test_line_graph_of_a_dictionary():
    lineGraph = _get("graph.plotLineGraphFromDictionary")
    graph = lineGraph({3: 0.5, 1: 0.25}, title="T", xlabel="x", ylabel="y", allTicks=True)
    assert _line(graph.axes) == [[1, 3], [0.25, 0.5]] and list(graph.axes.get_xticks()) == [1, 3]
    assert (graph.axes.get_title(), graph.axes.get_xlabel(), graph.axes.get_ylabel()) == ("T", "x", "y")
    graph.save("line.pdf")
    assert _isImage("line.pdf")
    assert lineGraph({k: k for k in range(500)}).axes.lines[0].get_marker() == "None"
    assert lineGraph({}).x == []
    interactive = lineGraph({"a": 2, "b": 1}, interactive=True)
    assert interactive.figure.data[0].y == (2, 1)
    with pytest.raises(ValueError):
        interactive.save("line.png")


def test_number_of_patterns_per_size():
    chart = _get("graph.plotFrequentPatternSetsGraph")(PATTERNS)
    assert chart.plot() is None
    axes = plt.gcf().axes[0]
    assert [bar.get_height() for bar in axes.patches] == [3, 2]
    assert [label.get_text() for label in axes.get_xticklabels()] == ["1", "2"]
    assert [text.get_text() for text in axes.texts] == ["3", "2"]
    count = len(plt.get_fignums())
    chart.save("sizes.png")
    assert _isImage("sizes.png") and len(plt.get_fignums()) == count
    assert _get("graph.plotFrequentPatternSetsGraph")({}).plot() is None


def test_heat_map_of_counts():
    heatMap = _get("graph.plotItemCooccurrenceHeatmap")(PATTERNS)
    axes = heatMap.plot(show=False, oFile="map.svg").axes[0]
    assert _isImage("map.svg")
    assert np.array_equal(axes.images[0].get_array(), [[5, 4, 3], [4, 4, 0], [3, 0, 3]])
    assert [label.get_text() for label in axes.get_yticklabels()] == ["bread", "milk", "butter"]
    assert [text.get_text() for text in axes.texts] == ["5", "4", "3", "4", "4", "3", "3"]
    assert axes.texts[0].get_color() == "white"                                 # readable on the darkest cell


def test_heat_map_of_proportions_and_string_patterns(capsys):
    heatMap = _get("graph.plotItemCooccurrenceHeatmap")({"a": 0.5, "b": 0.375, "a\tb": 0.25})
    axes = heatMap.plot(show=False).axes[0]
    assert [text.get_text() for text in axes.texts] == ["0.5", "0.25", "0.25", "0.375"]
    heatMap.getStatistics()
    assert "Strongest pair: a & b (support 0.25)" in capsys.readouterr().out


def test_association_rules():
    rules = pd.DataFrame({"Support": [0.8, 0.6], "Confidence": [1.0, 0.5], "Lift": [1.25, 0.9]})
    scatter = _get("graph.plotAssociationRuleScatter")(rules)
    figure = scatter.plot(show=False)
    points = figure.axes[0].collections[0]
    assert points.get_offsets().tolist() == [[0.8, 1.0], [0.6, 0.5]] and points.get_array().tolist() == [1.25, 0.9]
    assert [a.get_ylabel() for a in figure.axes] == ["Confidence", "Lift"]
    scatter.save("rules.png")
    assert _isImage("rules.png") and plt.get_fignums() == []
    with pytest.warns(UserWarning):
        assert _get("graph.plotAssociationRuleScatter")(pd.DataFrame()).plot() is None


RESULTS = pd.DataFrame({"algorithm": ["B", "B", "B", "A", "A"], "minSup": [3, 1, 2, 2, 1], "patterns": [1, 9, 4, 4, 9],
                        "runtime": [0.1, 0.9, 0.4, 0.5, 1.0], "memoryRSS": [2e8, 4e8, 3e8, 3e8, 5e8]})


def test_results_of_experiments_with_matplotlib(capsys):
    graphs = _get("graph.PlotLineGraphs4DataFrame")(RESULTS)
    assert graphs.plot(yaxis="runtime") is None
    axes = plt.gcf().axes[0]
    assert _line(axes, 0) == [[1, 2, 3], [0.9, 0.4, 0.1]]                     # sorted by minSup
    assert _line(axes, 1) == [[1, 2], [1.0, 0.5]]
    assert [text.get_text() for text in axes.get_legend().get_texts()] == ["B", "A"]
    assert (axes.get_xlabel(), axes.get_ylabel(), axes.get_title()) == ("minSup", "runtime (s)", "runtime vs minSup")
    figure = graphs.plot(yaxis="memoryRSS", show=False, title="Memory", width=5, height=3)
    axes = figure.axes[0]
    figure.canvas.draw()
    assert axes.get_ylabel() == "memoryRSS (bytes)" and tuple(figure.get_size_inches()) == (5, 3)
    assert "400M" in [label.get_text() for label in axes.get_yticklabels()]
    graphs.save(RESULTS, "minSup", "patterns", "algorithm", "patterns.pdf")
    assert _isImage("patterns.pdf") and "Graph saved as patterns.pdf!" in capsys.readouterr().out
    assert RESULTS["minSup"].tolist() == [3, 1, 2, 2, 1]


def test_results_of_experiments_with_plotly(shown):
    graphs = _get("graph.DF2Fig")(RESULTS)
    assert graphs.plot("minSup", "runtime") is None
    graphs.plot("minSup", "memoryRSS", algorithm="algorithm", oFile="memory.html")
    first, second = shown
    assert [(trace.name, list(trace.x), list(trace.y)) for trace in first.data] == [
        ("B", [1, 2, 3], [0.9, 0.4, 0.1]), ("A", [1, 2], [1.0, 0.5])]
    assert first.layout.yaxis.title.text == "runtime (s)" and second.layout.yaxis.title.text == "memoryRSS (bytes)"
    assert len({trace.marker.symbol for trace in first.data}) == 2 and os.path.exists("memory.html")
    assert isinstance(graphs.plot("minSup", "runtime", show=False), go.Figure) and len(shown) == 2


def test_image_of_a_plotly_figure_without_kaleido(monkeypatch):
    monkeypatch.setitem(sys.modules, "kaleido", None)
    with pytest.raises(ImportError, match="kaleido"):
        _get("graph.DF2Fig")(RESULTS).plot("minSup", "runtime", oFile="r.png")


def test_sorted_pattern_frequencies(shown):
    draw = _get("graph.sortedPatternFrequencyGraph", "generateSortedPatternFrequencyGraph")
    database = _write("t.txt", "a\tb\na\tb\na\tc\na\n")
    assert draw(database, algorithm="FPGrowth", minSupList=[2, 1]) is None
    wide, narrow = shown[0].data                                # the longer list is behind and wider
    assert (wide.name, list(wide.y), list(wide.x)) == ("minSup = 1", [4, 2, 2, 1, 1], [1, 2, 3, 4, 5])
    assert (narrow.name, list(narrow.y)) == ("minSup = 2", [4, 2, 2])
    assert wide.line.width > narrow.line.width and wide.line.color != narrow.line.color
    assert wide.text[0] == "{a}" and {"{a, b}", "{b, a}"} & set(wide.text)
    assert isinstance(draw(database, algorithm="FPGrowth", minSupList=[2], show=False), go.Figure) and len(shown) == 1


# ---------------------------------------------------------------- LaTeX

def test_latex_names_are_escaped():
    code = _get("graph.Results2Latex")()
    results = pd.DataFrame({"algorithm": ["A_1", "50%"], "min_sup": [1, 2], "patterns": [3, 1]})
    code.generateLatexCode(results, "min_sup", "patterns", "algorithm")
    assert r"\addlegendentry{A\_1}" in code.latexCode and r"\addlegendentry{50\%}" in code.latexCode
    assert r"{min\_sup}" in code.latexCode and "(1,3)" in code.latexCode
    other = _get("graph.DF2Tex")()
    other.generateLatexCode(results, "min_sup", "patterns", "algorithm")
    assert other.latexCode == code.latexCode


# ---------------------------------------------------------------- maps and points

@pytest.mark.parametrize("module,suffix", [("graph.visualizePatterns", ""), ("graph.visualizeFuzzyPatterns", ".L")])
def test_map_of_patterns(module, suffix, shown, capsys):
    _write("p.txt", f"Point(1 2){suffix}:3\nPoint(139 35){suffix}\tPoint(141 -37){suffix}:12\n")
    assert _get(module)("p.txt", 5).visualize(oFile="map.html") is None
    figure = shown[0]
    assert [(trace.name, list(trace.lon), list(trace.lat)) for trace in figure.data] == [
        ("1 (support 12)", [139, 141], [35, -37]), ("2 (support 3)", [1], [2])]
    assert figure.data[0].marker.color != figure.data[1].marker.color and figure.data[0].marker.size == 20
    subplot = figure.layout.map if "map" in figure.layout else figure.layout.mapbox
    assert (subplot.center.lat, subplot.center.lon, subplot.zoom) == (-1, 71, 3)        # not the point (0, 0)
    assert (figure.layout.width, figure.layout.height) == (1500, 1000) and os.path.exists("map.html")
    assert "1\tPoint(139 35)" in capsys.readouterr().out


@pytest.mark.parametrize("module,first", [("plotPointOnMap", [50.5, 4.5]), ("plotPointOnMap_dump", [4.5, 50.5])])
def test_folium_map(module, first):
    folium = pytest.importorskip("folium")
    patterns = {"Point(50.5 4.5)\tPoint(51.5 -0.1)": 3, **{f"Point({k} {k})": 1 for k in range(1, 20)}}
    result = _get(module, "plotPointOnMap")(patterns, k=20).plotPointInMap()
    circles = [child for child in result._children.values() if isinstance(child, folium.CircleMarker)]
    assert circles[0].location == first and len(circles) == 21
    page = result.get_root().render()
    assert "Pattern 1<br>" in page and "Pattern 1.0" not in page and "fitBounds" in page
    colors = set(re.findall(r'"fillColor": "([^"]*)"', page))
    assert len(colors) == 7 and all(re.fullmatch("#[0-9A-F]{6}", color) for color in colors)
    assert "fitBounds" not in _get(module, "plotPointOnMap")({}).plotPointInMap().get_root().render()


def test_scatter_plot_uses_its_own_figure(capsys):
    _get("graph.plotLineGraphFromDictionary")({1: 1, 2: 2})
    scatter = _get("scatterPlotSpatialPoints")(_write("p.txt", "1\t2\n1\t4\n-3\t0.5\n"))
    assert scatter.scatterPlotSpatialPoints() is None
    first, second = [plt.figure(number).axes[0] for number in plt.get_fignums()]
    assert len(first.collections) == 0
    assert second.collections[0].get_offsets().tolist() == [[1, 2], [1, 4], [-3, 0.5]]
    figure = scatter.scatterPlotSpatialPoints(xlabel="Longitude (degrees)", oFile="points.png", show=False)
    assert figure.axes[0].get_xlabel() == "Longitude (degrees)" and _isImage("points.png")
    assert "Scatter Plot is generated" in capsys.readouterr().out
