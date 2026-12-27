"""Regression tests of the bug report for PAMI.extras: database generators and visualisation utilities (part extrasB).

Only the residual defects are covered here; the entries that had been fixed earlier are covered by test_extras1.py and
test_extras2.py.
"""

import ast
import importlib
import importlib.util
import pathlib
import signal
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def _inTmp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("module, cls, box", [
    ("generateDatabase.generateTemporalDatabase", "generateTemporalDatabase", ()),
    ("generateDatabase.generateSpatioTemporalDatabase", "generateTemporalDatabase", (0, 0, 5, 5)),
    ("syntheticDataGenerator.generateTemporal", "generateTemporal", ()),
    ("syntheticDataGenerator.generateSpatioTemporal", "generateSpatioTemporal", (0, 0, 5, 5)),
])
def test_integer_percentage_of_any_type_is_a_percentage(module, cls, box):
    generatorClass = getattr(importlib.import_module("PAMI.extras." + module), cls)
    values = [generatorClass(10, 2, 5, "o.txt", *box, percentage=p).percentage
              for p in (1, np.int64(1), np.int32(50), 0.25, 1.0, 40.0)]
    assert values == pytest.approx([0.01, 0.01, 0.5, 0.25, 1.0, 0.4])


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs SIGALRM")
def test_temporal_database_fractional_average_terminates():
    from PAMI.extras.syntheticDataGenerator.TemporalDatabase import TemporalDatabase

    def _expired(signum, frame):
        raise TimeoutError("TemporalDatabase.create() does not terminate")

    previous = signal.signal(signal.SIGALRM, _expired)
    signal.alarm(5)
    try:
        for databaseSize, average in ((3, 2.5), (7, 1.3), (4, 2.5)):
            generator = TemporalDatabase(databaseSize, average, 8)
            generator.create()
            lengths = [len(line) - 1 for line in generator.db]
            assert sum(lengths) == round(databaseSize * average)
            assert min(lengths) >= 1 and max(lengths) <= 8
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def test_private_utility_generator_prints_nothing_on_import():
    result = subprocess.run([sys.executable, "-c",
                             "import PAMI.extras.syntheticDataGenerator._syntheticUtilityDatabase"],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_plot_point_on_map_dump_reads_patterns_signs_and_many_colours():
    pytest.importorskip("folium")
    from PAMI.extras.plotPointOnMap_dump import plotPointOnMap
    patterns = pd.DataFrame({"Patterns": ["Point(100.25 10.5)", "Point(-0.1 51.5)\tPoint(151.2 -33.9)"]})
    mapper = plotPointOnMap(patterns, k=1)
    selected = mapper.findTopKPatterns()
    assert selected == [["Point(-0.1 51.5)", "Point(151.2 -33.9)"]]
    frame = mapper.convertPOINT(selected)
    assert frame["longitude"].tolist() == [-0.1, 151.2]
    assert frame["latitude"].tolist() == [51.5, -33.9]
    plotPointOnMap({f"Point({i} {i})": 1 for i in range(25)}, k=25).plotPointInMap()


def test_results2latex_has_no_example_code_in_a_string():
    source = pathlib.Path(importlib.util.find_spec("PAMI.extras.graph.Results2Latex").origin).read_text()
    strings = [node for node in ast.parse(source).body[1:]
               if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)]
    assert strings == []


def test_scatter_plot_missing_file_is_documented_and_raised():
    from PAMI.extras.scatterPlotSpatialPoints import scatterPlotSpatialPoints
    with pytest.raises(FileNotFoundError):
        scatterPlotSpatialPoints("missing.txt").scatterPlotSpatialPoints()
    assert "ends the program" not in scatterPlotSpatialPoints.__doc__
