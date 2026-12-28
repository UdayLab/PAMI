"""A threshold given as a proportion must give the same patterns as the count it stands for."""

import ast
import importlib
from pathlib import Path

import pytest

import PAMI
from PAMI._thresholds import proportion

# 0.07 * 100 is 7.000000000000001 in floating point
ROWS = [("a", "b") if row < 7 else ("a",) for row in range(100)]
CRISP = ["frequentPattern.basic.FPGrowth", "frequentPattern.basic.ECLAT", "frequentPattern.basic.Apriori",
         "frequentPattern.basic.ECLATbitset", "frequentPattern.closed.CHARM", "frequentPattern.maximal.MaxFPGrowth"]
TIMED = ["periodicFrequentPattern.basic.PFPGrowth", "periodicFrequentPattern.basic.PFPGrowthPlus",
         "periodicFrequentPattern.basic.PFECLAT", "periodicFrequentPattern.basic.PSGrowth",
         "periodicFrequentPattern.closed.CPFPMiner", "periodicFrequentPattern.maximal.MaxPFGrowth"]


def test_products_are_exact():
    assert 0.07 * 100 != 7 and proportion(0.07, 100) == 7
    assert proportion(0.29, 100) == 29 and proportion(0.003, 1000) == 3 and proportion(0.25, 10) == 2.5
    for count in range(1, 1000):
        assert proportion(count / 1000, 1000) == count
    assert proportion(float("inf"), 10) == float("inf") and proportion(3, 10) == 30


@pytest.mark.parametrize("name", CRISP + TIMED)
def test_proportion_and_count_give_the_same_patterns(name, tmp_path):
    database = tmp_path / "database.txt"
    database.write_text("".join("\t".join(([str(row + 1)] if name in TIMED else []) + list(items)) + "\n"
                                for row, items in enumerate(ROWS)))
    miner = getattr(importlib.import_module(f"PAMI.{name}"), name.rsplit(".", 1)[1])
    found = []
    for minSup in (7, 0.07):
        run = miner(str(database), minSup, *([100] if name in TIMED else []))
        run.mine()
        found.append(run.getPatterns())
    assert found[0] == found[1] and any("b" in str(pattern) for pattern in found[0])


def test_no_miner_multiplies_a_threshold_by_a_size_itself():
    wrong = []
    for path in Path(PAMI.__file__).parent.rglob("*.py"):
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(function, ast.FunctionDef) and function.name.strip("_").startswith("convert"):
                wrong += [f"{path}:{node.lineno}" for node in ast.walk(function)
                          if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and
                          any(isinstance(side, ast.Name) and side.id == "value" for side in (node.left, node.right))]
    assert not wrong
