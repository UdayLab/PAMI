"""The steps between a request and a recorded result: conditions, advice, recommendation, neighbourhoods and the record."""
import io
import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from PAMI.agent import _advise, _profile
from PAMI.agent._registry import registry
from PAMI.chat import _mining, _record, _request, _tools
from test_chat import add, chat, noModels, store  # noqa: F401 - fixtures

pytestmark = pytest.mark.pami_group("general")
ROOT = Path(__file__).resolve().parents[1]


def basket(rows=400, seed=1, timed=False):
    draw = random.Random(seed)
    lines = []
    for moment in range(1, rows + 1):
        items = [name for name, share in zip("abcdefgh", (.6, .5, .5, .4, .4, .3, .2, .1)) if draw.random() < share] or ["a"]
        lines.append("\t".join([str(moment)] * timed + items))
    return ("\n".join(lines) + "\n").encode()


def reader(**answer):
    return lambda prompt: json.dumps(answer)


def row(quote, name, value):
    return {"quote": quote, "name": name, "value": value}


# ---- the conditions of the user

def test_only_what_the_user_said_is_kept():
    text = "Find closed patterns that occur in at least 5% of the baskets, with 2 or more items, without beer."
    found = _request.read(reader(conditions=[
        row("at least 5%", "minSup", 0.05), row("2 or more items", "minLength", 2), row("without beer", "items", "-beer"),
        row("within 7 days", "maxPer", 7),                             # not in the message
        row("at least 5%", "minPS", 0.5),                              # another number
        row("at least 5%", "colour", 0.05), "nonsense", row("with wine", "items", "wine")], output="closed"), text)
    assert [(item["name"], item["value"]) for item in found["conditions"]] == [("minSup", 0.05), ("minLength", 2), ("items", "-beer")]
    assert found["output"] == "closed"
    assert _request.read(reader(conditions=[], output="maximal"), text)["output"] is None
    for reply in ("no JSON", '{"conditions": 5}', '{"conditions": [{"quote": 3}]}', "[]"):
        assert _request.read(lambda prompt, reply=reply: reply, text) == {"conditions": [], "output": None}


@pytest.mark.parametrize("name, value, kept", [("-fish", "fish", "-fish"), ("items", "fish", "-fish"), ("items", "-fish", "-fish")])
def test_an_unwanted_item_is_never_demanded(name, value, kept):
    found = _request.read(reader(conditions=[row("without fish", name, value)]), "Find patterns without fish.")
    assert [(item["name"], item["value"]) for item in found["conditions"]] == [("items", kept)]


def test_an_unclear_mixture_of_items_is_left_out():
    text = "Find patterns with tea but not with fish."
    assert not _request.read(reader(conditions=[row("with tea but not with fish", "items", "tea, fish")]), text)["conditions"]
    assert _request.read(reader(conditions=[row("with tea but not with fish", "items", "tea, -fish")]), text)["conditions"]


@pytest.mark.parametrize("value, used, status", [(0.05, 0.05, "expressed"), (0.05, 20, "expressed"), (0.05, 40, "other value"),
                                                 (20, 0.05, "expressed"), (20, 21, "other value"), (0.05, None, "not expressed")])
def test_a_share_and_its_count_are_the_same(value, used, status):
    entry = _mining.resolve("FPGrowth")
    rows = _request.compare({"conditions": [row("x", "minSup", value)], "output": None}, entry, {} if used is None else {"minSup": used}, 400)
    assert rows[0]["status"] == status and bool(_request.wrong(rows)) == (status != "expressed")


def test_a_share_of_a_period_is_no_count():
    rows = _request.compare({"conditions": [row("x", "maxPer", 0.5)]}, _mining.resolve("PFPGrowth"), {"maxPer": 200}, 400)
    assert rows[0]["status"] == "other value"


def test_conditions_hold_until_a_run_is_proposed():
    first = {"conditions": [row("5%", "minSup", 0.05)], "output": "closed"}
    assert _request.merged(first, {"conditions": [], "output": None}) == first
    changed = _request.merged(first, {"conditions": [row("9%", "minSup", 0.09)], "output": None})
    assert changed["conditions"][0]["value"] == 0.09 and changed["output"] == "closed"
    assert _request.merged(dict(first, used=True), {"conditions": [], "output": None}) is None


def test_a_wrong_run_is_sent_back_once_and_then_shown(chat):
    add(chat, basket())
    chat.data["stated"] = {"conditions": [row("in at least 30%", "minSup", 0.3)], "output": "closed"}
    wrong = {"dataset": "D1", "algorithm": "FPGrowth", "parameters": {"minSup": 0.1}, "reason": "x"}
    result, failed = _tools.call(chat, "propose_run", wrong)
    assert failed and "0.3" in result and "closed" in result and not chat.data["runs"]
    result, failed = _tools.call(chat, "propose_run", wrong)
    assert not failed and [item["status"] for item in chat.data["runs"][0]["request"]] == ["other value", "not expressed"]
    assert "DIFFERENT" in _request.text(chat.data["runs"][0]["request"])[0]


def test_the_result_is_compared_with_the_request(chat):
    add(chat, basket())
    stated = {"conditions": [row("2 items", "minLength", 2), row("without a", "items", "-a")], "output": None}
    run = _mining.propose(chat, "D1", "FPGrowth", {"minSup": 40}, stated=stated)
    _mining.start(chat, run).join(60)
    rows = _mining.patterns(chat, run)[1]
    assert run["fulfilled"]["of"] == len(rows)
    assert run["fulfilled"]["kept"] == sum(len(items) >= 2 and "a" not in items for _, items, _ in rows) > 0
    assert "satisfy the user's conditions" in _mining.summary(run) and not list(chat.folder.glob("*.asked.jsonl"))


# ---- advice and recommendation

def test_max_period_of_the_items(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("".join(f"{t}\ta" + ("\tb" if t % 5 == 0 else "") + "\n" for t in range(1, 101)))
    found = {(support, largest) for support, largest, _ in _advise.periods(path)}
    assert found == {(100, 1), (20, 5)}
    assert _advise.maxPeriod(path, "periodicFrequentPattern")[0] in (1, 5)
    (tmp_path / "one.txt").write_text("1\ta\n2\tb\n")
    assert _advise.maxPeriod(tmp_path / "one.txt", "periodicFrequentPattern") is None


@pytest.mark.parametrize("name, given, new", [
    ("FPGrowth", {}, {"minSup": "trial runs"}), ("PFPGrowth", {}, {"minSup": "trial runs", "maxPer": "data and trial runs"}),
    ("PFPGrowth", {"maxPer": 9}, {"minSup": "trial runs"}), ("PPPGrowth", {}, {"minPS": "trial runs", "maxPer": "data"})])
def test_every_value_has_a_source(tmp_path, name, given, new):
    entry = next((e for e in registry().values() if e["name"] == name and ".basic." in e["id"]), None)
    if entry is None:
        pytest.skip(f"no {name}")
    path = tmp_path / "d.txt"
    path.write_bytes(basket(timed=entry["database"] == "temporal"))
    found = _advise.advise(entry, path, _profile.profile(path, kind=entry["database"]), given, tmp_path)
    assert {key: item["source"] for key, item in found["advice"].items()} == new, found
    assert not found["open"] and found["patterns"] <= 1000 and (found["patterns"] >= 20 or "maxPer" in given)
    assert all(found["parameters"][key] == value for key, value in given.items())


def test_utility_threshold_is_advised(tmp_path):
    draw, path = random.Random(3), tmp_path / "u.txt"
    lines = []
    for _ in range(300):
        items = {name: draw.randint(1, 20) for name in "abcdefg" if draw.random() < .5} or {"a": 1}
        lines.append("\t".join(items) + f":{sum(items.values())}:" + "\t".join(map(str, items.values())))
    path.write_text("\n".join(lines) + "\n")
    entry = next(e for e in registry().values() if e["family"] == "highUtilityPattern" and e["name"] == "EFIM")
    found = _advise.advise(entry, path, _profile.profile(path, kind="utility"), {}, tmp_path)
    assert found["parameters"]["minUtil"] > 1 and 20 <= found["patterns"] <= 1000


def test_what_only_the_user_knows_stays_open(tmp_path):
    entry = next(e for e in registry().values() if any(p["name"] == "nFile" and p["required"] for p in e["parameters"]))
    path = tmp_path / "d.txt"
    path.write_bytes(basket())
    found = _advise.advise(entry, path, _profile.profile(path, kind="transactional"), {}, tmp_path)
    assert "nFile" in found["open"] and found["patterns"] is None


def test_a_recommendation_can_be_proposed_and_run(chat):
    add(chat, basket())
    result, failed = _tools.call(chat, "recommend_run", {"dataset": "D1", "family": "frequentPattern"})
    found = json.loads(result)
    assert not failed, result
    assert found["advice"]["minSup"]["source"] == "trial runs" and found["agree"] and len(found["compared"]) >= 2
    result, failed = _tools.call(chat, "propose_run", {"dataset": "D1", "algorithm": found["algorithm"], "parameters": found["parameters"],
                                                       "reason": "x"})
    run = chat.data["runs"][0]
    assert not failed and run["advice"]["minSup"]["value"] == found["parameters"]["minSup"]
    _mining.start(chat, run).join(60)
    assert (run["status"], run["check"]["status"]) == ("ok", "validated") and run["patterns"] >= 20


def test_a_recommendation_keeps_what_the_user_said(chat):
    add(chat, basket())
    chat.data["stated"] = {"conditions": [row("at least 30%", "minSup", 0.3), row("2 items", "minLength", 2)], "output": None}
    for forgotten in ({}, {"minSup": 7}):
        result, failed = _tools.call(chat, "recommend_run", {"dataset": "D1", "family": "frequentPattern", "parameters": forgotten})
        found = json.loads(result)
        assert not failed and found["parameters"] == {"minSup": 0.3} and not found["advice"], result


def test_a_period_is_loosened_until_patterns_are_long_enough(tmp_path):
    entry = next(e for e in registry().values() if e["name"] == "PFPGrowth" and ".basic." in e["id"])
    path = tmp_path / "d.txt"
    path.write_bytes(basket(timed=True))
    found = _advise.advise(entry, path, _profile.profile(path, kind="temporal"), {"minSup": 40}, tmp_path, minLength=2)
    assert found["parameters"]["minSup"] == 40 and found["advice"]["maxPer"]["source"] == "data and trial runs"
    assert found["patterns"] >= 20 and not found["open"]
    # few pairs occur 100 times: a longer period adds nothing, and the advice does not end at the whole time
    few = _advise.advise(entry, path, _profile.profile(path, kind="temporal"), {"minSup": 100}, tmp_path, minLength=2)
    assert few["patterns"] < 20 and few["parameters"]["maxPer"] < 200, few


def test_a_recommendation_that_is_not_possible_says_why(chat):
    add(chat, basket())
    result, failed = _tools.call(chat, "recommend_run", {"dataset": "D1", "family": "highUtilityPattern"})
    assert failed and "no algorithm" in result
    result, failed = _tools.call(chat, "recommend_run", {"dataset": "D1", "family": "frequentPattern", "parameters": {"minSup": -4}})
    assert failed and "minSup" in result


def test_empty_cells_are_counted(chat):
    data = b"id,item,price\n1,a,3\n1,,4\n2,b,NA\n2,b,NA\n"
    facts = add(chat, data, "t.csv")["profile"]
    assert (facts["missingCells"], facts["repeatedRows"], facts["missing"]) == (3, 1, {"item": 1, "price": 2})


# ---- neighbourhoods

def points():
    draw = random.Random(5)
    places = [f"Point({x} {y})" for x in range(6) for y in range(6)]
    return "".join("\t".join(draw.sample(places, 8)) + "\n" for _ in range(100)).encode()


def test_neighbourhood_with_an_advised_distance(chat):
    add(chat, points())
    result, failed = _tools.call(chat, "make_neighbourhood", {"dataset": "D1", "measure": "euclidean"})
    found = json.loads(result)
    assert not failed, result
    assert found["advised"] and 1.41 <= found["maxDist"] <= 1.42 and found["dataset"] == "D2"
    # the 16 inner points have 8 neighbours, the 16 others of an edge 5 and the 4 corners 3
    assert found["averageNeighbours"] == round((16 * 8 + 16 * 5 + 4 * 3) / 36, 2)
    result, failed = _tools.call(chat, "make_neighbourhood", {"dataset": "D1", "measure": "euclidean", "maxDist": 1})
    assert json.loads(result)["averageNeighbours"] == round((16 * 4 + 16 * 3 + 4 * 2) / 36, 2)
    result, failed = _tools.call(chat, "recommend_run", {"dataset": "D1", "family": "georeferencedFrequentPattern",
                                                         "parameters": {"nFile": "D2"}})
    assert not failed, result
    assert json.loads(result)["parameters"]["nFile"] == "D2"


def test_neighbourhood_is_refused_without_points(chat):
    add(chat, basket())
    result, failed = _tools.call(chat, "make_neighbourhood", {"dataset": "D1", "measure": "euclidean"})
    assert failed and "no points" in result and len(chat.data["datasets"]) == 1


# ---- the record

def test_a_run_can_be_repeated_from_its_record(chat, tmp_path):
    data = basket()
    add(chat, data)
    run = _mining.propose(chat, "D1", "FPGrowth", {"minSup": "0.1"}, "because")
    with pytest.raises(_mining.MiningError, match="no result"):
        _record.bundle(chat, run)
    _mining.start(chat, run).join(60)
    name, packed = _record.bundle(chat, run)
    zipfile.ZipFile(io.BytesIO(packed)).extractall(tmp_path)
    assert name == "FPGrowth_R1_record.zip" and sorted(p.name for p in tmp_path.glob("*.*")) == [
        "patterns.csv", "record.json", "repeat.py", "report.md"]
    found = json.loads((tmp_path / "record.json").read_text())
    assert found["values"] == {"minSup": 0.1} and found["environment"]["python"] and found["result"]["peakMemoryMB"]
    assert [event["event"] for event in found["log"]] == ["proposed", "approved and started", "ended"]
    assert str(chat.folder) not in json.dumps(found) and "SHA-256" in (tmp_path / "report.md").read_text()
    (tmp_path / "same.txt").write_bytes(data)
    (tmp_path / "other.txt").write_bytes(data + b"a\n")
    import os
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    good = subprocess.run([sys.executable, "repeat.py", "same.txt"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100)
    assert good.returncode == 0 and "identical" in good.stdout, good.stderr
    bad = subprocess.run([sys.executable, "repeat.py", "other.txt"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100)
    assert bad.returncode != 0 and "checksum" in bad.stderr


# ---- stability, and results that cannot be used as they are

def test_a_pattern_of_one_half_is_not_stable(chat):
    lines = [f"{t}\ta" + ("\tb\tc" if t <= 50 else "") + ("\td" if t % 2 else "") for t in range(1, 101)]
    add(chat, "\n".join(lines).encode())
    if chat.data["datasets"][0]["profile"]["kind"] != "temporal":
        _mining.changeDataset(chat, chat.data["datasets"][0], "temporal", "\t")
    run = _mining.propose(chat, "D1", "PFPGrowth", {"minSup": 20, "maxPer": 100})
    _mining.start(chat, run).join(60)
    result, failed = _tools.call(chat, "test_stability", {"run": "R1"})
    found = json.loads(result)
    assert not failed and found["split"] == "earlier and later half"
    held = {frozenset(items) for _, items, _ in _mining.patterns(chat, run)[1]}
    lost = {items for items in held if items & {"b", "c"}}
    assert lost and found["tested"] - found["stable"] == len(lost) and found["tested"] == len(held)
    assert all(set(item["items"]) & {"b", "c"} and item["shares"][1] == 0 for item in found["largestChanges"])
    text = zipfile.ZipFile(io.BytesIO(_record.bundle(chat, run)[1])).read("report.md").decode()
    assert f"{len(lost)} of {len(held)} patterns do not hold in both parts" in text and "causes the other" in text


def test_chance_alone_makes_no_pattern_unstable():
    import tempfile

    from PAMI.agent import _stability

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "d.txt"
        path.write_bytes(basket(600, 4, True))
        rows = [("a", "f"), ("a", "g"), ("g", "h"), ("b", "f"), ("c", "g")]
        found = _stability.test(rows, path, temporal=True)
        assert min(min(row[:2]) for row in found["rows"]) < found["threshold"] and all(row[2] for row in found["rows"])
    assert _stability._chance(50, 100, 50, 100) == 1 and _stability._chance(0, 9, 0, 9) == 1
    assert abs(_stability._chance(60, 100, 40, 100) - 0.004678) < 1e-5     # z = 2.8284


def test_stability_is_refused_for_values(chat):
    add(chat, b"a\tb:5:2\t3\na\tc:4:1\t3\n")
    _mining.changeDataset(chat, chat.data["datasets"][0], "utility", "\t")
    run = _mining.propose(chat, "D1", "EFIM", {"minUtil": 2})
    _mining.start(chat, run).join(60)
    result, failed = _tools.call(chat, "test_stability", {"run": "R1"})
    assert failed and "no test of stability" in result


def test_an_empty_result_leads_to_advice(chat):
    add(chat, basket(50))
    run = _mining.propose(chat, "D1", "FPGrowth", {"minSup": 1.0})
    _mining.start(chat, run).join(60)
    assert run["patterns"] == 0 and "too strict" in _mining.summary(run) and "recommend_run" in chat.data["notes"][-1]
