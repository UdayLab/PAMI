"""PAMI.extras.tuning: the synthetic databases, the experiments, the predictions, and the connection to PAMI.agent."""

import json

import numpy as np
import pytest

from PAMI.extras.tuning import Tuner, evaluate, generateDatabases, runExperiments
from PAMI.extras.tuning import _forAgent
from PAMI.extras.tuning.databases import TYPES, describe
from PAMI.extras.tuning.experiments import FEATURES, Description, variants
from PAMI.extras.tuning.tuner import KNOWLEDGE, compare, learn, main, summarise

FAMILY, FAST, SLOW = ("frequentPattern", "all"), "a.Fast", "a.Slow"


def _records(databases=8, factor=10.0, options=None):
    """Runs in which Fast is ``factor`` times as fast as Slow if the threshold is high, and the reverse if it is low."""
    rng, found = np.random.default_rng(0), []
    for database in range(databases):
        for threshold in (-3.0, -2.5, -1.0, -0.5):
            features = [float(v) for v in rng.uniform(0, 1, len(FEATURES))]
            features[3] = threshold
            quick, slow = (FAST, SLOW) if threshold > -1.5 else (SLOW, FAST)
            for algorithm, seconds in ((quick, 1.0), (slow, factor)):
                found.append({"database": f"d{database}", "family": FAMILY[0], "output": FAMILY[1],
                              "parameters": {"minSup": threshold}, "features": features, "algorithm": algorithm,
                              "options": options or {}, "limit": 60, "status": "ok", "seconds": seconds,
                              "peakMemoryMB": 100, "patterns": 5})
    return found


def test_descriptions_keep_the_limits_and_the_seed():
    found = describe(25)
    assert found == describe(25) != describe(25, seed=2)
    assert {spec["type"] for spec in found} == set(TYPES) and len({spec["name"] for spec in found}) == 25
    assert all(1000 <= spec["transactions"] <= 1_000_000 and 20 <= spec["items"] <= 500 for spec in found)
    assert all(spec["transactions"] <= 5000 for spec in describe(5, minTransactions=10, maxTransactions=5000))
    with pytest.raises(ValueError):
        describe(types=("unknown",))
    with pytest.raises(ValueError):
        describe(minItems=600)


@pytest.fixture(scope="module")
def databases(tmp_path_factory):
    return generateDatabases(tmp_path_factory.mktemp("tuning"), 5, minTransactions=60, maxTransactions=200,
                             minItems=8, maxItems=15)


def test_every_type_is_written_in_the_format_of_its_algorithms(databases):
    from PAMI.agent import profile

    for spec in databases:
        with open(spec["path"]) as file:
            assert len(file.readlines()) == spec["transactions"]
        description = Description(spec["path"], spec["type"])
        assert description.transactions == spec["transactions"] and description.items <= spec["items"]
        assert profile(spec["path"], kind=spec["type"])["transactions"] == spec["transactions"]


def test_description_counts_items_and_pairs(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\na\tb\tc\na\nb\n")
    found = Description(path, "transactional")
    assert sorted(found.supports) == [0.25, 0.75, 0.75] and sorted(found.pairs) == [0.25, 0.25, 0.5]
    named = dict(zip(FEATURES, found.features({"minSup": 2})))
    assert named["frequentItems"] == round(np.log10(3), 4) and named["frequentPairs"] == round(np.log10(2), 4)
    assert found.features({"minSup": 2}) == found.features({"minSup": 0.5}) == found.features({"minSup": "0.5"})
    path.write_text("a\tb:10:4\t6\na:5:5\n")
    assert sorted(Description(path, "utility").supports) == [round(10 / 15, 16), 1.0]


def test_the_options_never_change_the_patterns_and_a_series_continues(databases, tmp_path):
    results = tmp_path / "runs.jsonl"
    few = databases[:2]
    records = runExperiments(few, results, settings=1, timeout=30, jobs=2)
    assert records and all(r["status"] == "ok" for r in records)
    counts = {}
    for r in records:
        counts.setdefault((r["database"], r["family"], r["output"], str(r["parameters"])), set()).add(r["patterns"])
    assert all(len(found) == 1 for found in counts.values())
    assert any(r["options"] == {"memorySaver": False} for r in records)
    before = results.read_text()
    assert len(runExperiments(few, results, settings=1)) == len(records) and results.read_text() == before


def test_variants_leave_out_algorithms_without_a_value():
    names = {a.rsplit(".", 1)[-1] for a, _ in variants("partialPeriodicPattern", "all", {"minPS": 2, "maxPer": 3})}
    assert "PPPGrowth" in names and "GThreePGrowth" not in names
    assert sum("efimparallel" in a.lower() for a, _ in variants("highUtilityPattern", "all", {"minUtil": 2})) == 2


def test_it_learns_which_algorithm_suits_a_task():
    rows = evaluate(_records())
    found = summarise(rows)
    assert len(rows) == 32 and found["best"]["slowdown"] == 1
    assert found["tuner"]["slowdown"] < 1.2 < found["random"]["slowdown"]
    assert summarise([]) == {}


def test_a_failed_run_counts_as_slow_and_an_error_not_at_all():
    records = _records()
    for r in records:
        if r["algorithm"] == SLOW:
            r.update(status="timeout", seconds=None, patterns=None)
    guess = Tuner(records).predict(*FAMILY, records[0]["features"])
    assert guess[(SLOW, "{}")][0] > np.log10(60) and guess[(SLOW, "{}")][2] == pytest.approx(np.log10(6))
    assert not Tuner([dict(r, status="error") for r in records]).groups


def test_the_runs_of_the_user_correct_the_prediction(tmp_path):
    records, own = _records(), tmp_path / "own" / "runs.jsonl"
    tuner = Tuner(records, own)
    task = next(r for r in records if r["parameters"]["minSup"] == -1.0)
    features, first = task["features"], lambda t: min(t.predict(*FAMILY, task["features"]).items(), key=lambda v: v[1][0])[0][0]
    assert first(tuner) == FAST
    for _ in range(3):
        for algorithm, seconds in ((FAST, 50.0), (SLOW, 0.5)):
            tuner.record("x", FAMILY[0], {"minSup": 5}, algorithm, {}, {"status": "ok", "seconds": seconds,
                         "peakMemoryMB": 100, "patterns": 5}, features=features)
    assert first(tuner) == SLOW == first(Tuner(records, own))             # also after a restart


def test_unlike_tasks_are_not_reliable(tmp_path):
    tuner, path = Tuner(_records()), tmp_path / "d.txt"
    path.write_text("\n".join("\t".join(f"i{i}" for i in range(k, k + 30)) for k in range(50)))
    found = tuner.recommend(path, "frequentPattern", {"minSup": 1})            # 79 items; the known tasks have up to 10
    assert not found["reliable"] and "items" in found["outside"] and "not reliable" in found["reason"]
    nothing = tuner.recommend(path, "gradualPattern", {"minSup": 1})
    assert nothing["ranking"] == [] and not nothing["reliable"]


def test_learn_and_command_line(tmp_path, capsys):
    source, target = tmp_path / "runs.jsonl", tmp_path / "knowledge.json"
    source.write_text("\n".join(json.dumps(dict(r, message="x")) for r in _records()))
    main(["learn", str(source), str(target)])
    stored = json.loads(target.read_text())
    assert stored["features"] == list(FEATURES) and len(stored["runs"]) == 64 and "message" not in stored["runs"][0]
    main(["evaluate", str(source)])
    assert '"tuner"' in capsys.readouterr().out
    assert learn([dict(r, status="error") for r in _records()], target) == 0
    assert compare(Tuner(_records()), []) == []


def test_delivered_knowledge_names_existing_algorithms_and_answers(tmp_path, capsys):
    from PAMI.agent import registry

    runs = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    assert runs["features"] == list(FEATURES)
    assert {r["algorithm"] for r in runs["runs"]} <= set(registry())
    rng = np.random.default_rng(0)
    path = tmp_path / "d.txt"
    path.write_text("\n".join("\t".join(map(str, rng.choice(40, 6, replace=False))) for _ in range(3000)))
    found = Tuner().recommend(path, "frequentPattern", {"minSup": 100})
    assert len(found["ranking"]) >= 6 and isinstance(found["reliable"], bool)
    assert all(row["seconds"] > 0 and row["patterns"] >= 0 for row in found["ranking"])
    main(["recommend", str(path), "frequentPattern", "minSup=0.05"])
    assert "is predicted to need" in capsys.readouterr().out


def test_the_agent_measures_fewer_algorithms_and_learns(tmp_path):
    from PAMI.agent import PAMIAgent, Policy

    rng = np.random.default_rng(0)
    path = tmp_path / "d.txt"
    path.write_text("\n".join("\t".join(map(str, rng.choice(40, 6, replace=False))) for _ in range(3000)) + "\n")
    task, tried = {"family": "frequentPattern", "parameters": {"minSup": 100}}, {}
    for tuner in (False, True):
        agent = PAMIAgent(folder=tmp_path / str(tuner), policy=Policy(autonomy="full", tuner=tuner))
        result = agent.run(database=str(path), spec=task)
        assert result.state == "COMPLETED"
        entries = [json.loads(line) for line in (result.folder / "ledger.jsonl").read_text().splitlines()]
        tried[tuner] = {e["arguments"]["algorithm"] for e in entries if e["action"] == "trial"}
        assert (result.folder / _forAgent.FILE).exists() == tuner
    assert 2 <= len(tried[True]) <= 3 < len(tried[False]) and tried[True] < tried[False]
    kept = json.loads((result.folder / _forAgent.FILE).read_text())
    assert kept["status"] == "ok" and "database" not in kept and "parameters" not in kept
    assert len(_forAgent._tuner(tmp_path / "True").ownRecords) == 1


def test_the_agent_measures_everything_if_the_tuner_is_unsure(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\na\n")
    assert not _forAgent.advise(path, "frequentPattern", "all", {"minSup": 1, "unknown": 2}, "\t", tmp_path)["reliable"]
    assert not _forAgent.advise(path, "gradualPattern", "all", {"minSup": 1}, "\t", tmp_path)["reliable"]
