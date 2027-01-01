"""Tests of PAMI.agent with small databases and a scripted language model (no model is downloaded)."""

import json
import os
import random

import pytest

from PAMI.agent import ModelProvider, PAMIAgent, Policy, ProviderError, profile
from PAMI.agent import _definitions, _execute, _profile, _validate
from PAMI.agent.__main__ import main
from PAMI.agent._providers import _firstJson, validate
from PAMI.agent._state import Experiment, Ledger


class Scripted(ModelProvider):
    """A provider that returns the given replies in turn."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, system=None, maxTokens=4096):
        self.seen.append(messages)
        return self.replies.pop(0)


@pytest.fixture(scope="module")
def database(tmp_path_factory):
    rng = random.Random(3)
    path = tmp_path_factory.mktemp("db") / "transactions.txt"
    lines = []
    for _ in range(400):
        items = {f"i{rng.randint(1, 12)}" for _ in range(rng.randint(2, 6))}
        if rng.random() < 0.6:
            items |= {"a", "b"}
        lines.append("\t".join(sorted(items)))
    path.write_text("\n".join(lines) + "\n")
    return str(path)


@pytest.fixture(scope="module")
def temporal(tmp_path_factory):
    rng = random.Random(5)
    path = tmp_path_factory.mktemp("db") / "temporal.txt"
    path.write_text("".join(f"{ts}\t" + "\t".join(sorted({f"i{rng.randint(1, 8)}" for _ in range(4)})) + "\n"
                            for ts in range(1, 301)))
    return str(path)


def _agent(tmp_path, approve=True, **policy):
    asked = []
    agent = PAMIAgent(policy=Policy(trialSeconds=60, **policy), folder=tmp_path,
                      approve=lambda request: asked.append(request) or approve)
    return agent, asked


def test_validate_schema():
    schema = {"type": "object", "properties": {"n": {"type": "integer", "minimum": 1},
                                               "k": {"type": "string", "enum": ["a", "b"]}},
              "required": ["n"], "additionalProperties": False}
    assert validate({"n": 2, "k": "a"}, schema) == []
    assert validate({"n": True}, schema) == ["$.n must be integer"]
    assert set(validate({"n": 0, "k": "c", "x": 1}, schema)) == {"$.n must be at least 1",
                                                                 "$.k must be one of ['a', 'b']", "$.x is not allowed"}
    assert validate({}, schema) == ["$.n is required"]


def test_first_json():
    assert _firstJson('<think>{"no": 1}</think> Here: ```json\n{"a": {"b": "}"}}\n```') == {"a": {"b": "}"}}
    with pytest.raises(ValueError):
        _firstJson("no object")


def test_structured_repairs_then_fails():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    provider = Scripted("not json", '{"n": "x"}', '{"n": 3}')
    assert provider.structured([{"role": "user", "content": "give n"}], schema) == {"n": 3}
    assert "invalid" in provider.seen[-1][-1]["content"]
    with pytest.raises(ProviderError):
        Scripted("x", "y", "z").structured([{"role": "user", "content": "give n"}], schema)


def test_ledger_detects_tampering(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record("a", "x", {"k": 1}, {"v": 2})
    ledger.record("b", "y", {}, None)
    assert ledger.verify()
    text = (tmp_path / "ledger.jsonl").read_text().replace('"v": 2', '"v": 3')
    (tmp_path / "ledger.jsonl").write_text(text)
    assert not Ledger(tmp_path / "ledger.jsonl").verify()


def test_illegal_transition(tmp_path):
    experiment = Experiment(tmp_path / "e", "test")
    with pytest.raises(ValueError):
        experiment.move("COMPLETED")


def test_profile(database, temporal):
    found = profile(database)
    assert found["kind"] == "transactional" and found["transactions"] == 400
    assert profile(temporal)["kind"] == "temporal"


def test_run_with_spec_and_approval(tmp_path, database):
    agent, asked = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED", result.reason
    assert len(asked) == 1 and "Plan: run" in asked[0]["summary"]
    assert result.validation["status"] == "validated"
    assert result.experiment.ledger.verify()
    patterns = result.getPatterns()
    assert patterns[("a", "b")][0] >= 0.2 * 400 and len(patterns) == result.run["patterns"]
    report = open(result.report).read()
    assert "[L" in report and "Validation" in report
    manifest = json.loads((result.folder / "manifest.json").read_text())
    assert manifest["database"]["sha256"] == profile(database)["sha256"]


def test_refused_plan_is_cancelled(tmp_path, database):
    agent, _ = _agent(tmp_path, approve=False)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "CANCELLED" and result.run is None
    assert not (result.folder / "patterns.jsonl").exists()


def test_full_autonomy_asks_nothing(tmp_path, database):
    agent, asked = _agent(tmp_path, autonomy="full")
    assert agent.run(database=database, spec={"family": "frequentPattern",
                                              "parameters": {"minSup": 0.3}}).state == "COMPLETED"
    assert asked == []


def test_invalid_threshold_needs_user_input(tmp_path, database):
    agent, asked = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": -1}})
    assert result.state == "REQUIRES_USER_INPUT" and "minSup=-1 is invalid" in result.reason and asked == []


def test_rejected_parameters_are_named_once(tmp_path, database):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 1.5}})
    assert result.state == "REQUIRES_USER_INPUT"
    # one reason for all the candidates that reject the value, without the algorithm name repeated or ".;"
    assert result.reason.count("minSup=1.5 is invalid") == 1 and ".;" not in result.reason, result.reason
    assert "Apriori: Apriori" not in result.reason and "FPGrowth" in result.reason


def test_wrong_kind_of_database(tmp_path, database):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "periodicFrequentPattern",
                                                "parameters": {"minSup": 3, "maxPer": 5}})
    assert result.state == "REQUIRES_USER_INPUT" and "temporal" in result.reason


def test_missing_threshold_other_than_minsup(tmp_path, temporal):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=temporal, spec={"family": "periodicFrequentPattern", "parameters": {"minSup": 3}})
    assert result.state == "REQUIRES_USER_INPUT" and "maxPer" in result.reason


def test_minsup_is_advised(tmp_path, database):
    agent, _ = _agent(tmp_path, autonomy="full", targetPatterns=(5, 60))
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}})
    assert result.state == "COMPLETED", result.reason
    assert "minSup" in result.run["parameters"]


def test_periodic_frequent(tmp_path, temporal):
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=temporal, spec={"family": "periodicFrequentPattern",
                                                "parameters": {"minSup": 0.3, "maxPer": 10}})
    assert result.state == "COMPLETED", result.reason
    assert result.validation["status"] in ("validated", "partial")


def test_request_in_natural_language(tmp_path, database):
    reply = json.dumps({"family": "frequentPattern", "output": "all",
                        "parameters": [{"name": "minSup", "value": 0.25}], "primary": "memory", "missing": []})
    provider = Scripted("Sure: " + reply)
    agent = PAMIAgent(provider, Policy(autonomy="full"), folder=tmp_path)
    result = agent.run("frequent itemsets with support 25%, little memory please", database)
    assert result.state == "COMPLETED" and result.spec["primary"] == "memory"
    sent = json.dumps(provider.seen)
    assert "i1\\ti" not in sent and "a\\tb" not in sent         # no row of the database reaches the model


def _asked(tmp_path, database, length, family="frequentPattern", output="closed"):
    """The result and the ledger of a request whose model adds ``minLength = length``."""
    reply = {"family": family, "output": output, "primary": "runtime", "missing": [],
             "parameters": [{"name": "minSup", "value": 100}, {"name": "minLength", "value": length}]}
    agent = PAMIAgent(Scripted(json.dumps(reply)), Policy(autonomy="full"), folder=tmp_path)
    result = agent.run("the closed patterns in at least 100 transactions", database)
    return result, (result.experiment.folder / "ledger.jsonl").read_text()


@pytest.mark.parametrize("length", [0, 1, 1.0])
def test_a_minimum_length_that_excludes_nothing_is_left_out(tmp_path, database, length):
    result, ledger = _asked(tmp_path, database, length)
    assert result.state == "COMPLETED", result.reason
    assert result.spec["parameters"] == {"minSup": 100} and result.spec["conditions"] is None
    assert "Understood as: closed patterns of the family frequentPattern, with minSup = 100" in result.summary()


def test_a_minimum_length_that_is_no_threshold_becomes_a_condition(tmp_path, database):
    result, ledger = _asked(tmp_path, database, 2)
    assert result.state == "COMPLETED" and result.spec["conditions"] == {"minLength": 2}, result.reason
    complete = _execute.readPatterns(result.run["output"])
    assert result.getPatterns() == {items: values for items, values in complete.items() if len(items) > 1}


def test_a_minimum_length_stays_where_the_algorithms_have_it(tmp_path, database):
    result, ledger = _asked(tmp_path, database, 1, "faultTolerantFrequentPattern", "all")
    assert result.spec["parameters"]["minLength"] == 1


def test_invented_family_is_rejected(tmp_path, database):
    provider = Scripted(*[json.dumps({"family": "magicPattern", "output": "all", "parameters": [],
                                      "primary": "runtime", "missing": []})] * 3)
    result = PAMIAgent(provider, folder=tmp_path).run("find magic", database)
    assert result.state == "REQUIRES_USER_INPUT" and "no valid specification" in result.reason


def test_validation_detects_wrong_result(tmp_path, database):
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    lines = (result.folder / "patterns.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["values"][0] += 1
    (tmp_path / "bad.jsonl").write_text("\n".join([json.dumps(first)] + lines[2:]) + "\n")
    bad = dict(result.run, output=str(tmp_path / "bad.jsonl"), patterns=len(lines) - 1)
    entry = __import__("PAMI.agent._registry", fromlist=["registry"]).registry()[result.algorithm]
    execute = lambda a, d, p, o: _execute.run(a, d, p, o, "\t", 60, 4096)
    check = _validate.validate(entry, bad, database, {"minSup": 0.2}, tmp_path, execute)
    assert check["status"] == "failed" and check["certificate"] == "refuted"
    proof = next(c for c in check["checks"] if c["check"] == "certificate")
    assert proof["faults"] == {"missing": 1, "extra": 0, "different": 1}
    check = _validate.validate(entry, bad, database, {"minSup": 0.2}, tmp_path, execute, certifySeconds=0)
    assert check["status"] == "failed" and check["certificate"] == "none"
    # completeness reruns the algorithm, which is correct, so only the checks of the reported patterns fail
    assert {c["check"] for c in check["checks"] if not c["passed"]} >= {"measures", "neighbours"}


def test_terminal(tmp_path, database, capsys):
    assert main(["--constraints", "FPGrowth"]) == 0
    assert "minSup" in capsys.readouterr().out
    code = main(["--database", database, "--family", "frequentPattern", "--yes", "--folder", str(tmp_path),
                 "--minSup", "0.3"])
    assert code == 0 and "COMPLETED" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--database", database, "find patterns"])           # a request needs a model


# -- regression tests of the review findings -----------------------------------------------------------------------


def test_space_separated_database_is_validated(tmp_path, database):
    spaced = tmp_path / "spaced.txt"
    spaced.write_text(open(database).read().replace("\t", " "))
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(spaced), spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    assert result.state == "COMPLETED", result.reason
    assert result.validation["status"] == "validated", result.validation["checks"]


def test_float_maxper_is_a_proportion_of_the_largest_timestamp(tmp_path):
    rng = random.Random(11)
    path = tmp_path / "temporal10.txt"
    path.write_text("".join(f"{10 * ts}\t" + "\t".join(sorted({f"i{rng.randint(1, 6)}" for _ in range(3)})) + "\n"
                            for ts in range(1, 201)))
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(path), spec={"family": "periodicFrequentPattern",
                                                 "parameters": {"minSup": 0.2, "maxPer": 0.05}})
    assert result.state == "COMPLETED", result.reason
    assert result.validation["status"] in ("validated", "partial")
    assert not [c for c in result.validation["checks"] if not c["passed"]]
    model = _model("PFPGrowth", path.read_text().splitlines(), {"minSup": 1, "maxPer": 0.5})
    assert model.t["maxPer"] == 1000                       # 0.5 is 1000 time units, not 100


def _model(name, records, parameters):
    entry = next(e for e in __import__("PAMI.agent", fromlist=["registry"]).registry().values() if e["name"] == name)
    return _definitions.model(entry, [], records, parameters)


def test_float_maxper_is_a_proportion_of_the_largest_timestamp():
    # timestamps 10, 20, ..., 100: the largest timestamp (100) differs from the number of transactions (10)
    records = [f"{10 * ts}\t{'a' if ts in (1, 2, 6, 10) else 'b'}" for ts in range(1, 11)]
    # the periodicity of a is 40; maxPer 0.5 is 50 time units for every algorithm, and not 5
    model = _model("PFPGrowth", records, {"minSup": 1, "maxPer": 0.5})
    verdict = model.evaluate(("a",))
    assert model.t["maxPer"] == 50 and verdict.ok and verdict.values == [4, 40]
    model = _model("GPFgrowth", records, {"minSup": 1, "maxPer": 0.5, "minPR": 0.5})
    assert model.t["maxPer"] == 50 and model.evaluate(("a",)).ok


def test_ledger_with_int_keys_verifies_after_reload(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    ledger.record("a", "x", {"counts": {2: 1, 10: 3}}, {1: "one"})
    assert ledger.verify()
    assert Ledger(tmp_path / "ledger.jsonl").verify()


def test_ledger_detects_removed_last_entries(tmp_path):
    ledger = Ledger(tmp_path / "ledger.jsonl")
    for index in range(3):
        ledger.record("a", "x", {"i": index})
    lines = (tmp_path / "ledger.jsonl").read_text().splitlines()
    (tmp_path / "ledger.jsonl").write_text("\n".join(lines[:2]) + "\n")
    assert not Ledger(tmp_path / "ledger.jsonl").verify()
    (tmp_path / "ledger.jsonl").write_text("\n".join(lines) + "\n")
    assert Ledger(tmp_path / "ledger.jsonl").verify()


def test_arguments_set_the_database_parameter_of_every_name(database):
    from PAMI.agent._registry import registry

    entries = registry()
    # these algorithms named the parameter inputFile, iFile1, datapath and file_path; all of them now name it iFile
    for name, parameter, extra in (("SPPGrowth", "iFile", {"minSup": 2, "maxPer": 3, "maxLa": 2}),
                                   ("HMiner", "iFile", {"minUtil": 10}),
                                   ("PositionMining", "iFile", {"minSup": 2}),
                                   ("Muse", "iFile", {"minSup": 0.5})):
        entry = next(e for e in entries.values() if e["name"] == name and e["available"])
        assert _execute.arguments(entry, database, extra)[parameter] == database, name


def test_parameters_cannot_set_the_database_or_the_separator():
    from PAMI.agent._registry import registry

    entry = registry()["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]
    for given in ({"minSup": 0.5, "iFile": "/other.txt"}, {"minSup": 0.5, "sep": ","}):
        with pytest.raises(_execute.ExecutionError, match="may not set"):
            _execute.arguments(entry, "db.txt", given)


def test_a_child_with_much_output_does_not_block(tmp_path, monkeypatch, database):
    child = ("import json, sys\nsys.stdout.write('x' * 300000 + '\\n')\nsys.stderr.write('y' * 300000 + '\\n')\n"
             "open(json.loads(sys.argv[1])['output'], 'w').close()\n"
             "print('@@' + json.dumps({'status': 'ok', 'patterns': 0, 'seconds': 0.0}))\n")
    monkeypatch.setattr(_execute, "_CHILD", child)
    result = _execute.run("PAMI.frequentPattern.basic.FPGrowth.FPGrowth", database, {"minSup": 0.5},
                          tmp_path / "out.jsonl", timeout=60)
    assert result["status"] == "ok", result
    assert [p.name for p in tmp_path.iterdir()] == ["out.jsonl"]   # the temporary output files are removed


def test_kill_ignores_an_ended_process():
    import subprocess
    import sys

    import psutil

    process = subprocess.Popen([sys.executable, "-c", "pass"])
    watched = psutil.Process(process.pid)
    process.wait()
    _execute._kill(process, watched)


def test_candidates_that_reject_the_parameters_are_left_out(tmp_path, temporal):
    agent, _ = _agent(tmp_path, autonomy="full")
    # no stable periodic-frequent miner has the parameter minPR, so that no candidate accepts the parameters
    result = agent.run(database=temporal, spec={"family": "stablePeriodicFrequentPattern",
                                                "parameters": {"minSup": 10, "maxPer": 20, "maxLa": 5, "minPR": 0.5}})
    assert result.state == "REQUIRES_USER_INPUT" and "no candidate algorithm accepts" in result.reason
    assert "SPPEclat" in result.reason and "SPPGrowth" in result.reason


def test_the_deprecated_maxLA_is_accepted_by_every_stable_periodic_miner(tmp_path, temporal):
    # SPPEclat named the threshold maxLA and the two SPPGrowth classes maxLa, so that no candidate accepted both;
    # all three now name it maxLa, and maxLA is its deprecated alias
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=temporal, spec={"family": "stablePeriodicFrequentPattern",
                                                "parameters": {"minSup": 10, "maxPer": 20, "maxLA": 5}})
    assert result.state == "COMPLETED", result.reason
    assert result.run["parameters"]["maxLA"] == 5       # the run records the parameters as the user gave them
    excluded = [e for e in result.experiment.ledger.entries if e["action"] == "excluded"]
    assert not excluded
    assert result.experiment.ledger.verify()


def test_the_candidates_that_lack_a_parameter_are_recorded_as_excluded(tmp_path, temporal):
    # of the partial periodic miners, only GThreePGrowth has the parameter relativePS
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=temporal, spec={"family": "partialPeriodicPattern",
                                                "parameters": {"minPS": 2, "maxPer": 20, "relativePS": 0.5}})
    assert result.state in ("COMPLETED", "VALIDATION_FAILED", "FAILED"), result.reason
    excluded = [e for e in result.experiment.ledger.entries if e["action"] == "excluded"]
    names = [a.rsplit(".", 1)[-1] for a in excluded[0]["result"]]
    assert "PPPGrowth" in names and "GThreePGrowth" not in names
    assert all("relativePS" in why for why in excluded[0]["result"].values())
    assert result.experiment.ledger.verify()


def test_unexpected_errors_end_in_failed(tmp_path, database):
    agent, _ = _agent(tmp_path)
    result = agent.run(database=None, spec={"family": "frequentPattern", "parameters": {"minSup": 0.5}})
    assert result.state == "FAILED" and "no database" in result.reason

    def broken(request):
        raise RuntimeError("no one answers")

    agent = PAMIAgent(policy=Policy(trialSeconds=60), folder=tmp_path, approve=broken)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    assert result.state == "FAILED" and "no one answers" in result.reason
    assert json.loads((result.folder / "state.json").read_text())["state"] == "FAILED"


def test_manual_mode_asks_before_the_minsup_probes(tmp_path, database):
    agent, asked = _agent(tmp_path, approve=False, autonomy="manual")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}})
    assert result.state == "CANCELLED" and len(asked) == 1 and "minSup probes" in asked[0]["summary"]
    assert not [e for e in result.experiment.ledger.entries if e["action"] in ("thresholdProbe", "trial")]


def test_gpu_candidates_need_approval_in_every_mode(tmp_path, database, monkeypatch):
    from PAMI.agent import _agent as agentModule
    from PAMI.agent._registry import registry

    entries = registry()
    gpu = dict(entries["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"], backend="cuda")
    cpu = entries["PAMI.frequentPattern.basic.ECLAT.ECLAT"]
    monkeypatch.setattr(agentModule, "compatible", lambda family, output, backends: [gpu, cpu])
    agent, asked = _agent(tmp_path, approve=False, autonomy="full", backends=("cpu", "cuda"))
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}})
    assert asked and "GPU or Spark" in asked[0]["summary"]
    runs = [e for e in result.experiment.ledger.entries if e["action"] in ("thresholdProbe", "trial")]
    assert runs and all(e["arguments"]["algorithm"] == cpu["id"] for e in runs)


def _fakeRun(outcome):
    """A replacement of _select.run that writes one pattern per run; ``outcome(algorithm, database)``."""
    def run(algorithm, database, parameters, output, *args):
        status, items = outcome(algorithm, database)
        with open(output, "w") as file:
            file.write(json.dumps({"items": items, "values": [1]}) + "\n")
        return {"algorithm": algorithm, "status": status, "patterns": 1, "seconds": 0.1, "peakMemoryMB": 10,
                "output": str(output), "message": status}
    return run


def test_selection_keeps_the_last_level_with_a_result(tmp_path, database, monkeypatch):
    from PAMI.agent import _select

    monkeypatch.setattr(_select, "run", _fakeRun(lambda a, d: ("timeout" if d == database else "ok", ["a"])))
    found = _select.select(database, profile(database), "frequentPattern", {"minSup": 0.5}, tmp_path,
                           fractions=[0.5, 1.0], candidates=["A.x", "B.y", "C.z"])
    assert [row["fraction"] for row in found["ranking"]] == [0.5] * 3


def test_selection_without_a_majority_drops_none(tmp_path, database, monkeypatch):
    from PAMI.agent import _select

    monkeypatch.setattr(_select, "run", _fakeRun(lambda a, d: ("ok", [a])))
    found = _select.select(database, profile(database), "frequentPattern", {"minSup": 0.5}, tmp_path,
                           fractions=[1.0], candidates=["A.x", "B.y"])
    assert len(found["ranking"]) == 2 and not found["dropped"]
    assert sorted(map(sorted, found["disagreement"])) == [["A.x"], ["B.y"]]
    monkeypatch.setattr(_select, "run", _fakeRun(lambda a, d: ("ok", ["c" if a == "C.z" else "a"])))
    found = _select.select(database, profile(database), "frequentPattern", {"minSup": 0.5}, tmp_path,
                           fractions=[1.0], candidates=["A.x", "B.y", "C.z"])
    assert list(found["dropped"]) == ["C.z"] and found["disagreement"] is None


def test_a_failed_minsup_probe_stops_the_advice(tmp_path, database, monkeypatch):
    from PAMI.agent import _select

    monkeypatch.setattr(_select, "run", _fakeRun(lambda a, d: ("error", ["a"])))
    advice = _select.adviseMinSup("A.x", database, profile(database), tmp_path)
    assert advice["minSup"] is None and "failed" in advice["error"] and len(advice["probes"]) == 1
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {}})
    assert result.state == "FAILED" and "minSup could not be advised" in result.reason


def test_spec_schema_suits_structured_outputs(tmp_path, database):
    from PAMI.agent._agent import specSchema

    def objects(schema):
        if isinstance(schema, dict):
            if schema.get("type") == "object":
                yield schema
            for value in schema.values():
                yield from objects(value)
        elif isinstance(schema, list):
            for value in schema:
                yield from objects(value)

    schema = specSchema()
    assert all(o.get("additionalProperties") is False and o.get("properties") for o in objects(schema))
    names = schema["properties"]["parameters"]["items"]["properties"]["name"]["enum"]
    assert "minSup" in names and "maxPer" in names and "iFile" not in names and "sep" not in names
    twice = json.dumps({"family": "frequentPattern", "output": "all", "primary": "runtime", "missing": [],
                        "parameters": [{"name": "minSup", "value": 0.2}, {"name": "minSup", "value": 0.3}]})
    result = PAMIAgent(Scripted(twice), Policy(autonomy="full"), folder=tmp_path).run("twice", database)
    assert result.state == "REQUIRES_USER_INPUT" and "twice" in result.reason


def test_anthropic_provider_retries_cut_off_replies():
    from types import SimpleNamespace

    from PAMI.agent import AnthropicProvider

    class Messages:
        def __init__(self):
            self.limits = []

        def create(self, **request):
            self.limits.append(request["max_tokens"])
            if len(self.limits) == 1:
                return SimpleNamespace(stop_reason="max_tokens", model="claude-a", content=[])
            return SimpleNamespace(stop_reason="end_turn", model="claude-b",
                                   content=[SimpleNamespace(type="text", text='{"n": 1}')])

    client = SimpleNamespace(messages=Messages())
    provider = AnthropicProvider(model="claude-a", fallbacks=False, client=client)
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"],
              "additionalProperties": False}
    assert provider.structured([{"role": "user", "content": "n"}], schema, maxTokens=1000) == {"n": 1}
    assert client.messages.limits == [1000, 2000]
    assert provider.metadata()["answeredBy"] == ["claude-a", "claude-b"]


def test_without_validation_the_result_says_not_validated(tmp_path, database):
    agent, _ = _agent(tmp_path, autonomy="full", validate=False)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    assert result.state == "COMPLETED" and "not validated" in result.reason
    assert "not validated" in result.summary() and "Not validated" in open(result.report).read()


def test_registry_reads_parameters_of_modules_that_name_a_missing_optional_package():
    import subprocess
    import sys

    from PAMI.agent import _registry
    from PAMI.assistant._environment import samePAMI

    targets = [[m, n] for m, n, _, _ in _registry._candidates() if n in ("GFPBitDFSPlus", "PGeoBitGrowth")]
    assert len(targets) == 2
    blocker = ("import importlib.abc, sys\n"
               "class Block(importlib.abc.MetaPathFinder):\n"
               "    def find_spec(self, name, path, target=None):\n"
               "        if name.split('.')[0] == 'numba':\n"
               "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
               "sys.meta_path.insert(0, Block())\n"
               "exec(CHILD)\n")
    script = "CHILD = " + repr(_registry._CHILD) + "\n" + blocker
    process = subprocess.run([sys.executable, "-c", script, json.dumps(targets), json.dumps(_registry.OPTIONAL)],
                             capture_output=True, text=True, timeout=300, env=samePAMI())
    found = json.loads([line for line in process.stdout.splitlines() if line.startswith("{")][-1])
    for entry in found.values():
        assert not entry["available"] and "numba" in entry["error"]
        assert "minSup" in [p["name"] for p in entry["parameters"]], entry


def test_registry_key_depends_on_the_optional_packages(monkeypatch):
    from PAMI.agent import _registry

    key = _registry._key()
    monkeypatch.setattr(_registry, "_optionalVersions", lambda: {"numba": "numba==0.0"})
    assert _registry._key() != key


def test_installed_packages_are_read_again_only_when_they_change(tmp_path, monkeypatch):
    # PAMI.constraints.check looks up the registry at every call, and reading the metadata of all installed packages
    # takes about half a second; a package installed later in the same process must still be noticed
    from importlib import metadata

    from PAMI.agent import _registry

    folder = tmp_path / "site-packages"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    scans, original = [], metadata.packages_distributions
    monkeypatch.setattr(metadata, "packages_distributions", lambda: scans.append(1) or original())
    monkeypatch.setattr(_registry, "OPTIONAL", ("pamiTestPackage",))
    monkeypatch.setattr(_registry, "_VERSIONS", {})
    assert _registry._optionalVersions() == {"pamiTestPackage": None}
    _registry._optionalVersions()["pamiTestPackage"] = "changed by the caller"
    assert _registry._optionalVersions() == {"pamiTestPackage": None} and len(scans) == 1

    information = folder / "pamiTestPackage-1.0.dist-info"
    information.mkdir()
    (information / "METADATA").write_text("Metadata-Version: 2.1\nName: pamiTestPackage\nVersion: 1.0\n")
    (information / "top_level.txt").write_text("pamiTestPackage\n")
    os.utime(folder, ns=(1, 1))                         # a time that surely differs from that of the first scan
    assert _registry._optionalVersions() == {"pamiTestPackage": "pamiTestPackage==1.0"} and len(scans) == 2


def test_manifest_has_no_commit_outside_a_checkout(tmp_path, monkeypatch, database):
    import PAMI
    from PAMI.agent import _report

    installed = tmp_path / "site-packages" / "PAMI"
    installed.mkdir(parents=True)
    (installed / "__init__.py").write_text("")
    monkeypatch.setattr(PAMI, "__file__", str(installed / "__init__.py"))
    calls, original = [], _report.subprocess.run

    def run(command, *args, **keywords):
        if command and command[0] == "git":
            calls.append(command)
        return original(command, *args, **keywords)

    monkeypatch.setattr(_report.subprocess, "run", run)
    found = _report.manifest(Experiment(tmp_path / "e", "test"), profile(database), {"minSup": 0.5}, "x", None)
    assert found["pami"]["commit"] is None and not calls
    assert "distribution" in found["pami"] and found["pami"]["distributionIsRunning"] is False


# -- regression tests of the second review -------------------------------------------------------------------------


def _repeatedTimestamps(path, lines=800, seed=1):
    """A temporal database in which about 60% of the lines repeat the timestamp of the previous line."""
    rng = random.Random(seed)
    items = [f"i{k}" for k in range(12)]
    rows, ts = [], 1
    for _ in range(lines):
        if rng.random() < 0.4:
            ts += 1
        rows.append("\t".join([str(ts)] + sorted(rng.sample(items, rng.randint(2, 6)))))
    path.write_text("\n".join(rows) + "\n")
    return str(path)


def test_support_counts_lines_with_repeated_timestamps(tmp_path):
    # three lines contain a, two of them with timestamp 1: support 3, periodicity max(1, 0, 2, 4 - 3) = 2
    model = _model("PFPGrowth", ["1\ta", "1\ta\tb", "3\ta", "4\tb"], {"minSup": 1, "maxPer": 4})
    assert model.enumerate(100, float("inf"))[0] == {("a",): [3, 2], ("b",): [2, 3], ("a", "b"): [1, 3]}
    # the scenario of the review: the result of every algorithm is validated
    database = _repeatedTimestamps(tmp_path / "repeated.txt")
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "periodicFrequentPattern",
                                                "parameters": {"minSup": 0.05, "maxPer": 0.05}})
    assert result.state == "COMPLETED" and result.validation["status"] == "validated", result.validation
    records = open(database).read().splitlines()
    for name in ("PFPGrowth", "PFECLAT", "PFPMC"):
        run = _execute.run(f"PAMI.periodicFrequentPattern.basic.{name}.{name}", database,
                           {"minSup": 0.05, "maxPer": 0.05}, tmp_path / f"{name}.jsonl")
        check, _ = _validate.measures(_execute.readPatterns(run["output"]),
                                      _model(name, records, {"minSup": 0.05, "maxPer": 0.05}))
        assert run["status"] == "ok" and check["passed"], (name, check)


def test_limits_are_passed_as_floats(tmp_path, database):
    from PAMI.agent._registry import registry

    entry = registry()["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]
    found = _execute.arguments(entry, database, {"minSup": 40}, timeout=0.5, memoryLimitMB=100.5)
    assert found["timeout"] == 0.5 and found["memoryLimitMB"] == 100.5
    # a fractional trialSeconds was int(0.5) = 0, which the constructor rejects
    result = _execute.run(entry["id"], database, {"minSup": 40}, tmp_path / "o.jsonl", timeout=0.5)
    assert result["status"] in ("ok", "timeout"), result


@pytest.mark.parametrize("error, status", [("MemoryError", "memory"), ("TimeoutError", "timeout"),
                                           ("ValueError", "error")])
def test_the_miners_own_limit_gives_the_status_of_the_limit(tmp_path, database, monkeypatch, error, status):
    # the miner's own limit, equal to the watchdog's, may stop it before the watchdog does
    child = f'print("@@" + __import__("json").dumps({{"status": "error", "error": "{error}", "message": "x"}}))'
    monkeypatch.setattr(_execute, "_CHILD", child)
    result = _execute.run("PAMI.frequentPattern.basic.FPGrowth.FPGrowth", database, {"minSup": 40},
                          tmp_path / "o.jsonl", timeout=60, memoryLimitMB=4096)
    assert result["status"] == status and result["error"] == error


def test_a_small_memory_limit_ends_with_status_memory(tmp_path):
    rng = random.Random(2)
    items = [f"i{k}" for k in range(40)]
    dense = tmp_path / "dense.txt"
    dense.write_text("".join("\t".join(sorted(rng.sample(items, 34))) + "\n" for _ in range(600)))
    for _ in range(3):
        result = _execute.run("PAMI.frequentPattern.basic.ECLAT.ECLAT", str(dense), {"minSup": 0.25},
                              tmp_path / "m.jsonl", timeout=60, memoryLimitMB=150)
        assert result["status"] == "memory", result


def _approveExceptValidation(asked):
    def approve(request):
        asked.append(request["summary"])
        return "for the validation?" not in request["summary"]
    return approve


def test_manual_mode_gates_the_validation_runs(tmp_path, database):
    asked = []
    agent = PAMIAgent(policy=Policy(autonomy="manual", trialSeconds=60), folder=tmp_path,
                      approve=lambda request: asked.append(request["summary"]) or True)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED" and result.validation["status"] == "validated"
    assert len(asked) == 3 and "second implementation" in asked[1] and "after a separate approval" in asked[1]
    assert "for the validation?" in asked[2]
    # refused: only the checks that run no algorithm, and the status is partial with the reason
    asked = []
    agent = PAMIAgent(policy=Policy(autonomy="manual", trialSeconds=60, certifySeconds=0), folder=tmp_path / "refused",
                      approve=_approveExceptValidation(asked))
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED" and len(asked) == 3
    assert result.validation["status"] == "partial" and "not approved" in result.validation["note"]
    checks = {check["check"]: check for check in result.validation["checks"]}
    assert checks["measures"]["passed"] and checks["completeness"].get("skipped") and checks["agreement"]["skipped"]
    actions = [entry["action"] for entry in result.experiment.ledger.entries]
    assert "secondRun" not in actions and not list(result.folder.glob("validation-subdatabase*"))


def test_semi_mode_plan_names_the_validation_runs(tmp_path, database):
    agent, asked = _agent(tmp_path)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED" and len(asked) == 1
    summary = asked[0]["summary"]
    assert "second implementation" in summary and "on sub-databases, compared with plain enumeration" in summary
    assert "separate approval" not in summary


def test_gpu_approval_is_asked_once_in_full_mode(tmp_path, database, monkeypatch):
    from PAMI.agent import _agent as agentModule
    from PAMI.agent._registry import registry

    entries = dict(registry())
    gpuId = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    entries[gpuId] = dict(entries[gpuId], backend="cuda")
    monkeypatch.setattr(agentModule, "registry", lambda: entries)
    monkeypatch.setattr(agentModule, "compatible", lambda family, output, backends: [entries[gpuId]])
    agent, asked = _agent(tmp_path, autonomy="full", backends=("cpu", "cuda"))
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED" and result.algorithm == gpuId, result.reason
    assert len(asked) == 1 and "GPU or Spark" in asked[0]["summary"] and "full run" in asked[0]["summary"]


def test_thresholds_of_the_terminal_override_the_model(tmp_path, database, monkeypatch, capsys):
    import PAMI.agent

    reply = json.dumps({"family": "frequentPattern", "output": "all", "parameters": [{"name": "minSup", "value": 0.9}],
                        "primary": "runtime", "missing": []})
    monkeypatch.setattr(PAMI.agent, "OpenAICompatibleProvider", lambda url, model: Scripted(reply))
    code = main(["--database", database, "frequent patterns", "--url", "http://127.0.0.1:1", "--autonomy", "full",
                 "--folder", str(tmp_path), "--minSup", "0.3"])
    assert code == 0, capsys.readouterr().out
    report = next(tmp_path.glob("*/report.md")).read_text()
    assert "{'minSup': 0.3}" in report and "'minSup': 0.9" not in report     # a runtime may contain 0.9


def test_ranked_candidates_from_an_earlier_sample_are_not_dropped(tmp_path, monkeypatch):
    from PAMI.agent import _select

    rng = random.Random(4)
    path = tmp_path / "large.txt"
    path.write_text("".join("\t".join(sorted({f"i{rng.randint(1, 10)}" for _ in range(4)})) + "\n"
                            for _ in range(5000)))
    real = _select.run

    def run(algorithm, database, parameters, output, *args):
        with open(database) as file:                        # every candidate exceeds the limit on the larger samples
            if sum(1 for _ in file) > 600:
                return {"algorithm": algorithm, "status": "timeout", "message": "stopped: longer than 60 s"}
        return real(algorithm, database, parameters, output, *args)

    monkeypatch.setattr(_select, "run", run)
    found = _select.select(str(path), profile(str(path)), "frequentPattern", {"minSup": 0.2}, tmp_path,
                           fractions=[500 / 5000, 1.0], candidates=["PAMI.frequentPattern.basic.ECLAT.ECLAT",
                                                                    "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"])
    ranked = {row["algorithm"] for row in found["ranking"]}
    assert ranked and not ranked & set(found["dropped"]) and set(found["failedLater"]) == ranked
    monkeypatch.setattr("PAMI.agent._select.WHOLE", 500)     # so that samples are drawn
    agent, _ = _agent(tmp_path / "agent", autonomy="full", tuner=False)  # the tuner would take one sample
    result = agent.run(database=str(path), spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED", result.reason
    assert result.algorithm not in result.selection["dropped"]
    assert result.selection["failedLater"] and "earlier sample" in open(result.report).read()


def test_terminal_help_names_every_gated_step(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "approve every gated step: the plan, the trial and validation runs of --autonomy manual" in text
    assert "allow CUDA algorithms (approved once, in every mode, before their first run)" in text


@pytest.mark.parametrize("minSup", [401, 10 ** 12])
def test_a_minsup_above_the_number_of_transactions_is_validated(tmp_path, database, minSup):
    agent, _ = _agent(tmp_path, autonomy="full", certifySeconds=0)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": minSup}})
    assert result.state == "COMPLETED" and result.run["patterns"] == 0, result.reason
    assert result.validation["status"] == "validated"
    check = next(c for c in result.validation["checks"] if c["check"] == "completeness")
    assert check["parameters"]["minSup"] == 301         # a count above the sub-database of 300 transactions
    model = _model("FPGrowth", ["a"] * 400, {"minSup": 0.25})      # the same proportion of the sub-database
    assert model.scaled(100, tmp_path) == {"minSup": 25}
    assert _model("FPGrowth", ["a"] * 400, {"minSup": 2}).scaled(100, tmp_path) == {"minSup": 1}


def test_a_rejected_run_on_the_sub_database_skips_the_completeness_check(tmp_path, database):
    records = open(database).read().splitlines()
    model = _model("FPGrowth", records, {"minSup": 0.3})

    def execute(*args):
        raise _execute.ExecutionError("rejected")

    check = _validate.completeness(model.entry, {}, [], records, {"minSup": 0.3}, "\t", tmp_path, execute, model)
    assert check["passed"] and check["skipped"] and "rejected" in check["details"]


@pytest.mark.parametrize("kind", ["int64", "int32", "float32", "float64"])
def test_numpy_thresholds_are_plain_numbers(tmp_path, database, kind):
    import numpy

    value = getattr(numpy, kind)(120 if kind.startswith("int") else 0.3)
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": value}})
    assert result.state == "COMPLETED", result.reason
    assert type(result.spec["parameters"]["minSup"]) is (int if kind.startswith("int") else float)
    assert result.spec["parameters"]["minSup"] == (120 if kind.startswith("int") else 0.3)


def test_an_interruption_stops_the_child_and_cancels_the_experiment(tmp_path, database, monkeypatch):
    import subprocess

    import psutil

    started = []
    popen = subprocess.Popen

    def recording(*args, **keywords):
        started.append(popen(*args, **keywords))
        return started[-1]

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(_execute, "_CHILD", "import time\ntime.sleep(60)\n")
    monkeypatch.setattr(_execute.subprocess, "Popen", recording)
    monkeypatch.setattr(_execute.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _execute.run("PAMI.frequentPattern.basic.FPGrowth.FPGrowth", database, {"minSup": 0.5}, tmp_path / "o.jsonl")
    # the child was killed and reaped, not left running
    assert started and started[-1].poll() is not None and not psutil.pid_exists(started[-1].pid)
    monkeypatch.undo()

    def interrupted(request):
        raise KeyboardInterrupt

    agent = PAMIAgent(policy=Policy(trialSeconds=60), folder=tmp_path / "agent", approve=interrupted)
    with pytest.raises(KeyboardInterrupt):
        agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    folder = next((tmp_path / "agent").iterdir())
    assert json.loads((folder / "state.json").read_text())["state"] == "CANCELLED"
    ledger = Ledger(folder / "ledger.jsonl")
    assert ledger.verify() and ledger.entries[-1]["action"] == "interrupted"


def test_every_state_that_is_not_final_can_be_cancelled():
    from PAMI.agent._state import FINAL, TRANSITIONS

    assert all("CANCELLED" in following for state, following in TRANSITIONS.items() if state not in FINAL)


@pytest.mark.parametrize("given", [{"maxSeconds": 0}, {"maxMemoryMB": 0}, {"maxSeconds": -1}, {"maxMemoryMB": -5},
                                   {"trialSeconds": 0}, {"trialSeconds": None}, {"maxSeconds": "10"},
                                   {"maxSeconds": float("nan")}, {"targetPatterns": (0, 10)},
                                   {"targetPatterns": (10, 5)}, {"targetPatterns": (5,)}, {"autonomy": "auto"},
                                   {"backends": ("cpu", "tpu")}, {"backends": ()}])
def test_invalid_policies_are_rejected(given):
    with pytest.raises(ValueError, match="is invalid"):
        Policy(**given)


def test_a_policy_without_limits_runs(tmp_path, database):
    agent, asked = _agent(tmp_path, maxSeconds=None, maxMemoryMB=None)
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    assert result.state == "COMPLETED", result.reason
    assert "no time limit and no memory limit" in asked[-1]["summary"]


@pytest.mark.parametrize("option", ["--max-seconds", "--max-memory"])
def test_terminal_rejects_a_limit_of_zero(tmp_path, database, option, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(["--database", database, "--family", "frequentPattern", option, "0", "--minSup", "0.3"])
    assert stopped.value.code == 2 and f"{option} 0.0 is invalid" in capsys.readouterr().err


def _records(name, path):
    """The number of transactions that the definition of an algorithm reads."""
    entry = _model(name, ["1\ta"], {"minSup": 1} if name == "FPGrowth" else {"minSup": 1, "maxPer": 1}).entry
    return len(_definitions.read(entry, path)[1])


def testBlankLinesAreNotCounted(tmp_path):
    rng = random.Random(9)
    rows = [sorted({f"i{rng.randint(1, 10)}" for _ in range(rng.randint(2, 5))}) for _ in range(300)]
    plain, timed = tmp_path / "blank.txt", tmp_path / "blankTemporal.txt"
    plain.write_text("".join("\t".join(row) + "\n" + ("\n" if index % 3 == 0 else "")
                             for index, row in enumerate(rows)))
    timed.write_text("".join(f"{index + 1}\t" + "\t".join(row) + "\n" + ("\n" if index % 3 == 0 else "")
                             for index, row in enumerate(rows)))
    found = profile(plain)
    assert found["blankLines"] == 100 and found["transactions"] == 300
    assert _records("FPGrowth", plain) == 300
    found = profile(timed)
    assert found["blankLines"] == 100 and found["transactions"] == 300
    assert _records("PFPGrowth", timed) == 300
    # minSup=0.1 is a count of 30, since the blank lines are no transactions
    from PAMI.frequentPattern.basic.FPGrowth import FPGrowth
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth

    miner = FPGrowth(str(plain), 0.1, "\t")
    miner.mine()
    assert miner._minSup == 30
    miner = PFPGrowth(str(timed), 0.1, 0.5, "\t")
    miner.mine()
    assert miner._minSup == 30
    agent, asked = _agent(tmp_path / "agent")
    for path, spec in ((plain, {"family": "frequentPattern", "parameters": {"minSup": 0.1}}),
                       (timed, {"family": "periodicFrequentPattern", "parameters": {"minSup": 0.1, "maxPer": 0.5}})):
        result = agent.run(database=str(path), spec=spec)
        assert result.state == "COMPLETED" and result.validation["status"] == "validated", result.reason
        assert "Blank lines: 100 transactions without items" in asked[-1]["summary"]
        assert "- Blank lines: 100 transactions without items" in open(result.report).read()


def test_a_dataframe_is_written_to_the_experiment_folder(tmp_path, database, temporal):
    import pandas

    frame = pandas.DataFrame({"Transactions": [line.split("\t") for line in open(database).read().splitlines()]})
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=frame, spec={"family": "frequentPattern", "parameters": {"minSup": 0.3}})
    assert result.state == "COMPLETED" and result.validation["status"] == "validated", result.reason
    assert (result.folder / "database.txt").read_text() == open(database).read()
    entries = result.experiment.ledger.entries
    assert entries[0]["arguments"]["database"] == {"type": "pandas.DataFrame", "rows": 400,
                                                   "columns": ["Transactions"]}
    assert [entry["action"] for entry in entries[1:3]] == ["terms", "dataFrame"]
    rows = [line.split("\t") for line in open(temporal).read().splitlines()]
    frame = pandas.DataFrame({"TS": [int(row[0]) for row in rows], "Transactions": [row[1:] for row in rows]})
    result = agent.run(database=frame, spec={"family": "periodicFrequentPattern",
                                             "parameters": {"minSup": 10, "maxPer": 20}})
    assert result.state == "COMPLETED" and result.validation["status"] == "validated", result.reason
    assert (result.folder / "database.txt").read_text() == open(temporal).read()
    with pytest.raises(_profile.ProfileError, match="DataFrame"):
        profile(frame)


def test_an_ambiguous_database_is_profiled_as_temporal_for_a_temporal_family(tmp_path, monkeypatch):
    monkeypatch.setattr("PAMI.agent._select.WHOLE", 500)     # so that samples are drawn
    # three transactions per timestamp: the first column is distinct in a third of the lines, so the kind is
    # "transactional or temporal"; a temporal family reads it without the timestamps and samples it by a prefix
    rng = random.Random(5)
    rows = [[str((k + 2) // 3)] + [str(i) for i in sorted(rng.sample(range(1, 10), rng.randint(1, 4)))]
            for k in range(1, 1201)]
    path = tmp_path / "te.txt"
    path.write_text("".join("\t".join(row) + "\n" for row in rows))
    assert profile(path)["kind"] == "transactional or temporal"
    agent, _ = _agent(tmp_path / "exp", autonomy="full")
    result = agent.run(database=str(path), spec={"family": "periodicFrequentPattern",
                                                 "parameters": {"minSup": 0.2, "maxPer": 5}})
    assert result.state == "COMPLETED", result.reason
    average = sum(len(set(row[1:])) for row in rows) / len(rows)
    report = open(result.report).read()
    assert "- Kind: temporal; 1200 transactions, 9 distinct items" in report
    assert f"average {round(average, 4):g}" in report
    entries = result.experiment.ledger.entries
    reprofiled = [e for e in entries if e["action"] == "profile" and e["arguments"].get("kind") == "temporal"]
    assert len(reprofiled) == 1 and "ambiguous" in reprofiled[0]["arguments"]["reason"]
    assert reprofiled[0]["result"]["kind"] == "temporal" and reprofiled[0]["result"]["items"] == 9
    samples = sorted(result.folder.glob("sample-*.txt"))
    assert samples
    lines = path.read_text().splitlines()
    for sample in samples:
        chosen = sample.read_text().splitlines()
        assert chosen == lines[:len(chosen)], sample


def test_policy_accepts_numpy_numbers():
    numpy = pytest.importorskip("numpy")
    policy = Policy(maxSeconds=numpy.int64(10), maxMemoryMB=numpy.float64(512.5), trialSeconds=numpy.int32(5),
                    targetPatterns=(numpy.int64(10), numpy.int64(100)))
    assert (policy.maxSeconds, policy.maxMemoryMB, policy.trialSeconds, policy.targetPatterns) == (10, 512.5, 5,
                                                                                                    (10, 100))
    assert type(policy.maxSeconds) is int and type(policy.targetPatterns[0]) is int
    with pytest.raises(ValueError, match="maxSeconds"):
        Policy(maxSeconds=numpy.int64(0))
    with pytest.raises(ValueError, match="targetPatterns"):
        Policy(targetPatterns=(numpy.int64(10), numpy.int64(1)))


def testBlankLinesOfAUtilityDatabase(tmp_path):
    from PAMI.highUtilityPattern.basic.EFIM import EFIM

    path = tmp_path / "u.txt"
    path.write_text("a\tb:3:1\t2\n\n  \na\tc:9:4\t5\nb\tc:4:1\t3\n")
    found = profile(path)
    assert found["kind"] == "utility" and found["transactions"] == 3
    assert "not counted" in found["blankLinesNote"]
    miner = EFIM(str(path), 5)
    miner.mine()
    assert set(miner.getPatterns()) == {"a", "a\tc", "c"}


def testTheAgentStopsIfATransactionRepeatsAnItem(tmp_path):
    path = tmp_path / "d.txt"
    path.write_text("a\tb\nb\tc\nc\ta\tc\n" + "a\tb\n" * 20)
    agent, _ = _agent(tmp_path / "agent")
    result = agent.run(database=str(path), spec={"family": "frequentPattern", "parameters": {"minSup": 2}})
    assert result.state == "REQUIRES_USER_INPUT" and "line 3, item 'c': c\ta\tc" in result.reason


def testALineWithOnlyATimestampIsNoTransaction(tmp_path):
    from PAMI.agent._certify import certifyResult
    from PAMI.periodicFrequentPattern.basic.PFPGrowth import PFPGrowth
    path = tmp_path / "t.txt"
    path.write_text("1\ta\tb\n2\n3\ta\n4\ta\tb\n40\n")
    found = profile(path, kind="temporal")
    assert found["transactions"] == 3 and found["blankLines"] == 2 and found["temporal"]["last"] == 4
    miner = PFPGrowth(str(path), 0.6, 3)
    with pytest.warns(UserWarning, match="2 empty transactions"):
        miner.mine()
    assert {k: v for k, v in miner.getPatterns().items() if "\t" not in k} == {"a": [3, 2], "b": [2, 3]}
    assert certifyResult(miner.getPatterns(), "PAMI.periodicFrequentPattern.basic.PFPGrowth.PFPGrowth", str(path),
                         {"minSup": 0.6, "maxPer": 3})["status"] == "certified"


def test_the_model_option_names_the_default_claude_model(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "claude-opus-5-6" in text and "with --url, the model name sent to the server" in text


@pytest.mark.parametrize("family, kind", [("fuzzyFrequentPattern", "fuzzy"), ("uncertainFrequentPattern", "uncertain")])
def test_run_with_the_kind_given_by_the_user(tmp_path, family, kind):
    """The kinds fuzzy, temporalFuzzy, uncertain and temporalUncertain, which profile() takes and the message of the
    stop tells the user to give with kind=, were not readable by the fuzzy and uncertain families, so that the agent
    stopped with "reads fuzzy databases, but the database looks fuzzy"."""
    from PAMI.agent._agent import _READABLE
    assert {"fuzzy", "temporalFuzzy"} <= _READABLE["fuzzy"]
    assert {"uncertain", "temporalUncertain"} <= _READABLE["uncertain"]
    rng = random.Random(1)
    path = tmp_path / "values.txt"
    lines = []
    for _ in range(60):
        items = sorted({f"i{rng.randint(1, 5)}" for _ in range(3)})
        lines.append("\t".join(items) + ":" + "\t".join(str(round(rng.uniform(0.3, 1), 2)) for _ in items))
    path.write_text("\n".join(lines) + "\n")
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=str(path), spec={"family": family, "parameters": {"minSup": 5}}, kind=kind)
    assert result.state == "COMPLETED", result.reason


_GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
           "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")


def test_run_muse_with_the_arguments_of_mine(tmp_path):
    """The registry listed no threshold of Muse, whose thresholds are arguments of mine(), and the agent called mine()
    without arguments; the registry now records the arguments of mine(), which the agent checks and passes."""
    from PAMI.agent._registry import registry
    entry = registry()["PAMI.uncertainGraphMining.muse.muse.Muse"]
    assert entry["thresholds"] == ["minSup"]
    assert [p["name"] for p in entry["mineParameters"]] == ["minSup", "epsilon", "delta", "mode", "seed"]
    assert _execute.mineArguments(entry, {"minSup": 0.25, "seed": 0}) == {"minSup": 0.25, "seed": 0}
    database = tmp_path / "graphs.txt"
    database.write_text(_GRAPHS)
    agent, _ = _agent(tmp_path, autonomy="full")
    # the threshold of Muse was called minsup, which the agent could not advise; it is now minSup, which it advises
    result = agent.run(database=str(database), spec={"family": "uncertainGraphMining", "parameters": {}})
    assert result.state == "COMPLETED", result.reason
    assert 0 < result.run["parameters"]["minSup"] <= 1
    result = agent.run(database=str(database), spec={"family": "uncertainGraphMining",
                                                     "parameters": {"minSup": 0.25, "seed": 0}})
    assert result.state == "COMPLETED", result.reason
    assert result.run["patterns"] == 4
    result = agent.run(database=str(database), spec={"family": "uncertainGraphMining", "parameters": {"minSup": 2}})
    assert result.state == "REQUIRES_USER_INPUT" and "mine(minSup=2) is invalid" in result.reason


def _graphFile(path, graphs, probabilities=False, seed=3):
    """A graph database of ``graphs`` small graphs in gSpan's format, with edge probabilities for Muse."""
    rng, lines = random.Random(seed), []
    for g in range(graphs):
        lines.append(f"t # {g}")
        n = rng.randint(3, 6)
        lines += [f"v {v} {rng.randint(1, 3)}" for v in range(n)]
        edges = set()
        for _ in range(n + 1):
            a, b = sorted(rng.sample(range(n), 2))
            if (a, b) not in edges:
                edges.add((a, b))
                lines.append(f"e {a} {b} {rng.randint(0, 1)}" + (" 0.9" if probabilities else ""))
    path.write_text("\n".join(lines) + "\n")
    return path


def test_graph_profile_counts_graphs(tmp_path):
    path = _graphFile(tmp_path / "g.txt", 80)
    result = profile(path)
    assert result["kind"] == "graph" and result["transactions"] == 80 and result["lines"] > 500
    assert result["graph"]["graphs"] == 80 and result["items"] == 3


def test_graph_sample_draws_whole_graphs(tmp_path):
    from PAMI.uncertainGraphMining.muse.muse import Muse

    path = _graphFile(tmp_path / "g.txt", 200, probabilities=True)
    with open(path, "a") as file:
        file.write("t # -1\n")                                  # gSpan's closing line stays at the end
    samples = _profile.sample(path, tmp_path, [0.3], profile(path))
    text = open(samples[0.3]).read()
    assert text.count("t # ") == 61 and text.endswith("t # -1\n")
    blocks = [block for block in text.split("t # ")[1:]]
    original = {block.split("\n", 1)[0]: block for block in open(path).read().split("t # ")[1:]}
    assert all(block == original[block.split("\n", 1)[0]] for block in blocks)
    miner = Muse(samples[0.3])
    miner.mine(minSup=0.3, seed=0, mode="exact")                 # no "edge between undeclared vertices"


@pytest.mark.parametrize("family, parameters, probabilities", [
    ("uncertainGraphMining", {"minSup": 0.3, "seed": 0, "mode": "exact"}, True),
    ("subgraphMining", {"minSup": 200}, False)])
@pytest.mark.parametrize("graphs", [80, 1100])
def test_graph_miners_end_to_end(tmp_path, family, parameters, probabilities, graphs):
    path = _graphFile(tmp_path / "g.txt", graphs, probabilities)
    agent, _ = _agent(tmp_path / "exp", autonomy="full")
    result = agent.run(spec={"family": family, "parameters": parameters}, database=path)
    assert result.state == "COMPLETED", result.reason
    profiles = [json.loads(line)["result"] for line in open(result.folder / "ledger.jsonl")
                if json.loads(line).get("action") == "profile"]
    assert profiles[-1]["transactions"] == graphs and profiles[-1]["kind"] == "graph"
    trials = [json.loads(line) for line in open(result.folder / "ledger.jsonl")
              if json.loads(line).get("action") == "trial"]
    assert all(trial["result"]["status"] == "ok" for trial in trials)
    assert (graphs > 500) == any(trial["arguments"]["fraction"] < 1 for trial in trials)


def test_graph_plan_and_report_count_graphs(tmp_path):
    """The plan and the report of a graph database spoke of transactions, distinct items and a density; they now
    count graphs, vertex labels, vertices and edges, without a density."""
    path = _graphFile(tmp_path / "g.txt", 80)
    agent, asked = _agent(tmp_path / "exp")
    result = agent.run(spec={"family": "subgraphMining", "parameters": {"minSup": 40}}, database=path)
    assert result.state == "COMPLETED", result.reason
    assert "(80 graphs)" in asked[0]["summary"] and "transactions" not in asked[0]["summary"]
    report = (result.folder / "report.md").read_text()
    assert "- Kind: graph; 80 graphs, 3 vertex labels, " in report and "density" not in report
    assert "distinct items" not in report and "- Edges per graph: minimum " in report


def test_graph_family_on_a_transactional_database_requires_user_input(tmp_path, database):
    """A graph family on a database without graphs ended FAILED, whereas a transactional family on a graph database
    ends REQUIRES_USER_INPUT; both mismatches now end REQUIRES_USER_INPUT."""
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "subgraphMining", "parameters": {"minSup": 2}})
    assert result.state == "REQUIRES_USER_INPUT", result.reason
    assert "subgraphMining reads graph databases" in result.reason and "has no graphs" in result.reason


@pytest.mark.parametrize("text", ["a b:c:d\na:c:d\na b:c\nb:c:d\n",
                                  "a b -1 c -1 d -1 -2\na -1 c -1 d -1 -2\na b -1 c -1 -2\nb -1 c -1 d -1 -2\n"])
def test_both_formats_of_sequences(tmp_path, text):
    """Only PrefixSpan reads itemsets separated by a colon; the others would return 2 wrong patterns instead of 13."""
    from PAMI.agent import _execute
    from PAMI.agent._registry import registry
    path, counts = tmp_path / "sequences.txt", {}
    path.write_text(text)
    for entry in registry().values():
        if entry["family"] == "sequentialPattern":
            try:
                _execute.arguments(entry, path, {"minSup": 2}, " ")
            except _execute.ExecutionError as error:
                assert "colon" in str(error)
                continue
            found = _execute.run(entry["id"], path, {"minSup": 2}, tmp_path / "out.jsonl", " ")
            counts[entry["name"]] = found["patterns"]
    assert set(counts.values()) == {13} and len(counts) == (1 if ":" in text else 7)


def test_neighbours_of_sequences_with_another_separator(tmp_path, monkeypatch):
    """The checker reads the neighbours with their own separator, as the miner does; the right result was refused."""
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    (tmp_path / "db.txt").write_text("a -1 b c -1 d -1 -2\na b -1 c -1 -2\na -1 c -1 d -1 -2\nb -1 a c -1 d -1 -2\n")
    (tmp_path / "near.txt").write_text("a\tb\tc\td\nb\ta\tc\nc\ta\tb\td\nd\ta\tc\n")
    for family in ("georeferencedFrequentSequencePattern", "sequentialSpatialPattern"):
        result = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path).run(
            database=tmp_path / "db.txt", kind="sequence", spec={"family": family, "output": "all", "parameters": {
                "minSup": 2, "nFile": str(tmp_path / "near.txt")}})
        assert result.state == "COMPLETED", result.reason
        assert result.validation["status"] == "validated"


def test_fuzzy_coverage(tmp_path, monkeypatch):
    """FuzzyCMine reads membership values, although its family reads plain transactions; CMine must not get them."""
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    (tmp_path / "db.txt").write_text("bread\tmilk:0.9\t0.8\nbread\tbutter:1.0\t0.5\nmilk\tjam:0.6\t1.0\nbread\tmilk\tjam:0.5\t1.0\t1.0\n")
    result = PAMIAgent(policy=Policy(autonomy="full"), folder=tmp_path).run(
        database=tmp_path / "db.txt", kind="fuzzy", spec={"family": "coveragePattern", "output": "all", "parameters": {
            "minRF": 0.2, "minCS": 0.8, "maxOR": 0.5}})
    assert result.state == "COMPLETED", result.reason
    assert "FuzzyCMine" in json.dumps(result.summary(), default=str)


def test_trials_on_samples_use_adapted_thresholds():
    from PAMI.agent import _select

    growth, periodic = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", "PAMI.periodicFrequentPattern.basic.PFECLAT.PFECLAT"
    utility, plain = "PAMI.highUtilityPattern.basic.EFIM.EFIM", {"transactions": 100000}
    timed = {"transactions": 100000, "temporal": {"last": 200000}}
    assert _select.inSample(growth, {"minSup": 300}, 0.05, plain) == {"minSup": 15}
    assert _select.inSample(growth, {"minSup": "300"}, 0.05, plain) == {"minSup": 15}
    assert _select.inSample(growth, {"minSup": 3}, 0.05, plain) == {"minSup": 1}
    assert _select.inSample(growth, {"minSup": 0.003}, 0.05, plain) == {"minSup": 0.003}
    assert _select.inSample(growth, {"minSup": 300}, 1.0, plain) == {"minSup": 300}
    assert _select.inSample(periodic, {"minSup": 300, "maxPer": 5000}, 0.1, timed) == {"minSup": 30, "maxPer": 5000}
    assert _select.inSample(periodic, {"minSup": 0.01, "maxPer": 0.05}, 0.1, timed) == {"minSup": 0.01, "maxPer": 10000}
    assert _select.inSample(utility, {"minUtil": 5000}, 0.1, plain) == {"minUtil": 500}


def test_the_first_sample_is_large_enough_for_the_smallest_count():
    from PAMI.agent import _select

    growth = ["PAMI.frequentPattern.basic.FPGrowth.FPGrowth"]
    assert _select.sampleSizes(growth, {"minSup": 100}, 100000) == [10000, 40000]
    assert _select.sampleSizes(growth, {"minSup": 0.001}, 100000) == [10000, 40000]
    assert _select.sampleSizes(growth, {"minSup": 50000}, 100000) == [5000, 20000]
    assert _select.sampleSizes(growth, {"minSup": 2}, 100000) == [50000]
    assert _select.sampleSizes(growth, {"minSup": 2}, 400) == []
    assert _select.sampleSizes(growth, {"minSup": 2}, 10000) == [] and _select.sampleSizes(growth, {"minSup": 2}, 10001)


def test_an_easier_task_is_tried_when_no_candidate_finishes(tmp_path, database, monkeypatch):
    from PAMI.agent import _select

    growth, tried = "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", []
    real = _fakeRun(lambda a, d: ("ok", ["a"]))

    def run(algorithm, path, parameters, output, *args):
        tried.append(parameters["minSup"])
        result = real(algorithm, path, parameters, output, *args)
        return result if len(tried) > 2 else dict(result, status="timeout")

    monkeypatch.setattr(_select, "run", run)
    n = profile(database)["transactions"]
    found = _select.select(database, profile(database), "frequentPattern", {"minSup": 0.5}, tmp_path, candidates=[growth])
    assert [row["algorithm"] for row in found["ranking"]] == [growth]
    assert tried == [0.5, max(1, round(0.875 * n)), max(1, round(0.96875 * n))]


def test_a_small_database_is_mined_completely_and_slower_algorithms_remain_substitutes(tmp_path, monkeypatch):
    from PAMI.agent import _select

    path = tmp_path / "small.txt"
    path.write_text("a\tb\nb\tc\n" * 1500)
    fast, slow, limits = "PAMI.frequentPattern.basic.ECLAT.ECLAT", "PAMI.frequentPattern.basic.FPGrowth.FPGrowth", []
    real = _fakeRun(lambda a, d: ("ok" if a == fast else "timeout", ["a"]))

    def run(algorithm, database, parameters, output, sep, limit, memory):
        limits.append((algorithm, database, parameters["minSup"], limit))
        return real(algorithm, database, parameters, output)

    monkeypatch.setattr(_select, "run", run)
    found = _select.select(str(path), profile(str(path)), "frequentPattern", {"minSup": 300}, tmp_path,
                           candidates=[fast, slow])
    assert limits == [(fast, str(path), 300, _select.FIRST), (slow, str(path), 300, 3)]
    assert [row["algorithm"] for row in found["ranking"]] == [fast]
    assert found["slower"] == [slow] and slow in found["dropped"]
    assert PAMIAgent._others(found, fast) == [slow]


def test_the_algorithm_predicted_to_be_the_fastest_is_tried_first(tmp_path, database, monkeypatch):
    from PAMI.extras.tuning import _forAgent
    from PAMI.agent import registry

    keep = ["PAMI.frequentPattern.basic.FPGrowth.FPGrowth", "PAMI.frequentPattern.basic.Apriori.Apriori"]
    monkeypatch.setattr(_forAgent, "advise", lambda *a: {"reliable": True, "seconds": 1, "reason": "", "keep": keep,
                                                         "known": [e["id"] for e in registry().values()]})
    agent, _ = _agent(tmp_path, autonomy="full")
    result = agent.run(database=database, spec={"family": "frequentPattern", "parameters": {"minSup": 0.2}})
    assert result.state == "COMPLETED", result.reason
    trials = [e["arguments"]["algorithm"] for e in result.experiment.ledger.entries if e["action"] == "trial"]
    assert trials[:2] == keep
