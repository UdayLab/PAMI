"""The memory of PAMI.agent: earlier experiments are listed, repeated with changes, and really deleted."""

import json
import shutil

import pytest

from PAMI.agent import Memory, ModelProvider, PAMIAgent, Policy, _agent
from PAMI.agent.__main__ import main

ROWS = "a\tb\tc\na\tb\na\tc\nb\tc\na\tb\tc\n"
FREQUENT = {"family": "frequentPattern", "parameters": {"minSup": 3}}


class Reader(ModelProvider):
    """A model whose answers are given."""

    name = "reader"
    remote = False

    def __init__(self, *answers):
        self.answers, self.contexts = list(answers), []

    def structured(self, messages, schema, system=None):
        self.contexts.append(json.loads(messages[0]["content"]))
        return self.answers.pop(0)

    def metadata(self):
        return {"provider": self.name}


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "db.txt"
    path.write_text(ROWS)
    return path


def _agent_(tmp_path, provider=None, asked=None):
    return PAMIAgent(provider, Policy(autonomy="semi", explore=False), lambda request: asked.append(request["summary"]) is None
                     if asked is not None else True, tmp_path / "e")


def _run(agent, **given):
    result = agent.run(**given)
    assert result.state == "COMPLETED", result.reason
    return result


def test_an_experiment_is_repeated_with_changes(tmp_path, database, monkeypatch):
    asked = []
    agent = _agent_(tmp_path, asked=asked)
    monkeypatch.chdir(tmp_path)
    first = _run(agent, database="db.txt", spec=dict(FREQUENT, output="closed"))
    monkeypatch.chdir("/")                                             # the file is found from another folder
    second = _run(agent, spec={"previous": True})
    assert second.getPatterns() == first.getPatterns() and second.spec["output"] == "closed"
    third = _run(agent, spec={"previous": True, "output": "all"}, parameters={"minSup": 2})
    assert third.parameters == {"minSup": 2} and len(third.getPatterns()) == 7
    again = _run(agent, spec={"previous": first.experiment.id})        # not the last one
    assert again.parameters == {"minSup": 3}
    assert first.experiment.id in asked[-1] and "has changed" not in asked[-1]
    database.write_text(ROWS + "a\n")
    _run(agent, spec={"previous": True})
    assert "since which the file has changed" in asked[-1]
    other = tmp_path / "other.txt"
    other.write_text("x\ty\n" * 4)
    assert len(_run(agent, database=str(other), spec={"previous": True}).getPatterns()) == 1


def test_an_advised_threshold_and_a_goal(tmp_path, database):
    agent = _agent_(tmp_path)
    first = _run(agent, database=str(database), spec={"family": "frequentPattern"})
    assert _run(agent, spec={"previous": True}).parameters == first.parameters
    goal = _run(agent, spec={"previous": True, "goal": {"minPatterns": 7}})
    assert goal.extra["goal"]["met"] and len(goal.getPatterns()) == 7
    assert "goal" in _run(agent, spec={"previous": True}).extra
    fixed = _run(agent, spec={"previous": True, "parameters": {"minSup": 4}})
    assert "goal" not in fixed.extra and fixed.parameters == {"minSup": 4}


def test_tables_and_dataframes_are_repeated(tmp_path):
    import pandas

    text = "order,item,price\n1,a,1.5\n1,b,2\n2,a,1.5\n2,b,3\n3,a,1.5\n"
    (tmp_path / "t.csv").write_text(text)
    agent = _agent_(tmp_path)
    spec = {"family": "highUtilityPattern", "parameters": {"minUtil": 4.5}}
    frame = pandas.read_csv(tmp_path / "t.csv")
    for database in (str(tmp_path / "t.csv"), frame):
        first = _run(agent, database=database, spec=spec)
        assert first.parameters == {"minUtil": 45} and len(first.getPatterns()) == 3
        assert _run(agent, spec={"previous": True}).parameters == {"minUtil": 45}
    rows = pandas.DataFrame({"Transactions": [["a", "b"], ["a", "b"], ["a"]]})
    first = _run(agent, database=rows, spec={"family": "frequentPattern", "parameters": {"minSup": 2}})
    assert _run(agent, spec={"previous": True}).getPatterns() == first.getPatterns()


def test_nothing_to_repeat(tmp_path, database):
    agent = _agent_(tmp_path)
    result = agent.run(spec={"previous": True})
    assert result.state == "REQUIRES_USER_INPUT" and "no earlier experiment" in result.reason
    first = _run(agent, database=str(database), spec=FREQUENT)
    result = agent.run(spec={"previous": "20200101T000000-abcdef"})
    assert result.state == "REQUIRES_USER_INPUT" and "20200101T000000-abcdef" in result.reason
    database.unlink()
    result = agent.run(spec={"previous": first.experiment.id})
    assert result.state == "FAILED" and "does not exist" in result.reason


def test_a_model_refers_to_the_last_experiment(tmp_path, database):
    answer = {"family": "frequentPattern", "output": "all", "parameters": [{"name": "minSup", "value": 2}],
              "primary": "runtime", "goal": None, "significant": False, "alpha": None, "missing": []}
    provider = Reader(answer, dict(answer, previous=True), dict(answer, previous=False), answer)
    agent = _agent_(tmp_path, provider)
    result = agent.run("the same with minSup 2")
    assert result.state == "REQUIRES_USER_INPUT" and not provider.contexts          # nothing to refer to
    _run(agent, database=str(database), spec=FREQUENT)
    provider.answers.pop(0)
    assert _run(agent, objective="the same with minSup 2").parameters == {"minSup": 2}
    assert provider.contexts[0]["lastExperiment"] == {"family": "frequentPattern", "output": "all", "goal": None, "conditions": None,
                                                      "primary": "runtime", "significant": False, "alpha": None,
                                                      "parameters": {"minSup": 3}}
    assert "db.txt" not in json.dumps(provider.contexts)
    result = agent.run("find frequent patterns")                       # a file is never guessed
    assert result.state == "REQUIRES_USER_INPUT" and "no database was given" in result.reason


def test_deleting_removes_every_file(tmp_path, database):
    agent = _agent_(tmp_path)
    first, second = (_run(agent, database=str(database), spec=FREQUENT) for _ in range(2))
    memory = Memory(tmp_path / "e")
    (tmp_path / "e" / "mine").mkdir()                                  # a folder of the user
    assert {entry["id"] for entry in memory.entries()} == {first.experiment.id, second.experiment.id}
    entry = memory.entries()[0]
    assert entry["patterns"] == 6 and entry["database"] == str(database) and entry["repeatable"]
    memory.delete(first.experiment.id)
    assert not first.experiment.folder.exists() and database.exists()
    for name in (first.experiment.id, "mine", "../e", "..", ""):
        with pytest.raises(KeyError):
            memory.delete(name)
    (tmp_path / "link").symlink_to(second.experiment.folder)
    assert memory.clear() == 1 and memory.entries() == [] and (tmp_path / "e" / "mine").is_dir()


def test_a_stopped_experiment_is_listed_too(tmp_path):
    result = _agent_(tmp_path).run(spec=FREQUENT)
    assert result.state == "FAILED"
    entry, = Memory(tmp_path / "e").entries()                          # it holds the request of the user
    assert not entry["repeatable"] and "frequentPattern" in entry["request"]


def test_terminal(tmp_path, database, capsys, monkeypatch):
    folder = ["--folder", str(tmp_path / "e")]
    assert main(["--database", str(database), "--family", "frequentPattern", "--minSup", "3", "--yes", *folder]) == 0
    assert main(["--again", "--minSup", "2", "--yes", *folder]) == 0
    assert "Patterns: 7 in" in capsys.readouterr().out
    assert main(["--history", *folder]) == 0
    output = capsys.readouterr().out
    assert "{'minSup': 2}" in output and "7 patterns" in output and "2 experiments in" in output
    monkeypatch.setattr("sys.stdin", None)
    assert main(["--forget", "all", *folder]) == 2 and len(Memory(tmp_path / "e").entries()) == 2
    name = Memory(tmp_path / "e").entries()[0]["id"]
    assert main(["--forget", name, "--yes", *folder]) == 0 and len(Memory(tmp_path / "e").entries()) == 1
    assert main(["--forget", name, "--yes", *folder]) == 2
    assert main(["--forget", "all", "--yes", *folder]) == 0 and Memory(tmp_path / "e").entries() == []


def test_whole():
    assert _agent._whole(4.5 * 10) == 45 and _agent._whole(0.55) == 0.55 and isinstance(_agent._whole(7.0), int)


# ---- defects that an independent review has found

def test_a_running_experiment_is_not_deleted(tmp_path, database):
    memory, seen = Memory(tmp_path / "e"), []

    def approve(request):
        name = memory.entries()[0]["id"]
        with pytest.raises(ValueError, match="still running"):
            memory.delete(name)
        seen.append(memory.clear())
        return True

    agent = PAMIAgent(None, Policy(autonomy="semi"), approve, tmp_path / "e")
    result = _run(agent, database=str(database), spec=FREQUENT)
    assert set(seen) == {0} and result.getPatterns() and memory.clear() == 1 and not memory.entries()


def test_a_deleted_folder_ends_the_run(tmp_path, database):
    agent = PAMIAgent(None, Policy(autonomy="semi", explore=False), lambda request: shutil.rmtree(next((tmp_path / "e").iterdir()))
                      or True, tmp_path / "e")
    result = agent.run(database=str(database), spec=FREQUENT)
    assert result.state == "CANCELLED" and "was deleted" in result.reason and not list((tmp_path / "e").iterdir())


def test_another_output_drops_thresholds_that_do_not_apply(tmp_path, database):
    agent = _agent_(tmp_path)
    _run(agent, database=str(database), spec={"family": "frequentPattern", "output": "topk", "parameters": {"k": 2}})
    result = _run(agent, spec={"previous": True, "output": "all", "parameters": {"minSup": 3}})
    assert result.parameters == {"minSup": 3}


def test_a_request_switches_a_setting_off(tmp_path, database):
    keep = {"family": "frequentPattern", "output": "all", "parameters": [], "primary": None, "goal": None,
            "significant": None, "alpha": None, "missing": [], "previous": True}
    agent = _agent_(tmp_path, Reader(keep, dict(keep, significant=False)))
    _run(agent, database=str(database), spec=dict(FREQUENT, significant=True, primary="memory"))
    same = _run(agent, objective="the same again")
    assert same.spec["significant"] and same.spec["primary"] == "memory"
    assert not _run(agent, objective="the same, but all patterns").spec["significant"]


def test_the_last_experiment_of_a_second(tmp_path, monkeypatch):
    monkeypatch.setattr(_agent, "now", lambda: "2026-12-27T10:00:00+09:00")
    agent = _agent_(tmp_path)
    names = [agent._new("x").id for _ in range(8)]
    assert [entry["id"] for entry in Memory(tmp_path / "e").entries()] == names[::-1]


def test_again_in_the_terminal_changes_the_output(tmp_path, database, capsys):
    folder = ["--folder", str(tmp_path / "e")]
    assert main(["--database", str(database), "--family", "frequentPattern", "--minSup", "2", "--yes", *folder]) == 0
    assert main(["--again", "--output", "maximal", "--memory", "--yes", *folder]) == 0
    kept = Memory(tmp_path / "e").recall()
    assert kept["spec"]["output"] == "maximal" and kept["spec"]["primary"] == "memory"
    capsys.readouterr()
