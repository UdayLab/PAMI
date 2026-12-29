"""Studies of several runs, comparisons, the reasons of patterns, reports, and PAMI as a server for another agent."""

import io
import json
import math
import subprocess
import sys
from itertools import combinations

import pytest

from PAMI.agent import readDocument
from PAMI.chat import _conversation, _mcp, _mining, _studies, _tools
from test_chat import chat, models, service, store  # noqa: F401  (fixtures)
from test_teaching import _terminal, page  # noqa: F401

ROWS = [["bread", "milk"], ["bread", "milk", "jam"], ["bread"], ["milk", "jam"], ["bread", "milk"], ["tea"]]
LATER = [["bread"], ["bread", "jam"], ["tea", "jam"], ["tea", "jam"], ["bread", "tea", "jam"], ["tea"], ["milk"], ["tea"]]


@pytest.fixture(autouse=True)
def ownFolder(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))


def _add(chat, rows, name):  # noqa: F811
    data = "".join("\t".join(map(str, row)) + "\n" for row in rows).encode()
    return _mining.addDataset(chat, name, io.BytesIO(data), len(data), 10 ** 6)


def _run(chat, dataset, algorithm="FPGrowth", **parameters):  # noqa: F811
    run = _mining.propose(chat, dataset, algorithm, parameters or {"minSup": 2})
    _mining.start(chat, run).join()
    assert run["status"] == "ok", run
    return run


def _plan(*runs):
    return [{"dataset": dataset, "algorithm": algorithm, "parameters": parameters, "reason": f"for {algorithm}"}
            for dataset, algorithm, parameters in runs]


def _supports(rows, minSup):
    items = sorted({item for row in rows for item in row})
    counts = {frozenset(c): sum(set(c) <= set(row) for row in rows) for n in range(1, len(items) + 1)
              for c in combinations(items, n)}
    return {pattern: count for pattern, count in counts.items() if count >= minSup}


# ---- comparisons

def test_a_comparison_counts_every_pattern(chat):  # noqa: F811
    _add(chat, ROWS, "march.txt"), _add(chat, LATER, "april.txt")
    one, other = _supports(ROWS, 2), _supports(LATER, 2)
    _run(chat, "D1"), _run(chat, "D2")
    found = _studies.compare(chat, "R1", "R2", limit=100)
    assert (found["inBoth"], found["onlyInFirst"], found["onlyInSecond"]) == (
        len(one.keys() & other.keys()), len(one.keys() - other.keys()), len(other.keys() - one.keys()))
    assert found["measure"] == "Support as a share of the transactions" and not found["sameQuestion"]
    for row in found["largestChanges"]:
        key = frozenset(row["items"])
        assert math.isclose(row["first"], one[key] / 6, abs_tol=1e-6) and math.isclose(row["second"], other[key] / 8, abs_tol=1e-6)
    assert {frozenset(row["items"]) for row in found["onlyInFirstExamples"]} == one.keys() - other.keys()
    text = _studies.comparisonText(found)
    assert "Only in R1" in text and "due to chance" in text


def test_two_algorithms_agree_or_not(chat):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    _run(chat, "D1"), _run(chat, "D1", "ECLAT")
    found = _studies.compare(chat, "R1", "R2")
    assert found["sameQuestion"] and found["agree"] and "**agree**" in _studies.comparisonText(found)
    path = chat.folder / "R2.jsonl"
    lines = path.read_text().splitlines()
    record = json.loads(lines[0])
    record["values"][0] += 1
    path.write_text("\n".join([json.dumps(record), *lines[1:]]) + "\n")
    with _mining._cacheLock:
        _mining._cache.clear()
    found = _studies.compare(chat, "R1", "R2")
    assert not found["agree"] and "do not agree" in _studies.comparisonText(found)


def test_sequences_keep_their_events(chat):  # noqa: F811
    _add(chat, [["a", "b:c"]] * 2, "one.txt"), _add(chat, [["a:b", "c"]] * 2, "other.txt")
    for dataset in ("D1", "D2"):
        chat.find("datasets", dataset)["profile"].update(kind="sequence", separator="\t")
        _run(chat, dataset, "PrefixSpan", minSup=2)
    found = _studies.compare(chat, "R1", "R2", limit=100)
    assert ["<{a, b} {c}>"] in [row["items"] for row in found["onlyInFirstExamples"]]
    assert ["<{a} {b, c}>"] in [row["items"] for row in found["onlyInSecondExamples"]] and found["inBoth"] >= 3


def test_what_cannot_be_compared(chat):  # noqa: F811
    _add(chat, [["a"], ["a"]], "items.txt")
    _run(chat, "D1", minSup=1)
    chat.data["runs"].append(dict(chat.data["runs"][0], id="R9", status="proposed"))
    with pytest.raises(_mining.MiningError, match="waits for the approval"):
        _studies.compare(chat, "R1", "R9")
    with pytest.raises(_mining.MiningError, match="different runs"):
        _studies.compare(chat, "R1", "r1")


# ---- the reason of a pattern

def test_the_reason_of_a_pattern(chat):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    _run(chat, "D1")
    number = next(n for n, items, _ in _mining.patterns(chat, chat.data["runs"][0])[1] if set(items) == {"bread", "milk"})
    found = _studies.explain(chat, "R1", number, rows=True)
    assert found["satisfiesTheDefinition"] and found["transactionsWithPattern"] == 3 and found["rows"] == [1, 2, 5]
    assert found["transactionsWithItem"] == {"bread": 4, "milk": 4} and found["thresholds"] == {"minSup": 2}
    assert math.isclose(found["timesMoreThanIndependent"], (3 / 6) / (4 / 6 * 4 / 6), abs_tol=1e-3)
    assert found["shareOfTheOthersWithItem"] == {"bread": .75, "milk": .75}
    told = json.loads(_tools.call(chat, "explain_pattern", {"run": "R1", "number": number})[0])
    assert "rows" not in told and "timestamps" not in told
    assert "3 of 6 transactions" in _studies.explanationText(found)
    assert _tools.call(chat, "explain_pattern", {"run": "R1", "number": 999})[1]


def test_the_gaps_of_a_periodic_pattern(chat):  # noqa: F811
    _add(chat, [[t, "a", "b"] if t != 5 else [t, "c"] for t in (1, 2, 4, 5, 7, 8)], "times.txt")
    _run(chat, "D1", "PFPGrowthPlus", minSup=2, maxPer=4)
    number = next(n for n, items, _ in _mining.patterns(chat, chat.data["runs"][0])[1] if set(items) == {"a", "b"})
    found = _studies.explain(chat, "R1", number, rows=True)
    assert found["gaps"] == {"shortest": 1, "median": 1.5, "longest": 3} and found["timestamps"] == [1, 2, 4, 7, 8]


# ---- studies

def test_a_study_is_approved_once(chat, models, service):  # noqa: F811
    _add(chat, ROWS, "march.txt"), _add(chat, LATER, "april.txt")
    plan = {"title": "Two months", "question": "What has changed?", "runs": _plan(
        ("D1", "FPGrowth", {"minSup": 2}), ("D2", "FPGrowth", {"minSup": 2}))}
    service.replies += [[("propose_study", plan)], "Please approve the study.",
                        [("compare_runs", {"first": "R1", "second": "R2"})], "In S1, tea appears only in R2."]
    assert {"type": "study", "study": "S1"} in list(_conversation.answer(chat, models, "What has changed?"))
    assert [run["status"] for run in chat.data["runs"]] == ["proposed"] * 2          # nothing runs without approval
    study = _studies.find(chat, "S1")
    with pytest.raises(_mining.MiningError):
        _studies.report(chat, study)
    _studies.start(chat, study).join()
    assert study["status"] == "ended" and [run["status"] for run in chat.data["runs"]] == ["ok"] * 2
    assert "2 of 2 runs have a result" in chat.data["notes"][-1]
    study["ended"] = "2000"
    list(_conversation.answer(chat, models, "Explain"))
    text = _studies.report(chat, study)
    for part in ("What has changed?", "march.txt", "for FPGrowth", "### R1 and R2", "tea appears only in R2", "which can be wrong"):
        assert part in text
    for form in ("docx", "html", "md", "ipynb"):
        name, data, _ = _studies.export(chat, "S1", form)
        assert name == f"Two_months.{form}" and data


def test_the_topic_comes_from_the_conversation(chat):  # noqa: F811
    from PAMI.chat import _teaching

    _add(chat, ROWS, "march.txt")
    assert _teaching.topicOfChat(chat) is None
    _run(chat, "D1", "CHARM")
    assert _teaching.topicOfChat(chat) == "closed"
    _teaching.startQuiz(chat, "utility", 1)["added"] = "9999"
    assert _teaching.topicOfChat(chat) == "utility"


def test_a_plan_with_an_error_adds_nothing(chat):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    for runs in (_plan(("D1", "FPGrowth", {"minSup": 2}), ("D1", "NoSuch", {})), _plan(("D1", "FPGrowth", {"minSup": 2}))):
        text, failed = _tools.call(chat, "propose_study", {"title": "t", "question": "q", "runs": runs})
        assert failed and not chat.data["runs"] and not _studies.studies(chat)


def test_a_failed_run_does_not_end_the_study(chat):  # noqa: F811
    _add(chat, ROWS, "march.txt"), _add(chat, LATER, "april.txt")
    study = _studies.propose(chat, "t", "q", _plan(("D1", "FPGrowth", {"minSup": 2}), ("D2", "FPGrowth", {"minSup": 2})))
    chat.data["datasets"].pop(0)
    _studies.start(chat, study).join()
    assert [run["status"] for run in chat.data["runs"]] == ["error", "ok"] and "(removed)" in _studies.report(chat, study)


def test_a_study_can_be_stopped(chat, monkeypatch):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    study = _studies.propose(chat, "t", "q", _plan(*[("D1", "FPGrowth", {"minSup": 2})] * 3))
    begin = _mining.start

    def first(chat, run, *arguments):  # noqa: F811
        thread = begin(chat, run, *arguments)
        thread.join()
        _studies.stop(chat, study)
        return thread

    monkeypatch.setattr(_mining, "start", first)
    _studies.start(chat, study).join()
    assert study["status"] == "stopped" and [run["status"] for run in chat.data["runs"]] == ["ok", "proposed", "proposed"]


def test_a_failed_turn_takes_its_study_back(chat, models, service):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    plan = {"title": "t", "question": "q", "runs": _plan(*[("D1", "FPGrowth", {"minSup": 2})] * 2)}
    service.replies += [[("propose_study", plan)], 500]
    assert list(_conversation.answer(chat, models, "Study it"))[-1]["type"] == "error"
    assert not chat.data["runs"] and not _studies.studies(chat)


def test_the_code_of_the_report_gives_the_same_patterns(chat, tmp_path, monkeypatch, capsys):  # noqa: F811
    _add(chat, ROWS, "march.txt")
    _run(chat, "D1")
    (tmp_path / "march.txt").write_text("".join("\t".join(row) + "\n" for row in ROWS))
    monkeypatch.chdir(tmp_path)
    exec(_studies._code(chat, chat.data["runs"][0]), {})  # noqa: S102
    assert capsys.readouterr().out.strip().endswith(str(len(_supports(ROWS, 2))))


def test_a_study_in_the_terminal(store, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr("PAMI.chat._terminal.termsAccepted", lambda: True)
    path = tmp_path / "march.txt"
    path.write_text("".join("\t".join(row) + "\n" for row in ROWS))
    text = _terminal([f"/add {path}", "/run D1 FPGrowth minSup=2", "y", "/run D1 ECLAT minSup=2", "y", "/compare R1 R2",
                      "/why R1 1", "/why R1 x"])
    assert "agree" in text and "Transactions:" in text and "! the data have no item like 'x'" in text
    chat = store.chat(store.chats()[0]["id"])  # noqa: F811
    _studies.propose(chat, "Two ways", "Which is faster?", _plan(("D1", "FPGrowth", {"minSup": 2}), ("D1", "ECLAT", {"minSup": 2})))
    monkeypatch.setattr("PAMI.chat._terminal.Store", lambda: store)
    monkeypatch.setattr(store, "chats", lambda: [chat.data])                # the times of two new chats may be equal
    text = _terminal(["/open 1", "/study S1", "y", f"/report S1 {tmp_path / 'r.docx'}"])
    assert "Which is faster?" in text and "Saved" in text
    assert "Which is faster?" in " ".join(p["text"] for p in readDocument(tmp_path / "r.docx"))


def test_a_study_in_the_browser(page):  # noqa: F811
    path = "chats/" + page("POST", "chats")[1]["id"]
    data = "".join("\t".join(row) + "\n" for row in ROWS).encode()
    assert page("POST", path + "/datasets?name=march.txt", data, True)[0] == 200
    for algorithm in ("FPGrowth", "ECLAT"):
        run = page("POST", path + "/runs", {"dataset": "D1", "algorithm": algorithm, "parameters": {"minSup": 2}})[1]["runs"][-1]
        page("POST", f"{path}/runs/{run['id']}/start", {})
        while page("GET", path)[1]["runs"][-1]["status"] in ("running", "checking"):
            pass
    assert "agree" in page("GET", path + "/runs/R1/compare?other=R2")[1]["text"]
    assert "Transactions" in page("GET", path + "/runs/R1/why?number=1")[1]["text"]
    assert page("GET", path + "/runs/R1/why?number=99")[0] == 400 and page("POST", path + "/studies/S1/start", {})[0] == 400
    assert page("GET", path)[1]["studies"] == []


# ---- PAMI for another agent

def test_another_agent_mines_with_pami(tmp_path, monkeypatch):
    from PAMI.agent._terms import acceptTerms

    folder = tmp_path / "shop"
    folder.mkdir()
    (folder / "march.txt").write_text("".join("\t".join(row) + "\n" for row in ROWS))
    (tmp_path / "secret.txt").write_text("a\tb\n")
    (folder / "link.txt").symlink_to(tmp_path / "secret.txt")

    def talk(*calls):
        lines = [{"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                 {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}]
        lines += [{"jsonrpc": "2.0", "id": 2 + i, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
                  for i, (name, arguments) in enumerate(calls)]
        done = subprocess.run([sys.executable, "-m", "PAMI.agent", "--mcp", "--data", str(folder)], input="\n".join(
            [*map(json.dumps, lines), "no json", '{"jsonrpc": "2.0", "id": 99, "method": "server/discover"}']),
            capture_output=True, text=True, timeout=100)
        assert done.returncode == 0, done.stderr
        answers = {answer["id"]: answer for answer in map(json.loads, done.stdout.splitlines())}
        assert answers[0]["result"]["protocolVersion"] == "2025-06-18" and answers[99]["error"]["code"] == -32601
        assert answers[None]["error"]["code"] == -32700 and len(answers[1]["result"]["tools"]) == 16
        return [answers[2 + i]["result"] for i in range(len(calls))]

    assert talk(("list_algorithms", {"database": "transactional"}))[0]["isError"]     # the terms are not accepted yet
    acceptTerms()
    run = {"dataset": "D1", "algorithm": "FPGrowth", "parameters": {"minSup": 2}}
    found = talk(("add_dataset", {"path": "march.txt"}), ("run_algorithm", run), ("get_patterns", {"run": "R1"}),
                 ("add_dataset", {"path": "../secret.txt"}), ("add_dataset", {"path": "link.txt"}),
                 ("run_algorithm", {"dataset": "D1"}))
    assert [answer["isError"] for answer in found] == [False, False, False, True, True, True]
    assert json.loads(found[2]["content"][0]["text"])["matching"] == len(_supports(ROWS, 2))
    assert json.loads(found[1]["content"][0]["text"])["check"] == "validated"


def test_messages_that_are_no_requests():
    session = _mcp.Session(["."])
    assert _mcp.respond(session, [])["error"]["code"] == -32600
    assert _mcp.respond(session, {"jsonrpc": "2.0", "id": 1, "result": {}}) is None
    assert _mcp.respond(session, {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "teach"}})["error"]
