"""Tests of PAMI.assistant that need neither a model nor a network: a scripted server stands in for the model."""

import hashlib
import json
from io import BytesIO

import pytest

from PAMI.assistant import Assistant, DEFAULT_MODEL, MODELS
from PAMI.assistant import _download, _hardware, _knowledge, _tools
from PAMI.assistant._registry import Model

GiB = 1024 ** 3
DATABASE = "a\tb\tc\na\tb\na\tc\nb\tc\na\tb\tc\n"


def machine(memory, gpus=()):
    return _hardware.Hardware(cores=8, totalMemory=memory, availableMemory=memory, gpus=gpus, system="Linux-x86_64")


def test_default_model_is_qwen4():
    assert DEFAULT_MODEL == "Qwen4-35B-A3B"
    model = MODELS[DEFAULT_MODEL]
    assert model.license == "Apache-2.0"
    sizes = [sum(size for _, size, _ in files) for files in model.quantizations.values()]
    assert sizes == sorted(sizes)                       # listed from the smallest to the largest


@pytest.mark.parametrize("hardware, device, expected", [
    (machine(28 * GiB), "auto", ("cpu", "UD-IQ2_XXS")),                     # this kind of 32 GB machine
    (machine(64 * GiB), "auto", ("cpu", "Q8_0")),
    (machine(16 * GiB, gpus=(("GPU", 48 * GiB),)), "auto", ("gpu", "UD-Q4_K_M")),
    (machine(64 * GiB, gpus=(("GPU", 8 * GiB),)), "auto", ("cpu", "Q8_0")),  # too small a GPU: the CPU
    (machine(64 * GiB, gpus=(("GPU", 80 * GiB),)), "cpu", ("cpu", "Q8_0")),
])
def test_quantization_fits_the_memory(hardware, device, expected):
    assert _hardware.chooseQuantization(MODELS[DEFAULT_MODEL], hardware, device) == expected


@pytest.mark.parametrize("hardware, device, message", [
    (machine(8 * GiB), "auto", "No quantization"),
    (machine(64 * GiB), "gpu", "needs an NVIDIA GPU"),
    (machine(64 * GiB, gpus=(("GPU", 8 * GiB),)), "gpu", "GPU memory"),
    (machine(64 * GiB), "tpu", "device must be"),
])
def test_quantization_errors(hardware, device, message):
    with pytest.raises(ValueError, match=message):
        _hardware.chooseQuantization(MODELS[DEFAULT_MODEL], hardware, device)


def test_index_finds_the_named_class_and_section():
    best = _knowledge.index().search("what are the parameters of FPGrowth", k=3)
    assert best[0].source == "PAMI.frequentPattern.basic.FPGrowth.FPGrowth"
    assert any(passage.section == "Parameters" for passage in best)
    assert _knowledge.tokens("minSup") == ["minsup", "min", "sup"]


_GRAPHS = ("t # 0\nv 0 1\nv 1 2\nv 2 2\nv 3 1\ne 0 1 0 0.5\ne 1 2 0 0.5\ne 0 3 0 1.0\n"
           "t # 1\nv 0 1\nv 1 2\nv 2 2\ne 0 1 0 0.8\ne 0 2 0 0.6\n")


def test_tools_run_muse_with_the_arguments_of_mine():
    """describe_algorithm left out the thresholds of Muse, which are arguments of mine(), and run_algorithm called
    mine() without arguments, so that Muse raised TypeError; the arguments of mine() are now listed and passed."""
    described = _tools.call("describe_algorithm", {"name": "Muse"})
    ofMine = {rule["parameter"]: rule for rule in described["constraints"] if rule.get("argumentOf") == "mine()"}
    assert list(ofMine) == ["minSup", "epsilon", "delta", "mode", "seed"]
    assert ofMine["minSup"]["default"] is None and ofMine["epsilon"]["default"] == "0.1"
    result = _tools.call("run_algorithm", {"algorithm": "Muse", "database": _GRAPHS,
                                           "parameters": {"minSup": 0.25, "seed": 0}})
    assert result.get("numberOfPatterns") == 4, result
    assert result["parameters"] == {"minSup": 0.25, "seed": 0}
    invalid = _tools.call("run_algorithm", {"algorithm": "Muse", "database": _GRAPHS,
                                            "parameters": {"minSup": 1.5}})
    assert "mine(minSup=1.5) is invalid" in invalid["error"]
    assert "(argument of mine(), required)" in invalid["constraints"]


def test_tools_report_a_missing_required_argument_of_mine():
    """run_algorithm('Muse', ..., {}) called mine() without minSup and returned the raw TypeError; the constraint
    check now names the missing argument before any run."""
    result = _tools.call("run_algorithm", {"algorithm": "Muse", "database": _GRAPHS, "parameters": {}})
    assert result["error"].startswith("InvalidParameterError: Muse: the required argument 'minSup' of mine() is "
                                      "missing"), result


def test_tools_run_pami():
    result = _tools.call("run_algorithm", {"algorithm": "FPGrowth", "database": DATABASE,
                                           "parameters": {"minSup": 3}})
    assert result["numberOfPatterns"] == 6 and result["algorithm"].endswith("FPGrowth.FPGrowth")
    error = _tools.call("run_algorithm", json.dumps({"algorithm": "FPGrowth", "database": DATABASE,
                                                     "parameters": {"minimumSupport": 3}}))
    assert "InvalidParameterError" in error["error"] and "no parameter 'minimumSupport'" in error["error"]
    invalid = _tools.call("run_algorithm", {"algorithm": "FPGrowth", "database": DATABASE, "parameters": {"minSup": 0}})
    assert "minSup=0 is invalid" in invalid["error"] and "a float in (0, 1]" in invalid["constraints"]
    described = _tools.call("describe_algorithm", {"name": "FPGrowth"})
    assert {"minSup", "iFile"} <= {rule["parameter"] for rule in described["constraints"]}
    assert "Validity constraints" in described["sections"]
    statistics = _tools.call("database_statistics", {"database": DATABASE})
    assert statistics["DatabaseSize"] == 5 and statistics["NumberOfItems"] == 3
    assert "Usage" in _tools.call("terminal_usage", {"algorithm": "FPGrowth"})["output"]
    assert "periodicFrequentPattern" in _tools.call("list_algorithms", {"database": "temporal"})
    assert "no algorithm" in _tools.call("describe_algorithm", {"name": "NoSuchMiner"})["error"]
    assert "unknown tool" in _tools.call("format_disk", {})["error"]
    assert "not JSON" in _tools.call("list_algorithms", "{not json")["error"]


class ScriptedServer:
    """Answers with a tool call first, then with the text, and records the conversations it receives."""

    def __init__(self):
        self.received = []
        self.closed = False

    def chat(self, messages, tools=None, **options):
        self.received.append(list(messages))
        if messages[-1]["role"] == "user":
            arguments = json.dumps({"algorithm": "FPGrowth", "database": DATABASE, "parameters": {"minSup": 3}})
            return {"content": "", "tool_calls": [{"id": "1", "type": "function",
                                                    "function": {"name": "run_algorithm", "arguments": arguments}}]}
        result = json.loads(messages[-1]["content"])
        return {"content": f"FPGrowth finds {result['numberOfPatterns']} patterns at minSup 3."}

    def close(self):
        self.closed = True


def test_assistant_grounds_answers_in_tools_and_documentation():
    server = ScriptedServer()
    with Assistant(server=server) as assistant:
        answer = assistant.ask("Show the frequent patterns of FPGrowth at minSup 3")
        assert str(answer) == "FPGrowth finds 6 patterns at minSup 3."
        assert answer.toolCalls[0]["tool"] == "run_algorithm"
        assert "PAMI.frequentPattern.basic.FPGrowth.FPGrowth" in answer.sources
        first = server.received[0]
        assert first[0]["role"] == "system" and "Never compute" in first[0]["content"]
        assert "Documentation passages" in first[-1]["content"]
        assistant.ask("And at minSup 2?")
        assert server.received[-2][1]["content"].startswith("Show the frequent")     # the follow-up has history
        assistant.reset()
        assert assistant._history == []
    assert server.closed


def test_unknown_model_and_quantization():
    with pytest.raises(ValueError, match="Unknown model"):
        Assistant(model="NoSuchModel")
    with pytest.raises(ValueError, match="no quantization"):
        Assistant(quantization="Q1")


def _fakeModel(content):
    digest = hashlib.sha256(content).hexdigest()
    return Model(name="Tiny", repository="example/Tiny-GGUF", revision="0" * 40, license="Apache-2.0", source="",
                 quantizations={"A": (("A/tiny-00001-of-00002.gguf", len(content), digest),
                                      ("shared-00002-of-00002.gguf", len(content), digest)),
                                "B": (("B/tiny-00001-of-00002.gguf", len(content), digest),
                                      ("shared-00002-of-00002.gguf", len(content), digest))})


def test_model_files_are_verified_and_shared(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path))
    content = b"GGUF weights"
    urls = []

    def serve(request, timeout):
        urls.append(request.full_url)
        response = BytesIO(content)
        response.status = 200
        return response

    monkeypatch.setattr(_download, "urlopen", serve)
    model = _fakeModel(content)
    first = _download.modelFiles(model, "A", progress=False)
    assert [path.read_bytes() for path in first] == [content, content]
    assert len(urls) == 1                               # both files have the same SHA-256: one download
    second = _download.modelFiles(model, "B", progress=False)
    assert second[0].read_bytes() == content and len(urls) == 1
    with pytest.raises(FileNotFoundError):
        _download.modelFiles(_fakeModel(b"other"), "A", download=False)


def test_corrupted_download_is_discarded(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path))

    def serve(request, timeout):
        response = BytesIO(b"GGUF weightz")             # same size, other bytes
        response.status = 200
        return response

    monkeypatch.setattr(_download, "urlopen", serve)
    with pytest.raises(OSError, match="SHA-256"):
        _download.modelFiles(_fakeModel(b"GGUF weights"), "A", progress=False)
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]


def test_llama_server_from_the_environment(tmp_path, monkeypatch):
    program = tmp_path / "llama-server"
    program.write_text("")
    monkeypatch.setenv("PAMI_LLAMA_SERVER", str(program))
    assert _download.llamaServer() == program
    monkeypatch.setenv("PAMI_LLAMA_SERVER", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError, match="PAMI_LLAMA_SERVER"):
        _download.llamaServer()


def test_terminal_hardware_report(capsys, monkeypatch):
    import PAMI.assistant.__main__ as cli
    from PAMI.assistant._hardware import Hardware
    from PAMI.assistant.__main__ import main
    gib = 1 << 30            # a fixed machine, so that the report does not depend on the memory free at the moment
    monkeypatch.setattr(cli, "detect", lambda: Hardware(cores=16, totalMemory=32 * gib, availableMemory=30 * gib,
                                                        gpus=(), system="Linux-x86_64"))
    assert main(["--hardware"]) == 0
    assert "Qwen4-35B-A3B (default)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["--url", "http://127.0.0.1:9"])          # no question


# --- the benchmark: a correct answer to every task scores 5, and a wrong one less ---

GOLD = {
    "Q1-minRF": "minRF is the minimum relative frequency of an item: the fraction of the transactions that contain "
                "the item must be at least minRF for the item to be a coverage item.",
    "Q2-utility": "Utility pattern mining finds itemsets whose utility is at least minUtil. The utility of an item is "
                  "its quantity (internal utility) times its unit profit (external utility). Format: items, the "
                  "transaction utility and the item utilities, separated by colons:\n\na b c:10:2 3 5\nb d:7:4 3\n",
    "Q3-separator": "The sep parameter, a string, sets the separator; it defaults to a tab, sep='\\t', and "
                    "sep=',' reads comma-separated files.",
    "Q4-import": "```python\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\n"
                 "miner = FPGrowth('sampleDB.txt', minSup=3)\n```",
    "Q5-RSFPGrowth": "```python\nfrom PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth\n"
                     "miner = RSFPGrowth('sampleDB.txt', 3, 0.5, sep='\\t')\nminer.mine()\n"
                     "miner.save('RSFP_results.txt')\n```",
    "Q6-terminal": "Give the input file, the output file, maxPer, minPS and minRec:\n```bash\n"
                   "python -m PAMI.recurringPattern.basic.RPGrowth temporal.txt patterns.txt 5 3 2 '\\t'\n```",
    # databaseSize counts itemsets, not sequences: generate more and keep the first 1000 sequences
    "Q7-sequential": "```python\nfrom PAMI.extras.syntheticDataGenerator.SequentialDatabase import SequentialDatabase\n"
                     "generator = SequentialDatabase(databaseSize=8000, numItems=50, avgItemsPerPatterns=5, "
                     "avgPatternsPerSequence=4)\ngenerator.create()\n"
                     "sequences = generator.getTransactions()['sequence'][:1000]\n"
                     "open('Sequential1Database.csv', 'w').write('\\n'.join(sequences) + '\\n')\n```",
    "Q8-timeSeries": "```python\nimport pandas as pd\nfrom PAMI.extras.convert.denseDF2DB import denseDF2DB\n"
                     "frame = pd.read_csv('pollution.csv', index_col='TS')\n"
                     "denseDF2DB(frame).convert2MultipleTimeSeries('multipleTimeSeries.txt', '>=', 35, 4)\n```",
    "Q9-transactional": "```python\nimport random\nwith open('new_synth.txt', 'w') as file:\n"
                        "    for _ in range(19987):\n"
                        "        items = random.sample(range(1, 1000), random.randint(5, 15))\n"
                        "        file.write('\\t'.join(map(str, items)) + '\\n')\n```",
    "Q10-transactionIds": "```python\nimport random\nids = random.sample(range(1, 100000), 19987)\n"
                          "with open('transactions_ids.txt', 'w') as file:\n    for tid in ids:\n"
                          "        items = random.sample(range(1, 1000), random.randint(5, 15))\n"
                          "        file.write('\\t'.join(map(str, [tid] + items)) + '\\n')\n```",
    "Q11-mineDataset": "```python\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\n"
                       "miner = FPGrowth('Transactional_sample.csv', 30, sep='\\t')\nminer.mine()\n"
                       "miner.save('patterns.txt')\n```",
}

WRONG = {
    "Q4-import": "```python\nfrom pami import fpgrowth\n```",
    "Q5-RSFPGrowth": "```python\nfrom PAMI.relativeFrequentPattern.basic.RSFPGrowth import RSFPGrowth\n"
                     "miner = RSFPGrowth('sampleDB.txt', 0.5)\nminer.mine()\n```",                    # no minSup
    "Q6-terminal": "```bash\npython3 RPGrowth.py temporal.txt 5\n```",
    "Q9-transactional": "```python\nfrom mlxtend.frequent_patterns import fpgrowth\n```",
    "Q10-transactionIds": "```python\nimport random\nwith open('transactions_ids.txt', 'w') as file:\n"
                          "    for tid in range(19987):\n        file.write(str(tid) + '\\t1\\t1\\t2\\t3\\t4\\n')\n```",
    "Q11-mineDataset": "```python\nfrom PAMI.frequentPattern.basic.FPGrowth import FPGrowth\n"
                       "miner = FPGrowth('Transactional_sample.csv', 3)\nminer.mine()\nminer.save('patterns.txt')\n```",
}


def test_benchmark_has_the_thesis_tasks_in_three_styles():
    from PAMI.assistant.benchmark import STYLES, TASKS
    from PAMI.assistant.benchmark._questions import prompt
    assert len(TASKS) == 11 and STYLES == ("zero-shot", "one-shot", "few-shot")
    task = TASKS[0]
    assert prompt(task, "zero-shot") == task["question"]
    assert prompt(task, "one-shot").count("Example question") == 1
    assert prompt(task, "few-shot").count("Example question") == len(task["examples"])
    with pytest.raises(ValueError, match="style"):
        prompt(task, "two-shot")


@pytest.mark.parametrize("taskId", list(GOLD))
def test_correct_answers_score_five(taskId):
    from PAMI.assistant.benchmark import TASKS
    from PAMI.assistant.benchmark._grading import grade
    task = next(task for task in TASKS if task["id"] == taskId)
    result = grade(task, GOLD[taskId])
    assert result["score"] == 5, result["checks"]


@pytest.mark.parametrize("taskId", list(WRONG))
def test_wrong_answers_score_less(taskId):
    from PAMI.assistant.benchmark import TASKS
    from PAMI.assistant.benchmark._grading import grade
    task = next(task for task in TASKS if task["id"] == taskId)
    assert grade(task, WRONG[taskId])["score"] < 5


class GoldServer:
    """Answers every benchmark prompt with the correct answer of its task (or a wrong one), without tools."""

    def __init__(self, answers):
        self.answers = answers

    def chat(self, messages, tools=None, **options):
        from PAMI.assistant.benchmark import TASKS
        question = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        for task in TASKS:
            if task["question"] in question:
                return {"content": self.answers.get(task["id"], "I do not know.")}
        return {"content": "I do not know."}

    def close(self):
        pass


def test_benchmark_ranks_and_records_the_best_model(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path))
    from PAMI.assistant.benchmark import bestModel, evaluate
    report = evaluate({"good": Assistant(server=GoldServer(GOLD)), "poor": Assistant(server=GoldServer({}))},
                      tasks=["Q1-minRF", "Q4-import", "Q9-transactional"], styles=["zero-shot", "few-shot"],
                      progress=None)
    assert report["ranking"] == ["good", "poor"]
    assert report["models"]["good"]["mean"] == 5 and report["models"]["poor"]["mean"] < 1
    assert set(report["models"]["good"]["styles"]) == {"zero-shot", "few-shot"}
    assert bestModel() == "good"
    with pytest.raises(ValueError, match="Unknown tasks"):
        evaluate({"good": Assistant(server=GoldServer(GOLD))}, tasks=["Q99"], progress=None)


def test_tools_hint_for_a_missing_argument_of_mine():
    """The hint "pass it as mine={'minSup': ...}" is that of PAMI.constraints.check; run_algorithm takes the
    arguments of mine() among the parameters, so its message now says so."""
    result = _tools.call("run_algorithm", {"algorithm": "Muse", "database": _GRAPHS, "parameters": {}})
    assert "the required argument 'minSup' of mine() is missing: give minSup among the parameters" in result["error"]
    assert "mine={" not in result["error"]


# --- the model that is taken when the user names none ---

@pytest.fixture
def twoModels(tmp_path, monkeypatch):
    """A large and a small model, a machine with 32 GiB, and a program; nothing is downloaded, and nothing can be."""
    from dataclasses import replace

    def model(name, sizes):
        return replace(_fakeModel(name.encode()), name=name, repository=f"example/{name}", quantizations={
            version: ((f"{version}.gguf", size * GiB, hashlib.sha256(f"{name}{version}".encode()).hexdigest()),)
            for version, size in sizes.items()})

    original = dict(MODELS)                            # monkeypatch.delitem would restore them in another order
    MODELS.clear()
    MODELS.update(Large=model("Large", {"low": 12, "high": 20}), Small=model("Small", {"low": 2, "high": 4}))
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    program = tmp_path / "llama-server"
    program.write_text("")
    monkeypatch.setenv("PAMI_LLAMA_SERVER", str(program))

    def refuse(*arguments, **options):
        raise AssertionError("nothing may be downloaded")

    monkeypatch.setattr(_download, "urlopen", refuse)

    def prepare(memory=32, present=()):
        for module in ("PAMI.assistant._assistant", "PAMI.assistant._install"):
            monkeypatch.setattr(f"{module}.detect", lambda: machine(memory * GiB))
        for name, version in present:
            for _, _, sha256 in MODELS[name].quantizations[version]:
                blob = _download.modelFolder(MODELS[name]) / "blobs" / sha256
                blob.parent.mkdir(parents=True, exist_ok=True)
                blob.write_bytes(b"")
    try:
        yield prepare
    finally:
        MODELS.clear()
        MODELS.update(original)


@pytest.mark.parametrize("memory, present, expected", [
    (32, [], ("Large", "high")),                                       # nothing is there: the largest that fits
    (16, [], ("Small", "high")),                                       # ... in this memory
    (32, [("Small", "low")], ("Small", "low")),                        # what is there comes first
    (32, [("Large", "low"), ("Small", "high")], ("Large", "low")),     # the largest of those that are there
    (16, [("Large", "low"), ("Small", "low")], ("Small", "low")),      # the large one does not fit at the moment
    (16, [("Large", "low")], ("Small", "high")),
])
def test_a_downloaded_model_comes_first(twoModels, memory, present, expected):
    twoModels(memory, present)
    assistant = Assistant()
    assert (assistant.modelName, assistant.quantization) == expected


def test_the_best_model_of_the_benchmark_is_preferred_but_not_downloaded_without_need(twoModels, monkeypatch):
    monkeypatch.setattr("PAMI.assistant.benchmark.bestModel", lambda hardware=None: "Small")
    twoModels()
    assert Assistant().modelName == "Small"
    twoModels(present=[("Large", "low")])
    assert Assistant().modelName == "Large"
    twoModels(present=[("Small", "low")])
    assert Assistant().modelName == "Small"                            # both are there


def test_no_model_fits(twoModels):
    twoModels(memory=2, present=[("Small", "low")])
    with pytest.raises(ValueError, match="No quantization of Small"):
        Assistant()


def test_local_option_of_the_agent(twoModels, tmp_path, monkeypatch, capsys):
    from PAMI.agent import LocalProvider
    from PAMI.agent.__main__ import main
    used = []

    def answer(self, messages, system=None, maxTokens=4096):
        used.append((self.name, self._assistant.quantization))
        return json.dumps({"family": "frequentPattern", "output": "all", "missing": [], "primary": "runtime",
                           "parameters": [{"name": "minSup", "value": 2}], "goal": None, "significant": False,
                           "alpha": None, "previous": False})

    def models():
        """The models of all calls since the last question; a request is read more than once."""
        found = set(used)
        used.clear()
        return found

    monkeypatch.setattr(LocalProvider, "chat", answer)
    database = tmp_path / "database.txt"
    database.write_text(DATABASE)
    command = ["frequent patterns", "--database", str(database), "--local", "--autonomy", "full", "--folder",
               str(tmp_path / "experiments")]
    twoModels()
    assert main(command) == 1 and used == []                           # nobody is there to allow the download
    output = capsys.readouterr()
    assert "Model: Large (high)" in output.out and "Nothing was downloaded" in output.err
    assert main([*command, "--yes"]) == 0 and models() == {("Large", "high")}
    twoModels(present=[("Small", "low")])
    capsys.readouterr()
    assert main(command) == 0 and models() == {("Small", "low")}       # it is there: no question
    assert "download" not in capsys.readouterr().out.lower()
    assert main([*command, "--model", "Large", "--yes"]) == 0 and models() == {("Large", "high")}
    with pytest.raises(SystemExit):
        main([*command, "--model", "Other"])
    assert "Unknown model" in capsys.readouterr().err and used == []


@pytest.mark.parametrize("reply, code", [("y", 0), ("", 1)])
def test_the_question_before_the_download(twoModels, monkeypatch, reply, code):
    from PAMI.agent import LocalProvider
    from PAMI.agent.__main__ import _downloadApproved
    twoModels()
    monkeypatch.setattr("sys.stdin", type("Terminal", (), {"isatty": lambda self: True})())
    monkeypatch.setattr("builtins.input", lambda question: reply)
    assert _downloadApproved(LocalProvider(), yes=False) is (code == 0)
