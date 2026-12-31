"""The website (docs/): its worked examples are what PAMI returns, and its links lead somewhere."""
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT / "tools" / "docs"))
import build_site  # noqa: E402
import generate_samples as samples  # noqa: E402
import site_pages  # noqa: E402

from PAMI.agent import _execute, _validate  # noqa: E402
from PAMI.agent._registry import registry  # noqa: E402

PAGES = {page.name: page for page in samples.PAGES}


def test_the_pages_are_up_to_date():
    stale = [str(path.relative_to(ROOT)) for path, text in samples.files().items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert not stale, "run python tools/docs/generate_samples.py"


@pytest.mark.parametrize("name", PAGES)
def test_the_patterns_satisfy_the_independent_definition(name, tmp_path):
    page = PAGES[name]
    entry = registry()[f"PAMI.{page.algorithm}.{page.algorithm.rsplit('.', 1)[1]}"]
    names = [p["name"] for p in entry["parameters"]][1:]
    parameters = dict(zip(names, (str(DOCS / "examples/samples" / file) for file in page.files[1:])), **page.arguments)
    database = DOCS / "examples/samples" / page.files[0]
    result = _execute.run(entry["id"], database, parameters, tmp_path / "patterns.jsonl", "\t", 120, 4096)
    assert result["status"] == "ok", result

    def noRun(*arguments):
        raise AssertionError("a small database is compared with the result itself")

    checked = _validate.validate(entry, result, database, parameters, tmp_path, noRun, sep="\t")
    assert checked["status"] == "validated", checked
    with open(result["output"]) as file:
        patterns = [json.loads(line)["items"] for line in file]
    assert f"PAMI finds {len(patterns)} patterns" in (DOCS / "examples" / f"{name}.md").read_text(encoding="utf-8")
    assert max(map(len, patterns)) >= 2                       # an example with single items only teaches nothing


def _slug(heading):
    return re.sub(r"[^\w\- ]", "", re.sub(r"<[^>]+>", "", heading).strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("path", sorted(DOCS.rglob("*.md")), ids=lambda path: str(path.relative_to(DOCS)))
def test_the_links_within_the_repository_exist(path):
    text = re.sub(r"```.*?```", "", path.read_text(encoding="utf-8"), flags=re.S)
    targets = re.findall(r"\]\(([^)\s]+)", text) + re.findall(r"(?:href|src)=\"([^\"]+)\"", text)
    shared, missing = build_site.shared(), []
    videos = {item["file"] for item in json.loads((ROOT / "multimedia/videos.json").read_text(encoding="utf-8"))}
    for target in targets:
        # a notebook or a file of the main branch, also when it is opened in Google Colab
        found = re.match(r"https://(?:colab\.research\.google\.com/github|github\.com)/UdayLab/PAMI/blob/main/([^#?]+)",
                         target)
        if found:
            if not (ROOT / found.group(1)).exists():
                missing.append(target)
            continue
        if re.match(r"(https?|mailto):", target):
            continue
        if target.startswith("../videos/"):                               # copied by build_site.py from multimedia/videos
            if target.split("/")[-1].rsplit(".", 1)[0] not in videos:
                missing.append(target)
            continue
        name, _, anchor = target.partition("#")
        file = (path.parent / name).resolve() if name else path
        if DOCS in file.parents and file.relative_to(DOCS).as_posix() in shared:       # copied by build_site.py
            file = shared[file.relative_to(DOCS).as_posix()]
        elif DOCS not in file.parents:
            missing.append(target)
        if not file.exists():
            missing.append(target)
        elif anchor and file.suffix == ".md":
            headings = re.findall(r"^#+ (.*)$", file.read_text(encoding="utf-8"), flags=re.M)
            if anchor not in map(_slug, headings):
                missing.append(target)
    assert not missing


def test_every_page_is_in_the_navigation_and_every_old_address_leads_on():
    listed = set(re.findall(r"([\w/]+\.md)$", (ROOT / "mkdocs.yml").read_text(encoding="utf-8"), flags=re.M))
    assert listed == {path.relative_to(DOCS).as_posix() for path in DOCS.rglob("*.md")}
    for new in build_site.moved().values():
        assert (DOCS / f"{new}.md").exists(), new


def test_the_programs_and_outputs_on_the_pages_are_up_to_date():
    stale = [str(path.relative_to(ROOT)) for path, text in site_pages.files().items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    assert not stale, "run python tools/docs/site_pages.py"


def test_the_script_for_a_real_model_works_with_a_server(tmp_path):
    """ask_a_model.py with a small server in the place of Ollama."""
    import shutil
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    form = {"family": "frequentPattern", "output": "all", "parameters": [{"name": "minSup", "value": 20}], "missing": [],
            "primary": "runtime", "goal": None, "significant": False, "alpha": None, "previous": False}

    class Model(BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(form)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    shutil.copy(ROOT / "tutorial/data/baskets.csv", tmp_path)
    done = subprocess.run([sys.executable, str(DOCS / "agent/scripts/ask_a_model.py"),
                           f"http://127.0.0.1:{server.server_port}", "a-model"], cwd=tmp_path, text=True, capture_output=True,
                          env=site_pages._environment(tmp_path), timeout=120, stdin=subprocess.DEVNULL)
    server.shutdown()
    assert "'minSup': 20" in done.stdout, done.stderr
    assert "CANCELLED" in done.stdout                         # nobody was there to approve the plan


@pytest.mark.pami_group("general")
def test_the_buttons_of_the_readme_open_tabs_of_the_start_page():
    tabs = {name.lower().replace(" ", "-") for name in re.findall(r'^=== "(.+)"$', (ROOT / "docs/index.md").read_text(encoding="utf-8"), re.M)}
    buttons = re.findall(r"udaylab\.github\.io/PAMI/index\.html#([\w-]+)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(buttons) == 6 and set(buttons) <= tabs


def test_every_algorithm_has_a_video_and_the_pages_show_it():
    """The list of the videos names every algorithm once, and the pages were made from it."""
    import notebooks
    import videos
    listed = videos.byAlgorithm()
    assert set(listed) == {f"{entry.module}.{entry.cls}" for entry in notebooks.algorithmEntries()}
    for path, text in (videos.pages() | videos.places()).items():
        assert path.read_text(encoding="utf-8") == text, f"run python tools/docs/videos.py: {path}"
    assert all((ROOT / "multimedia/scripts" / (item["file"] + ".md")).exists() for item in videos.videos())
