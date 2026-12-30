"""PAMI.gui.show(), without a browser: the address, the keys, and who may show the page."""
import json
import re
import sys
import types
from http.client import HTTPConnection

import pytest

from PAMI.gui import _notebook, _server, show


@pytest.fixture(autouse=True)
def alone(tmp_path, monkeypatch):
    monkeypatch.setenv("PAMI_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("JUPYTERHUB_SERVICE_PREFIX", raising=False)
    monkeypatch.setattr(_notebook.Notebook, "running", None)
    yield
    if _notebook.Notebook.running is not None and not _notebook.Notebook.running.closed:
        _notebook.Notebook(_notebook.Notebook.running, "", 1).close()


def call(gui, method, path, body=None, **headers):
    connection = HTTPConnection("127.0.0.1", gui._server.server_address[1], timeout=30)
    connection.request(method, path, None if body is None else json.dumps(body), headers)
    response = connection.getresponse()
    return response.status, response.read(), response.headers["Content-Security-Policy"]


def test_a_key_works_once_and_the_output_holds_no_token():
    gui = show(height=500)
    output = gui._repr_html_()
    assert gui._server.token not in output + repr(gui) and 'height="500"' in output
    key = re.search(r'src="http://127\.0\.0\.1:\d+/#key=([\w-]+)"', output)[1]
    assert call(gui, "GET", "/api/state")[0] == 401
    assert call(gui, "POST", "/api/key", {"key": "wrong"})[0] == 401
    assert call(gui, "POST", "/api/key", {"key": ["x"]})[0] == 401
    status, answer, _ = call(gui, "POST", "/api/key", {"key": key})
    assert status == 200
    assert call(gui, "GET", "/api/state", **{"X-PAMI-Token": json.loads(answer)["token"]})[0] == 200
    assert call(gui, "POST", "/api/key", {"key": key})[0] == 401


def test_an_old_key_is_refused(monkeypatch):
    gui = show()
    monkeypatch.setattr(_server, "_KEY_SECONDS", -1)
    assert call(gui, "POST", "/api/key", {"key": gui._server.invite()})[0] == 401


def test_only_a_notebook_may_frame_the_page():
    gui = show()
    assert "frame-ancestors http://localhost:*" in call(gui, "GET", "/")[2]
    assert call(gui, "GET", "/", Host="evil.example")[0] == 403
    server = _server.Server()
    try:
        assert server.frames == "'none'" and server.hosts == {"127.0.0.1", "localhost"}
    finally:
        server.server_close()


def test_a_second_call_shows_the_same_interface_until_it_is_closed():
    first, second = show(), show()
    assert first._server is second._server
    second.close()
    second.close()
    assert "has ended" in repr(first) and "has ended" in first._repr_html_()
    assert show()._server is not first._server


def test_behind_a_proxy():
    gui = show(url="https://hub.example.org/user/me/proxy/{port}/")
    port = gui._server.server_address[1]
    assert gui.url.startswith(f"https://hub.example.org/user/me/proxy/{port}/#key=")
    status, _, policy = call(gui, "GET", "/", Host="hub.example.org")
    assert status == 200 and policy.endswith("frame-ancestors 'self' https://hub.example.org")


def test_a_hub_without_an_address_is_explained(monkeypatch):
    monkeypatch.setenv("JUPYTERHUB_SERVICE_PREFIX", "/user/me/")
    with pytest.raises(RuntimeError, match=r"/user/me/proxy/\{port\}/"):
        show()
    assert _notebook.Notebook.running is None
    gui = show(url="http://127.0.0.1:{port}/")                         # the hub runs on the computer of the browser
    assert "http://localhost:*" in call(gui, "GET", "/")[2]


@pytest.mark.parametrize("url", ["hub.example.org", "javascript:alert(1)", "https://hub.example.org/?a=1"])
def test_wrong_addresses(url):
    with pytest.raises(ValueError, match="proxy"):
        show(url=url)


def test_colab(monkeypatch):
    asked = []
    output = types.SimpleNamespace(eval_js=lambda code: asked.append(code) or "https://8000-m-s-abc-b.us-central1.prod.r.colab.dev")
    colab = types.ModuleType("google.colab")
    colab.output = output
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    gui = show()
    assert asked == [f"google.colab.kernel.proxyPort({gui._server.server_address[1]}, {{'cache': false}})"]
    internal = "m-s-abc.us-central1-b.c.codatalab-user-runtimes.internal"          # what the proxy of Colab sends
    for host in ("8000-m-s-abc-b.us-central1.prod.r.colab.dev", internal + ":8007"):
        status, _, policy = call(gui, "GET", "/", Host=host)
        assert status == 200 and policy.partition("frame-ancestors ")[2] == _notebook._COLAB
    assert call(gui, "GET", "/", Host=internal + ".evil.example")[0] == 403
    assert call(gui, "GET", "/api/state", Host=internal)[0] == 401                 # the token is still required


def test_the_internal_names_of_colab_are_refused_elsewhere():
    assert call(show(), "GET", "/", Host="m-s-abc.us-central1-b.c.codatalab-user-runtimes.internal")[0] == 403
