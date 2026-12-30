"""PAMI.gui below a cell of a notebook: Jupyter on this computer, JupyterHub with a proxy, and Google Colab.

The saved notebook must not contain anything that opens the chats. The address in the output therefore holds a key
that works once and for a few minutes, and the page exchanges it for the token of the server.
"""

import atexit
import html
import os
import sys
import threading
from urllib.parse import urlsplit

from PAMI.gui._server import Server

# the pages that may show PAMI.gui in a frame: Jupyter on this computer, VS Code, and Colab
_LOCAL = "http://localhost:* http://127.0.0.1:* https://localhost:* https://127.0.0.1:* vscode-webview: vscode-file:"
_COLAB = "https://colab.research.google.com https://*.googleusercontent.com https://*.prod.colab.dev"
# the proxy of Colab names the virtual machine in the header Host, and not the address that the browser opened
_COLAB_HOSTS = ".c.codatalab-user-runtimes.internal"


class Notebook:
    """PAMI.gui in a notebook. It runs beside the cells until :meth:`close` is called or the kernel ends."""

    running = None                      # the server that :func:`show` has started

    def __init__(self, server, base, height):
        self._server, self._base, self._height = server, base, height

    @property
    def url(self):
        """A new address of the page, for a tab of the browser. It can be opened once, within five minutes."""
        return f"{self._base}#key={self._server.invite()}"

    def _repr_html_(self):
        if self._server.closed:
            return "PAMI.gui has ended."
        return (f'<iframe src="{html.escape(self.url)}" title="PAMI.gui" width="100%" height="{self._height}" '
                'style="border:1px solid #8886;border-radius:6px" allow="clipboard-write"></iframe>')

    def __repr__(self):
        return "PAMI.gui has ended." if self._server.closed else f"PAMI.gui runs at {self._base}"

    def close(self):
        """End the interface and its runs. The chats are kept."""
        if not self._server.closed:
            atexit.unregister(self._server.server_close)
            self._server.shutdown()
            self._server.server_close()


def _address(port, url):
    """The address of the page as the browser sees it, and the pages that may show it."""
    if url is not None:
        base = url.replace("{port}", str(port))
        parts = urlsplit(base)
        if parts.scheme not in ("http", "https") or not parts.hostname or parts.query or parts.fragment:
            raise ValueError("url must be the address of a proxy, such as https://hub.example.org/user/me/proxy/{port}/")
        frames = _LOCAL if parts.hostname in ("127.0.0.1", "localhost") else f"'self' {parts.scheme}://{parts.netloc}"
        return base.rstrip("/") + "/", frames
    if "google.colab" in sys.modules:
        from google.colab import output                                # part of Colab, not of PAMI
        base = output.eval_js(f"google.colab.kernel.proxyPort({int(port)}, {{'cache': false}})")
        return base.rstrip("/") + "/", _COLAB
    if os.environ.get("JUPYTERHUB_SERVICE_PREFIX"):
        raise RuntimeError("This notebook runs on a JupyterHub, which may be another computer than that of your "
                           "browser. If it is the same computer, call show(url='http://127.0.0.1:{port}/'). If the hub "
                           "has the extension jupyter-server-proxy, call show(url='https://<hub>"
                           f"{os.environ['JUPYTERHUB_SERVICE_PREFIX']}proxy/{{port}}/') with the address of the hub.")
    return f"http://127.0.0.1:{port}/", _LOCAL


def show(height=720, url=None, maxUploadMB=2048):
    """Show PAMI.gui below the cell of a notebook. The other cells can be run meanwhile.

    A second call shows the interface that already runs.

    Parameters
    ----------
    height : int
        Height in pixels.
    url : str or None
        Only if the browser reaches the computer of the kernel through a proxy, as on a JupyterHub with the extension
        jupyter-server-proxy: the address of the proxy, in which ``{port}`` stands for the port. On a JupyterHub that
        runs on the computer of the browser: ``http://127.0.0.1:{port}/``.
    maxUploadMB : int
        Largest file that can be added, in MB.

    Returns
    -------
    Notebook
        The interface, which the notebook displays if it is the last value of the cell; ``close()`` ends it.
    """
    height = int(height)
    server = Notebook.running
    if server is None or server.closed:
        server = Server(0, maxUploadMB)
    try:
        base, server.frames = _address(server.server_address[1], url)
    except BaseException:
        if server is not Notebook.running:
            server.server_close()
        raise
    server.hosts.add(urlsplit(base).hostname)
    server.hostSuffix = _COLAB_HOSTS if server.frames == _COLAB else None
    server.maxUpload = maxUploadMB * 2 ** 20
    if server is not Notebook.running:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        atexit.register(server.server_close)
        Notebook.running = server
    return Notebook(server, base, height)
