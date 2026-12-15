# Copyright (c) 2020, Xilinx
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of FINN nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import errno
import http.server
import inspect
import netron
import os
import re
import threading
import urllib.parse
from IPython.display import IFrame
from typing import Any, Optional


def showSrc(what: Any) -> None:
    print("".join(inspect.getsourcelines(what)[0]))


# The page may load only from its own server, so nothing the viewer does leaves the machine.
_CSP = "connect-src 'self' data: blob:; img-src 'self' data: blob:"


def _netron_files() -> dict[str, Any]:
    """Netron's web app as installed by the netron package, with three changes kept in memory:
    version 0.0.0 turns off its telemetry (Google Analytics, error reports); without a build date
    it never locks itself behind "Please update" (180 days after the build); and the cookie
    consent step, which looks up the visitor's country at ipinfo.io, is skipped."""
    root = os.path.dirname(netron.__file__)
    with open(os.path.join(root, "index.html"), encoding="utf-8") as f:
        index = f.read()
    index = re.sub(
        r'<meta name="version" content="[^"]*">', '<meta name="version" content="0.0.0">', index
    )
    index = re.sub(r'<meta name="date" [^>]*>\n?', "", index)
    with open(os.path.join(root, "browser.js"), encoding="utf-8") as f:
        browser = f.read()
    browser = browser.replace(
        "const consent = async () => {", "const consent = async () => {\n            return;", 1
    )
    return {
        "root": root,
        "/": index.encode(),
        "/index.html": index.encode(),
        "/browser.js": browser.encode(),
    }


class _NetronServer(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int]) -> None:
        self.files = _netron_files()
        self.models: list[str] = []
        super().__init__(address, _NetronHandler)

    def add(self, model_filename: str) -> str:
        path = os.path.abspath(model_filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        if path not in self.models:
            self.models.append(path)
        n = self.models.index(path)
        return f"models/{n}/{urllib.parse.quote(os.path.basename(path))}"


class _NetronHandler(http.server.SimpleHTTPRequestHandler):
    server: _NetronServer

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=args[2].files["root"], **kwargs)

    def end_headers(self) -> None:
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        patched = self.server.files.get(path)
        if patched is not None:
            ctype = "text/javascript" if path.endswith(".js") else "text/html; charset=utf-8"
            return self._send(patched, ctype)
        model = re.fullmatch(r"/models/(\d+)/[^/]+", path)
        if model:
            n = int(model.group(1))
            if n >= len(self.server.models):
                return self.send_error(404)
            # read on each request: the notebook may have rewritten the model since
            with open(self.server.models[n], "rb") as f:
                return self._send(f.read(), "application/octet-stream")
        return super().do_GET()

    def _send(self, body: bytes, ctype: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        pass


_server: Optional[_NetronServer] = None


def serve_netron(model_filename: str, port: Optional[int] = None) -> str:
    """Serves the model with Netron from this process and returns the path (with query) to
    open on the server's port. The server binds 127.0.0.1 (NETRON_ADDRESS overrides it,
    for a container whose port is published) and stays up for the life of the process;
    later models are added to it.

    The port is ``port``, else NETRON_PORT, else 8081; if that is taken by another
    process, the system picks a free one, and ``server_port`` says which."""
    global _server
    if _server is None:
        address = os.getenv("NETRON_ADDRESS", "127.0.0.1")
        want = port or int(os.getenv("NETRON_PORT", "8081"))
        try:
            _server = _NetronServer((address, want))
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
            _server = _NetronServer((address, 0))
            print(f"Netron: port {want} is in use, serving on {_server.server_port} instead")
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    return "/?url=" + _server.add(model_filename)


def server_port() -> Optional[int]:
    return _server.server_port if _server else None


def showInNetron(
    model_filename: str, localhost_url: Optional[str] = None, port: Optional[int] = None
) -> IFrame:
    """Shows a ONNX model file in the Jupyter Notebook using Netron.

    Netron's web app is served from this machine (127.0.0.1) without its telemetry:
    see serve_netron.

    :param model_filename: The path to the ONNX model file.
    :type model_filename: str

    :param localhost_url: The host name the browser reaches the server by.
     Defaults to localhost or LOCALHOST_URL environment variable.
    :type localhost_url: str, optional

    :param port: The port number used by Netron and the Jupyter IFrame to show
     the ONNX model. Defaults to NETRON_PORT environment variable or 8081.
    :type port: int, optional

    :return: The IFrame displaying the ONNX model.
    :rtype: IPython.lib.display.IFrame
    """
    page = serve_netron(model_filename, port)
    localhost_url = localhost_url or os.getenv("LOCALHOST_URL", default="localhost")
    return IFrame(src=f"http://{localhost_url}:{server_port()}{page}", width="100%", height=400)
