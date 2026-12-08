# Copyright (C) 2026, Advanced Micro Devices, Inc.
# SPDX-License-Identifier: BSD-3-Clause
"""showInNetron serves Netron's web app from this machine, without its telemetry."""
import pytest

import threading
import urllib.request

pytest.importorskip("netron")
pytest.importorskip("IPython")

from finn.util import visualization  # noqa: E402

pytestmark = pytest.mark.util


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(visualization, "_server", None)
    monkeypatch.setenv("NETRON_PORT", "0")
    yield visualization
    if visualization._server is not None:
        visualization._server.shutdown()
        visualization._server.server_close()


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as response:
        return response.headers, response.read()


def test_netron_served_without_telemetry(server, tmp_path):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"first")
    page = server.serve_netron(str(model))
    assert page == "/?url=models/0/model.onnx"
    port = server.server_port()
    assert server._server.server_address[0] == "127.0.0.1"

    headers, index = get(port, page)
    assert "connect-src 'self'" in headers["Content-Security-Policy"]
    # these patterns are the netron release's own: if a new one changes them, adapt _netron_files
    assert b'<meta name="version" content="0.0.0">' in index
    assert b'<meta name="date"' not in index
    _, browser = get(port, "/browser.js?cb=1")
    assert b"const consent = async () => {\n            return;" in browser
    _, view = get(port, "/view.js")
    assert len(view) > 0

    # the model is read on each request, and a second one joins the same server
    assert get(port, "/models/0/model.onnx?cb=2")[1] == b"first"
    model.write_bytes(b"second")
    assert get(port, "/models/0/model.onnx")[1] == b"second"
    other = tmp_path / "other.onnx"
    other.write_bytes(b"other")
    assert server.serve_netron(str(other)) == "/?url=models/1/other.onnx"
    assert server.server_port() == port
    with pytest.raises(urllib.error.HTTPError):
        get(port, "/models/2/model.onnx")


def test_netron_port_in_use(server, tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"")
    taken = visualization._NetronServer(("127.0.0.1", 0))
    threading.Thread(target=taken.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("NETRON_PORT", str(taken.server_port))
        server.serve_netron(str(model))
        assert server.server_port() not in (None, taken.server_port)
    finally:
        taken.shutdown()
        taken.server_close()
