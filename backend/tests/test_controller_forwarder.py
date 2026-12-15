import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from app.services.controller_forwarder import controller_metrics_url, forward_metrics


ROW = {"source": "simulated_workload", "request_count": 0, "request_rate": 0.0}


def fake_controller(status=200):
    """Start a tiny local server that records what it receives."""
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, json.loads(body)))
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, received


def test_does_nothing_without_controller_url(monkeypatch):
    monkeypatch.delenv("CONTROLLER_URL", raising=False)
    assert controller_metrics_url() is None
    assert forward_metrics([ROW]) == 0


def test_sends_each_row_to_controller(monkeypatch):
    server, received = fake_controller()
    monkeypatch.setenv("CONTROLLER_URL", f"http://127.0.0.1:{server.server_port}/")
    try:
        assert forward_metrics([ROW, ROW]) == 2
    finally:
        server.shutdown()
    assert received == [("/metrics", ROW), ("/metrics", ROW)]


def test_controller_down_does_not_raise(monkeypatch):
    monkeypatch.setenv("CONTROLLER_URL", "http://127.0.0.1:9")  # nothing listening
    assert forward_metrics([ROW]) == 0


def test_controller_error_is_not_counted(monkeypatch):
    server, _ = fake_controller(status=422)
    monkeypatch.setenv("CONTROLLER_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        assert forward_metrics([ROW]) == 0
    finally:
        server.shutdown()
