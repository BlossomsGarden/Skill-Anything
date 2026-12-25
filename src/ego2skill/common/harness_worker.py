"""Run one DeepSeek Harness turn inside an isolated Linux namespace."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from deepseek_harness import DeepSeekHarness


class _Relay(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        """Pass a model request to the parent without receiving its API key."""
        size = int(self.headers.get("Content-Length", "0"))
        if self.path != "/v1/messages" or not 0 < size <= 48 * 1024 * 1024:
            self.send_error(400)
            return
        link = http.client.HTTPConnection("localhost")
        link.sock = socket.socket(socket.AF_UNIX)
        link.sock.connect("/run/dsh.sock")
        try:
            link.request("POST", self.path, self.rfile.read(size))
            response = link.getresponse()
            self.send_response(response.status)
            self.send_header("Content-Type", response.getheader("Content-Type", "application/json"))
            self.end_headers()
            while part := response.read1(65536):
                self.wfile.write(part)
        finally:
            link.close()

    def log_message(self, format: str, *args: object) -> None:
        """Avoid emitting request details into the command stream."""


def main() -> None:
    """Consume one JSON request from stdin and emit the terminal SDK result."""
    request = json.load(sys.stdin)
    os.environ["D2S_HARNESS_MODEL"] = request["model"]
    with HTTPServer(("127.0.0.1", 0), _Relay) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with DeepSeekHarness(
            profile="sdk-minimal",
            patches=(str(Path(__file__).with_name("harness.yml")),),
            cwd=os.getcwd(),
            dsh_home="/dsh",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="sandbox-placeholder",
            model=request["model"],
            reasoning_effort=request["effort"],
            max_tokens=request["max_tokens"],
            initialize_timeout_seconds=90,
        ) as harness:
            session_id = request["session_id"]
            if request["resume"]:
                session = harness.resume_session(session_id)
            else:
                session = harness.start_session(session_id)
            result = session.run(request["content"])
            if result.session_id != session_id:
                raise RuntimeError("Unexpected session change")
            print(json.dumps({"finish": result.finish_reason, "text": result.final_response}))


if __name__ == "__main__":
    main()
