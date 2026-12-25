"""Relay only scoped Messages requests from the sandbox to one DeepSeek endpoint."""

from __future__ import annotations

from contextlib import contextmanager, ExitStack
import http.client
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
from socketserver import ThreadingUnixStreamServer
import uuid
import threading
from typing import Iterator
from urllib.parse import urlsplit

from ego2skill.llm import endpoint, LLMError


class _Messages(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        """Do not log headers, prompts, or request bodies."""

    def do_POST(self) -> None:
        """Validate the route, cap requests, and stream only inference results."""
        if self.path == "/trial":
            from ego2skill.tools.budget import charge, Exhausted
            try:
                charge({"budget_files": self.server.budgets}, "trials")
            except Exhausted:
                self.send_error(429)
                return
            self.send_response(204)
            self.end_headers()
            return
        size = int(self.headers.get("Content-Length", 0))
        if self.path != "/v1/messages" or not 0 < size <= 48 * 1024 * 1024:
            self.send_error(400)
            return
        payload = json.loads(self.rfile.read(size))
        if payload.get("model") != self.server.model or not payload.get("stream"):
            self.send_error(403)
            return
        if not self.server.calls and self.server.image_count:
            content = payload["messages"][-1]["content"]
            count = sum(isinstance(block, dict) and block.get("type") == "image" for block in content)
            if count < self.server.image_count:
                self.send_error(422, "Harness omitted required images")
                return
        with self.server.lock:
            if len(self.server.calls) >= self.server.limit:
                self.send_error(429)
                return
            call = {"status": 0, "input_bytes": size}
            self.server.calls.append(call)
            final_request = len(self.server.calls) == self.server.limit
        if final_request and self.server.limit == 1:
            payload.pop("tools", None)
            payload.pop("tool_choice", None)
        elif final_request:
            content = payload["messages"][-1].get("content")
            if payload["messages"][-1]["role"] == "user" and isinstance(content, list):
                content.append({"type": "text", "text": "Last request: no more tools. Return the requested final answer now. Report missing evidence honestly."})
        for field in list(payload):
            if field.startswith("dsh_"):
                del payload[field]
        payload["max_tokens"] = min(int(payload["max_tokens"]), self.server.max_tokens)
        call["max_tokens"] = payload["max_tokens"]
        payload["output_config"] = {"effort": self.server.effort}
        url = self.server.url
        connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        upstream = connection(url.hostname, url.port, timeout=self.server.timeout)
        try:
            if self.server.socket_path:
                upstream.sock = socket.socket(socket.AF_UNIX)
                upstream.sock.settimeout(self.server.timeout)
                upstream.sock.connect(self.server.socket_path)
            headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                       "x-api-key": self.server.key, "Accept": "text/event-stream"}
            upstream.request("POST", url.path + "/messages", json.dumps(payload).encode(), headers)
            response = upstream.getresponse()
            call["status"] = response.status
            if self.server.socket_path and response.status == 403 and response.getheader("X-D2S-Budget") == "exhausted":
                call["budget_exhausted"] = True
            if response.status != 200:
                self.send_error(response.status if response.status >= 400 else 502)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            while part := response.read1(65536):
                self.wfile.write(part)
        except (OSError, http.client.HTTPException) as exc:
            call["error"] = type(exc).__name__
            if not call["status"]:
                self.send_error(502)
        finally:
            upstream.close()


@contextmanager
def gateway(directory: Path, request: dict, timeout: float, calls: list[dict]) -> Iterator[Path]:
    """Expose a short-lived private Unix socket, yielding its host path.

    Args:
        directory: Per-session private temporary directory.
        request: Model, effort, output and request limits for this turn.
        timeout: Upstream socket timeout in seconds.
        calls: Mutable list of request sizes and HTTP statuses, without bodies.
    """
    url = urlsplit(endpoint())
    socket_path = os.environ.get("DEMO2SKILL_GATEWAY_SOCKET")
    key = os.environ.get("DEEPSEEK_API_KEY")
    if socket_path and (url.scheme != "http" or url.hostname != "127.0.0.1"):
        raise LLMError("A forwarded Unix socket requires the loopback gateway URL")
    if not key:
        raise LLMError("DEEPSEEK_API_KEY must be set outside the sandbox")
    with ExitStack() as cleanup:
        name = "relay-" + uuid.uuid4().hex
        relay = directory / name
        descriptor = os.open(directory, os.O_DIRECTORY)
        try:
            server = ThreadingUnixStreamServer(f"/proc/self/fd/{descriptor}/{name}", _Messages)
            cleanup.callback(relay.unlink, missing_ok=True)
        finally:
            os.close(descriptor)
        with server:
            server.url = url
            server.socket_path = socket_path
            server.key = key
            server.budgets = request["budgets"]
            server.timeout = timeout
            server.model = request["model"]
            server.image_count = len(request["content"]) - 1
            server.effort = request["effort"]
            server.limit = request["request_limit"]
            server.max_tokens = request["max_tokens"]
            server.calls = calls
            server.lock = threading.Lock()
            threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True).start()
            try:
                yield relay
            finally:
                server.shutdown()
