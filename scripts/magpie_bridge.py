"""Expose one Magpie model to a single remote command over a private SSH socket."""

from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import PurePosixPath
import re
import secrets
import shlex
import subprocess
import threading


class _Bridge(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        """Never log request bodies or upstream credentials."""

    def do_POST(self) -> None:
        """Forward a bounded request to a fixed loopback endpoint without redirects."""
        size = int(self.headers.get("Content-Length", 0))
        if self.path != "/v1/messages" or not 0 < size <= self.server.byte_limit:
            if size > self.server.byte_limit:
                print(f"Rejected request: {size} bytes exceed --bytes {self.server.byte_limit}", flush=True)
            self.send_error(403)
            return
        body = self.rfile.read(size)
        request = json.loads(body)
        if self.server.remaining <= 0:
            print("Magpie request budget exhausted", flush=True)
            self.send_response(403)
            self.send_header("X-D2S-Budget", "exhausted")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if (request.get("model") != self.server.model or not request.get("stream")
                or not 0 < request.get("max_tokens", 0) <= self.server.tokens):
            print("Rejected request: check model, stream and --tokens", flush=True)
            self.send_error(403)
            return
        self.server.remaining -= 1
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=300)
        try:
            headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01",
                       "Accept": "text/event-stream", "x-api-key": "local-magpie"}
            upstream.request("POST", "/v1/messages", body, headers)
            response = upstream.getresponse()
            print(f"Magpie HTTP {response.status}, max_tokens={request['max_tokens']}, {size} input bytes, "
                  f"{self.server.remaining} requests remaining", flush=True)
            if response.status != 200:
                self.send_error(response.status if response.status >= 400 else 502)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            while part := response.read1(65536):
                self.wfile.write(part)
        finally:
            upstream.close()


def main() -> int:
    """Run a command with a temporary private reverse forward, then tear it down."""
    parser = argparse.ArgumentParser(description=__doc__)
    allowed_hosts = os.environ.get("D2S_SSH_HOSTS", "").split()
    parser.add_argument("host", choices=allowed_hosts, help="SSH alias listed in D2S_SSH_HOSTS")
    parser.add_argument("project", type=PurePosixPath)
    parser.add_argument("--repo-subdir", default="repo", help="Repository directory name under the project root")
    parser.add_argument("--port", type=int, default=3425)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--bytes", type=int, default=32768)
    parser.add_argument("--command", required=True)
    args = parser.parse_args()
    if args.host.startswith("-"):
        parser.error("SSH aliases must not begin with a dash")
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9._-]*", args.repo_subdir):
        parser.error("--repo-subdir must be a single safe directory name")
    if not args.project.is_absolute() or min(args.requests, args.tokens, args.bytes) < 1:
        parser.error("Pass an absolute project root and positive limits")
    name = args.project / "tmp" / ("magpie-" + secrets.token_hex(6) + ".sock")
    if len(str(name).encode()) >= 104:
        parser.error("Project path too long for a Unix socket")
    with HTTPServer(("127.0.0.1", 0), _Bridge) as server:
        server.model = os.environ.get("D2S_BRIDGE_MODEL", "dsv41ultra")
        server.port = args.port
        server.remaining = args.requests
        server.tokens = args.tokens
        server.byte_limit = args.bytes
        threading.Thread(target=server.serve_forever, daemon=True).start()
        script = f"""set -e
umask 077
export DEMO2SKILL_GATEWAY_SOCKET={shlex.quote(str(name))}
trap 'rm -f -- "$DEMO2SKILL_GATEWAY_SOCKET"' EXIT
cd -P -- {shlex.quote(str(args.project))}
project_dir=$(pwd -P)
cd -P -- {shlex.quote(args.repo_subdir)}
repo_dir=$(pwd -P)
case "$repo_dir/" in
    "${{project_dir%/}}/"*) ;;
    *) echo "Repository directory resolves outside the project root" >&2; exit 1 ;;
esac
[ "$repo_dir" != "$project_dir" ] || {{ echo "Repository directory resolves to the project root" >&2; exit 1; }}
source scripts/giga.sh
export DEEPSEEK_BASE_URL=http://127.0.0.1/v1 DEEPSEEK_API_KEY=local-bridge
{args.command}
"""
        forward = f"{name}:127.0.0.1:{server.server_port}"
        try:
            return subprocess.run(["ssh", "-T", "-S", "none", "-o", "BatchMode=yes",
                                   "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=12",
                                   "-R", forward, args.host, "bash -s"], input=script, text=True).returncode
        finally:
            server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
