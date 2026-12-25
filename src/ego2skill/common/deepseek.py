"""Persistent, stage-scoped DeepSeek Harness sessions and structured answers."""

from __future__ import annotations

import base64
from collections.abc import Iterable
import fcntl
import json
import mimetypes
from pathlib import Path
import subprocess
import time
import uuid

from ego2skill.llm import LLMError, json_answer, validate_configuration
from .harness_gateway import gateway
from .harness_sandbox import check_workspace, command


def _blocks(prompt: str, images: Iterable[str | Path]) -> list[dict]:
    if not prompt.strip():
        raise ValueError("A nonempty agent prompt is required")
    blocks = [{"type": "text", "text": prompt}]
    for image in images:
        path = Path(image)
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in {"image/jpeg", "image/png", "image/webp"}:
            raise ValueError(f"Unsupported image: {path}")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        blocks.append({"type": "image", "mimeType": mime, "data": data})
    return blocks


class DeepSeekSession:
    """Run sequential turns in a durable SDK session with one writable workspace.

    Each turn starts a new sandbox. Conversation history and files survive, but
    shell processes and shell variables do not. Failed turns are never replayed.
    """

    def __init__(self, config: dict, work: Path, session_dir: Path) -> None:
        validate_configuration({"provider": "deepseek", "deepseek": config})
        self.config = dict(config)
        self.work = Path(work).resolve(strict=True)
        self.directory = Path(session_dir).resolve()
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.home = self.directory / "home"
        self.home.mkdir(mode=0o700, exist_ok=True)
        self.state = self.directory / "state.json"
        self.session_id = "d2s-" + uuid.uuid4().hex
        if self.state.exists():
            self.session_id = json.loads(self.state.read_text())["session_id"]

    def _turn(self, request: dict, timeout: float) -> str:
        calls = []
        with gateway(self.directory, request, timeout, calls) as relay:
            args, env = command(self.work, self.home, relay, self.config)
            try:
                result = subprocess.run(args, input=json.dumps(request), text=True,
                                        capture_output=True, env=env, timeout=timeout, check=False)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("DeepSeek turn timed out; inspect workspace before resuming") from exc
            finally:
                with (self.directory / "requests.jsonl").open("a") as stream:
                    stream.write(json.dumps({"time": time.time(), "calls": calls}) + "\n")
                check_workspace(self.work)
            if any(call.get("budget_exhausted") for call in calls):
                from ego2skill.tools.budget import Exhausted
                raise Exhausted("Magpie request budget exhausted")
            if result.returncode:
                (self.directory / "worker.stderr").write_text(result.stderr[-8192:])
                raise LLMError(f"Harness worker exit {result.returncode}; inspect {self.directory}/worker.stderr")
            response = json.loads(result.stdout)
            if not calls or response["finish"] != "completed" or not response["text"].strip():
                raise LLMError(f"Harness finish={response['finish']}, requests={calls}")
            return response["text"].strip()

    def complete(self, prompt: str, images: Iterable[str | Path] = (), timeout: float = 1200) -> str:
        """Run one tool-enabled turn and return its final text.

        Args:
            prompt: Task instructions, augmented with the stage's AGENTS.md.
            images: Ordered JPEG, PNG or WebP paths for the visual task.
            timeout: Overall turn timeout in seconds, including tool execution.
        """
        timeout = min(float(timeout), self.config["timeout_seconds"])
        if not timeout > 0:
            raise TimeoutError("No time left for DeepSeek")
        check_workspace(self.work)
        instructions = self.work / "AGENTS.md"
        if instructions.is_file():
            prompt = instructions.read_text() + "\n\nCURRENT TASK:\n" + prompt
        with (self.directory / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            state = dict(session_id=self.session_id, model=self.config["model"],
                         effort=self.config["reasoning_effort"], work=str(self.work))
            resume = self.state.exists()
            if resume and json.loads(self.state.read_text()) != state:
                raise LLMError("Session identity, workspace or model changed")
            request = dict(state, resume=resume, content=_blocks(prompt, images),
                           budgets=self.config.get("budget_files", []),
                           request_limit=self.config.get("requests_per_turn", 64),
                           max_tokens=self.config.get("max_tokens", 16384))
            if not resume:
                temporary = self.state.with_suffix(".tmp")
                temporary.write_text(json.dumps(state))
                temporary.replace(self.state)
            return self._turn(request, timeout)

    def ask(self, prompt: str, images: Iterable[str | Path] = (), label: str | None = None,
            timeout: float = 1200) -> dict:
        """Return one JSON object, allowing only bounded format repairs.

        Args:
            prompt: Stage task requiring a JSON answer.
            images: Visual evidence sent only on the initial turn.
            label: Optional diagnostic name for a failed request.
            timeout: Total wall time in seconds shared by the attempts.
        """
        deadline = time.monotonic() + min(timeout, self.config["timeout_seconds"])
        attempts = 1 if self.config.get("single_response") else 3
        for attempt in range(attempts):
            text = self.complete(prompt, images if attempt == 0 else (), deadline - time.monotonic())
            try:
                return json_answer(text)
            except ValueError as exc:
                if attempt == attempts - 1:
                    raise LLMError(f"Invalid JSON for {label or self.work.name}") from exc
                prompt = ("Reformat the last result as exactly one JSON object. "
                          "Do not call tools, repeat simulations, or perform new work.")
        raise LLMError("No answer")
