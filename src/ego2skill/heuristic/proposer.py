"""Request one offline heuristic proposal through Harness or a line protocol."""

import json
from pathlib import Path
import sys

from ego2skill.llm import json_answer
from ego2skill.tools import budget
from ego2skill.tools.agent import session
from ego2skill.tools.io import read


MAX_RESPONSE_CHARS = 1_048_576


def propose(prompt: str, folder: Path, *, llm_config: Path | None) -> dict:
    """Return one JSON proposal for an existing, independent round directory.

    Args:
        prompt: Complete instructions for the offline proposal.
        folder: Existing directory owned by this round. Harness state and budget
            are created below its ``harness`` subdirectory.
        llm_config: Harness configuration, or ``None`` to exchange one JSON line
            with an external agent over standard output and input.

    Returns:
        The proposal object. The caller owns validation of its task fields and
        persistence of the answer.

    Raises:
        ValueError: The manual response is oversized, malformed, nonfinite, or
            not an object.
        EOFError: The manual session ends before a complete response line.
    """
    if llm_config is None:
        print(json.dumps({"prompt": prompt}, ensure_ascii=False), flush=True)
        line = sys.stdin.readline(MAX_RESPONSE_CHARS + 1)
        if not line:
            raise EOFError("Proposal session ended before a response")
        if len(line) > MAX_RESPONSE_CHARS:
            raise ValueError("Proposal response exceeds the line limit")
        if not line.endswith("\n"):
            raise EOFError("Proposal session ended during a response")
        try:
            return json_answer(line)
        except RecursionError as exc:
            raise ValueError("Proposal response exceeds JSON nesting limits") from exc

    root = folder / "harness"
    root.mkdir(mode=0o700, exist_ok=True)
    settings = read(llm_config)
    settings["orchestration"] = dict(settings.get("orchestration", {}),
                                     requests_per_turn=1, max_tokens=8192)
    settings["deepseek"]["single_response"] = True
    context = dict(run=str(root.resolve()), budget_files=[budget.start(
        root, calls=1, trials=1, seconds=1200)])
    agent = session(root, "orchestration", settings, context)
    (root / "submitted").touch(exist_ok=False)
    return agent.ask("Do not use tools or run commands. Return one JSON object only.\n" + prompt)
