"""Mock the offline proposal transports and their response boundaries."""

import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import proposer


class ProposalTest(unittest.TestCase):
    """Check a single bounded exchange without contacting a model."""

    def setUp(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="proposer-")
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)

    def manual(self, response: str, prompt: str = "Choose a program") -> tuple[dict, str]:
        output = io.StringIO()
        with (patch.object(proposer.sys, "stdin", io.StringIO(response)),
              patch.object(proposer.sys, "stdout", output)):
            answer = proposer.propose(prompt, self.folder, llm_config=None)
        return answer, output.getvalue()

    def test_manual_exchange_emits_one_prompt_line_and_returns_object(self) -> None:
        prompt = "选择一次\n动作"
        answer, output = self.manual('{"plan": {"strokes": 4}}\n', prompt)
        self.assertEqual(answer, {"plan": {"strokes": 4}})
        self.assertEqual(output.count("\n"), 1)
        self.assertEqual(json.loads(output), {"prompt": prompt})
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_manual_output_is_flushed_before_read(self) -> None:
        class Output(io.StringIO):
            flushed = False

            def flush(self) -> None:
                self.flushed = True
                super().flush()

        output = Output()
        with (patch.object(proposer.sys, "stdout", output),
              patch.object(proposer.sys, "stdin") as source):
            def respond(limit: int) -> str:
                self.assertEqual(limit, proposer.MAX_RESPONSE_CHARS + 1)
                self.assertTrue(output.flushed)
                self.assertEqual(json.loads(output.getvalue()), {"prompt": "ready"})
                return "{}\n"

            source.readline.side_effect = respond
            self.assertEqual(proposer.propose("ready", self.folder, llm_config=None), {})
            source.readline.assert_called_once()

    def test_manual_rejects_invalid_objects_and_numbers(self) -> None:
        for response in ('{bad}\n', '[]\n', '{"x": NaN}\n',
                         '{"x": [1e999]}\n', '{"x": 1, "x": 2}\n'):
            with self.subTest(response=response), self.assertRaises(ValueError):
                self.manual(response)

    def test_manual_rejects_oversized_line(self) -> None:
        with patch.object(proposer, "MAX_RESPONSE_CHARS", 8):
            with self.assertRaisesRegex(ValueError, "line limit"):
                self.manual('{"long": 1}\n')

    def test_manual_reports_interrupted_session(self) -> None:
        for response in ("", '{"plan": 1}'):
            with self.subTest(response=response), self.assertRaises(EOFError):
                self.manual(response)

    def test_harness_uses_one_no_tool_request_in_its_own_directory(self) -> None:
        config = self.folder / "llm.json"
        settings = {"deepseek": {"model": "test"},
                    "orchestration": {"timeout_seconds": 900, "requests_per_turn": 3}}
        with (patch.object(proposer, "read", return_value=settings),
              patch.object(proposer.budget, "start", return_value="budget-path") as start,
              patch.object(proposer, "session") as create):
            create.return_value.ask.return_value = {"choice": "firm"}
            answer = proposer.propose("Choose a program", self.folder, llm_config=config)

        root = self.folder / "harness"
        self.assertEqual(answer, {"choice": "firm"})
        self.assertTrue(root.is_dir())
        start.assert_called_once_with(root, calls=1, trials=1, seconds=1200)
        create.assert_called_once()
        session_root, name, configured, context = create.call_args.args
        self.assertEqual((session_root, name), (root, "orchestration"))
        self.assertEqual(configured["orchestration"], {
            "timeout_seconds": 900, "requests_per_turn": 1, "max_tokens": 8192})
        self.assertTrue(configured["deepseek"]["single_response"])
        self.assertEqual(context, {"run": str(root.resolve()),
                                   "budget_files": ["budget-path"]})
        create.return_value.ask.assert_called_once_with(
            "Do not use tools or run commands. Return one JSON object only.\nChoose a program")
        self.assertFalse((root / "answer.json").exists())


if __name__ == "__main__":
    unittest.main()
