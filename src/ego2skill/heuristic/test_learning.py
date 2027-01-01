"""Exercise adaptive development, interruption and paired evaluation without an SDK."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ego2skill.tools.io import dump, read, write

from . import bottle, learning, program


class LearningTest(unittest.TestCase):
    """Check that only the development evidence can influence program edits."""

    def setUp(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="learning-")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        assets = root / "assets"
        assets.mkdir()
        robot = assets / "robot.xml"
        scene = assets / "scene.xml"
        robot.write_text('<mujoco><compiler meshdir="."/><asset/></mujoco>')
        scene.touch()
        source = root / "initial"
        write(source / "source.json", {"frames": 12})
        pose = np.zeros((2, 22))
        write(source / "ready.json", {"relaxed_fingers_rad": pose.tolist()})
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(self.executor.shutdown)
        self.attempts = []
        trial = patch.object(bottle, "_trial", side_effect=self._trial)
        trial.start()
        self.addCleanup(trial.stop)
        summary = patch.object(learning.traces, "summarize", side_effect=self._summary)
        summary.start()
        self.addCleanup(summary.stop)
        config = bottle.Experiment(robot, scene, source, pose, pose, 33, 3, 1)
        bottle.run_experiment(config, executor=self.executor)
        self.attempts.clear()
        self.settings = learning.Learning(source / "policy.json", robot, scene, root / "learning",
                                          3, 2, 74823, 2, None)
        self.better = {"base": {"pinch_depth": 0.005}, "rules": []}
        self.worse = {"base": {"pinch_depth": 0.006}, "rules": []}

    def _trial(self, config, candidate, index, scenario):
        self.attempts.append((config.seed, candidate.name, index, scenario))
        plan = candidate.base.plan if isinstance(candidate, program.Controller) else candidate.plan
        passes = {0.004: 1, 0.005: 2, 0.006: 0}[plan.pinch_depth]
        if config.seed == 74823:
            self.assertTrue((config.output.parent / "policy.json").exists())
            passes = 0 if plan.pinch_depth == 0.005 else 1
        row = dict(index=index, program=candidate.name, task_success=index <= passes,
                   scenario=asdict(scenario), ready_target=asdict(bottle.ready_target(config.seed, index)),
                   robot_demo_validated=index <= passes, stages={}, replay_passed=True)
        row["trial_sha256"] = program.digest(row)
        dump(config.output / candidate.name / f"{index:04d}" / "trial.json", row)
        return row

    @staticmethod
    def _summary(folder, rows, candidate):
        return [dict(index=r["index"], strict=r["robot_demo_validated"]) for r in rows]

    def test_adaptive_selection_precedes_holdout_and_counts_invalid_edits(self) -> None:
        def propose(prompt, folder, *, llm_config):
            self.assertNotIn("holdout_seed", prompt)
            self.assertFalse((self.settings.output / "holdout").exists())
            evidence = json.loads(prompt.split("\n")[-1])
            if folder.name == "001":
                self.assertEqual(evidence["scores"]["strict"], 1)
                return dict(hypothesis="deeper", candidates=[self.better, self.better,
                            {"base": {"pinch_depth": 0.1}, "rules": []}])
            self.assertEqual(evidence["incumbent"], self.better)
            self.assertEqual(evidence["scores"]["strict"], 2)
            return dict(hypothesis="too deep", candidates=[self.worse])

        with patch.object(learning.proposer, "propose", side_effect=propose) as model:
            result = learning.learn(self.settings, workers=1, executor=self.executor)
        self.assertEqual(model.call_count, 2)
        root = self.settings.output
        self.assertEqual(read(root / "policy.json")["program"], self.better)
        self.assertEqual(len(read(root / "rounds/001/summary.json")["rejected"]), 2)
        self.assertEqual(result["holdout"]["lost"], [1])
        self.assertFalse(result["holdout"]["improved"])
        self.assertEqual(len(self.attempts), 3 * 3 + 2 * 2)
        for seed, count in ((33, 3), (74823, 2)):
            for index in range(1, count + 1):
                cases = [item[3] for item in self.attempts if item[0] == seed and item[2] == index]
                self.assertEqual(len(set(cases)), 1)

    def test_resume_reuses_paid_answers_and_completed_trials(self) -> None:
        first = dict(hypothesis="deeper", candidates=[self.better])
        with patch.object(learning.proposer, "propose", side_effect=[first, EOFError()]):
            with self.assertRaises(EOFError):
                learning.learn(self.settings, workers=1, executor=self.executor)
        self.assertEqual(len(self.attempts), 6)
        with self.assertRaisesRegex(ValueError, "Run data changed"):
            learning.learn(replace(self.settings, trials=2), workers=1, executor=self.executor, resume=True)
        with patch.object(learning.proposer, "propose", return_value=first) as model:
            result = learning.learn(self.settings, workers=1, executor=self.executor, resume=True)
        self.assertEqual(model.call_count, 1)
        self.assertEqual(len(self.attempts), 10)
        self.assertEqual(result["development"]["round"], 1)

    def test_identical_seed_rejected_before_model_or_simulation(self) -> None:
        with patch.object(learning.proposer, "propose") as model:
            with self.assertRaisesRegex(ValueError, "different seed"):
                learning.learn(replace(self.settings, holdout_seed=33), workers=1, executor=self.executor)
        model.assert_not_called()
        self.assertFalse(self.attempts)

    def test_resume_rejects_a_valid_trial_from_another_reset(self) -> None:
        with patch.object(learning.proposer, "propose", side_effect=EOFError):
            with self.assertRaises(EOFError):
                learning.learn(self.settings, workers=1, executor=self.executor)
        path = self.settings.output / "rounds/000/standard/0001/trial.json"
        row = read(path)
        row["scenario"] = asdict(bottle.sample_candidates(91, 3)[0])
        del row["trial_sha256"]
        row["trial_sha256"] = program.digest(row)
        dump(path, row)
        with self.assertRaisesRegex(ValueError, "Trial identity mismatch"):
            learning.learn(self.settings, workers=1, executor=self.executor, resume=True)

    def test_recovery_distinguishes_setup_from_an_in_flight_request(self) -> None:
        folder = self.settings.output / "round"
        harness = folder / "harness"
        harness.mkdir(parents=True)
        with patch.object(learning.proposer, "propose", return_value={"candidates": []}) as ask:
            learning._request(folder, "prompt", None)
            (folder / "answer.json").unlink()
            (harness / "submitted").touch()
            with self.assertRaisesRegex(RuntimeError, "Interrupted model turn"):
                learning._request(folder, "prompt", None)
        ask.assert_called_once()
