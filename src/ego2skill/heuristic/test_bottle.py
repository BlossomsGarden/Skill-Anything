"""Regression checks for the search boundary, observation failures and feedback."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ego2skill.sim.bottle_feedback import DECISION_MS, WINDOW_MS, probe_pinch
from ego2skill.sim.bottle_s2 import BottleS2Scenario
from ego2skill.tools.io import dump, read, write

from . import bottle, depth, policy


class BottleProgramTest(unittest.TestCase):
    """Check that failed trials cannot disappear and selection cannot use holdouts."""

    def setUp(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="heuristic-")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        assets = root / "assets"
        assets.mkdir()
        robot = assets / "robot.xml"
        scene = assets / "scene.xml"
        robot.touch()
        scene.touch()
        for folder in (root / "development", root / "evaluation"):
            folder.mkdir()
            write(folder / "source.json", {"frames": 10})
            write(folder / "ready.json", {"pose_source": "manifest.json",
                                          "relaxed_fingers_rad": np.zeros((2, 22)).tolist()})
        self.config = bottle.Experiment(robot, scene, root / "development", np.zeros((2, 22)),
                                        np.zeros((2, 22)), 81, 2, 1)

    def test_paired_search_and_single_frozen_program(self) -> None:
        def trial(config, program, index, scenario):
            valid = program.name == "recover" and index == 1
            return dict(index=index, program=program.name, task_success=True,
                        robot_demo_validated=valid, replay_passed=True, stages={})

        with (ThreadPoolExecutor(1) as executor,
              patch.object(bottle, "_trial", side_effect=trial) as run):
            result = bottle.run_experiment(self.config, search=True, executor=executor)
            self.assertEqual(result["selected"], "recover")
            for index in (1, 2):
                cases = [call.args[3] for call in run.call_args_list if call.args[2] == index]
                self.assertEqual(len(cases), len(policy.programs()))
                self.assertEqual(len(set(cases)), 1)
            frozen = self.config.output / "policy.json"
            new = replace(self.config, output=self.config.output.parent / "evaluation")
            run.reset_mock()
            with self.assertRaisesRegex(ValueError, "different seed"):
                bottle.run_experiment(new, frozen=read(frozen), executor=executor)
            run.assert_not_called()
            new = replace(new, seed=82)
            result = bottle.evaluate_frozen(frozen, new.robot_xml, new.scene_xml, new.output,
                                            seed=new.seed, trials=2, workers=1, executor=executor)
            self.assertEqual(run.call_count, new.trials)
            self.assertEqual(set(result["scores"]), {"recover"})
            self.assertEqual(read(frozen), read(new.output / "policy.json"))
            record = read(frozen)
            record["program"]["opening"] += 0.1
            dump(frozen, record)
            with self.assertRaisesRegex(ValueError, "modified program"):
                bottle.run_experiment(new, frozen=read(frozen), executor=executor)

    def test_missing_depth_counts_as_failure_without_motion(self) -> None:
        with (patch.object(bottle, "build_bottle_s2", return_value=(None, None)),
              patch.object(bottle, "ready_pose", return_value=(0.0,) * 58),
              patch.object(bottle, "reset_bottle_s2"),
              patch.object(depth, "_depth_points", return_value=np.empty((0, 3))),
              patch.object(policy, "execute") as execute):
            row = bottle._trial(self.config, policy.programs()[0], 1, BottleS2Scenario())
        execute.assert_not_called()
        self.assertEqual(row["failure_reasons"], ["LocalizationError"])
        summary = bottle._summary([row])
        self.assertEqual((summary["trials"], summary["strict"], summary["replayed"]), (1, 0, 0))

    def test_missing_pad_sample_cannot_authorize_turn(self) -> None:
        times = np.array([0, 4.1, 4.45, 6.0])
        with (patch("ego2skill.sim.bottle_feedback.drive_contacts") as servo,
              patch.object(policy, "_PadLoads") as sensor):
            servo.return_value = (np.empty((DECISION_MS, 58)), np.empty((DECISION_MS + 1, 72)))
            sensor.loads = np.full((WINDOW_MS, 2), 0.5)
            sensor.loads[-1, 1] = np.nan
            with self.assertRaisesRegex(ValueError, "probe window"):
                probe_pinch(None, None, times, np.zeros((4, 58)), 0.18, sensor, "test")
        self.assertEqual(servo.call_count, 1)

    def test_solver_fault_is_a_recorded_trial_and_never_retried(self) -> None:
        data = SimpleNamespace(qpos=np.zeros(72))
        with (patch.object(bottle, "build_bottle_s2", return_value=(None, data)),
              patch.object(bottle, "ready_pose", return_value=(0.0,) * 58),
              patch.object(bottle, "reset_bottle_s2"),
              patch.object(depth, "estimate", return_value=(np.zeros(3), 0.93, 0.04)),
              patch.object(policy, "planning_scene"),
              patch.object(policy, "execute", side_effect=RuntimeError("solver warning")) as run):
            row = bottle._trial(self.config, policy.programs()[0], 1, BottleS2Scenario())
        run.assert_called_once()
        self.assertEqual(row["detail"], "solver warning")
        saved = read(self.config.output / "standard" / "0001" / "trial.json")
        self.assertFalse(saved["task_success"])
        self.assertEqual(saved["failure_reasons"], ["RuntimeError"])
