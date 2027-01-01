"""Regression checks for bounded depth rules and frozen V2 evaluation."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ego2skill.sim.bottle_s2 import BottleS2Scenario
from ego2skill.tools.io import read, write

from . import bottle, policy, program


def _rule(feature: str, op: str, value: float, edits: dict) -> dict:
    return dict(feature=feature, op=op, value=value, set=edits)


class ProgramRulesTest(unittest.TestCase):
    """Exercise the finite proposal grammar and measured first-match semantics."""

    def setUp(self) -> None:
        self.preset = policy.programs()[0]

    def test_first_match_strict_threshold_and_default(self) -> None:
        controller = program.compile_program(self.preset, dict(
            base={"opening": 0.2}, rules=[
                _rule("radius_m", ">", 0.04, {"min_grip": 0.9}),
                _rule("cap_x_m", "<", 0.65, {"opening": 0.3}),
            ]))
        first, index = controller.select([0.6, -0.1, 1.3], 0.95, 0.045)
        self.assertEqual(index, 0)
        self.assertEqual((first.opening, first.min_grip), (0.2, 0.9))
        second, index = controller.select([0.6, -0.1, 1.3], 0.95, 0.04)
        self.assertEqual(index, 1)
        self.assertEqual((second.opening, second.min_grip), (0.3, 0.0))
        default, index = controller.select([0.65, -0.1, 1.3], 0.95, 0.04)
        self.assertIsNone(index)
        self.assertEqual(default, controller.base)

    def test_height_comes_from_depth_measurements(self) -> None:
        controller = program.compile_program(self.preset, dict(
            base={}, rules=[_rule("height_m", ">", 0.34, {"strokes": 6})]))
        chosen, index = controller.select([0.61, -0.1, 1.32], 0.96, 0.04)
        self.assertEqual(index, 0)
        self.assertEqual(chosen.plan.strokes, 6)
        _, index = controller.select([0.61, -0.1, 1.29], 0.96, 0.04)
        self.assertIsNone(index)

    def test_canonical_name_and_spec_deduplicate_equivalent_edits(self) -> None:
        first = program.compile_program(self.preset, dict(
            base={"opening": 0.25, "min_grip": 0.0},
            rules=[_rule("radius_m", ">", 0.04,
                         {"opening": 0.3, "min_grip": 0.95})]))
        second = program.compile_program(self.preset, dict(
            rules=[_rule("radius_m", ">", 0.04,
                         {"min_grip": 0.95, "opening": 0.3})],
            base={"min_grip": 0, "opening": 0.25}))
        self.assertEqual(first.spec(), second.spec())
        self.assertEqual(first.name, second.name)
        self.assertEqual(program.digest(first.spec()), program.digest(second.spec()))
        self.assertEqual(first.spec()["base"], {"opening": 0.25})
        different_order = program.compile_program(self.preset, dict(
            base={"opening": 0.25}, rules=[
                _rule("cap_x_m", "<", 0.65, {"opening": 0.3}),
                _rule("radius_m", ">", 0.04, {"min_grip": 0.95}),
            ]))
        reversed_order = program.compile_program(self.preset, dict(
            base={"opening": 0.25}, rules=list(reversed(different_order.spec()["rules"]))))
        self.assertNotEqual(different_order.name, reversed_order.name)

    def test_invalid_grammar_bounds_and_nonfinite_values(self) -> None:
        valid = dict(base={}, rules=[_rule("radius_m", ">", 0.04, {"opening": 0.3})])
        changes = [
            ("unknown field", lambda item: item["base"].update(executable="print(1)")),
            ("outside bound", lambda item: item["base"].update(opening=0.46)),
            ("boolean", lambda item: item["base"].update(min_grip=True)),
            ("nonfinite edit", lambda item: item["base"].update(min_grip=float("nan"))),
            ("nonfinite threshold", lambda item: item["rules"][0].update(value=float("inf"))),
            ("threshold outside range", lambda item: item["rules"][0].update(value=0.06)),
            ("unknown feature", lambda item: item["rules"][0].update(feature="scenario_radius")),
            ("invalid operator", lambda item: item["rules"][0].update(op=">=")),
            ("no-op rule", lambda item: item["rules"][0].update(set={"opening": 0.18})),
            ("too many rules", lambda item: item.update(rules=item["rules"] * 4)),
            ("fractional strokes", lambda item: item["base"].update(strokes=5.5)),
        ]
        for label, change in changes:
            with self.subTest(label=label):
                candidate = deepcopy(valid)
                change(candidate)
                with self.assertRaises(ValueError):
                    program.compile_program(self.preset, candidate)

    def test_stroke_duration_is_on_millisecond_grid(self) -> None:
        for value in (1.6001, 2.0005):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "milliseconds"):
                program.compile_program(self.preset, dict(base={"stroke_s": value}, rules=[]))
        controller = program.compile_program(self.preset, dict(base={"stroke_s": 2.001}, rules=[]))
        self.assertEqual(controller.base.plan.stroke_s, 2.001)


class ProgramIntegrationTest(unittest.TestCase):
    """Check that trial actions use observed depth and exports are validated."""

    def setUp(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="program-")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        assets = self.root / "assets"
        assets.mkdir()
        self.robot = assets / "robot.xml"
        self.scene = assets / "scene.xml"
        self.robot.write_text('<mujoco><compiler meshdir="meshes"/><asset>'
                              '<mesh file="pad.stl"/></asset></mujoco>')
        meshes = assets / "meshes"
        meshes.mkdir()
        self.mesh = meshes / "pad.stl"
        self.mesh.touch()
        self.scene.write_text("scene")
        self.development = self.root / "development"
        self.development.mkdir()
        write(self.development / "source.json", {"frames": 10})
        write(self.development / "ready.json", {"relaxed_fingers_rad": np.zeros((2, 22)).tolist()})
        self.config = bottle.Experiment(self.robot, self.scene, self.development,
                                        np.zeros((2, 22)), np.zeros((2, 22)), 81, 1, 1)
        self.initial = policy.programs()[0]
        self.controller = program.compile_program(self.initial, dict(
            base={"opening": 0.25},
            rules=[_rule("radius_m", ">", 0.04, {"min_grip": 0.95})]))

    def _record(self) -> dict:
        v1 = dict(schema="s2_heuristic_v1", inputs=bottle.fingerprints(self.config, learned=True),
                  program=asdict(self.initial), source=read(self.development / "source.json"),
                  ready=read(self.development / "ready.json"),
                  grasp_rad=self.config.prior.tolist(), development_seed=self.config.seed)
        record = dict(v1, schema="s2_heuristic_v2", initial_program=v1["program"],
                      program=self.controller.spec(), evaluation_sha256=bottle.evaluation_hashes())
        record["policy_sha256"] = program.digest(record)
        return record

    def test_trial_selects_from_first_depth_frame_without_scenario_truth(self) -> None:
        data = SimpleNamespace(qpos=np.zeros(72))
        measurements = [(np.array([0.61, -0.1, 1.3]), 0.95, 0.045),
                        (np.array([0.61, -0.1, 1.3]), 0.95, 0.035)]
        observed = []

        def execute(model, state, planner, prior, selected):
            observed.append(selected)
            return np.zeros((1, 58)), np.zeros((2, 72)), {"extra_turn": False}

        def audit(model, scenario, controls, states, folder, *, target):
            np.savez_compressed(folder / "audit.npz", result=np.array([1]))
            return dict(task_success=True, robot_demo_validated=True, replay_passed=True,
                        max_replay_qpos_error=0.0, failure_reasons=[],
                        stages={"twist": {"passed": True}})

        with (patch.object(bottle, "build_bottle_s2", return_value=(object(), data)),
              patch.object(bottle, "ready_pose", return_value=(0.0,) * 58),
              patch.object(bottle, "reset_bottle_s2"),
              patch.object(bottle.depth, "estimate", side_effect=measurements),
              patch.object(bottle.policy, "planning_scene", return_value=(None, None)),
              patch.object(bottle.policy, "execute", side_effect=execute),
              patch.object(bottle, "audit_episode", side_effect=audit)):
            high = bottle._trial(self.config, self.controller, 1,
                                 BottleS2Scenario(body_radius_scale=0.8))
            low = bottle._trial(self.config, self.controller, 2,
                                BottleS2Scenario(body_radius_scale=1.2))
        self.assertEqual((high["rule"], low["rule"]), (0, None))
        self.assertEqual((observed[0].min_grip, observed[1].min_grip), (0.95, 0.0))
        self.assertEqual((high["program"], low["program"]),
                         (self.controller.name, self.controller.name))
        self.assertEqual((high["applied_plan"], low["applied_plan"]),
                         (asdict(observed[0].plan), asdict(observed[1].plan)))

    def test_interrupted_trial_cannot_reuse_stale_evidence_on_reset_failure(self) -> None:
        folder = self.config.output / self.controller.name / "0001"
        folder.mkdir(parents=True)
        for name in ("audit.json", "audit.npz", "trajectory.npz"):
            (folder / name).touch()
        with patch.object(bottle, "build_bottle_s2", side_effect=RuntimeError("reset failed")):
            row = bottle._trial(self.config, self.controller, 1, BottleS2Scenario())
        self.assertEqual(row["failure_reasons"], ["RuntimeError"])
        self.assertEqual(list(folder.iterdir()), [folder / "trial.json"])

    def test_frozen_rejects_tampering_seed_and_implementation_change(self) -> None:
        record = self._record()
        inputs = bottle.fingerprints(self.config, learned=True)
        compiled = bottle.frozen_program(record, inputs, 82)
        self.assertEqual(compiled.spec(), self.controller.spec())
        mutations = [
            ("program", lambda item: item["program"]["base"].update(opening=0.3)),
            ("initial", lambda item: item["initial_program"].update(opening=0.3)),
            ("source", lambda item: item["source"].update(frames=11)),
            ("implementation", lambda item: item["evaluation_sha256"].update(fake="changed")),
            ("digest", lambda item: item.update(policy_sha256="0" * 64)),
        ]
        for label, change in mutations:
            with self.subTest(label=label):
                modified = deepcopy(record)
                change(modified)
                with self.assertRaises(ValueError):
                    bottle.frozen_program(modified, inputs, 82)
        with self.assertRaisesRegex(ValueError, "different seed"):
            bottle.frozen_program(record, inputs, 81)
        with self.assertRaisesRegex(ValueError, "Modified policy or evaluation"):
            with patch.object(bottle, "evaluation_hashes", return_value={"new": "implementation"}):
                bottle.frozen_program(record, inputs, 82)
        with self.assertRaisesRegex(ValueError, "does not match"):
            bottle.frozen_program(record, dict(inputs, robot_xml_sha256="different"), 82)
        self.mesh.write_text("replaced")
        with self.assertRaisesRegex(ValueError, "does not match"):
            bottle.frozen_program(record, bottle.fingerprints(self.config, learned=True), 82)
        for label, change in (
            ("invalid rule with recomputed digest",
             lambda item: item["program"]["rules"][0].update(feature="scenario_radius")),
            ("modified initial preset with recomputed digest",
             lambda item: item["initial_program"].update(opening=0.3)),
            ("modified input fingerprint with recomputed digest",
             lambda item: item["inputs"].update(robot_xml_sha256="different")),
            ("invalid development seed with recomputed digest",
             lambda item: item.update(development_seed=False)),
        ):
            with self.subTest(label=label):
                modified = deepcopy(record)
                change(modified)
                modified.pop("policy_sha256")
                modified["policy_sha256"] = program.digest(modified)
                with self.assertRaises(ValueError):
                    bottle.frozen_program(modified, inputs, 82)

    def test_frozen_entry_point_runs_only_compiled_program_on_new_seed(self) -> None:
        record = self._record()
        export = self.root / "policy.json"
        write(export, record)
        output = self.root / "evaluation"
        output.mkdir()

        def trial(config, candidate, index, scenario):
            self.assertIsInstance(candidate, program.Controller)
            self.assertEqual(candidate.spec(), self.controller.spec())
            return dict(index=index, program=candidate.name, task_success=True,
                        robot_demo_validated=True, replay_passed=True, stages={})

        with ThreadPoolExecutor(1) as executor, patch.object(bottle, "_trial", side_effect=trial) as run:
            result = bottle.evaluate_frozen(export, self.robot, self.scene, output,
                                            seed=82, trials=1, workers=1, executor=executor)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(result["selected"], self.controller.name)
        self.assertEqual(read(output / "policy.json"), record)
