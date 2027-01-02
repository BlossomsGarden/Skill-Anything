"""Regression checks for executable guards, provenance and preflight ordering."""

from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ego2skill.tools.io import read

from .. import learning, policy
from . import frozen, program, supervision
from .learning import _compile, _plan


def _plan_answer() -> dict:
    stages = supervision.contract()["stages"]
    return {"risks": {name: dict(mechanism=gate["risk"], signals=gate["required_signals"],
                                 on_failure=gate["on_failure"][:2], audit=gate["audit"])
                      for name, gate in stages.items()}}


class FeedbackTest(unittest.TestCase):
    """Exercise actual program decisions independently of MuJoCo integration."""

    def setUp(self) -> None:
        self.preset = policy.programs()[2]
        self.plan = supervision.validate_plan(_plan_answer())
        self.spec = dict(base={}, rules=[], feedback=dict(
            twist=dict(grip=0.95, slip_mm_s=14, combine="any", on_failure="slow"),
            probe=dict(grip=0.95, rise_mm=28, on_failure="retry"),
            carry=dict(grip=0.95, min_load_n=0.4, on_failure="slow")))
        self.controller = program.compile_program(self.preset, self.spec, self.plan)
        self.signals = dict(grip=1.0, min_load_n=1.0, rise_mm=35, slip_mm_s=17, dx_mm=0, dy_mm=0)

    def test_full_contact_can_still_slip_and_model_can_change_logic(self) -> None:
        self.assertEqual(self.controller.feedback.decide("twist", self.signals, 1, 5), "slow")
        self.spec["feedback"]["twist"].update(combine="all", on_failure="tighten")
        changed = program.compile_program(self.preset, self.spec, self.plan)
        self.assertNotEqual(changed.name, self.controller.name)
        self.assertEqual(changed.feedback.decide("twist", self.signals, 1, 5), "continue")
        weak = dict(self.signals, grip=0.8)
        self.assertEqual(changed.feedback.decide("twist", weak, 2, 5), "tighten")
        self.assertEqual(changed.spec(), self.spec)

    def test_probe_requires_both_signals_and_retry_budget(self) -> None:
        decide = self.controller.feedback.decide
        for failed in (dict(self.signals, grip=0.0), dict(self.signals, rise_mm=3)):
            self.assertEqual(decide("probe", failed, 5, 5), "retry")
            self.assertEqual(decide("probe", failed, 6, 5), "stop")
        self.assertEqual(decide("probe", self.signals, 5, 5), "carry")
        self.assertEqual(decide("carry", dict(self.signals, min_load_n=0.2), 5, 5), "slow")
        self.assertEqual(decide("carry", dict(self.signals, grip=0.0), 5, 5), "stop")
        self.assertEqual(decide("carry", self.signals, 5, 5), "place")

    def test_rejects_undeclared_actions_privileged_data_and_missing_guards(self) -> None:
        for edit in (dict(on_failure="recenter"), dict(ground_truth_yaw=0.5), dict(offset_mm=4),
                     dict(grip=False), dict(slip_mm_s=float("nan")), dict(combine="eval")):
            spec = self.controller.spec()
            spec["feedback"]["twist"].update(edit)
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                program.compile_program(self.preset, spec, self.plan)
        invalid = self.controller.spec()
        del invalid["feedback"]["probe"]
        response = dict(hypothesis="bounded", candidates=[self.spec, invalid, self.spec])
        candidates, errors = _compile(response, self.preset, self.plan, set())
        self.assertEqual(candidates, [self.controller])
        self.assertEqual(len(errors), 2)

    def test_revise_plan_before_first_rollout(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        with TemporaryDirectory(dir="tmp") as scratch:
            root = Path(scratch)
            settings = learning.Learning(root, root, root, root, 1, 1, 99, 2, None)
            answers = [{"risks": {}}, self.plan]
            with patch.object(learning.proposer, "propose", side_effect=answers) as model:
                plan = _plan(settings, dict(source_grasp_seconds=[4, 9]))
                self.assertEqual(model.call_count, 2)
                self.assertIn("slip", model.call_args.args[0])
            self.assertEqual(read(root / "planning/contract.json"), plan)
            self.assertFalse((root / "rounds").exists())
            with self.assertRaisesRegex(ValueError, "Run data changed"):
                _plan(replace(settings, trials=2), dict(source_grasp_seconds=[2, 6]))

    def test_frozen_export_binds_detection_and_implementation(self) -> None:
        initial = dict(schema="s2_heuristic_v1", program=asdict(self.preset),
                       development_seed=42, inputs={})
        best = dict(program=self.spec, round=1, scores={"strict": 2})
        inputs = dict(robot_meshes_sha256="example")
        record = frozen.export(initial, inputs, self.plan, best, [])
        self.assertEqual(frozen.restore(record, inputs, 43), self.controller)
        with self.assertRaisesRegex(ValueError, "different seed"):
            frozen.restore(record, inputs, 42)
        with patch.object(frozen, "hashes", return_value={}), self.assertRaises(ValueError):
            frozen.restore(record, inputs, 43)
        record["program"]["feedback"]["probe"]["rise_mm"] = 20
        with self.assertRaisesRegex(ValueError, "Modified"):
            frozen.restore(record, inputs, 43)
