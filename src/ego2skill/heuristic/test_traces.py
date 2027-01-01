"""Focused checks for compact S2 development replay summaries."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import policy, traces


class TraceSummaryTest(unittest.TestCase):
    """Check stroke clocks, observed contact channels and failed trials."""

    def setUp(self) -> None:
        Path("tmp").mkdir(exist_ok=True)
        scratch = TemporaryDirectory(dir="tmp", prefix="heuristic-traces-")
        self.addCleanup(scratch.cleanup)
        self.folder = Path(scratch.name)
        self.program = replace(policy.programs()[0], plan=replace(policy.programs()[0].plan,
                                                                  strokes=2, stroke_s=0.2))

    def _audit(self, index: int, count: int, period_ms: int = 200) -> None:
        path = self.folder / self.program.name / f"{index:04d}" / "audit.npz"
        path.parent.mkdir(parents=True)
        names = ["right_index_cap", "right_thumb_cap", "right_middle_cap",
                 "right_ring_cap", "right_pinky_cap", "left_bottle"]
        yaw = np.zeros(1100)
        loads = np.zeros((1100, len(names)))
        for stroke in range(count):
            first = 100 + stroke * period_ms
            last = first + round(0.62 * period_ms)
            yaw[first:last + 1] = np.linspace(0, 0.25 * (stroke + 1), last - first + 1)
            loads[first:last, :2] = 0.1
        loads[100:100 + round(0.62 * period_ms) // 2, 1] = 0.0
        np.savez_compressed(path, relative_cap_yaw_rad=yaw,
                            contact_normal_force_n=loads, contact_names=names,
                            clearance_m=np.linspace(-0.01, 0.03, 1100))

    def test_applied_plan_controls_stroke_count_and_clock(self) -> None:
        self._audit(7, 4, period_ms=250)
        plan = asdict(self.program.plan)
        plan.update(strokes=3, stroke_s=0.25)
        row = dict(index=7, rule=2, applied_plan=plan,
                   measurement=dict(cap_m=[0.12, -0.08, 1.03], table_z_m=0.91,
                                    radius_m=0.035),
                   feedback=dict(turn_ms=100, grip_fraction=0.72, regrasp=True,
                                 extra_turn=True, contact_ms=55),
                   stages={"twist": True, "lift": False},
                   task_success=False, failure_reasons=["cap_not_clear_for_200ms_before_placement"])
        result = traces.summarize(self.folder, [row], self.program)[0]
        self.assertEqual(result["strokes"], [[0.25, 0.5], [0.5, 1.0],
                                              [0.75, 1.0], [1.0, 1.0]])
        self.assertEqual(result["cap_m"], [0.12, -0.08, 1.03])
        self.assertEqual((result["height_m"], result["radius_m"]), (0.12, 0.035))
        self.assertEqual(result["failed_stages"], ["lift"])
        self.assertEqual(result["rule"], 2)
        self.assertFalse(result["strict"])
        self.assertEqual(result["max_clearance_m"], 0.03)
        self.assertLess(len(json.dumps(result, ensure_ascii=True, separators=(",", ":"))), 460)

    def test_legacy_plan_includes_extra_turn(self) -> None:
        self._audit(1, 3)
        row = dict(index=1, feedback=dict(turn_ms=100, extra_turn=True),
                   task_success=True, robot_demo_validated=True)
        result = traces.summarize(self.folder, [row], self.program)[0]
        self.assertEqual(len(result["strokes"]), 3)
        self.assertTrue(result["strict"])
        json.dumps(result, allow_nan=False)

    def test_expected_failure_without_audit_keeps_reason(self) -> None:
        row = dict(index=2, measurement=dict(cap_m=[0.0, 0.0, 1.0],
                                             table_z_m=0.9, radius_m=0.04),
                   task_success=False, failure_reasons=["LocalizationError"])
        result = traces.summarize(self.folder, [row], self.program)[0]
        self.assertEqual(result["failures"], ["LocalizationError"])
        self.assertTrue(result["missing_trace"])
        self.assertNotIn("strokes", result)

    def test_missing_successful_audit_is_an_error(self) -> None:
        with self.assertRaises(FileNotFoundError):
            traces.summarize(self.folder, [dict(index=3, task_success=True)], self.program)

    def test_control_failure_without_audit_keeps_feedback_and_reason(self) -> None:
        row = dict(index=4, rule=1, feedback=dict(turn_ms=100, regrasp=True,
                                                 extra_turn=False, grip_fraction=0.25),
                   task_success=False, robot_demo_validated=False,
                   failure_reasons=["RuntimeError"])
        result = traces.summarize(self.folder, [row], self.program)[0]
        self.assertEqual(result["failures"], ["RuntimeError"])
        self.assertEqual((result["rule"], result["grip_fraction"]), (1, 0.25))
        self.assertTrue(result["regrasp"])
        self.assertTrue(result["missing_trace"])

    def test_mismatched_contact_and_yaw_frames_are_rejected(self) -> None:
        path = self.folder / self.program.name / "0005" / "audit.npz"
        path.parent.mkdir(parents=True)
        names = [f"right_{finger}_cap" for finger in
                 ("thumb", "index", "middle", "ring", "pinky")]
        np.savez_compressed(path, relative_cap_yaw_rad=np.zeros(500),
                            contact_normal_force_n=np.zeros((499, len(names))),
                            contact_names=names, clearance_m=np.zeros(500))
        row = dict(index=5, feedback=dict(turn_ms=100), task_success=False)
        with self.assertRaisesRegex(ValueError, "Invalid replay signals"):
            traces.summarize(self.folder, [row], self.program)
