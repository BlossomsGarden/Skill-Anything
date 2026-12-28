"""Stage counterexamples and independent 1 kHz S2 replay checks."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from ego2skill.sim.bottle_s2 import BottleS2Scenario, build_bottle_s2, reset_bottle_s2
from ego2skill.sim.bottle_s2_audit import _CHANNELS, _limits, _stages, audit_episode
from ego2skill.sim.bottle_task import BottleUnscrewingTask


def _completed_action() -> dict[str, np.ndarray]:
    """Synthetic evidence with lift at 200 ms and touchdown at 600 ms."""
    time = np.arange(901)
    loads = np.zeros((len(time), len(_CHANNELS)))
    loads[1:, _CHANNELS.index("bottle_table")] = 2
    loads[:200, _CHANNELS.index("bottle_cap")] = 0.1
    loads[20:650, _CHANNELS.index("left_bottle")] = 2
    loads[50:610, _CHANNELS.index("right_cap")] = 1
    loads[50:610, _CHANNELS.index("right_thumb_cap")] = 0.5
    loads[50:610, _CHANNELS.index("right_index_cap")] = 0.5
    loads[600:, _CHANNELS.index("cap_table")] = 0.1
    bottle = np.zeros((len(time), 3))
    bottle[:, 2] = 0.93
    cap = bottle.copy()
    cap[:, 0] = np.interp(time, [300, 440], [0, 0.15])
    cap[:, 2] = np.interp(time, [150, 250, 440, 600], [1.12, 1.16, 1.16, 0.95])
    yaw = np.interp(time, [60, 190], [0, 1])
    return dict(contact_normal_force_n=loads, contact_counts=(loads > 0).astype(int),
                scalar_touch_n=np.zeros((len(time), 10)),
                bottle_position_m=bottle, cap_position_m=cap, bottle_tilt_rad=np.zeros(len(time)),
                clearance_m=cap[:, 2] - 1.1399, final_hand_gap_m=np.full((200, 2), 0.05),
                relative_cap_yaw_rad=yaw, cap_yaw_rad=yaw.copy(), bottle_yaw_rad=np.zeros_like(yaw))


class ActionStageTest(unittest.TestCase):
    """Exercise independent stage decisions without a scripted robot controller."""

    def test_successful_placement_ends_below_mouth(self) -> None:
        stages = _stages(_completed_action(), 0.93)
        self.assertTrue(all(stage["passed"] for stage in stages.values()), stages)
        self.assertEqual(stages["lift"]["first_clear_ms"], 200)
        self.assertLess(stages["lift"]["final_clearance_m"], 0)
        self.assertEqual(stages["place"]["first_cap_table_ms"], 600)

    def test_disjoint_clearance_and_final_high_pose(self) -> None:
        trace = _completed_action()
        trace["clearance_m"][300:350] = 0
        self.assertFalse(_stages(trace, 0.93)["lift"]["passed"])
        trace = _completed_action()
        trace["clearance_m"][200:] = 0.01
        trace["cap_position_m"][200:, 2] = 1.15
        trace["contact_normal_force_n"][:, _CHANNELS.index("cap_table")] = 0
        stages = _stages(trace, 0.93)
        self.assertTrue(stages["lift"]["passed"])
        self.assertFalse(stages["place"]["passed"])

    def test_reverse_free_spin_and_post_lift_turn_fail(self) -> None:
        for start, stop, angle in ((60, 190, -2), (0, 40, 1), (300, 420, 1)):
            with self.subTest(start=start, angle=angle):
                trace = _completed_action()
                trace["relative_cap_yaw_rad"] = np.interp(np.arange(901), [start, stop], [0, angle])
                trace["cap_yaw_rad"] = trace["relative_cap_yaw_rad"]
                self.assertFalse(_stages(trace, 0.93)["twist"]["passed"])

    def test_bottle_only_rotation_is_rejected(self) -> None:
        trace = _completed_action()
        trace["cap_yaw_rad"][:] = 0
        trace["bottle_yaw_rad"] = -trace["relative_cap_yaw_rad"]
        self.assertFalse(_stages(trace, 0.93)["twist"]["passed"])

    def test_unsupported_descent_and_single_finger_fail(self) -> None:
        for name, interval in (("right_cap", slice(470, 590)),
                               ("right_index_cap", slice(200, 600))):
            with self.subTest(name=name):
                trace = _completed_action()
                trace["contact_normal_force_n"][interval, _CHANNELS.index(name)] = 0
                self.assertFalse(_stages(trace, 0.93)["carry"]["passed"])

    def test_bilateral_load_is_required_before_lift(self) -> None:
        trace = _completed_action()
        trace["contact_normal_force_n"][:180, _CHANNELS.index("left_bottle")] = 0
        stages = _stages(trace, 0.93)
        self.assertEqual(stages["stabilize"]["bilateral_ms"], 20)
        self.assertFalse(stages["stabilize"]["passed"])
        self.assertFalse(stages["twist"]["passed"])

    def test_tilt_bounce_or_one_lingering_hand_fails_its_stage(self) -> None:
        trace = _completed_action()
        trace["bottle_tilt_rad"][350] = 0.2
        trace["cap_position_m"][-50, 2] += 0.01
        trace["final_hand_gap_m"][30, 1] = 0.001
        stages = _stages(trace, 0.93)
        for name in ("bottle_stable", "place", "withdraw"):
            self.assertFalse(stages[name]["passed"], name)
        self.assertTrue(stages["lift"]["passed"])


@unittest.skipUnless(os.environ.get("EGO2SKILL_S2_FIXED_XML"), "Requires fixed S2 robot XML")
class AuditReplayTest(unittest.TestCase):
    """Run real MuJoCo steps and compare observations to the existing task."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model, cls.data = build_bottle_s2(Path(os.environ["EGO2SKILL_S2_FIXED_XML"]))
        cls.scenario = BottleS2Scenario(yaw_rad=2.9, table_height_m=0.015, water_fill_fraction=0.4)

    def setUp(self) -> None:
        root = Path.cwd() / "tmp"
        root.mkdir(exist_ok=True)
        directory = TemporaryDirectory(dir=root, prefix="bottle-s2-audit-")
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        reset_bottle_s2(self.model, self.data, self.scenario)
        self.controls = np.tile(self.data.ctrl, (32, 1))
        self.controls[2:, 0] += 0.02
        self.states = np.empty((33, 72))
        self.states[0] = self.data.qpos
        for frame, command in enumerate(self.controls):
            self.data.ctrl[:] = command
            mujoco.mj_step(self.model, self.data)
            self.states[frame + 1] = self.data.qpos

    def test_fresh_reset_replay_and_aligned_evidence(self) -> None:
        task = BottleUnscrewingTask(self.model)
        reset_bottle_s2(self.model, self.data)
        report = audit_episode(self.model, self.scenario, self.controls, self.states, self.output)
        self.assertTrue(report["replay_passed"])
        self.assertFalse(report["task_success"])
        self.assertFalse(report["robot_demo_validated"])
        self.assertEqual(report, json.loads((self.output / "audit.json").read_text()))
        self.assertEqual({path.name for path in self.output.iterdir()}, {"audit.npz", "audit.json"})
        with np.load(self.output / "audit.npz") as evidence:
            np.testing.assert_array_equal(evidence["replay_qpos_error"], 0)
            np.testing.assert_array_equal(evidence["time_ms"], np.arange(33))
            self.assertEqual(evidence["drive_force"].shape, self.controls.shape)
            self.assertEqual(evidence["scalar_touch_n"].shape, (33, 10))
            self.assertEqual(evidence["scalar_touch_names"].tolist(), list(report["touch_diagnostics"]))
            table = evidence["contact_names"].tolist().index("bottle_table")
            self.assertGreater(evidence["contact_normal_force_n"][:, table].max(), 0)
            for frame, pose in enumerate(self.states):
                self.data.qpos[:] = pose
                mujoco.mj_forward(self.model, self.data)
                expected = task.observe(self.data)
                self.assertAlmostEqual(evidence["clearance_m"][frame], expected.clearance_m, places=12)
                np.testing.assert_allclose(evidence["cap_position_m"][frame],
                                           self.data.body("cap").xpos)

    def test_complete_synthetic_action_needs_safe_actuation_for_validation(self) -> None:
        controls = np.tile(self.controls[0], (900, 1))
        controls[10:, 0] += 0.02
        states = np.tile(self.states[0], (901, 1))
        states[10:, 0] += 0.02
        for saturated in (False, True):
            with self.subTest(saturated=saturated):
                trace = _completed_action()
                trace.update(robot_qpos=states[:, :58], drive_force=np.zeros_like(controls),
                             joint_force=np.zeros_like(controls), external_force_applied=np.zeros(901),
                             replay_qpos_error=np.zeros(901))
                if saturated:
                    trace["drive_force"][20:26, 0] = self.model.actuator_forcerange[0, 1]
                with patch("ego2skill.sim.bottle_s2_audit._replay", return_value=trace):
                    report = audit_episode(self.model, self.scenario, controls, states, self.output)
                self.assertIs(report["task_success"], True)
                self.assertIs(report["robot_demo_validated"], not saturated)

    def test_tampered_reset_and_intermediate_states_do_not_drive_replay(self) -> None:
        self.states[0, 0] += 0.03
        self.states[14, 67] += 0.25
        report = audit_episode(self.model, self.scenario, self.controls, self.states, self.output)
        self.assertFalse(report["replay_passed"])
        self.assertIn("joint_control_replay_mismatch", report["failure_reasons"])
        self.assertEqual(report["first_replay_mismatch_ms"], 0)
        self.assertEqual(report["replay_mismatch_steps"], 2)
        self.assertAlmostEqual(report["max_replay_qpos_error"], 0.25)
        with np.load(self.output / "audit.npz") as evidence:
            self.assertEqual(evidence["replay_qpos_error"][-1], 0)
            self.assertTrue(np.all(evidence["clearance_m"] < 0))

    def test_force_and_control_failures_are_independent(self) -> None:
        trace = dict(robot_qpos=self.states[:, :58], drive_force=np.zeros_like(self.controls),
                     joint_force=np.zeros_like(self.controls), external_force_applied=np.zeros(33),
                     contact_counts=np.zeros((33, len(_CHANNELS))))
        trace["drive_force"][5:11, 0] = self.model.actuator_forcerange[0, 0]
        first_joint = self.model.actuator_trnid[0, 0]
        trace["joint_force"][12, 0] = self.model.jnt_actfrcrange[first_joint, 1] + 1
        trace["contact_counts"][5, _CHANNELS.index("robot_table")] = 1
        self.controls[4, 0] = self.model.actuator_ctrlrange[0, 1] + 1
        stats, reasons = _limits(self.model, self.controls, trace)
        self.assertEqual(stats["max_consecutive_force_saturation_ms"], 6)
        self.assertEqual(stats["force_limit_violations"], 1)
        for reason in ("robot_table_contact", "control_limit_violation",
                       "excessive_drive_force_saturation", "drive_force_limit_violation"):
            self.assertIn(reason, reasons)

    def test_invalid_input_fails_before_writing(self) -> None:
        for controls, states in ((self.controls[:0], self.states[:1]),
                                 (self.controls[:, :-1], self.states),
                                 (self.controls, self.states[1:]),
                                 (self.controls, self.states[:, :-1]),
                                 (self.controls * np.nan, self.states)):
            with self.assertRaises(ValueError):
                audit_episode(self.model, self.scenario, controls, states, self.output)
        self.assertFalse(list(self.output.iterdir()))


if __name__ == "__main__":
    unittest.main()
